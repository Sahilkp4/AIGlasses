"""Candidate replacements for the SAM 2 expansion (sam_expand_RETIRED.py): models that take the SegFormer focus area as a
prompt and mark the walkable surface in the frame. Scored against each other in eval_focus_models_RETIRED.py (Nov 22). YOLOE was
adopted (AI Glasses Model/yoloe_expand.py, which holds YoloeVP; re-exported here).

Each model takes what its documentation says it accepts:

  DinoSeedMatch   DINOv3 ViT-S/16 backbone (timm vit_small_patch16_dinov3.lvd1689m, the same weights as the gated
                  facebook/dinov3-vits16-pretrain-lvd1689m) + seed matching. DINOv3 is a feature extractor with no
                  prompt input, so "seed matching" means: the patches inside the focus area are the positive seeds
                  (the focus area given as points, one per 16x16 patch), and every patch is labelled by its cosine
                  similarity to them. Optional negative seeds are patches SegFormer confidently labels non-walkable.
  YoloeVP         YOLOE-v8-S (ultralytics yoloe-v8s-seg.pt) with a visual prompt. YOLOE's visual prompts are boxes
                  (or masks), not points: it embeds the prompt region and segments every instance of the same
                  "class" in the frame. Given the largest box of labelled sidewalk in the focus area.
  EfficientSam3   EfficientSAM3 EV-M (Simon7108528/EfficientSAM3 efficientsam3_ft/efficientsam3_efficientvit.pt,
                  EfficientViT-B1 image encoder + MobileCLIP-S0 text encoder, SAM3 detector). SAM3's detector takes
                  box exemplars, points and text as concept prompts and returns every matching instance. The
                  released Stage-3 checkpoint has no weights for the SAM1-style interactive head (predict_inst), so
                  prompts go through the detector (Sam3Processor geometric prompts).

Every run() returns a boolean frame-size mask of what the model calls walkable (before any joining to the focus area)
plus timing; eval_focus_models_RETIRED.py grew the focus area by it (4-connected growth, since removed).
The full pipeline uses YOLOE through yoloe_expand.YoloeExpand (box prompts only); YoloeVP's mask prompts were
removed on 2026-11-27, so the comparison scripts no longer run.

EfficientSAM3 needs Python >= 3.12 and its repository installed (pip install -e efficientsam3 --no-deps, plus timm,
ftfy, regex, iopath, omegaconf); this machine's system Python is 3.9, so the eval runs in a separate 3.12 venv.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from yoloe_expand import YoloeVP  # noqa: F401  (YOLOE lives in AI Glasses Model/yoloe_expand.py, used by the full pipeline)

DINO_MODEL = "vit_small_patch16_dinov3.lvd1689m"
DINO_IN = (960, 544)  # DINOv3 input (width, height): 60 x 34 patches of 16 px for a 960x540 frame
DINO_SEED_FRAC = 0.9  # a patch is a seed when this share of its pixels lies in the seed mask
DINO_QUANTILES = (0.02, 0.10)  # positive-only thresholds: quantiles of the seed patches' own scores
DINO_TOPK = 10  # a patch's score against a seed set: mean cosine similarity to its TOPK most similar seeds
ES3_REPO, ES3_FILE = "Simon7108528/EfficientSAM3", "efficientsam3_ft/efficientsam3_efficientvit.pt"
ES3_MIN_SCORE = 0.2  # instances kept by the processor; the eval thresholds again above this


def _sync(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _default_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


class DinoSeedMatch:
    def __init__(self, device=None, half=True, size=DINO_IN, topk=DINO_TOPK, seed_frac=DINO_SEED_FRAC):
        import timm
        self.device = device or _default_device()
        self.size, self.topk, self.seed_frac = size, topk, seed_frac
        self.model = timm.create_model(DINO_MODEL, pretrained=True, dynamic_img_size=True).to(self.device).eval()
        # bfloat16, not float16: DINOv3's activations overflow fp16 (NaN features); bf16 matches fp32 (mean cosine
        # 0.9999) at 59 vs 102 ms per 960x544 frame on MPS
        self.dtype = torch.bfloat16 if half and self.device != "cpu" else torch.float32
        self.model = self.model.to(self.dtype)
        cfg = self.model.pretrained_cfg
        self.mean = np.array(cfg["mean"], np.float32)
        self.std = np.array(cfg["std"], np.float32)
        self.prefix = self.model.num_prefix_tokens  # cls + 4 registers

    def features(self, frame):
        """L2-normalised patch features (gh, gw, C) of a BGR frame, as an fp32 tensor on the device."""
        w, h = self.size
        x = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        x = (x.astype(np.float32) / 255 - self.mean) / self.std
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)[None])).to(self.device, self.dtype)
        with torch.no_grad():
            tok = self.model.forward_features(x)[0, self.prefix:].float()
        return F.normalize(tok, dim=-1).view(h // 16, w // 16, -1)

    def seeds(self, mask, grid):
        """Patches (gh, gw boolean) with at least seed_frac of their pixels in mask."""
        gh, gw = grid
        frac = cv2.resize(mask.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        return frac >= self.seed_frac

    def _score(self, feats, seed):
        """Each patch's mean cosine similarity to its topk most similar seed patches (gh, gw), or None."""
        s = feats[torch.from_numpy(seed).to(self.device)]
        if len(s) == 0:
            return None
        sim = feats.view(-1, feats.shape[-1]) @ s.T
        k = min(self.topk, len(s))
        return sim.topk(k, dim=1).values.mean(1).view(feats.shape[:2])

    def run(self, frame, focus, neg=None):
        """frame: BGR; focus: the positive seed mask; neg: optional negative seed mask (e.g. confident non-walkable).
        Returns {"pos": pos score map, "neg": neg score map or None (frame size, numpy), "thr": {q: the q-quantile of
        the seed patches' own scores}, "pos_seeds", "neg_seeds" (patch counts), "ms"}. Masks are made by the caller:
          positive only:  pos >= thr[q]
          pos vs neg:     pos > neg"""
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        feats = self.features(frame)
        grid = feats.shape[:2]
        pseed = self.seeds(focus, grid)
        nseed = self.seeds(neg, grid) & ~pseed if neg is not None else None
        pos = self._score(feats, pseed)
        out = {"pos": None, "neg": None, "thr": None, "pos_seeds": int(pseed.sum()),
               "neg_seeds": int(nseed.sum()) if nseed is not None else 0}
        if pos is not None:
            # leave-one-out would be fairer for the seeds' own scores; with topk >= 10 the self match moves the mean
            # by at most 1/topk, and the threshold is a low percentile, so the plain score is used
            own = pos[torch.from_numpy(pseed).to(self.device)]
            out["thr"] = {q: float(torch.quantile(own, q)) for q in DINO_QUANTILES}
            up = lambda m: F.interpolate(m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
            out["pos"] = up(pos)
            negs = self._score(feats, nseed) if nseed is not None else None
            out["neg"] = up(negs) if negs is not None else None
            out = {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in out.items()}
        _sync(self.device)
        out["ms"] = 1000 * (time.perf_counter() - t0)
        return out


class EfficientSam3:
    def __init__(self, device=None, fp16=True, min_score=ES3_MIN_SCORE):
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # only effective if set before torch is imported
        if torch.backends.mps.is_available():
            # SAM3's geometry encoder calls torch._assert_async (a debug check that prompt padding is right-padded),
            # which MPS does not implement. The prompts built in run() are always right-padded, so it is a no-op here.
            torch._assert_async = lambda *a, **k: None
        from huggingface_hub import hf_hub_download
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_efficientsam3_image_model
        self.device = device or _default_device()
        ck = hf_hub_download(ES3_REPO, ES3_FILE)
        self.model = build_efficientsam3_image_model(checkpoint_path=ck, backbone_type="efficientvit", model_name="b1",
                                                     text_encoder_type="MobileCLIP-S0", text_encoder_context_length=16,
                                                     device=self.device).to(self.device).eval()
        self.proc = Sam3Processor(self.model, device=self.device, confidence_threshold=min_score)
        self.autocast = (torch.autocast(self.device.split(":")[0], dtype=torch.float16)
                         if fp16 and self.device != "cpu" else torch.autocast("cpu", enabled=False))
        self._text = {}

    def embed(self, frame):
        """Image state (Sam3Processor.set_image) of a BGR frame, shared by every prompt; and its time in ms."""
        from PIL import Image
        t0 = time.perf_counter()
        with torch.inference_mode(), self.autocast:
            st = self.proc.set_image(Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1])))
        _sync(self.device)
        return st, 1000 * (time.perf_counter() - t0)

    def _text_features(self, text):
        if text not in self._text:  # the text encoder output does not depend on the image: cache it
            with torch.inference_mode(), self.autocast:
                self._text[text] = self.model.backbone.forward_text([text], device=self.device)
        return self._text[text]

    def run(self, state, boxes=(), points=(), text=None):
        """Detector pass on an embed() state with box exemplars ([x1, y1, x2, y2] pixels), positive points ([x, y]) and
        an optional text prompt ("visual" when none, as Sam3Processor does). Returns {"masks": (N, H, W) boolean,
        "scores": (N,), "ms"} for the instances above min_score."""
        h, w = state["original_height"], state["original_width"]
        t0 = time.perf_counter()
        st = {k: v for k, v in state.items() if k not in ("geometric_prompt", "masks", "masks_logits", "boxes", "scores")}
        st["backbone_out"] = dict(state["backbone_out"])
        with torch.inference_mode(), self.autocast:
            st["backbone_out"].update(self._text_features(text or "visual"))
            gp = self.model._get_dummy_prompt()
            for x1, y1, x2, y2 in boxes:
                b = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
                gp.append_boxes(torch.tensor(b, device=self.device, dtype=torch.float32).view(1, 1, 4),
                                torch.ones(1, 1, dtype=torch.bool, device=self.device))
            if len(points):
                p = torch.tensor([[x / w, y / h] for x, y in points], device=self.device, dtype=torch.float32)
                gp.append_points(p.view(-1, 1, 2), torch.ones(len(points), 1, dtype=torch.bool, device=self.device))
            st["geometric_prompt"] = gp
            st = self.proc._forward_grounding(st)
            masks = st["masks"][:, 0].cpu().numpy()
            scores = st["scores"].float().cpu().numpy()
        _sync(self.device)
        return {"masks": masks, "scores": scores, "ms": 1000 * (time.perf_counter() - t0)}
