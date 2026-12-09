"""Front-end comparison: the user's model against off-the-shelf segmenters as the sidewalk front end, in a live
simulation of dataset_flip frames 1-100 (walk A).

Each variant replaces only the segmentation front end. Its sidewalk mask goes through the rest of the pipeline unchanged
(sidewalk_system.SidewalkNavigator.process): largest region -> focus area, Sobel texture check, colour difference check,
feature tracking and navigation. The live replay and scoring are simulate_sidewalk.py's (run_live, evaluate_walk): frames
arrive at the camera rate (default 2 FPS; --fps, --playback-speed, --camera-res and the other live_replay
camera options) on a wall clock, the navigator always takes the newest frame, frames that arrive while it is busy are
dropped, and every camera frame is scored with the newest result that had finished (lag and drops count).

Variants:
  mine               the current SidewalkNavigator as it is: SegFormer-B2 ADE20K, fp16, walkable softmax > 0.8, plus
                     the YOLOE expansion (with memory, veto and cut)
  segformer_b5       nvidia/segformer-b5-finetuned-cityscapes-1024-1024, its processor's defaults, argmax == sidewalk
  mask2former_swinl  facebook/mask2former-swin-large-cityscapes-semantic, its processor's defaults,
                     post_process_semantic_segmentation == sidewalk
  pidnet_l           PIDNet-L Cityscapes (pidnet_model.py; LibreYOLO/LibrePIDNetl-sem weights), ImageNet-normalised at
                     1024 px tall (Cityscapes scale, aspect kept: 1824x1024), argmax == sidewalk
  sam2               facebook/sam2.1-hiera-large, prompted with the user's focus box: SegFormer-B2 (as in mine) ->
                     largest region -> yoloe_expand.inscribed_box -> SAM 2 box prompt, multimask_output=False. Its
                     latency includes the SegFormer pass.
  yoloe_text         YOLOE-11L-seg (ultralytics) with the text prompt "sidewalk", default conf 0.25, union of instances
The comparison models run out of the box: fp32, each model's own preprocessing and class decision, no confidence gate,
and no YOLOE expansion (user's choice).

Each variant runs in its own process (fresh GPU and RAM state, so peak RSS and CPU time are its own) and writes
runs/front_end_comparison/<variant>/: summary.json, per_frame.csv, overlay_walkA.mp4 and results.npz (the
check_class_skew.py inputs: per processed frame the final mask, the front-end sidewalk mask and the front end's class
map; per camera frame the result that was live). Then the driver writes comparison.json, comparison.md and
comparison_grid.mp4 (the six overlays tiled 3x2).

  python3 "Evaluation and Overlays/compare_front_ends.py"                          # all six, then the comparison
  python3 "Evaluation and Overlays/compare_front_ends.py" --variant pidnet_l --limit 12   # one variant, smoke test
  python3 "Evaluation and Overlays/compare_front_ends.py" --summarize              # rebuild the comparison only
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

import navigation
import simulate_sidewalk
from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
from feature_tracking import add_tracking_args, tracker
from concurrent.futures import ThreadPoolExecutor

import live_replay
from sidewalk_system import (PARALLEL_CHECKS, SidewalkNavigator, add_color_args, add_model_in_arg, add_yoloe_args,
                             color_check, yoloe_check)
from simulate_sidewalk import FPS, SRC, LiveView, evaluate_walk, run_live, unpack
from sobel_texture import THRESHOLD, WINDOW, SobelTexture
from yoloe_expand import inscribed_box

N_FRAMES = 100
DINOV2 = ("dinov2_s", "dinov2_b", "dinov2_l")
SUITES = {  # variants run, output folder
    "cityscapes": (("mine", "segformer_b5", "mask2former_swinl", "pidnet_l", "sam2", "yoloe_text"),
                   "runs/front_end_comparison"),
    "ade20k": (("mine", "segformer_b5_ade") + DINOV2 + ("sam2", "yoloe_text"), "runs/front_end_comparison_ade20k"),
}
OUT = SUITES["cityscapes"][1]
VARIANTS = SUITES["cityscapes"][0]  # the Cityscapes suite (check_class_skew.py's default)
ALL_VARIANTS = tuple(dict.fromkeys(v for vs, _ in SUITES.values() for v in vs))
LABELS = {"mine": "Mine (SegFormer-B2 ADE + gate + YOLOE)", "segformer_b5": "SegFormer-B5 Cityscapes",
          "mask2former_swinl": "Mask2Former Swin-L Cityscapes", "pidnet_l": "PIDNet-L Cityscapes",
          "sam2": "SAM 2.1-L (my focus box)", "yoloe_text": "YOLOE-11L text 'sidewalk'",
          "segformer_b5_ade": "SegFormer-B5 ADE20K", "dinov2_s": "DINOv2 ViT-S/14 ADE20K",
          "dinov2_b": "DINOv2 ViT-B/14 ADE20K", "segformer_b0_ade": "SegFormer-B0 ADE20K",
          "sam2_tiny": "SAM 2.1-tiny (my focus box)", "dinov2_l": "DINOv2 ViT-L/14 ADE20K"}
ADE_WALKABLE = ("sidewalk", "path")  # the same walkable classes as the user's model
SEGFORMER_B5 = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
SEGFORMER_B5_ADE = "nvidia/segformer-b5-finetuned-ade-640-640"
# DINOv2 backbones (Hugging Face conversions of Meta's dinov2_vit*14) with Meta's ADE20K "ms" heads
# (https://github.com/facebookresearch/dinov2): BN + 1x1 conv over the final-normed patch tokens of the last 4 layers
DINOV2_MODELS = {"dinov2_s": ("facebook/dinov2-small", "vits14", (8, 9, 10, 11)),
                 "dinov2_b": ("facebook/dinov2-base", "vitb14", (8, 9, 10, 11)),
                 "dinov2_l": ("facebook/dinov2-large", "vitl14", (20, 21, 22, 23))}
DINOV2_HEAD_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_{0}/dinov2_{0}_ade20k_ms_head.pth"
MASK2FORMER = "facebook/mask2former-swin-large-cityscapes-semantic"
SAM2 = "facebook/sam2.1-hiera-large"
SAM2_TINY = "facebook/sam2.1-hiera-tiny"
SEGFORMER_B0_ADE = "nvidia/segformer-b0-finetuned-ade-512-512"
PIDNET_WEIGHTS = "runs/weights/LibrePIDNetl-sem.pt"
PIDNET_IN = (1824, 1024)  # (w, h): Cityscapes' 1024 rows, dataset_flip's 16:9 aspect, divisible by 8
YOLOE_WEIGHTS = "runs/weights/yoloe-11l-seg.pt"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def sync(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


class FrontEnd:
    """One comparison model. predict(frame, timing) -> (sidewalk mask (H, W) bool, class map (H, W) uint8 or None);
    timing receives preprocess_ms, inference_ms and postprocess_ms."""
    checkpoint, input_desc, classes = None, None, None

    def __init__(self, device):
        self.device = device

    def _times(self, timing, t0, t1, t2):
        t3 = time.perf_counter()
        timing.update({"preprocess_ms": 1000 * (t1 - t0), "inference_ms": 1000 * (t2 - t1),
                       "postprocess_ms": 1000 * (t3 - t2)})


class SegformerFront(FrontEnd):
    """A SegFormer checkpoint with its processor's defaults; walkable = the classes counted as sidewalk."""

    def __init__(self, device, checkpoint=SEGFORMER_B5, walkable=("sidewalk",)):
        super().__init__(device)
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
        self.checkpoint = checkpoint
        self.processor = AutoImageProcessor.from_pretrained(self.checkpoint)
        self.model = SegformerForSemanticSegmentation.from_pretrained(self.checkpoint).to(device).eval()
        self.classes = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.walk_ids = [self.classes.index(c) for c in walkable]
        s = self.processor.size
        self.input_desc = f"{s.get('width', s.get('shortest_edge'))}x{s.get('height', '')} (processor default)"

    def predict(self, frame, timing):
        t0 = time.perf_counter()
        x = self.processor(images=np.ascontiguousarray(frame[:, :, ::-1]), return_tensors="pt")["pixel_values"]
        x = x.to(self.device)
        sync(self.device)
        t1 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(pixel_values=x).logits
            sync(self.device)
            t2 = time.perf_counter()
            up = torch.nn.functional.interpolate(logits, size=frame.shape[:2], mode="bilinear", align_corners=False)
            cm = up.argmax(1)[0].to(torch.uint8).cpu().numpy()
        self._times(timing, t0, t1, t2)
        return np.isin(cm, self.walk_ids), cm


class Dinov2Ade(FrontEnd):
    """DINOv2 with Meta's ADE20K ms head, run as Meta's config does it at a single scale: resize to 640 px on the short
    side (aspect kept), 640x640 windows at stride 320, each centre-padded to a multiple of 14, the head's logits
    bilinearly resized to the window and averaged where windows overlap, then resized to the frame and argmaxed.
    Windows run one at a time (batched, ViT-L took ~21 s per frame on MPS against ~2.3 s)."""
    CROP, STRIDE, SHORT = 640, 320, 640
    PIX_MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    PIX_STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)

    def __init__(self, device, variant):
        super().__init__(device)
        from transformers import AutoConfig, Dinov2Model
        hf, tag, self.layers = DINOV2_MODELS[variant]
        head = f"runs/weights/dinov2_{tag}_ade20k_ms_head.pth"
        if not os.path.exists(head):
            torch.hub.download_url_to_file(DINOV2_HEAD_URL.format(tag), head)
        self.checkpoint = f"{hf} + Meta ADE20K ms head (dinov2_{tag}_ade20k_ms_head.pth), layers {list(self.layers)}"
        self.input_desc = f"short side {self.SHORT} (1138x640), {self.CROP}px windows at stride {self.STRIDE}"
        self.backbone = Dinov2Model.from_pretrained(hf).to(device).eval()
        sd = torch.load(head, map_location="cpu", weights_only=True)["state_dict"]
        c = sd["decode_head.bn.weight"].numel()
        self.bn, self.conv = torch.nn.BatchNorm2d(c), torch.nn.Conv2d(c, 150, 1)
        self.bn.load_state_dict({k.split("decode_head.bn.")[1]: v for k, v in sd.items() if "decode_head.bn." in k})
        self.conv.load_state_dict({k.split("conv_seg.")[1]: v for k, v in sd.items() if "conv_seg" in k})
        self.bn, self.conv = self.bn.to(device).eval(), self.conv.to(device).eval()
        # ADE20K's 150 classes in the order Meta's head (mmseg ADE20KDataset) and Hugging Face's ADE checkpoints use
        ade = AutoConfig.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512").id2label
        self.classes = [ade[i] for i in range(150)]
        self.walk_ids = [self.classes.index(c) for c in ADE_WALKABLE]

    def _window(self, x):
        h, w = x.shape[2:]
        ph, pw = (14 - h % 14) % 14, (14 - w % 14) % 14
        xp = torch.nn.functional.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
        out = self.backbone(pixel_values=xp, output_hidden_states=True)
        gh, gw = xp.shape[2] // 14, xp.shape[3] // 14
        feats = []
        for i in self.layers:  # layer i's output, final norm, patch tokens only (Meta: get_intermediate_layers)
            t = self.backbone.layernorm(out.hidden_states[i + 1])[:, 1:]
            feats.append(t.transpose(1, 2).reshape(t.shape[0], -1, gh, gw))
        y = self.conv(self.bn(torch.cat(feats, 1)))
        return torch.nn.functional.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)

    def predict(self, frame, timing):
        t0 = time.perf_counter()
        H, W = frame.shape[:2]
        s = self.SHORT / min(H, W)
        h, w = int(H * s + 0.5), int(W * s + 0.5)
        img = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        x = ((torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))[None].float() - self.PIX_MEAN)
             / self.PIX_STD).to(self.device)
        c, st = self.CROP, self.STRIDE
        boxes = [(min(j * st, h - c), min(i * st, w - c)) for j in range(max(h - c + st - 1, 0) // st + 1)
                 for i in range(max(w - c + st - 1, 0) // st + 1)]
        sync(self.device)
        t1 = time.perf_counter()
        with torch.no_grad():
            acc = torch.zeros(1, 150, h, w, device=self.device)
            cnt = torch.zeros(1, 1, h, w, device=self.device)
            for y0, x0 in boxes:
                acc[:, :, y0:y0 + c, x0:x0 + c] += self._window(x[:, :, y0:y0 + c, x0:x0 + c])
                cnt[:, :, y0:y0 + c, x0:x0 + c] += 1
            sync(self.device)
            t2 = time.perf_counter()
            up = torch.nn.functional.interpolate(acc / cnt, size=(H, W), mode="bilinear", align_corners=False)
            cm = up.argmax(1)[0].to(torch.uint8).cpu().numpy()
        self._times(timing, t0, t1, t2)
        return np.isin(cm, self.walk_ids), cm


class Mask2FormerSwinL(FrontEnd):
    checkpoint = MASK2FORMER

    def __init__(self, device):
        super().__init__(device)
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.processor = AutoImageProcessor.from_pretrained(self.checkpoint)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(self.checkpoint).to(device).eval()
        self.classes = [self.model.config.id2label[i] for i in range(len(self.model.config.id2label))]
        self.walk_ids = [self.classes.index("sidewalk")]
        # The Hugging Face processor default squashes every frame to 384x384, far below the Cityscapes scale the
        # checkpoint was trained and evaluated at; run it at 1024 rows with the frame's aspect, as PIDNet
        self.size = {"height": PIDNET_IN[1], "width": PIDNET_IN[0]}
        self.input_desc = f"{PIDNET_IN[0]}x{PIDNET_IN[1]} (Cityscapes scale; processor default 384x384 not used)"

    def predict(self, frame, timing):
        t0 = time.perf_counter()
        x = self.processor(images=np.ascontiguousarray(frame[:, :, ::-1]), size=self.size, return_tensors="pt")
        x = {k: v.to(self.device) for k, v in x.items()}
        sync(self.device)
        t1 = time.perf_counter()
        with torch.no_grad():
            out = self.model(**x)
            sync(self.device)
            t2 = time.perf_counter()
            cm = self.processor.post_process_semantic_segmentation(out, target_sizes=[frame.shape[:2]])[0]
            cm = cm.to(torch.uint8).cpu().numpy()
        self._times(timing, t0, t1, t2)
        return np.isin(cm, self.walk_ids), cm


class PidnetL(FrontEnd):
    checkpoint = "PIDNet-L Cityscapes (LibreYOLO/LibrePIDNetl-sem, from XuJiacong/PIDNet)"
    input_desc = f"{PIDNET_IN[0]}x{PIDNET_IN[1]}"

    def __init__(self, device):
        super().__init__(device)
        import pidnet_model
        if not os.path.exists(PIDNET_WEIGHTS):
            raise SystemExit(f"{PIDNET_WEIGHTS} missing: download LibrePIDNetl-sem.pt from "
                             "https://huggingface.co/LibreYOLO/LibrePIDNetl-sem")
        ck = torch.load(PIDNET_WEIGHTS, map_location="cpu", weights_only=True)
        self.model = pidnet_model.get_pred_model("pidnet_l", ck["nc"])
        self.model.load_state_dict(ck["model"], strict=True)
        self.model = self.model.to(device).eval()
        self.classes = [ck["names"][i] for i in range(ck["nc"])]
        self.walk_ids = [self.classes.index("sidewalk")]

    def predict(self, frame, timing):
        t0 = time.perf_counter()
        x = cv2.resize(frame, PIDNET_IN, interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        x = (x.astype(np.float32) / 255 - MEAN) / STD
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)[None])).to(self.device)
        sync(self.device)
        t1 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(x)
            sync(self.device)
            t2 = time.perf_counter()
            up = torch.nn.functional.interpolate(logits, size=frame.shape[:2], mode="bilinear", align_corners=False)
            cm = up.argmax(1)[0].to(torch.uint8).cpu().numpy()
        self._times(timing, t0, t1, t2)
        return np.isin(cm, self.walk_ids), cm


class Sam2Box(FrontEnd):
    def __init__(self, device, checkpoint=SAM2):
        super().__init__(device)
        from transformers import Sam2Model, Sam2Processor
        self.checkpoint = f"{checkpoint}, box prompt = inscribed box of the user's SegFormer-B2 focus area"
        self.segformer = SidewalkNavigator(device)  # the user's front end, as configured by default (fp16, gate 0.8)
        self.processor = Sam2Processor.from_pretrained(checkpoint)
        self.model = Sam2Model.from_pretrained(checkpoint).to(device).eval()
        self.input_desc = "SAM 2 processor default (1024x1024); SegFormer-B2 512x512"
        self.last_box = None

    def predict(self, frame, timing):
        t0 = time.perf_counter()
        seg_t = {}
        focus = self.segformer._largest_region(self.segformer.segment(frame, seg_t))
        box = self.last_box = inscribed_box(focus)
        if box is None:  # no focus area: SAM 2 has no prompt
            t = time.perf_counter()
            self._times(timing, t0, t, t)
            timing["segformer_ms"] = 1000 * (t - t0)
            return np.zeros(frame.shape[:2], bool), None
        x = self.processor(images=np.ascontiguousarray(frame[:, :, ::-1]), input_boxes=[[[int(v) for v in box]]],
                           return_tensors="pt")
        sizes = x["original_sizes"]
        x = {k: v.to(self.device) for k, v in x.items() if k != "original_sizes"}
        sync(self.device)
        t1 = time.perf_counter()
        with torch.no_grad():
            out = self.model(**x, multimask_output=False)
            sync(self.device)
            t2 = time.perf_counter()
            mask = self.processor.post_process_masks(out.pred_masks.float().cpu(), sizes)[0][0, 0].numpy().astype(bool)
        self._times(timing, t0, t1, t2)
        timing["segformer_ms"] = sum(seg_t.values())  # part of preprocess_ms: the prompt comes from it
        return mask, None


class YoloeText(FrontEnd):
    checkpoint = f"{YOLOE_WEIGHTS} (ultralytics), text prompt 'sidewalk', conf 0.25"
    input_desc = "640 letterbox (ultralytics default), retina masks"

    def __init__(self, device):
        super().__init__(device)
        from ultralytics import YOLOE
        os.makedirs(os.path.dirname(YOLOE_WEIGHTS), exist_ok=True)
        self.model = YOLOE(YOLOE_WEIGHTS)
        self.model.set_classes(["sidewalk"])

    def predict(self, frame, timing):
        t0 = time.perf_counter()
        t1 = t0  # ultralytics preprocesses inside predict; it is counted as inference
        r = self.model.predict(frame, device=self.device, verbose=False, retina_masks=True)[0]
        sync(self.device)
        t2 = time.perf_counter()
        if r.masks is None:
            mask = np.zeros(frame.shape[:2], bool)
        else:
            mask = (r.masks.data > 0.5).any(0).cpu().numpy()
            if mask.shape != frame.shape[:2]:
                mask = cv2.resize(mask.astype(np.uint8), frame.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        self._times(timing, t0, t1, t2)
        return mask, None


FRONT_ENDS = {"segformer_b5": SegformerFront, "mask2former_swinl": Mask2FormerSwinL, "pidnet_l": PidnetL,
              "sam2": Sam2Box, "yoloe_text": YoloeText,
              "segformer_b5_ade": lambda device: SegformerFront(device, SEGFORMER_B5_ADE, ADE_WALKABLE),
              "segformer_b0_ade": lambda device: SegformerFront(device, SEGFORMER_B0_ADE, ADE_WALKABLE),
              "sam2_tiny": lambda device: Sam2Box(device, SAM2_TINY),
              **{v: (lambda device, v=v: Dinov2Ade(device, v)) for v in DINOV2}}


class FrontEndNavigator(SidewalkNavigator):
    """SidewalkNavigator with the segmentation front end swapped. __init__ sets only what process() uses, so
    SegFormer-B2 is not loaded; segment() returns the front end's mask; process() is unchanged."""

    def __init__(self, front, sobel, color, track, side, camera_height):
        self.front = front
        self.sobel, self.color, self.tracker, self.yoloe = sobel, color, track, None
        self.side, self.camera_height, self._corridor = side, camera_height, None
        self.nav_planner, self._nav_b = navigation.PLANNER, None  # the route planner and Point B, as SidewalkNavigator
        self.last_input_shape = self.last_logits_shape = None
        self.device, self.min_walk_prob, self.model_in = front.device, None, None
        self.last_class_map = None
        # the Sobel and colour checks in two threads, as SidewalkNavigator.__init__ sets it up
        self._pool = ThreadPoolExecutor(2) if PARALLEL_CHECKS and sobel and color else None

    def segment(self, frame, timing=None, road_prob=None, walk_prob=None, cpu=None):
        t, c0 = {}, time.process_time()
        mask, self.last_class_map = self.front.predict(frame, t)
        if timing is not None:
            timing.update(t)
        if cpu is not None:  # the front end's CPU time, as one block (its parts are not split)
            cpu["inference_ms"] = 1000 * (time.process_time() - c0)
        return mask

    def process(self, frame, frame_index=None, extra_area=None, **kw):
        r = super().process(frame, frame_index, extra_area, **kw)
        r["class_map"] = self.last_class_map
        return r


class MineNavigator(SidewalkNavigator):
    """The user's model unchanged, plus its ADE20K argmax at SegFormer's output resolution (128x128) for
    check_class_skew.py (about 1 ms, after segment()'s own timing)."""

    def segment(self, frame, timing=None, road_prob=None, walk_prob=None, cpu=None):
        out = super().segment(frame, timing, road_prob, walk_prob, cpu=cpu)
        with torch.no_grad():
            self.last_class_map = self._logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
        return out

    def process(self, frame, frame_index=None, extra_area=None, **kw):
        r = super().process(frame, frame_index, extra_area, **kw)
        r["class_map"] = self.last_class_map
        return r


def pipeline_args(extra=()):
    """The pipeline's command-line defaults, exactly as simulate_sidewalk.py / sidewalk_system.py set them."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--sobel", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sobel-window", type=int, nargs=2, default=WINDOW)
    ap.add_argument("--sobel-threshold", type=float, default=THRESHOLD)
    ap.add_argument("--device")
    add_model_in_arg(ap)
    add_color_args(ap)
    add_tracking_args(ap)
    add_yoloe_args(ap)
    return ap.parse_args(list(extra))


def load_gts(paths, out):
    cache = f"{out}/gt_cache.npz"
    names = np.array([os.path.basename(p) for p in paths])
    if os.path.exists(cache):
        z = np.load(cache)
        if np.array_equal(z["names"], names):
            return z["masks"]
    masks = np.stack([np.packbits(gt_mask(p[:-4] + ".json")) for p in paths])
    np.savez(cache, names=names, masks=masks)
    return masks


def run_variant(variant, device, limit, out_root, walkable=None, cam=None):
    """walkable: class names counted as sidewalk by a Cityscapes front end instead of ["sidewalk"] (the class-skew
    rerun); its results go to <variant>__<classes>, so the main results are kept. cam: the live_replay camera options
    (--fps, --playback-speed, --camera-res, ...)."""
    name = f"{variant}__{'+'.join(walkable)}" if walkable else variant
    out = f"{out_root}/{name}"
    os.makedirs(out, exist_ok=True)
    step = live_replay.frame_step(cam.fps, FPS, "dataset_flip")
    fps = FPS / step
    all_paths = sorted(glob.glob(f"{SRC}/*.jpg"))[:N_FRAMES]
    idx = list(range(len(all_paths)))[::step][: limit or None]  # every step-th recorded frame is a camera frame
    gts = load_gts(all_paths, out_root)[idx]
    res = cam.camera_res or (EVAL_W, EVAL_H)
    print(f"[{variant}] loading {len(idx)} camera frames at {res[0]}x{res[1]} ({fps:g} FPS camera)...")
    frames = live_replay.load_frames([all_paths[i] for i in idx], cam.camera_res)

    a = pipeline_args(["--device", device])
    a.forward_px = live_replay.scaled_forward_px(a.forward_px, fps)  # tracker motion is per camera frame
    track = tracker(a)
    sobel = SobelTexture(a.sobel_window, a.sobel_threshold)
    color = color_check(a)
    side = "right"
    print(f"[{variant}] loading the model on {device}...")
    t = time.perf_counter()
    if variant == "mine":
        nav = MineNavigator(device, sobel, color, track, side=side, camera_height=navigation.CAMERA_HEIGHT_M,
                            model_in=a.model_in, model=a.model, walkable=a.walkable, fp16=a.fp16,
                            yoloe=yoloe_check(a), min_walk_prob=a.min_walk_prob)
        classes = [nav.model.config.id2label[i] for i in range(nav.model.config.num_labels)]
        meta = {"checkpoint": a.model, "input": f"{a.model_in[0]}x{a.model_in[1]}", "dtype": str(nav.dtype),
                "walkable": list(nav.walkable), "min_walk_prob": nav.min_walk_prob, "yoloe_expansion": True,
                "class_map_size": "SegFormer output (1/4 of 512x512)"}
    else:
        front = FRONT_ENDS[variant](device)
        if walkable:
            if not front.classes:
                raise SystemExit(f"{variant} has no classes; --walkable is for the Cityscapes front ends")
            front.walk_ids = [front.classes.index(c) for c in walkable]
        nav = FrontEndNavigator(front, sobel, color, track, side, navigation.CAMERA_HEIGHT_M)
        classes = front.classes
        meta = {"checkpoint": front.checkpoint, "input": front.input_desc, "dtype": "torch.float32",
                "walkable": [classes[i] for i in front.walk_ids] if classes else ["prompted mask"],
                "min_walk_prob": None,
                "yoloe_expansion": False, "class_map_size": "frame" if classes else None}
    meta["load_s"] = round(time.perf_counter() - t, 1)
    rss_after_load = live_replay.rss_peak_mb()
    hardware = {"machine": live_replay.machine_info(device), "model_load_s": meta["load_s"],
                "cold_start_ms": live_replay.cold_start_ms(nav, frames[0])}

    live_replay.warmup(nav, frames)  # each walk is a fresh session (as simulate_sidewalk.main)
    slots, n_slots = np.arange(len(frames)), len(frames)
    live_replay.warn_playback(cam.playback_speed)
    print(f"[{variant}] playing {'back to back' if cam.back_to_back else f'{n_slots / fps / cam.playback_speed:.1f}s'} "
          f"at {fps:g} FPS (playback x{cam.playback_speed:g})...")
    run = run_live(nav, frames, slots, fps, n_slots, speed=cam.playback_speed, capture_ms=cam.capture_latency_ms,
                   back_to_back=cam.back_to_back, device=device)
    results = run["results"]
    peak_rss = live_replay.rss_peak_mb()  # before the FLOP count and scoring load anything
    hardware["compute"] = live_replay.compute_profile(nav, LiveView(frames)[0])

    # evaluate_walk's "raw model baseline" becomes this variant's own front-end sidewalk mask (no pipeline, no lag)
    front_masks = {r["frame"]: unpack(r["sidewalk_mask"]) for r in results}
    simulate_sidewalk.baseline_masks = lambda frames_, idxs, device_: {i: front_masks[i] for i in idxs}
    s, rows = evaluate_walk("A", LiveView(frames), slots, n_slots, gts, run, fps, device, True, out,
                            speed=cam.playback_speed, target_ms=cam.latency_target_ms,
                            display_ms=cam.display_latency_ms, profile=hardware["compute"],
                            back_to_back=cam.back_to_back)
    s["front_end_only"] = s.pop("raw_model_baseline")
    for row in rows:
        row["front_end_iou"] = row.pop("raw_iou", "")
    s["memory"] = live_replay.memory_summary(rss_after_load, frames, peak_rss)
    s["cpu"]["peak_rss_mb"] = s["memory"]["rss_peak_mb"]
    s["hardware"] = hardware
    inf = np.array([r["timing_ms"].get("inference_ms", 0) for r in results])
    s["front_end_inference_ms"] = {"mean": round(float(inf.mean()), 1), "p95": round(float(np.percentile(inf, 95)), 1)}
    front_keys = ("preprocess_ms", "inference_ms", "postprocess_ms")
    fe = np.array([sum(r["timing_ms"].get(k, 0) for k in front_keys) for r in results])
    s["front_end_total_ms"] = {"mean": round(float(fe.mean()), 1), "p95": round(float(np.percentile(fe, 95)), 1)}
    s.update(meta)
    s["variant"], s["device"] = name, device
    s["label"] = LABELS[variant] + (f" [walkable: {'+'.join(walkable)}]" if walkable else "")
    if walkable and "road" in walkable:
        s["diagnostic"] = "road counted as walkable: not a fair sidewalk definition"
        stamp_video(f"{out}/overlay_walkA.mp4",
                    f"DIAGNOSTIC RUN: {LABELS[variant]} counts ROAD as walkable ({'+'.join(walkable)}) - "
                    f"not the main comparison")
    s["classes"] = classes
    json.dump(s, open(f"{out}/summary.json", "w"), indent=2)
    with open(f"{out}/per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

    # check_class_skew.py inputs
    live_from = np.array([int(r["live_from_frame"]) - 1 if r["live_from_frame"] != "" else -1 for r in rows])
    proc = np.array([r["frame"] for r in results])
    cms = [r["class_map"] for r in results]
    np.savez_compressed(f"{out}/results.npz", processed=proc, live_from=live_from,
                        final=np.stack([r["mask"] for r in results]),
                        sidewalk=np.stack([r["sidewalk_mask"] for r in results]),
                        focus=np.stack([r["focus_mask"] for r in results]),
                        class_maps=np.stack(cms) if cms[0] is not None else np.zeros(0, np.uint8))
    m = s["live"]
    print(f"[{variant}] live IoU {m['iou']:.3f} P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} | "
          f"front end only IoU {s['front_end_only']['iou']:.3f} | {s['processed']}/{s['frames']} processed, "
          f"latency {s['latency_ms']['mean']} ms (p95 {s['latency_ms']['p95']}), peak RSS {s['cpu']['peak_rss_mb']} MB")


ROAD_BANNER = (0, 0, 200)  # BGR red banner on every diagnostic (road-walkable) frame


def stamp_video(path, msg, bar=28):
    """Adds a red banner with msg to the bottom of every frame of the mp4 at path, in place."""
    cap = cv2.VideoCapture(path)
    fps, frames = cap.get(cv2.CAP_PROP_FPS) or FPS, []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, h - bar), (w, h), ROAD_BANNER, -1)
        cv2.putText(img, msg, (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        frames.append(img)
    cap.release()
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), fps, frames[0].shape[1::-1])
    for img in frames:
        writer.write(img)
    writer.release()


SUMMARY_KEYS = ("variant", "label", "checkpoint", "input", "dtype", "walkable", "yoloe_expansion", "frames",
                "processed", "dropped_pct", "update_hz", "live", "processed_no_lag", "front_end_only",
                "focus_coverage_near_field", "latency_ms", "front_end_inference_ms", "front_end_total_ms",
                "capture_to_result_ms", "cpu", "navigation_status", "stages_ms", "load_s", "camera_fps",
                "sustainable_fps", "gpu_memory_mb", "memory", "hardware")


def load_summaries(out_root, variants):
    out = []
    for v in variants:
        p = f"{out_root}/{v}/summary.json"
        if os.path.exists(p):
            r = json.load(open(p))
            out.append({k: r.get(k) for k in SUMMARY_KEYS})
    return out


def tables(comp, title, intro):
    """Markdown lines: accuracy, speed and resources, navigation status and the models of the variants in comp."""
    best = max(c["live"]["iou"] for c in comp)
    lines = [f"# {title}: dataset_flip walk A, frames 1-{comp[0]['frames']}, live at {comp[0].get('camera_fps') or FPS:g} FPS", "", intro, "",
             "## Accuracy (sidewalk pixels at 960x540)", "",
             "| model | live IoU | live P | live R | live F1 | no-lag IoU | front end only IoU | near-field coverage |",
             "|---|---|---|---|---|---|---|---|"]
    for c in comp:
        b = "**" if c["live"]["iou"] == best else ""
        lines.append(f"| {c['label']} | {b}{c['live']['iou']:.3f}{b} | {c['live']['precision']:.3f} | "
                     f"{c['live']['recall']:.3f} | {c['live']['f1']:.3f} | {c['processed_no_lag']['iou']:.3f} | "
                     f"{c['front_end_only']['iou']:.3f} | {100 * c['focus_coverage_near_field']:.1f}% |")
    lines += ["", "## Speed and resources", "",
              "| model | processed | dropped | update Hz | latency mean / p95 ms | front end ms (mean) | "
              "capture-to-result mean ms | CPU ms / frame | peak RSS MB |", "|---|---|---|---|---|---|---|---|---|"]
    for c in comp:
        lines.append(f"| {c['label']} | {c['processed']}/{c['frames']} | {c['dropped_pct']}% | {c['update_hz']} | "
                     f"{c['latency_ms']['mean']} / {c['latency_ms']['p95']} | {c['front_end_total_ms']['mean']} | "
                     f"{c['capture_to_result_ms']['mean']} | {c['cpu']['ms_per_processed_frame']} | "
                     f"{c['cpu']['peak_rss_mb']} |")
    lines += ["", "## Navigation status (processed frames)", "", "| model | " + " | ".join(
        sorted({k for c in comp for k in (c["navigation_status"] or {})})) + " |"]
    keys = sorted({k for c in comp for k in (c["navigation_status"] or {})})
    lines.append("|---" * (len(keys) + 1) + "|")
    for c in comp:
        lines.append(f"| {c['label']} | " + " | ".join(str((c["navigation_status"] or {}).get(k, 0)) for k in keys) + " |")
    lines += ["", "## Models", "", "| model | checkpoint | input | dtype | walkable classes |", "|---|---|---|---|---|"]
    for c in comp:
        lines.append(f"| {c['label']} | {c['checkpoint']} | {c['input']} | {c['dtype']} | "
                     f"{'+'.join(c['walkable'] or [])} |")
    return lines


PIPELINE_NOTE = ("Every variant runs the same pipeline after its front end (largest region -> focus area, Sobel, "
                 "colour, feature tracking, navigation); only *Mine* also has the YOLOE expansion. Live scores count "
                 "lag and dropped frames. Front end only = the front end's own sidewalk mask on the frames it "
                 "processed, no lag, no pipeline.")


def summarize(out_root, suite="cityscapes"):
    variants = SUITES[suite][0]
    if suite == "ade20k":
        summarize_ade20k(out_root, variants)
        return
    comp = load_summaries(out_root, variants)
    if not comp:
        raise SystemExit(f"no variant summaries in {out_root}")
    json.dump(comp, open(f"{out_root}/comparison.json", "w"), indent=2)
    lines = tables(comp, "Front-end comparison", PIPELINE_NOTE)
    all_reruns = [json.load(open(p)) for p in sorted(glob.glob(f"{out_root}/*__*/summary.json"))]
    reruns = [r for r in all_reruns if "diagnostic" not in r]
    road = [r for r in all_reruns if "diagnostic" in r]
    if reruns:  # check_class_skew.py reruns: a Cityscapes front end live with another walkable class set
        lines += ["", "## Class-skew reruns (same live test, other walkable classes)", "",
                  "| model | live IoU | live P | live R | live F1 | front end only IoU | processed |",
                  "|---|---|---|---|---|---|---|"]
        for r in reruns:
            lines.append(f"| {r['label']} | {r['live']['iou']:.3f} | {r['live']['precision']:.3f} | "
                         f"{r['live']['recall']:.3f} | {r['live']['f1']:.3f} | {r['front_end_only']['iou']:.3f} | "
                         f"{r['processed']}/{r['frames']} |")
        by = {c["variant"]: c["live"]["iou"] for c in comp}
        alt = dict(by)
        for r in reruns:  # each model at its better of the two class sets
            base = r["variant"].split("__")[0]
            alt[base] = max(alt.get(base, 0), r["live"]["iou"])
        lines += ["", "Live IoU ranking, as run: " + " > ".join(sorted(by, key=lambda v: -by[v])),
                  "Live IoU ranking, each rerun model at its better class set: " +
                  " > ".join(sorted(alt, key=lambda v: -alt[v]))]
    road_title = ("DIAGNOSTIC: the Cityscapes models count ROAD as walkable (sidewalk+road); Mine, SAM 2 and "
                  "YOLOE unchanged. Not the main comparison: comparison_grid.mp4")
    if road:
        lines += ["", "## DIAGNOSTIC: road counted as walkable (not the main comparison)", "",
                  "Same live test, but SegFormer-B5, Mask2Former and PIDNet count their `road` class as walkable. "
                  "These models call 97-100% of the labelled sidewalk `road`, so this shows how much of the ground "
                  "they find. It is not a fair sidewalk definition: it also marks the real roadway walkable, and "
                  "these 100 frames hold little road (2.6% of pixels vs 26% sidewalk), so precision looks better "
                  "than it would on a street. Kept out of every ranking above. Overlays: "
                  "`comparison_grid__ROAD_WALKABLE.mp4` and `<model>__sidewalk+road/overlay_walkA.mp4` "
                  "(red banner on every frame).", "",
                  "| model | live IoU | live P | live R | live F1 | front end only IoU | processed | latency mean ms |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in road:
            lines.append(f"| {r['label']} | {r['live']['iou']:.3f} | {r['live']['precision']:.3f} | "
                         f"{r['live']['recall']:.3f} | {r['live']['f1']:.3f} | {r['front_end_only']['iou']:.3f} | "
                         f"{r['processed']}/{r['frames']} | {r['latency_ms']['mean']} |")
    open(f"{out_root}/comparison.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    grid_video(out_root, comp)
    if road:  # same layout as comparison_grid.mp4, the Cityscapes tiles swapped for their road-walkable runs
        swap = {r["variant"].split("__")[0]: r for r in road}
        grid_video(out_root, [swap.get(c["variant"], c) for c in comp], name="comparison_grid__ROAD_WALKABLE.mp4",
                   title=road_title)


def summarize_ade20k(out_root, variants):
    """ADE20K suite: comparison.* holds Mine, SegFormer-B5 ADE, the best DINOv2 (by live IoU), SAM 2 and YOLOE;
    dinov2_comparison.* holds Mine against all three DINOv2 models."""
    allc = {c["variant"]: c for c in load_summaries(out_root, variants)}
    if not allc:
        raise SystemExit(f"no variant summaries in {out_root}")
    dinos = [allc[v] for v in DINOV2 if v in allc]
    best = max(dinos, key=lambda c: c["live"]["iou"]) if dinos else None
    main = [c for v, c in allc.items() if v not in DINOV2 or (best and v == best["variant"])]
    json.dump(main, open(f"{out_root}/comparison.json", "w"), indent=2)
    scores = ", ".join("%s %.3f" % (c["label"], c["live"]["iou"]) for c in dinos)
    pick = (f"DINOv2 entry: {best['label']}, the best of the three DINOv2 models by live IoU ({scores}); all "
            f"three are in dinov2_comparison.md.") if best else ""
    lines = tables(main, "Front-end comparison, ADE20K models",
                   PIPELINE_NOTE + " The comparison models are trained on ADE20K and count ADE20K `sidewalk` and "
                   "`path` as walkable, the same classes as Mine (SAM 2 and YOLOE have no ADE20K version and are "
                   "unchanged from the Cityscapes run). " + pick)
    open(f"{out_root}/comparison.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    grid_video(out_root, main)
    if dinos:
        dc = [allc["mine"]] + dinos if "mine" in allc else dinos
        json.dump(dc, open(f"{out_root}/dinov2_comparison.json", "w"), indent=2)
        lines = tables(dc, "Mine vs Meta DINOv2 ADE20K segmentation",
                       PIPELINE_NOTE + " DINOv2 ViT-S/B/L with Meta's released ADE20K ms heads "
                       "(https://github.com/facebookresearch/dinov2), single-scale sliding-window inference as in "
                       "Meta's config, walkable = ADE20K `sidewalk` + `path`, as Mine.")
        open(f"{out_root}/dinov2_comparison.md", "w").write("\n".join(lines) + "\n")
        print("\n" + "\n".join(lines))
        grid_video(out_root, dc, cols=2, name="dinov2_comparison_grid.mp4")


def grid_video(out_root, comp, scale=2 / 3, cols=3, name="comparison_grid.mp4", title=None, title_color=None):
    """The variants' overlay videos tiled cols wide, each scaled and labelled with its name and live IoU; title, if
    given, is a bar across the top of every frame (red unless title_color, BGR, is given)."""
    caps = [(c, cv2.VideoCapture(f"{out_root}/{c['variant']}/overlay_walkA.mp4")) for c in comp]
    caps = [(c, cap) for c, cap in caps if cap.isOpened()]
    if not caps:
        return
    tw, th, bar = int(EVAL_W * scale), int(EVAL_H * scale), 30
    top = 34 if title else 0
    rows_n = -(-len(caps) // cols)
    vfps = caps[0][1].get(cv2.CAP_PROP_FPS) or FPS
    writer = cv2.VideoWriter(f"{out_root}/{name}", cv2.VideoWriter_fourcc(*"avc1"), vfps,
                             (tw * cols, top + (th + bar) * rows_n))
    while True:
        canvas, got = np.zeros((top + (th + bar) * rows_n, tw * cols, 3), np.uint8), False
        if title:
            canvas[:top] = title_color or ROAD_BANNER
            cv2.putText(canvas, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        for k, (c, cap) in enumerate(caps):
            ok, img = cap.read()
            x, y = (k % cols) * tw, top + (k // cols) * (th + bar)
            if ok:
                got = True
                canvas[y + bar:y + bar + th, x:x + tw] = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            short = c["label"].replace(" Cityscapes", "").replace("[walkable: sidewalk+road]", "[ROAD walkable]")
            label = f"{short}  IoU {c['live']['iou']:.3f}  {c['latency_ms']['mean']:.0f} ms"
            cv2.putText(canvas, label, (x + 8, y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        if not got:
            break
        writer.write(canvas)
    writer.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=tuple(SUITES), default="cityscapes",
                    help="cityscapes: the first comparison (runs/front_end_comparison); ade20k: ADE20K SegFormer-B5 "
                         "and DINOv2 S/B/L (runs/front_end_comparison_ade20k)")
    ap.add_argument("--variant", choices=ALL_VARIANTS, help="run one variant in this process (default: the suite's "
                                                            "variants, one process each)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0, help=f"frames (default {N_FRAMES})")
    ap.add_argument("--walkable", nargs="+", help="with --variant (a Cityscapes front end): classes counted as sidewalk, "
                                                  "e.g. sidewalk terrain; results go to <variant>__<classes>")
    ap.add_argument("--out", help="output folder (default: the suite's)")
    ap.add_argument("--summarize", action="store_true", help="only rebuild comparison.json / .md / grid video")
    live_replay.add_camera_args(ap)
    args = ap.parse_args()
    variants, default_out = SUITES[args.suite]
    args.out = args.out or default_out
    os.makedirs(args.out, exist_ok=True)
    if args.variant:
        run_variant(args.variant, args.device, args.limit, args.out, args.walkable, args)
        return
    if not args.summarize:
        cam_opts = live_replay.camera_cli(args)  # passed on to each variant's process
        for v in variants:
            cmd = [sys.executable, os.path.abspath(__file__), "--variant", v, "--device", args.device, "--out", args.out]
            cmd += cam_opts
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            if subprocess.run(cmd).returncode:
                print(f"[{v}] failed; continuing with the others", file=sys.stderr)
    summarize(args.out, args.suite)


if __name__ == "__main__":
    main()
