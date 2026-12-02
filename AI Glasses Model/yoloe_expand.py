"""YOLOE expansion of the focus area: YOLOE-v8-S finds more of the sidewalk surface SegFormer missed, and the focus area
grows by every match, except inside confirmed obstacle boxes.

Runs right after segmentation in sidewalk_system.SidewalkNavigator.process; the checks, tracking and navigation all run
on the expanded focus area:
  1. Prompt box (inscribed_box): the largest rectangle lying entirely inside the focus area, so the prompt holds only
     pixels SegFormer is confident are sidewalk. None when the focus area is empty or too thin.
  2. One YOLOE pass (YoloeVP.run): the box is class 0. The stored embeddings (yoloe_memory.py) are appended as classes
     1..K inside the head (get_vpe is wrapped for the call), so the memory costs no extra backbone pass. Instances at or
     above CONF are kept; each location goes to its best-scoring class.
  3. Veto: no match, this frame's box or memory, may add pixels SegFormer gives a non-walkable class above VETO_PROB
     (SidewalkNavigator.veto_mask).
  4. Expansion: focus = SegFormer focus | box matches | memory matches, connected to the focus area or not, also on
     frames with no focus area.
  5. Obstacle cut (SidewalkNavigator.process, after the checks and tracking): YOLOE pixels inside this frame's
     confirmed obstacle boxes (confirmed_box_mask) are removed. SegFormer's own pixels are never cut; without tracking
     nothing is cut.

The SegFormer sidewalk mask is never changed. YoloeVP reuses ultralytics' predictor and swaps in only the prompts, as
YOLOE.predict copies the model to the device again on every call.
Design, results and the options tested: Test Results/YOLOE System Summary.md.
"""
import time

import cv2
import numpy as np
import torch

import model_config as cfg

# Values come from model_config.py (edit them there)
WEIGHTS = cfg.YOLOE_WEIGHTS  # ultralytics downloads it here on first use
IMGSZ = cfg.YOLOE_IMGSZ  # YOLOE input size (long side, letterboxed)
CONF = cfg.YOLOE_CONF  # YOLOE instances at or above this confidence are kept (ultralytics' visual-prompt default)
VETO_PROB = cfg.YOLOE_VETO_PROB  # YOLOE may not add pixels SegFormer gives the non-walkable classes above this
FP16 = cfg.YOLOE_FP16  # YOLOE half precision
BOX_STEP = cfg.YOLOE_BOX_STEP  # cell size (px) of the inscribed prompt-box search
MASK_THRESHOLD = cfg.YOLOE_MASK_THRESHOLD  # YOLOE mask values above this are inside an instance
EMBED_DIM = cfg.YOLOE_EMBED_DIM  # prompt embedding size (fixed by YOLOE)
BOX_COLOR = cfg.YOLOE_BOX_COLOR  # orange: the prompt box in overlays


def _device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def _sync(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


class YoloeVP:
    """YOLOE-v8-S with a visual-prompt box, plus optional stored embeddings as further classes. run() returns every
    matching instance."""

    def __init__(self, device=None, weights=WEIGHTS, imgsz=IMGSZ, fp16=FP16):
        from ultralytics import YOLOE
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

        self.device = device or _device()
        self.model = YOLOE(weights)
        self.predictor_cls = YOLOEVPSegPredictor
        self.imgsz, self.fp16 = imgsz, fp16

    def run(self, frame, boxes=None, conf=CONF, extra=None):
        """frame: BGR; boxes: list of [x1, y1, x2, y2] visual-prompt boxes, all of class 0 (pooled into one embedding).
        extra: optional (K, D) stored prompt embeddings (yoloe_memory.EmbeddingMemory), scored in the same pass as
        classes 1..K; with boxes None only extra is used (classes 0..K-1). Returns {"masks": (N, H, W) boolean instance
        masks, "conf": (N,), "cls": (N,) class of each instance, "embedding": the prompt's (D,) embedding from this pass
        (None without a prompt), "ms"}; instances below conf are dropped."""
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        prompted = boxes is not None
        if not prompted:
            assert extra is not None and len(extra), "run() needs a box or stored embeddings"
            boxes = [[0, 0, w - 1, h - 1]]  # placeholder prompt: its embedding is computed but not used
        prompts = {"bboxes": np.array(boxes, np.float32), "cls": np.zeros(len(boxes), int)}
        pred = self.model.predictor
        if not (isinstance(pred, self.predictor_cls) and pred.model is not None and pred.args.conf == conf):
            self.model.predict(frame, visual_prompts=prompts, predictor=self.predictor_cls, imgsz=self.imgsz, conf=conf,
                               device=self.device, half=self.fp16, retina_masks=True, verbose=False)
            pred = self.model.predictor
        # YOLOE.predict re-runs setup_model (a deep copy of the model moved to the device, ~95 ms on MPS) on every call
        # with visual prompts; the predictor it built is reused with only the prompts swapped (identical output)
        pred.set_prompts(prompts)
        # The head turns the prompt into its embedding (YOLOEDetect.get_vpe, SAVPE) inside this pass; it is wrapped for
        # the call to keep that embedding and to append the stored ones as further classes, so memory costs no extra
        # backbone pass. NMS takes the class count from the predictor's names.
        head = self._head(pred)
        n_extra = 0 if extra is None else len(extra)
        captured = {}

        def get_vpe(x, vpe):
            v = type(head).get_vpe(head, x, vpe)
            captured["embedding"] = v
            if not n_extra:
                return v
            e = torch.as_tensor(np.asarray(extra), dtype=v.dtype, device=v.device)[None].expand(v.shape[0], -1, -1)
            return torch.cat([v, e], 1) if prompted else e

        pred.model.names = {i: f"object{i}" for i in range(int(prompted) + n_extra)}
        head.get_vpe = get_vpe
        try:
            r = list(pred(source=frame, stream=False))[0]
        finally:
            del head.get_vpe
            pred.model.names = {0: "object0"}
        if r.masks is None or len(r.boxes) == 0:
            masks, confs, cls = np.zeros((0, h, w), bool), np.zeros(0), np.zeros(0, int)
        else:
            masks = r.masks.data.cpu().numpy() > MASK_THRESHOLD
            if masks.shape[1:] != (h, w):
                masks = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                                  for m in masks])
            confs = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
        emb = captured["embedding"][0, 0].float().cpu().numpy() if prompted and "embedding" in captured else None
        _sync(self.device)
        return {"masks": masks, "conf": confs, "cls": cls, "embedding": emb, "ms": 1000 * (time.perf_counter() - t0)}

    @staticmethod
    def _head(pred):
        """The YOLOE head (YOLOEDetect / YOLOESegment) of a set-up predictor's model."""
        from ultralytics.nn.modules.head import YOLOEDetect
        if getattr(pred, "_yoloe_head", None) is None:
            net = getattr(pred.model, "model", pred.model)  # AutoBackend keeps the network unregistered, as .model
            pred._yoloe_head = next(m for m in net.modules() if isinstance(m, YOLOEDetect))
        return pred._yoloe_head


class YoloeExpand:
    def __init__(self, weights=WEIGHTS, device=None, conf=CONF, cut=cfg.YOLOE_CUT_ENABLED, imgsz=IMGSZ, fp16=FP16, memory=None,
                 veto_prob=VETO_PROB):
        self.vp = YoloeVP(device, weights, imgsz, fp16)
        self.device = self.vp.device
        self.weights = weights
        self.conf = conf  # instances kept at or above this confidence
        self.cut = cut  # remove YOLOE pixels inside confirmed obstacle boxes (SidewalkNavigator.process)
        self.memory = memory  # optional yoloe_memory.EmbeddingMemory: past prompt embeddings scored with the current one
        self.veto_prob = veto_prob  # SidewalkNavigator.veto_mask threshold: YOLOE may not add pixels above it

    def expand(self, frame, focus, veto=None):
        """frame: BGR image; focus: the SegFormer focus area; veto: pixels YOLOE may not add
        (SidewalkNavigator.veto_mask), or None. Steps 3-6 of the module docstring. Returns the expanded focus area as
        "focus", the original as "segformer_focus", YOLOE's kept mask ("yoloe_mask"), the pixels this frame's box added
        ("yoloe_own_mask") and those only memory added ("yoloe_memory_mask"), the matches the veto removed outside the
        focus area ("yoloe_vetoed"), the prompt box, the kept instances' confidences and classes, "yoloe_ran" (False when
        YOLOE did not run: no box and an empty memory), and with the memory "yoloe_bank" (each stored embedding: source
        frame, cosine to the current one, pixels added), "yoloe_embedding" and "yoloe_memory_event" (what
        EmbeddingMemory.update did with this frame's embedding)."""
        box = inscribed_box(focus)
        out = {"focus": focus, "segformer_focus": focus, "yoloe_mask": np.zeros_like(focus),
               "yoloe_memory_mask": np.zeros_like(focus), "yoloe_box": box, "yoloe_conf": [], "yoloe_cls": [],
               "yoloe_ran": False}
        mem = self.memory
        if mem is not None:
            mem.tick()
        bank = mem.matrix() if mem is not None else np.zeros((0, EMBED_DIM), np.float32)
        if box is None and not len(bank):
            return out
        r = self.vp.run(frame, None if box is None else [box], conf=self.conf, extra=bank if len(bank) else None)
        # instance classes: 0 = this frame's box, k >= 1 = stored embedding k - 1 (no class 0 without a box)
        cls, masks = (r["cls"] if box is not None else r["cls"] + 1), r["masks"]
        own = masks[cls == 0].any(0) if (cls == 0).any() else np.zeros_like(focus)
        slot = {k - 1: masks[cls == k].any(0) for k in np.unique(cls) if k >= 1}
        raw = own.copy()
        for m in slot.values():
            raw |= m
        if veto is not None:  # SegFormer-confident non-sidewalk: no YOLOE match may add it
            own = own & ~veto
            slot = {i: m & ~veto for i, m in slot.items()}
        # diagnostics: matches outside the focus area that the veto removed
        out["yoloe_vetoed"] = raw & veto & ~focus if veto is not None else np.zeros_like(focus)
        mem_mask = np.zeros_like(focus)
        for m in slot.values():
            mem_mask |= m
        union = own | mem_mask
        grown = focus | union  # every kept match, connected to the focus area or not
        out.update({"focus": grown, "yoloe_mask": union, "yoloe_ran": True,
                    "yoloe_memory_mask": grown & mem_mask & ~own & ~focus,
                    "yoloe_own_mask": own & ~focus,  # pixels this frame's box added (after the veto)
                    "yoloe_conf": [round(float(c), 3) for c in r["conf"]], "yoloe_cls": [int(c) for c in cls]})
        if mem is not None:
            cur = r["embedding"]
            slot_px = {i: int((m & ~own & ~focus).sum()) for i, m in slot.items()}
            sims = bank @ cur if cur is not None and len(bank) else [None] * len(bank)
            out["yoloe_bank"] = [{"slot": i, "frame": e.frame,
                                  "cos": None if s is None else round(float(s), 3), "px": slot_px.get(i, 0)}
                                 for i, (e, s) in enumerate(zip(mem.bank, sims))]
            h, w = focus.shape
            box_frac = 0 if box is None else (box[2] - box[0] + 1) * (box[3] - box[1] + 1) / (h * w)
            out["yoloe_embedding"] = cur
            out["yoloe_memory_event"] = mem.update(cur, box_frac, bool((cls == 0).any()))
        return out


def confirmed_box_mask(tracks, shape):
    """Boolean mask of the confirmed obstacle boxes (guaranteed tracks, coasting included) of a FeatureTracker.update
    result's "tracks", clipped to the frame."""
    h, w = shape
    m = np.zeros(shape, bool)
    for t in tracks:
        if t["state"] != "guaranteed":
            continue
        x, y, bw, bh = t["box"]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = True
    return m


def inscribed_box(mask, step=BOX_STEP):
    """[x1, y1, x2, y2] of the largest-area axis-aligned rectangle lying entirely inside a boolean mask (holes
    included as outside), or None when the mask is empty. Searched on step x step cells that are wholly inside the
    mask, so the rectangle is always inside it and at most step - 1 pixels short of the exact one on each side."""
    h, w = mask.shape
    hc, wc = h // step, w // step
    cells = mask[: hc * step, : wc * step].reshape(hc, step, wc, step).all(axis=(1, 3))
    best, rect = 0, None
    heights = np.zeros(wc + 1, int)  # trailing 0 flushes the stack at each row's end
    for r in range(hc):
        heights[:wc] = np.where(cells[r], heights[:wc] + 1, 0)
        stack = []
        for c in range(wc + 1):
            start = c
            while stack and stack[-1][1] >= heights[c]:
                s0, hh = stack.pop()
                if hh * (c - s0) > best:
                    best, rect = hh * (c - s0), (s0, r - hh + 1, c - 1, r)
                start = s0
            stack.append((start, heights[c]))
    if rect is None:
        return None
    c1, r1, c2, r2 = rect
    return [int(c1 * step), int(r1 * step), int((c2 + 1) * step - 1), int((r2 + 1) * step - 1)]


def draw_prompt(img, result, scale=1.0, offset=(0, 0)):
    """Draws the YOLOE prompt box of a process() result on img, orange."""
    if result.get("yoloe_box") is not None:
        x1, y1, x2, y2 = result["yoloe_box"]
        cv2.rectangle(img, (int(offset[0] + x1 * scale), int(offset[1] + y1 * scale)),
                      (int(offset[0] + x2 * scale), int(offset[1] + y2 * scale)), BOX_COLOR, 2, cv2.LINE_AA)
    return img
