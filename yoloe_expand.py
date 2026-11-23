"""YOLOE expansion of the focus area: YOLOE recovers sidewalk SegFormer missed, and the focus area grows by what YOLOE
marks as the same surface, unless a confirmed obstacle box cuts it off. Replaces the SAM 2 expansion
(sam_expand_RETIRED.py), chosen 2026-11-22 after the focus model tests (Test Results/Focus Model Test Summary.md).

Runs right after segmentation in sidewalk_system.SidewalkNavigator, before the Sobel and colour checks, tracking and
navigation, which all run on the expanded focus area. Default logic:

  1. Focus area: the largest 4-connected region SegFormer labels walkable with summed sidewalk + path softmax above
     sidewalk_system.MIN_WALK_PROB (0.8) (the confidence gate).
  2. Prompt (BOX = "focus"): the focus area's bounding rectangle (mask_box), as one YOLOE visual-prompt box of one
     class. YOLOE's visual prompts are boxes (or masks), not points. The bounding box beat the largest rectangle
     inside the focus area ("inside", inscribed_box: raw IoU 0.17 against 0.72 on dataset_flip walk A) and the focus
     area itself as a mask prompt (0.39): YOLOE is trained on boxes around whole objects, and only a box around the
     whole sidewalk matches its sidewalk instance strongly.
  3. YOLOE-v8-S (ultralytics yoloe-v8s-seg.pt, YOLOEVPSegPredictor, 640 px, fp32: fp16 was slower on MPS) embeds the
     image under the box and segments every instance in the frame that matches it. Instances with confidence >= CONF
     (0.25) are merged into one mask, at frame resolution.
  4. No grid-cell limit (KEEP_ZONE = None, since 2026-11-22): YOLOE pixels may be added in any feature-tracking grid
     cell, also cells holding no focus area. --yoloe-keep-zone cells / columns brings the limit back (focus_zone).
  5. Expansion (grow): the focus area plus every YOLOE pixel 4-connected to it.
  6. Obstacle cut (CUT = "boxes", SidewalkNavigator.process): the Sobel and colour checks score the expanded area once,
     feature tracking updates on their flags, and the expansion is rebuilt with every pixel inside a confirmed obstacle
     box (a guaranteed track, coasting included, in this frame) as a barrier: YOLOE pixels joined to the focus area
     only through a confirmed obstacle are dropped. Flags outside confirmed boxes no longer cut anything. Other modes:
     "box-flags" (only the flagged pixels inside confirmed boxes), "flags" (every Sobel / colour flag, the earlier
     logic) and None (no cut). "boxes" and "box-flags" need tracking; without it nothing is cut.

The SegFormer sidewalk mask is not changed. The checks learn their references from focus & sidewalk, so YOLOE-added
pixels are scored (like holes) but never feed a reference; navigation may route over them (the "walkable" mask,
sidewalk | expanded focus). Every step can be changed (sidewalk_system.add_yoloe_args).

The offline numbers below were measured with the earlier steps 4 and 6 (cell limit, every flag cutting).

Measured offline on dataset_flip walk A (frames 1-600, 960x540, MPS, eval_focus_models.py), against the P > 0.8 focus
area alone (IoU 0.761): YOLOE's own mask 0.724; the focus area grown by it 0.796, with the cell limit 0.808 (P 0.900,
R 0.888), with 2.27 Mpx labelled sidewalk recovered and 3.80 Mpx wrong pixels added. YOLOE takes ~25 ms per frame once
its predictor is set up (YoloeVP reuses it: YOLOE.predict copies the model to the device again on every call with
visual prompts, ~95 ms).
"""
import time

import cv2
import numpy as np
import torch

from feature_tracking import column_lefts, region_tops

WEIGHTS = "runs/weights/yoloe-v8s-seg.pt"  # ultralytics downloads it here on first use
IMGSZ = 640  # YOLOE input size (long side, letterboxed)
CONF = 0.25  # YOLOE instances at or above this confidence are kept
BOX = "focus"  # prompt box: "focus" (bounding rectangle of the focus area) or "inside" (largest rectangle inside it)
KEEP_ZONE = None  # None: YOLOE may add in any grid cell; "cells" / "columns": only where focus area is
CUT = "boxes"  # barrier for YOLOE's 4-connection: confirmed obstacle boxes ("boxes"), the flags inside them
CUTS = ("boxes", "box-flags", "flags")  # ("box-flags"), every Sobel / colour flag ("flags"); None: no cut
BOX_COLOR = (0, 140, 255)  # orange: the prompt box in overlays
ZONE_COLOR = (255, 200, 120)  # light blue: grid cells YOLOE may add pixels in


def _device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def _sync(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def mask_bounds(mask):
    """[x1, y1, x2, y2] of a boolean mask (the whole frame when it is empty)."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return [0, 0, mask.shape[1] - 1, mask.shape[0] - 1]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


class YoloeVP:
    """YOLOE-v8-S with a visual prompt: boxes, or one mask. run() returns every matching instance."""

    def __init__(self, device=None, weights=WEIGHTS, imgsz=IMGSZ, fp16=False):
        from ultralytics import YOLOE
        from ultralytics.data.augment import LoadVisualPrompt
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

        class MaskPromptPredictor(YOLOEVPSegPredictor):
            """YOLOEVPSegPredictor whose mask prompts work at inference: ultralytics letterboxes each (H, W) mask into
            (H', W', 1), which LoadVisualPrompt.get_visuals cannot resize; the channel axis is dropped here. Box
            prompts are unchanged."""

            def _process_single_image(self, dst_shape, src_shape, category, bboxes=None, masks=None):
                if (bboxes is None or not len(bboxes)) and masks is not None:
                    m = np.stack([x.reshape(x.shape[:2]) for x in self.pre_transform(list(masks))])
                    m[m == 114] = 0  # letterbox padding
                    return LoadVisualPrompt().get_visuals(category, dst_shape, None, m)
                return super()._process_single_image(dst_shape, src_shape, category, bboxes, masks)

        self.device = device or _device()
        self.model = YOLOE(weights)
        self.predictor_cls = MaskPromptPredictor
        self.imgsz, self.fp16 = imgsz, fp16

    def run(self, frame, boxes=None, conf=0.05, mask=None):
        """frame: BGR; boxes: list of [x1, y1, x2, y2] visual-prompt boxes, all of one class; or mask: one boolean
        frame-size mask as the visual prompt instead (YOLOE embeds the image features under it). Returns {"masks":
        (N, H, W) boolean instance masks, "conf": (N,), "ms"}; the caller keeps instances above its own confidence."""
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        if mask is not None:
            # YOLOE.predict only accepts box prompts, but its predictor takes masks too (letterboxed like the image)
            prompts = {"masks": [mask.astype(np.float32)], "cls": np.zeros(1, int)}
            boxes = [mask_bounds(mask)]  # used only to build the predictor on the first call
        else:
            prompts = {"bboxes": np.array(boxes, np.float32), "cls": np.zeros(len(boxes), int)}
        pred = self.model.predictor
        if not (isinstance(pred, self.predictor_cls) and pred.model is not None and pred.args.conf == conf):
            self.model.predict(frame, visual_prompts={"bboxes": np.array(boxes, np.float32),
                                                      "cls": np.zeros(len(boxes), int)},
                               predictor=self.predictor_cls, imgsz=self.imgsz, conf=conf, device=self.device,
                               half=self.fp16, retina_masks=True, verbose=False)
            pred = self.model.predictor
        # YOLOE.predict re-runs setup_model (a deep copy of the model moved to the device, ~95 ms on MPS) on every call
        # with visual prompts; the predictor it built is reused with only the prompts swapped (identical output)
        pred.set_prompts(prompts)
        r = list(pred(source=frame, stream=False))[0]
        if r.masks is None or len(r.boxes) == 0:
            masks, confs = np.zeros((0, h, w), bool), np.zeros(0)
        else:
            masks = r.masks.data.cpu().numpy() > 0.5
            if masks.shape[1:] != (h, w):
                masks = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                                  for m in masks])
            confs = r.boxes.conf.cpu().numpy()
        _sync(self.device)
        return {"masks": masks, "conf": confs, "ms": 1000 * (time.perf_counter() - t0)}


class YoloeExpand:
    def __init__(self, weights=WEIGHTS, device=None, conf=CONF, box=BOX, keep_zone=KEEP_ZONE, cut=CUT,
                 imgsz=IMGSZ, fp16=False):
        self.vp = YoloeVP(device, weights, imgsz, fp16)
        self.device = self.vp.device
        self.weights = weights
        self.conf = conf  # instances kept at or above this confidence
        self.box = box  # "focus" (bounding rectangle) or "inside" (largest inscribed rectangle)
        self.keep_zone = keep_zone  # None, "cells" or "columns" (focus_zone)
        self.cut = cut  # barrier that cuts YOLOE's connection (SidewalkNavigator.process): CUTS, or None

    def prompt_box(self, focus):
        """The prompt box of a focus area, or None when it is empty."""
        return inscribed_box(focus) if self.box == "inside" else mask_box(focus)

    def expand(self, frame, focus):
        """frame: BGR image; focus: the SegFormer focus area. Returns the expanded focus area as "focus", the original
        as "segformer_focus", YOLOE's kept mask ("yoloe_mask"), the prompt box, the kept instances' confidences, the
        grid cells YOLOE may add in ("yoloe_keep_zone") and "yoloe_ran" (False when there was no prompt)."""
        box = self.prompt_box(focus)
        out = {"focus": focus, "segformer_focus": focus, "yoloe_mask": np.zeros_like(focus), "yoloe_box": box,
               "yoloe_conf": [], "yoloe_keep_zone": None, "yoloe_ran": False}
        if box is None:
            return out
        r = self.vp.run(frame, [box], conf=self.conf)
        mask = r["masks"].any(0) if len(r["masks"]) else np.zeros_like(focus)
        if self.keep_zone:
            keep, out["yoloe_keep_zone"] = focus_zone(focus, self.keep_zone)
            mask = mask & keep
        out.update({"focus": grow(focus, mask), "yoloe_mask": mask, "yoloe_ran": True,
                    "yoloe_conf": [round(float(c), 3) for c in r["conf"]]})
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


def grow(focus, added, blocked=None):
    """The focus area plus the added pixels 4-connected to it. With blocked (e.g. Sobel or colour flags), blocked pixels
    cannot link anything: components are built over (focus | added) minus blocked, and added pixels are kept only in
    components that hold unblocked focus area. Focus pixels are always kept (the checks reject flagged ones later)."""
    link = focus | added
    seed = focus
    if blocked is not None:
        link, seed = link & ~blocked, focus & ~blocked
    n, lab = cv2.connectedComponents(link.astype(np.uint8), connectivity=4)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[seed])] = True
    keep[0] = False
    return focus | (added & keep[lab])


def focus_zone(focus, by="cells"):
    """Where pixels may be added: the feature-tracking grid cells (region x column; by="columns": whole columns) that
    contain at least one focus-area pixel. Returns (boolean mask of that area, list of (region, column) / column
    indices)."""
    h, w = focus.shape
    xs = [int(round(x)) for x in column_lefts(w)] + [w]
    ys = [h] + [int(round(y)) for y in region_tops(h)] if by == "cells" else [h, 0]
    zone, cells = np.zeros_like(focus), []
    for r, (y1, y0) in enumerate(zip(ys, ys[1:])):
        for c, (x0, x1) in enumerate(zip(xs, xs[1:])):
            if y1 > y0 and focus[y0:y1, x0:x1].any():
                zone[y0:y1, x0:x1] = True
                cells.append((r, c) if by == "cells" else c)
    return zone, cells


def inscribed_box(mask, step=4):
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


def mask_box(mask):
    """[x1, y1, x2, y2] bounding box of a boolean mask, or None when it is empty."""
    if not mask.any():
        return None
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return [x, y, x + w - 1, y + h - 1]


def draw_prompt(img, result, scale=1.0, offset=(0, 0)):
    """Draws the YOLOE prompt of a process() result on img: the prompt box orange, and the grid cells / columns YOLOE
    may add pixels in (yoloe_keep_zone) as thin light-blue outlines."""
    if result.get("yoloe_box") is not None:
        x1, y1, x2, y2 = result["yoloe_box"]
        cv2.rectangle(img, (int(offset[0] + x1 * scale), int(offset[1] + y1 * scale)),
                      (int(offset[0] + x2 * scale), int(offset[1] + y2 * scale)), BOX_COLOR, 2, cv2.LINE_AA)
    keep = result.get("yoloe_keep_zone")
    if keep:
        w = (img.shape[1] - offset[0]) / scale
        h = (img.shape[0] - offset[1]) / scale
        xs = column_lefts(w) + [w]
        ys = [h] + region_tops(h)
        for z in keep:
            r, c = z if isinstance(z, (tuple, list)) else (None, z)
            y0, y1 = (0, h) if r is None else (ys[r + 1], ys[r])
            cv2.rectangle(img, (int(offset[0] + xs[c] * scale) + 3, int(offset[1] + y0 * scale) + 3),
                          (int(offset[0] + xs[c + 1] * scale) - 4, int(offset[1] + y1 * scale) - 4),
                          ZONE_COLOR, 1, cv2.LINE_AA)
    return img
