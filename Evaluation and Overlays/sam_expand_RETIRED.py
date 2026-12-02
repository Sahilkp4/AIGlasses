"""RETIRED 2026-11-22: replaced by the YOLOE expansion (AI Glasses Model/yoloe_expand.py) after the focus model tests (Test
Results/Focus Model Test Summary.md). Not used by AI Glasses Model/sidewalk_system.py; kept to reproduce past results
(eval_sam_prompts_RETIRED.py, eval_focus_models_RETIRED.py --models sam2). The description below is the logic as it was.

SAM 2 expansion of the focus area: SAM 2 recovers sidewalk SegFormer missed, and the focus area grows by what SAM
marks as the same surface, unless a Sobel or colour flag cuts it off.

Runs right after segmentation in sidewalk_system.SidewalkNavigator, before the Sobel and colour checks, tracking and
navigation, which all run on the expanded focus area. Every prompt pixel and the box are SegFormer walkable surface or
confidently non-walkable; none is placed on uncertain ground. Default logic (chosen 2026-11-21 on dataset_flip frames
1-600, Test Results/SAM Prompt Test Summary.md):

  1. Box (BOX = "inside", inscribed_box): the largest axis-aligned rectangle lying entirely inside the focus area (the
     largest region SegFormer labels sidewalk or path).
  2. Positive points (sample_points, N_POS): only on focus-area pixels whose summed walkable softmax is above POS_PROB.
     Each point set is spread over its mask on a GRID x GRID grid of its bounding box: in each cell the pixel deepest
     inside the mask (largest distance transform), after eroding the mask by POINT_ERODE; the deepest cells are kept.
  3. Negative points (N_NEG): only on pixels whose summed softmax over every non-walkable class is above ROAD_PROB
     (NEG_CLASSES = "non-walkable"), and only in feature-tracking grid columns (feature_tracking.column_lefts) holding
     no focus area, no positive point and no part of the box (NEG_ZONE, negative_zone). When the focus area touches
     every column there are no negatives.
  4. SAM 2 (transformers Sam2Model, facebook/sam2.1-hiera-tiny) runs once per frame on the whole frame, with all
     prompts as one object and multimask_output=False.
  5. SAM's mask is kept only in feature-tracking grid cells (region x column) that already hold focus area (KEEP_ZONE,
     focus_zone). Clipping SAM's output beat keeping SAM from seeing those cells (cropping or blacking out its input):
     SAM resizes every input to 1024x1024, so neither saves time, and both labelled worse.
  6. Expansion (grow): the focus area plus every SAM pixel 4-connected to it. With FLAG_BREAK, the Sobel and colour
     checks first score the candidate area (focus | SAM); flagged pixels cannot link anything, whether or not they are
     in a confirmed obstacle box, so SAM pixels joined to the focus area only through flags are dropped
     (SidewalkNavigator.process; the checks then run again on the result).

The SegFormer sidewalk mask is not changed. The checks learn their references from focus & sidewalk, so SAM-added
pixels are scored (like holes) but never feed a reference; navigation may route over them (the "walkable" mask,
sidewalk | expanded focus). Every step can be switched off or changed (sidewalk_system.add_sam_args); the earlier
logic (positives over the whole focus area, negatives on certain road, no box, no grid limits, no flags) is
--sam-box none --sam-pos-prob 0 --sam-neg-classes road --sam-neg-zone none --sam-keep-zone none --no-sam-flag-break.

Measured on dataset_flip frames at 960x540 on MPS: the SAM stage takes ~120-135 ms per frame in fp16 (the image
encoder ~110 ms of it); the flag cut adds ~12 ms. fp16 and fp32 masks differ in 0.009% of pixels, so fp16 is the
default on a GPU as for SegFormer.

Other prompt options (tested in eval_sam_prompts.py, off by default): a box around the positive-point source or the
whole focus area (mask_box), negatives in free grid cells instead of columns, keeping SAM from seeing cells without
focus area (input_zone), and a polygon mask prompt: SAM 2's box prompt is an axis-aligned rectangle only, so
walkable_polygon() builds the polygon around the confident walkable pixels minus everything SegFormer does not label
sidewalk, and expand() passes it as SAM's mask prompt (input_masks at SAM's 256x256 mask size, +MASK_LOGIT inside,
-MASK_LOGIT outside). embed() lets several prompts share one image-encoder run.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import cv2
import numpy as np
import torch
from transformers import Sam2Model, Sam2Processor

from feature_tracking import column_lefts, region_tops

MODEL = "facebook/sam2.1-hiera-tiny"
N_POS = 16  # positive points at most, from the focus area
N_NEG = 8  # negative points at most
GRID = 4  # points are spread on a GRID x GRID grid over each mask's bounding box
POINT_ERODE = 15  # points stay this deep inside their mask (sobel_texture.REFERENCE_ERODE)
ROAD_PROB = 0.95  # summed softmax of the negative classes above which a pixel may hold a negative point
POS_PROB = 0.95  # summed walkable softmax above which a focus pixel may hold a positive point
BOX = "inside"  # box prompt: the largest rectangle inside the focus area (inscribed_box)
NEG_CLASSES = ("non-walkable",)  # negative points' classes: every class but the walkable ones
NEG_ZONE = "columns"  # negatives only in grid columns free of focus area, positive points and box
KEEP_ZONE = "cells"  # SAM's mask kept only in grid cells holding focus area
FLAG_BREAK = True  # Sobel / colour flags cut SAM's 4-connection to the focus area
MASK_LOGIT = 10.0  # mask-prompt logit inside (+) and outside (-) the walkable polygon
POLY_EPS = 2.0  # polygon simplification (cv2.approxPolyDP) in pixels


def walkable_polygon(confident, sidewalk, eps=POLY_EPS):
    """The polygon prompt region: each outer contour of the confident walkable pixels, filled (so it connects them and
    closes gaps between them), minus every pixel SegFormer does not label sidewalk. Returns (region mask, outer contours
    as lists of [x, y] for drawing)."""
    m = confident.astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [cv2.approxPolyDP(c, eps, True) for c in contours]
    filled = np.zeros_like(m)
    cv2.fillPoly(filled, contours, 1)
    return filled.astype(bool) & sidewalk, [c[:, 0].tolist() for c in contours]


def sample_points(mask, n, grid=GRID, erode=POINT_ERODE):
    """Up to n [x, y] points spread over a boolean mask: in each cell of a grid x grid split of its bounding box, the
    pixel deepest inside the mask (eroded by erode; the plain mask if erosion empties it). Deepest first."""
    if n <= 0 or not mask.any():
        return []
    m = mask.astype(np.uint8)
    if erode > 1:
        eroded = cv2.erode(m, np.ones((erode, erode), np.uint8))
        if eroded.any():
            m = eroded
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    x, y, w, h = cv2.boundingRect(m)
    xs = np.linspace(x, x + w, grid + 1).round().astype(int)
    ys = np.linspace(y, y + h, grid + 1).round().astype(int)
    found = []
    for y0, y1 in zip(ys, ys[1:]):
        for x0, x1 in zip(xs, xs[1:]):
            cell = dist[y0:y1, x0:x1]
            if cell.size and cell.max() > 0:
                cy, cx = np.unravel_index(int(np.argmax(cell)), cell.shape)
                found.append((float(cell[cy, cx]), [int(x0 + cx), int(y0 + cy)]))
    found.sort(key=lambda f: -f[0])
    return [p for _, p in found[:n]]


class SamExpand:
    def __init__(self, model=MODEL, device=None, fp16=None, n_pos=N_POS, n_neg=N_NEG, road_prob=ROAD_PROB,
                 neg_classes=NEG_CLASSES, pos_prob=POS_PROB, box=BOX, mask_prompt=False, neg_zone=NEG_ZONE,
                 keep_zone=KEEP_ZONE, input_zone=None, flag_break=FLAG_BREAK):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model_name = model
        self.n_pos, self.n_neg, self.road_prob = n_pos, n_neg, road_prob
        # Prompt options read by SidewalkNavigator.process and expand (defaults: the logic described above; None /
        # False switches a step off)
        self.neg_classes = tuple(neg_classes) if neg_classes else None  # classes whose summed softmax > road_prob
        # give the negative points (None: sidewalk_system.ROAD)
        self.pos_prob = pos_prob  # positives only where the walkable classes' summed softmax > pos_prob (None: all of
        # the focus area)
        self.box = box  # box prompt: None / False (none), "points" or True (around the positive-point source: focus
        # area, or its confident part), "focus" (around the whole focus area)
        self.mask_prompt = mask_prompt  # also prompt walkable_polygon() of that source as SAM's mask prompt
        self.neg_zone = neg_zone  # None (negatives anywhere in their mask), "columns" or "cells": only in grid columns
        # / cells holding no focus area, positive point or box (negative_zone)
        self.keep_zone = keep_zone  # None (SAM may add anywhere) or "cells" / "columns": SAM's mask is kept only in
        # grid cells / columns that already contain focus area (focus_zone)
        self.input_zone = input_zone  # None, "crop" or "blackout": SAM does not see grid cells without focus area
        self.flag_break = flag_break  # Sobel / colour flags break SAM's connection to the focus area (grow)
        self.processor = Sam2Processor.from_pretrained(model)
        self.model = Sam2Model.from_pretrained(model).to(self.device).eval()
        if fp16 is None:  # as SidewalkNavigator: half precision on a GPU only
            fp16 = str(self.device).startswith(("mps", "cuda"))
        self.dtype = torch.float16 if fp16 else torch.float32
        if fp16:
            self.model = self.model.half()

    def embed(self, frame):
        """SAM 2 image embeddings of a BGR frame and its original size, so several prompts can share one encoder run."""
        x = self.processor(images=np.ascontiguousarray(frame[:, :, ::-1]), return_tensors="pt")
        with torch.no_grad():
            emb = self.model.get_image_embeddings(x["pixel_values"].to(self.device, self.dtype))
        return emb, x["original_sizes"]

    def sam_mask(self, frame, points, labels, box=None, embedding=None, region=None):
        """SAM 2 mask (boolean, frame size) for one object prompted by points ([x, y]) and labels (1 / 0), a box
        ([x1, y1, x2, y2]) and/or a region (boolean frame-size mask, given as the mask prompt), and its predicted IoU.
        embedding, from embed(frame), skips the image encoder."""
        prompt = {}
        if points:
            prompt.update(input_points=[[points]], input_labels=[[labels]])
        if box is not None:
            prompt["input_boxes"] = [[list(box)]]
        if embedding is None:
            x = self.processor(images=np.ascontiguousarray(frame[:, :, ::-1]), return_tensors="pt", **prompt)
        else:
            x = self.processor(original_sizes=embedding[1], return_tensors="pt", **prompt)
        sizes = x["original_sizes"]
        x = {k: v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device) for k, v in x.items()
             if k != "original_sizes" or embedding is None}
        if embedding is not None:
            x["image_embeddings"] = embedding[0]
        if region is not None:
            small = cv2.resize(region.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) > 0.5
            logits = np.where(small, MASK_LOGIT, -MASK_LOGIT).astype(np.float32)
            x["input_masks"] = torch.from_numpy(logits)[None, None].to(self.device, self.dtype)
        with torch.no_grad():
            out = self.model(**x, multimask_output=False)
        mask = self.processor.post_process_masks(out.pred_masks.float().cpu(), sizes)[0][0, 0]
        return mask.numpy().astype(bool), float(out.iou_scores.float().flatten()[0])

    def expand(self, frame, focus, road, pos_mask=None, neg_mask=None, box=None, embedding=None, region=None,
               polygon=None, neg_zone=None, keep_zone=None, input_zone=None):
        """frame: BGR image; focus: the SegFormer focus area; road: certain-road mask (boolean masks). Returns the
        expanded focus area as "focus", the original as "segformer_focus", SAM's mask, the prompt points and box and
        SAM's predicted IoU (None when SAM did not run: no prompt).
        pos_mask / neg_mask (default focus / road) are where positive / negative points are sampled; pass an empty
        mask for no points of that kind. box ([x1, y1, x2, y2], e.g. mask_box(...)) is an extra box prompt; region
        (e.g. walkable_polygon(...)[0]) an extra mask prompt, with polygon its outline for drawing. embedding, from
        embed(frame), reuses one encoder run. neg_zone ("columns" / "cells", default self.neg_zone) keeps negatives to
        the grid columns / cells free of focus area, positive points and box (negative_zone). keep_zone ("cells" /
        "columns", default self.keep_zone) keeps SAM's mask only in grid cells / columns holding focus area.
        input_zone ("crop" / "blackout", default self.input_zone) keeps SAM from seeing the grid cells without focus
        area: SAM runs on the bounding rectangle of the focus cells (prompts outside it are dropped), or on the frame
        with the other cells set to black; embedding is then not used.
        "focus" is grown by the SAM pixels 4-connected to it (grow); SidewalkNavigator regrows it with the Sobel and
        colour flags as barriers when SamExpand.flag_break is set."""
        pos = sample_points(focus if pos_mask is None else pos_mask, self.n_pos)
        neg_src = road if neg_mask is None else neg_mask
        neg_zone = neg_zone or self.neg_zone
        zone_cells = None
        if neg_zone and neg_src is not None:
            zone, zone_cells = negative_zone(focus, pos, box, neg_zone)
            neg_src = neg_src & zone
        neg = sample_points(neg_src, self.n_neg) if neg_src is not None else []
        out = {"focus": focus, "segformer_focus": focus, "sam_mask": np.zeros_like(focus), "sam_points": pos,
               "sam_neg_points": neg, "sam_box": box, "sam_polygon": polygon, "sam_neg_zone": zone_cells, "sam_keep_zone": None,
               "sam_iou": None}
        if region is not None and not region.any():
            region = None
        if not pos and box is None and region is None:
            return out
        input_zone = input_zone or self.input_zone
        if input_zone:
            sam, iou = self._zoned_mask(frame, focus, pos, neg, box, input_zone)
        else:
            sam, iou = self.sam_mask(frame, pos + neg, [1] * len(pos) + [0] * len(neg), box, embedding, region)
        keep_zone = keep_zone or self.keep_zone
        if keep_zone:
            keep, out["sam_keep_zone"] = focus_zone(focus, keep_zone)
            sam = sam & keep
        out.update({"focus": grow(focus, sam), "sam_mask": sam, "sam_iou": round(iou, 3)})
        return out

    def _zoned_mask(self, frame, focus, pos, neg, box, how):
        """SAM mask with SAM kept from the grid cells holding no focus area (input_zone of expand)."""
        zone, _ = focus_zone(focus, "cells")
        if how == "blackout":
            img = frame.copy()
            img[~zone] = 0
            return self.sam_mask(img, pos + neg, [1] * len(pos) + [0] * len(neg), box)
        x, y, w, h = cv2.boundingRect(zone.astype(np.uint8))  # crop to the focus cells' bounding rectangle
        inside = lambda p: x <= p[0] < x + w and y <= p[1] < y + h
        pts = [[p[0] - x, p[1] - y] for p in pos if inside(p)]
        npts = [[p[0] - x, p[1] - y] for p in neg if inside(p)]
        b = None if box is None else [box[0] - x, box[1] - y, box[2] - x, box[3] - y]
        if not pts and b is None:
            return np.zeros_like(focus), 0.0
        crop, iou = self.sam_mask(frame[y:y + h, x:x + w], pts + npts, [1] * len(pts) + [0] * len(npts), b)
        sam = np.zeros_like(focus)
        sam[y:y + h, x:x + w] = crop
        return sam, iou


def grow(focus, sam, blocked=None):
    """The focus area plus the SAM pixels 4-connected to it. With blocked (e.g. Sobel or colour flags), blocked pixels
    cannot link anything: components are built over (focus | sam) minus blocked, and SAM pixels are kept only in
    components that hold unblocked focus area. Focus pixels are always kept (the checks reject flagged ones later)."""
    link = focus | sam
    seed = focus
    if blocked is not None:
        link, seed = link & ~blocked, focus & ~blocked
    n, lab = cv2.connectedComponents(link.astype(np.uint8), connectivity=4)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[seed])] = True
    keep[0] = False
    return focus | (sam & keep[lab])


def negative_zone(focus, pos_points, box, by="columns"):
    """Where negative points may go: the feature-tracking grid columns (feature_tracking.column_lefts; by="cells":
    its region x column cells, region_tops) that contain no focus-area pixel, no positive point and no part of the
    box. Returns (boolean mask of the allowed area, list of allowed (column) or (region, column) indices)."""
    h, w = focus.shape
    xs = [int(round(x)) for x in column_lefts(w)] + [w]
    ys = [h] + [int(round(y)) for y in region_tops(h)] if by == "cells" else [h, 0]
    blocked = focus.copy()
    for x, y in pos_points:
        blocked[min(max(int(y), 0), h - 1), min(max(int(x), 0), w - 1)] = True
    if box is not None:
        x1, y1, x2, y2 = box
        blocked[y1:y2 + 1, x1:x2 + 1] = True
    allowed, cells = np.zeros_like(focus), []
    for r, (y1, y0) in enumerate(zip(ys, ys[1:])):  # region rows y0..y1, bottom up
        for c, (x0, x1) in enumerate(zip(xs, xs[1:])):
            if y1 > y0 and not blocked[y0:y1, x0:x1].any():
                allowed[y0:y1, x0:x1] = True
                cells.append((r, c) if by == "cells" else c)
    return allowed, cells


def focus_zone(focus, by="cells"):
    """Where SAM may add pixels: the feature-tracking grid cells (region x column; by="columns": whole columns) that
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


def draw_points(img, result, scale=1.0, offset=(0, 0)):
    """Draws the SAM prompts of a process() result on img: positive points green, negative red, box and polygon
    orange, the grid columns / cells negatives were allowed in (sam_neg_zone) as thin red outlines, and those SAM
    may add pixels in (sam_keep_zone) as thin light-blue outlines."""
    for key, colour in (("sam_points", (0, 255, 0)), ("sam_neg_points", (0, 0, 255))):
        for x, y in result.get(key, []):
            c = (int(offset[0] + x * scale), int(offset[1] + y * scale))
            cv2.circle(img, c, 4, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, c, 3, colour, -1, cv2.LINE_AA)
    if result.get("sam_box") is not None:
        x1, y1, x2, y2 = result["sam_box"]
        cv2.rectangle(img, (int(offset[0] + x1 * scale), int(offset[1] + y1 * scale)),
                      (int(offset[0] + x2 * scale), int(offset[1] + y2 * scale)), (0, 140, 255), 2, cv2.LINE_AA)
    zone = result.get("sam_neg_zone")
    if zone:  # grid columns / cells negatives were allowed in: thin red outline
        w = (img.shape[1] - offset[0]) / scale
        h = (img.shape[0] - offset[1]) / scale
        xs = column_lefts(w) + [w]
        ys = [h] + region_tops(h)
        for z in zone:
            r, c = z if isinstance(z, (tuple, list)) else (None, z)
            y0, y1 = (0, h) if r is None else (ys[r + 1], ys[r])
            cv2.rectangle(img, (int(offset[0] + xs[c] * scale) + 1, int(offset[1] + y0 * scale) + 1),
                          (int(offset[0] + xs[c + 1] * scale) - 2, int(offset[1] + y1 * scale) - 2),
                          (0, 0, 255), 1, cv2.LINE_AA)
    keep = result.get("sam_keep_zone")
    if keep:  # grid cells / columns SAM may add pixels in: thin light-blue outline
        w = (img.shape[1] - offset[0]) / scale
        h = (img.shape[0] - offset[1]) / scale
        xs = column_lefts(w) + [w]
        ys = [h] + region_tops(h)
        for z in keep:
            r, c = z if isinstance(z, (tuple, list)) else (None, z)
            y0, y1 = (0, h) if r is None else (ys[r + 1], ys[r])
            cv2.rectangle(img, (int(offset[0] + xs[c] * scale) + 3, int(offset[1] + y0 * scale) + 3),
                          (int(offset[0] + xs[c + 1] * scale) - 4, int(offset[1] + y1 * scale) - 4),
                          (255, 200, 120), 1, cv2.LINE_AA)
    for poly in result.get("sam_polygon") or []:
        pts = (np.asarray(poly, np.float32) * scale + offset).round().astype(np.int32)
        cv2.polylines(img, [pts], True, (0, 140, 255), 2, cv2.LINE_AA)
    return img
