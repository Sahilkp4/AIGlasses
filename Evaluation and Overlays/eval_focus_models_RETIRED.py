"""RETIRED 2026-11-27: uses YOLOE options removed when AI Glasses Model/yoloe_expand.py / AI Glasses Model/yoloe_memory.py were reduced to the adopted logic
(4-connected growth, keep zones, bounding-box and mask prompts, other memory policies); kept for the record, it no longer runs.
Results: Test Results/.

Confident SegFormer focus area + prompted models (focus_models.py) on dataset_flip walk A: which model, given the
SegFormer focus area, marks the labelled sidewalk best, and how fast.

Front end (step 1): SegFormer (sidewalk_system default: B2 ADE20K, 512x512, fp16) with the confidence gate: a pixel
is sidewalk only where the summed softmax of sidewalk + path is above --walk-prob (0.8), bilinearly upsampled from
SegFormer's 1/4 output (SidewalkNavigator.walk_prob, --min-walk-prob). The focus area is its largest 4-connected
region. The current margin front end (top class walkable) is scored alongside.

Prompts (step 2), all built from the confident focus area:
  box     the largest rectangle lying entirely inside the focus area (yoloe_expand.inscribed_box): the largest box that
          holds only labelled sidewalk
  fbox    the focus area's bounding rectangle (mask_box), for comparison (it also covers road, cars, planting)
  points  up to 16 positive points spread over the focus area (sam_expand_RETIRED.sample_points)
Each model gets what it accepts (focus_models.py): DINOv3 seed matching the focus patches (points; negatives: certain
road, or every non-walkable class at P > 0.95), YOLOE-v8-S a box
visual prompt, EfficientSAM3 boxes, points and text. SAM 2 (sam_expand_RETIRED.SamExpand, its default prompts, no
Sobel / colour flag cut since the checks are not run here) is the reference.

Each variant's raw mask (what the model alone calls walkable, prompts included) is scored, and so is the focus area
grown by it as SAM 2's is (yoloe_expand.grow: model pixels 4-connected to the focus area, then "+cells": kept only in
feature-tracking grid cells holding focus area, as yoloe_expand.KEEP_ZONE). Scores against eval_sidewalk.gt_mask at
960x540, pooled over pixels: IoU / P / R, per half, mean frame IoU, and for the grown masks: recovered (labelled
sidewalk outside the margin front end's sidewalk mask that the model added), wrong (added, not labelled). Timing per
frame on the device, synchronised: the model's image pass and each variant's prompt pass.

Runs in a Python >= 3.12 environment with EfficientSAM3 installed (focus_models.py).

  python3 "Evaluation and Overlays/eval_focus_models_RETIRED.py" --limit 10      # smoke test, writes overlays
  python3 "Evaluation and Overlays/eval_focus_models_RETIRED.py"                 # walk A, frames 1-600
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import csv
import glob
import json
import os
import time

import cv2
import numpy as np
import torch

from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
from focus_models import DINO_QUANTILES, DinoSeedMatch, EfficientSam3, YoloeVP, _sync
from sam_expand_RETIRED import SamExpand, sample_points
from yoloe_expand import focus_zone, grow, inscribed_box, mask_box
from sidewalk_system import SidewalkNavigator
from simulate_sidewalk import SRC

OUT = "runs/focus_model_eval"
WALK_PROB = 0.8
N_POINTS = 16
YOLOE_CONFS = (0.1, 0.25)
ES3_SCORES = (0.3, 0.5)
OVERLAY_EVERY = 50


def prf(tp, fp, fn):
    return {"iou": round(tp / max(tp + fp + fn, 1), 4), "p": round(tp / max(tp + fp, 1), 4),
            "r": round(tp / max(tp + fn, 1), 4)}


class Scores:
    def __init__(self, n):
        self.half, self.c = n // 2, {}

    def add(self, name, i, gt, pred, base=None, seg_sidewalk=None, ms=None):
        c = self.c.setdefault(name, {"px": np.zeros((2, 3)), "fiou": {}, "recovered": 0, "wrong": 0, "added": 0,
                                     "ms": [], "empty": 0})
        c["px"][int(i >= self.half)] += [(pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum()]
        u = (pred | gt).sum()
        c["fiou"][i] = (pred & gt).sum() / u if u else 1.0
        c["empty"] += int(not pred.any())
        if base is not None:
            added = pred & ~base
            c["added"] += int(added.sum())
            c["recovered"] += int((added & gt & ~seg_sidewalk).sum())
            c["wrong"] += int((added & ~gt).sum())
        if ms is not None:
            c["ms"].append(ms)

    def summary(self, ref):
        out = {}
        for name, c in self.c.items():
            fi = c["fiou"]
            r = {**prf(*c["px"].sum(0)), "halves": [prf(*c["px"][h])["iou"] for h in (0, 1)],
                 "mean_frame_iou": round(float(np.mean(list(fi.values()))), 4),
                 "better": sum(fi[i] - self.c[ref]["fiou"][i] > 0.02 for i in fi),
                 "worse": sum(self.c[ref]["fiou"][i] - fi[i] > 0.02 for i in fi), "empty_frames": c["empty"]}
            if c["added"]:
                r.update({"added_px": c["added"], "recovered_px": c["recovered"], "wrong_px": c["wrong"]})
            if c["ms"]:
                ms = np.array(c["ms"][1:] or c["ms"])  # first frame: warm-up
                r["ms"] = {"mean": round(float(ms.mean()), 1), "p50": round(float(np.median(ms)), 1),
                           "p95": round(float(np.percentile(ms, 95)), 1)}
            out[name] = r
        return out


def union(masks, scores, thr, shape):
    keep = scores >= thr
    return masks[keep].any(0) if keep.any() else np.zeros(shape, bool)


def overlay(frame, gt, pred, title):
    v = frame.copy()
    v[pred & gt] = (0.5 * v[pred & gt] + (0, 110, 0)).astype(np.uint8)
    v[pred & ~gt] = (0.5 * v[pred & ~gt] + (0, 0, 120)).astype(np.uint8)
    v[~pred & gt] = (0.5 * v[~pred & gt] + (120, 50, 0)).astype(np.uint8)
    cv2.putText(v, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(v, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="frames of walk A (0: all 600)")
    ap.add_argument("--walk-prob", type=float, default=WALK_PROB, help="SegFormer confidence gate")
    ap.add_argument("--models", nargs="+", default=["sam2", "dino", "yoloe", "es3"])
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(f"{args.out}/overlays", exist_ok=True)

    nav = SidewalkNavigator()
    dev = nav.device
    sam = SamExpand(device=dev, flag_break=False) if "sam2" in args.models else None
    dino = DinoSeedMatch(dev) if "dino" in args.models else None
    yoloe = YoloeVP(dev) if "yoloe" in args.models else None
    es3 = EfficientSam3(dev) if "es3" in args.models else None

    paths = sorted(glob.glob(f"{SRC}/*.jpg"))[:600]
    paths = paths[: args.limit] if args.limit else paths
    scores = Scores(len(paths))
    rows, t_start = [], time.time()
    size = (EVAL_H, EVAL_W)
    for i, path in enumerate(paths):
        frame = cv2.resize(cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H))
        gt = gt_mask(path[:-4] + ".json")
        t0 = time.perf_counter()
        with torch.no_grad():
            lg = nav.model(pixel_values=nav._preprocess(frame)).logits
            margin_side = (nav.sidewalk_margin(lg, size) > 0).cpu().numpy()
            pwalk = nav.walk_prob(lg, size).cpu().numpy()
            road = nav.certain_road(lg, size, sam.road_prob if sam else 0.95).cpu().numpy()
            walk95 = nav.class_probs(lg, size, nav._sidewalk_idx, 0.95).cpu().numpy()
            nonwalk = nav.class_probs(lg, size, nav._other_idx, 0.95).cpu().numpy()  # every non-walkable class
        _sync(dev)
        seg_ms = 1000 * (time.perf_counter() - t0)
        side = pwalk > args.walk_prob
        focus = nav._largest_region(side)
        margin_focus = nav._largest_region(margin_side)
        cells = focus_zone(focus, "cells")[0]
        box, fbox = inscribed_box(focus), mask_box(focus)
        pts = sample_points(focus, N_POINTS)
        row = {"frame": i + 1}

        def score(name, pred, ms=None, grown=True):
            scores.add(name, i, gt, pred, ms=ms)
            row[name] = round(float(scores.c[name]["fiou"][i]), 4)
            if grown:
                g = grow(focus, pred)
                scores.add(name + " | grow", i, gt, g, focus, margin_side)
                gc = grow(focus, pred & cells)
                scores.add(name + " | grow+cells", i, gt, gc, focus, margin_side)
                row[name + " | grow+cells"] = round(float(scores.c[name + " | grow+cells"]["fiou"][i]), 4)
                return gc
            return pred

        score("segformer margin focus (current)", margin_focus, seg_ms, grown=False)
        score("segformer margin sidewalk", margin_side, grown=False)
        score(f"segformer P>{args.walk_prob} sidewalk", side, grown=False)
        score(f"segformer P>{args.walk_prob} focus", focus, seg_ms, grown=False)
        show = {"focus P>0.8": focus}
        empty = np.zeros_like(focus)

        if sam:  # reference: current default prompts on the confident focus area (no flag cut)
            t = time.perf_counter()
            r = sam.expand(frame, focus, road, focus & walk95, box=box)
            _sync(dev)
            ms = 1000 * (time.perf_counter() - t) if r["sam_iou"] is not None else None
            score("sam2 default", r["sam_mask"], ms)  # the mask is already clipped to cells (KEEP_ZONE)
            show["sam2"] = r["focus"]
        if dino:
            r = dino.run(frame, focus, road)
            for q in DINO_QUANTILES:
                score(f"dino pos-only q{q}", empty if r["pos"] is None else r["pos"] >= r["thr"][q],
                      r["ms"] if q == DINO_QUANTILES[0] else None)
            pn = empty if r["pos"] is None else r["pos"] > r["neg"] if r["neg"] is not None else r["pos"] >= r["thr"][0.1]
            score("dino pos-vs-road", pn)  # negatives: certain road only
            r = dino.run(frame, focus, nonwalk)
            pn = empty if r["pos"] is None else r["pos"] > r["neg"] if r["neg"] is not None else r["pos"] >= r["thr"][0.1]
            show["dino pos-vs-nonwalk"] = score("dino pos-vs-nonwalk", pn, r["ms"])
        if yoloe:
            for bname, b in (("box", box), ("fbox", fbox)):
                if b is None:
                    for c in YOLOE_CONFS:
                        score(f"yoloe {bname} conf{c}", empty)
                    continue
                r = yoloe.run(frame, [b])
                for c in YOLOE_CONFS:
                    g = score(f"yoloe {bname} conf{c}", union(r["masks"], r["conf"], c, focus.shape),
                              r["ms"] if c == YOLOE_CONFS[0] else None)
                if bname == "box":
                    show["yoloe box"] = g
        if es3:
            state, enc_ms = es3.embed(frame)
            variants = {"box": dict(boxes=[box] if box else []), "fbox": dict(boxes=[fbox] if fbox else []),
                        "points": dict(points=pts), "box+points": dict(boxes=[box] if box else [], points=pts),
                        "text": dict(text="sidewalk"), "box+text": dict(boxes=[box] if box else [], text="sidewalk")}
            for vname, kw in variants.items():
                if not kw.get("boxes", True) and not kw.get("points", True) and not kw.get("text"):
                    for s in ES3_SCORES:
                        score(f"es3 {vname} s{s}", empty)
                    continue
                r = es3.run(state, **kw)
                for s in ES3_SCORES:
                    g = score(f"es3 {vname} s{s}", union(r["masks"], r["scores"], s, focus.shape),
                              enc_ms + r["ms"] if s == ES3_SCORES[0] else None)
                    if vname == "box" and s == ES3_SCORES[0]:
                        show["es3 box"] = g
        rows.append(row)
        if i % OVERLAY_EVERY == 0:
            tiles = [overlay(frame, gt, m, f"{k}  IoU {(m & gt).sum() / max((m | gt).sum(), 1):.2f}")
                     for k, m in show.items()]
            tiles += [np.zeros_like(frame)] * (-len(tiles) % 3)
            grid = np.vstack([np.hstack(tiles[j:j + 3]) for j in range(0, len(tiles), 3)])
            cv2.imwrite(f"{args.out}/overlays/{i + 1:06d}.jpg", cv2.resize(grid, None, fx=0.5, fy=0.5),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(paths)} frames, {time.time() - t_start:.0f}s", flush=True)

    summary = scores.summary(f"segformer P>{args.walk_prob} focus")
    json.dump({"frames": len(paths), "walk_prob": args.walk_prob, "device": str(dev), "variants": summary},
              open(f"{args.out}/summary.json", "w"), indent=1, default=lambda o: o.item())
    with open(f"{args.out}/per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'variant':40s} {'IoU':>6s} {'P':>6s} {'R':>6s} {'halves':>13s} {'frIoU':>6s} {'+/-':>8s} "
          f"{'rec Mpx':>7s} {'wrong':>6s} {'ms mean/p95':>12s}")
    for name, r in summary.items():
        ms = f"{r['ms']['mean']:6.1f}/{r['ms']['p95']:<6.1f}" if "ms" in r else ""
        rec = f"{r['recovered_px'] / 1e6:7.3f} {r['wrong_px'] / 1e6:6.3f}" if "recovered_px" in r else " " * 14
        print(f"{name:40s} {r['iou']:6.4f} {r['p']:6.3f} {r['r']:6.3f} {r['halves'][0]:6.3f}/{r['halves'][1]:<6.3f} "
              f"{r['mean_frame_iou']:6.3f} {r['better']:3d}/{r['worse']:<4d} {rec} {ms}")
    print(f"\nOutputs in {args.out}/ (summary.json, per_frame.csv, overlays/)")


if __name__ == "__main__":
    main()
