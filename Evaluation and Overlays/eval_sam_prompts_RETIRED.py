"""RETIRED 2026-11-22 with the SAM 2 expansion (sam_expand_RETIRED.py), replaced by YOLOE (AI Glasses Model/yoloe_expand.py). Runs the
margin front end (min_walk_prob=None) as it did, to reproduce Test Results/SAM Prompt Test Summary_RETIRED.md.

SAM 2 prompt variants on dataset_flip walk A: which way of prompting SAM 2 labels walkable pixels best.

Every frame is run once through SegFormer (sidewalk_system.SidewalkNavigator, default front end) and once through the
SAM 2 image encoder (SamExpand.embed); each variant then runs only SAM's prompt decoder on the shared embedding, so all
variants see identical logits and embeddings. Class confidence is the summed softmax of a class set at SegFormer's 1/4
output resolution, thresholded and nearest-upsampled (as sidewalk_system.certain_road).

Variants (each changes one thing against "current", the default sam_expand.py prompting):
  segformer        SegFormer focus area, no SAM
  current          + positives from the focus area, negatives from certain road (road P > ROAD_PROB)
  T1 neg_<p>       negatives from confident confusable non-walkable classes (--confusable, summed P > p)
  T2 focus_wide    focus area built from the wider walkable set (--walkable-wide), no SAM
  T2 pos_<p>       that wider focus area; positives only where the wider walkable set has summed P > p; current negatives
  T3 box_<p>       box prompt around confident walkable pixels (sidewalk, path; P > p) in the focus area, no points
  T3 boxneg_<p>    + T1 negatives at the same p
  T3 boxpts_<p>    + positives from the same confident walkable pixels

Primary score, what SAM 2 is for: the labelled sidewalk SAM adds that SegFormer missed. Every pixel SAM adds to the
focus area is one of
  recovered    labelled sidewalk that SegFormer did not label sidewalk at all (the gain SAM is there for)
  relabelled   labelled sidewalk that SegFormer labelled sidewalk outside the focus area (SAM connects it)
  wrong        not labelled sidewalk
recovery = recovered / all labelled sidewalk SegFormer missed; addition precision = (recovered + relabelled) / added.

--set box (default) runs the box variants: the box is the bounding rectangle of the focus area (the largest connected
region SegFormer labels sidewalk), with no points, positives only (from the focus area, or from its confident part),
or positives and the current road negatives; and ibox, the largest rectangle entirely inside the focus area
(sam_expand.inscribed_box), with positives on confident walkable focus pixels and no negatives; with segformer, current and T3 boxpts_0.8 for reference.
--set tests runs the three tests below.
--set zone runs the current logic (inside box, positives where walkable P > 0.95, negatives on non-walkable P > 0.95
in grid columns free of focus area, points and box) with: SAM's mask clipped to grid cells holding focus area
(keepcells), Sobel / colour flags breaking SAM's 4-connection to the focus area (flags; the checks at their defaults,
scored over focus | SAM and the user's forward box as in the live pipeline), both, and SAM kept from seeing the cells
without focus area (crop: its input cropped to their bounding rectangle, then clipped; blackout: those cells black).
Its ms column is the whole SAM stage per frame: image encoder, decoder and, with flags, the extra check run.

Also scored against eval_sidewalk.gt_mask at 960x540, pooled over pixels: IoU/P/R of the focus area and of the walkable
mask (sidewalk | focus, what navigation routes over); also per half of the walk, mean per-frame IoU, frames better or
worse than current by more than 0.02 IoU, pixels SAM added (on / off label), prompt counts and decoder time.
Step 0 (class statistics, in the summary): SegFormer's top class on labelled sidewalk, on pixels current SAM adds
off label, and on unlabelled pixels whose runner-up class is walkable. Class sets chosen from these statistics are
scored on the same frames; the two halves are reported separately to show how stable a gain is.

  python3 "Evaluation and Overlays/eval_sam_prompts_RETIRED.py" --limit 20        # smoke test (also checks the cached path against SamExpand.expand)
  python3 "Evaluation and Overlays/eval_sam_prompts_RETIRED.py"            # walk A, frames 1-600
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import csv
import glob
import json
import os
import time
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
import navigation
from color_difference import ColorDifference
from sam_expand_RETIRED import ROAD_PROB, SamExpand, grow, inscribed_box, mask_box
from sobel_texture import SobelTexture
from sidewalk_system import ADE20K_WALKABLE, ROAD, SidewalkNavigator
from simulate_sidewalk import SRC

OUT = "runs/sam_prompt_eval"
CONFUSABLE = ("road", "grass", "earth", "field", "sand", "dirt track", "land", "runway", "step", "stairs")
WALKABLE_WIDE = ("sidewalk", "path", "floor")
PROBS = (0.8, 0.9, 0.95)
BETTER = 0.02  # per-frame IoU change counted as better / worse


def prf(tp, fp, fn):
    return {"iou": round(tp / max(tp + fp + fn, 1), 4), "p": round(tp / max(tp + fp, 1), 4),
            "r": round(tp / max(tp + fn, 1), 4)}


class Scores:
    def __init__(self, n_frames):
        self.half = n_frames // 2
        self.c = {}

    def add(self, name, i, gt, focus, walkable, added, n_pos, n_neg, ms, seg_sidewalk):
        c = self.c.setdefault(name, {"focus": np.zeros((2, 3)), "walkable": np.zeros((2, 3)), "frame_iou": {},
                                     "added_on": 0, "added_off": 0, "recovered": 0, "relabelled": 0, "pos": [],
                                     "neg": [], "ms": [], "no_prompt": 0})
        h = int(i >= self.half)
        for key, m in (("focus", focus), ("walkable", walkable)):
            c[key][h] += [(m & gt).sum(), (m & ~gt).sum(), (~m & gt).sum()]
        u = (focus | gt).sum()
        c["frame_iou"][i] = (focus & gt).sum() / u if u else 1.0
        if added is not None:
            c["added_on"] += int((added & gt).sum())
            c["added_off"] += int((added & ~gt).sum())
            c["recovered"] += int((added & gt & ~seg_sidewalk).sum())
            c["relabelled"] += int((added & gt & seg_sidewalk).sum())
            c["pos"].append(n_pos)
            c["neg"].append(n_neg)
            c["no_prompt"] += ms is None
            if ms is not None:
                c["ms"].append(ms)

    def summary(self, missed):
        """missed: labelled sidewalk pixels SegFormer did not label sidewalk, over all frames."""
        out = {}
        ref = self.c["current"]["frame_iou"]
        for name, c in self.c.items():
            row = {}
            for key in ("focus", "walkable"):
                row[key] = prf(*c[key].sum(0))
                row[key + "_halves"] = [prf(*c[key][h])["iou"] for h in (0, 1)]
            fi = c["frame_iou"]
            row["mean_frame_iou"] = round(float(np.mean(list(fi.values()))), 4)
            row["better"] = sum(fi[i] - ref[i] > BETTER for i in fi)
            row["worse"] = sum(ref[i] - fi[i] > BETTER for i in fi)
            if c["pos"]:
                added = c["added_on"] + c["added_off"]
                row.update({"recovered_px": c["recovered"], "relabelled_px": c["relabelled"],
                            "wrong_px": c["added_off"], "recovery": round(c["recovered"] / max(missed, 1), 4),
                            "addition_precision": round(c["added_on"] / max(added, 1), 4),
                            "sam_added_on_label_px": c["added_on"], "sam_added_off_label_px": c["added_off"],
                            "mean_pos": round(float(np.mean(c["pos"])), 1), "mean_neg": round(float(np.mean(c["neg"])), 1),
                            "no_prompt_frames": c["no_prompt"], "frames_with_neg": int(np.sum(np.array(c["neg"]) > 0)),
                            "decoder_ms": round(float(np.mean(c["ms"])), 1) if c["ms"] else None})
            out[name] = row
        return out


def ids(names, id2name):
    by_name = {v: int(k) for k, v in id2name.items()}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise SystemExit(f"not ADE20K classes: {missing}")
    return [by_name[n] for n in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="frames of walk A (0: all 600)")
    ap.add_argument("--confusable", nargs="+", default=CONFUSABLE, help="confusable non-walkable classes (test 1)")
    ap.add_argument("--walkable-wide", nargs="+", default=WALKABLE_WIDE, help="wider walkable set (test 2)")
    ap.add_argument("--probs", type=float, nargs="+", default=PROBS, help="confidence thresholds swept")
    ap.add_argument("--set", choices=("box", "tests", "zone"), default="box", help="variants to run (see the docstring)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sobel, color = SobelTexture(), ColorDifference()
    nav = SidewalkNavigator(min_walk_prob=None)  # front end as it was: B2 ADE20K, 512x512, fp16, margin method
    # the earlier logic as the base ("current"): every variant sets its own prompts and limits
    sam = SamExpand(device=nav.device, neg_classes=None, pos_prob=None, box=None, neg_zone=None, keep_zone=None,
                    flag_break=False)
    id2name = nav.model.config.id2label
    n_cls = nav.model.config.num_labels
    narrow = ids(ADE20K_WALKABLE, id2name)
    wide = ids(args.walkable_wide, id2name)
    conf_ids = ids(args.confusable, id2name)
    other_n = [i for i in range(n_cls) if i not in narrow]
    road_ids = ids([n for n in ROAD if n in {v for v in id2name.values()}], id2name)
    dev = nav.device

    def margin(lg, walk, size):
        other = [i for i in range(n_cls) if i not in walk]
        m = lg[:, walk].amax(1, keepdim=True) - lg[:, other].amax(1, keepdim=True)
        return (F.interpolate(m, size=size, mode="bilinear", align_corners=False)[0, 0] > 0).cpu().numpy()

    def confident(probs, cls, p, size):
        m = (probs[:, cls].sum(1, keepdim=True) > p).float()
        return (F.interpolate(m, size=size, mode="nearest")[0, 0] > 0).cpu().numpy()

    paths = sorted(glob.glob(f"{SRC}/*.jpg"))[:600]
    if args.limit:
        paths = paths[: args.limit]
    scores = Scores(len(paths))
    stats = {"gt_sidewalk": Counter(), "sam_added_off_label": Counter(), "off_label_runner_up_walkable": Counter()}
    rows = []
    missed = 0
    checked = 0
    t_start = time.time()
    for i, path in enumerate(paths):
        frame = cv2.resize(cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H))
        gt = gt_mask(path[:-4] + ".json")
        size = (EVAL_H, EVAL_W)
        with torch.no_grad():
            lg = nav.model(pixel_values=nav._preprocess(frame)).logits.float()
            probs = torch.softmax(lg, 1)
            top2 = lg.topk(2, 1).indices
            cls = F.interpolate(top2.float(), size=size, mode="nearest")[0].cpu().numpy().astype(int)
            side_n, side_w = margin(lg, narrow, size), margin(lg, wide, size)
            road = confident(probs, road_ids, ROAD_PROB, size)
            conf_neg = {p: confident(probs, conf_ids, p, size) for p in args.probs}
            walk_n = {p: confident(probs, narrow, p, size) for p in args.probs}
            walk_w = {p: confident(probs, wide, p, size) for p in args.probs}
            non_walk = {p: confident(probs, other_n, p, size) for p in args.probs}  # summed non-walkable P > p
        focus_n, focus_w = nav._largest_region(side_n), nav._largest_region(side_w)
        t_enc = time.perf_counter()
        emb = sam.embed(frame)
        if dev == "mps":
            torch.mps.synchronize()
        enc_ms = 1000 * (time.perf_counter() - t_enc)
        corridor = navigation.user_corridor(EVAL_H, EVAL_W)
        missed += int((gt & ~side_n).sum())

        def run(name, sidewalk, focus, pos_mask=None, neg_mask=None, box=None, no_sam=False, neg_zone=None,
                keep_zone=None, input_zone=None, flags=False):
            if no_sam:
                scores.add(name, i, gt, focus, sidewalk | focus, None, 0, 0, None, side_n)
                return focus
            t = time.perf_counter()
            r = sam.expand(frame, focus, road, pos_mask, neg_mask, box, emb, neg_zone=neg_zone, keep_zone=keep_zone,
                           input_zone=input_zone)
            if flags and r["sam_iou"] is not None:
                cand = focus | r["sam_mask"]
                flagged = (sobel.verify(frame, sidewalk, cand, corridor)["anomaly"]
                           | color.verify(frame, sidewalk, cand, corridor)["color_anomaly"])
                r["focus"] = grow(focus, r["sam_mask"], flagged & cand)
            ms = 1000 * (time.perf_counter() - t) if r["sam_iou"] is not None else None
            if ms is not None and args.set == "zone" and not input_zone:
                ms += enc_ms  # cached embedding: count the shared encoder run
            scores.add(name, i, gt, r["focus"], sidewalk | r["focus"], r["focus"] & ~focus,
                       len(r["sam_points"]), len(r["sam_neg_points"]), ms, side_n)
            return r

        row = {"frame": i + 1}
        empty = np.zeros_like(focus_n)
        run("segformer", side_n, focus_n, no_sam=True)
        cur = run("current", side_n, focus_n)
        if checked < 3 and cur["sam_iou"] is not None:  # the cached-embedding path must match SamExpand as used live
            live = sam.expand(frame, focus_n, road)
            assert (live["focus"] == cur["focus"]).mean() > 0.9999, "cached embedding differs from SamExpand.expand"
            checked += 1
        added = cur["focus"] & ~focus_n & ~gt
        stats["gt_sidewalk"].update(cls[0][gt].tolist())
        stats["sam_added_off_label"].update(cls[0][added].tolist())
        runner_up = np.isin(cls[1], narrow) & ~gt & ~np.isin(cls[0], narrow)
        stats["off_label_runner_up_walkable"].update(cls[0][runner_up].tolist())
        if args.set == "box":
            fbox = mask_box(focus_n)
            p = 0.8  # the earlier best (test 3), for reference
            walk_n.setdefault(p, focus_n & False)
            run("T3 boxpts_0.8", side_n, focus_n, pos_mask=focus_n & walk_n[p], neg_mask=conf_neg[p],
                box=mask_box(focus_n & walk_n[p]))
            run("fbox", side_n, focus_n, pos_mask=empty, neg_mask=empty, box=fbox)
            run("fbox_pos", side_n, focus_n, neg_mask=empty, box=fbox)
            run("fbox_pos_roadneg", side_n, focus_n, box=fbox)
            ibox = inscribed_box(focus_n)  # largest rectangle entirely inside the focus area
            for q in args.probs:  # + positives on confident walkable pixels in the focus area, no negatives
                run(f"ibox_pos_{q}", side_n, focus_n, pos_mask=focus_n & walk_n[q], neg_mask=empty, box=ibox)
            q = 0.95  # inside box + positives (P > 0.95), + negatives on confident non-walkable pixels (P > p) in
            for p in args.probs:  # grid columns (or cells) free of focus area, positive points and box
                for zone in ("columns", "cells"):
                    run(f"ibox_pos_neg{zone[:-1]}_{p}", side_n, focus_n, pos_mask=focus_n & walk_n[q],
                        neg_mask=non_walk[p], box=ibox, neg_zone=zone)
            run("ibox_pos_negcolumn_0.95_keepcells", side_n, focus_n, pos_mask=focus_n & walk_n[q],
                neg_mask=non_walk[0.95], box=ibox, neg_zone="columns", keep_zone="cells")
            for p in args.probs:
                run(f"fbox_pos_{p}", side_n, focus_n, pos_mask=focus_n & walk_n[p], neg_mask=empty, box=fbox)
        if args.set == "zone":
            ibox, q = inscribed_box(focus_n), 0.95
            base = dict(pos_mask=focus_n & walk_n[q], neg_mask=non_walk[q], box=ibox, neg_zone="columns")
            run("base (no limit)", side_n, focus_n, **base)
            run("keepcells", side_n, focus_n, keep_zone="cells", **base)
            run("flags", side_n, focus_n, flags=True, **base)
            run("keepcells+flags", side_n, focus_n, keep_zone="cells", flags=True, **base)
            run("crop+flags", side_n, focus_n, input_zone="crop", keep_zone="cells", flags=True, **base)
            run("blackout+flags", side_n, focus_n, input_zone="blackout", flags=True, **base)
        if args.set == "tests":
            run("T2 focus_wide", side_w, focus_w, no_sam=True)
        for p in (args.probs if args.set == "tests" else ()):
            run(f"T1 neg_{p}", side_n, focus_n, neg_mask=conf_neg[p])
            run(f"T2 pos_{p}", side_w, focus_w, pos_mask=focus_w & walk_w[p])
            conf_walk = focus_n & walk_n[p]
            box = mask_box(conf_walk)
            run(f"T3 box_{p}", side_n, focus_n, pos_mask=empty, neg_mask=empty, box=box)
            run(f"T3 boxneg_{p}", side_n, focus_n, pos_mask=empty, neg_mask=conf_neg[p], box=box)
            run(f"T3 boxpts_{p}", side_n, focus_n, pos_mask=conf_walk, neg_mask=conf_neg[p], box=box)
        for name, c in scores.c.items():
            row[name] = round(float(c["frame_iou"][i]), 4)
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(paths)} frames, {time.time() - t_start:.0f}s", flush=True)

    summary = scores.summary(missed)
    total = {k: sum(v.values()) for k, v in stats.items()}
    step0 = {k: [(id2name[int(c)], round(n / max(total[k], 1), 4)) for c, n in v.most_common(15)]
             for k, v in stats.items()}
    out = {"frames": len(paths), "segformer_missed_px": missed, "confusable": list(args.confusable), "walkable_wide": list(args.walkable_wide),
           "probs": list(args.probs), "step0_top_class_share": step0, "variants": summary,
           "note": "class sets were chosen from the same frames they are scored on; see the per-half IoU"}
    json.dump(out, open(f"{args.out}/summary.json", "w"), indent=1, default=lambda o: o.item())
    with open(f"{args.out}/per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nStep 0: SegFormer top class (share of pixels)")
    for k, v in step0.items():
        print(f"  {k}: " + ", ".join(f"{n} {s:.3f}" for n, s in v[:10]))
    print(f"\nLabelled sidewalk SegFormer missed: {missed / 1e6:.2f} Mpx over {len(paths)} frames")
    print(f"\n{'variant':22s} {'recovered':>9s} {'recovery':>8s} {'relab':>6s} {'wrong':>6s} {'add P':>6s}  (Mpx)"
          f"  frames with negatives")
    for name, r in summary.items():
        if "recovered_px" in r:
            print(f"{name:22s} {r['recovered_px'] / 1e6:9.3f} {r['recovery']:8.3f} {r['relabelled_px'] / 1e6:6.3f} "
                  f"{r['wrong_px'] / 1e6:6.3f} {r['addition_precision']:6.3f}        {r['frames_with_neg']}")
    print(f"\n{'variant':22s} {'focus IoU':>9s} {'P':>6s} {'R':>6s} {'halves':>13s} {'walk IoU':>8s} "
          f"{'fr IoU':>6s} {'+/-':>7s} {'added on/off Mpx':>16s} {'pos/neg':>9s} {'ms':>5s}")
    for name, r in summary.items():
        f_, wk = r["focus"], r["walkable"]
        extra = ""
        if "mean_pos" in r:
            extra = (f" {r['sam_added_on_label_px'] / 1e6:7.2f}/{r['sam_added_off_label_px'] / 1e6:<8.2f}"
                     f" {r['mean_pos']:4.1f}/{r['mean_neg']:<4.1f} {r['decoder_ms'] or 0:5.1f}")
        print(f"{name:22s} {f_['iou']:9.4f} {f_['p']:6.3f} {f_['r']:6.3f} "
              f"{r['focus_halves'][0]:6.3f}/{r['focus_halves'][1]:<6.3f} {wk['iou']:8.4f} {r['mean_frame_iou']:6.3f} "
              f"{r['better']:3d}/{r['worse']:<3d}{extra}")
    print(f"\nOutputs in {args.out}/ (summary.json, per_frame.csv)")


if __name__ == "__main__":
    main()
