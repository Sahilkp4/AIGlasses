"""Checks whether the front-end comparison (compare_front_ends.py) is skewed by the different class definitions of
Cityscapes (SegFormer-B5, Mask2Former, PIDNet) and ADE20K (the user's SegFormer-B2), against dataset_flip's labels.

dataset_flip labels are Cityscapes-like (sidewalk, road, vegetation, building, sky, car, pole, rider, bus, truck) with
no crosswalk, kerb, path or terrain label; GT sidewalk is the sidewalk polygons minus occluders (eval_sidewalk.gt_mask).
Reads runs/front_end_comparison/<variant>/results.npz and summary.json and writes class_skew.json and class_skew.md:

  1. Where the errors fall. False positives by GT category (live final mask and front end only); false negatives of
     the front end by its own native class at the pixel (Cityscapes road / terrain / ..., ADE road / path / grass ...),
     so a naming disagreement (GT sidewalk called terrain or path) is told apart from a real error (called road).
  2. Boundary-tolerant score: live and front-end IoU / F1 leaving out a +-BAND_PX band around the GT sidewalk
     boundary, which removes the kerb-line convention.
  3. Class-mapping sensitivity: each front end re-scored (processed frames, no lag) with other "walkable" sets from its
     own taxonomy (Cityscapes sidewalk vs sidewalk+terrain; ADE sidewalk+path vs sidewalk vs sidewalk+path+earth+grass).
     The user's live mask uses the 0.8 confidence gate, not argmax, so its argmax rows are compared with its own argmax
     default row, not with the gated mask.
  4. Verdict: not skewed if the live IoU and F1 rankings are unchanged under (2), the front-end ranking is unchanged
     under each model's best mapping in (3), and no model's IoU moves by more than MAX_SHIFT.

  python3 "Evaluation and Overlays/check_class_skew.py"
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import glob
import json
import os
import re

import cv2
import numpy as np

from compare_front_ends import N_FRAMES, OUT, VARIANTS
from eval_sidewalk import EVAL_H, EVAL_W, OCCLUDERS, gt_mask
from simulate_sidewalk import SRC

BAND_PX = 5
MAX_SHIFT = 0.03
CATEGORIES = ["unlabelled", "sidewalk", "road", "vegetation", "building", "sky", "object", "other"]
BASE_TO_CAT = {"sidewalk": 1, "road": 2, "vegetation": 3, "tree": 3, "building": 4, "sky": 5}
MAPPINGS = {  # alternative walkable sets per taxonomy; the first is the one the live run used
    "cityscapes": [("sidewalk",), ("sidewalk", "terrain"), ("sidewalk", "road")],
    "ade20k": [("sidewalk", "path"), ("sidewalk",), ("sidewalk", "path", "earth", "grass"), ("sidewalk", "path", "road")],
}
# Counting road as walkable would let a model route into traffic, so it is not a fair alternative definition; these
# rows only show how much of a model's miss is sidewalk it called road. They never count as a model's best mapping.
DIAGNOSTIC = {"sidewalk+road", "sidewalk+path+road"}


def gt_categories(json_path):
    """Per-pixel GT category at EVAL_W x EVAL_H. Painted in the order: other classes (label order), sidewalk, then
    occluders, so (map == 1) equals eval_sidewalk.gt_mask."""
    d = json.load(open(json_path))
    sx, sy = EVAL_W / d["imageWidth"], EVAL_H / d["imageHeight"]
    out = np.zeros((EVAL_H, EVAL_W), np.uint8)
    shapes = [(re.sub(r"(_\d+|\d+)$", "", s["label"]), np.round(np.array(s["points"]) * [sx, sy]).astype(np.int32))
              for s in d["shapes"]]
    for base, pts in shapes:
        if base != "sidewalk" and base not in OCCLUDERS:
            cv2.fillPoly(out, [pts], BASE_TO_CAT.get(base, 7))
    for base, pts in shapes:
        if base == "sidewalk":
            cv2.fillPoly(out, [pts], 1)
    for base, pts in shapes:
        if base in OCCLUDERS:
            cv2.fillPoly(out, [pts], 6)
    return out


def unpack(p):
    return np.unpackbits(p, count=EVAL_W * EVAL_H).reshape(EVAL_H, EVAL_W).astype(bool)


def score(c):
    tp, fp, fn = (int(v) for v in c)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"iou": round(tp / max(tp + fp + fn, 1), 4), "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / max(p + r, 1e-9), 4)}


def counts(pred, gt, keep=None):
    if keep is not None:
        pred, gt = pred & keep, gt & keep
    return np.array([(pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum()], np.int64)


def full_res(cm):
    return cm if cm.shape == (EVAL_H, EVAL_W) else cv2.resize(cm, (EVAL_W, EVAL_H), interpolation=cv2.INTER_NEAREST)


def ranking(d, key):
    return [v for v, _ in sorted(d.items(), key=lambda kv: -kv[1][key])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    paths = sorted(glob.glob(f"{SRC}/*.jpg"))
    comp = f"{args.out}/comparison.json"  # the models in the folder's main comparison, in its order
    listed = [c["variant"] for c in json.load(open(comp))] if os.path.exists(comp) else VARIANTS
    variants = [v for v in listed if os.path.exists(f"{args.out}/{v}/results.npz")]
    n = json.load(open(f"{args.out}/{variants[0]}/summary.json"))["frames"]
    paths = paths[:n]
    print(f"Rasterising GT categories for {n} frames...")
    cats = np.stack([gt_categories(p[:-4] + ".json") for p in paths])
    gts = cats == 1
    assert all(np.array_equal(gts[i], gt_mask(paths[i][:-4] + ".json")) for i in range(0, n, max(n // 10, 1))), \
        "GT category map disagrees with eval_sidewalk.gt_mask"
    band = np.stack([cv2.dilate(cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)),
                                np.ones((2 * BAND_PX + 1, 2 * BAND_PX + 1), np.uint8)) > 0 for g in gts])
    keep = ~band

    report = {"frames": n, "band_px": BAND_PX, "max_shift": MAX_SHIFT,
              "gt_pixels_by_category": {CATEGORIES[k]: int((cats == k).sum()) for k in range(len(CATEGORIES))},
              "variants": {}}
    for v in variants:
        z = np.load(f"{args.out}/{v}/results.npz")
        s = json.load(open(f"{args.out}/{v}/summary.json"))
        proc, live_from = z["processed"], z["live_from"]
        final = {f: unpack(m) for f, m in zip(proc, z["final"])}
        front = {f: unpack(m) for f, m in zip(proc, z["sidewalk"])}
        classes = s.get("classes")
        has_cm = z["class_maps"].size > 0
        cms = {f: full_res(c) for f, c in zip(proc, z["class_maps"])} if has_cm else {}

        # live, as evaluate_walk scores it: frame i with the result of frame live_from[i] (empty before the first)
        c_live, c_live_trim = np.zeros(3, np.int64), np.zeros(3, np.int64)
        fp_live = np.zeros(len(CATEGORIES), np.int64)
        for i in range(n):
            pred = final[live_from[i]] if live_from[i] >= 0 else np.zeros_like(gts[i])
            c_live += counts(pred, gts[i])
            c_live_trim += counts(pred, gts[i], keep[i])
            fp_live += np.bincount(cats[i][pred & ~gts[i]], minlength=len(CATEGORIES))
        c_fe, c_fe_trim = np.zeros(3, np.int64), np.zeros(3, np.int64)
        fp_fe = np.zeros(len(CATEGORIES), np.int64)
        fn_native = np.zeros(len(classes) if classes else 0, np.int64)
        for f in proc:
            c_fe += counts(front[f], gts[f])
            c_fe_trim += counts(front[f], gts[f], keep[f])
            fp_fe += np.bincount(cats[f][front[f] & ~gts[f]], minlength=len(CATEGORIES))
            if has_cm:
                fn_native += np.bincount(cms[f][gts[f] & ~front[f]], minlength=len(classes))[: len(classes)]
        assert fp_live.sum() == c_live[1] and fp_fe.sum() == c_fe[1], "FP breakdown does not add up"
        if has_cm:
            assert fn_native.sum() == c_fe[2], "FN breakdown does not add up"
        r = {"label": s["label"], "live": score(c_live), "live_boundary_trimmed": score(c_live_trim),
             "front_end": score(c_fe), "front_end_boundary_trimmed": score(c_fe_trim),
             "live_fp_px_by_gt_category": {CATEGORIES[k]: int(x) for k, x in enumerate(fp_live) if x},
             "front_end_fp_px_by_gt_category": {CATEGORIES[k]: int(x) for k, x in enumerate(fp_fe) if x},
             "front_end_fn_px": int(c_fe[2])}
        if has_cm:
            order = np.argsort(-fn_native)
            r["front_end_fn_px_by_native_class"] = {classes[k]: int(fn_native[k]) for k in order if fn_native[k]}
            taxonomy = "ade20k" if "path" in classes else "cityscapes"
            r["taxonomy"] = taxonomy
            maps = {}
            for walk in MAPPINGS[taxonomy]:
                ids = [classes.index(c) for c in walk]
                c = np.zeros(3, np.int64)
                for f in proc:
                    c += counts(np.isin(cms[f], ids), gts[f])
                maps["+".join(walk)] = score(c)
            r["mapping_sensitivity_front_end"] = maps
            default = "+".join(MAPPINGS[taxonomy][0])
            best = max((k for k in maps if k not in DIAGNOSTIC), key=lambda k: maps[k]["iou"])
            r["best_mapping"] = best
            r["best_mapping_shift_iou"] = round(maps[best]["iou"] - maps[default]["iou"], 4)
        report["variants"][v] = r

    V = report["variants"]
    live_rank = {"iou": ranking({v: V[v]["live"] for v in V}, "iou"),
                 "f1": ranking({v: V[v]["live"] for v in V}, "f1")}
    trim_rank = {"iou": ranking({v: V[v]["live_boundary_trimmed"] for v in V}, "iou"),
                 "f1": ranking({v: V[v]["live_boundary_trimmed"] for v in V}, "f1")}
    fe_default = {v: V[v]["front_end"] for v in V}
    fe_best = {v: (V[v]["front_end"] if "best_mapping" not in V[v] else
                   {"iou": V[v]["front_end"]["iou"] + V[v]["best_mapping_shift_iou"]}) for v in V}
    shifts = {v: V[v].get("best_mapping_shift_iou", 0.0) for v in V}
    trim_shift = {v: round(V[v]["live_boundary_trimmed"]["iou"] - V[v]["live"]["iou"], 4) for v in V}
    checks = {
        "live_iou_rank_unchanged_by_boundary_trim": live_rank["iou"] == trim_rank["iou"],
        "live_f1_rank_unchanged_by_boundary_trim": live_rank["f1"] == trim_rank["f1"],
        "front_end_rank_unchanged_by_best_mapping": ranking(fe_default, "iou") == ranking(fe_best, "iou"),
        "no_mapping_shift_over_max": all(abs(x) <= MAX_SHIFT for x in shifts.values()),
    }
    report.update({"live_rank": live_rank, "live_rank_boundary_trimmed": trim_rank,
                   "front_end_rank": ranking(fe_default, "iou"), "front_end_rank_best_mapping": ranking(fe_best, "iou"),
                   "mapping_shift_iou": shifts, "boundary_trim_shift_live_iou": trim_shift, "checks": checks,
                   "skewed": not all(checks.values())})
    json.dump(report, open(f"{args.out}/class_skew.json", "w"), indent=2)

    L = [f"# Class-definition skew check: front-end comparison, frames 1-{n}", "",
         f"**Verdict: {'POSSIBLY SKEWED, see the failed checks' if report['skewed'] else 'not skewed'}.**", ""]
    L += [f"- {'pass' if ok else 'FAIL'}: {k.replace('_', ' ')}" for k, ok in checks.items()]
    L += ["", f"Live IoU ranking: {' > '.join(live_rank['iou'])}",
          f"Live IoU ranking, boundary trimmed (+-{BAND_PX} px): {' > '.join(trim_rank['iou'])}",
          f"Front-end ranking: {' > '.join(report['front_end_rank'])}",
          f"Front-end ranking, each model's best mapping: {' > '.join(report['front_end_rank_best_mapping'])}", "",
          "## Boundary-tolerant scores", "",
          "| model | live IoU | trimmed | live F1 | trimmed | front end IoU | trimmed |", "|---|---|---|---|---|---|---|"]
    for v, r in V.items():
        L.append(f"| {r['label']} | {r['live']['iou']:.3f} | {r['live_boundary_trimmed']['iou']:.3f} | "
                 f"{r['live']['f1']:.3f} | {r['live_boundary_trimmed']['f1']:.3f} | {r['front_end']['iou']:.3f} | "
                 f"{r['front_end_boundary_trimmed']['iou']:.3f} |")
    L += ["", "## Class-mapping sensitivity (front end only, processed frames, argmax)", "",
          "| model | mapping | IoU | P | R |", "|---|---|---|---|---|"]
    for v, r in V.items():
        for k, m in r.get("mapping_sensitivity_front_end", {}).items():
            tag = (" (live setting)" if k == "+".join(MAPPINGS[r["taxonomy"]][0]) else
                   " (diagnostic only, not a fair definition)" if k in DIAGNOSTIC else "")
            L.append(f"| {r['label']} | {k}{tag} | "
                     f"{m['iou']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} |")
    L += ["", "## Where the errors fall", "",
          "False positives (pixels) by GT label, live final mask; front-end false negatives by the model's own class.", ""]
    for v, r in V.items():
        fp = r["live_fp_px_by_gt_category"]
        tot = max(sum(fp.values()), 1)
        L.append(f"- **{r['label']}** FP: " + ", ".join(f"{k} {100 * x / tot:.0f}%" for k, x in
                                                        sorted(fp.items(), key=lambda kv: -kv[1])))
        if "front_end_fn_px_by_native_class" in r:
            fn = r["front_end_fn_px_by_native_class"]
            tot = max(r["front_end_fn_px"], 1)
            L.append(f"  FN called: " + ", ".join(f"{k} {100 * x / tot:.0f}%" for k, x in list(fn.items())[:6]))
    open(f"{args.out}/class_skew.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
