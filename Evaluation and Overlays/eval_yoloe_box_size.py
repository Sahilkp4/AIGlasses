"""Does the size of a YOLOE prompt box matter? Square boxes of several sizes, fully inside the SegFormer focus area, each
used alone as a one-class visual prompt (no memory, conf 0.05), on dataset_flip walk A (every 15th frame of 1-600).

YOLOE reads a box prompt as a mask at 1/8 of its 640-px input (LoadVisualPrompt), so one prompt cell is ~12 px of the
960x540 frame: the sides tested, 12 / 24 / 36 / 48 / 72 / 96 / 144 px, are 1 / 2 / 3 / 4 / 6 / 8 / 12 cells. Per size,
up to 4 positions per frame where the square fits inside the focus area, spread from the nearest to the farthest
(quantiles of their height). The reference is today's prompt, the largest rectangle inside the focus area
(yoloe_expand.inscribed_box).

Per box: the top instance confidence and the number of instances, labelled sidewalk / wrong pixels its matches add
outside the focus area, the cosine of its embedding to the reference's, and YOLOE ms. Stills: for a few frames, the same
centre (the reference box's) at several sizes, with the box (orange), its matches against the labels (green correct,
red not labelled, blue labelled but missed) and the focus area (yellow).

Writes runs/yoloe_box_size/summary.json, per_box.csv, table.md, stills/.

  python3 "Evaluation and Overlays/eval_yoloe_box_size.py"
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import csv
import glob
import json
import os

import cv2
import numpy as np

from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
from overlay_draw import header, outline, wash, WHITE, YELLOW
from sidewalk_system import SidewalkNavigator
from simulate_sidewalk import SRC
from yoloe_expand import YoloeVP, inscribed_box

OUT = "runs/yoloe_box_size"
SIZES = (12, 24, 36, 48, 72, 96, 144)
STILL_SIZES = (12, 24, 48, 96)
STILL_FRAMES = (31, 61, 151, 251, 451, 551)
CONF = 0.05
ORANGE = (0, 140, 255)


def fits(focus, s):
    """Top-left corners (x, y) where an s x s square lies fully inside focus."""
    ii = cv2.integral(focus.astype(np.uint8))
    h, w = focus.shape
    if s > h or s > w:
        return np.zeros((0, 2), int)
    tot = ii[s:, s:] - ii[:-s, s:] - ii[s:, :-s] + ii[:-s, :-s]  # (h-s+1, w-s+1)
    ys, xs = np.nonzero(tot == s * s)
    return np.stack([xs, ys], 1)


def spread(corners, s, n=4):
    """Up to n corners spread from near (bottom) to far (top): quantiles of their centre height, centred in x."""
    if not len(corners):
        return []
    yc = corners[:, 1] + s / 2
    picks = []
    for q in np.linspace(0, 1, n):
        t = np.quantile(yc, q)
        row = corners[np.abs(yc - t) <= 2]
        xc = row[:, 0] + s / 2
        c = row[np.argmin(np.abs(xc - np.median(xc)))]
        if not any(abs(c[0] - p[0]) < s and abs(c[1] - p[1]) < s for p in picks):
            picks.append(c)
    return [[int(x), int(y), int(x) + s - 1, int(y) + s - 1] for x, y in picks]


def centred(focus, cx, cy, s):
    """The s x s box centred on (cx, cy), or None when it is not fully inside focus."""
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    if x0 < 0 or y0 < 0 or x0 + s > focus.shape[1] or y0 + s > focus.shape[0]:
        return None
    return [x0, y0, x0 + s - 1, y0 + s - 1] if focus[y0:y0 + s, x0:x0 + s].all() else None


def score(vp, frame, focus, gt, box):
    r = vp.run(frame, [box], conf=CONF)
    union = r["masks"].any(0) if len(r["masks"]) else np.zeros_like(focus)
    add = union & ~focus
    return {"top_conf": float(r["conf"].max()) if len(r["conf"]) else 0.0, "instances": int(len(r["conf"])),
            "add_side": int((add & gt).sum()), "add_wrong": int((add & ~gt).sum()), "ms": r["ms"],
            "emb": r["embedding"], "union": union}


def main():
    os.makedirs(f"{OUT}/stills", exist_ok=True)
    nav = SidewalkNavigator()
    vp = YoloeVP(nav.device)
    paths = sorted(glob.glob(f"{SRC}/*.jpg"))[:600]
    rows = []
    for i in range(0, 600, 15):
        frame = cv2.resize(cv2.imread(paths[i], cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H))
        focus = nav._largest_region(nav.segment(frame))
        ref = inscribed_box(focus)
        if ref is None:
            continue
        gt = gt_mask(paths[i][:-4] + ".json")
        ys = np.nonzero(focus)[0]
        y_near, y_far = ys.max(), ys.min()
        R = score(vp, frame, focus, gt, ref)
        ref_side = min(ref[2] - ref[0] + 1, ref[3] - ref[1] + 1)
        rows.append({"frame": i + 1, "size": "ref", "side": ref_side, "box": ref, "depth": 0.0, "cos_ref": 1.0,
                     **{k: v for k, v in R.items() if k not in ("emb", "union")}})
        for s in SIZES:
            for b in spread(fits(focus, s), s):
                r = score(vp, frame, focus, gt, b)
                depth = (y_near - (b[1] + b[3]) / 2) / max(y_near - y_far, 1)  # 0 nearest .. 1 farthest in the focus area
                rows.append({"frame": i + 1, "size": s, "side": s, "box": b, "depth": round(float(depth), 3),
                             "cos_ref": round(float(r["emb"] @ R["emb"]), 4),
                             **{k: v for k, v in r.items() if k not in ("emb", "union")}})
        if i + 1 in STILL_FRAMES:  # same centre, several sizes
            cx, cy = (ref[0] + ref[2]) / 2, (ref[1] + ref[3]) / 2
            tiles = []
            for s in STILL_SIZES + ("ref",):
                b = ref if s == "ref" else centred(focus, cx, cy, s)
                if b is None:
                    continue
                r = R if s == "ref" else score(vp, frame, focus, gt, b)
                v = wash(frame, r["union"] | focus, gt)
                outline(v, gt, WHITE, 1)
                outline(v, focus, YELLOW, 2)
                cv2.rectangle(v, tuple(b[:2]), tuple(b[2:]), ORANGE, 3)
                cos = 1.0 if s == "ref" else float(r["emb"] @ R["emb"])
                header(v, [f"frame {i + 1}  box {'largest (today)' if s == 'ref' else f'{s}x{s} px'}",
                           f"top conf {r['top_conf']:.2f}  {r['instances']} matches  cos to today's {cos:.2f}",
                           f"adds {r['add_side'] // 1000}k sidewalk / {r['add_wrong'] // 1000}k wrong"])
                tiles.append(cv2.resize(v, (EVAL_W // 2, EVAL_H // 2), interpolation=cv2.INTER_AREA))
            while len(tiles) % 3:
                tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(f"{OUT}/stills/frame_{i + 1:04d}.jpg",
                        np.vstack([np.hstack(tiles[j:j + 3]) for j in range(0, len(tiles), 3)]),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"frame {i + 1}: ref {ref_side}px, {sum(r['frame'] == i + 1 for r in rows)} boxes", flush=True)

    with open(f"{OUT}/per_box.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary, lines = {}, ["| box | boxes | matched (any instance) | top conf mean | instances | sidewalk / wrong added per box (kpx) "
                          "| added precision | cos to today's box | near half / far half: sidewalk per box (kpx) | ms |",
                          "|" + "---|" * 10]
    for key in ("ref",) + SIZES:
        R = [r for r in rows if r["size"] == key]
        if not R:
            continue
        side, wrong = np.array([r["add_side"] for r in R]), np.array([r["add_wrong"] for r in R])
        near = [r["add_side"] for r in R if r["depth"] < 0.5]
        far = [r["add_side"] for r in R if r["depth"] >= 0.5]
        s = {"boxes": len(R), "matched_frac": round(float(np.mean([r["instances"] > 0 for r in R])), 3),
             "top_conf": round(float(np.mean([r["top_conf"] for r in R])), 3),
             "instances": round(float(np.mean([r["instances"] for r in R])), 2),
             "add_side_kpx": round(float(side.mean()) / 1e3, 1), "add_wrong_kpx": round(float(wrong.mean()) / 1e3, 1),
             "added_precision": round(float(side.sum() / max(side.sum() + wrong.sum(), 1)), 3),
             "cos_ref": round(float(np.mean([r["cos_ref"] for r in R])), 3),
             "near_side_kpx": round(float(np.mean(near)) / 1e3, 1) if near else None,
             "far_side_kpx": round(float(np.mean(far)) / 1e3, 1) if far else None,
             "ms": round(float(np.median([r["ms"] for r in R])), 1)}
        summary[str(key)] = s
        name = "largest (today)" if key == "ref" else f"{key} px ({key / 12:g} cells)"
        lines.append(f"| {name} | {s['boxes']} | {100 * s['matched_frac']:.0f}% | {s['top_conf']:.2f} | {s['instances']} | "
                     f"{s['add_side_kpx']} / {s['add_wrong_kpx']} | {s['added_precision']:.2f} | {s['cos_ref']:.2f} | "
                     f"{s['near_side_kpx']} / {s['far_side_kpx']} | {s['ms']} |")
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
    open(f"{OUT}/table.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
