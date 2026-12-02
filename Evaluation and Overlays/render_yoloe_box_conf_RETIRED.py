"""RETIRED 2026-11-27: uses YOLOE options removed when AI Glasses Model/yoloe_expand.py / AI Glasses Model/yoloe_memory.py were reduced to the adopted logic
(4-connected growth, keep zones, bounding-box and mask prompts, other memory policies); kept for the record, it no longer runs.
Results: Test Results/.

Overlays of four YOLOE prompt settings through the full pipeline on dataset_flip walk A (frames 1-600):

  prompt box  "focus"   the focus area's bounding rectangle (current default; also covers road, cars, planting)
              "inside"  the largest rectangle lying entirely inside the focus area: every pixel in it is SegFormer
                        confident sidewalk (walkable P > 0.8), none from outside (yoloe_expand.inscribed_box)
  cutoff      0.25 (current default) and 0.05 (ultralytics' visual-prompt default)

Four SidewalkNavigators with sidewalk_system's defaults (only --yoloe-box / --yoloe-conf changed; built by
eval_yoloe_embeddings_pipeline.default_pipeline) run nav.process on the same frames in order at 960x540, every frame (no
real-time dropping). Each tile shows the pipeline's final focus area (after the confirmed-box cut) against the labels:
green = labelled sidewalk marked, red = marked but not labelled, blue = labelled but missed; SegFormer's focus area is
outlined yellow, the labels white, the prompt box orange. The header gives the variant, the frame IoU, the running
pooled IoU, the kept YOLOE instances and YOLOE's time.

Writes to --out: grid_<first>-<last>.mp4 (2 x 2: rows box focus / inside, columns conf 0.25 / 0.05), one mp4 per
variant, stills/ (the grid every --still-every frames), per_frame.csv, summary.json.

  python3 render_yoloe_box_conf.py                   # walk A frames 1-600
  python3 render_yoloe_box_conf.py --last 60         # smoke test
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np

from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
from eval_yoloe_embeddings_pipeline import default_pipeline
from overlay_draw import ORANGE, WHITE, YELLOW, draw_box, header, outline, wash
from simulate_sidewalk import SRC

OUT = "runs/yoloe_box_conf_overlay"
FPS = 2.0  # dataset_flip frames are about one walking step apart (simulate_sidewalk.FPS)
VARIANTS = [("focus", 0.25), ("focus", 0.05), ("inside", 0.25), ("inside", 0.05)]  # grid order: row-major
LABEL = {"focus": "bounding box (current)", "inside": "inside box (SegFormer-only pixels)"}


def name(box, conf):
    return f"{box}_conf{conf:g}"


def legend(img):
    items = [((0, 170, 0), "labelled, marked"), ((0, 0, 200), "marked, not labelled"),
             ((200, 80, 0), "labelled, missed"), (YELLOW, "SegFormer focus"), (WHITE, "labels"), (ORANGE, "prompt box")]
    x, y = 10, img.shape[0] - 14
    for c, t in items:
        cv2.rectangle(img, (x, y - 12), (x + 14, y + 2), c, -1)
        cv2.putText(img, t, (x + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (x + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        x += 34 + 9 * len(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=600, help="last frame, at most 600 (walk A)")
    ap.add_argument("--still-every", type=int, default=50)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    a.last = min(a.last, 600)
    os.makedirs(f"{a.out}/stills", exist_ok=True)
    paths = sorted(glob.glob(f"{SRC}/*.jpg"))[a.first - 1: a.last]

    navs = {}
    for box, conf in VARIANTS:
        nav, args = default_pipeline(["--yoloe-box", box, "--yoloe-conf", str(conf)])
        assert nav.yoloe.box == box and nav.yoloe.conf == conf
        navs[name(box, conf)] = nav
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    span = f"{a.first}-{a.last}"
    grid_w = cv2.VideoWriter(f"{a.out}/grid_{span}.mp4", fourcc, FPS, (2 * EVAL_W, 2 * EVAL_H))
    single = {n: cv2.VideoWriter(f"{a.out}/{n}_{span}.mp4", fourcc, FPS, (EVAL_W, EVAL_H)) for n in navs}

    acc = {n: np.zeros(3) for n in ["segformer"] + list(navs)}
    fiou = {n: [] for n in acc}
    extra = {n: {"added_sidewalk": 0, "added_wrong": 0, "cut": 0, "instances": 0, "kept_nothing": 0,
                 "no_prompt": 0, "ms": []} for n in navs}
    rows = []
    for k, p in enumerate(paths):
        fr = a.first + k
        frame = cv2.resize(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H))
        gt = gt_mask(p[:-4] + ".json")
        row = {"frame": fr}
        tiles = []
        for n, nav in navs.items():
            r = nav.process(frame, k)
            seg, final = r["segformer_focus"], r["focus"]
            if n == name(*VARIANTS[0]):  # SegFormer's focus is the same for every variant
                tp, fp, fn = (seg & gt).sum(), (seg & ~gt).sum(), (~seg & gt).sum()
                acc["segformer"] += (tp, fp, fn)
                fiou["segformer"].append(tp / max(tp + fp + fn, 1))
                row["segformer_iou"] = round(float(fiou["segformer"][-1]), 4)
            tp, fp, fn = (final & gt).sum(), (final & ~gt).sum(), (~final & gt).sum()
            acc[n] += (tp, fp, fn)
            fi = tp / max(tp + fp + fn, 1)
            fiou[n].append(fi)
            add = final & ~seg
            e = extra[n]
            e["added_sidewalk"] += int((add & gt).sum())
            e["added_wrong"] += int((add & ~gt).sum())
            e["cut"] += int(r.get("yoloe_cut", np.zeros_like(gt)).sum())
            e["instances"] += len(r["yoloe_conf"])
            e["kept_nothing"] += int(r["yoloe_ran"] and not r["yoloe_mask"].any())
            e["no_prompt"] += int(not r["yoloe_ran"])
            ms = r["timing_ms"].get("yoloe_ms")
            if k and ms is not None:
                e["ms"].append(ms)
            row.update({f"{n}_iou": round(float(fi), 4), f"{n}_box": r["yoloe_box"], f"{n}_conf": r["yoloe_conf"]})

            v = wash(frame, final, gt)
            outline(v, gt, WHITE, 1)
            outline(v, seg, YELLOW, 2)
            draw_box(v, r["yoloe_box"])
            c = acc[n]
            box, conf = next(bc for bc in VARIANTS if name(*bc) == n)
            confs = ", ".join(f"{x:.2f}" for x in r["yoloe_conf"][:6]) + (" ..." if len(r["yoloe_conf"]) > 6 else "")
            header(v, [f"{LABEL[box]}, conf >= {conf:g}",
                       f"frame {fr}: IoU {fi:.3f} (SegFormer {row['segformer_iou']:.3f})   running IoU "
                       f"{c[0] / max(c.sum(), 1):.3f}",
                       f"YOLOE kept {len(r['yoloe_conf'])}: {confs or 'none'}" +
                       (f"   {ms:.0f} ms" if ms is not None else "")])
            legend(v)
            single[n].write(v)
            tiles.append(v)
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        grid_w.write(grid)
        if (fr - a.first) % a.still_every == 0:
            cv2.imwrite(f"{a.out}/stills/grid_{fr:04d}.jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append(row)
        if fr % 50 == 0:
            print(f"frame {fr}: " + "  ".join(f"{n} {acc[n][0] / max(acc[n].sum(), 1):.3f}" for n in acc), flush=True)
    grid_w.release()
    for w in single.values():
        w.release()

    def prf(tp, fp, fn):
        return {"iou": round(tp / max(tp + fp + fn, 1), 4), "p": round(tp / max(tp + fp, 1), 4),
                "r": round(tp / max(tp + fn, 1), 4)}

    seg_f = np.array(fiou["segformer"])
    summary = {"frames": [a.first, a.last], "segformer_focus": {**prf(*acc["segformer"]),
                                                                "mean_frame_iou": round(float(seg_f.mean()), 4)}}
    half = len(paths) // 2
    for n in navs:
        f, e = np.array(fiou[n]), extra[n]
        ms = np.array(e["ms"]) if e["ms"] else np.zeros(1)
        summary[n] = {**prf(*acc[n]), "mean_frame_iou": round(float(f.mean()), 4),
                      "mean_frame_iou_halves": [round(float(f[:half].mean()), 4), round(float(f[half:].mean()), 4)],
                      "added_sidewalk_mpx": round(e["added_sidewalk"] / 1e6, 3),
                      "added_wrong_mpx": round(e["added_wrong"] / 1e6, 3),
                      "added_precision": round(e["added_sidewalk"] / max(e["added_sidewalk"] + e["added_wrong"], 1), 4),
                      "cut_mpx": round(e["cut"] / 1e6, 3),
                      "instances_per_frame": round(e["instances"] / len(paths), 2),
                      "frames_kept_nothing": e["kept_nothing"], "frames_no_prompt": e["no_prompt"],
                      "frames_better_than_segformer": int((f - seg_f > 0.02).sum()),
                      "frames_worse_than_segformer": int((seg_f - f > 0.02).sum()),
                      "yoloe_ms": {"mean": round(float(ms.mean()), 1), "p95": round(float(np.percentile(ms, 95)), 1)}}
    names = list(navs)
    F = np.array([fiou[n] for n in names])
    summary["best_variant_frames"] = {n: int(c) for n, c in zip(names, np.bincount(F.argmax(0), minlength=len(names)))}
    with open(f"{a.out}/summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{a.out}/per_frame.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
