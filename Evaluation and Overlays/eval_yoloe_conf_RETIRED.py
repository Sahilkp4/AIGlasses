"""RETIRED 2026-11-27: uses YOLOE options removed when AI Glasses Model/yoloe_expand.py / AI Glasses Model/yoloe_memory.py were reduced to the adopted logic
(4-connected growth, keep zones, bounding-box and mask prompts, other memory policies); kept for the record, it no longer runs.
Results: Test Results/.

YOLOE confidence cutoff (yoloe_expand.CONF, --yoloe-conf) swept through the full pipeline on dataset_flip walk A.

For each cutoff, a fresh SidewalkNavigator with sidewalk_system's defaults (only --yoloe-conf changed; built by
eval_yoloe_embeddings_pipeline.default_pipeline) runs nav.process on frames 1..--frames in order at 960x540, every
frame (no real-time dropping). The cutoff does not change YOLOE's prompt embedding; it only decides which matched
instances are kept, so it changes the expansion, what the checks and tracking see, and the confirmed-box cut.

Scored against eval_sidewalk.gt_mask, pooled over pixels (IoU / P / R) and as mean per-frame IoU, for:
  segformer  the P > 0.8 focus area (the same for every cutoff: the reference)
  grown      focus + YOLOE pixels 4-connected to it, before the obstacle cut
  final      the pipeline's focus area after the confirmed-box cut (out["focus"])
plus pixels YOLOE added (final minus segformer focus) split into labelled sidewalk / not, pixels the cut removed,
kept instances per frame, frames where YOLOE kept nothing, and YOLOE ms.

Writes runs/yoloe_conf/summary.json, per_frame.csv, conf_sweep.png.

  python3 eval_yoloe_conf.py                                   # frames 1-100, cutoffs below
  python3 eval_yoloe_conf.py --confs 0.05 0.1 0.25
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
from simulate_sidewalk import SRC
from yoloe_expand import grow

OUT = "runs/yoloe_conf"
CONFS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5)


def prf(tp, fp, fn):
    return {"iou": round(tp / max(tp + fp + fn, 1), 4), "p": round(tp / max(tp + fp, 1), 4),
            "r": round(tp / max(tp + fn, 1), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=100, help="walk A frames 1..N (at most 600)")
    ap.add_argument("--confs", type=float, nargs="+", default=list(CONFS))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = sorted(glob.glob(f"{SRC}/*.jpg"))[: min(a.frames, 600)]  # walk A only
    frames = [cv2.resize(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H)) for p in paths]
    gts = [gt_mask(p[:-4] + ".json") for p in paths]

    summary, rows = {}, []
    for c in a.confs:
        nav, args = default_pipeline(["--yoloe-conf", str(c)])
        assert nav.yoloe.conf == c
        acc = {k: np.zeros(3) for k in ("segformer", "grown", "final")}
        fiou = {k: [] for k in acc}
        added_side = added_wrong = cut_px = cut_side = n_inst = empty = 0
        ms = []
        for i, (frame, gt) in enumerate(zip(frames, gts)):
            r = nav.process(frame, i)
            masks = {"segformer": r["segformer_focus"], "grown": grow(r["segformer_focus"], r["yoloe_mask"]),
                     "final": r["focus"]}
            row = {"conf": c, "frame": i + 1}
            for k, m in masks.items():
                tp, fp, fn = (m & gt).sum(), (m & ~gt).sum(), (~m & gt).sum()
                acc[k] += (tp, fp, fn)
                fi = tp / max(tp + fp + fn, 1)
                fiou[k].append(fi)
                row[f"{k}_iou"] = round(float(fi), 4)
            add = r["focus"] & ~r["segformer_focus"]
            added_side += int((add & gt).sum())
            added_wrong += int((add & ~gt).sum())
            cut = r.get("yoloe_cut", np.zeros_like(gt))
            cut_px += int(cut.sum())
            cut_side += int((cut & gt).sum())
            n_inst += len(r["yoloe_conf"])
            empty += int(r["yoloe_ran"] and not r["yoloe_mask"].any())
            ms.append(r["timing_ms"]["yoloe_ms"])
            row.update({"instances": len(r["yoloe_conf"]), "conf_list": r["yoloe_conf"], "added_px": int(add.sum()),
                        "added_sidewalk_px": int((add & gt).sum()), "cut_px": int(cut.sum())})
            rows.append(row)
        ms = np.array(ms[1:])
        summary[str(c)] = {
            **{k: {**prf(*acc[k]), "mean_frame_iou": round(float(np.mean(fiou[k])), 4)} for k in acc},
            "added_sidewalk_mpx": round(added_side / 1e6, 3), "added_wrong_mpx": round(added_wrong / 1e6, 3),
            "added_precision": round(added_side / max(added_side + added_wrong, 1), 4),
            "cut_mpx": round(cut_px / 1e6, 3), "cut_sidewalk_share": round(cut_side / max(cut_px, 1), 4),
            "instances_per_frame": round(n_inst / len(frames), 2), "frames_yoloe_kept_nothing": empty,
            "better_than_segformer_frames": int(sum(f - s > 0.02 for f, s in zip(fiou["final"], fiou["segformer"]))),
            "worse_than_segformer_frames": int(sum(s - f > 0.02 for f, s in zip(fiou["final"], fiou["segformer"]))),
            "yoloe_ms": {"mean": round(float(ms.mean()), 1), "p95": round(float(np.percentile(ms, 95)), 1)},
        }
        print(c, json.dumps(summary[str(c)]))
        del nav

    with open(f"{a.out}/summary.json", "w") as f:
        json.dump({"frames": len(frames), "confs": summary}, f, indent=1)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{a.out}/per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cs = a.confs
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, style in (("final", "o-"), ("grown", "s--")):
        ax1.plot(cs, [summary[str(c)][k]["iou"] for c in cs], style, label=f"{k} IoU")
        ax1.plot(cs, [summary[str(c)][k]["p"] for c in cs], style, alpha=0.5, label=f"{k} precision")
        ax1.plot(cs, [summary[str(c)][k]["r"] for c in cs], style, alpha=0.5, label=f"{k} recall")
    ax1.axhline(summary[str(cs[0])]["segformer"]["iou"], color="gray", ls=":", label="SegFormer focus IoU")
    ax1.axvline(0.25, color="k", lw=0.8, alpha=0.4)
    ax1.set_xlabel("YOLOE confidence cutoff")
    ax1.set_title(f"Focus area vs labels, walk A 1-{len(frames)}")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7, ncol=2)
    ax2.plot(cs, [summary[str(c)]["added_sidewalk_mpx"] for c in cs], "o-", color="tab:green", label="added, sidewalk")
    ax2.plot(cs, [summary[str(c)]["added_wrong_mpx"] for c in cs], "o-", color="tab:red", label="added, not sidewalk")
    ax2.plot(cs, [summary[str(c)]["cut_mpx"] for c in cs], "o--", color="tab:gray", label="removed by box cut")
    ax2.axvline(0.25, color="k", lw=0.8, alpha=0.4)
    ax2.set_xlabel("YOLOE confidence cutoff")
    ax2.set_ylabel("Mpx over all frames")
    ax2.set_title("What YOLOE adds")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.out}/conf_sweep.png", dpi=150)


if __name__ == "__main__":
    main()
