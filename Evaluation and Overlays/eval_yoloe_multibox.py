"""Full-pipeline scorer: sidewalk_system variants (default: its defaults; inside box at conf 0.05, embedding memory,
non-walkable veto 0.8, no connectivity filter, obstacle cut) on dataset_flip walk A frames 1..N in order, every frame.

Per variant: IoU / P / R of the final focus area, labelled sidewalk / wrong pixels YOLOE added beyond SegFormer's focus
area, and the part added only by the memory, route status and YOLOE ms. Final masks are saved (<variant>.npz) for stills
(render_yoloe_memory.py makes the videos). The multi-box strategies it first scored (--yoloe-boxes) were removed from the
pipeline on 2026-11-27; results: Test Results/YOLOE Propagation and Memory Rules Test Summary.md.

Writes <out>/summary.json, table.md, <variant>.npz.

  python3 "Evaluation and Overlays/eval_yoloe_multibox.py" --frames 600                           # the defaults
  python3 "Evaluation and Overlays/eval_yoloe_multibox.py" --variant "today=" --variant "veto 0.9=--yoloe-veto-prob 0.9"
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import glob
import json
import os

import cv2
import numpy as np

from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
from eval_yoloe_embeddings_pipeline import default_pipeline
from simulate_sidewalk import SRC

OUT = "runs/yoloe_pipeline_eval"
ROUTES = ("ok", "unsafe", "no_path", "no_destination")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=100, help="walk A frames 1..N (at most 600)")
    ap.add_argument("--variant", action="append", default=[],
                    help='"name=sidewalk_system options" (the name may not contain "="), e.g. "nomem=--no-yoloe-memory"')
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = sorted(glob.glob(f"{SRC}/*.jpg"))[: min(a.frames, 600)]
    frames = [cv2.resize(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H)) for p in paths]
    gts = [gt_mask(p[:-4] + ".json") for p in paths]
    summary, lines = {}, ["| variant | IoU | P | R | mean frame IoU | added sidewalk / wrong (Mpx) | "
                          "memory only: sidewalk / wrong | routes ok / unsafe / no path | YOLOE ms mean / p95 |",
                          "|" + "---|" * 9]
    runs = [(v.split("=", 1)[0], v.split("=", 1)[1].split()) for v in a.variant] or [("defaults", [])]
    for name, opts in runs:
        nav, _ = default_pipeline(opts)
        c = dict(tp=0, fp=0, fn=0, side=0, wrong=0, mem_side=0, mem_wrong=0)
        fiou, routes, yms, finals = [], [], [], []
        for i, (frame, gt) in enumerate(zip(frames, gts)):
            r = nav.process(frame, i)
            fin, seg = r["focus"], r["segformer_focus"]
            tp, fp, fn = int((fin & gt).sum()), int((fin & ~gt).sum()), int((~fin & gt).sum())
            c["tp"] += tp; c["fp"] += fp; c["fn"] += fn
            fiou.append(tp / max(tp + fp + fn, 1))
            add = fin & ~seg
            c["side"] += int((add & gt).sum()); c["wrong"] += int((add & ~gt).sum())
            m = r.get("yoloe_memory_mask")
            if m is not None:
                m = m & fin
                c["mem_side"] += int((m & gt).sum()); c["mem_wrong"] += int((m & ~gt).sum())
            routes.append(r["navigation"]["status"] if "navigation" in r else "-")
            yms.append(r["timing_ms"].get("yoloe_ms", 0.0))
            finals.append(np.packbits(fin))
        np.savez_compressed(f"{a.out}/{name}.npz", finals=np.array(finals), fiou=np.array(fiou), routes=np.array(routes))
        yms = np.array(yms[1:])
        M = lambda v: round(v / 1e6, 3)
        s = {"iou": round(c["tp"] / (c["tp"] + c["fp"] + c["fn"]), 4),
             "p": round(c["tp"] / (c["tp"] + c["fp"]), 4), "r": round(c["tp"] / (c["tp"] + c["fn"]), 4),
             "mean_frame_iou": round(float(np.mean(fiou)), 4), "added_side_mpx": M(c["side"]), "added_wrong_mpx": M(c["wrong"]),
             "mem_side_mpx": M(c["mem_side"]), "mem_wrong_mpx": M(c["mem_wrong"]),
             "routes": {k: routes.count(k) for k in ROUTES},
             "yoloe_ms": {"mean": round(float(yms.mean()), 1), "p95": round(float(np.percentile(yms, 95)), 1)}}
        summary[name] = s
        rt = s["routes"]
        lines.append(f"| {name} | {s['iou']:.3f} | {s['p']:.3f} | {s['r']:.3f} | {s['mean_frame_iou']:.3f} | "
                     f"{s['added_side_mpx']:.3f} / {s['added_wrong_mpx']:.3f} | "
                     f"{s['mem_side_mpx']:.3f} / {s['mem_wrong_mpx']:.3f} | {rt['ok']} / {rt['unsafe']} / {rt['no_path']} | "
                     f"{s['yoloe_ms']['mean']} / {s['yoloe_ms']['p95']} |")
        print(lines[-1], flush=True)
        del nav
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
    open(f"{a.out}/table.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
