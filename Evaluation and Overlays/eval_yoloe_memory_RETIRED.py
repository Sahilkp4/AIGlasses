"""RETIRED 2026-11-27: uses YOLOE options removed when AI Glasses Model/yoloe_expand.py / AI Glasses Model/yoloe_memory.py were reduced to the adopted logic
(4-connected growth, keep zones, bounding-box and mask prompts, other memory policies); kept for the record, it no longer runs.
Results: Test Results/.

YOLOE embedding memory (AI Glasses Model/yoloe_memory.py), offline sweep on dataset_flip walk A frames 1-600.

Front end only, as the pipeline runs it up to the expansion: SegFormer focus area (walkable P > 0.8, largest region),
YOLOE prompted with the box inside it (yoloe_expand defaults: BOX "inside", CONF 0.05), the memory's stored embeddings
scored in the same pass, matches grown from the focus area (or the memory's anchor when there is none). Memory variants may veto
memory-added pixels SegFormer is confident are road / non-walkable (sidewalk_system.SidewalkNavigator.veto_mask). No Sobel /
colour checks, tracking or obstacle cut. Frames run in order, one memory per variant, started empty.

Scored on the expanded focus area against eval_sidewalk.gt_mask, pooled over pixels, on:
  all        frames 1-600
  no_box     frames with no prompt box (no or tiny focus area)
  weak       prompted frames in the bottom 20% by pixels the current prompt alone added, plus frames navigation found no
             path on in the reference full-system run (runs/sidewalk_yoloe_inside005/per_frame.csv)
  crossings  frames 301-500 (road risk)
plus sidewalk / wrong pixels added beyond SegFormer's focus area (and the part added only by memory classes), frames
improved / worsened against the baseline by > 0.02 IoU, YOLOE passes and ms per frame, and the bank size.

Writes runs/yoloe_memory_eval/summary.json, per_frame.csv (IoU per variant and frame), table.md.

  python3 eval_yoloe_memory.py                  # all variants below
  python3 eval_yoloe_memory.py --only base nov8_t90 --last 100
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

from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
from sidewalk_system import SidewalkNavigator
from simulate_sidewalk import SRC
from yoloe_expand import YoloeExpand, grow
from yoloe_memory import EmbeddingMemory

OUT = "runs/yoloe_memory_eval"
REF_RUN = "runs/sidewalk_yoloe_inside005/per_frame.csv"

# name: EmbeddingMemory kwargs (None: no memory, the current pipeline)
VARIANTS = {
    "base": None,
    "fifo5": dict(policy="fifo", size=5),
    "ema": dict(policy="ema"),
    "nov4_t85": dict(policy="novelty", size=4, add_cos=0.85),
    "nov4_t90": dict(policy="novelty", size=4, add_cos=0.90),
    "nov8_t90": dict(policy="novelty", size=8, add_cos=0.90),
    "nov8_t95": dict(policy="novelty", size=8, add_cos=0.95),
    "nov8_t90_rel60": dict(policy="novelty", size=8, add_cos=0.90, use="relevant", rel_cos=0.6),
    "nov8_t90_rel80": dict(policy="novelty", size=8, add_cos=0.90, use="relevant", rel_cos=0.8),
    "nov8_t90_fallback": dict(policy="novelty", size=8, add_cos=0.90, use="fallback"),
    "nov8_t90_mconf10": dict(policy="novelty", size=8, add_cos=0.90, conf=0.1),
    "nov8_t90_nogate": dict(policy="novelty", size=8, add_cos=0.90, gate=False),
    "nov8_t90_corridor": dict(policy="novelty", size=8, add_cos=0.90, anchor="corridor"),
    "nov8_t90_bottom": dict(policy="novelty", size=8, add_cos=0.90, anchor="bottom"),
    "nov8_t90_noanchor": dict(policy="novelty", size=8, add_cos=0.90, anchor="none"),
    # round 2: SegFormer veto on memory-added pixels (road / any non-walkable class above veto_prob), bank sizes
    "fifo5_road50": dict(policy="fifo", size=5, veto="road", veto_prob=0.5),
    "fifo5_nonwalk50": dict(policy="fifo", size=5, veto="nonwalk", veto_prob=0.5),
    "fifo5_nonwalk80": dict(policy="fifo", size=5, veto="nonwalk", veto_prob=0.8),
    "fifo3_nonwalk50": dict(policy="fifo", size=3, veto="nonwalk", veto_prob=0.5),
    "fifo10_nonwalk50": dict(policy="fifo", size=10, veto="nonwalk", veto_prob=0.5),
    "ema_nonwalk50": dict(policy="ema", veto="nonwalk", veto_prob=0.5),
    "nov8_t90_road50": dict(policy="novelty", size=8, add_cos=0.90, veto="road", veto_prob=0.5),
    "nov8_t90_nonwalk50": dict(policy="novelty", size=8, add_cos=0.90, veto="nonwalk", veto_prob=0.5),
    "nov8_t90_nonwalk80": dict(policy="novelty", size=8, add_cos=0.90, veto="nonwalk", veto_prob=0.8),
    "nov8_t90_rel80_nonwalk50": dict(policy="novelty", size=8, add_cos=0.90, use="relevant", rel_cos=0.8,
                                     veto="nonwalk", veto_prob=0.5),
}
# round 3: novelty bank size x add threshold, with the non-walkable veto at 0.8 and no anchor
for _k in (4, 8, 12, 16):
    for _t in (0.85, 0.90, 0.95):
        VARIANTS[f"nov{_k}_t{round(_t * 100)}_nw80"] = dict(policy="novelty", size=_k, add_cos=_t, veto="nonwalk",
                                                          veto_prob=0.8, anchor="none")
VETO_KEYS = (("road", 0.5), ("nonwalk", 0.5), ("nonwalk", 0.8))


def prf(c):
    tp, fp, fn = c
    return {"iou": round(tp / max(tp + fp + fn, 1), 4), "p": round(tp / max(tp + fp, 1), 4),
            "r": round(tp / max(tp + fn, 1), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last", type=int, default=600, help="frames 1..last of walk A (at most 600)")
    ap.add_argument("--only", nargs="+", help="variants to run (default all)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = sorted(glob.glob(f"{SRC}/*.jpg"))[: min(a.last, 600)]
    names = a.only or list(VARIANTS)
    if "base" not in names:
        names = ["base"] + names

    nav = SidewalkNavigator()
    print(f"caching SegFormer focus areas and labels for {len(paths)} frames...")
    focus_c, gt_c, veto_c = [], [], {k: [] for k in VETO_KEYS}
    for p in paths:
        frame = cv2.resize(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H))
        focus_c.append(np.packbits(nav._largest_region(nav.segment(frame))))
        gt_c.append(np.packbits(gt_mask(p[:-4] + ".json")))
        for k in VETO_KEYS:
            veto_c[k].append(np.packbits(nav.veto_mask(k[0], k[1], (EVAL_H, EVAL_W))))
    shape = (EVAL_H, EVAL_W)
    unpack = lambda b: np.unpackbits(b)[: shape[0] * shape[1]].reshape(shape).astype(bool)
    del nav

    yx = YoloeExpand(device=None)
    n = len(paths)
    ref_nopath = set()
    if os.path.exists(REF_RUN):
        ref_nopath = {int(r["frame"]) - 1 for r in csv.DictReader(open(REF_RUN))
                      if r["walk"] == "A" and r["nav_status"] == "no_path" and int(r["frame"]) <= n}

    res, per_frame = {}, {}
    no_box, base_added = set(), {}
    for name in names:
        kw = VARIANTS[name]
        yx.memory = EmbeddingMemory(**kw) if kw else None
        print(f"{name}: {kw}", flush=True)
        masks, stats = [], {"passes": [], "ms": [], "bank": [], "mem_side": 0, "mem_wrong": 0, "events": {}}
        t_start = time.time()
        for i, p in enumerate(paths):
            frame = cv2.resize(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H))
            focus, gt = unpack(focus_c[i]), unpack(gt_c[i])
            t0 = time.perf_counter()
            mem = yx.memory
            veto = unpack(veto_c[(mem.veto, mem.veto_prob)][i]) if mem is not None and mem.veto else None
            r = yx.expand(frame, focus, veto)
            stats["ms"].append(1000 * (time.perf_counter() - t0))
            masks.append(np.packbits(r["focus"]))
            if name == "base":
                if r["yoloe_box"] is None:
                    no_box.add(i)
                else:
                    base_added[i] = int((r["focus"] & ~focus).sum())
            if yx.memory is not None:
                stats["passes"].append(r.get("yoloe_passes", 0))
                stats["bank"].append(len(yx.memory.bank))
                mm = r.get("yoloe_memory_mask")
                if mm is not None:
                    stats["mem_side"] += int((mm & gt).sum())
                    stats["mem_wrong"] += int((mm & ~gt).sum())
                ev = r.get("yoloe_memory_event") or "no yoloe"
                stats["events"][ev] = stats["events"].get(ev, 0) + 1
        res[name] = (masks, stats)
        print(f"  {time.time() - t_start:.0f} s", flush=True)

    prompted = sorted(base_added)
    cut = np.percentile([base_added[i] for i in prompted], 20)
    weak = {i for i in prompted if base_added[i] <= cut} | (ref_nopath - no_box)
    subsets = {"all": set(range(n)), "no_box": no_box, "weak": weak,
               "crossings": {i for i in range(n) if 300 <= i < 500}}

    summary = {"frames": n, "subset_sizes": {k: len(v) for k, v in subsets.items()}}
    fiou = {}
    for name in names:
        masks, st = res[name]
        acc = {k: np.zeros(3) for k in subsets}
        add_side = add_wrong = 0
        fi = np.zeros(n)
        for i in range(n):
            pred, gt, focus = unpack(masks[i]), unpack(gt_c[i]), unpack(focus_c[i])
            c = np.array([(pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum()])
            fi[i] = c[0] / max(c.sum(), 1)
            for k, s in subsets.items():
                if i in s:
                    acc[k] += c
            add = pred & ~focus
            add_side += int((add & gt).sum())
            add_wrong += int((add & ~gt).sum())
        fiou[name] = fi
        ms = np.array(st["ms"][5:])
        s = {k: prf(acc[k]) for k in subsets}
        s.update({"added_sidewalk_mpx": round(add_side / 1e6, 3), "added_wrong_mpx": round(add_wrong / 1e6, 3),
                  "memory_only_sidewalk_mpx": round(st["mem_side"] / 1e6, 3),
                  "memory_only_wrong_mpx": round(st["mem_wrong"] / 1e6, 3),
                  "no_box_frames_with_pixels": int(sum(unpack(masks[i]).any() for i in no_box)),
                  "ms": {"mean": round(float(ms.mean()), 1), "p95": round(float(np.percentile(ms, 95)), 1)},
                  "passes_mean": round(float(np.mean(st["passes"])), 2) if st["passes"] else 1.0,
                  "bank_mean": round(float(np.mean(st["bank"])), 2) if st["bank"] else 0,
                  "memory_events": st["events"], "config": VARIANTS[name]})
        if name != "base":
            d = fi - fiou["base"]
            s["frames_better"], s["frames_worse"] = int((d > 0.02).sum()), int((d < -0.02).sum())
        summary[name] = s

    with open(f"{a.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(f"{a.out}/per_frame.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "no_box", "weak"] + names)
        for i in range(n):
            w.writerow([i + 1, int(i in no_box), int(i in weak)] + [round(float(fiou[k][i]), 4) for k in names])
    lines = ["| variant | IoU all | P | R | IoU no-box | IoU weak | IoU crossings | sidewalk / wrong added (Mpx) | "
             "memory-only sidewalk / wrong | better / worse frames | bank | ms |", "|" + "---|" * 12]
    for name in names:
        s = summary[name]
        lines.append(f"| {name} | {s['all']['iou']:.3f} | {s['all']['p']:.3f} | {s['all']['r']:.3f} | "
                     f"{s['no_box']['iou']:.3f} | {s['weak']['iou']:.3f} | {s['crossings']['iou']:.3f} | "
                     f"{s['added_sidewalk_mpx']:.2f} / {s['added_wrong_mpx']:.2f} | "
                     f"{s['memory_only_sidewalk_mpx']:.2f} / {s['memory_only_wrong_mpx']:.2f} | "
                     f"{s.get('frames_better', '-')} / {s.get('frames_worse', '-')} | {s['bank_mean']} | {s['ms']['mean']} |")
    open(f"{a.out}/table.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("subsets:", summary["subset_sizes"])


if __name__ == "__main__":
    main()
