"""SegFormer B0 / B1 / B2 inside my model: four configurations live on walk A, with a 4-panel technical overlay.

Every configuration is the live simulation's own SidewalkNavigator (simulate_sidewalk.build_navigator) from its
default options; only these change:
  b2_mine        my current model: NVIDIA SegFormer-B2 ADE20K fp16, 0.8 confidence cutoff, YOLOE expansion, Sobel
                 and colour checks, obstacle tracking, DP navigation
  b0_alone       SegFormer-B0 ADE20K fp16, its own sidewalk + path labelling (cutoff off -> margin method: walkable
                 where the best walkable logit beats the best other one, i.e. its argmax), no YOLOE; my checks,
                 obstacle tracking and navigation on its mask
  b0_integrated  SegFormer-B0 ADE20K in my model: 0.8 cutoff (tuned on B2, kept) and YOLOE
  b1_integrated  SegFormer-B1 ADE20K in my model: 0.8 cutoff and YOLOE

Live replay (live_replay.run_live, bench_env's fixed machine settings, one process per configuration): dataset_flip
walk A frames 1-600, recorded at 2 FPS, released every 100 ms (a 10 FPS camera: the walk at x5), newest frame wins.
Scored against the labels. "Front end only" is each configuration's own segmentation mask on the frames it
processed (no lag, no pipeline).

Overlay: each configuration's technical overlay (simulate_sidewalk.render with show_processed: focus kept, YOLOE
added / cut, SegFormer sidewalk outside the focus area, holes, Sobel / colour rejections, labelled outline, tracked
boxes, route), holding the last processed frame until the next result, tiled 2x2 by compare_front_ends.grid_video.
Drawing is done after the live run and is never timed.

  python3 "Evaluation and Overlays/compare_segformer_sizes.py"               # all four, then the table and grid
  python3 "Evaluation and Overlays/compare_segformer_sizes.py" --summarize   # only the table and grid
Outputs: runs/model_comparison/walkA_frames1-600_10fps/segformer_b2_vs_b0_vs_b1_technical/ (<config>/ with
summary.json, per_frame.csv, overlay_walkA.mp4; comparison.md / .json; the 4-panel video).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))  # repo root: data/ and runs/ paths
import numpy as np
import torch

import live_replay
import simulate_sidewalk as sim
from compare_front_ends import grid_video, load_gts

B0 = "nvidia/segformer-b0-finetuned-ade-512-512"
B1 = "nvidia/segformer-b1-finetuned-ade-512-512"
CONFIGS = {  # id: (label, option overrides)
    "b2_mine": ("My model (SegFormer-B2, cutoff 0.8 + YOLOE)", []),
    "b0_alone": ("SegFormer-B0 alone (own labels, my checks + nav)", ["--model", B0, "--min-walk-prob", "0", "--no-yoloe"]),
    "b0_integrated": ("SegFormer-B0 in my model (cutoff 0.8 + YOLOE)", ["--model", B0]),
    "b1_integrated": ("SegFormer-B1 in my model (cutoff 0.8 + YOLOE)", ["--model", B1]),
}
FPS = 10.0
WALK_FRAMES = 600
OUT = "runs/model_comparison"
TEST = "segformer_b2_vs_b0_vs_b1_technical"


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", choices=tuple(CONFIGS), help="run one configuration in this process")
    ap.add_argument("--summarize", action="store_true", help="only rebuild the table and the grid")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=0, help="first N frames only (smoke test)")
    live_replay.add_camera_args(ap, fps_help=f"frames released per second (default {FPS:g})")
    ap.set_defaults(fps=FPS)
    sim.add_model_args(ap)
    return ap


def out_root(args):
    return f"{args.out}/walkA_frames1-{args.limit or WALK_FRAMES}_{args.fps:g}fps/{TEST}"


def run_config(cid, argv):
    label, extra = CONFIGS[cid]
    args = parser().parse_args(argv + extra)  # the defaults, then this configuration's overrides
    live_replay.bench_env.setup(args)
    root = out_root(args)
    out = f"{root}/{cid}"
    os.makedirs(out, exist_ok=True)
    paths = sorted(glob.glob(f"{sim.SRC}/*.jpg"))[:WALK_FRAMES]
    gts = load_gts(paths, root)[: args.limit or None]
    paths = paths[: args.limit or None]
    frames = live_replay.load_frames(paths)
    slots, n_slots, fps = np.arange(len(frames)), len(frames), sim.FPS
    speed = args.fps / fps  # the 2 FPS walk, a frame every 1 / args.fps s
    args.forward_px = live_replay.scaled_forward_px(args.forward_px, fps)  # tracker motion is per camera frame
    print(f"[{cid}] {label}: {len(frames)} frames, a frame every {1000 / args.fps:.0f} ms; options {extra or 'defaults'}")
    t = time.perf_counter()
    nav = sim.build_navigator(args)
    load_s = round(time.perf_counter() - t, 1)
    cold = live_replay.cold_start_ms(nav, frames[0])
    live_replay.warmup(nav, frames)
    run = sim.run_live(nav, frames, slots, fps, n_slots, speed=speed, capture_ms=args.capture_latency_ms,
                       device=args.device)
    front = {r["frame"]: sim.unpack(r["sidewalk_mask"]) for r in run["results"]}  # each config's own mask
    sim.baseline_masks = lambda frames_, idxs, device_: {i: front[i] for i in idxs}
    s, rows = sim.evaluate_walk("A", sim.LiveView(frames), slots, n_slots, gts, run, fps, args.device, True, out,
                                speed=speed, target_ms=args.latency_target_ms, display_ms=args.display_latency_ms,
                                show_processed=True)
    s.update({"variant": cid, "label": label, "overrides": extra, "model": args.model,
              "min_walk_prob": nav.min_walk_prob, "yoloe": nav.yoloe is not None, "fp16": str(nav.dtype),
              "load_s": load_s, "cold_start_ms": cold, "recorded_fps": fps, "bench": live_replay.bench_env.record()})
    json.dump(s, open(f"{out}/summary.json", "w"), indent=2, default=str)
    with open(f"{out}/per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"[{cid}] live IoU {s['live']['iou']:.3f} P {s['live']['precision']:.3f} R {s['live']['recall']:.3f} | "
          f"front end only {s['raw_model_baseline']['iou']:.3f} | {s['processed']}/{s['frames']} processed, latency "
          f"{s['latency_ms']['mean']} ms (p95 {s['latency_ms']['p95']}) | routes {s.get('navigation_status')}")


def summarize(args):
    root = out_root(args)
    comp = [json.load(open(f"{root}/{c}/summary.json")) for c in CONFIGS if os.path.exists(f"{root}/{c}/summary.json")]
    st = lambda c, k: c["stages_ms"].get(k, {}).get("mean", 0.0)
    lines = [f"# SegFormer B0 / B1 / B2 inside my model: walk A frames 1-{args.limit or WALK_FRAMES}", "",
             f"Live, a frame every {1000 / args.fps:.0f} ms ({args.fps:g} FPS: the 2 FPS walk at x{args.fps / sim.FPS:g}); "
             "current pipeline (DP planner). Overlay: technical, holding the last processed frame.", "",
             "| | " + " | ".join(c["label"] for c in comp) + " |", "|---|" + "---|" * len(comp)]
    row = lambda k, f: lines.append(f"| {k} | " + " | ".join(f(c) for c in comp) + " |")
    row("Live IoU / P / R / F1", lambda c: " / ".join(f"{c['live'][m]:.3f}" for m in ("iou", "precision", "recall", "f1")))
    row("Front end only IoU (own mask, no lag)", lambda c: f"{c['raw_model_baseline']['iou']:.3f}")
    row("Near-field sidewalk covered by focus", lambda c: f"{100 * c['focus_coverage_near_field']:.1f}%")
    row("Frames processed", lambda c: f"{c['processed']}/{c['frames']} ({c['dropped_pct']}% dropped)")
    row("Latency mean / p95", lambda c: f"{c['latency_ms']['mean']:.0f} / {c['latency_ms']['p95']:.0f} ms")
    row("SegFormer (pre + inference + post) / YOLOE",
        lambda c: f"{st(c, 'preprocess_ms') + st(c, 'inference_ms') + st(c, 'postprocess_ms'):.1f} / {st(c, 'yoloe_ms'):.1f} ms")
    row("Routes ok / no path / no destination", lambda c: " / ".join(
        str(c.get("navigation_status", {}).get(k, 0)) for k in ("ok", "no_path", "no_destination")))
    row("Fixed bench settings", lambda c: str(c["bench"].get("controlled")))
    md = "\n".join(lines) + "\n"
    open(f"{root}/comparison.md", "w").write(md)
    json.dump(comp, open(f"{root}/comparison.json", "w"), indent=2, default=str)
    print(md)
    name = f"{TEST}__walkA_frames1-{args.limit or WALK_FRAMES}_{args.fps:g}fps.mp4"
    grid_video(root, comp, scale=1.0, cols=2, name=name, title_color=(60, 60, 60),
               title=f"SegFormer B2 (mine) vs B0 vs B1 - walk A frames 1-{args.limit or WALK_FRAMES}, live, a frame "
                     f"every {1000 / args.fps:.0f} ms, showing the last processed frame")
    print(f"  {root}/{name}")


def main():
    ap = parser()
    args = ap.parse_args()
    if args.back_to_back or args.playback_speed != 1:
        ap.error("this script runs live at --fps only (no --back-to-back or --playback-speed)")
    argv = [a for a in sys.argv[1:] if a not in ("--summarize",)]
    if args.config:
        i = argv.index("--config")
        run_config(args.config, argv[:i] + argv[i + 2:])
        return
    if not args.summarize:
        live_replay.bench_env.setup(args)  # refuse before loading anything
        for c in CONFIGS:  # one process each: fresh GPU state
            if subprocess.run([sys.executable, os.path.abspath(__file__), "--config", c] + argv).returncode:
                raise SystemExit(f"[{c}] failed")
    summarize(args)


if __name__ == "__main__":
    main()
