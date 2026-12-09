"""Mine vs DINOv2 ViT-S/14 ADE20K on the unlabelled Aria walk (data/Aria, 0:30-2:30, the sidewalk section).

Same live replay as simulate_sidewalk.py --source (live_replay.run_live): the video's own 10 FPS camera by default
(--fps picks every n-th video frame for a slower camera; --playback-speed, --camera-res, --capture-latency-ms,
--display-latency-ms, --back-to-back and --latency-target-ms as in simulate_sidewalk.py), newest frame wins, frames at
960x720. Each summary.json carries the full live_replay performance, memory and hardware sections.
Each front end feeds the rest of the pipeline exactly as in compare_front_ends.py (YOLOE expansion on for mine, off for
DINOv2). Aria has no labels, so there is no IoU. Each model is judged on:
  near_walkable   share of the near field (bottom 40% of the frame) that the final mask marks walkable, live
  near_front_end  the same for the front end's own sidewalk mask, on processed frames
  near_road       share of the near field whose ADE20K argmax is road (the walkway-called-road failure)
plus route status, latency, drops and the overlay. Outputs: runs/front_end_comparison_aria/<variant>/ and
aria_mine_vs_dinov2_s.mp4 (side by side).

Usage (from the repo root):
  python3 "Evaluation and Overlays/compare_aria.py"                      # both variants, then the overlay
  python3 "Evaluation and Overlays/compare_aria.py" --variant dinov2_s   # one variant in this process
  python3 "Evaluation and Overlays/compare_aria.py" --summarize          # only the tables and the overlay
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

import navigation
import simulate_sidewalk
from compare_front_ends import (FRONT_ENDS, LABELS, FrontEndNavigator, MineNavigator, pipeline_args)
from feature_tracking import DEFAULT_BAND_PX, tracker
import live_replay
from simulate_sidewalk import LiveView, evaluate_walk, load_video, run_live, unpack
from sidewalk_system import color_check, yoloe_check
from sobel_texture import SobelTexture

SOURCE = "data/Aria/AriaGen2PilotDataset_v1.0_walk_1_preview_rgb.mp4"
START, END = 30.0, 150.0
OUT = "runs/front_end_comparison_aria"
VARIANTS = ("mine", "dinov2_s")
NEAR = 0.6  # near field: rows below 60% of the frame height
NAME = "Aria"


def near_share(mask):
    h = mask.shape[0]
    return float(mask[int(h * NEAR):].mean())


def run_variant(variant, device, cam):
    """cam: the live_replay camera options (--fps picks every n-th video frame; --playback-speed, --camera-res, ...)."""
    out = f"{OUT}/{variant}"
    os.makedirs(out, exist_ok=True)
    cap = cv2.VideoCapture(SOURCE)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    step = live_replay.frame_step(cam.fps, vfps, "the video") if cam.fps else 1
    print(f"[{variant}] loading {SOURCE} {START:g}-{END:g} s (every {step} video frames)...")
    frames, slots, n_slots, fps, t0, repeats = load_video(SOURCE, START, END, step, camera_res=cam.camera_res)
    print(f"[{variant}] {len(frames)} frames at {frames[0].shape[1]}x{frames[0].shape[0]}, {fps:g} FPS camera")

    a = pipeline_args(["--device", device])
    a.forward_px = live_replay.scaled_forward_px(DEFAULT_BAND_PX, fps)  # per camera frame
    track = tracker(a)
    sobel = SobelTexture(a.sobel_window, a.sobel_threshold)
    color = color_check(a)
    t = time.perf_counter()
    if variant == "mine":
        nav = MineNavigator(device, sobel, color, track, side="right", camera_height=navigation.CAMERA_HEIGHT_M,
                            model_in=a.model_in, model=a.model, walkable=a.walkable, fp16=a.fp16,
                            yoloe=yoloe_check(a), min_walk_prob=a.min_walk_prob)
        classes = [nav.model.config.id2label[i] for i in range(nav.model.config.num_labels)]
    else:
        front = FRONT_ENDS[variant](device)
        nav = FrontEndNavigator(front, sobel, color, track, "right", navigation.CAMERA_HEIGHT_M)
        classes = front.classes
    load_s = round(time.perf_counter() - t, 1)
    road = classes.index("road")
    rss_after_load = live_replay.rss_peak_mb()
    hardware = {"machine": live_replay.machine_info(device), "model_load_s": load_s,
                "cold_start_ms": live_replay.cold_start_ms(nav, frames[0])}

    live_replay.warmup(nav, frames)
    live_replay.warn_playback(cam.playback_speed)
    print(f"[{variant}] playing {'back to back' if cam.back_to_back else f'{n_slots / fps / cam.playback_speed:.1f}s'} "
          f"at {fps:g} FPS (playback x{cam.playback_speed:g}) on {device}...")
    run = run_live(nav, frames, slots, fps, n_slots, speed=cam.playback_speed, capture_ms=cam.capture_latency_ms,
                   back_to_back=cam.back_to_back, device=device)
    results = run["results"]
    peak_rss = live_replay.rss_peak_mb()  # before the FLOP count and scoring load anything
    hardware["compute"] = live_replay.compute_profile(nav, LiveView(frames)[0])

    s, rows = evaluate_walk(NAME, LiveView(frames), slots, n_slots, None, run, fps, device, True, out, t0=t0,
                            speed=cam.playback_speed, target_ms=cam.latency_target_ms,
                            display_ms=cam.display_latency_ms, profile=hardware["compute"],
                            back_to_back=cam.back_to_back)
    by_frame = {r["frame"]: r for r in results}
    live_w, fe_w, rd = [], [], []
    for row in rows:
        if row["live_from_frame"] != "":
            m = near_share(unpack(by_frame[row["live_from_frame"] - 1]["mask"]))
            row["near_walkable"] = round(m, 4)
            live_w.append(m)
        else:
            live_w.append(0.0)
        r = by_frame.get(row["frame"] - 1)
        if r is not None:
            f, c = near_share(unpack(r["sidewalk_mask"])), near_share(r["class_map"] == road)
            row["near_front_end"], row["near_road"] = round(f, 4), round(c, 4)
            fe_w.append(f)
            rd.append(c)
    s["near_walkable_live"] = round(float(np.mean(live_w)), 4)
    s["near_front_end"] = round(float(np.mean(fe_w)), 4)
    s["near_road"] = round(float(np.mean(rd)), 4)
    s["frames_with_walkable_live_pct"] = round(100 * float(np.mean(np.array(live_w) > 0.01)), 1)
    inf = np.array([r["timing_ms"].get("inference_ms", 0) for r in results])
    s["front_end_inference_ms"] = {"mean": round(float(inf.mean()), 1), "p95": round(float(np.percentile(inf, 95)), 1)}
    s["memory"] = live_replay.memory_summary(rss_after_load, frames, peak_rss)
    s["cpu"]["peak_rss_mb"] = s["memory"]["rss_peak_mb"]
    s["hardware"] = hardware
    s.update({"variant": variant, "label": LABELS[variant], "device": device, "load_s": load_s, "fps": fps, "frame_step": step,
              "encoder_repeats_left_out": repeats})
    json.dump(s, open(f"{out}/summary.json", "w"), indent=2)
    with open(f"{out}/per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"[{variant}] {s['processed']}/{s['frames']} processed, latency {s['latency_ms']['mean']} ms, near field: "
          f"walkable live {s['near_walkable_live']:.3f}, front end {s['near_front_end']:.3f}, road {s['near_road']:.3f}; "
          f"routes {s.get('navigation_status')}")


def summarize():
    comp = [json.load(open(f"{OUT}/{v}/summary.json")) for v in VARIANTS]
    lines = ["# Mine vs DINOv2 ViT-S ADE20K: Aria walk 1, 0:30-2:30 (unlabelled)", "",
             f"Live at a {comp[0]['fps']:g} FPS camera, frames at 960x720. No labels, so no IoU: the near "
             f"field is the bottom {100 * (1 - NEAR):.0f}% of the frame, which is walkway for most of this section.", "",
             "| | " + " | ".join(c["label"] for c in comp) + " |", "|---|" + "---|" * len(comp)]
    def row(name, f):
        lines.append(f"| {name} | " + " | ".join(f(c) for c in comp) + " |")
    row("Frames processed", lambda c: f"{c['processed']}/{c['frames']} ({c['dropped_pct']}% dropped)")
    row("Update rate", lambda c: f"{c['update_hz']} Hz")
    row("Latency mean / p95", lambda c: f"{c['latency_ms']['mean']:.0f} / {c['latency_ms']['p95']:.0f} ms")
    row("Front-end inference", lambda c: f"{c['front_end_inference_ms']['mean']:.0f} ms")
    row("Near field walkable, live (final mask)", lambda c: f"{100 * c['near_walkable_live']:.1f}%")
    row("Near field walkable, front end only", lambda c: f"{100 * c['near_front_end']:.1f}%")
    row("Near field called road (ADE argmax)", lambda c: f"{100 * c['near_road']:.1f}%")
    row("Frames with any walkable area (>1% near field)", lambda c: f"{c['frames_with_walkable_live_pct']}%")
    row("Route status", lambda c: ", ".join(f"{k} {v}" for k, v in sorted(c["navigation_status"].items(), key=lambda kv: -kv[1])))
    row("Sustainable rate (1000 / mean, p95 latency)",
        lambda c: f"{c['sustainable_fps']['at_mean_latency']} / {c['sustainable_fps']['at_p95_latency']} FPS" if "sustainable_fps" in c else "-")
    row("Peak RSS", lambda c: f"{c['cpu']['peak_rss_mb']} MB")
    open(f"{OUT}/comparison.md", "w").write("\n".join(lines) + "\n")
    json.dump(comp, open(f"{OUT}/comparison.json", "w"), indent=2)
    print("\n".join(lines))
    side_by_side(comp)


def side_by_side(comp, scale=1.0):
    caps = [cv2.VideoCapture(f"{OUT}/{c['variant']}/overlay_walk{NAME}.mp4") for c in comp]
    fps = caps[0].get(cv2.CAP_PROP_FPS)
    w, h = int(caps[0].get(cv2.CAP_PROP_FRAME_WIDTH) * scale), int(caps[0].get(cv2.CAP_PROP_FRAME_HEIGHT) * scale)
    top, bar = 34, 30
    title = (f"Mine vs DINOv2 ViT-S/14 ADE20K - Aria walk 1, 0:30-2:30 (unlabelled), live at {comp[0]['fps']:g} FPS"
             + (f" (playback x{comp[0]['playback_speed']:g})" if comp[0].get("playback_speed", 1) != 1 else ""))
    writer = cv2.VideoWriter(f"{OUT}/aria_mine_vs_dinov2_s.mp4", cv2.VideoWriter_fourcc(*"avc1"), fps,
                             (w * len(caps), top + bar + h))
    while True:
        canvas, got = np.zeros((top + bar + h, w * len(caps), 3), np.uint8), False
        canvas[:top] = (90, 90, 90)
        cv2.putText(canvas, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        for k, (c, cap) in enumerate(zip(comp, caps)):
            ok, img = cap.read()
            if ok:
                got = True
                canvas[top + bar:, k * w:(k + 1) * w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            label = (f"{c['label']}  {c['latency_ms']['mean']:.0f} ms, {c['processed']}/{c['frames']} frames, "
                     f"near walkable {100 * c['near_walkable_live']:.0f}%")
            cv2.putText(canvas, label, (k * w + 8, top + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                        cv2.LINE_AA)
        if not got:
            break
        writer.write(canvas)
    writer.release()
    print(f"overlay: {OUT}/aria_mine_vs_dinov2_s.mp4")


def main():
    global OUT, START, END
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--start", type=float, default=START, help="window start, seconds")
    ap.add_argument("--end", type=float, default=END, help="window end, seconds")
    live_replay.add_camera_args(ap)
    args = ap.parse_args()
    OUT, START, END = args.out, args.start, args.end
    os.makedirs(OUT, exist_ok=True)
    if args.variant:
        run_variant(args.variant, args.device, args)
        return
    if not args.summarize:
        for v in VARIANTS:  # one process each: fresh GPU state and a meaningful peak RSS
            if subprocess.run([sys.executable, os.path.abspath(__file__), "--variant", v, "--device", args.device,
                               "--out", OUT, "--start", str(START), "--end", str(END)]
                              + live_replay.camera_cli(args)).returncode:
                raise SystemExit(f"[{v}] failed")
    summarize()


if __name__ == "__main__":
    main()
