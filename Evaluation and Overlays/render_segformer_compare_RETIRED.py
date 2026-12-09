"""RETIRED 2026-12-05: a one-off comparison for the Nov 9 margin decision (adopted). It builds its pipeline from the current
model, which has since moved from SegFormer-B0 sidewalk to SegFormer-B2 ADE20K with the walkable > 0.8 gate, so it no
longer reproduces the Nov 9 comparison and its panel 1 check against runs/sidewalk_final_color (a B0 run) fails on
every frame. Kept for the record. Results: Test Results/SegFormer Front End Test Summary.md.

Side-by-side overlays of the full model (SegFormer, focus area, Sobel, colour difference) with three front ends.

  1  current          AI Glasses Model/sidewalk_system.py before the margin change: 512x512 input, argmax at 1/4 resolution, nearest upsample
  2  margin, 512x512  the same, with the margin post-processing (AI Glasses Model/sidewalk_system.py as it is now)
  3  margin, 672x384  margin post-processing and a 672x384 input

Nothing else differs: the same model weights, device and fp32; the same OpenCV linear resize, RGB swap and
normalisation; the same Sobel and colour difference defaults; the same frames (walk A at 960x540, through the live
image path as simulate_sidewalk.py does; --fast-decode: the reduced decode of the earlier runs). Each frame is scored against its own labels, as simulate_sidewalk.py's processed_no_lag; panel
1 is checked frame by frame against the most recent full run (runs/sidewalk_final_color/per_frame.csv).

The overlay classes, colours and legend are simulate_sidewalk.py's. Writes a video (at the camera rate) and stills of
the target frames.

Camera (live_replay.add_render_args): --fps sets the camera rate (2 or a divisor: every 2/F-th frame) and the video
rate. --live plays each panel's front end as its own live walk (one after another): frames that arrive while it is
busy are dropped, and each panel shows at every camera frame its newest finished result with a LIVE / STALE bar;
performance.json holds each panel's latency, drops and stages. The panel 1 check needs neither (every frame, no lag).

  python3 "Evaluation and Overlays/render_segformer_compare_RETIRED.py"
  python3 "Evaluation and Overlays/render_segformer_compare_RETIRED.py" --limit 60
  python3 "Evaluation and Overlays/render_segformer_compare_RETIRED.py" --limit 60 --live --fps 1
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import csv
import json
import os

import cv2
import numpy as np

import eval_segformer_pipeline as pipeline
import live_replay
from color_difference import ColorDifference
from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
from simulate_sidewalk import (BOTH_COLOR, COLOR_COLOR, FOCUS_COLOR, HOLE_BOTH_COLOR, HOLE_COLOR, HOLE_COLOR_COLOR,
                               HOLE_SOBEL_COLOR, LABEL_COLOR, OTHER_SIDEWALK_COLOR, SOBEL_COLOR, SRC, legend,
                               overlay_classes, text)
from sobel_texture import SobelTexture

OUT = "runs/segformer_compare"
LAST_RUN = "runs/sidewalk_final_color/per_frame.csv"
PANELS = [("1  current: 512x512, argmax + nearest", "current", None),
          ("2  margin, 512x512", "new", (512, 512)),
          ("3  margin, 672x384", "new", (672, 384))]
STILLS = (21, 129, 131, 133, 135, 445, 451, 463)  # the frames with hand-outlined targets
HEADER_H = 50
ITEMS = [("focus area, kept", FOCUS_COLOR), ("SegFormer sidewalk outside focus", OTHER_SIDEWALK_COLOR),
         ("hole in focus (not sidewalk)", HOLE_COLOR), ("Sobel", SOBEL_COLOR), ("colour", COLOR_COLOR),
         ("Sobel + colour", BOTH_COLOR), ("hole + Sobel", HOLE_SOBEL_COLOR), ("hole + colour", HOLE_COLOR_COLOR),
         ("hole + Sobel + colour", HOLE_BOTH_COLOR), ("labelled sidewalk (outline)", LABEL_COLOR)]


def panel(frame, r, gt, title):
    """One frame's overlay, drawn as simulate_sidewalk.render draws it, with a header of its own."""
    classes = overlay_classes(r["sidewalk"], r["focus"], r["anomaly"], r["color_anomaly"])
    blend = frame.copy()
    for mask, c, blended in classes:
        if blended:
            blend[mask] = c
    out = cv2.addWeighted(frame, 0.55, blend, 0.45, 0)
    for mask, c, blended in classes:
        if not blended:
            out[mask] = c
    contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, LABEL_COLOR, 1, cv2.LINE_AA)
    ref = r["refined_focus"]
    tp, fp, fn = (ref & gt).sum(), (ref & ~gt).sum(), (~ref & gt).sum()
    iou = tp / (tp + fp + fn) if tp + fp + fn else float("nan")
    t = r["timing_ms"]
    head = np.zeros((HEADER_H, EVAL_W, 3), np.uint8)
    text(head, title, (10, 20), 0.6)
    text(head, f"refined IoU {iou:.3f}   focus {100 * r['focus'].mean():.1f}%   Sobel {int(r['anomaly'].sum())} px   "
               f"colour {int(r['color_anomaly'].sum())} px, {len(r['color_objects'])} obj   "
               f"segment {t['preprocess_ms'] + t['inference_ms'] + t['postprocess_ms']:.0f} ms", (10, 42), 0.5,
         (0, 255, 255))
    return np.vstack([head, out]), iou


class PanelNav:
    """The shared FrontEnd set to one panel's front end before each call (for live_replay.run_live)."""

    def __init__(self, nav, mode, size):
        self.nav, self.mode, self.size = nav, mode, size
        self.tracker, self.yoloe = None, None

    def process(self, frame, frame_index=None, **kw):
        self.nav.mode = self.mode
        if self.size:
            pipeline.NEW_IN = self.size
        return self.nav.process(frame, frame_index, **kw)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--device")
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--fast-decode", action="store_true",
                    help="the reduced JPEG decode the last full run used (needed for an exact panel 1 check)")
    live_replay.add_render_args(ap)
    args = ap.parse_args()
    live_replay.check_render_args(args)
    OUT = args.out
    os.makedirs(OUT, exist_ok=True)
    nav = pipeline.FrontEnd(args.device, SobelTexture(), ColorDifference())
    last = {int(r["frame"]): float(r["proc_iou"]) for r in csv.DictReader(open(LAST_RUN)) if r["walk"] == "A"
            and r["proc_iou"] != ""}
    paths = [f"{SRC}/{i:06d}.jpg" for i in range(1, args.limit + 1)]
    step = live_replay.frame_step(args.fps, live_replay.DATASET_FPS, "dataset_flip")
    keep = list(range(0, len(paths), step))
    fps = live_replay.DATASET_FPS / step
    frames = live_replay.load_frames([paths[i] for i in keep], args.camera_res, args.fast_decode)
    nums = [i + 1 for i in keep]
    kw = live_replay.process_kw(frames)
    print(f"{len(frames)} camera frames ({fps:g} FPS camera) at {frames[0].shape[1]}x{frames[0].shape[0]}, "
          f"{'live, one walk per panel' if args.live else 'every frame in order'}", flush=True)
    width = 3 * EVAL_W
    foot_h = legend(np.zeros((1, width, 3), np.uint8), ITEMS, 22, draw=False) + 10
    writer = None
    mismatch = []

    def make_draw(k, title):
        def draw(r):
            i = r["frame"]
            tile, iou = panel(live_replay.shown_frame(r, frames), r, gt_mask(paths[keep[i]][:-4] + ".json"), title)
            if k == 0 and not args.live and nums[i] in last and not np.isnan(iou) and abs(iou - last[nums[i]]) > 1e-4:
                mismatch.append((nums[i], round(iou, 4), last[nums[i]]))
            return tile
        return draw

    draws = [make_draw(k, title) for k, (title, _, _) in enumerate(PANELS)]
    pnavs = [PanelNav(nav, mode, size) for _, mode, size in PANELS]
    perf = {}
    if args.live:
        live_replay.warn_playback(args.playback_speed)
        lrs = []
        for k, pn in enumerate(pnavs):
            live_replay.warmup(pn, frames)
            lr = live_replay.LiveRender(draws[k])
            print(f"[panel {k + 1}] playing live at {fps:g} FPS (playback x{args.playback_speed:g})...", flush=True)
            lr.run(pn, frames, np.arange(len(frames)), fps, len(frames), args, nav.device)
            perf[PANELS[k][0]] = live_replay.render_performance(lr, len(frames), fps, args, device=nav.device)
            lrs.append(lr)
        tiles_at = lambda i: [lr.panel(i, f"frame {nums[i]}") for lr in lrs]
        json.dump(perf, open(f"{OUT}/performance.json", "w"), indent=2, default=str)
    else:
        def tiles_at(i):
            out = []
            for k, pn in enumerate(pnavs):
                r = pn.process(frames[i], i, **kw)
                r["frame"] = i
                out.append(draws[k](r))
            return out
    for i in range(len(frames)):
        tiles = tiles_at(i)
        foot = np.zeros((foot_h, width, 3), np.uint8)
        text(foot, f"walk A  frame {nums[i]}", (width - 160, 22), 0.5)
        legend(foot, ITEMS, 22)
        img = np.vstack([np.hstack(tiles), foot])
        if writer is None:
            writer = cv2.VideoWriter(f"{OUT}/overlay_walkA.mp4", cv2.VideoWriter_fourcc(*"avc1"), fps,
                                     (img.shape[1], img.shape[0]))
        writer.write(img)
        if nums[i] in STILLS:
            cv2.imwrite(f"{OUT}/frame_{nums[i]:06d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(frames)}", flush=True)
    writer.release()
    if not args.live:
        print(f"panel 1 vs last full run: {len(mismatch)} frames differ in refined IoU by > 1e-4 {mismatch[:10]}"
              + ("" if args.fast_decode else " (the last run used the reduced decode: add --fast-decode for an exact "
                                             "check)"))
    print(f"wrote {OUT}/overlay_walkA.mp4 and stills of frames {STILLS}")

if __name__ == "__main__":
    main()
