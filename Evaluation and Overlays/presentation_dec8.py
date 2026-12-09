"""Presentation videos for Dec 8: my model vs NVIDIA SegFormer-B2 alone vs Meta DINOv2 ViT-S/14, live at a 10 FPS
camera on the current pipeline (DP planner, smooth Point C rule), plus my model alone on both datasets.

Models (each replaces only the segmentation front end, as in compare_models_overlay.py):
  mine               the full model (simulate_sidewalk.build_navigator defaults: SegFormer-B2 ADE20K fp16, cutoff
                     0.8, YOLOE expansion, Sobel / colour checks, tracking, navigation)
  segformer_b2_ade   NVIDIA SegFormer-B2 ADE20K alone: the same checkpoint my model starts from, out of the box
                     (processor defaults, fp32, argmax sidewalk + path, no cutoff, no YOLOE)
  dinov2_s           Meta DINOv2 ViT-S/14 + Meta's ADE20K head: Meta's best stand-alone model in the front-end
                     comparison (Test Results/Front-End Comparison Test Summary.md)
The NVIDIA and Meta front ends feed the same checks, tracker and navigation as mine.

Datasets: dataset_flip walk A frames 1-600 (2 FPS walk released every 100 ms) and WalkingTours Singapore 8:07-10:00
(every 3rd frame of the 30 FPS video). Live replay: newest frame wins, frames that arrive while busy are dropped,
bench_env's fixed machine settings; each model runs in its own process. Every video frame (10 per second, real time)
shows, per tile, the frame the newest finished result was computed on, held until the next result.

Drawing is done after the live runs, from their saved results, and is never timed. Videos (runs/PRESENTATIONDEC8/):
  1_comparison__walkA_frames1-600.mp4              mine | NVIDIA B2 alone | Meta DINOv2-S: safe area (green) + route
  1_comparison__WalkingTours_8m07s-10m00s.mp4      the same on WalkingTours
  2_my_model_route__WalkingTours_vs_walkA.mp4      my model on both datasets: route / red recovery arrow only
  3_my_model_technical__WalkingTours_vs_walkA.mp4  my model on both datasets: full technical overlay + tracking grid
In the side-by-side videos walk A (60 s) loops to fill the WalkingTours window (113 s).

  /usr/bin/python3 "Evaluation and Overlays/presentation_dec8.py"                   # run everything, then draw
  /usr/bin/python3 "Evaluation and Overlays/presentation_dec8.py" --compose-only    # only redraw the videos
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))
import argparse
import copy
import json
import os
import subprocess
import sys

import compare_models_overlay as cmo  # changes to the repo root
import cv2
import numpy as np
import torch

import live_replay
import model_config as cfg
import presentation_overlay as pres
import simulate_sidewalk as sim
from compare_front_ends import ADE_WALKABLE, FRONT_ENDS, SegformerFront

OUT = "runs/PRESENTATIONDEC8"
MODELS = ("mine", "segformer_b2_ade", "dinov2_s")
WT_START, WT_END = "8:07", "10:00"
FRONT_ENDS["segformer_b2_ade"] = lambda device: SegformerFront(device, cfg.SEG_MODEL, ADE_WALKABLE)
cmo.TITLES["segformer_b2_ade"] = "NVIDIA SegFormer-B2 ADE20K (alone)"
cmo.LOGOS["segformer_b2_ade"] = "runs/logos/nvidia.png"
cmo.SLUGS["segformer_b2_ade"] = "segformer-b2-ade20k"
SAFE = np.array((60, 205, 70), np.float32)  # BGR green: the area the planner treats as safe
SAFE_ALPHA = 0.42
SAFE_EDGE = (30, 150, 40)


# ---------------------------------------------------------------------------------------------------------------------
# live runs: compare_models_overlay.run_variant, plus (off the clock) each result's safe mask, and for my model the
# technical overlay (simulate_sidewalk.render with the tracking grid, showing the last processed frame)
# ---------------------------------------------------------------------------------------------------------------------
_pack, _evaluate = sim.pack_result, sim.evaluate_walk


def pack_with_safe(r):
    """sim.pack_result, keeping the planner's safe mask (focus area minus confirmed obstacle boxes) packed."""
    n = r.get("navigation")
    if n is not None and n.get("safe") is not None:
        r["safe_mask"], r["safe_shape"] = np.packbits(n["safe"]), n["safe"].shape
    _pack(r)


def evaluate_with_overlay(name, frames, slots, n_slots, gts, run, fps, device, video, out, *a, **kw):
    res = run["results"]
    shape = next((r["safe_shape"] for r in res if "safe_shape" in r), (sim.FRAME_H, sim.FRAME_W))
    empty = np.packbits(np.zeros(shape, bool))
    np.savez_compressed(f"{out}/safe_masks.npz", frame=np.array([r["frame"] for r in res]),
                        safe=np.stack([r.get("safe_mask", empty) for r in res]), shape=np.array(shape))
    if os.path.basename(out) == "mine":
        video = True
        kw.update(grid=True, show_processed=True)
    return _evaluate(name, frames, slots, n_slots, gts, run, fps, device, video, out, *a, **kw)


sim.pack_result, sim.evaluate_walk = pack_with_safe, evaluate_with_overlay


def ds_args(args, data):
    a = copy.copy(args)
    a.data = data
    a.out = f"{args.root}/run_data"
    return a


# ---------------------------------------------------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------------------------------------------------
TW, TH = cmo.TILE_W, cmo.TILE_H


def draw_safe(img, packed, shape):
    m = np.unpackbits(packed)[: shape[0] * shape[1]].reshape(shape).astype(np.uint8) * 255
    m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    a = (cv2.GaussianBlur(m, (0, 0), 1.2).astype(np.float32) / 255 * SAFE_ALPHA)[..., None]
    img[:] = (img * (1 - a) + SAFE * a).astype(np.uint8)
    contours, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, SAFE_EDGE, 2, cv2.LINE_AA)


class Tile:
    """One model on one dataset, replayed slot by slot at the camera rate: the last processed frame with its result.
    mode: "safe" (green safe area + route), "route" (route only) or "technical" (the run's rendered technical overlay)."""

    def __init__(self, args, variant, mode, label, logo=None):
        self.args, self.mode, self.logo = args, mode, logo
        self.dir = f"{cmo.out_dir(args)}/model_runs/{variant}"
        self.routes = json.load(open(f"{self.dir}/routes.json"))
        self.summary = json.load(open(f"{self.dir}/summary.json"))
        self.n = self.routes["n_slots"]
        self.rate = self.routes["fps"] * self.routes["speed"]
        self.label = label
        if mode == "safe":
            z = np.load(f"{self.dir}/safe_masks.npz")
            self.safe, self.shape = z["safe"], tuple(z["shape"])
        self.reset()

    def reset(self):
        self.ready = -1
        if self.mode == "technical":
            name = "A" if self.args.data == "walkA" else "Video"
            self.cap = cv2.VideoCapture(f"{self.dir}/overlay_walk{name}.mp4")
        else:
            self.reader = cmo.FrameReader(self.args, self.routes)

    def frame(self, j):
        """The tile for camera slot j (walk A loops: slot j mod its length)."""
        if j and j % self.n == 0:
            self.reset()
        j %= self.n
        if self.mode == "technical":
            ok, img = self.cap.read()
            return cv2.resize(img, (TW, TH), interpolation=cv2.INTER_CUBIC)
        r = self.routes
        nxt = r["arrive"][0] - r["slots"][0] / self.rate + (j + 1) / self.rate
        res = r["results"]
        while self.ready + 1 < len(res) and res[self.ready + 1]["end"] <= nxt:
            self.ready += 1
        if self.ready < 0:
            return self.reader.get(0)
        q = res[self.ready]
        img = self.reader.get(q["frame"])
        if self.mode == "safe":
            draw_safe(img, self.safe[self.ready], self.shape)
        pres.draw_nav(img, q, TW / r["nav_w"], r["nav_h"], r["camera_height"])
        return img


def bar(tile):
    c = tile.summary
    nums = [f"live IoU {c['live']['iou']:.3f}"] if "live" in c else []
    nums += [f"latency {c['latency_ms']['mean']:.0f} ms", f"{c['processed']} of {c['frames']} frames processed"]
    return cmo.text_bar(TW, cmo.LABEL_H, [(tile.label, (22, 9), 24, True, (255, 255, 255)),
                                          ("   ·   ".join(nums), (22, 38), 17, False, (190, 200, 210))])


def compose(tiles, path, title):
    n = max(t.n for t in tiles)
    rate = tiles[0].rate
    W, H = TW * len(tiles), cmo.TITLE_H + cmo.LABEL_H + TH
    top = np.zeros((cmo.TITLE_H + cmo.LABEL_H, W, 3), np.uint8)
    top[:cmo.TITLE_H] = cmo.text_bar(W, cmo.TITLE_H, [(title, (22, 15), 22, False, (235, 235, 235))])
    for k, t in enumerate(tiles):
        top[cmo.TITLE_H:, k * TW:(k + 1) * TW] = bar(t)
        if k:
            top[cmo.TITLE_H + 10:cmo.TITLE_H + cmo.LABEL_H - 10, k * TW:k * TW + 1] = (70, 70, 70)
    plates = [cmo.logo_plate(t.logo, 46) if t.logo else None for t in tiles]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), rate, (W, H))
    y = cmo.TITLE_H + cmo.LABEL_H
    for j in range(n):
        canvas = np.empty((H, W, 3), np.uint8)
        canvas[:y] = top
        for k, t in enumerate(tiles):
            x = k * TW
            canvas[y:, x:x + TW] = t.frame(j)
            if k:
                canvas[y:, x:x + 2] = cmo.BG
            if plates[k] is not None:
                put = plates[k][0]
                cmo.put_plate(canvas, plates[k], x + TW - put.shape[1] - 18, y + 18)
        writer.write(canvas)
    writer.release()
    print(f"  {path}: {W}x{H}, {n} frames at {rate:g} FPS ({n / rate:.1f} s)")


def compose_all(args):
    os.makedirs(args.root, exist_ok=True)
    walk, wt = ds_args(args, "walkA"), ds_args(args, "video")
    nw = f"walk A frames 1-{args.limit or cmo.WALK_FRAMES}"
    mmss = lambda t: f"{int(t // 60)}:{int(round(t % 60)):02d}"
    nv = f"WalkingTours Singapore {mmss(args.start)}-{mmss(args.end)}"
    live = "live at a 10 FPS camera, showing the last processed frame"
    md = ["# Presentation videos, Dec 8", "", __doc__.split("\n\n")[1], ""]
    for a, where in ((walk, nw), (wt, nv)):
        tiles = [Tile(a, v, "safe", cmo.TITLES[v], v) for v in MODELS]
        tag = cmo.data_tag(a).rsplit("_", 1)[0]
        compose(tiles, f"{args.root}/1_comparison__{tag}.mp4",
                f"My model vs NVIDIA SegFormer-B2 vs Meta DINOv2 ViT-S  —  {where}, {live}  ·  green: safe area")
        md.append(cmo.table([t.summary for t in tiles], a.data == "walkA", where, "").replace("# ", "## ", 1))
    tw, tv = cmo.data_tag(wt).rsplit("_", 1)[0], cmo.data_tag(walk).rsplit("_", 1)[0]
    for mode, name, what in (("route", "2_my_model_route", "route"),
                             ("technical", "3_my_model_technical", "full technical overlay + tracking grid")):
        tiles = [Tile(wt, "mine", mode, f"My model  ·  {nv}"), Tile(walk, "mine", mode, f"My model  ·  {nw} (loops)")]
        compose(tiles, f"{args.root}/{name}__{tw}_vs_{tv}.mp4", f"My model  —  {what}, {live}")
    open(f"{args.root}/README.md", "w").write("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", choices=("walkA", "video", "both"), default="both")
    ap.add_argument("--variant", choices=MODELS, help="run one model on one dataset in this process")
    ap.add_argument("--rerun", action="store_true", help="rerun models that already have a run")
    ap.add_argument("--compose-only", action="store_true", help="only redraw the videos")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--source", default=cmo.SOURCE)
    ap.add_argument("--start", type=sim.seconds, default=sim.seconds(WT_START))
    ap.add_argument("--end", type=sim.seconds, default=sim.seconds(WT_END))
    ap.add_argument("--name", help="video's name in folder names (default: its folder)")
    ap.add_argument("--root", default=OUT, help="output folder")
    ap.add_argument("--limit", type=int, default=0, help="walk A: first N frames only (smoke test)")
    live_replay.add_camera_args(ap, fps_help="camera frames per second (default 10)")
    ap.set_defaults(fps=cmo.FPS)
    sim.add_model_args(ap)
    args = ap.parse_args()
    if args.variant:
        live_replay.bench_env.setup(args)
        cmo.run_variant(args.variant, ds_args(args, args.data))
        return
    if not args.compose_only:
        live_replay.bench_env.setup(args)  # refuse before loading anything
        passthru = [x for x in sys.argv[1:] if x != "--rerun"]
        for d in (("walkA", "video") if args.data == "both" else (args.data,)):
            for v in MODELS:
                done = os.path.exists(f"{cmo.out_dir(ds_args(args, d))}/model_runs/{v}/summary.json")
                if done and not args.rerun:
                    continue
                cmd = [sys.executable, os.path.abspath(__file__)] + passthru + ["--data", d, "--variant", v]
                if subprocess.run(cmd).returncode:
                    raise SystemExit(f"[{d} {v}] failed")
    compose_all(args)


if __name__ == "__main__":
    main()
