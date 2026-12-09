"""Model comparison overlays: my model against NVIDIA and Meta segmenters, on the current pipeline, live at a 10 FPS
camera.

Models (each replaces only the segmentation front end; the rest of the pipeline is the current one, including the DP
route planner):
  mine              the full model exactly as simulate_sidewalk.py builds it (simulate_sidewalk.build_navigator with
                    its defaults: SegFormer-B2 ADE20K fp16, walkable softmax > 0.8, YOLOE expansion, checks, tracking,
                    navigation)
  --set best (the best NVIDIA and Meta models of the Nov 30 front-end comparison, Test Results/Front-End Comparison
  Test Summary.md; also the lightest that ran in it):
    segformer_b5_ade  NVIDIA SegFormer-B5 ADE20K (640)
    dinov2_s          Meta DINOv2 ViT-S/14 + Meta's ADE20K head
  --set light (the smallest stand-alone model of each family):
    segformer_b0_ade  NVIDIA SegFormer-B0 ADE20K (512, 3.7 M parameters), argmax sidewalk + path
    dinov2_s          Meta DINOv2 ViT-S/14, as in the best set: still the lightest Meta model that segments on its
                      own (SAM 2.1-tiny was left out: it needs a box prompt from my SegFormer-B2 focus area, so it is
                      not a Meta-only model)
The NVIDIA and Meta front ends run as in compare_front_ends.py (out of the box, no YOLOE expansion) and feed the same
Sobel / colour checks, tracker and navigation, built from the same options as mine. My model runs once per dataset and
and a model in both sets run once per dataset and are shared (rerun them with --rerun).

Live replay: live_replay.run_live (newest frame wins, frames that arrive while the model is busy are dropped,
bench_env's fixed machine settings). Each model runs in its own process.
  --data walkA   dataset_flip walk A frames 1-600 (labelled: live IoU). The walk was recorded at 2 FPS (frames about one
                 step apart), so a 10 FPS camera is the 2 FPS walk played 5x faster: frames arrive every 100 ms
                 (--playback-speed 5), as fast as a 10 FPS camera, and the tracker's motion stays per recorded frame.
  --data video   a video window (default WalkingTours Singapore 8:00-10:00) at a 10 FPS camera (every 3rd frame of
                 the 30 FPS video); unlabelled, so no IoU.

Overlays, in the presentation style (presentation_overlay.draw_route: the planned route as a guide line, nothing
else; no route: nothing drawn): every video frame (10 per second, real time) shows, for each model, the frame its
newest finished result was computed on, read from the source at full resolution, with that result's route, held until
the next result finishes. A slow model freezes and falls behind. Each tile has its company's logo (runs/logos/) in
the top-right corner; the bars above the tiles give the model and its live numbers. Drawing is done after the live
run from its saved routes (model_runs/<model>/routes.json) and is never timed.
  my model alone, and the three side by side

  python3 "Evaluation and Overlays/compare_models_overlay.py"                              # walk A, best set
  python3 "Evaluation and Overlays/compare_models_overlay.py" --set light                  # walk A, smallest models
  python3 "Evaluation and Overlays/compare_models_overlay.py" --data video --set light     # WalkingTours 8:00-10:00
  python3 "Evaluation and Overlays/compare_models_overlay.py" --set light --summarize      # only rebuild the overlays
Outputs, one folder per dataset, then one per model run and one per overlay:
  runs/model_comparison/<walkA_frames1-600_10fps | WalkingTours_8m00s-10m00s_10fps>/
    model_runs/<model>/                         summary.json, per_frame.csv, routes.json (what the overlays draw)
    mine_only/                                  mine_only__<dataset>.mp4, summary.md
    mine_vs_nvidia-<model>_vs_meta-<model>/     <same name>__<dataset>.mp4, comparison.md, comparison.json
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
import cv2
import numpy as np
import torch

import live_replay
import presentation_overlay as pres
import simulate_sidewalk as sim
from PIL import Image, ImageDraw, ImageFont
from compare_front_ends import FRONT_ENDS, FrontEndNavigator, load_gts
from feature_tracking import tracker
from sidewalk_system import color_check
from sobel_texture import SobelTexture

SETS = {"best": ("segformer_b5_ade", "dinov2_s"), "light": ("segformer_b0_ade", "dinov2_s")}  # (NVIDIA, Meta)
VARIANTS = ("mine",) + tuple(v for vs in SETS.values() for v in vs)
TITLES = {"mine": "My model", "segformer_b5_ade": "NVIDIA SegFormer-B5 ADE20K", "dinov2_s": "Meta DINOv2 ViT-S/14 ADE20K",
          "segformer_b0_ade": "NVIDIA SegFormer-B0 ADE20K"}
SLUGS = {"segformer_b5_ade": "segformer-b5-ade20k", "dinov2_s": "dinov2-vits14-ade20k",
         "segformer_b0_ade": "segformer-b0-ade20k"}  # folder and file names
LOGOS = {"segformer_b5_ade": "runs/logos/nvidia.png", "segformer_b0_ade": "runs/logos/nvidia.png",
         "dinov2_s": "runs/logos/meta.png"}
FPS = 10.0  # camera frames per second (wall clock)
WALK_FRAMES = 600  # dataset_flip walk A frames 1-600 (601-1200 are mirrored copies)
SOURCE = "data/WalkingTours/Singapore_first10min.mp4"
START, END = "8:00", "10:00"
OUT = "runs/model_comparison"


def data_tag(args):
    """The dataset folder's name: what was replayed, which part and at what camera rate."""
    if args.data == "walkA":
        return f"walkA_frames1-{args.limit or WALK_FRAMES}_{args.fps:g}fps"
    tag = lambda t: f"{int(t // 60)}m{int(t % 60):02d}s"
    name = args.name or os.path.basename(os.path.dirname(os.path.abspath(args.source))) or "video"
    return f"{name}_{tag(args.start)}-{tag(args.end)}_{args.fps:g}fps"


def out_dir(args):
    return f"{args.out}/{data_tag(args)}"


def set_name(variants):
    nvidia, meta = variants
    return f"mine_vs_nvidia-{SLUGS[nvidia]}_vs_meta-{SLUGS[meta]}"


def run_variant(variant, args):
    out_root = out_dir(args)
    out = f"{out_root}/model_runs/{variant}"
    os.makedirs(out, exist_ok=True)
    if args.data == "walkA":
        paths = sorted(glob.glob(f"{sim.SRC}/*.jpg"))[:WALK_FRAMES]
        gts = load_gts(paths, out_root)[: args.limit or None]
        paths = paths[: args.limit or None]
        frames = live_replay.load_frames(paths)
        slots, n_slots, fps, t0 = np.arange(len(frames)), len(frames), sim.FPS, None
        speed = args.fps / fps  # 2 FPS walk, frames released every 1/args.fps s
        name, step = "A", 1
    else:
        cap = cv2.VideoCapture(args.source)
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        step = live_replay.frame_step(args.fps, vfps, "the video")
        frames, slots, n_slots, fps, t0, _ = sim.load_video(args.source, args.start, args.end, step)
        speed, gts, name = 1.0, None, "Video"
    print(f"[{variant}] {len(frames)} frames, {fps:g} FPS camera x{speed:g} = a frame every {1000 / (fps * speed):.0f} ms")

    args.forward_px = live_replay.scaled_forward_px(args.forward_px, fps)  # tracker motion is per camera frame
    t = time.perf_counter()
    if variant == "mine":
        nav = sim.build_navigator(args)  # the live simulation's own model
    else:
        track = tracker(args)
        nav = FrontEndNavigator(FRONT_ENDS[variant](args.device),
                                SobelTexture(args.sobel_window, args.sobel_threshold) if args.sobel else None,
                                color_check(args), track, args.side if args.navigation and track else None,
                                args.camera_height)
        nav.nav_planner = args.nav_planner
    nav.camera_fps = fps * speed  # time-based navigation settings (route easing, cue rate limit)
    load_s = round(time.perf_counter() - t, 1)
    cold = live_replay.cold_start_ms(nav, frames[0])
    live_replay.warmup(nav, frames)
    print(f"[{variant}] playing {n_slots / (fps * speed):.1f} s live on {args.device}...")
    run = sim.run_live(nav, frames, slots, fps, n_slots, speed=speed, capture_ms=args.capture_latency_ms,
                       device=args.device)
    results = run["results"]
    # the "raw model" baseline becomes each model's own front-end mask (no pipeline, no lag), as compare_front_ends
    front = {r["frame"]: sim.unpack(r["sidewalk_mask"]) for r in results}
    sim.baseline_masks = lambda frames_, idxs, device_: {i: front[i] for i in idxs}
    s, rows = sim.evaluate_walk(name, sim.LiveView(frames), slots, n_slots, gts, run, fps, args.device, False, out,
                                t0=t0, speed=speed, target_ms=args.latency_target_ms,
                                display_ms=args.display_latency_ms)
    with open(f"{out}/per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    routes = {"fps": fps, "speed": speed, "n_slots": int(n_slots), "slots": [int(x) for x in slots],
              "arrive": [float(x) for x in run["arrive"]], "t0": t0, "step": step, "nav_h": sim.FRAME_H,
              "nav_w": sim.FRAME_W, "camera_height": args.camera_height,
              "results": [{"frame": int(r["frame"]), "end": float(r["end"]),
                           "status": (r.get("navigation") or {}).get("status", "no_path"),
                           "path": [[int(x), int(y)] for x, y in ((r.get("navigation") or {}).get("path") or [])],
                           "recovery": (r.get("navigation") or {}).get("recovery")}
                          for r in results]}
    json.dump(routes, open(f"{out}/routes.json", "w"))
    s.update({"variant": variant, "label": TITLES[variant], "load_s": load_s, "cold_start_ms": cold,
              "camera_fps": fps * speed, "recorded_fps": fps, "playback_speed": speed,
              "bench": live_replay.bench_env.record()})
    json.dump(s, open(f"{out}/summary.json", "w"), indent=2, default=str)
    iou = f"live IoU {s['live']['iou']:.3f}, " if gts is not None else ""
    print(f"[{variant}] {iou}{s['processed']}/{s['frames']} processed, latency {s['latency_ms']['mean']} ms "
          f"(p95 {s['latency_ms']['p95']}), routes {s.get('navigation_status')}")


# ---------------------------------------------------------------------------------------------------------------------
# overlays
# ---------------------------------------------------------------------------------------------------------------------
TILE_W, TILE_H = 1280, 720  # each model's tile
TITLE_H, LABEL_H = 56, 64  # title bar, per-tile label bar
BG = (24, 22, 20)  # bars (BGR)


def font(size, bold=False):
    f = pres.FONT if hasattr(pres, "FONT") else "/System/Library/Fonts/HelveticaNeue.ttc"
    try:
        for idx in range(16):
            ft = ImageFont.truetype(f, size, index=idx)
            name = " ".join(ft.getname())
            if ("Bold" in name) == bold and "Italic" not in name and "Condensed" not in name:
                return ft
    except OSError:
        pass
    return ImageFont.load_default()


def text_bar(w, h, lines):
    """A dark bar with text, as a BGR image. lines: (text, (x, y), size, bold, RGB colour)."""
    im = Image.new("RGB", (w, h), BG[::-1])
    d = ImageDraw.Draw(im)
    for t, xy, size, bold, col in lines:
        d.text(xy, t, font=font(size, bold), fill=col)
    return np.asarray(im)[:, :, ::-1].copy()


def logo_plate(variant, h):
    """(BGR plate, alpha) with the company's logo on a white rounded plate, or a 'MY MODEL' badge for mine."""
    pad = max(h // 6, 4)
    if variant in LOGOS:
        im = cv2.imread(LOGOS[variant], cv2.IMREAD_UNCHANGED)
        lh = h - 2 * pad
        im = cv2.resize(im, (int(im.shape[1] * lh / im.shape[0]), lh), interpolation=cv2.INTER_AREA)
        a = im[..., 3:4].astype(np.float32) / 255
        content = (im[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    else:
        ft = font(int(h * 0.5), True)
        box = ft.getbbox("MY MODEL")
        im = Image.new("RGB", (box[2] + 2, h - 2 * pad), (255, 255, 255))
        ImageDraw.Draw(im).text((0, (h - 2 * pad - box[3] - box[1]) // 2 - box[1] // 2), "MY MODEL", font=ft,
                                fill=(20, 40, 60))
        content = np.asarray(im)[:, :, ::-1].copy()
    plate = np.full((h, content.shape[1] + 2 * pad, 3), 255, np.uint8)
    plate[pad:pad + content.shape[0], pad:pad + content.shape[1]] = content
    mask = np.zeros(plate.shape[:2], np.uint8)
    r, W = pad, plate.shape[1]
    cv2.rectangle(mask, (r, 0), (W - r - 1, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (W - 1, h - r - 1), 255, -1)
    for cx, cy in ((r, r), (W - r - 1, r), (r, h - r - 1), (W - r - 1, h - r - 1)):
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return plate, mask.astype(np.float32)[..., None] / 255


def put_plate(img, plate, x, y, opacity=0.94):
    p, m = plate
    roi = img[y:y + p.shape[0], x:x + p.shape[1]]
    a = m * opacity
    roi[:] = (roi * (1 - a) + p * a).astype(np.uint8)


class FrameReader:
    """The frames one model's tile shows, at full resolution, read forward only (each tile's frame never goes back)."""

    def __init__(self, args, routes):
        self.walk = args.data == "walkA"
        self.idx = -1
        self.img = None
        if self.walk:
            self.paths = sorted(glob.glob(f"{sim.SRC}/*.jpg"))
        else:
            self.cap = cv2.VideoCapture(args.source)
            vfps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.first = int(round(routes["t0"] * vfps))
            self.step, self.slots = routes["step"], routes["slots"]
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.first)
            self.pos = self.first

    def get(self, i):
        """Camera frame i, at the tile size."""
        if i != self.idx:
            if self.walk:
                img = cv2.imread(self.paths[i])
            else:
                want = self.first + self.slots[i] * self.step
                while self.pos < want:
                    self.cap.grab()
                    self.pos += 1
                ok, img = self.cap.read()
                self.pos += 1
            self.img = cv2.resize(img, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
            self.idx = i
        return self.img.copy()


def label_bar(c, labelled):
    nums = []
    if labelled:
        nums.append(f"live IoU {c['live']['iou']:.3f}")
    nums += [f"latency {c['latency_ms']['mean']:.0f} ms", f"{c['processed']} of {c['frames']} frames processed"]
    return text_bar(TILE_W, LABEL_H, [(c["label"], (22, 9), 24, True, (255, 255, 255)),
                                       ("   ·   ".join(nums), (22, 38), 17, False, (190, 200, 210))])


def compose(comp, root, path, title, args, labelled):
    """The models side by side in the presentation style, at 10 FPS real time: each tile holds the frame its newest
    finished result was computed on, with that result's route, until the next result finishes."""
    runs = [json.load(open(f"{root}/model_runs/{c['variant']}/routes.json")) for c in comp]
    r0 = runs[0]
    rate = r0["fps"] * r0["speed"]
    n_slots = r0["n_slots"]
    readers = [FrameReader(args, r) for r in runs]
    W, H = TILE_W * len(comp), TITLE_H + LABEL_H + TILE_H
    top = np.zeros((TITLE_H + LABEL_H, W, 3), np.uint8)
    top[:TITLE_H] = text_bar(W, TITLE_H, [(title, (22, 15), 22, False, (235, 235, 235))])
    for k, c in enumerate(comp):
        top[TITLE_H:, k * TILE_W:(k + 1) * TILE_W] = label_bar(c, labelled)
        if k:
            top[TITLE_H + 10:TITLE_H + LABEL_H - 10, k * TILE_W:k * TILE_W + 1] = (70, 70, 70)
    plates = [logo_plate(c["variant"], 46) for c in comp]
    scale = TILE_W / r0["nav_w"]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), rate, (W, H))
    state = [{"ready": -1} for _ in comp]
    for j in range(n_slots):
        canvas = np.empty((H, W, 3), np.uint8)
        canvas[:TITLE_H + LABEL_H] = top
        for k, (r, rd, st) in enumerate(zip(runs, readers, state)):
            cap = r["arrive"][0] - r["slots"][0] / rate  # capture latency
            nxt = cap + (j + 1) / rate
            res = r["results"]
            while st["ready"] + 1 < len(res) and res[st["ready"] + 1]["end"] <= nxt:  # newest result ready
                st["ready"] += 1
            if st["ready"] >= 0:
                q = res[st["ready"]]
                img = rd.get(q["frame"])
                pres.draw_nav(img, q, scale, r["nav_h"], r["camera_height"])
            else:  # no result yet: the first camera frame, nothing drawn
                img = rd.get(0)
            x = k * TILE_W
            canvas[TITLE_H + LABEL_H:, x:x + TILE_W] = img
            if k:
                canvas[TITLE_H + LABEL_H:, x:x + 2] = BG
            p = plates[k][0]
            put_plate(canvas, plates[k], x + TILE_W - p.shape[1] - 18, TITLE_H + LABEL_H + 18)
        writer.write(canvas)
    writer.release()
    print(f"  {path}: {W}x{H}, {n_slots} frames at {rate:g} FPS")


def table(comp, labelled, title, intro):
    lines = [f"# {title}", "", intro, "", "| | " + " | ".join(c["label"] for c in comp) + " |",
             "|---|" + "---|" * len(comp)]
    row = lambda k, f: lines.append(f"| {k} | " + " | ".join(f(c) for c in comp) + " |")
    if labelled:
        row("Live IoU / P / R / F1", lambda c: " / ".join(f"{c['live'][m]:.3f}" for m in ("iou", "precision", "recall", "f1")))
        row("Front end only IoU", lambda c: f"{c['raw_model_baseline']['iou']:.3f}" if "raw_model_baseline" in c else "-")
    row("Frames processed", lambda c: f"{c['processed']}/{c['frames']} ({c['dropped_pct']}% dropped)")
    row("Latency mean / p95", lambda c: f"{c['latency_ms']['mean']:.0f} / {c['latency_ms']['p95']:.0f} ms")
    row("Route status", lambda c: ", ".join(f"{k} {v}" for k, v in sorted(c.get("navigation_status", {}).items(),
                                                                         key=lambda kv: -kv[1])))
    row("Fixed bench settings", lambda c: str(c["bench"].get("controlled")))
    row("Model run", lambda c: f"`model_runs/{c['variant']}/`")
    return "\n".join(lines) + "\n"


def summarize(args):
    root = out_dir(args)
    load = lambda v: json.load(open(f"{root}/model_runs/{v}/summary.json"))
    have = lambda v: os.path.exists(f"{root}/model_runs/{v}/summary.json")
    labelled = args.data == "walkA"
    where = (f"dataset_flip walk A frames 1-{args.limit or WALK_FRAMES}" if labelled else
             f"{os.path.basename(args.source)} {sim.clock(args.start)}-{sim.clock(args.end)}")
    rate = (f"live, a frame every {1000 / args.fps:.0f} ms ({args.fps:g} FPS: the 2 FPS walk at x{args.fps / sim.FPS:g})"
            if labelled else f"live at a {args.fps:g} FPS camera")
    head = f"{where}, {rate}, showing the last processed frame"
    intro = (f"{rate[0].upper() + rate[1:]}; current pipeline (DP planner). The overlay shows the last processed frame, "
             "held until the next result.")
    tag = data_tag(args)
    if have("mine"):
        mine = [load("mine")]
        d = f"{root}/mine_only"
        os.makedirs(d, exist_ok=True)
        open(f"{d}/summary.md", "w").write(table(mine, labelled, f"My model: {where}", intro))
        compose(mine, root, f"{d}/mine_only__{tag}.mp4", f"My model  —  {head}", args, labelled)
    variants = ("mine",) + SETS[args.set]
    if all(have(v) for v in variants):
        comp = [load(v) for v in variants]
        name = set_name(SETS[args.set])
        d = f"{root}/{name}"
        os.makedirs(d, exist_ok=True)
        md = table(comp, labelled, f"My model vs NVIDIA vs Meta: {where}", intro)
        open(f"{d}/comparison.md", "w").write(md)
        json.dump(comp, open(f"{d}/comparison.json", "w"), indent=2, default=str)
        print(md)
        compose(comp, root, f"{d}/{name}__{tag}.mp4", f"My model vs NVIDIA vs Meta  —  {head}", args, labelled)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", choices=("walkA", "video"), default="walkA")
    ap.add_argument("--set", choices=tuple(SETS), default="best",
                    help="NVIDIA and Meta models: best (SegFormer-B5 ADE20K, DINOv2 ViT-S) or light (SegFormer-B0 "
                         "ADE20K, DINOv2 ViT-S)")
    ap.add_argument("--rerun", action="store_true", help="rerun models this dataset already has a run of")
    ap.add_argument("--variant", choices=VARIANTS, help="run one model in this process (default: the set, one process each)")
    ap.add_argument("--summarize", action="store_true", help="only rebuild the tables and overlays")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--source", default=SOURCE, help="with --data video")
    ap.add_argument("--start", type=sim.seconds, default=sim.seconds(START), help="with --data video: m:ss")
    ap.add_argument("--end", type=sim.seconds, default=sim.seconds(END), help="with --data video: m:ss")
    ap.add_argument("--name", help="with --data video: name in the output folder (default: the video's folder)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=0, help="with --data walkA: first N frames only (smoke test)")
    live_replay.add_camera_args(ap, fps_help=f"camera frames per second (default {FPS:g})")
    ap.set_defaults(fps=FPS)
    sim.add_model_args(ap)
    args = ap.parse_args()
    if args.back_to_back or args.playback_speed != 1:
        ap.error("this script runs live at --fps only (no --back-to-back or --playback-speed)")
    if args.variant:
        live_replay.bench_env.setup(args)
        run_variant(args.variant, args)
        return
    if not args.summarize:
        live_replay.bench_env.setup(args)  # refuse before loading anything
        passthru = [a for a in sys.argv[1:] if a != "--rerun"]
        todo = [v for v in ("mine",) + SETS[args.set]
                if args.rerun or not os.path.exists(f"{out_dir(args)}/model_runs/{v}/summary.json")]
        for v in todo:  # one process each: fresh GPU state
            if subprocess.run([sys.executable, os.path.abspath(__file__), "--variant", v] + passthru).returncode:
                raise SystemExit(f"[{v}] failed")
    summarize(args)


if __name__ == "__main__":
    main()
