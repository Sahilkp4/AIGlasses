"""Blind 2 x 2 overlays of YOLOE embedding-memory variants (AI Glasses Model/yoloe_memory.py) through the full pipeline, dataset_flip
walk A frames 1-600, for scoring by eye.

Four SidewalkNavigators with sidewalk_system's defaults plus each variant's --yoloe-memory* options (built by
eval_yoloe_embeddings_pipeline.default_pipeline) run nav.process on the same frames in order at 960x540, every camera
frame (frames through the live image path, full decode + camera_frame).

Camera (live_replay.add_render_args): --fps sets the camera rate (2 or a divisor: every 2/F-th frame), the tracker's
per-frame motion and the video rate (videos play in real time). --live plays each variant as its own live walk (its
own glasses; one after another, so they do not share the GPU): frames that arrive while it is busy are dropped, and
each tile shows at every camera frame that variant's newest finished result, with a LIVE / STALE bar. IoU in tiles'
headers is the result against its own frame; per_frame.csv and pooled_iou are then live (what is on screen against
each camera frame's labels), and performance.json holds each variant's latency, drops and stages.
With --blind (default) tiles are labelled A-F in a random order (key.json holds the mapping); with --no-blind they
show the variant names in the order given. 1-6 variants (one tile, side by side, 2 x 2, or 3 per row). Each tile:
  final focus area against the labels: green = labelled sidewalk marked, red = marked but not labelled, blue = missed
  yellow outline   SegFormer's focus area          cyan outline   pixels only memory embeddings added
  orange box       this frame's prompt box         route          navigation's route and status (draw_route)
  bottom strip     the stored embeddings fed this frame: thumbnail of the frame each came from, its cosine to this
                   frame's embedding, and the pixels it added (memory variants; empty for the variant without memory)

Writes to --out: grid_<first>-<last>.mp4, one mp4 per tile letter, stills sorted into folders:
  no_box/    every frame with no prompt box
  weak/      the 15 prompted frames where the no-memory variant scored lowest among those its YOLOE added least to,
             or where it found no path
  disagree/  the 15 frames where the tiles' IoU differ most
  random/    10 other frames (seeded)
plus key.json, per_frame.csv (IoU, route status, bank per tile) and summary.json.

  python3 "Evaluation and Overlays/render_yoloe_memory.py" --variant "base=" --variant "nomem=--no-yoloe-memory" ...   (exactly 4)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import csv
import glob
import json
import os
import random
import shlex
import shutil

import cv2
import numpy as np

import live_replay
import navigation
from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
from eval_yoloe_embeddings_pipeline import default_pipeline
from overlay_draw import WHITE, YELLOW, draw_box, header, outline, wash
from feature_tracking import DEFAULT_BAND_PX
from simulate_sidewalk import SRC

OUT = "runs/yoloe_memory_overlay"
CYAN = (255, 255, 0)
STRIP_H = 96
THUMB = (128, 72)


def strip(bank, thumbs, nums, width):
    """Bottom strip: one thumbnail per fed stored embedding, with its source frame (dataset number, nums[camera frame]),
    cosine and pixels added."""
    s = np.full((STRIP_H, width, 3), 32, np.uint8)
    cv2.putText(s, "memory:" if bank else "no stored embeddings fed", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1,
                cv2.LINE_AA)
    x = 80
    for b in [b for b in bank if b.get("fed", True)][:6]:
        t = thumbs.get(b["frame"])
        if t is not None:
            s[4:4 + THUMB[1], x:x + THUMB[0]] = t
            if b["px"] > 0:
                cv2.rectangle(s, (x, 4), (x + THUMB[0] - 1, 3 + THUMB[1]), CYAN, 2)
        cos = "-" if b["cos"] is None else f"{b['cos']:.2f}"
        cv2.putText(s, f"f{nums[b['frame']]} c{cos} +{b['px'] // 1000}k", (x, STRIP_H - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, WHITE, 1, cv2.LINE_AA)
        x += THUMB[0] + 18
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", required=True,
                    help='"name=options" for sidewalk_system, e.g. "none=--no-yoloe-memory"; 1, 2 or 4 of them')
    ap.add_argument("--blind", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    live_replay.add_render_args(ap)
    a = ap.parse_args()
    live_replay.check_render_args(a)
    n = len(a.variant)
    assert 1 <= n <= 6, "give 1-6 --variant"
    a.last = min(a.last, 600)
    os.makedirs(a.out, exist_ok=True)
    variants = [(v.split("=", 1)[0], shlex.split(v.split("=", 1)[1])) for v in a.variant]
    rng = random.Random(a.seed)
    order = list(range(n))
    if a.blind:
        rng.shuffle(order)  # tile k shows variant order[k]
    letters = list("ABCDEF")[:n] if a.blind else [variants[k][0] for k in order]
    key = {letters[k]: {"variant": variants[order[k]][0], "options": " ".join(variants[order[k]][1])} for k in range(n)}
    json.dump(key, open(f"{a.out}/key.json", "w"), indent=1)

    paths = sorted(glob.glob(f"{SRC}/*.jpg"))[a.first - 1: a.last]
    frames, keep, fps = live_replay.dataset_camera(paths, a.fps, a.camera_res)
    labels = [paths[i][:-4] + ".json" for i in keep]
    nums = [a.first + i for i in keep]  # dataset frame number of each camera frame
    kw = live_replay.process_kw(frames)
    scale = []
    if abs(fps - live_replay.DATASET_FPS) > 1e-9:  # tracker bands are per camera frame
        scale = ["--forward-px"] + [f"{v:.4g}" for v in live_replay.scaled_forward_px(DEFAULT_BAND_PX, fps)]
    navs = []
    for k in range(n):
        opts = variants[order[k]][1]
        navs.append(default_pipeline(opts + (scale if "--forward-px" not in opts else []))[0])
    thumbs = {i: cv2.resize(live_replay.sidewalk_system.camera_frame(f), THUMB, interpolation=cv2.INTER_AREA)
              for i, f in enumerate(frames)}
    span = f"{a.first}-{a.last}"
    print(f"{len(frames)} camera frames ({fps:g} FPS camera) at {frames[0].shape[1]}x{frames[0].shape[0]}, "
          f"{'live' if a.live else 'every frame in order'}", flush=True)
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    cols = 1 if n == 1 else 2 if n in (2, 4) else 3
    nrows = -(-n // cols)
    writers = {}

    def write(name, img):
        if name not in writers:
            writers[name] = cv2.VideoWriter(f"{a.out}/{name}_{span}.mp4", fourcc, fps, (img.shape[1], img.shape[0]))
        writers[name].write(img)

    def make_draw(k):
        """Tile of variant k for one result; its stats are this result scored against its own frame's labels."""
        def draw(r):
            i = r["frame"]
            frame = live_replay.shown_frame(r, frames)
            gt = gt_mask(labels[i])
            final, seg = r["focus"], r["segformer_focus"]
            c = np.array([(final & gt).sum(), (final & ~gt).sum(), (~final & gt).sum()])
            fi = c[0] / max(c.sum(), 1)
            status = r["navigation"]["status"] if "navigation" in r else "-"
            mem_px = r.get("yoloe_memory_mask")
            bank = r.get("yoloe_bank", [])
            v = wash(frame, final, gt)
            outline(v, gt, WHITE, 1)
            outline(v, seg, YELLOW, 2)
            if mem_px is not None and mem_px.any():
                outline(v, mem_px & final, CYAN, 2)
            draw_box(v, r["yoloe_box"])
            if "navigation" in r:
                navigation.draw_route(v, r["navigation"], text=False)
            header(v, [f"{letters[k]}   frame {nums[i]}", f"IoU {fi:.3f}   route: {status}",
                       f"prompt box: {'yes' if r['yoloe_box'] is not None else 'NONE'}   "
                       f"memory added {int(mem_px.sum()) // 1000 if mem_px is not None else 0}k px"])
            tile = np.vstack([v, strip(bank, thumbs, nums, EVAL_W)])
            return tile, {"c": c, "iou": round(float(fi), 4), "route": status, "box": r["yoloe_box"] is not None,
                          "yoloe_added": int((final & ~seg).sum()),
                          "bank": [(nums[b["frame"]], b["cos"], b["px"]) for b in bank if b.get("fed", True)]}
        return draw

    def grid_of(tiles):
        pad = tiles + [np.zeros_like(tiles[0])] * (nrows * cols - n)
        return np.vstack([np.hstack(pad[j:j + cols]) for j in range(0, nrows * cols, cols)])

    draws = [make_draw(k) for k in range(n)]
    rows, acc, perf = [], np.zeros((n, 3)), {}
    os.makedirs(f"{a.out}/_all", exist_ok=True)

    def emit(i, tiles, stats):
        """One camera frame: tiles and the stats of what each tile shows (None: no result yet)."""
        fr = nums[i]
        row = {"frame": fr}
        for k, st in enumerate(stats):
            L = letters[k]
            row.update({f"{L}_iou": st["iou"] if st else 0.0, f"{L}_route": st["route"] if st else "-",
                        f"{L}_box": st["box"] if st else False, f"{L}_yoloe_added": st["yoloe_added"] if st else 0,
                        f"{L}_bank": st["bank"] if st else []})
            write(f"tile_{L}", tiles[k])
        grid = grid_of(tiles)
        write("grid", grid)
        cv2.imwrite(f"{a.out}/_all/{fr:04d}.jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"frame {fr}: " + "  ".join(f"{letters[k]} {acc[k][0] / max(acc[k].sum(), 1):.3f}" for k in range(n)),
                  flush=True)

    if a.live:
        # each variant is its own live walk (its own glasses): run them one after another, then tile what each
        # wearer saw at every camera frame
        live_replay.warn_playback(a.playback_speed)
        lrs = []
        for k, nav in enumerate(navs):
            live_replay.warmup(nav, frames)
            lr = live_replay.LiveRender(draws[k], keep=("focus",))
            print(f"[{letters[k]}] playing live at {fps:g} FPS (playback x{a.playback_speed:g})...", flush=True)
            lr.run(nav, frames, np.arange(len(frames)), fps, len(frames), a, nav.device)
            perf[letters[k]] = live_replay.render_performance(lr, len(frames), fps, a, None, nav, frames[0], nav.device)
            lrs.append(lr)
        for i in range(len(frames)):
            gt = gt_mask(labels[i])
            stats = []
            for k, lr in enumerate(lrs):
                r = lr.result(i)
                st = dict(lr.stats[r["frame"]]) if r is not None else None
                fin = lr.mask(r, "focus") if r is not None else np.zeros_like(gt)
                c = np.array([(fin & gt).sum(), (fin & ~gt).sum(), (~fin & gt).sum()])  # live: on screen vs now
                acc[k] += c
                if st:
                    st["iou"] = round(float(c[0] / max(c.sum(), 1)), 4)
                stats.append(st)
            emit(i, [lr.panel(i, f"frame {nums[i]}") for lr in lrs], stats)
        json.dump(perf, open(f"{a.out}/performance.json", "w"), indent=2, default=str)
    else:
        for i in range(len(frames)):
            tiles, stats = [], []
            for k, nav in enumerate(navs):
                r = nav.process(frames[i], i, **kw)
                r["frame"] = i
                tile, st = draws[k](r)
                acc[k] += st["c"]
                tiles.append(tile)
                stats.append(st)
            emit(i, tiles, stats)
    for w in writers.values():
        w.release()

    # stills: the no-memory variant (if any) defines no_box / weak
    def no_memory(opts):
        return "--no-yoloe-memory" in opts
    base_k = next((k for k in range(n) if no_memory(variants[order[k]][1])), 0)
    bl = letters[base_k]
    chosen = {}
    no_box = [r["frame"] for r in rows if not r[f"{bl}_box"]]
    chosen["no_box"] = no_box
    prompted = [r for r in rows if r[f"{bl}_box"]]
    cut = np.percentile([r[f"{bl}_yoloe_added"] for r in prompted], 20) if prompted else 0
    weak = [r for r in prompted if r[f"{bl}_yoloe_added"] <= cut or r[f"{bl}_route"] == "no_path"]
    chosen["weak"] = [r["frame"] for r in sorted(weak, key=lambda r: r[f"{bl}_iou"])[:15]]
    used = set(chosen["no_box"]) | set(chosen["weak"])
    spread = sorted((r for r in rows if r["frame"] not in used),
                    key=lambda r: -(max(r[f"{x}_iou"] for x in letters) - min(r[f"{x}_iou"] for x in letters)))
    chosen["disagree"] = [r["frame"] for r in spread[:15]]
    used |= set(chosen["disagree"])
    rest = [r["frame"] for r in rows if r["frame"] not in used]
    chosen["random"] = sorted(rng.sample(rest, min(10, len(rest))))
    for folder, frames in chosen.items():
        os.makedirs(f"{a.out}/{folder}", exist_ok=True)
        for fr in frames:
            shutil.copy(f"{a.out}/_all/{fr:04d}.jpg", f"{a.out}/{folder}/{fr:04d}.jpg")
    shutil.rmtree(f"{a.out}/_all")

    with open(f"{a.out}/per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {"frames": [a.first, a.last], "stills": chosen,
            "run": {"camera_fps": fps, "live": a.live, "playback_speed": a.playback_speed,
                    "camera_res": list(a.camera_res) if a.camera_res else None,
                    "iou": "live: on-screen result vs each camera frame's labels" if a.live else "per frame, no lag",
                    "latency_ms": {L: perf[L]["latency_ms"] for L in perf},
                    "dropped_pct": {L: perf[L]["dropped_pct"] for L in perf}},
            "pooled_iou": {letters[k]: round(float(acc[k][0] / max(acc[k].sum(), 1)), 4) for k in range(n)},
            "routes_ok": {x: sum(r[f"{x}_route"] == "ok" for r in rows) for x in letters}}
    json.dump(summ, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("stills", "run")}, indent=1))
    print({k: len(v) for k, v in chosen.items()})


if __name__ == "__main__":
    main()
