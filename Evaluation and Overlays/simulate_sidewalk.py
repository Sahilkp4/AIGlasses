"""Replay dataset_flip as a live camera through sidewalk_system.SidewalkNavigator and score it against the labels.

Two walks: frames 1-600 (A) and their mirrored copies 601-1200 (B), each a fresh navigator session. Frames are
released on a wall clock at the camera rate (2 FPS, estimated from walking distance between frames). The navigator
always takes the newest frame that has arrived; frames that arrive while it is busy are dropped. The live loop and
every timing metric are live_replay.py's (its docstring has the details): simulation bookkeeping (mask packing) runs
with the camera clock paused, frames come through the live image path (full decode + camera_frame; --fast-decode: the
reduced JPEG decode of runs before Dec 5, which reproduces their scores exactly), and each walk starts after a warm-up.

Camera options (live_replay.add_camera_args):
  --fps F               camera rate: 2 or a divisor (every 2/F-th frame is kept, the tracker's motion is scaled up);
                        faster than 2 is refused. With --source: a divisor of the video's rate (sets --step)
  --playback-speed S    releases frames S times faster (load test; prints a warning)
  --camera-res WxH      frame size the camera delivers; wider than 960 is shrunk inside the timed call (camera_ms)
  --capture-latency-ms, --display-latency-ms   fixed sensor and display delays
  --back-to-back        no clock: every frame processed as soon as the last ends (the compute-bound benchmark)
  --latency-target-ms   budget reported as a pass rate (default 100)
summary.json gets "run" (camera settings), "hardware" (machine, power, GFLOPs and parameters per network, model load,
cold first frame) and "memory" (RSS after load, preloaded frames, peak, peak without frames) next to the performance
block (latency p50-p99 and std, % over budget and target, capture-to-result and -display, display age, drops and the
longest drop run, update rate, sustainable FPS, duty cycle, pickup delay, drift, per-stage wall and CPU time, the YOLOE
box / pass / merge split, CPU load, GPU memory, achieved TFLOP/s and the off-clock simulation overhead).

Scores (sidewalk pixels at 960x540, ground truth from eval_sidewalk.gt_mask):
  live       every camera frame, scored with the newest mask that had finished before the next frame arrived (lag and
             drops count; frames before the first result score as an empty prediction)
  processed  each processed frame against its own labels (no lag)
  baseline   raw model argmax sidewalk (as in eval_sidewalk.py) on the same processed frames, computed offline
The prediction scored is the focus area after the Sobel and colour difference checks and feature tracking, which
are on by default (--no-tracking scores the checks alone). Also:
focus-area coverage of the near-field sidewalk, latency per pipeline stage, CPU time, peak memory and drops.

  python3 "Evaluation and Overlays/simulate_sidewalk.py" --limit 60      # smoke test
  python3 "Evaluation and Overlays/simulate_sidewalk.py" --video         # full run with overlay videos
  python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --video   # originals only: walk B just mirrors them
  python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --no-color --out runs/sidewalk_sobel   # score the Sobel-refined focus area
  python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --no-sobel --out runs/sidewalk_color   # score the colour-refined focus area
  python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --no-sobel --no-color --out runs/sidewalk_focus   # score the plain focus area
  python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --fps 1 --out runs/sidewalk_1fps     # a 1 FPS camera
  python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --back-to-back --out runs/sidewalk_b2b   # compute-bound timing
  python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --camera-res 1920x1080 --limit 60   # time the camera shrink

Video source (--source, e.g. the HoloLens 2 recording): a window of an unlabelled video (--start, --end, as seconds or
m:ss) is replayed as one live walk, at the video's own frame rate. The video's frame slots are the camera timeline;
slots that only repeat the previous frame (the encoder filling a capture gap at constant fps) are not frames the
camera delivered, so they are left out and the gap stays a gap. Each new frame arrives at its slot's time, and the
navigator gets the slot as its frame index, so the tracker scales motion over gaps and drops alike. --forward-px,
tuned per camera frame at FPS on dataset_flip, is scaled to the video's rate unless given (untested beyond 2 FPS).
--step N (or --fps) keeps every N-th slot, emulating a slower camera. With no labels, nothing is scored against ground truth:
the summary keeps latency, drops, stage timing and route status, and the overlay has no labelled outline. The overlay
has one video frame per slot, so it plays smoothly at the video's rate while showing the result that was live.

  python3 "Evaluation and Overlays/simulate_sidewalk.py" --source data/MicrosoftHolo2/rgb.mp4 --start 1:30 --end 2:30 --video \
      --out runs/holo2_0130_0230_live

The overlay video colours SegFormer's regions (focus area, other sidewalk, holes in the focus area), each check's
rejections and their combinations, split by sidewalk versus hole, and outlines the labelled sidewalk; see the legend.
With tracking on it also draws that frame's tracked boxes: yellow tentative, red guaranteed, labelled id:streak.
With navigation on (the default, --side right) it also draws the planned route (AI Glasses Model/navigation.py): the padding band
(PATH_WIDTH_FACTOR user widths) swept along it, the route line and the destination, with the route status in the header.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import csv
import glob
import json
import os
import resource
import sys
import time

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

from eval_sidewalk import EVAL_H, EVAL_W, MODEL, gt_mask
import live_replay
from live_replay import DATASET_FPS, RSS_UNIT, WARMUP
import nav_planners
import navigation
from feature_tracking import (DEFAULT_BAND_PX, GUARANTEED_COLOR, TENTATIVE_COLOR, add_tracking_args, draw_tracks,
                              motion_text, tracker)
from sidewalk_system import (SidewalkNavigator, add_color_args, add_model_in_arg, add_yoloe_args, camera_frame,
                             color_check, yoloe_check)
from yoloe_expand import draw_prompt
from sobel_texture import THRESHOLD, WINDOW, SobelTexture, fill_holes

SRC = "data/dataset_flip"
OUT = "runs/sidewalk_system"
FPS = DATASET_FPS  # dataset_flip's camera rate (live_replay.DATASET_FPS)
N_ORIGINAL = 600  # frames 601-1200 are mirrored copies of 1-600
NEAR_FIELD = 0.70  # rows below this fraction of the height are the near field for focus coverage
BASELINE_BATCH = 8
LEGEND_ROW_H = 20
# video source: a slot whose mean grey difference (0-255, at 320x180) from the last new frame is under this repeats it.
# On the HoloLens 2 recording repeats measure under 0.5 and new frames over 8, with nothing in between.
REPEAT_DIFF = 2.0
# Overlay classes (BGR). Region classes are blended over the frame; rejections are drawn solid.
FOCUS_COLOR = (0, 200, 0)  # focus area, kept by every check
OTHER_SIDEWALK_COLOR = (170, 170, 0)  # SegFormer sidewalk outside the focus area
HOLE_COLOR = (230, 110, 0)  # not sidewalk, enclosed by the focus area, not rejected
YOLOE_CUT_COLOR = (40, 90, 170)  # brown wash (blended); YOLOE pixels inside confirmed obstacle boxes (--yoloe-cut)
YOLOE_ADDED_COLOR = (255, 255, 255)  # white wash (blended); added to the focus area by YOLOE (not SegFormer sidewalk), not rejected
SOBEL_COLOR = (255, 0, 255)  # rejected on sidewalk by Sobel only
COLOR_COLOR = (0, 255, 255)  # rejected on sidewalk by the colour check only
BOTH_COLOR = (0, 0, 255)  # rejected on sidewalk by both
HOLE_SOBEL_COLOR = (150, 0, 120)  # in a hole, Sobel only
HOLE_COLOR_COLOR = (0, 140, 255)  # in a hole, colour check only
HOLE_BOTH_COLOR = (0, 0, 130)  # in a hole, both
LABEL_COLOR = (255, 255, 255)  # outline of labelled sidewalk
FRAME_W, FRAME_H = EVAL_W, EVAL_H  # size of the frames the navigator gets; a --full-res video source changes it


def pack_result(r):
    """Bookkeeping after each result (live_replay.run_live's post, run with the camera clock paused): pack the masks
    scoring and the overlay need, drop the rest."""
    r["mask"] = np.packbits(r.get("refined_focus", r["focus"]))
    r["focus_mask"], r["sidewalk_mask"] = np.packbits(r["focus"]), np.packbits(r["sidewalk"])
    if "segformer_focus" in r:
        r["segformer_focus_mask"] = np.packbits(r["segformer_focus"])
    if "yoloe_cut" in r:
        r["yoloe_cut_mask"] = np.packbits(r["yoloe_cut"])
    if "anomaly" in r:
        r["rejected"] = np.packbits(r["anomaly"])
    if "color_anomaly" in r:
        r["color_rejected"] = np.packbits(r["color_anomaly"])
    if "tracked_anomaly" in r:
        r["tracked_rejected"] = np.packbits(r["tracked_anomaly"])
    if "navigation" in r:  # keep only what the overlay draws, packed
        n = r["navigation"]
        if n.get("safe") is not None and n.get("status") in ("no_path", "no_destination"):
            n["recovery"] = nav_planners.recovery_marker(n["safe"])  # overlay only: the red sidestep marker
        if n.get("safe") is not None and r.get("corridor") is not None:  # room to plan: walkable corridor share, R1 / R2
            r["corridor_walkable"] = navigation.corridor_coverage(n["safe"], r["corridor"], n["safe"].shape[0])
        for k in ("swept", "walls"):
            n[k] = None if n[k] is None else np.packbits(n[k])
        n.pop("safe", None)
        n["hard"] = None
        r.pop("corridor", None)
    for k in ("focus", "sidewalk", "anomaly", "color_anomaly", "tracked_anomaly", "refined_sidewalk",
              "refined_focus", "segformer_focus", "yoloe_mask", "walkable", "yoloe_cut", "shrunk_frame",
              "yoloe_own_mask", "yoloe_memory_mask", "yoloe_vetoed", "yoloe_embedding"):
        r.pop(k, None)


def path_summary(results, live, n, fps):
    """Path quality as the wearer gets it. Availability is per camera frame, from the result on screen (live_replay.
    displayed: lag and drops count; frames before the first result have no route). Stability is between consecutive
    results. route: status ok or unsafe; reach R2: the destination is in grid row R2 (forward, not just a step)."""
    def nav_of(k):
        return None if k is None else results[k]["navigation"]
    has, r2 = [], []
    for k in live:
        nv = nav_of(k)
        has.append(nv is not None and nv["status"] in ("ok", "unsafe"))
        r2.append(nv is not None and nv["destination"] is not None and navigation.dest_row(nv, EVAL_H) == 2)
    runs, cur = [], 0
    for h in has:
        if h:
            if cur:
                runs.append(cur)
            cur = 0
        else:
            cur += 1
    if cur:
        runs.append(cur)
    steer_changes, lat_jumps, dest_jumps, prev = 0, [], [], None
    for r in results:
        nv = r["navigation"]
        if nv["destination"] is None:
            continue
        if prev is not None:
            steer_changes += nv.get("steer") != prev.get("steer")
            if nv.get("lateral_m") is not None and prev.get("lateral_m") is not None:
                lat_jumps.append(abs(nv["lateral_m"] - prev["lateral_m"]))
            dest_jumps.append(float(np.hypot(nv["destination"][0] - prev["destination"][0],
                                             nv["destination"][1] - prev["destination"][1])))
        prev = nv
    minutes = n / fps / 60
    cov = np.array([r["corridor_walkable"] for r in results if "corridor_walkable" in r]) if any(
        "corridor_walkable" in r for r in results) else None
    pct = lambda v: round(100 * float(np.mean(v)), 1)
    dist = lambda v: {"mean": round(float(np.mean(v)), 3), "p95": round(float(np.percentile(v, 95)), 3)} if v else None
    return {
        "route_pct": pct(has), "reach_r2_pct": pct(r2),
        "no_route_runs": {"count": len(runs), "longest_frames": max(runs, default=0),
                          "longest_s": round(max(runs, default=0) / fps, 1),
                          "mean_frames": round(float(np.mean(runs)), 2) if runs else 0.0,
                          "frames_in_runs_of_3_plus": int(sum(x for x in runs if x >= 3))},
        "steer_changes_per_min": round(steer_changes / minutes, 1) if minutes else None,
        "lateral_jump_m": dist(lat_jumps), "dest_jump_px": dist(dest_jumps),
        "corridor_walkable": None if cov is None else {"r1": round(float(cov[:, 0].mean()), 3),
                                                       "r2": round(float(cov[:, 1].mean()), 3)},
    }


def run_live(nav, frames, slots, fps, n_slots, **kw):
    """live_replay.run_live with this script's bookkeeping (pack_result) off the clock; returns its run dict."""
    return live_replay.run_live(nav, frames, slots, fps, n_slots, post=pack_result, **kw)


class LiveView:
    """Frames as the navigator sees them (shrunk to the live size when the camera delivers larger frames), for the
    baseline and the overlay; frames are shrunk on access, outside any timing."""

    def __init__(self, frames):
        self.frames, self.shrink = frames, live_replay.needs_shrink(frames)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        f = self.frames[i]
        return camera_frame(f) if self.shrink else f


def load_gt(paths):
    cache = f"{OUT}/gt_cache.npz"
    names = np.array([os.path.basename(p) for p in paths])
    if os.path.exists(cache):
        z = np.load(cache)
        if np.array_equal(z["names"], names):
            return z["masks"]
    print(f"Rasterising labels for {len(paths)} frames (cached afterwards)...")
    masks = np.stack([np.packbits(gt_mask(p[:-4] + ".json")) for p in paths])
    np.savez(cache, names=names, masks=masks)
    return masks


def seconds(s):
    """'90', '90.5', '1:30' or '0:01:30' to seconds."""
    t = 0.0
    for part in str(s).split(":"):
        t = 60 * t + float(part)
    return t


def clock(t):
    return f"{int(t // 60)}:{t % 60:05.2f}"


def _thumb(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA).astype(np.int16)


def load_video(path, start, end, step=1, full_res=False, camera_res=None):
    """The live camera feed in video path from start to end (seconds; end None: to the last frame), as the live loop
    sees it (sidewalk_system.camera_frame, EVAL_W x EVAL_H). The video's frame slots (every step-th; 1, every slot, is
    the recorded camera) are the timeline. A slot that repeats the last new frame (mean grey difference under
    REPEAT_DIFF) is the encoder filling a capture gap at constant fps, not a frame the camera delivered, so it is
    left out and the gap stays in the timeline. Returns (frames, their slots counted from start, number of slots,
    slot rate, video time of the first slot, repeats left out). full_res keeps the video's own frame size instead
    (no camera_frame shrink) and sets FRAME_W x FRAME_H to it. camera_res (w, h): frames are stored at that size (the
    camera's delivery) and shrunk to the live size inside the timed call (live_replay.run_live); FRAME_W x FRAME_H is
    the live size."""
    global FRAME_W, FRAME_H
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {path}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(round(start * vfps))
    last = n if end is None else min(n, int(round(end * vfps)))
    if first >= last:
        raise SystemExit(f"empty window: frames {first}-{last} of {n} ({vfps:g} fps)")
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if full_res:
        FRAME_W, FRAME_H = vw, vh
    elif camera_res:
        FRAME_W, FRAME_H = camera_frame(np.zeros((camera_res[1], camera_res[0], 1), np.uint8)).shape[1::-1]
    elif vw and vh:  # camera_frame's size for this video, so a non-16:9 camera (e.g. Aria 4:3) is not stretched
        FRAME_W, FRAME_H = camera_frame(np.zeros((vh, vw, 1), np.uint8)).shape[1::-1]
    store_w, store_h = camera_res or (FRAME_W, FRAME_H)
    est_gb = (last - first) / step * store_w * store_h * 3 / 1e9
    if est_gb > 4:
        print(f"  warning: preloading about {est_gb:.1f} GB of frames; shorten the window or raise --step")
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames, slots, n_slots, repeats, prev, warned = [], [], 0, 0, None, False
    for k in range(first, last):
        if (k - first) % step:
            if not cap.grab():
                break
            continue
        ok, f = cap.read()
        if not ok:
            break
        slot, n_slots = n_slots, n_slots + 1
        if camera_res:
            f = cv2.resize(f, camera_res, interpolation=cv2.INTER_AREA)
        elif not full_res:
            f = camera_frame(f)
        if f.shape[:2] != (store_h, store_w):  # masks are packed at FRAME_W x FRAME_H
            if not warned:
                print(f"  warning: frames are {f.shape[1]}x{f.shape[0]}, stretched to {store_w}x{store_h}")
                warned = True
            f = cv2.resize(f, (store_w, store_h), interpolation=cv2.INTER_AREA)
        thumb = _thumb(f)
        if prev is not None and np.abs(thumb - prev).mean() < REPEAT_DIFF:
            repeats += 1
            continue
        prev = thumb
        frames.append(f)
        slots.append(slot)
    cap.release()
    return frames, np.array(slots), n_slots, vfps / step, first / vfps, repeats


def unpack(packed):
    return np.unpackbits(packed, count=FRAME_W * FRAME_H).reshape(FRAME_H, FRAME_W).astype(bool)


def baseline_masks(frames, idxs, device):
    """Raw model sidewalk class, post-processed exactly as eval_sidewalk.py does."""
    processor = AutoImageProcessor.from_pretrained(MODEL)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL).to(device).eval()
    sidewalk = next(k for k, v in model.config.id2label.items() if v == "flat-sidewalk")
    out = {}
    for b in range(0, len(idxs), BASELINE_BATCH):
        chunk = idxs[b:b + BASELINE_BATCH]
        inputs = processor(images=[frames[i][:, :, ::-1] for i in chunk], return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        preds = torch.nn.functional.interpolate(logits, size=(EVAL_H, EVAL_W), mode="bilinear",
                                                align_corners=False).argmax(1).cpu().numpy()
        out.update({i: p == sidewalk for i, p in zip(chunk, preds)})
    return out


def counts(pred, gt):
    return np.array([(pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum()], np.int64)


def prf(c):
    tp, fp, fn = c
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"iou": round(tp / max(tp + fp + fn, 1), 4), "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / max(p + r, 1e-9), 4)}


def text(img, s, org, scale=0.5, color=(255, 255, 255)):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def legend(img, items, y, draw=True):
    """Draws colour swatches with labels, wrapping rows; returns the baseline of the last row."""
    x = 10
    for label, color in items:
        width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
        if x + 17 + width > img.shape[1]:
            x, y = 10, y + LEGEND_ROW_H
        if draw:
            cv2.rectangle(img, (x, y - 11), (x + 12, y + 1), color, -1)
            cv2.rectangle(img, (x, y - 11), (x + 12, y + 1), (90, 90, 90), 1)
            text(img, label, (x + 17, y), 0.45)
        x += 37 + width
    return y


def overlay_classes(sidewalk, focus, sobel, color, segformer_focus=None):
    """(mask, colour, blended) per overlay class. Every pixel is in at most one class. segformer_focus (YOLOE on):
    SegFormer's focus area; the rest of focus is drawn as YOLOE-added."""
    area = fill_holes(focus)  # what the checks score: the focus area and the holes it encloses
    added = focus & ~segformer_focus if segformer_focus is not None else np.zeros_like(focus)
    hole = area & ~sidewalk & ~added
    flagged = sobel | color
    s_only, c_only, both = sobel & ~color, color & ~sobel, sobel & color
    return [(focus & ~added & ~flagged, FOCUS_COLOR, True),
            (added & ~flagged, YOLOE_ADDED_COLOR, True),
            (sidewalk & ~focus & ~flagged, OTHER_SIDEWALK_COLOR, True),
            (hole & ~flagged, HOLE_COLOR, True),
            (s_only & ~hole, SOBEL_COLOR, False), (c_only & ~hole, COLOR_COLOR, False), (both & ~hole, BOTH_COLOR, False),
            (s_only & hole, HOLE_SOBEL_COLOR, False), (c_only & hole, HOLE_COLOR_COLOR, False),
            (both & hole, HOLE_BOTH_COLOR, False)]


def render(frames, slots, n_slots, gts, run, fps, path, walk, color_name, t0=None, grid=False, speed=1.0,
           back_to_back=False, show_processed=False):
    """What the wearer's display would show, at real speed: one video frame per camera slot (fps), each the newest
    camera frame that had arrived, with the newest result that had finished before the next slot (lag and drops
    show). The overlay: SegFormer regions, Sobel and colour rejections and their combinations, split by whether they
    fall on sidewalk or in a hole of the focus area, and the outline of the labelled sidewalk (gts None: no labels, no
    outline). With one slot per frame (dataset_flip) this is one video frame per camera frame. t0, for a video source,
    is the video time of the first slot, shown in the header. grid: also draw the feature-tracking grid (thin grey
    lines, each cell labelled with its name and this frame's motion, render_tracking.draw_band_lines). run:
    live_replay.run_live's result (its arrival times include --playback-speed and the capture latency); the video
    plays at the camera rate fps. back_to_back: one video frame per processed frame. show_processed: each video frame
    shows the frame the newest finished result was computed on (what the model saw), held until the next result
    finishes, instead of the newest camera frame; a slow model freezes and lags. The video then plays at the
    wall-clock rate (fps x speed), so it runs in real time."""
    results, arrive = run["results"], run["arrive"]
    if back_to_back:
        n_slots = len(frames)
        slot_t = list(arrive) + [run["duration"]]
    else:
        cap = arrive[0] - slots[0] / (fps * speed)  # capture latency
        slot_t = [cap + j / (fps * speed) for j in range(n_slots + 1)]
    has_sobel, has_color = "rejected" in results[0], "color_rejected" in results[0]
    items = [("focus area, kept", FOCUS_COLOR), ("SegFormer sidewalk outside focus", OTHER_SIDEWALK_COLOR),
             ("hole in focus (not sidewalk)", HOLE_COLOR)]
    has_yoloe = "segformer_focus_mask" in results[0]
    if has_yoloe:
        items.insert(1, ("added by YOLOE (prompt box orange)", YOLOE_ADDED_COLOR))
        if "yoloe_cut_mask" in results[0]:
            items.insert(2, ("YOLOE pixels cut off by confirmed obstacle boxes", YOLOE_CUT_COLOR))
    if has_sobel:
        items.append(("Sobel", SOBEL_COLOR))
    if has_color:
        items.append((color_name, COLOR_COLOR))
    if has_sobel and has_color:
        items.append((f"Sobel + {color_name}", BOTH_COLOR))
    if has_sobel:
        items.append(("hole + Sobel", HOLE_SOBEL_COLOR))
    if has_color:
        items.append((f"hole + {color_name}", HOLE_COLOR_COLOR))
    if has_sobel and has_color:
        items.append((f"hole + Sobel + {color_name}", HOLE_BOTH_COLOR))
    if gts is not None:
        items.append(("labelled sidewalk (outline)", LABEL_COLOR))
    if "tracks" in results[0]:
        items += [("tracked box, tentative (id:streak)", TENTATIVE_COLOR),
                  ("tracked box, guaranteed (id:streak)", GUARANTEED_COLOR)]
    if grid:
        items.append(("tracking grid: cell R1-R4 x L/C/R, motion (v vote, l last vote, d default)", (150, 150, 150)))
    has_nav = "navigation" in results[0]
    if has_nav:
        items += [("route line", navigation.LINE_COLOR),
                  (f"route padding ({navigation.PATH_WIDTH_FACTOR:g}x user width)", navigation.ROUTE_COLOR),
                  ("destination", navigation.DEST_COLOR)]
    legend_y = 86 if has_nav else 64
    header_h = legend(np.zeros((1, FRAME_W, 3), np.uint8), items, legend_y, draw=False) + 10
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), fps * speed if show_processed else fps,
                             (FRAME_W, FRAME_H))
    shown, ready = 0, -1
    for j in range(n_slots):
        while shown + 1 < len(frames) and arrive[shown + 1] <= slot_t[j]:  # newest camera frame that has arrived
            shown += 1
        while ready + 1 < len(results) and results[ready + 1]["end"] <= slot_t[j + 1]:  # newest result ready
            ready += 1
        k = ready if ready >= 0 else None
        img_i = results[k]["frame"] if show_processed and k is not None else shown  # the frame the video shows
        out = frames[img_i].copy()
        if k is not None:
            r = results[k]
            focus, sidewalk = unpack(r["focus_mask"]), unpack(r["sidewalk_mask"])
            sobel = unpack(r["rejected"]) if has_sobel else np.zeros_like(focus)
            color = unpack(r["color_rejected"]) if has_color else np.zeros_like(focus)
            classes = overlay_classes(sidewalk, focus, sobel, color,
                                      unpack(r["segformer_focus_mask"]) if has_yoloe else None)
            blend = out.copy()
            for mask, c, blended in classes:
                if blended:
                    blend[mask] = c
            if "yoloe_cut_mask" in r:
                blend[unpack(r["yoloe_cut_mask"])] = YOLOE_CUT_COLOR
            out = cv2.addWeighted(out, 0.55, blend, 0.45, 0)
            for mask, c, blended in classes:
                if not blended:
                    out[mask] = c
            if grid:
                from render_tracking import draw_band_lines
                draw_band_lines(out, r if "motion" in r else None)
            if has_yoloe:
                draw_prompt(out, r)
            age = 1000 * (max(r["end"], slot_t[j]) - arrive[r["frame"]])
            n_obj = len(r.get("color_objects", []))
            line1 = (f"focus {100 * focus.mean():.1f}% of frame   Sobel {int(sobel.sum())} px   {color_name} "
                     f"{int(color.sum())} px, {n_obj} objects   latency {r['latency_ms']:.0f} ms")
            line2 = f"from frame {r['frame'] + 1}  age {age:.0f} ms"
            if "tracks" in r:  # this frame's tracked boxes only (no coasting boxes)
                draw_tracks(out, r, current_only=True, width=2)
                cur = [t for t in r["tracks"] if not t["coasting"]]
                n_g = sum(t["state"] == "guaranteed" for t in cur)
                line2 += f"   boxes {len(cur) - n_g} tentative, {n_g} guaranteed"
                line2 += f"   motion {motion_text(r)}"
            line3 = ""
            if "navigation" in r:
                n = dict(r["navigation"], hard=np.zeros((FRAME_H, FRAME_W), bool))
                for key in ("swept", "walls"):
                    if n[key] is not None:
                        n[key] = unpack(n[key])
                navigation.draw_route(out, n, text=False)
                line3 = f"route {n['status']}  side {n['side']}"
                if "steer" in n:
                    line3 += f"  steer {n['steer']} ({n['lateral_m']:+.2f} m)  unsafe {100 * n['path_unsafe_frac']:.1f}%"
                if n["flag_overridden"]:
                    line3 += f"  flag overridden -> {n['chosen_half']} half"
                for sc in n["sides"]:
                    line3 += f"  #{sc['id']} passed {sc['passed'] or '-'}"
                if n["start_blocked"]:
                    line3 += "  start blocked"
                line3 += f"  nav {n['nav_ms']:.0f} ms"
        else:
            line1, line2, line3 = "waiting for first result", "", ""
        if gts is not None:
            gt = unpack(gts[img_i])
            contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.rectangle(out, (0, 0), (FRAME_W, header_h), (0, 0, 0), -1)
        cam_t = slot_t[j] * speed if back_to_back else j / fps  # camera time (back-to-back: compute time)
        when = f"t={cam_t:6.2f}s" if t0 is None else f"video {clock(t0 + cam_t)}"
        if speed != 1:
            when += f" (playback x{speed:g})"
        cam = f"  camera at frame {shown + 1}" if show_processed else ""
        text(out, f"walk {walk}  {when}  frame {img_i + 1}/{len(frames)}{cam}   {line2}", (10, 20), 0.5)
        text(out, line1, (10, 42), 0.5, (0, 255, 255))
        if has_nav:
            text(out, line3, (10, 64), 0.5, navigation.ROUTE_COLOR)
        legend(out, items, legend_y)
        writer.write(out)
    writer.release()


def stage_summary(results):
    """Per-stage timing table (live_replay.stage_table): wall mean / p95, CPU mean, share of latency, kind."""
    return live_replay.stage_table(results)


def evaluate_walk(name, frames, slots, n_slots, gts, run, fps, device, video, out, color_name="colour", t0=None,
                  grid=False, speed=1.0, target_ms=100.0, display_ms=0.0, profile=None, back_to_back=False,
                  show_processed=False):
    """Scores and summarises one walk. run: live_replay.run_live's result (results, arrival times, duration); frames:
    the walk's frames as the navigator sees them (LiveView); fps: camera rate. gts None (an unlabelled video source):
    no IoU, baseline or coverage; timing and route status only. t0: video time of the first slot, for the overlay and
    the CSV. The timing metrics are live_replay.performance_summary's."""
    results, arrive, dur = run["results"], run["arrive"], run["duration"]
    n = len(frames)
    labelled = gts is not None
    live = live_replay.displayed(results, arrive, dur)  # newest result finished before the next frame arrived

    if labelled:
        print(f"  computing raw-model baseline on {len(results)} processed frames...")
        base = baseline_masks(frames, [r["frame"] for r in results], device)

    c_live, c_proc, c_base = np.zeros(3, np.int64), np.zeros(3, np.int64), np.zeros(3, np.int64)
    cover_num, cover_den = 0, 0
    rows, by_frame = [], {r["frame"]: r for r in results}
    for i in range(n):
        kk = live[i]
        row = {"walk": name, "frame": i + 1, "camera_slot": int(slots[i]), "arrive_s": round(float(arrive[i]), 4)}
        if t0 is not None:
            row["video_time_s"] = round(t0 + slots[i] / fps, 3)
        if labelled:
            gt = unpack(gts[i])
            pred = unpack(results[kk]["mask"]) if kk is not None else np.zeros_like(gt)
            cl = counts(pred, gt)
            c_live += cl
            row["gt_px"] = int(cl[0] + cl[2])
        row.update({"processed": int(i in by_frame),
                    "live_from_frame": results[kk]["frame"] + 1 if kk is not None else "",
                    "live_age_ms": round(1000 * (arrive[i] - arrive[results[kk]["frame"]])) if kk is not None else ""})
        if labelled:
            row["live_iou"] = prf(cl)["iou"] if cl.sum() else ""
        if i in by_frame:
            r = by_frame[i]
            if labelled:
                own = unpack(r["mask"])
                cp, cb = counts(own, gt), counts(base[i], gt)
                c_proc += cp
                c_base += cb
                near = gt.copy()
                near[: int(EVAL_H * NEAR_FIELD)] = False
                cover_num += int((near & own).sum())
                cover_den += int(near.sum())
                row.update({"proc_iou": prf(cp)["iou"] if cp.sum() else "",
                            "raw_iou": prf(cb)["iou"] if cb.sum() else ""})
            row.update({"latency_ms": r["latency_ms"],
                        "capture_to_result_ms": round(1000 * (r["end"] - arrive[i]), 1),
                        "pickup_delay_ms": round(r["pickup_delay_ms"], 2), "cpu_process_ms": round(r["cpu_process_ms"], 1),
                        "gpu_mem_mb": None if r["gpu_mem_mb"] is None else round(r["gpu_mem_mb"], 1),
                        "sim_overhead_ms": round(r["sim_overhead_ms"], 2)})
            if "navigation" in r:
                nv = r["navigation"]
                row["nav_status"] = nv["status"]
                row["nav_dest_row"] = navigation.dest_row(nv, EVAL_H) or ""
                row["nav_unsafe_after_start_px"] = nv.get("path_unsafe_after_start_px", "")
                row["nav_start_blocked"] = nv.get("start_blocked", "")
                row["nav_lateral_m"] = nv.get("lateral_m", "")
                row["nav_steer"] = nv.get("steer", "")
                row["nav_dest_x"], row["nav_dest_y"] = nv["destination"] if nv["destination"] else ("", "")
            if "corridor_walkable" in r:
                row["corridor_walkable_r1"], row["corridor_walkable_r2"] = r["corridor_walkable"]
            if "yoloe_gate" in r:
                g = r["yoloe_gate"]
                row.update({"gate_ran": g["ran"], "gate_reason": g["reason"] or "",
                            "gate_first_status": g["first_status"], "gate_first_dest_row": g["first_dest_row"] or ""})
            row.update(r["timing_ms"])
            row.update({f"cpu_{k}": v for k, v in r.get("cpu_ms", {}).items()})
            row.update({f"yoloe_{k}_ms": v for k, v in r.get("yoloe_parts_ms", {}).items()})
            if "yoloe_conf" in r:
                row["yoloe_instances"] = len(r["yoloe_conf"])
        rows.append(row)

    if video:
        print("  rendering overlay video...")
        render(frames, slots, n_slots, gts, run, fps, f"{out}/overlay_walk{name}.mp4", name, color_name, t0, grid,
               speed, back_to_back, show_processed)

    summary = {}
    if t0 is not None:
        summary["video_window_s"] = [round(t0, 2), round(t0 + n_slots / fps, 2)]
    if labelled:
        summary.update({"live": prf(c_live), "processed_no_lag": prf(c_proc), "raw_model_baseline": prf(c_base),
                        "focus_coverage_near_field": round(cover_num / max(cover_den, 1), 4)})
    summary.update(live_replay.performance_summary(run, n, fps, speed, target_ms, display_ms, profile, back_to_back))
    if "navigation" in results[0]:
        st = {}
        for r in results:
            st[r["navigation"]["status"]] = st.get(r["navigation"]["status"], 0) + 1
        summary["navigation_status"] = st
        rows_ = [navigation.dest_row(r["navigation"], EVAL_H) for r in results]
        summary["destination_row"] = {f"R{k}": rows_.count(k) for k in sorted({x for x in rows_ if x})}
        uns = [r["navigation"] for r in results if r["navigation"]["status"] == "unsafe"]
        summary["unsafe_routes"] = {"total": len(uns),
                                    "only_start_footprint": sum(n.get("path_unsafe_after_start_px", 1) == 0 for n in uns),
                                    "crosses_unsafe_ground": sum(n.get("path_unsafe_after_start_px", 0) > 0 for n in uns)}
    if "navigation" in results[0]:
        summary["path"] = path_summary(results, live, n, fps)
    if "yoloe_gate" in results[0]:
        gs = [r["yoloe_gate"] for r in results]
        ran = [r for r in results if r["yoloe_gate"]["ran"]]
        reasons = {}
        for g in gs:
            if g["reason"]:
                reasons[g["reason"]] = reasons.get(g["reason"], 0) + 1
        summary["yoloe_gate"] = {
            "mode": gs[0]["mode"], "yoloe_ran_pct": round(100 * len(ran) / len(gs), 1), "yoloe_ran": len(ran),
            "trigger_reasons": reasons,
            "yoloe_ms_when_ran": round(float(np.mean([r["timing_ms"].get("yoloe_ms", 0) for r in ran])), 1) if ran else None,
            "first_pass_ms_when_retried": round(float(np.mean([r["timing_ms"]["gate_first_pass_ms"] for r in results
                                                               if "gate_first_pass_ms" in r["timing_ms"]])), 1)
            if any("gate_first_pass_ms" in r["timing_ms"] for r in results) else None}
    if "sobel_ms" in results[0]:
        sobel = np.array([r["sobel_ms"] for r in results])
        summary["sobel_ms"] = {"mean": round(sobel.mean(), 2), "p95": round(np.percentile(sobel, 95), 2)}
    if "color_ms" in results[0]:
        ms = np.array([r["color_ms"] for r in results])
        summary["color_ms"] = {"mean": round(ms.mean(), 2), "p95": round(np.percentile(ms, 95), 2)}
    if "color_objects" in results[0]:
        summary["color_objects"] = sum(len(r["color_objects"]) for r in results)
    return summary, rows


def add_model_args(ap):
    """The model and navigation options of the live simulation (shared with presentation_overlay.py)."""
    ap.add_argument("--sobel", action=argparse.BooleanOptionalAction, default=True, help="run the Sobel texture check")
    ap.add_argument("--sobel-window", type=int, nargs=2, default=WINDOW, metavar=("W", "H"), help="sliding-window width and height in pixels, odd")
    ap.add_argument("--sobel-threshold", type=float, default=THRESHOLD, help="spreads above normal texture before a pixel is rejected")
    add_model_in_arg(ap)
    add_color_args(ap)
    add_tracking_args(ap)
    add_yoloe_args(ap)
    ap.add_argument("--navigation", action=argparse.BooleanOptionalAction, default=True,
                    help="plan the route (AI Glasses Model/navigation.py) and draw it on the overlay (needs tracking)")
    ap.add_argument("--side", choices=("left", "right"), default="right", help="side-of-street flag for navigation")
    ap.add_argument("--nav-planner", default=navigation.PLANNER, choices=("astar", "dp", "jps", "greedy", "beam", "medial"),
                    help="route planner: astar or a nav_planners.py planner (Point C anywhere safe)")
    ap.add_argument("--camera-height", type=float, default=navigation.CAMERA_HEIGHT_M,
                    help="camera height above ground in metres, for the user's 20 in width")


def build_navigator(args):
    """The SidewalkNavigator these options describe (tracking, checks, YOLOE and navigation as set)."""
    track = tracker(args)
    return SidewalkNavigator(args.device, SobelTexture(args.sobel_window, args.sobel_threshold) if args.sobel else None,
                             color_check(args), track, side=args.side if args.navigation and track else None,
                             camera_height=args.camera_height, model_in=args.model_in, model=args.model,
                             walkable=args.walkable, fp16=args.fp16, yoloe=yoloe_check(args),
                             min_walk_prob=args.min_walk_prob, nav_planner=args.nav_planner)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    live_replay.add_camera_args(ap)
    ap.add_argument("--source", help="unlabelled video to replay instead of dataset_flip (no scoring, no outline)")
    ap.add_argument("--start", type=seconds, default=0.0, help="video source: window start, seconds or m:ss")
    ap.add_argument("--end", type=seconds, help="video source: window end, seconds or m:ss (default: end of video)")
    ap.add_argument("--step", type=int, default=1,
                    help="video source: every step-th video frame slot is a camera slot (default 1: the recorded "
                         "camera; e.g. 10 on a 20 fps video emulates a 2 FPS camera). --fps sets it from a rate")
    ap.add_argument("--full-res", action="store_true",
                    help="video source: give the navigator the video's own frame size instead of shrinking frames to "
                         f"{EVAL_W} wide (sidewalk_system.camera_frame); pixel-tuned settings are left as they are")
    ap.add_argument("--name", help="video source: walk name in the header and file names (default: its folder)")
    ap.add_argument("--limit", type=int, default=0, help="camera frames per walk")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--grid", action="store_true", help="--video: also draw the feature-tracking grid and each cell's motion")
    ap.add_argument("--walks", default="AB", help="walks to run: A (frames 1-600), B (mirrored 601-1200) or AB")
    ap.add_argument("--out", default=OUT, help="output directory")
    add_model_args(ap)
    ap.add_argument("--fast-decode", action="store_true",
                    help="dataset_flip: the earlier reduced JPEG decode (faster to load) instead of the live image path "
                         "(full decode + sidewalk_system.camera_frame)")
    args = ap.parse_args()
    color_name = "colour"
    os.makedirs(args.out, exist_ok=True)
    if args.playback_speed <= 0:
        ap.error("--playback-speed must be positive")
    live_replay.bench_env.setup(args)  # fixed machine settings; refuses an uncontrolled timing run before loading

    if args.source:
        if args.fast_decode:
            ap.error("--fast-decode is for dataset_flip")
        if args.full_res and args.camera_res:
            ap.error("--full-res and --camera-res both set the frame size; use one")
        cap = cv2.VideoCapture(args.source)
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        if args.fps is not None:
            if args.step != 1:
                ap.error("give --fps or --step, not both")
            args.step = live_replay.frame_step(args.fps, vfps, "the video")
        name = args.name or os.path.basename(os.path.dirname(os.path.abspath(args.source))) or "video"
        print(f"Walk {name}: loading {args.source} from {clock(args.start)} to "
              f"{clock(args.end) if args.end is not None else 'the end'}...")
        if args.step < 1:
            ap.error("--step must be at least 1")
        video_frames, video_slots, video_n_slots, fps, t0, repeats = load_video(args.source, args.start, args.end,
                                                                                args.step, args.full_res, args.camera_res)
        print(f"  frames given to the navigator at {FRAME_W}x{FRAME_H}"
              + (f" (camera delivers {args.camera_res[0]}x{args.camera_res[1]}, shrunk in the timed call)"
                 if args.camera_res else ""))
        print(f"  {video_n_slots} slots at {fps:g} FPS (every {args.step} video frames): {len(video_frames)} new "
              f"camera frames, {repeats} encoder repeats left out (capture gaps)")
        walks = {name: None}
        step = args.step
    else:
        if args.full_res:
            ap.error("--full-res is for a --source video")
        os.makedirs(OUT, exist_ok=True)
        step = live_replay.frame_step(args.fps, FPS, "dataset_flip")
        fps = FPS / step
        paths = sorted(glob.glob(f"{SRC}/*.jpg"))
        gts_all = load_gt(paths)
        walks = {k: v for k, v in {"A": range(0, N_ORIGINAL), "B": range(N_ORIGINAL, len(paths))}.items()
                 if k in args.walks.upper()}
    new_px = live_replay.scaled_forward_px(args.forward_px, fps)  # tracker motion is per camera frame
    if new_px != list(args.forward_px):
        args.forward_px = new_px
        print(f"  --forward-px scaled to the {fps:g} FPS camera: {' '.join(f'{v:.3g}' for v in args.forward_px)}")
    live_replay.warn_playback(args.playback_speed)
    t_load = time.perf_counter()
    nav = build_navigator(args)
    nav.camera_fps = fps  # time-based navigation settings (route easing, cue rate limit)
    load_s = round(time.perf_counter() - t_load, 1)
    rss_after_load = live_replay.rss_peak_mb()
    hardware = {"machine": live_replay.machine_info(args.device), "model_load_s": load_s}

    summaries, all_rows = {}, []
    for name, rng in walks.items():
        if args.source:
            frames, slots, gts, walk_t0 = video_frames[: args.limit or None], video_slots[: args.limit or None], None, t0
            n_slots = video_slots[args.limit] if 0 < args.limit < len(video_slots) else video_n_slots
            del video_frames
        else:
            idx = list(rng)[::step][: args.limit or None]  # every step-th recorded frame is a camera frame
            slots, n_slots = np.arange(len(idx)), len(idx)  # a steady camera: camera frame i in slot i
            gts, walk_t0 = gts_all[idx], None
            res = args.camera_res or (EVAL_W, EVAL_H)
            print(f"Walk {name}: preloading {len(idx)} camera frames at {res[0]}x{res[1]} (every {step} recorded "
                  f"frame{'s' if step > 1 else ''})...")
            frames = live_replay.load_frames([paths[i] for i in idx], args.camera_res, args.fast_decode)
            if live_replay.live_size(frames[0]) != (EVAL_W, EVAL_H):
                ap.error(f"--camera-res must shrink to the labels' {EVAL_W}x{EVAL_H} (a 16:9 size at least {EVAL_W} wide)")
        view = LiveView(frames)
        if "cold_start_ms" not in hardware:  # the very first frame of the session: GPU kernels, YOLOE set-up
            hardware["cold_start_ms"] = live_replay.cold_start_ms(nav, frames[0])
        live_replay.warmup(nav, frames)
        mode = "back to back (no clock)" if args.back_to_back else f"{n_slots / fps / args.playback_speed:.1f}s"
        print(f"  playing {mode} at {fps:g} FPS (playback x{args.playback_speed:g}) on {args.device}...")
        run = run_live(nav, frames, slots, fps, n_slots, speed=args.playback_speed, capture_ms=args.capture_latency_ms,
                       back_to_back=args.back_to_back, device=args.device)
        rss_peak = live_replay.rss_peak_mb()  # before the FLOP count and scoring allocate anything
        if "compute" not in hardware:  # GFLOPs per network, counted once after the walk (it would raise peak RSS)
            hardware["compute"] = live_replay.compute_profile(nav, view[0])
        s, rows = evaluate_walk(name, view, slots, n_slots, gts, run, fps, args.device, args.video, args.out,
                                color_name, walk_t0, args.grid, args.playback_speed, args.latency_target_ms,
                                args.display_latency_ms, hardware.get("compute"), args.back_to_back)
        if args.source:
            s["encoder_repeats_left_out"] = repeats
        s["memory"] = live_replay.memory_summary(rss_after_load, frames, rss_peak)
        s["cpu"]["peak_rss_mb"] = s["memory"]["rss_peak_mb"]  # kept for older readers
        summaries[name] = s
        all_rows += rows
        del frames, view

    fields = list(dict.fromkeys(k for r in all_rows for k in r))
    with open(f"{args.out}/per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    summary = {"fps": fps,
               "run": {"camera_fps": fps, "frame_step": step, "playback_speed": args.playback_speed,
                       "camera_res": list(args.camera_res) if args.camera_res else [FRAME_W, FRAME_H],
                       "capture_latency_ms": args.capture_latency_ms, "display_latency_ms": args.display_latency_ms,
                       "back_to_back": args.back_to_back, "latency_target_ms": args.latency_target_ms,
                       "image_path": "reduced JPEG decode" if args.fast_decode else "full decode + INTER_AREA (live)",
                       "forward_px": list(args.forward_px)},
               "hardware": hardware,
               "model": args.model, "walkable": list(nav.walkable), "dtype": str(nav.dtype),
               "segformer_pixel_values_shape": list(nav.last_input_shape),
               "segformer_logits_shape": list(nav.last_logits_shape), "frame_size": [FRAME_W, FRAME_H],
               "model_in": args.model_in if args.model_in == "frame" else list(args.model_in),
               "min_walk_prob": nav.min_walk_prob,
               "yoloe": {"weights": args.yoloe_weights, "conf": args.yoloe_conf, "cut": args.yoloe_cut,
                         "imgsz": args.yoloe_imgsz,
                         "memory": nav.yoloe.memory.describe() if nav.yoloe.memory else None}
               if args.yoloe else None, "walks": summaries}
    json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=2, default=str)

    print()
    m = hardware["machine"]
    print(f"Hardware: {m.get('cpu')} ({m.get('performance_cores')}P+{m.get('efficiency_cores')}E cores, "
          f"{m.get('ram_gb')} GB), {m['device']}, power {m.get('power_source')} {m.get('battery_pct') or ''}, "
          f"low power mode {m.get('low_power_mode')}")
    comp = hardware.get("compute", {})
    print("  " + ", ".join(f"{k}: {v.get('gflops')} GFLOPs, {v.get('params_m')} M params" for k, v in comp.items())
          + f"; model load {load_s} s, cold first frame {hardware['cold_start_ms']} ms")
    for name, s in summaries.items():
        print(f"Walk {name}:")
        for k in ("live", "processed_no_lag", "raw_model_baseline"):
            if k not in s:
                continue
            q = s[k]
            print(f"  {k:20s} IoU {q['iou']:.3f}  P {q['precision']:.3f}  R {q['recall']:.3f}  F1 {q['f1']:.3f}")
        if "focus_coverage_near_field" in s:
            print(f"  focus covers {100 * s['focus_coverage_near_field']:.1f}% of near-field sidewalk")
        else:
            print("  no labels: not scored")
        if "navigation_status" in s:
            print(f"  route status {s['navigation_status']}   destination rows {s.get('destination_row')}   "
                  f"unsafe routes {s.get('unsafe_routes')}")
        if "path" in s:
            print(f"  path {s['path']}")
        if "yoloe_gate" in s:
            print(f"  YOLOE gate {s['yoloe_gate']}")
        if "sobel_ms" in s:
            print(f"  sobel mean {s['sobel_ms']['mean']} ms p95 {s['sobel_ms']['p95']} ms")
        if "color_ms" in s:
            print(f"  colour mean {s['color_ms']['mean']} ms p95 {s['color_ms']['p95']} ms, "
                  f"{s.get('color_objects', 0)} objects")
        live_replay.print_performance(s)
        mm = s["memory"]
        print(f"  RSS after model load {mm['rss_after_model_load_mb']} MB, preloaded frames {mm['preloaded_frames_mb']} MB, "
              f"peak {mm['rss_peak_mb']} MB ({mm['rss_peak_minus_frames_mb']} MB without the frames)")
    print(f"\nOutputs in {args.out}/ (summary.json, per_frame.csv{', overlay_walk*.mp4' if args.video else ''})")


if __name__ == "__main__":
    main()
