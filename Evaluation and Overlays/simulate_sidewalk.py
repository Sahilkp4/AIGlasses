"""Replay dataset_flip as a live camera through sidewalk_system.SidewalkNavigator and score it against the labels.

Two walks: frames 1-600 (A) and their mirrored copies 601-1200 (B), each a fresh navigator session. Frames are
released on a wall clock at the camera rate (FPS, estimated from walking distance between frames; --fps overrides).
The navigator always takes the newest frame that has arrived; frames that arrive while it is busy are dropped.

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

Video source (--source, e.g. the HoloLens 2 recording): a window of an unlabelled video (--start, --end, as seconds or
m:ss) is replayed as one live walk, at the video's own frame rate. The video's frame slots are the camera timeline;
slots that only repeat the previous frame (the encoder filling a capture gap at constant fps) are not frames the
camera delivered, so they are left out and the gap stays a gap. Each new frame arrives at its slot's time, and the
navigator gets the slot as its frame index, so the tracker scales motion over gaps and drops alike. --forward-px,
tuned per camera frame at FPS on dataset_flip, is scaled to the video's rate unless given (untested beyond 2 FPS).
--step N keeps every N-th slot, emulating a slower camera. With no labels, nothing is scored against ground truth:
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
import navigation
from feature_tracking import (DEFAULT_BAND_PX, GUARANTEED_COLOR, TENTATIVE_COLOR, add_tracking_args, draw_tracks,
                              motion_text, tracker)
from sidewalk_system import (SidewalkNavigator, add_color_args, add_model_in_arg, add_yoloe_args, camera_frame,
                             color_check, yoloe_check)
from yoloe_expand import draw_prompt
from sobel_texture import THRESHOLD, WINDOW, SobelTexture, fill_holes

SRC = "data/dataset_flip"
OUT = "runs/sidewalk_system"
FPS = 2.0  # dataset_flip frames are about one walking step apart: ~1.1 m near frames 20-22, typically ~0.7 m at 1.4 m/s
N_ORIGINAL = 600  # frames 601-1200 are mirrored copies of 1-600
WARMUP = 10
NEAR_FIELD = 0.70  # rows below this fraction of the height are the near field for focus coverage
BASELINE_BATCH = 8
LEGEND_ROW_H = 20
# video source: a slot whose mean grey difference (0-255, at 320x180) from the last new frame is under this repeats it.
# On the HoloLens 2 recording repeats measure under 0.5 and new frames over 8, with nothing in between.
REPEAT_DIFF = 2.0
RSS_UNIT = 2 ** 20 if sys.platform == "darwin" else 2 ** 10  # ru_maxrss is bytes on macOS, KiB on Linux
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


class Camera:
    """Releases preloaded frames on a wall clock: frame i is available from slots[i] / fps (dataset_flip: slots[i] = i,
    a steady camera; a video source: the frame slot it was captured in, so capture gaps stay gaps). The walk lasts
    n_slots / fps."""

    def __init__(self, slots, fps, n_slots):
        self.arrive = np.asarray(slots, float) / fps
        self.duration, self.t0 = n_slots / fps, None

    def start(self):
        self.t0 = time.perf_counter()

    def now(self):
        return time.perf_counter() - self.t0

    def latest(self):
        return max(int(np.searchsorted(self.arrive, self.now(), side="right")) - 1, 0)

    def next_arrival(self, i):
        """When the frame after i arrives (the end of the walk after the last one)."""
        return self.arrive[i + 1] if i + 1 < len(self.arrive) else self.duration

    def done(self):
        return self.now() >= self.duration


def run_live(nav, frames, slots, fps, n_slots):
    """Single consumer on a live feed: grab the newest frame when free, drop the rest. Frame i arrives at slots[i] / fps
    and is passed to the navigator as camera frame slots[i], so the tracker scales its motion by the real gap."""
    cam, results, last = Camera(slots, fps, n_slots), [], -1
    cam.start()
    while not cam.done():
        idx = cam.latest()
        if idx == last:
            time.sleep(max(0.0, cam.next_arrival(idx) - cam.now()))
            continue
        start = cam.now()
        r = nav.process(frames[idx], int(slots[idx]))
        r["frame"], r["start"], r["end"] = idx, start, cam.now()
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
            for k in ("swept", "walls"):
                n[k] = None if n[k] is None else np.packbits(n[k])
            n.pop("safe", None)
            n["hard"] = None
            r.pop("corridor", None)
        for k in ("focus", "sidewalk", "anomaly", "color_anomaly", "tracked_anomaly", "refined_sidewalk",
                  "refined_focus", "segformer_focus", "yoloe_mask", "walkable", "yoloe_cut"):
            r.pop(k, None)
        results.append(r)
        last = idx
    return results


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


def load_video(path, start, end, step=1, full_res=False):
    """The live camera feed in video path from start to end (seconds; end None: to the last frame), as the live loop
    sees it (sidewalk_system.camera_frame, EVAL_W x EVAL_H). The video's frame slots (every step-th; 1, every slot, is
    the recorded camera) are the timeline. A slot that repeats the last new frame (mean grey difference under
    REPEAT_DIFF) is the encoder filling a capture gap at constant fps, not a frame the camera delivered, so it is
    left out and the gap stays in the timeline. Returns (frames, their slots counted from start, number of slots,
    slot rate, video time of the first slot, repeats left out). full_res keeps the video's own frame size instead
    (no camera_frame shrink) and sets FRAME_W x FRAME_H to it."""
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
    elif vw and vh:  # camera_frame's size for this video, so a non-16:9 camera (e.g. Aria 4:3) is not stretched
        FRAME_W, FRAME_H = camera_frame(np.zeros((vh, vw, 1), np.uint8)).shape[1::-1]
    est_gb = (last - first) / step * FRAME_W * FRAME_H * 3 / 1e9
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
        if not full_res:
            f = camera_frame(f)
        if f.shape[:2] != (FRAME_H, FRAME_W):  # masks are packed at FRAME_W x FRAME_H
            if not warned:
                print(f"  warning: frames are {f.shape[1]}x{f.shape[0]}, stretched to {FRAME_W}x{FRAME_H}")
                warned = True
            f = cv2.resize(f, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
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


def render(frames, slots, n_slots, gts, results, fps, path, walk, color_name, t0=None, grid=False):
    """What the wearer's display would show, at real speed: one video frame per camera slot (fps), each the newest
    camera frame that had arrived, with the newest result that had finished before the next slot (lag and drops
    show). The overlay: SegFormer regions, Sobel and colour rejections and their combinations, split by whether they
    fall on sidewalk or in a hole of the focus area, and the outline of the labelled sidewalk (gts None: no labels, no
    outline). With one slot per frame (dataset_flip) this is one video frame per camera frame. t0, for a video source,
    is the video time of the first slot, shown in the header. grid: also draw the feature-tracking grid (thin grey
    lines, each cell labelled with its name and this frame's motion, render_tracking.draw_band_lines)."""
    arrive = np.asarray(slots, float) / fps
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
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), fps, (FRAME_W, FRAME_H))
    shown, ready = 0, -1
    for j in range(n_slots):
        while shown + 1 < len(frames) and arrive[shown + 1] <= j / fps:  # newest camera frame that has arrived
            shown += 1
        while ready + 1 < len(results) and results[ready + 1]["end"] <= (j + 1) / fps:  # newest result ready
            ready += 1
        k = ready if ready >= 0 else None
        out = frames[shown].copy()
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
            age = 1000 * (max(r["end"], j / fps) - arrive[r["frame"]])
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
            gt = unpack(gts[shown])
            contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.rectangle(out, (0, 0), (FRAME_W, header_h), (0, 0, 0), -1)
        when = f"t={j / fps:6.2f}s" if t0 is None else f"video {clock(t0 + j / fps)}"
        text(out, f"walk {walk}  {when}  frame {shown + 1}/{len(frames)}   {line2}", (10, 20), 0.5)
        text(out, line1, (10, 42), 0.5, (0, 255, 255))
        if has_nav:
            text(out, line3, (10, 64), 0.5, navigation.ROUTE_COLOR)
        legend(out, items, legend_y)
        writer.write(out)
    writer.release()


def stage_summary(results):
    """Mean, p95 and share of mean latency for each pipeline stage, plus what the stages do not account for."""
    keys = list(results[0]["timing_ms"])
    lat = np.array([r["latency_ms"] for r in results])
    rows = {k: np.array([r["timing_ms"][k] for r in results]) for k in keys}
    rows["unaccounted"] = lat - sum(rows.values())
    return {k: {"mean": round(float(v.mean()), 2), "p95": round(float(np.percentile(v, 95)), 2),
                "share_pct": round(100 * float(v.mean()) / float(lat.mean()), 1)} for k, v in rows.items()}


def evaluate_walk(name, frames, slots, n_slots, gts, results, fps, device, video, out, color_name="colour", t0=None,
                  grid=False):
    """Scores and summarises one walk; camera frame i arrived at slots[i] / fps, and the walk lasted n_slots / fps.
    gts None (an unlabelled video source): no IoU, baseline or coverage; latency, drops, stage timing and route
    status only. t0: video time of the first slot, for the overlay and the CSV."""
    n = len(frames)
    labelled = gts is not None
    arrive = np.asarray(slots, float) / fps
    dur = n_slots / fps
    # live: newest result finished before the next frame arrived
    live, k = [None] * n, -1
    for i in range(n):
        nxt = arrive[i + 1] if i + 1 < n else dur
        while k + 1 < len(results) and results[k + 1]["end"] <= nxt:
            k += 1
        live[i] = k if k >= 0 else None

    if labelled:
        print(f"  computing raw-model baseline on {len(results)} processed frames...")
        base = baseline_masks(frames, [r["frame"] for r in results], device)

    c_live, c_proc, c_base = np.zeros(3, np.int64), np.zeros(3, np.int64), np.zeros(3, np.int64)
    cover_num, cover_den = 0, 0
    rows, by_frame = [], {r["frame"]: r for r in results}
    for i in range(n):
        kk = live[i]
        row = {"walk": name, "frame": i + 1}
        if t0 is not None:
            row["video_time_s"] = round(t0 + arrive[i], 3)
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
            row["latency_ms"] = r["latency_ms"]
            if "navigation" in r:
                row["nav_status"] = r["navigation"]["status"]
            row.update(r["timing_ms"])
        rows.append(row)

    if video:
        print("  rendering overlay video...")
        render(frames, slots, n_slots, gts, results, fps, f"{out}/overlay_walk{name}.mp4", name, color_name, t0, grid)

    lat = np.array([r["latency_ms"] for r in results])
    ages = np.array([1000 * (r["end"] - arrive[r["frame"]]) for r in results])  # capture -> result available
    summary = {"frames": n, "processed": len(results), "dropped_pct": round(100 * (1 - len(results) / n), 1)}
    if t0 is not None:
        summary["video_window_s"] = [round(t0, 2), round(t0 + dur, 2)]
    if labelled:
        summary.update({"live": prf(c_live), "processed_no_lag": prf(c_proc), "raw_model_baseline": prf(c_base),
                        "focus_coverage_near_field": round(cover_num / max(cover_den, 1), 4)})
    summary.update({
        "latency_ms": {"mean": round(lat.mean(), 1), "p95": round(np.percentile(lat, 95), 1), "max": round(lat.max(), 1)},
        "capture_to_result_ms": {"mean": round(ages.mean(), 1), "p95": round(np.percentile(ages, 95), 1)},
        "update_hz": round(len(results) / dur, 2),
    })
    if "navigation" in results[0]:
        st = {}
        for r in results:
            st[r["navigation"]["status"]] = st.get(r["navigation"]["status"], 0) + 1
        summary["navigation_status"] = st
    if "sobel_ms" in results[0]:
        sobel = np.array([r["sobel_ms"] for r in results])
        summary["sobel_ms"] = {"mean": round(sobel.mean(), 2), "p95": round(np.percentile(sobel, 95), 2)}
    if "color_ms" in results[0]:
        ms = np.array([r["color_ms"] for r in results])
        summary["color_ms"] = {"mean": round(ms.mean(), 2), "p95": round(np.percentile(ms, 95), 2)}
    summary["stages_ms"] = stage_summary(results)
    if "color_objects" in results[0]:
        summary["color_objects"] = sum(len(r["color_objects"]) for r in results)
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--fps", type=float, help=f"camera capture rate of dataset_flip (default {FPS:g}); a --source "
                                                "video's camera rate is its fps / --step")
    ap.add_argument("--source", help="unlabelled video to replay instead of dataset_flip (no scoring, no outline)")
    ap.add_argument("--start", type=seconds, default=0.0, help="video source: window start, seconds or m:ss")
    ap.add_argument("--end", type=seconds, help="video source: window end, seconds or m:ss (default: end of video)")
    ap.add_argument("--step", type=int, default=1,
                    help="video source: every step-th video frame slot is a camera slot (default 1: the recorded "
                         "camera; e.g. 10 on a 20 fps video emulates a 2 FPS camera)")
    ap.add_argument("--full-res", action="store_true",
                    help="video source: give the navigator the video's own frame size instead of shrinking frames to "
                         f"{EVAL_W} wide (sidewalk_system.camera_frame); pixel-tuned settings are left as they are")
    ap.add_argument("--name", help="video source: walk name in the header and file names (default: its folder)")
    ap.add_argument("--limit", type=int, default=0, help="frames per walk")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--grid", action="store_true", help="--video: also draw the feature-tracking grid and each cell's motion")
    ap.add_argument("--walks", default="AB", help="walks to run: A (frames 1-600), B (mirrored 601-1200) or AB")
    ap.add_argument("--out", default=OUT, help="output directory")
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
    ap.add_argument("--camera-height", type=float, default=navigation.CAMERA_HEIGHT_M,
                    help="camera height above ground in metres, for the user's 20 in width")
    ap.add_argument("--live-resize", action="store_true",
                    help="decode frames at full resolution and shrink them with sidewalk_system.camera_frame, as the live "
                         "loop does, instead of the faster reduced JPEG decode")
    args = ap.parse_args()
    color_name = "colour"
    os.makedirs(args.out, exist_ok=True)

    if args.source:
        if args.fps is not None:
            ap.error("--fps is for dataset_flip; a --source video's camera rate is set by --step")
        if args.live_resize:
            ap.error("--live-resize is for dataset_flip; video frames go through camera_frame unless --full-res")
        name = args.name or os.path.basename(os.path.dirname(os.path.abspath(args.source))) or "video"
        print(f"Walk {name}: loading {args.source} from {clock(args.start)} to "
              f"{clock(args.end) if args.end is not None else 'the end'}...")
        if args.step < 1:
            ap.error("--step must be at least 1")
        video_frames, video_slots, video_n_slots, fps, t0, repeats = load_video(args.source, args.start, args.end,
                                                                                args.step, args.full_res)
        print(f"  frames given to the navigator at {FRAME_W}x{FRAME_H}")
        print(f"  {video_n_slots} slots at {fps:g} FPS (every {args.step} video frames): {len(video_frames)} new "
              f"camera frames, {repeats} encoder repeats left out (capture gaps)")
        if fps != FPS and args.forward_px == list(DEFAULT_BAND_PX):  # defaults are per camera frame at FPS
            args.forward_px = [v * FPS / fps for v in DEFAULT_BAND_PX]
            print(f"  --forward-px scaled to the {fps:g} FPS camera: {' '.join(f'{v:.3g}' for v in args.forward_px)}")
        walks = {name: None}
    else:
        if args.full_res:
            ap.error("--full-res is for a --source video")
        os.makedirs(OUT, exist_ok=True)
        fps = args.fps or FPS
        paths = sorted(glob.glob(f"{SRC}/*.jpg"))
        gts_all = load_gt(paths)
        walks = {k: v for k, v in {"A": range(0, N_ORIGINAL), "B": range(N_ORIGINAL, len(paths))}.items()
                 if k in args.walks.upper()}
    track = tracker(args)
    nav = SidewalkNavigator(args.device, SobelTexture(args.sobel_window, args.sobel_threshold) if args.sobel else None,
                            color_check(args), track, side=args.side if args.navigation and track else None,
                            camera_height=args.camera_height, model_in=args.model_in, model=args.model,
                            walkable=args.walkable, fp16=args.fp16, yoloe=yoloe_check(args),
                            min_walk_prob=args.min_walk_prob)

    summaries, all_rows = {}, []
    for name, rng in walks.items():
        if args.source:
            frames, slots, gts, walk_t0 = video_frames[: args.limit or None], video_slots[: args.limit or None], None, t0
            n_slots = video_slots[args.limit] if 0 < args.limit < len(video_slots) else video_n_slots
            del video_frames
        else:
            idx = list(rng)[: args.limit or None]
            slots, n_slots = np.arange(len(idx)), len(idx)  # a steady camera: frame i in slot i
            gts, walk_t0 = gts_all[idx], None
            print(f"Walk {name}: preloading {len(idx)} frames at {EVAL_W}x{EVAL_H}...")
            if args.live_resize:
                frames = [camera_frame(cv2.imread(paths[i])) for i in idx]
                assert frames[0].shape[:2] == (EVAL_H, EVAL_W), frames[0].shape
            else:
                frames = [cv2.resize(cv2.imread(paths[i], cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H)) for i in idx]
        for img in frames[:WARMUP]:
            nav.process(img)
        if nav.tracker:  # each walk is a fresh session; warmup frames must not leave tracks behind
            nav.tracker.reset()
        if nav.yoloe and nav.yoloe.memory:  # nor stored YOLOE embeddings
            nav.yoloe.memory.reset()
        print(f"  playing {n_slots / fps:.1f}s at {fps:g} FPS on {args.device}...")
        cpu0 = time.process_time()
        results = run_live(nav, frames, slots, fps, n_slots)
        cpu_ms = 1000 * (time.process_time() - cpu0)  # all threads of this process, including idle waits' overhead
        s, rows = evaluate_walk(name, frames, slots, n_slots, gts, results, fps, args.device, args.video, args.out,
                                color_name, walk_t0, args.grid)
        if args.source:
            s["encoder_repeats_left_out"] = repeats
        s["cpu"] = {"ms_per_processed_frame": round(cpu_ms / len(results), 1),
                    "utilisation_pct_of_one_core": round(100 * cpu_ms / (1000 * n_slots / fps), 1),
                    "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / RSS_UNIT, 0)}
        summaries[name] = s
        all_rows += rows
        del frames

    fields = list(dict.fromkeys(k for r in all_rows for k in r))
    with open(f"{args.out}/per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    summary = {"fps": fps, "model": args.model, "walkable": list(nav.walkable), "dtype": str(nav.dtype),
               "segformer_pixel_values_shape": list(nav.last_input_shape),
               "segformer_logits_shape": list(nav.last_logits_shape), "frame_size": [FRAME_W, FRAME_H],
               "model_in": args.model_in if args.model_in == "frame" else list(args.model_in),
               "min_walk_prob": nav.min_walk_prob,
               "yoloe": {"weights": args.yoloe_weights, "conf": args.yoloe_conf, "cut": args.yoloe_cut,
                         "imgsz": args.yoloe_imgsz,
                         "memory": nav.yoloe.memory.describe() if nav.yoloe.memory else None}
               if args.yoloe else None, "walks": summaries}
    json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=2)

    print()
    for name, s in summaries.items():
        print(f"Walk {name}: {s['processed']}/{s['frames']} frames processed ({s['dropped_pct']}% dropped), "
              f"{s['update_hz']} Hz, latency mean {s['latency_ms']['mean']} ms p95 {s['latency_ms']['p95']} ms")
        for k in ("live", "processed_no_lag", "raw_model_baseline"):
            if k not in s:
                continue
            m = s[k]
            print(f"  {k:20s} IoU {m['iou']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}")
        if "focus_coverage_near_field" in s:
            print(f"  focus covers {100 * s['focus_coverage_near_field']:.1f}% of near-field sidewalk")
        else:
            print("  no labels: not scored")
        if "navigation_status" in s:
            print(f"  route status {s['navigation_status']}")
        if "sobel_ms" in s:
            print(f"  sobel mean {s['sobel_ms']['mean']} ms p95 {s['sobel_ms']['p95']} ms")
        if "color_ms" in s:
            print(f"  colour mean {s['color_ms']['mean']} ms p95 {s['color_ms']['p95']} ms, "
                  f"{s.get('color_objects', 0)} objects")
        print("  stage                mean ms    p95 ms   share of latency")
        for k, v in s["stages_ms"].items():
            print(f"  {k:18s} {v['mean']:9.2f} {v['p95']:9.2f} {v['share_pct']:9.1f}%")
        c = s["cpu"]
        print(f"  CPU {c['ms_per_processed_frame']} ms per processed frame "
              f"({c['utilisation_pct_of_one_core']}% of one core over the walk), peak RSS {c['peak_rss_mb']:.0f} MB")
    print(f"\nOutputs in {args.out}/ (summary.json, per_frame.csv{', overlay_walk*.mp4' if args.video else ''})")


if __name__ == "__main__":
    main()
