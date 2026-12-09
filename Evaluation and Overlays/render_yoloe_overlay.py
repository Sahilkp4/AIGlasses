"""Scores the full pipeline (sidewalk_system defaults) on dataset_flip walk A and renders a 2 x 2 overlay per frame that
shows how the YOLOE expansion works. By default every camera frame is processed in order (no real-time dropping), so
the memory sees the same sequence as eval_yoloe_multibox.py. Frames come through the live image path (full decode +
camera_frame).

Camera (live_replay.add_render_args): --fps sets the camera rate (dataset_flip: 2 or a divisor, every 2/F-th frame;
--source: a divisor of the video's rate), the tracker's per-frame motion and the video rate (the video plays in real
time). --live plays the frames as a live camera (live_replay.run_live): frames that arrive while the model is busy
are dropped, and the video shows at every camera frame the newest finished result with a bar on top (LIVE / STALE /
no result yet); panels are drawn off the camera clock. --live adds performance.json (latency, drops, stages, ...) and
a live IoU (what is on screen against each camera frame's labels) to summary.json; frames.csv then has one row per
processed frame. --playback-speed, --camera-res, --capture/--display-latency-ms and --back-to-back as in
simulate_sidewalk.py.

  A  Inputs          the frame; SegFormer's focus area (yellow), labelled sidewalk (white outline), the prompt box
                     (orange), confirmed obstacle boxes (red, dashed while coasting), and the edge of the veto zone
                     (thin red line: SegFormer non-walkable > 0.8, where YOLOE may not add)
  B  Who added it    SegFormer's focus area (grey-green), pixels this frame's box added (cyan), pixels only memory added
                     (magenta), YOLOE matches the veto removed (red), YOLOE pixels cut inside confirmed obstacle boxes
                     (brown)
  C  Right or wrong  final focus area against the labels: SegFormer correct (dark green), YOLOE correct (bright green),
                     YOLOE wrong (red), SegFormer wrong (orange), labelled sidewalk missed (blue); the planned route
  D  Numbers         this frame's IoU (SegFormer alone / final), pixels added by box and memory (correct / wrong /
                     of which labelled road), vetoed (sidewalk / not), cut, route, YOLOE ms, what the memory did,
                     and the memory window (source frame, cosine to this frame's prompt, pixels it added)

Writes <out>/overlay.mp4 (at the camera rate), stills/<reason>/<frame>.jpg, frames.csv and summary.json.

  python3 "Evaluation and Overlays/render_yoloe_overlay.py"                    # walk A frames 1-600
  python3 "Evaluation and Overlays/render_yoloe_overlay.py" --frames 100 --out runs/yoloe_overlay_first100
  python3 "Evaluation and Overlays/render_yoloe_overlay.py" --opts "--no-yoloe-memory"
  python3 "Evaluation and Overlays/render_yoloe_overlay.py" --source data/Aria/<video>.mp4 --start 1:30 --end 2:30 --out runs/yoloe_overlay_aria
                                                     # unlabelled video: no scoring; panel C shows the final area
  python3 "Evaluation and Overlays/render_yoloe_overlay.py" --live --fps 1 --out runs/yoloe_overlay_live_1fps
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import csv
import glob
import json
import os
import random
import re
import shlex
import shutil

import cv2
import numpy as np

import feature_tracking
import live_replay
import navigation
from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
from eval_yoloe_embeddings_pipeline import default_pipeline
from overlay_draw import outline
from simulate_sidewalk import SRC
from yoloe_expand import BOX_COLOR

OUT = "runs/yoloe_overlay"
W, H = EVAL_W, EVAL_H
YELLOW, WHITE = (0, 230, 255), (255, 255, 255)
C_FOCUS, C_OWN, C_MEM, C_VETO, C_CUT = (120, 160, 120), (255, 220, 0), (230, 60, 230), (40, 40, 230), (40, 90, 150)
C_SEG_OK, C_YOLO_OK, C_YOLO_BAD, C_SEG_BAD, C_MISS = (0, 110, 0), (60, 240, 60), (0, 0, 255), (0, 150, 255), (220, 120, 0)
ROUTES = ("ok", "unsafe", "no_path", "no_destination")


def road_mask(json_path):
    d = json.load(open(json_path))
    sx, sy = EVAL_W / d["imageWidth"], EVAL_H / d["imageHeight"]
    m = np.zeros((EVAL_H, EVAL_W), np.uint8)
    for s in d["shapes"]:
        if re.sub(r"(_\d+|\d+)$", "", s["label"]) == "road":
            cv2.fillPoly(m, [np.round(np.array(s["points"]) * [sx, sy]).astype(np.int32)], 1)
    return m.astype(bool)


def paint(img, mask, colour, alpha=0.6):
    if mask is not None and mask.any():
        img[mask] = ((1 - alpha) * img[mask] + alpha * np.array(colour)).astype(np.uint8)


def text(img, lines, x=10, y=26, size=0.6, step=24, colour=WHITE):
    for t in lines:
        if isinstance(t, tuple):
            t, c = t
        else:
            c = colour
        cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, c, 1, cv2.LINE_AA)
        y += step
    return y


def draw_prompt_box(img, box):
    if box is not None:
        cv2.rectangle(img, tuple(box[:2]), tuple(box[2:]), BOX_COLOR, 2, cv2.LINE_AA)


def legend(img, items, y):
    x = 10
    for c, t in items:
        w = 34 + cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
        if x + w > img.shape[1] - 10:
            x, y = 10, y + 22
        cv2.rectangle(img, (x, y - 12), (x + 14, y + 2), c, -1)
        cv2.putText(img, t, (x + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
        x += w
    return y + 26


def panels(frame, r, gt, road, veto, fi, i, title=None):
    """The 2 x 2 overlay of one frame. gt None (an unlabelled --source video): panel C shows the walkable area and
    tracked anomalies instead of right / wrong, and the numbers are pixel counts without correct / wrong."""
    H, W = frame.shape[:2]
    labelled = gt is not None
    title = title or f"frame {i + 1}"
    seg, fin = r["segformer_focus"], r["focus"]
    added = fin & ~seg
    own = added & r.get("yoloe_own_mask", np.zeros_like(fin))
    mem = added & r.get("yoloe_memory_mask", np.zeros_like(fin)) & ~own
    vetoed = r.get("yoloe_vetoed", np.zeros_like(fin))
    cut = r.get("yoloe_cut", np.zeros_like(fin))

    a = frame.copy()
    outline(a, veto, C_VETO, 1)
    if labelled:
        outline(a, gt, WHITE, 1)
    outline(a, seg, YELLOW, 2)
    confirmed = {"tracks": [t for t in r.get("tracks", []) if t["state"] == "guaranteed"]}
    feature_tracking.draw_tracks(a, confirmed, width=2)
    draw_prompt_box(a, r.get("yoloe_box"))
    text(a, [f"A  inputs   {title}", "yellow focus area   " + ("white labels   " if labelled else "") + "orange prompt box",
             "red boxes confirmed obstacles   thin red line: veto zone edge", "(SegFormer non-walkable > 0.8)"])

    b = (frame * 0.45).astype(np.uint8)
    paint(b, seg, C_FOCUS, 0.55)
    paint(b, vetoed, C_VETO, 0.75)
    paint(b, cut, C_CUT, 0.85)
    paint(b, own, C_OWN, 0.75)
    paint(b, mem, C_MEM, 0.75)
    if labelled:
        outline(b, gt, WHITE, 1)
    draw_prompt_box(b, r.get("yoloe_box"))
    text(b, ["B  who added it"])

    c = (frame * 0.6).astype(np.uint8)
    n = lambda m: int(m.sum())
    k = lambda v: f"{v / 1000:.1f}k"
    route = r["navigation"]["status"] if "navigation" in r else "-"
    common = {"box": r.get("yoloe_box") is not None, "seg_focus_px": n(seg), "final_focus_px": n(fin), "route": route,
              "yoloe_ms": round(r["timing_ms"].get("yoloe_ms", 0.0), 1), "memory": r.get("yoloe_memory_event", "-"),
              "window": len(r.get("yoloe_bank", []))}
    if labelled:
        paint(c, seg & gt, C_SEG_OK, 0.6)
        paint(c, seg & ~gt, C_SEG_BAD, 0.7)
        paint(c, added & gt, C_YOLO_OK, 0.7)
        paint(c, added & ~gt, C_YOLO_BAD, 0.75)
        paint(c, gt & ~fin, C_MISS, 0.55)
        c_title = "C  right or wrong (final focus area vs labels) + route"
        seg_iou = n(seg & gt) / max(n(seg | gt), 1)
        stats = {"frame": i + 1, **common, "seg_iou": round(seg_iou, 4), "final_iou": round(fi, 4),
                 "own_ok": n(own & gt), "own_bad": n(own & ~gt), "own_road": n(own & road & ~gt),
                 "mem_ok": n(mem & gt), "mem_bad": n(mem & ~gt), "mem_road": n(mem & road & ~gt),
                 "vetoed_side": n(vetoed & gt), "vetoed_other": n(vetoed & ~gt), "cut_side": n(cut & gt),
                 "cut_other": n(cut & ~gt)}
        lines = [f"{title}   IoU SegFormer alone {seg_iou:.3f}  ->  final {fi:.3f}",
                 None,
                 (f"box added    correct {k(stats['own_ok'])}   wrong {k(stats['own_bad'])} "
                  f"(road {k(stats['own_road'])})", C_OWN),
                 (f"memory added correct {k(stats['mem_ok'])}   wrong {k(stats['mem_bad'])} "
                  f"(road {k(stats['mem_road'])})", C_MEM),
                 (f"vetoed       sidewalk {k(stats['vetoed_side'])}   not sidewalk {k(stats['vetoed_other'])}", (90, 90, 255)),
                 (f"cut in boxes sidewalk {k(stats['cut_side'])}   not sidewalk {k(stats['cut_other'])}", (80, 140, 220))]
        key2 = [(C_SEG_OK, "SegFormer ok"), (C_YOLO_OK, "YOLOE ok"), (C_YOLO_BAD, "YOLOE wrong"),
                (C_SEG_BAD, "SegFormer wrong"), (C_MISS, "missed")]
    else:
        paint(c, seg, C_SEG_OK, 0.6)
        paint(c, added, C_YOLO_OK, 0.7)
        paint(c, r.get("tracked_anomaly", np.zeros_like(fin)) & fin, C_SEG_BAD, 0.8)
        c_title = "C  final focus area (no labels) + route"
        stats = {"frame": i + 1, "time": title, **common, "own_px": n(own), "mem_px": n(mem), "vetoed_px": n(vetoed),
                 "cut_px": n(cut)}
        lines = [f"{title}   focus area: SegFormer {k(n(seg))}  ->  final {k(n(fin))}",
                 None,
                 (f"box added    {k(stats['own_px'])}", C_OWN),
                 (f"memory added {k(stats['mem_px'])}", C_MEM),
                 (f"vetoed       {k(stats['vetoed_px'])}  (SegFormer non-walkable > 0.8)", (90, 90, 255)),
                 (f"cut in boxes {k(stats['cut_px'])}", (80, 140, 220))]
        key2 = [(C_SEG_OK, "SegFormer focus"), (C_YOLO_OK, "YOLOE added"), (C_SEG_BAD, "tracked anomaly")]
    if "navigation" in r:
        navigation.draw_route(c, r["navigation"], text=False)
    text(c, [c_title])

    d = np.full((H, W, 3), 28, np.uint8)
    lines[1] = (f"prompt box: {'yes' if common['box'] else 'NONE (no focus area / too thin)'}   "
                f"route: {route}   YOLOE {common['yoloe_ms']} ms")
    y = text(d, [("D  numbers", WHITE)] + lines +
             [f"memory this frame: {common['memory']}   window {common['window']} / 8 (fed this frame):"], size=0.55)
    for e in r.get("yoloe_bank", []):
        cos = "  -  " if e["cos"] is None else f"{e['cos']:.2f}"
        y = text(d, [f"   slot {e['slot']}  from frame {e['frame'] + 1:>3}  cos {cos}  added {k(e['px'])}"], y=y,
                 size=0.48, step=19)
    y = max(y + 6, H - 118)
    y = legend(d, [(C_FOCUS, "SegFormer focus"), (C_OWN, "box added"), (C_MEM, "memory added"),
                   (C_VETO, "vetoed"), (C_CUT, "cut (obstacle)")], y)
    legend(d, key2, y)
    return np.vstack([np.hstack([a, b]), np.hstack([c, d])]), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600, help="walk A frames 1..N (at most 600)")
    ap.add_argument("--source", help="unlabelled video to run instead of dataset_flip walk A (no scoring)")
    ap.add_argument("--start", default="0", help="--source: window start, seconds or m:ss")
    ap.add_argument("--end", help="--source: window end, seconds or m:ss (default: end of video)")
    ap.add_argument("--step", type=int, default=1, help="--source: use every step-th video frame (or set --fps)")
    ap.add_argument("--opts", default="", help="sidewalk_system options to change, e.g. \"--no-yoloe-memory\"")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--stills", type=int, default=8, help="stills per reason")
    live_replay.add_render_args(ap)
    a = ap.parse_args()
    live_replay.check_render_args(a)
    os.makedirs(a.out, exist_ok=True)
    opts = shlex.split(a.opts)
    import simulate_sidewalk as sim
    if a.source:
        if a.fps:
            cap = cv2.VideoCapture(a.source)
            a.step = live_replay.frame_step(a.fps, cap.get(cv2.CAP_PROP_FPS) or 30.0, "the video")
            cap.release()
        start, end = sim.seconds(a.start), None if a.end is None else sim.seconds(a.end)
        frames, slots, n_slots, fps, t0, repeats = sim.load_video(a.source, start, end, a.step, camera_res=a.camera_res)
        print(f"{a.source} {sim.clock(start)}-{sim.clock(end) if end else 'end'}: {len(frames)} frames at "
              f"{frames[0].shape[1]}x{frames[0].shape[0]}, {fps:g} FPS ({repeats} encoder repeats left out)", flush=True)
        labels = [None] * len(frames)
        nums = list(range(len(frames)))
        titles = [f"t {sim.clock(t0 + sl / fps)}" for sl in slots]
    else:
        paths = sorted(glob.glob(f"{SRC}/*.jpg"))[: min(a.frames, 600)]  # walk A only
        frames, keep, fps = live_replay.dataset_camera(paths, a.fps, a.camera_res)
        slots, n_slots = np.arange(len(frames)), len(frames)
        print(f"walk A: {len(frames)} camera frames ({fps:g} FPS camera, every {len(paths) // max(len(keep), 1)} "
              f"recorded frame(s)) at {frames[0].shape[1]}x{frames[0].shape[0]}", flush=True)
        labels = [paths[i][:-4] + ".json" for i in keep]
        nums = keep  # stats and stills are numbered by dataset frame
        titles = [None] * len(frames)
    if "--forward-px" not in opts and abs(fps - live_replay.DATASET_FPS) > 1e-9:  # tracker bands are per camera frame
        opts += ["--forward-px"] + [f"{v:.4g}" for v in live_replay.scaled_forward_px(sim.DEFAULT_BAND_PX, fps)]
    nav, _ = default_pipeline(opts)
    kw = live_replay.process_kw(frames)
    tot = dict(tp=0, fp=0, fn=0)

    def draw(r):
        k = r["frame"]
        frame = live_replay.shown_frame(r, frames)
        gt, road = (gt_mask(labels[k]), road_mask(labels[k])) if labels[k] else (None, None)
        veto = nav.veto_mask(nav.yoloe.veto_prob, frame.shape[:2]) if nav.yoloe else np.zeros(frame.shape[:2], bool)
        fi = 0.0
        if gt is not None:
            fin = r["focus"]
            tp, fp, fn = int((fin & gt).sum()), int((fin & ~gt).sum()), int((~fin & gt).sum())
            tot["tp"] += tp; tot["fp"] += fp; tot["fn"] += fn
            fi = tp / max(tp + fp + fn, 1)
        img, st = panels(frame, r, gt, road, veto, fi, nums[k], titles[k])
        cv2.imwrite(f"{a.out}/_tmp_{st['frame'] - 1:04d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if st["frame"] % 50 == 0:
            print(f"frame {st['frame']}", flush=True)
        return img, st

    writer, live = None, {}
    def write(img):
        nonlocal writer
        if writer is None:
            writer = cv2.VideoWriter(f"{a.out}/overlay.mp4", cv2.VideoWriter_fourcc(*"avc1"), fps,
                                     (img.shape[1], img.shape[0]))
        writer.write(img)

    if a.live:
        live_replay.warmup(nav, frames)
        live_replay.warn_playback(a.playback_speed)
        lr = live_replay.LiveRender(draw, keep=("focus",))
        print(f"playing {len(frames)} frames live at {fps:g} FPS (playback x{a.playback_speed:g})...", flush=True)
        lr.run(nav, frames, slots, fps, n_slots, a, getattr(nav, "device", None))
        rows = [lr.stats[k] for k in sorted(lr.stats)]
        lt = dict(tp=0, fp=0, fn=0)
        for i in range(len(frames)):
            write(lr.panel(i, f"frame {nums[i] + 1}" if not a.source else titles[i]))
            if labels[i]:  # live score: what is on screen against this camera frame's labels
                gt, r = gt_mask(labels[i]), lr.result(i)
                fin = lr.mask(r, "focus") if r is not None else np.zeros_like(gt)
                lt["tp"] += int((fin & gt).sum()); lt["fp"] += int((fin & ~gt).sum()); lt["fn"] += int((~fin & gt).sum())
        live["performance"] = live_replay.render_performance(lr, len(frames), fps, a, f"{a.out}/performance.json",
                                                             nav, frames[0],
                                                             getattr(nav, "device", None))
        if lt["tp"] + lt["fp"] + lt["fn"]:
            live["live_iou"] = round(lt["tp"] / (lt["tp"] + lt["fp"] + lt["fn"]), 4)
    else:
        rows = []
        for k in range(len(frames)):
            r = nav.process(frames[k], int(slots[k]), **kw)
            r["frame"] = k
            img, st = draw(r)
            write(img)
            rows.append(st)
    writer.release()
    run_info = {"camera_fps": fps, "live": a.live, "playback_speed": a.playback_speed,
                "camera_res": list(a.camera_res) if a.camera_res else None, **live}
    if a.source:
        return finish_unlabelled(a, rows, run_info)

    # stills: the frames that best show each behaviour
    rng = random.Random(0)
    pick = {
        "yoloe_wrong": sorted(rows, key=lambda s: -(s["own_bad"] + s["mem_bad"])),
        "yoloe_correct": sorted(rows, key=lambda s: -(s["own_ok"] + s["mem_ok"])),
        "memory_added": sorted(rows, key=lambda s: -s["mem_ok"] - s["mem_bad"]),
        "veto_cost": sorted(rows, key=lambda s: -s["vetoed_side"]),
        "veto_saved": sorted(rows, key=lambda s: -s["vetoed_other"]),
        "no_box": [s for s in rows if not s["box"]],
        "random": rng.sample(rows, min(a.stills, len(rows))),
    }
    for reason, lst in pick.items():
        os.makedirs(f"{a.out}/stills/{reason}", exist_ok=True)
        for s in lst[: a.stills]:
            shutil.copy(f"{a.out}/_tmp_{s['frame'] - 1:04d}.jpg", f"{a.out}/stills/{reason}/{s['frame']:04d}.jpg")
    for f in glob.glob(f"{a.out}/_tmp_*.jpg"):
        os.remove(f)

    with open(f"{a.out}/frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    S = lambda k: int(sum(s[k] for s in rows))
    M = lambda v: round(v / 1e6, 3)
    summary = {
        "frames": len(rows), "opts": a.opts, "run": run_info,
        "iou": round(tot["tp"] / (tot["tp"] + tot["fp"] + tot["fn"]), 4), "p": round(tot["tp"] / (tot["tp"] + tot["fp"]), 4),
        "r": round(tot["tp"] / (tot["tp"] + tot["fn"]), 4),
        "mean_frame_iou": {"segformer": round(float(np.mean([s["seg_iou"] for s in rows])), 4),
                           "final": round(float(np.mean([s["final_iou"] for s in rows])), 4)},
        "box_added_mpx": {"correct": M(S("own_ok")), "wrong": M(S("own_bad")), "road": M(S("own_road"))},
        "memory_added_mpx": {"correct": M(S("mem_ok")), "wrong": M(S("mem_bad")), "road": M(S("mem_road"))},
        "vetoed_mpx": {"sidewalk": M(S("vetoed_side")), "not_sidewalk": M(S("vetoed_other"))},
        "cut_mpx": {"sidewalk": M(S("cut_side")), "not_sidewalk": M(S("cut_other"))},
        "frames_without_box": sum(not s["box"] for s in rows),
        "routes": {k: sum(s["route"] == k for s in rows) for k in ROUTES},
        "memory_events": {e: sum(s["memory"] == e for s in rows) for e in sorted({s["memory"] for s in rows})},
        "yoloe_ms_mean": round(float(np.mean([s["yoloe_ms"] for s in rows[1:]])), 1),
        "per_100_frames_iou": [round(float(np.mean([s["final_iou"] for s in rows[k:k + 100]])), 4)
                               for k in range(0, len(rows), 100)],
    }
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k != "run"}, indent=1))


def finish_unlabelled(a, rows, run_info):
    """Stills, frames.csv and summary.json for an unlabelled --source video."""
    rng = random.Random(0)
    pick = {"memory_added": sorted(rows, key=lambda s: -s["mem_px"]),
            "box_added": sorted(rows, key=lambda s: -s["own_px"]),
            "vetoed": sorted(rows, key=lambda s: -s["vetoed_px"]),
            "cut": sorted(rows, key=lambda s: -s["cut_px"]),
            "no_box": [s for s in rows if not s["box"]],
            "random": rng.sample(rows, min(a.stills, len(rows)))}
    for reason, lst in pick.items():
        os.makedirs(f"{a.out}/stills/{reason}", exist_ok=True)
        for s in lst[: a.stills]:
            shutil.copy(f"{a.out}/_tmp_{s['frame'] - 1:04d}.jpg", f"{a.out}/stills/{reason}/{s['frame']:04d}.jpg")
    for f in glob.glob(f"{a.out}/_tmp_*.jpg"):
        os.remove(f)
    with open(f"{a.out}/frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    S = lambda k: int(sum(s[k] for s in rows))
    M = lambda v: round(v / 1e6, 3)
    frac = lambda k: round(float(np.mean([s[k] for s in rows])), 1)
    summary = {
        "source": a.source, "start": a.start, "end": a.end, "step": a.step, "frames": len(rows), "opts": a.opts, "run": run_info,
        "frames_without_box": sum(not s["box"] for s in rows),
        "mean_focus_px": {"segformer": frac("seg_focus_px"), "final": frac("final_focus_px")},
        "added_mpx": {"box": M(S("own_px")), "memory": M(S("mem_px"))}, "vetoed_mpx": M(S("vetoed_px")),
        "cut_mpx": M(S("cut_px")),
        "routes": {k: sum(s["route"] == k for s in rows) for k in ROUTES},
        "memory_events": {e: sum(s["memory"] == e for s in rows) for e in sorted({s["memory"] for s in rows})},
        "yoloe_ms_mean": round(float(np.mean([s["yoloe_ms"] for s in rows[1:]])), 1),
    }
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
