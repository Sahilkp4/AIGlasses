"""Presentation overlay: a demo video of the planned route, from a simulated live run.

The run is simulate_sidewalk.py's live simulation, through the same code (load_video, build_navigator, run_live with
live_replay's camera clock and bench_env's fixed machine settings): the camera delivers frames at --fps (default 10),
the model takes the newest frame whenever it is free and frames that arrive while it is busy are dropped.

The video shows only the frames the model processed, each with its own route, so it shows exactly what the model
saw and decided. It is written at the processing rate (processed frames / window length), so it plays in real time
and drops show as the motion stepping. The frames are read from the source video at its own resolution (1920x1080
for WalkingTours); the route is drawn on them, scaled from the navigator's 960x540:
  - route: a guide line (map-app style) along the smoothed route, a blue line with a white outline and a soft drop
    shadow, ending in an arrowhead at the destination (Point C); its width follows the footprint, so it narrows with
    distance
  - no route (no_path / no_destination): a red marker that steps sideways along the bottom of the frame, then
    leads into the closest safe space (nav_planners.recovery_marker; overlay only, computed off the clock)
Nothing else is drawn (no masks, boxes, text or HUD).
Drawing is for visualisation only and is never timed: the live run finishes first (the latencies, drops and route
statuses all come from it), then the video is drawn from its saved results.

  python3 "Evaluation and Overlays/presentation_overlay.py"                                  # WalkingTours 8:00-10:00, 10 FPS
  python3 "Evaluation and Overlays/presentation_overlay.py" --start 8:00 --end 8:20         # a 20 s clip
  python3 "Evaluation and Overlays/presentation_overlay.py" --source data/MicrosoftHolo2/rgb.mp4 --start 1:30 --end 2:30
Outputs: runs/presentation/<name>_<start>_<end>_<fps>fps/ (presentation.mp4, summary.json).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))
import argparse
import json
import os
import sys

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))  # repo root: data/ and runs/ paths
import cv2
import numpy as np
import torch

import live_replay
import navigation
import simulate_sidewalk as sim

SOURCE = "data/WalkingTours/Singapore_first10min.mp4"
START, END = "8:00", "10:00"
FPS = 10.0
OUT = "runs/presentation"

# ---- look (BGR) ----
LINE = (235, 140, 20)  # blue line and arrowhead
RECOVERY = (40, 40, 230)  # red: the no-route marker (step sideways, then into the closest safe space)
OUTLINE = (255, 255, 255)  # white outline around both
LINE_WIDTH = 0.55  # outline width as a share of the footprint's half-width (perspective: wider near the wearer)
CORE = 0.72  # blue core width as a share of the outline width
SHADOW = 0.45  # darkness of the soft drop shadow
NO_ROUTE = ("no_path", "no_destination")



# ---------------------------------------------------------------------------------------------------------------------
# route drawing
# ---------------------------------------------------------------------------------------------------------------------
chaikin, resample = navigation.chaikin, navigation.resample  # shared with the planner


def route_geometry(path, nav_h, cam_h):
    """Smoothed centre line (navigator pixels), half-width per point (footprint / 2) and unit tangents. The route is
    extended to the bottom edge so the band starts under the wearer."""
    pts = np.asarray(path, float)
    pts = np.vstack([[pts[0, 0], nav_h + 4], pts])
    pts = resample(chaikin(pts), 2.0)
    half = 0.5 * navigation.PATH_WIDTH_FACTOR * navigation.width_px(np.minimum(pts[:, 1], nav_h - 1), nav_h, cam_h)
    tan = np.gradient(pts, axis=0)
    tan /= np.maximum(np.hypot(tan[:, 0], tan[:, 1]), 1e-6)[:, None]
    return pts, np.maximum(half, 0.6), tan




def _pt(p):
    return tuple(np.round(np.asarray(p) * 16).astype(int))  # cv2 sub-pixel (shift=4)


def draw_route(img, nav, scale, nav_h, cam_h, colour=LINE):
    """The route as a guide line (map-app style), on img (display size) in place: a blue centre line with a white
    outline, ending in an arrowhead at the destination (Point C), over a soft drop shadow. Its width follows the
    footprint, so it narrows with distance. colour: the line's core colour (RECOVERY for the no-route marker)."""
    if not nav.get("path") or len(nav["path"]) < 2:
        return img
    H, W = img.shape[:2]
    pts, half, _ = route_geometry(nav["path"], nav_h, cam_h)
    P, Hw = pts * scale, half * scale
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    width = np.maximum(Hw * LINE_WIDTH, 3)
    # the line stops where the arrowhead starts
    head_len = max(Hw[-1] * 1.1, 14 * scale)
    end = max(int(np.searchsorted(seg, seg[-1] - head_len)), 1)
    t = P[-1] - P[end]
    t /= max(np.hypot(*t), 1e-6)
    n = np.array([-t[1], t[0]])
    wing = max(width[end] * 1.35, 10 * scale)
    head = np.array([P[-1] + t * 2, P[end] + n * wing, P[end] - n * wing])
    inner = np.array([P[-1] - t * 4, P[end] + n * wing * 0.72 + t * 2, P[end] - n * wing * 0.72 + t * 2])
    # work inside the bounding box (the shadow blur is the costly part)
    pad = int(width.max() + 20 * scale)
    x0, y0 = max(int(min(P[:, 0].min(), head[:, 0].min())) - pad, 0), max(int(min(P[:, 1].min(), head[:, 1].min())) - pad, 0)
    x1, y1 = min(int(max(P[:, 0].max(), head[:, 0].max())) + pad, W), min(int(max(P[:, 1].max(), head[:, 1].max())) + pad, H)
    if x1 <= x0 or y1 <= y0:
        return img
    roi = img[y0:y1, x0:x1]
    off = np.array([x0, y0], float)
    P, head, inner = P - off, head - off, inner - off
    shadow = np.zeros(roi.shape[:2], np.float32)
    drop = np.array([2, 4]) * scale / 2
    for k in range(end):
        cv2.line(shadow, _pt(P[k] + drop), _pt(P[k + 1] + drop), 1.0, int(width[k] * 1.3), cv2.LINE_AA, shift=4)
    cv2.fillPoly(shadow, [np.int32(np.round((head + drop) * 16))], 1.0, cv2.LINE_AA, shift=4)
    a = (cv2.GaussianBlur(shadow, (0, 0), 5 * scale) * SHADOW)[..., None]
    roi[:] = np.clip(roi * (1 - a), 0, 255).astype(np.uint8)
    for c, k_w in ((OUTLINE, 1.0), (colour, CORE)):
        for k in range(end):
            cv2.line(roi, _pt(P[k]), _pt(P[k + 1]), c, max(int(round(width[k] * k_w)), 2), cv2.LINE_AA, shift=4)
    cv2.fillPoly(roi, [np.int32(np.round(head * 16))], OUTLINE, cv2.LINE_AA, shift=4)
    cv2.fillPoly(roi, [np.int32(np.round(inner * 16))], colour, cv2.LINE_AA, shift=4)
    return img


def draw_nav(img, nav, scale, nav_h, cam_h):
    """A navigation result as the overlay shows it: the route in blue, or, on a frame with no route, its recovery
    marker (nav["recovery"], from nav_planners.recovery_marker) in red; nothing when there is neither."""
    if nav.get("status") not in NO_ROUTE:
        return draw_route(img, nav, scale, nav_h, cam_h)
    if nav.get("recovery"):
        return draw_route(img, nav["recovery"], scale, nav_h, cam_h, colour=RECOVERY)
    return img


# ---------------------------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    live_replay.add_camera_args(ap, fps_help=f"camera rate (default {FPS:g}; a divisor of the video's rate)")
    ap.set_defaults(fps=FPS)
    ap.add_argument("--source", default=SOURCE, help="video to replay as the live camera")
    ap.add_argument("--start", type=sim.seconds, default=sim.seconds(START), help="window start, seconds or m:ss")
    ap.add_argument("--end", type=sim.seconds, default=sim.seconds(END), help="window end, seconds or m:ss")
    ap.add_argument("--name", help="name in the output folder (default: the video's folder)")
    ap.add_argument("--out", default=OUT, help="output directory (a sub-folder per run)")
    sim.add_model_args(ap)
    args = ap.parse_args()
    live_replay.bench_env.setup(args)  # fixed machine settings; refuses an uncontrolled run before loading

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        ap.error(f"cannot open {args.source}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    disp_w, disp_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    step = live_replay.frame_step(args.fps, vfps, "the video")
    name = args.name or os.path.basename(os.path.dirname(os.path.abspath(args.source))) or "video"
    tag = lambda t: f"{int(t // 60):02d}{int(t % 60):02d}"
    out_dir = f"{args.out}/{name}_{tag(args.start)}_{tag(args.end)}_{args.fps:g}fps"
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading {args.source} {sim.clock(args.start)}-{sim.clock(args.end)} as a {args.fps:g} FPS camera...")
    frames, slots, n_slots, fps, t0, repeats = sim.load_video(args.source, args.start, args.end, step,
                                                              camera_res=args.camera_res)
    nav_w, nav_h = sim.FRAME_W, sim.FRAME_H
    new_px = live_replay.scaled_forward_px(args.forward_px, fps)  # tracker motion is per camera frame
    args.forward_px = new_px
    nav = sim.build_navigator(args)
    nav.camera_fps = fps  # time-based navigation settings (route easing, cue rate limit)
    cold = live_replay.cold_start_ms(nav, frames[0])
    live_replay.warmup(nav, frames)
    print(f"  {len(frames)} camera frames in {n_slots} slots; playing {n_slots / fps:.1f} s live on {args.device}...")
    run = sim.run_live(nav, frames, slots, fps, n_slots, speed=args.playback_speed,
                       capture_ms=args.capture_latency_ms, back_to_back=args.back_to_back, device=args.device)
    results = run["results"]
    del frames

    # video: one frame per processed frame, read at the source's resolution
    window_s = n_slots / fps
    out_fps = len(results) / window_s if not args.back_to_back else fps
    path = f"{out_dir}/presentation.mp4"
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), out_fps, (disp_w, disp_h))
    scale = disp_w / nav_w
    first = int(round(args.start * vfps))
    cap = cv2.VideoCapture(args.source)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    pos = first
    statuses = {}
    for r in results:
        want = first + int(slots[r["frame"]]) * step
        while pos < want:
            cap.grab()
            pos += 1
        ok, img = cap.read()
        pos += 1
        if not ok:
            break
        if img.shape[:2] != (disp_h, disp_w):
            img = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        n = r.get("navigation") or {"status": "no_path", "path": []}
        statuses[n["status"]] = statuses.get(n["status"], 0) + 1
        draw_nav(img, n, scale, nav_h, args.camera_height)
        writer.write(img)
    writer.release()
    cap.release()

    lat = np.array([r["latency_ms"] for r in results])
    summary = {"source": args.source, "window": [sim.clock(args.start), sim.clock(args.end)], "camera_fps": fps,
               "camera_frames": len(slots), "processed": len(results), "dropped": len(slots) - len(results),
               "encoder_repeats_left_out": repeats, "video": path, "video_fps": round(out_fps, 3),
               "video_size": [disp_w, disp_h], "latency_ms_mean": round(float(lat.mean()), 1),
               "latency_ms_p95": round(float(np.percentile(lat, 95)), 1), "cold_start_ms": cold,
               "route_status": statuses, "no_route_frames": sum(statuses.get(s, 0) for s in NO_ROUTE),
               "planner": nav.nav_planner, "back_to_back": args.back_to_back,
               "bench": live_replay.bench_env.record()}
    json.dump(summary, open(f"{out_dir}/summary.json", "w"), indent=2, default=str)
    print(f"  processed {len(results)} of {len(slots)} camera frames ({summary['dropped']} dropped); latency mean "
          f"{summary['latency_ms_mean']} ms, p95 {summary['latency_ms_p95']} ms; no route on "
          f"{summary['no_route_frames']} frames; route status {statuses}")
    print(f"  video: {path} ({disp_w}x{disp_h}, {out_fps:.2f} FPS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
