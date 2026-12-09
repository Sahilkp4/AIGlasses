"""Compares the route planners (navigation.py "astar" and nav_planners.py) on identical inputs.

  --synthetic  six hand-made scenes with a known right answer (centring, side switch, clearer side, narrow gap,
               dead end, following B), for every planner
  --cache      runs the full default pipeline once on dataset_flip walk A (frames 1-600) and saves what navigation
               reads (focus, walkable, sidewalk, confirmed tracks) and the labelled sidewalk to runs/nav_planners/
  (default)    runs every planner over the cached frames in order, carrying Point B, and writes
               runs/nav_planners/summary.json and per_frame.csv: speed, routes, clearance, labelled-ground safety,
               progress, stability and side
  --feasibility  distance-transform feasibility against row-banded binary erosion (speed and agreement)
  --render F [F ...]  side-by-side overlays (astar | dp) of the given frames to runs/nav_planners/overlays/
  --video      side-by-side overlay video (astar | dp by default) over the cached frames, at dataset_flip's 2 FPS
  --source V --start m:ss --end m:ss [--fps 10]  with --cache / --video: a video window instead of walk A (cached in
               runs/nav_planners/<folder>_<start>_<end>_<fps>fps/ with the frames; no labels, so no safety scoring)

  /usr/bin/python3 "Evaluation and Overlays/eval_nav_planners.py" --synthetic
  /usr/bin/python3 "Evaluation and Overlays/eval_nav_planners.py" --cache
  /usr/bin/python3 "Evaluation and Overlays/eval_nav_planners.py" --planners astar dp jps greedy beam medial
Results: Test Results/Navigation Planner Test Summary.md.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))
import argparse
import csv
import json
import os
import sys
import time

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))  # repo root: data/ and runs/ paths
import cv2
import numpy as np

import bench_env
import navigation as nv
import nav_planners as npl

OUT = "runs/nav_planners"
CACHE = f"{OUT}/inputs.npz"
SRC = "data/dataset_flip"
H, W = 540, 960
ALL = ("astar",) + npl.PLANNERS


def run(planner, result, side="right", b=None, dt=None):
    """One navigate() call; b is the last frame's nv.carry() (Point B or the "smooth" state), dt seconds since it."""
    return nv.navigate(result, side, nv.CAMERA_HEIGHT_M, b, planner, dt)


# ---------------------------------------------------------------------------------------------------------------------
# synthetic scenes
# ---------------------------------------------------------------------------------------------------------------------
def _scene(x0=80, x1=880, boxes=(), carve=()):
    """Focus area: x0..x1 below the horizon, minus carve rectangles (x, y, w, h); boxes become confirmed tracks."""
    focus = np.zeros((H, W), bool)
    focus[int(nv.horizon_row(H)) + 1:, x0:x1] = True
    for x, y, w, h in carve:
        focus[y:y + h, x:x + w] = False
    tracks = [{"id": k, "box": list(b), "state": "guaranteed"} for k, b in enumerate(boxes)]
    return {"focus": focus, "walkable": focus.copy(), "sidewalk": focus.copy(), "tracks": tracks}


def _route_x(nav, y0, y1):
    """Route centre x on rows y0..y1 (from the simplified path, interpolated)."""
    p = np.array(nav["path"], float)
    if len(p) < 2:
        return np.array([])
    ys = np.arange(y0, y1 + 1)
    order = np.argsort(p[:, 1])
    return np.interp(ys, p[order, 1], p[order, 0])


def synthetic():
    cases = []
    # 1. a gap between two confirmed obstacles, off the frame centre: the route should run down its middle
    # ("smooth" rule: the margin penalty stops at NAV_SMOOTH_CLEAR_CAP_WIDTHS and trades against direction, so the route
    # has to keep 85% of that clearance on both sides, or the gap's middle when the gap is narrower)
    def centred(n, lo=560, hi=720, y0=360, y1=440):
        if n["status"] != "ok" or not (xs := _route_x(n, y0, y1)).size:
            return False
        if npl.C_RULE != "smooth":
            return np.abs(xs - (lo + hi) / 2).max() <= 12
        ys = np.linspace(y0, y1, xs.size)
        need = np.minimum(0.85 * npl.SMOOTH_CLEAR_CAP * nv.width_px(ys, H), (hi - lo) / 2 - 4)
        return bool(((xs - lo >= need) & (hi - xs >= need)).all())
    cases.append(("centred in a gap", _scene(boxes=[(80, 350, 480, 100), (720, 350, 160, 100)]), "right", None,
                  centred))
    # 2. the preferred (right) half is blocked ahead: C switches to the left half
    cases.append(("preferred side blocked", _scene(carve=[(480, 264, 480, 160)]), "right", None,
                  lambda n: n["status"] == "ok" and n["chosen_half"] == "left"))
    # 3. obstacle in the middle, preference LEFT, left gap tight: passes on the clearer (right) side
    cases.append(("clearer side wins over preference", _scene(300, 900, boxes=[(400, 330, 160, 110)]), "left", None,
                  lambda n: n["status"] == "ok" and (xs := _route_x(n, 340, 430)).size and xs.mean() > 560))
    # 4. a wall with a gap narrower than the footprint: no route through it, C stays below the wall
    cases.append(("narrow gap blocks", _scene(carve=[(80, 380, 380, 20), (420, 380, 460, 20)]), "right", None,
                  lambda n: n["destination"] is None or n["destination"][1] > 400))
    # 5. dead end: the only sidewalk is a patch the wearer cannot reach
    cases.append(("dead end", _scene(80, 300, carve=[(80, 264, 220, 100)]), "right", None,
                  lambda n: n["status"] in ("no_path", "no_destination")))
    # 6. straight ahead blocked, B on the far left: the detour follows B (left of the obstacle)
    cases.append(("detour follows B", _scene(0, 960, boxes=[(400, 330, 160, 110)]), "right", (100, 267),
                  lambda n: n["destination"] is not None and n["destination"][0] < W / 2))
    # 7. open sidewalk, first frame (no history): the route goes straight ahead
    #    ("straight" rule: also with B on the far left; the "smooth" rule eases back instead, see sequence 2)
    cases.append(("open ground: straight", _scene(0, 960), "right", None if npl.C_RULE == "smooth" else (100, 267),
                  lambda n: n.get("steer") == "straight" and n["destination"] is not None
                  and abs(n["destination"][0] - W // 2) <= nv.CELL))
    rows = []
    for name, res, side, b, check in cases:
        line = {"case": name}
        for p in ALL:
            n = run(p, res, side, b)
            ok = bool(check(n))
            line[p] = "PASS" if ok else f"FAIL ({n['status']}, C={n['destination']})"
        rows.append(line)
        print(json.dumps(line))
    for name, frames, b0, check in sequences():
        line = {"case": name}
        for p in ALL:
            b, navs = b0, []
            for res in frames:
                n = run(p, res, "right", b, SEQ_DT)
                navs.append(n)
                b = nv.carry(n)
            ok, why = check(navs)
            line[p] = "PASS" if ok else f"FAIL ({why})"
        rows.append(line)
        print(json.dumps(line))
    for name, res, kind in recovery_scenes():
        n = run("dp", res, "right", None)
        m = npl.recovery_marker(n["safe"]) if n["status"] in ("no_path", "no_destination") else "routed"
        if kind is None:
            ok = m is None
        else:
            end = np.round(m["path"][-1]).astype(int) if isinstance(m, dict) else None
            ok = isinstance(m, dict) and m["kind"] == kind and bool(n["safe"][end[1], end[0]])
        line = {"case": name, "marker": "PASS" if ok else f"FAIL ({n['status']}, {m if not isinstance(m, dict) else m['kind']})"}
        rows.append(line)
        print(json.dumps(line))
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(f"{OUT}/synthetic.json", "w"), indent=1)


def recovery_scenes():
    """No-route scenes for the red overlay marker (nav_planners.recovery_marker): (name, result, expected kind; None
    = no marker). The check: the frame has no route, the marker is of that kind and ends on a safe pixel."""
    return [
        # the wearer's column is blocked to the horizon; open sidewalk either side: step sideways, then a real route
        ("marker: sidestep", _scene(0, 960, carve=[(330, 264, 300, 276)]), "sidestep"),
        # a wall across the whole bottom band; open sidewalk beyond it: up to the nearest feasible node
        ("marker: island", _scene(0, 960, carve=[(0, 400, 960, 140)]), "island"),
        # only a strip too narrow for the padded body: up to where the body itself fits
        ("marker: narrow", _scene(440, 520, carve=[(440, 264, 80, 206)]), "narrow"),
        # nothing safe in view: no marker
        ("marker: nothing safe", _scene(0, 0), None),
    ]


SEQ_DT = 0.1  # sequences: a 10 FPS camera


def _lat_steps(navs):
    lats = [n.get("lateral_m") for n in navs]
    return [abs(a - b) for a, b in zip(lats, lats[1:]) if a is not None and b is not None]


def sequences():
    """Multi-frame scenes, state carried with nv.carry() at SEQ_DT: (name, results, first prev, check(navs) -> (ok,
    reason))."""
    rate_step = getattr(npl, "MAX_LATERAL_RATE", 1.0) * SEQ_DT + 1e-3
    seqs = []

    # 1. a tight gap approaching (the left obstacle ~5 cm from the body on the straight line), 6 frames: every frame
    #    routed safely through the gap with margin on both sides, and the cue never jumps
    # (up to the obstacles' bottom at row 510: below that the planner cannot shift the wearer's own first row)
    frames = [_scene(0, 960, boxes=[(0, y0, 446, 60), (640, y0, 320, 60)]) for y0 in range(330, 480, 30)]

    def gap_ok(navs):
        for k, n in enumerate(navs):
            if n["status"] != "ok":
                return False, f"frame {k} {n['status']}"
            y0 = 330 + 30 * k
            xs = _route_x(n, y0 + 4, min(y0 + 56, int(n["destination"][1]) - 1) if n["destination"][1] > y0 else y0)
            if n["destination"][1] < y0 + 56 and xs.size:
                ys = np.linspace(y0 + 4, y0 + 56, xs.size)
                need = np.minimum(0.85 * npl.SMOOTH_CLEAR_CAP * nv.width_px(ys, H), (640 - 446) / 2 - 4)
                if not ((xs - 446 >= need) & (640 - xs >= need)).all():
                    return False, f"frame {k} margin {float(np.min(np.minimum(xs - 446, 640 - xs) - need)):.0f}px"
        steps = _lat_steps(navs)
        if steps and max(steps) > 0.15:
            return False, f"cue step {max(steps):.2f} m"
        return True, ""
    seqs.append(("seq: approaching tight gap", frames, None, gap_ok))

    # 2. open ground after a detour to the left (last route heading far left): eases back to straight, no jumps
    prev = {"dest": [200.0, 275.0], "route": [[480.0, 539.0], [200.0, 275.0]], "lateral_m": None, "steer": "left"}

    def back_ok(navs):
        lats = [n.get("lateral_m") for n in navs]
        if any(v is None for v in lats):
            return False, "no route"
        if any(b_ > a + 0.01 for a, b_ in zip(np.abs(lats), np.abs(lats[1:]))):
            return False, "offset grew"
        if max(_lat_steps(navs)) > rate_step:
            return False, f"step {max(_lat_steps(navs)):.3f} m"
        if abs(lats[-1]) >= 0.1 or navs[-1]["steer"] != "straight":
            return False, f"ends at {lats[-1]:.2f} m {navs[-1]['steer']}"
        return True, ""
    seqs.append(("seq: return to straight", [_scene(0, 960)] * 40, prev, back_ok))

    # 3. walking straight on open ground, then an obstacle appears on the route: avoided in that same frame
    blocked = _scene(0, 960, boxes=[(430, 400, 100, 80)])

    def sudden_ok(navs):
        n = navs[-1]
        if n["status"] != "ok" or n.get("path_hard_px", 1):
            return False, f"{n['status']}, through obstacle {n.get('path_hard_px')} px"
        return True, ""
    seqs.append(("seq: sudden obstacle", [_scene(0, 960)] * 5 + [blocked], None, sudden_ok))
    return seqs


# ---------------------------------------------------------------------------------------------------------------------
# cache of walk A inputs
# ---------------------------------------------------------------------------------------------------------------------
def build_cache(first=1, last=600):
    import sidewalk_system as ss
    import yoloe_memory
    from color_difference import ColorDifference
    from eval_sidewalk import gt_mask
    from feature_tracking import FeatureTracker
    from sobel_texture import SobelTexture
    from yoloe_expand import YoloeExpand

    nav = ss.SidewalkNavigator(None, SobelTexture(), ColorDifference(), FeatureTracker(), side="right",
                               yoloe=YoloeExpand(memory=yoloe_memory.EmbeddingMemory()), nav_planner="astar")
    focus, walkable, sidewalk, gts, tracks, status = [], [], [], [], [], []
    for i, frame in nv.frames_from(SRC, first, last):
        r = nav.process(ss.camera_frame(frame), i)
        focus.append(np.packbits(r["focus"]))
        walkable.append(np.packbits(r["walkable"]))
        sidewalk.append(np.packbits(r["sidewalk"]))
        gts.append(np.packbits(gt_mask(f"{SRC}/{i + 1:06d}.json")))
        tracks.append([{"id": t["id"], "box": [int(v) for v in t["box"]], "state": t["state"]}
                       for t in r.get("tracks", []) if t["state"] == "guaranteed"])
        status.append(r["navigation"]["status"])
        if i % 100 == 0:
            print(f"frame {i + 1}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(CACHE, focus=np.stack(focus), walkable=np.stack(walkable), sidewalk=np.stack(sidewalk),
                        gt=np.stack(gts), tracks=np.array(json.dumps(tracks)), status=np.array(status),
                        first=first)
    print(f"saved {CACHE}: {len(status)} frames; pipeline status counts "
          f"{ {s: status.count(s) for s in set(status)} }")


def video_cache_dir(source, start, end, fps):
    name = os.path.basename(os.path.dirname(os.path.abspath(source))) or "video"
    tag = lambda t: f"{int(t // 60):02d}{int(t % 60):02d}"
    return f"{OUT}/{name}_{tag(start)}_{tag(end)}_{fps:g}fps"


def build_video_cache(source, start, end, fps=10.0):
    """The full default pipeline over a video window (start, end in seconds) sampled at fps, every frame processed in
    order (the tracker gets each frame's slot, its motion defaults scaled to fps as in simulate_sidewalk.py). Saves
    the navigation inputs and the frames (as the navigator saw them) to video_cache_dir(). No labels."""
    import live_replay
    import sidewalk_system as ss
    import simulate_sidewalk as sim
    import yoloe_memory
    from color_difference import ColorDifference
    from feature_tracking import DEFAULT_BAND_PX, FeatureTracker
    from sobel_texture import SobelTexture
    from yoloe_expand import YoloeExpand

    cap = cv2.VideoCapture(source)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    step = live_replay.frame_step(fps, vfps, "the video")
    frames, slots, n_slots, cam_fps, t0, repeats = sim.load_video(source, start, end, step)
    d = video_cache_dir(source, start, end, cam_fps)
    os.makedirs(f"{d}/frames", exist_ok=True)
    tracker = FeatureTracker(default_forward=live_replay.scaled_forward_px(DEFAULT_BAND_PX, cam_fps))
    nav = ss.SidewalkNavigator(None, SobelTexture(), ColorDifference(), tracker, side="right",
                               yoloe=YoloeExpand(memory=yoloe_memory.EmbeddingMemory()), nav_planner="astar")
    focus, walkable, sidewalk, tracks, status = [], [], [], [], []
    for k, (frame, slot) in enumerate(zip(frames, slots)):
        r = nav.process(frame, int(slot))
        cv2.imwrite(f"{d}/frames/{k + 1:06d}.jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        focus.append(np.packbits(r["focus"]))
        walkable.append(np.packbits(r["walkable"]))
        sidewalk.append(np.packbits(r["sidewalk"]))
        tracks.append([{"id": t["id"], "box": [int(v) for v in t["box"]], "state": t["state"]}
                       for t in r.get("tracks", []) if t["state"] == "guaranteed"])
        status.append(r["navigation"]["status"])
        if k % 200 == 0:
            print(f"frame {k + 1}/{len(frames)}", flush=True)
    np.savez_compressed(f"{d}/inputs.npz", focus=np.stack(focus), walkable=np.stack(walkable),
                        sidewalk=np.stack(sidewalk), tracks=np.array(json.dumps(tracks)), status=np.array(status),
                        first=1, slots=np.asarray(slots), t0=float(t0), fps=float(cam_fps))
    print(f"saved {d}: {len(status)} frames at {cam_fps:g} FPS from {start:g}s ({repeats} encoder repeats left out); "
          f"pipeline status counts { {s: status.count(s) for s in set(status)} }")


def load_cache(path=CACHE):
    z = np.load(path)
    unpack = lambda a: np.unpackbits(a, axis=1)[:, :H * W].reshape(-1, H, W).astype(bool)
    c = {"focus": unpack(z["focus"]), "walkable": unpack(z["walkable"]), "sidewalk": unpack(z["sidewalk"]),
         "gt": unpack(z["gt"]) if "gt" in z else None,
         "tracks": [[dict(t, box=[int(round(v)) for v in t["box"]]) for t in fr] for fr in json.loads(str(z["tracks"]))],
         "status": list(z["status"]), "first": int(z["first"])}
    if "slots" in z:  # a video window: frames saved next to the cache, video time per frame
        d = os.path.dirname(path)
        c.update({"frame_path": lambda fr: f"{d}/frames/{fr:06d}.jpg", "fps": float(z["fps"]),
                  "time": lambda k: float(z["t0"]) + float(z["slots"][k]) / float(z["fps"])})
    return c


def result_of(c, k):
    return {"focus": c["focus"][k], "walkable": c["walkable"][k], "sidewalk": c["sidewalk"][k], "tracks": c["tracks"][k]}


# ---------------------------------------------------------------------------------------------------------------------
# walk A comparison
# ---------------------------------------------------------------------------------------------------------------------
def frame_metrics(n, safe, gt):
    """Planner-independent measures of one route: clearance along its centre line (sideways distance to unsafe ground
    in user widths, the wearer's own bottom band left out) and footprint pixels on unlabelled ground (not labelled sidewalk, or an occluder)."""
    m = {"status": n["status"], "nav_ms": n["nav_ms"], "dest": n["destination"], "steer": n.get("steer"),
         "half": n["chosen_half"]}
    if n["destination"] is None:
        return m
    line = np.zeros((H, W), np.uint8)
    cv2.polylines(line, [np.array(n["path"], np.int32)], False, 1, 1)
    line[H - nv.CELL:] = 0
    ys, xs = np.nonzero(line)
    if ys.size:
        hd = npl.horizontal_distance(safe)
        cl = hd[ys, xs] / np.maximum(nv.width_px(ys, H), 1e-6)
        m["clear_min"], m["clear_mean"] = float(cl.min()), float(np.minimum(cl, 3.0).mean())
    sw = n["swept"].copy()
    sw[H - nv.CELL:] = False
    if gt is not None:  # a video cache has no labels
        m["gt_off_px"] = int((sw & ~gt).sum())
        m["gt_off_frac"] = float(m["gt_off_px"] / max(int(sw.sum()), 1))
    m["own_unsafe_px"] = int((sw & ~safe).sum())
    m["dest_row"] = nv.dest_row(n, H)
    return m


SMOOTH_WIDTHS_PX = (80, 60, 45, 30)  # ground rows for route-to-route change: where the user is this wide (~4.4-11.8 m)


def smooth_metrics(navs, height=H, cam_h=nv.CAMERA_HEIGHT_M):
    """How much the route and the cue move between consecutive frames with a route, and how much each route wiggles.
    route_change_m: |change of the route's lateral position| (metres) at the SMOOTH_WIDTHS_PX ground rows, both routes
    reaching that row; cue_step_m: |change of lateral_m|; zigzags: sign changes of the route's sideways direction."""
    hz = nv.horizon_row(height)
    rows = hz + np.asarray(SMOOTH_WIDTHS_PX, float) * cam_h / nv.USER_WIDTH_M

    def lat_at(n):
        if not n.get("path") or len(n["path"]) < 2:
            return None
        p = np.asarray(n["path"], float)
        order = np.argsort(p[:, 1])
        x = np.interp(rows, p[order, 1], p[order, 0])
        x[rows < p[:, 1].min()] = np.nan  # the route does not reach that far
        return (x - W / 2) * cam_h / (rows - hz)

    lats = [lat_at(n) for n in navs]
    change = [np.abs(a - b) for a, b in zip(lats, lats[1:]) if a is not None and b is not None]
    change = np.concatenate(change) if change else np.array([])
    change = change[np.isfinite(change)]
    cue = [n.get("lateral_m") for n in navs]
    steps = [abs(a - b) for a, b in zip(cue, cue[1:]) if a is not None and b is not None]
    zig = []
    for n in navs:
        if n.get("path") and len(n["path"]) >= 3:
            dx = np.diff(np.asarray(n["path"], float)[:, 0])
            s = np.sign(dx[np.abs(dx) > 0.5])
            zig.append(int((s[1:] != s[:-1]).sum()))
    st = [n.get("steer") for n in navs]
    pairs = [(a, b) for a, b in zip(st, st[1:]) if a and b]
    return {"route_change_m_mean": round(float(change.mean()), 3) if change.size else None,
            "route_change_m_p95": pct(change, 95), "cue_step_m_mean": round(float(np.mean(steps)), 3) if steps else None,
            "cue_step_m_p95": pct(steps, 95), "zigzags_per_route": round(float(np.mean(zig)), 2) if zig else None,
            "steer_changes": sum(a != b for a, b in pairs), "steer_flips": sum({a, b} == {"left", "right"} for a, b in pairs),
            "steer_straight_pct": round(100 * float(np.mean([s == "straight" for s in st if s])), 1) if any(st) else None}


def pct(a, q):
    return round(float(np.percentile(a, q)), 2) if len(a) else None


def evaluate(planners, side="right", render=(), bench=None, cache=CACHE):
    c = load_cache(cache)
    n_fr = len(c["status"])
    os.makedirs(OUT, exist_ok=True)
    summary, per_frame, renders = {}, {}, {}
    for p in planners:
        for k in range(5):  # warm-up (imports, first allocations), then a fresh session
            run(p, result_of(c, k), side)
        b, rows, navs, stages, marker_ms = None, [], [], [], []
        dt = 1.0 / c.get("fps", 2.0)  # dataset_flip is a 2 FPS camera; a video cache carries its rate
        for k in range(n_fr):
            res = result_of(c, k)
            n = run(p, res, side, b, dt)
            b = nv.carry(n)
            navs.append({key: n.get(key) for key in ("path", "lateral_m", "steer")})
            safe = n["safe"]
            rows.append(frame_metrics(n, safe, c["gt"][k] if c["gt"] is not None else None))
            if "nav_stages_ms" in n:
                stages.append(n["nav_stages_ms"])
            if n["status"] in ("no_path", "no_destination"):  # the overlay's red marker, timed apart (off the clock)
                t = time.perf_counter()
                npl.recovery_marker(safe)
                marker_ms.append(1000 * (time.perf_counter() - t))
            if k + c["first"] in render:
                renders.setdefault(k + c["first"], {})[p] = n
        per_frame[p] = rows
        ms = np.array([r["nav_ms"] for r in rows])
        routed = [r for r in rows if r["status"] in ("ok", "unsafe")]
        st = {s: sum(r["status"] == s for r in rows) for s in ("ok", "unsafe", "no_path", "no_destination")}
        dests = [r["dest"] for r in rows]
        jumps = [float(np.hypot(a[0] - b_[0], a[1] - b_[1])) for a, b_ in zip(dests, dests[1:]) if a and b_]
        steers = [r["steer"] for r in rows]
        flips = sum({a, b_} == {"left", "right"} for a, b_ in zip(steers, steers[1:]))
        cmin = [r["clear_min"] for r in routed if "clear_min" in r]
        summary[p] = {
            "nav_ms_mean": round(float(ms.mean()), 2), "nav_ms_p50": pct(ms, 50), "nav_ms_p95": pct(ms, 95),
            "nav_ms_max": round(float(ms.max()), 2),
            "status": st, "route_frames": len(routed),
            "clear_min_mean": round(float(np.mean(cmin)), 3) if cmin else None, "clear_min_p5": pct(cmin, 5),
            "clear_mean_mean": round(float(np.mean([r["clear_mean"] for r in routed if "clear_mean" in r])), 3),
            "route_frames_below_feasible": sum(v < npl.CLEAR_MIN - 0.05 for v in cmin),
            "gt_off_frames": sum(r.get("gt_off_px", 0) > 0 for r in routed) if c["gt"] is not None else None,
            "gt_off_frac_mean": round(float(np.mean([r["gt_off_frac"] for r in routed])), 4)
            if c["gt"] is not None else None,
            "own_unsafe_frames": sum(r.get("own_unsafe_px", 0) > 0 for r in routed),
            "dest_y_mean": round(float(np.mean([r["dest"][1] for r in routed])), 1),
            "dest_region": {f"R{k}": sum(r["dest_row"] == k for r in routed) for k in (1, 2)}
            | {"above_R2": sum((r["dest_row"] or 0) >= 3 for r in routed)},
            "dest_outside_centre_column": sum(not (W * 0.25 <= r["dest"][0] < W * 0.75) for r in routed),
            "preferred_half_pct": round(100 * float(np.mean([r["half"] == side for r in routed])), 1),
            "c_jump_px_mean": round(float(np.mean(jumps)), 1) if jumps else None, "c_jump_px_p95": pct(jumps, 95),
            "steer_flips": flips,
            "stages_ms_mean": {k: round(float(np.mean([d[k] for d in stages])), 3) for k in stages[0]} if stages else None,
            "stages_ms_p95": {k: pct([d[k] for d in stages], 95) for k in stages[0]} if stages else None,
            "marker_frames": len(marker_ms), "marker_ms_mean": round(float(np.mean(marker_ms)), 2) if marker_ms else None,
            "marker_ms_p95": pct(marker_ms, 95),
        } | {f"smooth_{k}": v for k, v in smooth_metrics(navs).items()}
        print(json.dumps({p: summary[p]}), flush=True)
    out = OUT if cache == CACHE else os.path.dirname(cache)  # a video cache keeps its results next to it
    json.dump(dict(summary, bench=bench), open(f"{out}/summary.json", "w"), indent=1)
    with open(f"{out}/per_frame.csv", "w", newline="") as f:
        keys = ["status", "nav_ms", "dest", "half", "steer", "clear_min", "clear_mean", "gt_off_px", "dest_row"]
        wr = csv.writer(f)
        wr.writerow(["frame", "planner"] + keys)
        for p, rows in per_frame.items():
            for k, r in enumerate(rows):
                wr.writerow([k + c["first"], p] + [r.get(x, "") for x in keys])
    if render:
        draw_overlays(renders, c)
    return summary


def draw_overlays(renders, c):
    d = f"{OUT}/overlays"
    os.makedirs(d, exist_ok=True)
    for fr, navs in sorted(renders.items()):
        img = cv2.resize(cv2.imread(f"{SRC}/{fr:06d}.jpg"), (W, H), interpolation=cv2.INTER_AREA)
        k = fr - c["first"]
        tiles = []
        for p, n in navs.items():
            t = img.copy()
            tint = t.copy()
            tint[c["focus"][k]] = (0, 200, 0)
            t = cv2.addWeighted(t, 0.65, tint, 0.35, 0)
            for tr in c["tracks"][k]:
                x, y, w, h = (int(round(v)) for v in tr["box"])
                cv2.rectangle(t, (x, y), (x + w, y + h), (0, 0, 255), 2)
            nv.draw_route(t, n)
            cv2.putText(t, f"{p}  frame {fr}  {n['nav_ms']:.1f} ms", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(t, f"{p}  frame {fr}  {n['nav_ms']:.1f} ms", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        cv2.imwrite(f"{d}/frame_{fr:04d}.jpg", cv2.hconcat(tiles))
    print(f"overlays in {d}")


PLANNER_NAMES = {"astar": "A* (current)", "dp": "DP (custom)", "jps": "JPS", "greedy": "greedy", "beam": "beam",
                 "medial": "medial axis"}
BAR_H = 50  # header bar above each tile


def draw_tile(img, focus, tracks, n, planner, fr):
    """One planner's view of a frame: focus area (green wash), confirmed obstacles (red boxes), the route band,
    line, Point C (circle) and Point B (cross), under a header bar with the planner, status and timing."""
    t = img.copy()
    tint = t.copy()
    tint[focus] = (0, 200, 0)
    t = cv2.addWeighted(t, 0.65, tint, 0.35, 0)
    for tr in tracks:
        x, y, w, h = (int(round(v)) for v in tr["box"])
        cv2.rectangle(t, (x, y), (x + w, y + h), (0, 0, 255), 2)
    nv.draw_route(t, n, text=False)
    bar = np.full((BAR_H, t.shape[1], 3), 30, np.uint8)
    steer = f"  steer {n['steer']} ({n['lateral_m']:+.2f} m)" if "steer" in n else ""
    color = (80, 220, 80) if n["status"] == "ok" else (60, 180, 255) if n["status"] == "unsafe" else (90, 90, 255)
    cv2.putText(bar, f"{PLANNER_NAMES.get(planner, planner)}   frame {fr}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, f"{n['status']}{steer}   nav {n['nav_ms']:.1f} ms", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                color, 1, cv2.LINE_AA)
    return np.vstack([bar, t])


def video(planners=("astar", "dp"), side="right", first=1, last=None, fps=2.0, out=None, cache=CACHE):
    """Side-by-side overlay video of the planners over the cached frames, in order (Point B carried per planner).
    A video-window cache plays at its own camera rate and labels each frame with its video time."""
    c = load_cache(cache)
    if "fps" in c:
        fps = c["fps"]
    n_fr = len(c["status"])
    last = min(last or n_fr, n_fr)
    out = out or f"{os.path.dirname(cache)}/compare_{'_vs_'.join(planners)}_{first}_{last}.mp4"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    writer = None
    b = {p: None for p in planners}
    dt = 1.0 / c.get("fps", 2.0)
    for p in planners:  # warm-up, as in the comparison
        for k in range(min(5, n_fr)):
            run(p, result_of(c, k), side)
    for k in range(n_fr):
        fr = k + c["first"]
        res = result_of(c, k)
        navs = {}
        for p in planners:
            navs[p] = run(p, res, side, b[p], dt)
            b[p] = nv.carry(navs[p])
            if navs[p]["status"] in ("no_path", "no_destination"):  # overlay only: the red sidestep marker
                navs[p]["recovery"] = npl.recovery_marker(navs[p]["safe"])
        if fr < first or fr > last:
            continue
        path = c["frame_path"](fr) if "frame_path" in c else f"{SRC}/{fr:06d}.jpg"
        img = cv2.resize(cv2.imread(path), (W, H), interpolation=cv2.INTER_AREA)
        label = f"{int(c['time'](k) // 60)}:{c['time'](k) % 60:05.2f}" if "time" in c else fr
        frame = cv2.hconcat([draw_tile(img, c["focus"][k], c["tracks"][k], navs[p], p, label) for p in planners])
        if writer is None:
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"avc1"), fps, (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    writer.release()
    print(f"video: {out} ({last - first + 1} frames at {fps:g} FPS)")


# ---------------------------------------------------------------------------------------------------------------------
# distance transform against binary erosion
# ---------------------------------------------------------------------------------------------------------------------
def erosion_feasible(safe, g, band_rows=4):
    """Feasible nodes by eroding the safe mask with a sideways line per band of grid rows (half-length: the band's
    largest clearance needed, so never less strict than the per-row distance), then the node's CELL rows."""
    feas = np.zeros_like(g.feas)
    for b0 in range(0, len(g.ys), band_rows):
        rows = slice(b0, min(b0 + band_rows, len(g.ys)))
        r = int(np.ceil(npl.CLEAR_MIN * g.widths[rows].max())) + 1
        y_lo = max(int(g.ys[rows].min()) - nv.CELL + 1, 0)
        y_hi = min(int(g.ys[rows].max()) + 1, g.H)
        part = cv2.copyMakeBorder(safe[y_lo:y_hi].astype(np.uint8), 0, 0, 1, 1, cv2.BORDER_CONSTANT, value=0)
        k = np.ones((1, 2 * r - 1), np.uint8)
        er = cv2.erode(part, k, borderType=cv2.BORDER_REPLICATE)[:, 1:-1].astype(bool)
        for i in range(rows.start, rows.stop):
            y = g.ys[i]
            band = er[max(y - nv.CELL + 1, 0) - y_lo:y + 1 - y_lo][:, g.xs]
            feas[i] = band.all(0)
    return feas


def feasibility(n=100):
    c = load_cache()
    t_edt, t_er, agree, total = [], [], 0, 0
    for k in range(min(n, len(c["status"]))):
        safe = c["focus"][k] & ~nv.box_mask((H, W), [t["box"] for t in c["tracks"][k]])
        t = time.perf_counter()
        g = npl.Grid(safe)
        t_edt.append(1000 * (time.perf_counter() - t))
        t = time.perf_counter()
        fe = erosion_feasible(safe, g)
        t_er.append(1000 * (time.perf_counter() - t))
        agree += int((fe == g.feas).sum())
        total += fe.size
    out = {"frames": len(t_edt), "grid_ms_mean": round(float(np.mean(t_edt)), 2),
           "erosion_ms_mean": round(float(np.mean(t_er)), 2), "node_agreement_pct": round(100 * agree / total, 2)}
    print(json.dumps(out))
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/feasibility.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--feasibility", action="store_true")
    ap.add_argument("--planners", nargs="+", default=list(ALL), choices=ALL)
    ap.add_argument("--side", choices=("left", "right"), default="right")
    ap.add_argument("--render", nargs="*", type=int, default=[], help="frame numbers (1-based) to draw")
    ap.add_argument("--video", action="store_true",
                    help="side-by-side overlay video of --planners (default astar dp) over the cached frames")
    ap.add_argument("--first", type=int, default=1, help="--video: first frame (1-based)")
    ap.add_argument("--last", type=int, default=0, help="--video: last frame (0: all)")
    ap.add_argument("--video-fps", type=float, default=2.0, help="--video: frame rate (2 = dataset_flip's camera)")
    ap.add_argument("--source", help="--cache / --video: a video file instead of dataset_flip walk A")
    ap.add_argument("--start", default="0", help="--source: window start (seconds or m:ss)")
    ap.add_argument("--end", help="--source: window end (seconds or m:ss)")
    ap.add_argument("--fps", type=float, default=10.0, help="--source: camera rate the video is sampled at")
    bench_env.add_bench_args(ap)
    args = ap.parse_args()
    sec = lambda t: sum(float(p) * 60 ** i for i, p in enumerate(reversed(str(t).split(":"))))
    cache = CACHE
    if args.source:
        if args.end is None:
            ap.error("--source needs --end")
        cap = cv2.VideoCapture(args.source)
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        cam_fps = vfps / max(int(round(vfps / args.fps)), 1)
        cache = f"{video_cache_dir(args.source, sec(args.start), sec(args.end), cam_fps)}/inputs.npz"
    if args.video:
        planners = args.planners if args.planners != list(ALL) else ["astar", "dp"]
        video(planners, args.side, args.first, args.last or None, args.video_fps, cache=cache)
    elif args.synthetic:
        synthetic()
    elif args.cache and args.source:
        build_video_cache(args.source, sec(args.start), sec(args.end), args.fps)
    elif args.cache:
        build_cache()
    elif args.feasibility:
        bench_env.setup(args)
        feasibility()
    else:
        bench = bench_env.setup(args)  # fixed machine settings for the timings
        evaluate(args.planners, args.side, set(args.render), bench, cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
