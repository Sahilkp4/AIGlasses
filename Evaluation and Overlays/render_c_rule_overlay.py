"""Overlay videos of the Point C rule (nav_planners.choose_c), in the presentation style (guide line only).

Replays the cached pipeline outputs of eval_nav_planners.py (every frame processed in order, Point B carried), so
the only difference between the videos is the planner: the masks and confirmed obstacles are the same frames the
full default pipeline produced. Frames are drawn at 1920x1080 from the source (dataset_flip images, or the video).

For each source it writes two overlays, each in its own folder under runs/presentation/<source>/:
  dp_<rule>/                   the chosen rule (--rule, default the current NAV_C_RULE with its settings)
  dp_weighted_vs_<rule>/       side by side: the rule before Dec 6 ("weighted", 1 row) | the chosen rule, labelled top right

  /usr/bin/python3 "Evaluation and Overlays/render_c_rule_overlay.py" --flip 1 100
  /usr/bin/python3 "Evaluation and Overlays/render_c_rule_overlay.py" --walkingtours
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))
import argparse
import json
import os

import cv2
import numpy as np

import eval_nav_planners as ev  # changes to the repo root
import nav_planners as npl
import navigation as nv
import presentation_overlay as po

DISP_W, DISP_H = 1920, 1080
OUT = "runs/presentation"
RULES = {"old": ("weighted", 1), "new": (npl.C_RULE, npl.FRONTIER_ROWS)}
NAMES = {"weighted": "weighted, 1 row", "b_first": "closest to B, 3 rows", "straight": "straight first",
         "smooth": "smooth"}


def plan_all(c, rule, frontier_rows, last=None):
    saved = npl.C_RULE, npl.FRONTIER_ROWS
    npl.C_RULE, npl.FRONTIER_ROWS = rule, frontier_rows
    try:
        b, navs = None, []
        dt = 1.0 / c.get("fps", 2.0)
        for k in range(min(last or len(c["status"]), len(c["status"]))):
            n = ev.run("dp", ev.result_of(c, k), "right", b, dt)
            b = nv.carry(n)
            navs.append({key: n.get(key) for key in ("path", "destination", "status", "steer", "mode")})
            if n["status"] in po.NO_ROUTE:  # overlay only: the red sidestep marker
                navs[-1]["recovery"] = npl.recovery_marker(n["safe"])
        return navs
    finally:
        npl.C_RULE, npl.FRONTIER_ROWS = saved


def label(img, text):
    """Small label in the top-right corner (the comparison videos' logo position)."""
    f, s, th = cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
    (w, h), base = cv2.getTextSize(text, f, s, th)
    x, y = img.shape[1] - w - 36, 30
    over = img.copy()
    cv2.rectangle(over, (x - 16, y - 8), (x + w + 16, y + h + base + 8), (30, 30, 30), -1)
    cv2.addWeighted(over, 0.7, img, 0.3, 0, img)
    cv2.putText(img, text, (x, y + h), f, s, (255, 255, 255), th, cv2.LINE_AA)


def render(frames, navs, out_dir, fps, info):
    """frames: iterable of (k, 1920x1080 BGR image). Writes route.mp4 (new rule) and side_by_side.mp4."""
    rule = RULES["new"][0]
    labels = {"old": "Before: " + NAMES["weighted"], "new": "After: " + NAMES.get(rule, rule)}
    d_new, d_cmp = f"{out_dir}/dp_{rule}", f"{out_dir}/dp_weighted_vs_{rule}"
    os.makedirs(d_new, exist_ok=True)
    os.makedirs(d_cmp, exist_ok=True)
    four = cv2.VideoWriter_fourcc(*"avc1")
    w_new = cv2.VideoWriter(f"{d_new}/overlay.mp4", four, fps, (DISP_W, DISP_H))
    w_cmp = cv2.VideoWriter(f"{d_cmp}/overlay.mp4", four, fps, (DISP_W, DISP_H // 2))
    scale = DISP_W / ev.W
    for k, img in frames:
        tiles = {}
        for r in ("old", "new"):
            t = po.draw_nav(img.copy(), navs[r][k], scale, ev.H, nv.CAMERA_HEIGHT_M)
            tiles[r] = t
        w_new.write(tiles["new"])
        half = [cv2.resize(tiles[r], (DISP_W // 2, DISP_H // 2), interpolation=cv2.INTER_AREA) for r in ("old", "new")]
        for t, r in zip(half, ("old", "new")):
            label(t, labels[r])
        w_cmp.write(cv2.hconcat(half))
    w_new.release()
    w_cmp.release()
    for d in (d_new, d_cmp):
        json.dump(info, open(f"{d}/info.json", "w"), indent=1)
    print(f"wrote {d_new}/overlay.mp4 and {d_cmp}/overlay.mp4")


def c_motion(navs):
    d = [n["destination"] for n in navs]
    jx = [abs(a[0] - b[0]) for a, b in zip(d, d[1:]) if a and b]
    st = [n["steer"] for n in navs if n["steer"]]
    return {"route_frames": sum(n["destination"] is not None for n in navs),
            "steer_straight_pct": round(100 * st.count("straight") / max(len(st), 1), 1),
            "steer_changes": sum(a != b for a, b in zip(st, st[1:])),
            "c_sideways_jump_mean_px": round(float(np.mean(jx)), 1) if jx else None,
            "c_jumps_over_100px": int(sum(v > 100 for v in jx))}


def flip(first, last):
    c = ev.load_cache()
    k0, k1 = first - c["first"], last - c["first"]
    navs = {r: plan_all(c, *RULES[r], last=k1 + 1)[k0:] for r in RULES}
    frames = ((k - k0, cv2.resize(cv2.imread(f"{ev.SRC}/{k + c['first']:06d}.jpg"), (DISP_W, DISP_H),
                                  interpolation=cv2.INTER_AREA)) for k in range(k0, k1 + 1))
    info = {"source": ev.SRC, "frames": [first, last], "fps": 2, "rules": RULES, "straight_clear_width_px": npl.STRAIGHT_CLEAR_WIDTH_PX, "straight_keep_factor": npl.STRAIGHT_KEEP_FACTOR,
            "c_motion": {r: c_motion(navs[r]) for r in RULES},
            "note": "cached pipeline outputs (eval_nav_planners --cache), every frame processed; planner only differs"}
    render(frames, navs, f"{OUT}/dataset_flip/frames_{first:04d}_{last:04d}", 2.0, info)
    print(json.dumps(info["c_motion"]))


def walkingtours(src="data/WalkingTours/Singapore_first10min.mp4"):
    cache = "runs/nav_planners/WalkingTours_0800_1000_10fps/inputs.npz"
    c = ev.load_cache(cache)
    navs = {r: plan_all(c, *RULES[r]) for r in RULES}
    n = len(c["status"])

    def frames():
        cap = cv2.VideoCapture(src)
        vfps = cap.get(cv2.CAP_PROP_FPS)
        idx = [int(round(c["time"](k) * vfps)) for k in range(n)]
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx[0])
        pos, img = idx[0], None
        for k, want in enumerate(idx):
            while pos <= want:
                ok, img = cap.read()
                pos += 1
                if not ok:
                    return
            yield k, cv2.resize(img, (DISP_W, DISP_H), interpolation=cv2.INTER_AREA)
        cap.release()

    info = {"source": src, "window": ["8:00", "10:00"], "fps": c["fps"], "frames": n, "rules": RULES, "straight_clear_width_px": npl.STRAIGHT_CLEAR_WIDTH_PX, "straight_keep_factor": npl.STRAIGHT_KEEP_FACTOR,
            "c_motion": {r: c_motion(navs[r]) for r in RULES},
            "note": "cached pipeline outputs (eval_nav_planners --cache --source), every frame processed; planner only differs"}
    render(frames(), navs, f"{OUT}/WalkingTours/0800_1000_10fps", c["fps"], info)
    print(json.dumps(info["c_motion"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--flip", nargs=2, type=int, metavar=("FIRST", "LAST"), help="dataset_flip frames (1-600)")
    ap.add_argument("--walkingtours", action="store_true", help="WalkingTours Singapore 8:00-10:00 at 10 FPS")
    a = ap.parse_args()
    if a.flip:
        flip(*a.flip)
    if a.walkingtours:
        walkingtours()
