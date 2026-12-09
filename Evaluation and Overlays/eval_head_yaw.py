"""Head-turn (yaw) study: can the image measure head turns well enough to keep the "smooth" planner's remembered route
fixed to the ground? Image method: 960-px frame -> grey -> x1/4 (240 wide) -> strip above the horizon -> Hann window
-> cv2.phaseCorrelate between consecutive sampled frames; dx x4 -> 960-px shift -> yaw = atan(dx / f960). Compared
with the HoloLens head pose (rgb_frames.jsonl has poses only for 0:21.6-1:00.5 and 600-609 s; this uses the first
window), at the video rate (20 FPS), 10 FPS and 2 FPS, 1 strip or the median of 3; then a time-offset check and the
error by turn size. Study only: nothing in the planner uses it.
Results: Test Results/Head Turn Tracking Study Summary.md.

  /usr/bin/python3 "Evaluation and Overlays/eval_head_yaw.py" cols   # pose matrix read by columns (rows: by rows)
"""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))  # repo root: data/ paths
import json, sys, time
import cv2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "AI Glasses Model"))
import navigation as nv

SRC = "data/MicrosoftHolo2/rgb.mp4"
recs = [json.loads(l) for l in open("data/MicrosoftHolo2/rgb_frames.jsonl")]
t0 = recs[0]["ts_mono_ns"]
rt = np.array([(r["ts_mono_ns"] - t0) / 1e9 for r in recs])
has = np.array([any(abs(v) > 0 for v in r["pose"]) for r in recs])
F960 = recs[0]["pv_focal_length"][0] * 960 / recs[0]["pv_resolution"][0]


CONV = sys.argv[1] if len(sys.argv) > 1 else "rows"


def heading(pose):
    M = np.array(pose).reshape(4, 4)  # translation in the last row
    fwd = -M[2, :3] if CONV == "rows" else -M[:3, 2]  # camera looks down its -z axis
    return np.arctan2(fwd[0], fwd[2])


cap = cv2.VideoCapture(SRC)
vfps = cap.get(cv2.CAP_PROP_FPS)
k0, k1 = int(np.ceil(21.7 * vfps)), int(np.floor(60.4 * vfps))
cap.set(cv2.CAP_PROP_POS_FRAMES, k0)
frames, yaw_true = [], []
for k in range(k0, k1 + 1):
    ok, img = cap.read()
    if not ok:
        break
    t = k / vfps
    i = int(np.argmin(np.abs(rt - t)))
    if not has[i] or abs(rt[i] - t) > 0.03:
        frames.append(None); yaw_true.append(np.nan); continue
    frames.append(cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA))
    yaw_true.append(heading(recs[i]["pose"]))
yaw_true = np.array(yaw_true)
print(CONV, f"{len(frames)} video frames at {vfps:g} FPS, {np.isfinite(yaw_true).sum()} with a pose; f960 = {F960:.0f} px")

HZ = int(nv.horizon_row(540) / 4)


def strip(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (240, 135), interpolation=cv2.INTER_AREA)[:HZ].astype(np.float32)


WIN = cv2.createHanningWindow((240, HZ), cv2.CV_32F)
WIN3 = cv2.createHanningWindow((80, HZ), cv2.CV_32F)


def measure(a, b, three=False):
    if not three:
        (dx, dy), r = cv2.phaseCorrelate(a, b, WIN)
        return dx * 4, r
    out = [cv2.phaseCorrelate(np.ascontiguousarray(a[:, s:s + 80]), np.ascontiguousarray(b[:, s:s + 80]), WIN3)
           for s in (0, 80, 160)]
    return float(np.median([o[0][0] for o in out])) * 4, float(np.median([o[1] for o in out]))


strips = [strip(f) if f is not None else None for f in frames]
ms = []
for step, label in ((1, f"{vfps:g} FPS"), (2, f"{vfps / 2:g} FPS"), (int(vfps / 2), "2 FPS")):
    for three in (False, True):
        dyaw, est, resp = [], [], []
        for k in range(0, len(frames) - step, step):
            a, b = strips[k], strips[k + step]
            if a is None or b is None:
                continue
            t = time.perf_counter()
            dx, r = measure(a, b, three)
            ms.append(1000 * (time.perf_counter() - t))
            dyaw.append((yaw_true[k + step] - yaw_true[k] + np.pi) % (2 * np.pi) - np.pi); est.append(np.arctan(dx / F960)); resp.append(r)
        dyaw, est, resp = np.degrees(dyaw), np.degrees(est), np.array(resp)
        sign = np.sign(np.corrcoef(dyaw, est)[0, 1])
        err = sign * est - dyaw
        line = {"rate": label, "strips": 3 if three else 1, "pairs": len(dyaw), "sign": int(sign),
                "true_turn_abs_mean_deg": round(float(np.abs(dyaw).mean()), 2),
                "true_turn_abs_p95_deg": round(float(np.percentile(np.abs(dyaw), 95)), 2),
                "corr": round(float(abs(np.corrcoef(dyaw, est)[0, 1])), 3),
                "err_abs_mean_deg": round(float(np.abs(err).mean()), 2),
                "err_abs_p95_deg": round(float(np.percentile(np.abs(err), 95)), 2),
                "err_px960_mean": round(float(np.abs(err).mean() * np.pi / 180 * F960), 1)}
        for thr in (0.05, 0.1, 0.2):
            m = resp >= thr
            line[f"conf{thr}_share"] = round(float(m.mean()), 2)
            line[f"conf{thr}_err_mean"] = round(float(np.abs(err[m]).mean()), 2) if m.any() else None
        # drift: cumulative estimated vs true heading over the whole window
        line["drift_deg_total"] = round(float(np.cumsum(sign * est)[-1] - np.cumsum(dyaw)[-1]), 1)
        print(json.dumps(line), flush=True)
print(json.dumps({"ms_per_measure_mean": round(float(np.mean(ms)), 3), "p95": round(float(np.percentile(ms, 95)), 3)}))

# ---- time-offset check: correlation of image yaw (per consecutive frame pair) with pose yaw shifted by lag frames
est = np.full(len(frames), np.nan)
for k in range(len(frames) - 1):
    if strips[k] is not None and strips[k + 1] is not None:
        est[k] = np.degrees(np.arctan(measure(strips[k], strips[k + 1])[0] / F960))
cap = cv2.VideoCapture(SRC)
def true_pairs(lag_s):
    out = np.full(len(frames), np.nan)
    for k in range(len(frames) - 1):
        ta, tb = (k0 + k) / vfps + lag_s, (k0 + k + 1) / vfps + lag_s
        ia, ib = int(np.argmin(np.abs(rt - ta))), int(np.argmin(np.abs(rt - tb)))
        if has[ia] and has[ib] and ia != ib:
            out[k] = np.degrees((heading(recs[ib]["pose"]) - heading(recs[ia]["pose"]) + np.pi) % (2 * np.pi) - np.pi)
    return out
best = []
for lag in np.arange(-1.0, 1.01, 0.05):
    tp = true_pairs(lag)
    m = np.isfinite(tp) & np.isfinite(est)
    if m.sum() > 50:
        best.append((abs(np.corrcoef(tp[m], est[m])[0, 1]), round(float(lag), 2), int(m.sum())))
best.sort(reverse=True)
print("best |corr| by time offset (s):", best[:5], " at 0 s:", [b for b in best if b[1] == 0.0])
tp = true_pairs(-0.05)
m = np.isfinite(tp) & np.isfinite(est)
sg = np.sign(np.corrcoef(tp[m], est[m])[0, 1])
for lo in (0, 1, 2, 4):
    mm = m & (np.abs(tp) >= lo)
    e = sg * est[mm] - tp[mm]
    print(f"pairs with |true turn| >= {lo} deg: {mm.sum()}, corr {abs(np.corrcoef(tp[mm], est[mm])[0, 1]):.2f}, "
          f"err mean {np.abs(e).mean():.2f} deg, median {np.median(np.abs(e)):.2f}, relative {np.median(np.abs(e) / np.maximum(np.abs(tp[mm]), 0.1)):.2f}")
idx = [k for k in range(len(frames)) if frames[k] is not None]
cv2.imwrite("runs/head_yaw_scene.jpg",
            cv2.hconcat([cv2.resize(frames[idx[j]], (480, 270)) for j in (0, len(idx) // 3, 2 * len(idx) // 3)]))
