"""Per-frame cost of the full model and the scene features that explain it (dataset_flip walk A, frames 1-600).

Runs the default pipeline (SegFormer, YOLOE + memory, Sobel, colour, tracking, navigation) on every frame, offline (no
live clock, no dropped frames), and writes one CSV row per frame: every stage time, the labelled road and sidewalk
share, focus-area size, YOLOE instances and added pixels, flagged share, tracks, confirmed obstacles, and whether
navigation dropped the side-of-street flag. Used for Test Results/Speed and Memory Size Test Summary.md.
This is the scene-feature study; for timing alone, simulate_sidewalk.py --back-to-back gives the same compute-bound
run with the full live_replay metrics (latency percentiles, stage CPU vs wall, memory, hardware profile).

  python3 "Evaluation and Overlays/eval_frame_cost.py" runs/frame_cost/per_frame_cost.csv
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import sys, os, json, csv
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))  # repo root: data/ and runs/ paths
import cv2, numpy as np
import sidewalk_system as ss, yoloe_memory, navigation
from sobel_texture import SobelTexture
from color_difference import ColorDifference
from feature_tracking import FeatureTracker
from yoloe_expand import YoloeExpand

def label_frac(path, W=960, H=540):
    d = json.load(open(path)); sx = W / d.get("imageWidth", 3840); sy = H / d.get("imageHeight", 2160)
    m = {k: np.zeros((H, W), np.uint8) for k in ("road", "sidewalk")}
    for s in d["shapes"]:
        k = s["label"].split("_")[0]
        if k in m:
            p = np.round(np.array(s["points"], float) * [sx, sy]).astype(np.int32)
            cv2.fillPoly(m[k], [p], 1)
    return {k: float(v.mean()) for k, v in m.items()}

import bench_env
bench_env.setup(allow_unplugged="--allow-unplugged" in sys.argv)  # fixed machine settings (back to back: no idle)
sys.argv = [a for a in sys.argv if a != "--allow-unplugged"]
nav = ss.SidewalkNavigator(None, SobelTexture(), ColorDifference(), FeatureTracker(), side="right",
                           yoloe=YoloeExpand(memory=yoloe_memory.EmbeddingMemory()))
rows = []
for i, frame in navigation.frames_from("data/dataset_flip", 1, 600):
    frame = ss.camera_frame(frame)
    r = nav.process(frame, i)
    n = r["navigation"]; t = r["timing_ms"]
    lf = label_frac(f"data/dataset_flip/{i+1:06d}.json")
    rows.append({"frame": i + 1, "latency_ms": r["latency_ms"], **t,
                 "road_label_frac": round(lf["road"], 3), "sidewalk_label_frac": round(lf["sidewalk"], 3),
                 "segformer_focus_frac": round(float(r["segformer_focus"].mean()), 3),
                 "focus_frac": round(float(r["focus"].mean()), 3),
                 "yoloe_instances": len(r["yoloe_conf"]), "yoloe_added_frac": round(float((r["focus"] & ~r["segformer_focus"]).mean()), 3),
                 "memory_entries": len(r.get("yoloe_bank", [])),
                 "flagged_frac": round(float(r["tracked_anomaly"].mean()), 4),
                 "tracks": len(r["tracks"]), "confirmed": sum(t_["state"] == "guaranteed" for t_ in r["tracks"]),
                 "flag_overridden": n["flag_overridden"], "nav_status": n["status"], "obstacles_on_route": len(n["sides"])})
    if (i + 1) % 100 == 0: print(i + 1, flush=True)
with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
