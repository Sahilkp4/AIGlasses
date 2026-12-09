"""Side-by-side overlay of several simulate_sidewalk.py runs: their overlay videos (--video) tiled in a grid, frame for
frame, each under a label bar with the run's live numbers (latency, how often YOLOE ran, routes, steering).

  python3 "Evaluation and Overlays/tile_overlays.py" runs/yoloe_needed/live/off runs/yoloe_needed/live/crop \\
      --labels "YOLOE always" "Crop" --out runs/yoloe_needed/live/side_by_side.mp4

Every run must have overlay_walk<walk>.mp4 and summary.json (simulate_sidewalk.py --walks A --video). The videos play at
their own rate (the camera rate), so the tiles stay in step: tile k shows what run k's wearer saw at that camera frame.
"""
import argparse
import json
import os

import cv2
import numpy as np

BAR_H, TITLE_H = 46, 34


def label_lines(run, walk):
    s = json.load(open(f"{run}/summary.json"))["walks"][walk]
    L, g, p = s["latency_ms"], s.get("yoloe_gate"), s.get("path", {})
    ran = f"YOLOE {g['yoloe_ran_pct']:.0f}%" if g else ("YOLOE 100%" if json.load(open(f"{run}/summary.json")).get(
        "yoloe") else "no YOLOE")
    return [f"{L['mean']:.0f} / {L['p95']:.0f} ms (mean / p95)   {ran}",
            f"route {p.get('route_pct')}%  R2 {p.get('reach_r2_pct')}%  steer chg {p.get('steer_changes_per_min')}/min"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="simulate_sidewalk.py output folders")
    ap.add_argument("--labels", nargs="+", help="one name per run (default: folder names)")
    ap.add_argument("--walk", default="A")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--scale", type=float, default=2 / 3, help="each tile's size relative to the overlay video")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    labels = a.labels or [os.path.basename(r.rstrip("/")) for r in a.runs]
    assert len(labels) == len(a.runs), "one label per run"
    caps = [cv2.VideoCapture(f"{r}/overlay_walk{a.walk}.mp4") for r in a.runs]
    for r, c in zip(a.runs, caps):
        if not c.isOpened():
            raise SystemExit(f"no overlay video in {r} (run simulate_sidewalk.py with --video)")
    fps = caps[0].get(cv2.CAP_PROP_FPS)
    tw = int(caps[0].get(cv2.CAP_PROP_FRAME_WIDTH) * a.scale)
    th = int(caps[0].get(cv2.CAP_PROP_FRAME_HEIGHT) * a.scale)
    lines = [label_lines(r, a.walk) for r in a.runs]
    cols, rows = min(a.cols, len(caps)), -(-len(caps) // a.cols)
    top = TITLE_H if a.title else 0
    size = (cols * tw, top + rows * (BAR_H + th))
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"avc1"), fps, size)
    n = 0
    while True:
        canvas, got = np.zeros((size[1], size[0], 3), np.uint8), False
        if a.title:
            cv2.putText(canvas, a.title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        for k, cap in enumerate(caps):
            x, y = (k % cols) * tw, top + (k // cols) * (BAR_H + th)
            ok, img = cap.read()
            if ok:
                got = True
                canvas[y + BAR_H:y + BAR_H + th, x:x + tw] = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.putText(canvas, labels[k], (x + 8, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, "   ".join(lines[k]) if tw > 900 else lines[k][0] + " | " + lines[k][1],
                        (x + 8, y + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        if not got:
            break
        writer.write(canvas)
        n += 1
    writer.release()
    print(f"wrote {a.out}: {n} frames at {fps:g} FPS, {size[0]}x{size[1]}")


if __name__ == "__main__":
    main()
