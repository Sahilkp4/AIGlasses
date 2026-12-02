"""Side-by-side of two simulate_sidewalk.py overlay videos of the same window, e.g. the live 960x540 frames against
the video's full resolution (--full-res). Both overlays have one video frame per camera slot, so frame j of each is the
same moment. Each side is scaled to the larger height and topped with a title bar holding its run summary.

  python3 "Evaluation and Overlays/render_resolution_compare.py" runs/holo2_0130_0230_live runs/holo2_0130_0230_fullres \
      --labels "current: 960x540 frames" "full resolution: 1280x720 frames" \
      --out runs/holo2_0130_0230_resolution_compare.mp4
"""
import argparse
import glob
import json

import cv2
import numpy as np

BAR_H = 80


def summary_lines(run):
    s = next(iter(json.load(open(f"{run}/summary.json"))["walks"].values()))
    st = s["stages_ms"]
    nav = s.get("navigation_status", {})
    line1 = (f"latency mean {s['latency_ms']['mean']} ms  p95 {s['latency_ms']['p95']} ms   "
             f"{s['update_hz']} Hz   dropped {s['dropped_pct']}%   colour objects {s.get('color_objects', 0)}")
    line2 = "ms: " + "  ".join(f"{k.replace('_ms', '')} {st[k]['mean']:.1f}" for k in
                               ("preprocess_ms", "inference_ms", "sobel_ms", "color_ms", "tracking_ms", "navigation_ms")
                               if k in st)
    line3 = "route frames: " + "  ".join(f"{k} {v}" for k, v in sorted(nav.items()))
    return line1, line2, line3


def bar(width, title, lines):
    img = np.zeros((BAR_H, width, 3), np.uint8)
    img[:] = (40, 40, 40)
    cv2.putText(img, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    for k, s in enumerate(lines):
        cv2.putText(img, s, (10, 42 + 17 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 230, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("left")
    ap.add_argument("right")
    ap.add_argument("--labels", nargs=2, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = [args.left, args.right]
    labels = args.labels or runs
    caps = [cv2.VideoCapture(glob.glob(f"{r}/overlay_walk*.mp4")[0]) for r in runs]
    sizes = [(int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))) for c in caps]
    counts = [int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps]
    if len(set(counts)) != 1:
        print(f"warning: frame counts differ {counts}; stopping at the shorter")
    h = max(s[1] for s in sizes)
    widths = [round(w * h / sh) for w, sh in sizes]
    bars = [bar(w, f"{lab}  (overlay {sw}x{sh})", summary_lines(r))
            for w, lab, (sw, sh), r in zip(widths, labels, sizes, runs)]
    fps = caps[0].get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"avc1"), fps, (sum(widths), h + BAR_H))
    n = 0
    while True:
        tiles = []
        for c, w, b in zip(caps, widths, bars):
            ok, f = c.read()
            if not ok:
                break
            if f.shape[:2] != (h, w):
                f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
            tiles.append(np.vstack([b, f]))
        if len(tiles) < len(caps):
            break
        writer.write(np.hstack(tiles))
        n += 1
    writer.release()
    print(f"{n} frames, {sum(widths)}x{h + BAR_H} at {fps:g} fps -> {args.out}")


if __name__ == "__main__":
    main()
