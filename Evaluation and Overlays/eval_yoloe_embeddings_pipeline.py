"""YOLOE prompt embeddings exactly as the full pipeline produces them, frame by frame on dataset_flip walk A.

Builds SidewalkNavigator with sidewalk_system's default options (SegFormer with the confidence gate, YOLOE expansion,
Sobel, colour, tracking, navigation; parsed from the same helpers sidewalk_system.main uses) and runs nav.process on
frames 1..--frames in order, at 960x540 (as simulate_sidewalk preloads them). Every frame is processed (no real-time
frame dropping). The embedding is captured inside the pipeline's own YOLOE predict pass: YOLOEDetect.get_vpe (the head
step that turns the prompt mask into the SAVPE vector the head matches against) is wrapped for this run only, so nothing
is recomputed and no project code changes. Frames where YOLOE did not run (no focus area) have no embedding.

Writes to --out: embeddings.npz (frames, (F, 512) embeddings, prompt boxes), per_frame.csv, summary.json,
cosine_heatmap.png, drift.png, biggest_jumps.jpg (the frame pairs with the largest consecutive change, boxes drawn).

  python3 "Evaluation and Overlays/eval_yoloe_embeddings_pipeline.py"              # walk A frames 1-100
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np
from ultralytics.nn.modules.head import YOLOEDetect

import sidewalk_system as ss
from eval_sidewalk import EVAL_H, EVAL_W
from simulate_sidewalk import SRC

OUT = "runs/yoloe_embeddings_pipeline"
WINDOWS = (5, 10)  # running-mean windows (previous frames) for drift

captured = []
_get_vpe = YOLOEDetect.get_vpe


def _recording_get_vpe(self, x, vpe):
    out = _get_vpe(self, x, vpe)
    captured.append(out.detach().float().cpu().numpy())
    return out


def default_pipeline(argv=()):
    """SidewalkNavigator built as sidewalk_system.main builds it with no options given (argv: options to change, e.g.
    ["--yoloe-conf", "0.1"])."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--device")
    ap.add_argument("--sobel", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sobel-window", type=int, nargs=2, default=ss.WINDOW)
    ap.add_argument("--sobel-threshold", type=float, default=ss.THRESHOLD)
    ss.add_model_in_arg(ap)
    ss.add_color_args(ap)
    ss.add_tracking_args(ap)
    ss.add_yoloe_args(ap)
    ap.add_argument("--navigation", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--side", default="right")
    ap.add_argument("--camera-height", type=float, default=ss.navigation.CAMERA_HEIGHT_M)
    args = ap.parse_args(list(argv))
    track = ss.tracker(args)
    nav = ss.SidewalkNavigator(args.device,
                               ss.SobelTexture(args.sobel_window, args.sobel_threshold) if args.sobel else None,
                               ss.color_check(args), track, side=args.side if args.navigation and track else None,
                               camera_height=args.camera_height, model_in=args.model_in, model=args.model,
                               walkable=args.walkable, fp16=args.fp16, yoloe=ss.yoloe_check(args),
                               min_walk_prob=args.min_walk_prob)
    return nav, args


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]) + 1)
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    area = lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1)
    return inter / (area(a) + area(b) - inter)


def label(img, s):
    cv2.putText(img, s, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, s, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=100, help="walk A frames 1..N (at most 600)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = sorted(glob.glob(f"{SRC}/*.jpg"))[: min(a.frames, 600)]  # walk A only

    nav, args = default_pipeline()
    YOLOEDetect.get_vpe = _recording_get_vpe

    frames, embs, boxes, rows, imgs = [], [], [], [], {}
    for i, p in enumerate(paths):
        frame = cv2.resize(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H))
        captured.clear()
        r = nav.process(frame, i)
        row = {"frame": i + 1, "yoloe_ran": bool(r.get("yoloe_ran")), "box": r.get("yoloe_box"),
               "segformer_focus_px": int(r["segformer_focus"].sum()), "focus_px": int(r["focus"].sum()),
               "yoloe_conf": r.get("yoloe_conf"), "yoloe_ms": round(r["timing_ms"]["yoloe_ms"], 1)
               if "timing_ms" in r and "yoloe_ms" in r["timing_ms"] else None}
        if row["yoloe_ran"]:
            # the first frame runs YOLOE twice (YoloeVP.run builds its predictor, then the reused-predictor pass whose
            # output the pipeline uses); keep the last
            assert captured and all(c.shape[:2] == (1, 1) for c in captured), [c.shape for c in captured]
            if len(captured) > 1:
                row["setup_pass_cos"] = round(float(captured[0][0, 0] @ captured[-1][0, 0]), 6)
                print(f"frame {i + 1}: {len(captured)} YOLOE passes, setup vs used cosine {row['setup_pass_cos']}")
            frames.append(i + 1)
            embs.append(captured[-1][0, 0])
            boxes.append(r["yoloe_box"])
            imgs[i + 1] = frame
        rows.append(row)
        print(f"frame {i + 1}: box {row['box']}, conf {row['yoloe_conf']}")
    YOLOEDetect.get_vpe = _get_vpe

    E = np.stack(embs)
    norms = np.linalg.norm(E, axis=1)
    cos = E @ E.T
    np.savez(f"{a.out}/embeddings.npz", frames=np.array(frames), embeddings=E, boxes=np.array(boxes))

    consec = np.array([cos[j, j - 1] for j in range(1, len(frames))])
    gap = np.array([frames[j] - frames[j - 1] for j in range(1, len(frames))])
    biou = np.array([box_iou(boxes[j], boxes[j - 1]) for j in range(1, len(frames))])
    running = {}
    for w in WINDOWS:
        v = [np.nan]
        for j in range(1, len(frames)):
            m = E[max(0, j - w):j].mean(0)
            v.append(float(E[j] @ (m / np.linalg.norm(m))))
        running[w] = np.array(v)
    mean_all = E.mean(0)
    mean_all /= np.linalg.norm(mean_all)
    to_mean = E @ mean_all
    off = ~np.eye(len(frames), dtype=bool)
    lag = {k: float(np.mean([cos[j, j - k] for j in range(k, len(frames))])) for k in (1, 2, 5, 10, 25, 50, 75)
           if k < len(frames)}

    def st(x):
        x = np.asarray(x, float)
        x = x[~np.isnan(x)]
        return {"mean": round(float(x.mean()), 4), "median": round(float(np.median(x)), 4),
                "p05": round(float(np.percentile(x, 5)), 4), "min": round(float(x.min()), 4),
                "max": round(float(x.max()), 4)}

    jumps = np.argsort(consec)[:6]
    summary = {
        "frames_processed": len(paths), "frames_with_embedding": len(frames), "dim": int(E.shape[1]),
        "norm_range": [round(float(norms.min()), 4), round(float(norms.max()), 4)],
        "pipeline": {"yoloe_conf": args.yoloe_conf, "yoloe_cut": args.yoloe_cut,
                     "min_walk_prob": args.min_walk_prob, "model": args.model},
        "consecutive": st(consec),
        "consecutive_below": {t: int((consec < t).sum()) for t in (0.95, 0.9, 0.8, 0.7, 0.5)},
        "mean_cosine_by_lag": {k: round(v, 4) for k, v in lag.items()},
        "vs_first_frame": st(cos[0, 1:]),
        "vs_mean_of_all": st(to_mean),
        **{f"vs_running_mean_prev{w}": st(running[w]) for w in WINDOWS},
        "all_pairs": st(cos[off]),
        "corr_consecutive_cos_vs_prompt_box_iou": round(float(np.corrcoef(consec, biou)[0, 1]), 3),
        "biggest_jumps": [{"frames": [frames[j], frames[j + 1]], "cos": round(float(consec[j]), 4),
                           "box_iou": round(float(biou[j]), 3), "boxes": [boxes[j], boxes[j + 1]]} for j in jumps],
    }
    with open(f"{a.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    emb_idx = {fr: j for j, fr in enumerate(frames)}
    with open(f"{a.out}/per_frame.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "yoloe_ran", "box", "segformer_focus_px", "focus_px", "yoloe_conf", "yoloe_ms",
                    "cos_prev", "box_iou_prev", "cos_first", "cos_mean_all"] + [f"cos_prev{w_}_mean" for w_ in WINDOWS])
        for r in rows:
            j = emb_idx.get(r["frame"])
            ex = ["", "", "", ""] + [""] * len(WINDOWS)
            if j is not None:
                ex = [round(float(consec[j - 1]), 4) if j else "", round(float(biou[j - 1]), 3) if j else "",
                      round(float(cos[0, j]), 4), round(float(to_mean[j]), 4)] + \
                     [round(float(running[w_][j]), 4) if j else "" for w_ in WINDOWS]
            w.writerow([r["frame"], r["yoloe_ran"], r["box"], r["segformer_focus_px"], r["focus_px"], r["yoloe_conf"],
                        r["yoloe_ms"]] + ex)

    pairs = []
    for j in jumps[:4]:
        pr = []
        for fr in (frames[j], frames[j + 1]):
            v = imgs[fr].copy()
            x1, y1, x2, y2 = boxes[emb_idx[fr]]
            cv2.rectangle(v, (x1, y1), (x2, y2), (0, 140, 255), 3)
            pr.append(cv2.resize(label(v, f"frame {fr}"), (480, 270)))
        top = np.hstack(pr)
        cv2.putText(top, f"cos {consec[j]:.2f}", (400, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        pairs.append(top)
    cv2.imwrite(f"{a.out}/biggest_jumps.jpg", np.vstack(pairs))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cos, cmap="viridis", vmin=max(0.0, float(cos.min())), vmax=1,
                   extent=(frames[0] - 0.5, frames[-1] + 0.5, frames[-1] + 0.5, frames[0] - 0.5))
    ax.set_title(f"YOLOE prompt embedding cosine, full pipeline (walk A 1-{len(paths)})")
    ax.set_xlabel("frame")
    ax.set_ylabel("frame")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(f"{a.out}/cosine_heatmap.png", dpi=150)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax1.plot(frames[1:], consec, "o-", ms=3, label="vs previous frame")
    for w_ in WINDOWS:
        ax1.plot(frames, running[w_], "-", lw=1.2, label=f"vs mean of previous {w_}")
    ax1.plot(frames, cos[0], "-", lw=1.2, label="vs frame 1")
    ax1.plot(frames, to_mean, "--", lw=1.2, label="vs mean of all")
    ax1.set_ylabel("cosine similarity")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8, ncol=3)
    ax1.set_title("YOLOE prompt embedding drift, full pipeline")
    ax2.plot(frames[1:], biou, "o-", ms=3, color="tab:gray", label="prompt box IoU vs previous frame")
    ax2.set_ylabel("box IoU")
    ax2.set_xlabel("frame")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.out}/drift.png", dpi=150)
    print(json.dumps({k: v for k, v in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
