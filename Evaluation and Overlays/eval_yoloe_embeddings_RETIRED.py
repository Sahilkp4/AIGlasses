"""RETIRED 2026-11-27: uses YOLOE options removed when AI Glasses Model/yoloe_expand.py / AI Glasses Model/yoloe_memory.py were reduced to the adopted logic
(4-connected growth, keep zones, bounding-box and mask prompts, other memory policies); kept for the record, it no longer runs.
Results: Test Results/.

YOLOE visual-prompt embeddings across dataset_flip walk A: how much the prompt embedding changes as the user walks.

For each sampled frame (960x540, as the pipeline), the SegFormer focus area is built as in sidewalk_system (walkable
softmax > MIN_WALK_PROB, largest 4-connected region) and three boxes are embedded with YOLOE-v8-S (YOLOEVPSegPredictor
.get_vpe: the SAVPE vector, L2-normalised, that the head matches against the frame):
  focus   the focus area's bounding rectangle (yoloe_expand.mask_box, the pipeline's prompt, BOX = "focus")
  inside  the largest rectangle inside the focus area (yoloe_expand.inscribed_box, BOX = "inside")
  road    the largest rectangle inside SegFormer's certain road (P > 0.95): a different-surface baseline, so the
          sidewalk-to-sidewalk cosines can be read against sidewalk-to-road ones
Cosine similarity is the dot product (the vectors are unit length). Also runs the focus prompt once per frame
(YoloeVP.run) and records the kept instances (conf >= yoloe_expand.CONF) for context.

Writes to --out: embeddings.npz (per kind: (F, D) array; frames, boxes), cosine.csv, summary.json,
cosine_heatmap.png, drift.png, frames.jpg (contact sheet with the boxes).

  python3 eval_yoloe_embeddings.py                    # frames 1, 51, ..., 551, 600 of walk A
  python3 eval_yoloe_embeddings.py --step 25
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
import torch

import yoloe_expand
from eval_sidewalk import EVAL_H, EVAL_W
from sidewalk_system import SidewalkNavigator
from simulate_sidewalk import SRC
from yoloe_expand import YoloeVP, inscribed_box, mask_box

OUT = "runs/yoloe_embeddings"
KINDS = ("focus", "inside", "road")
COLORS = {"focus": (0, 140, 255), "inside": (0, 220, 0), "road": (255, 0, 255)}


def embed(vp, frame, box):
    """SAVPE embedding (D,) of one box prompt on frame, with the predictor YoloeVP.run built."""
    pred = vp.model.predictor
    pred.set_prompts({"bboxes": np.array([box], np.float32), "cls": np.zeros(1, int)})
    with torch.no_grad():
        e = pred.get_vpe(frame)  # (1, 1, D), L2-normalised
    return e[0, 0].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=50, help="sample every step-th frame of walk A (1-600)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    paths = sorted(glob.glob(f"{SRC}/*.jpg"))[:600]  # walk A only
    idx = sorted(set(range(0, len(paths), args.step)) | {len(paths) - 1})
    nav = SidewalkNavigator()
    vp = YoloeVP(nav.device)

    emb = {k: [] for k in KINDS}
    boxes = {k: [] for k in KINDS}
    frames, rows, thumbs = [], [], []
    for i in idx:
        frame = cv2.resize(cv2.imread(paths[i], cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H))
        side, road, _ = nav.segment(frame, road_prob=0.95)
        focus = nav._largest_region(side)
        bx = {"focus": mask_box(focus), "inside": inscribed_box(focus), "road": inscribed_box(road)}
        if bx["focus"] is None:
            print(f"frame {i + 1}: no focus area, skipped")
            continue
        r = vp.run(frame, [bx["focus"]], conf=yoloe_expand.CONF)  # builds / reuses the predictor
        for k in KINDS:
            boxes[k].append(bx[k] if bx[k] is not None else [-1] * 4)
            emb[k].append(embed(vp, frame, bx[k]) if bx[k] is not None else None)
        frames.append(i + 1)
        rows.append({"frame": i + 1, "focus_px": int(focus.sum()), "instances": len(r["conf"]),
                     "conf": [round(float(c), 3) for c in r["conf"]], "boxes": bx})
        v = frame.copy()
        for k in KINDS:
            if bx[k] is not None:
                x1, y1, x2, y2 = bx[k]
                cv2.rectangle(v, (x1, y1), (x2, y2), COLORS[k], 3)
        cv2.putText(v, f"frame {i + 1}", (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(v, f"frame {i + 1}", (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2, cv2.LINE_AA)
        thumbs.append(cv2.resize(v, (480, 270)))
        print(f"frame {i + 1}: focus {bx['focus']}, inside {bx['inside']}, road {bx['road']}, "
              f"{len(r['conf'])} instances")

    D = next(e for e in emb["focus"] if e is not None).shape[0]
    arr = {k: np.stack([e if e is not None else np.full(D, np.nan, np.float32) for e in emb[k]]) for k in KINDS}
    np.savez(f"{args.out}/embeddings.npz", frames=np.array(frames), **{k: arr[k] for k in KINDS},
             **{f"{k}_box": np.array(boxes[k]) for k in KINDS})

    F = arr["focus"]
    cos = F @ F.T
    with open(f"{args.out}/cosine.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame"] + frames)
        for fr, rowc in zip(frames, cos):
            w.writerow([fr] + [round(float(c), 4) for c in rowc])

    def stats(x):
        x = x[~np.isnan(x)]
        return {"mean": round(float(x.mean()), 4), "min": round(float(x.min()), 4), "max": round(float(x.max()), 4)}

    off = ~np.eye(len(frames), dtype=bool)
    mean_focus = F.mean(0)
    mean_focus /= np.linalg.norm(mean_focus)
    summary = {
        "frames": frames, "dim": int(D),
        "focus_vs_focus_other_frames": stats(cos[off]),
        "focus_consecutive_samples": [round(float(cos[j, j + 1]), 4) for j in range(len(frames) - 1)],
        "focus_vs_first_frame": [round(float(c), 4) for c in cos[0]],
        "focus_vs_mean_of_all": [round(float(c), 4) for c in F @ mean_focus],
        "inside_vs_inside_other_frames": stats((arr["inside"] @ arr["inside"].T)[off]),
        "focus_vs_inside_same_frame": [round(float(c), 4) for c in np.einsum("ij,ij->i", F, arr["inside"])],
        "road_vs_road_other_frames": stats((arr["road"] @ arr["road"].T)[off]),
        "focus_vs_road_same_frame": [round(float(c), 4) for c in np.einsum("ij,ij->i", F, arr["road"])],
        "focus_vs_road_all_pairs": stats((F @ arr["road"].T).ravel()),
        "inside_vs_road_all_pairs": stats((arr["inside"] @ arr["road"].T).ravel()),
        "per_frame": rows,
    }
    with open(f"{args.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)

    while len(thumbs) % 4:
        thumbs.append(np.zeros_like(thumbs[0]))
    sheet = np.vstack([np.hstack(thumbs[j:j + 4]) for j in range(0, len(thumbs), 4)])
    cv2.imwrite(f"{args.out}/frames.jpg", sheet)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cos, cmap="viridis", vmin=min(0.5, float(np.nanmin(cos))), vmax=1)
    ax.set_xticks(range(len(frames)), frames, rotation=90)
    ax.set_yticks(range(len(frames)), frames)
    for a in range(len(frames)):
        for b in range(len(frames)):
            ax.text(b, a, f"{cos[a, b]:.2f}", ha="center", va="center", fontsize=6,
                    color="black" if cos[a, b] > 0.85 else "white")
    ax.set_title("YOLOE prompt embedding cosine, focus bounding box (walk A)")
    ax.set_xlabel("frame")
    ax.set_ylabel("frame")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(f"{args.out}/cosine_heatmap.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(frames, cos[0], "o-", label="focus box vs frame 1's")
    ax.plot(frames, F @ mean_focus, "s-", label="focus box vs mean of all sampled")
    ax.plot(frames, summary["focus_vs_inside_same_frame"], "^-", label="focus box vs inside box, same frame")
    ax.plot(frames, summary["focus_vs_road_same_frame"], "x--", label="focus box vs road box, same frame")
    ax.set_xlabel("frame")
    ax.set_ylabel("cosine similarity")
    ax.set_ylim(min(0.0, float(np.nanmin(summary["focus_vs_road_same_frame"]))) - 0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("YOLOE prompt embedding drift along walk A")
    fig.tight_layout()
    fig.savefig(f"{args.out}/drift.png", dpi=150)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_frame"}, indent=1))


if __name__ == "__main__":
    main()
