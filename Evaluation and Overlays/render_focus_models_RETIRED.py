"""RETIRED 2026-11-27: uses YOLOE options removed when AI Glasses Model/yoloe_expand.py / AI Glasses Model/yoloe_memory.py were reduced to the adopted logic
(4-connected growth, keep zones, bounding-box and mask prompts, other memory policies); kept for the record, it no longer runs.
Results: Test Results/.

Side-by-side overlay of the focus-area models (focus_models.py) on dataset_flip frames 1-100.

Each output frame is a 2 x 2 grid at 960x540 per tile:
  top left      input: the SegFormer focus area (largest region with walkable P > --walk-prob) and the prompts built
                from it: the inscribed box (orange, YOLOE and EfficientSAM3), the bounding box (dashed orange, when a
                variant uses it), the positive points (green dots) and DINOv3's seed patches (positive: small green dots,
                negative: small red dots). The labelled sidewalk is outlined in white on every tile.
  top right     DINOv3 ViT-S/16 seed matching
  bottom left   YOLOE-v8-S visual prompt
  bottom right  EfficientSAM3 EV-M
Model tiles show the model's own output (raw mask, before joining it to the focus area): green = labelled sidewalk
it marked, red = marked but not labelled, blue = labelled but missed; the focus area is outlined in yellow and that
model's prompts are drawn on top. The header gives the variant, the frame's IoU against the labels and the time.

  python3 "Evaluation and Overlays/render_focus_models_RETIRED.py"                         # frames 1-100, each model's best raw variant
                                                        # (eval_focus_models_RETIRED.py, walk A frames 1-600)
  python3 "Evaluation and Overlays/render_focus_models_RETIRED.py" --yoloe-box fbox --es3 box+points
  python3 "Evaluation and Overlays/render_focus_models_RETIRED.py" --last 600 --fourth yoloe-mask --out runs/focus_model_overlay_600
      # bottom right: YOLOE prompted with the focus area as a mask (per_frame.csv: IoU per tile and frame)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import os

import cv2
import numpy as np
import torch

from eval_focus_models_RETIRED import N_POINTS, WALK_PROB
from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
from focus_models import DinoSeedMatch, EfficientSam3, YoloeVP, _sync
from sam_expand_RETIRED import sample_points
from yoloe_expand import inscribed_box, mask_box
from sidewalk_system import SidewalkNavigator
from simulate_sidewalk import SRC

OUT = "runs/focus_model_overlay"
FPS = 2.0  # dataset_flip frames are about one walking step apart (simulate_sidewalk.FPS)
ORANGE, YELLOW, WHITE = (0, 140, 255), (0, 230, 255), (255, 255, 255)


def wash(img, pred, gt):
    v = img.copy()
    for m, c in ((pred & gt, (0, 170, 0)), (pred & ~gt, (0, 0, 200)), (~pred & gt, (200, 80, 0))):
        v[m] = (0.5 * v[m] + 0.5 * np.array(c)).astype(np.uint8)
    return v


def outline(img, mask, colour, thick=2):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, colour, thick, cv2.LINE_AA)


def dashed_rect(img, b, colour, dash=12):
    x1, y1, x2, y2 = b
    for (a, c) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(int(np.hypot(c[0] - a[0], c[1] - a[1]) // dash), 1)
        for k in range(0, n, 2):
            p = (int(a[0] + (c[0] - a[0]) * k / n), int(a[1] + (c[1] - a[1]) * k / n))
            q = (int(a[0] + (c[0] - a[0]) * min(k + 1, n) / n), int(a[1] + (c[1] - a[1]) * min(k + 1, n) / n))
            cv2.line(img, p, q, colour, 2, cv2.LINE_AA)


def draw_box(img, b, dashed=False):
    if b is not None:
        (dashed_rect if dashed else lambda i, b, c: cv2.rectangle(i, tuple(b[:2]), tuple(b[2:]), c, 2, cv2.LINE_AA))(
            img, b, ORANGE)


def draw_points(img, pts):
    for x, y in pts:
        cv2.circle(img, (int(x), int(y)), 5, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), 4, (0, 255, 0), -1, cv2.LINE_AA)


def draw_seeds(img, seeds, colour, patch):
    sy, sx = img.shape[0] / seeds.shape[0], img.shape[1] / seeds.shape[1]
    for r, c in zip(*np.nonzero(seeds)):
        cx, cy = int((c + 0.5) * sx), int((r + 0.5) * sy)
        cv2.circle(img, (cx, cy), patch, colour, -1)


def header(img, lines):
    y = 28
    for t in lines:
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        y += 28


def iou(p, g):
    u = (p | g).sum()
    return (p & g).sum() / u if u else 1.0


def legend(img):
    items = [((0, 170, 0), "labelled, marked"), ((0, 0, 200), "marked, not labelled"),
             ((200, 80, 0), "labelled, missed"), (YELLOW, "focus area"), (WHITE, "label outline")]
    x = 10
    y = img.shape[0] - 14
    for c, t in items:
        cv2.rectangle(img, (x, y - 12), (x + 14, y + 2), c, -1)
        cv2.putText(img, t, (x + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (x + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        x += 34 + 9 * len(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=100)
    ap.add_argument("--walk-prob", type=float, default=WALK_PROB)
    ap.add_argument("--dino", choices=("pos-vs-nonwalk", "pos-vs-road", "pos-only"), default="pos-vs-nonwalk",
                    help="negative seeds: every non-walkable class at P > 0.95 (default), certain road, or none")
    ap.add_argument("--dino-q", type=float, default=0.02, help="seed-score quantile for --dino pos-only")
    ap.add_argument("--yoloe-box", choices=("box", "fbox"), default="fbox")
    ap.add_argument("--yoloe-conf", type=float, default=0.25)
    ap.add_argument("--es3", choices=("box", "fbox", "points", "box+points"), default="fbox")
    ap.add_argument("--es3-score", type=float, default=0.5)
    ap.add_argument("--fourth", choices=("es3", "yoloe-mask"), default="es3",
                    help="bottom-right tile: EfficientSAM3, or YOLOE prompted with the focus area itself as a mask")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(f"{args.out}/frames", exist_ok=True)

    nav = SidewalkNavigator()
    dev = nav.device
    dino, yoloe = DinoSeedMatch(dev), YoloeVP(dev)
    es3 = EfficientSam3(dev) if args.fourth == "es3" else None
    log = []
    size = (EVAL_H, EVAL_W)
    writer = cv2.VideoWriter(f"{args.out}/focus_models_{args.first}-{args.last}.mp4",
                             cv2.VideoWriter_fourcc(*"avc1"), FPS, (2 * EVAL_W, 2 * EVAL_H))
    for n in range(args.first, args.last + 1):
        path = f"{SRC}/{n:06d}.jpg"
        frame = cv2.resize(cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H))
        gt = gt_mask(path[:-4] + ".json")
        with torch.no_grad():
            lg = nav.model(pixel_values=nav._preprocess(frame)).logits
            pwalk = nav.walk_prob(lg, size).cpu().numpy()
            road = nav.certain_road(lg, size, 0.95).cpu().numpy()
            nonwalk = nav.class_probs(lg, size, nav._other_idx, 0.95).cpu().numpy()
        focus = nav._largest_region(pwalk > args.walk_prob)
        box, fbox = inscribed_box(focus), mask_box(focus)
        pts = sample_points(focus, N_POINTS)
        empty = np.zeros_like(focus)

        neg = {"pos-vs-nonwalk": nonwalk, "pos-vs-road": road}.get(args.dino)
        r = dino.run(frame, focus, neg)
        if r["pos"] is None:
            d_mask = empty
        elif neg is not None and r["neg"] is not None:
            d_mask = r["pos"] > r["neg"]
        else:
            d_mask = r["pos"] >= r["thr"][args.dino_q]
        d_ms = r["ms"]
        grid = (EVAL_H // 16 + (EVAL_H % 16 > 0), EVAL_W // 16)
        pseed = dino.seeds(focus, grid)
        nseed = dino.seeds(neg, grid) & ~pseed if neg is not None else np.zeros_like(pseed)

        yb = box if args.yoloe_box == "box" else fbox
        if yb is None:
            y_mask, y_ms = empty, 0.0
        else:
            ry = yoloe.run(frame, [yb])
            keep = ry["conf"] >= args.yoloe_conf
            y_mask = ry["masks"][keep].any(0) if keep.any() else empty
            y_ms = ry["ms"]

        if es3 is not None:
            state, enc_ms = es3.embed(frame)
            kw = {"box": dict(boxes=[box] if box else []), "fbox": dict(boxes=[fbox] if fbox else []),
                  "points": dict(points=pts), "box+points": dict(boxes=[box] if box else [], points=pts)}[args.es3]
            if kw.get("boxes") or kw.get("points"):
                re = es3.run(state, **kw)
                keep = re["scores"] >= args.es3_score
                e_mask = re["masks"][keep].any(0) if keep.any() else empty
                e_ms = enc_ms + re["ms"]
            else:
                e_mask, e_ms = empty, enc_ms
            fourth = (f"EfficientSAM3 EV-M ({args.es3}, score>={args.es3_score})", e_mask, e_ms,
                      lambda im: (draw_box(im, box if "fbox" not in args.es3 else fbox, dashed="fbox" in args.es3)
                                  if "box" in args.es3 else None,
                                  draw_points(im, pts) if "points" in args.es3 else None))
        else:  # YOLOE with the focus area itself as the visual prompt (a mask, not a box)
            if focus.any():
                rm = yoloe.run(frame, mask=focus)
                keep = rm["conf"] >= args.yoloe_conf
                m_mask, m_ms = (rm["masks"][keep].any(0) if keep.any() else empty), rm["ms"]
            else:
                m_mask, m_ms = empty, 0.0
            fourth = (f"YOLOE-v8-S visual prompt (focus mask, conf>={args.yoloe_conf})", m_mask, m_ms,
                      lambda im: None)  # its prompt is the focus area, outlined in yellow
        _sync(dev)

        # input tile
        t_in = frame.copy()
        t_in[focus] = (0.55 * t_in[focus] + 0.45 * np.array(YELLOW)).astype(np.uint8)
        outline(t_in, focus, YELLOW)
        outline(t_in, gt, WHITE, 1)
        draw_seeds(t_in, pseed, (0, 255, 0), 2)
        draw_seeds(t_in, nseed, (0, 0, 255), 2)
        if args.yoloe_box == "box" or (es3 is not None and "box" in args.es3.split("+")):
            draw_box(t_in, box)
        if args.yoloe_box == "fbox" or (es3 is not None and "fbox" in args.es3):
            draw_box(t_in, fbox, dashed=True)
        if es3 is not None and "points" in args.es3:
            draw_points(t_in, pts)
        header(t_in, [f"frame {n}  INPUT: SegFormer focus (walkable P > {args.walk_prob})  IoU {iou(focus, gt):.2f}",
                      "box: inside (solid) / bounding (dashed); big dots: points; small: DINO seeds"
                      if args.fourth == "es3" else
                      "YOLOE prompts: dashed box, or this yellow mask; small dots: DINO seeds"])

        tiles = [t_in]
        for name, mask, ms, draw in (
                (f"DINOv3-S seed match ({args.dino})", d_mask, d_ms,
                 lambda im: (draw_seeds(im, pseed, (0, 255, 0), 2), draw_seeds(im, nseed, (0, 0, 255), 2))),
                (f"YOLOE-v8-S visual prompt ({args.yoloe_box}, conf>={args.yoloe_conf})", y_mask, y_ms,
                 lambda im: draw_box(im, yb, dashed=args.yoloe_box == "fbox")),
                fourth):
            t = wash(frame, mask, gt)
            outline(t, gt, WHITE, 1)
            outline(t, focus, YELLOW)
            draw(t)
            header(t, [name, f"IoU {iou(mask, gt):.2f}   {ms:.0f} ms"])
            tiles.append(t)
            log.append({"frame": n, "tile": name, "iou": round(float(iou(mask, gt)), 4), "ms": round(ms, 1),
                        "tp": int((mask & gt).sum()), "fp": int((mask & ~gt).sum()), "fn": int((~mask & gt).sum())})
        log.append({"frame": n, "tile": "SegFormer focus (input)", "iou": round(float(iou(focus, gt)), 4), "ms": 0,
                    "tp": int((focus & gt).sum()), "fp": int((focus & ~gt).sum()), "fn": int((~focus & gt).sum())})
        for t in tiles:
            legend(t)
        panel = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        writer.write(panel)
        cv2.imwrite(f"{args.out}/frames/{n:06d}.jpg", cv2.resize(panel, None, fx=0.5, fy=0.5),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        if n % 10 == 0:
            print(f"  frame {n}/{args.last}", flush=True)
    writer.release()
    import csv
    with open(f"{args.out}/per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    print(f"\n{'tile':58s} {'pooled IoU':>10s} {'P':>6s} {'R':>6s} {'mean frame IoU':>14s} {'ms mean':>8s}")
    for name in dict.fromkeys(r["tile"] for r in log):
        rs = [r for r in log if r["tile"] == name]
        tp, fp, fn = (sum(r[k] for r in rs) for k in ("tp", "fp", "fn"))
        ms = [r["ms"] for r in rs[1:]] or [0]
        print(f"{name:58s} {tp / max(tp + fp + fn, 1):10.4f} {tp / max(tp + fp, 1):6.3f} {tp / max(tp + fn, 1):6.3f} "
              f"{np.mean([r['iou'] for r in rs]):14.4f} {np.mean(ms):8.1f}")
    print(f"Video: {args.out}/focus_models_{args.first}-{args.last}.mp4\nFrames: {args.out}/frames/")


if __name__ == "__main__":
    main()
