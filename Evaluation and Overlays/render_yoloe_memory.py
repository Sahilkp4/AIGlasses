"""Blind 2 x 2 overlays of YOLOE embedding-memory variants (AI Glasses Model/yoloe_memory.py) through the full pipeline, dataset_flip
walk A frames 1-600, for scoring by eye.

Four SidewalkNavigators with sidewalk_system's defaults plus each variant's --yoloe-memory* options (built by
eval_yoloe_embeddings_pipeline.default_pipeline) run nav.process on the same frames in order at 960x540, every frame.
With --blind (default) tiles are labelled A-F in a random order (key.json holds the mapping); with --no-blind they
show the variant names in the order given. 1-6 variants (one tile, side by side, 2 x 2, or 3 per row). Each tile:
  final focus area against the labels: green = labelled sidewalk marked, red = marked but not labelled, blue = missed
  yellow outline   SegFormer's focus area          cyan outline   pixels only memory embeddings added
  orange box       this frame's prompt box         route          navigation's route and status (draw_route)
  bottom strip     the stored embeddings fed this frame: thumbnail of the frame each came from, its cosine to this
                   frame's embedding, and the pixels it added (memory variants; empty for the variant without memory)

Writes to --out: grid_<first>-<last>.mp4, one mp4 per tile letter, stills sorted into folders:
  no_box/    every frame with no prompt box
  weak/      the 15 prompted frames where the no-memory variant scored lowest among those its YOLOE added least to,
             or where it found no path
  disagree/  the 15 frames where the tiles' IoU differ most
  random/    10 other frames (seeded)
plus key.json, per_frame.csv (IoU, route status, bank per tile) and summary.json.

  python3 "Evaluation and Overlays/render_yoloe_memory.py" --variant "base=" --variant "nomem=--no-yoloe-memory" ...   (exactly 4)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import argparse
import csv
import glob
import json
import os
import random
import shlex
import shutil

import cv2
import numpy as np

import navigation
from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
from eval_yoloe_embeddings_pipeline import default_pipeline
from overlay_draw import WHITE, YELLOW, draw_box, header, outline, wash
from simulate_sidewalk import SRC

OUT = "runs/yoloe_memory_overlay"
FPS = 2.0
CYAN = (255, 255, 0)
STRIP_H = 96
THUMB = (128, 72)


def strip(bank, thumbs, width):
    """Bottom strip: one thumbnail per fed stored embedding, with its source frame, cosine and pixels added."""
    s = np.full((STRIP_H, width, 3), 32, np.uint8)
    cv2.putText(s, "memory:" if bank else "no stored embeddings fed", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1,
                cv2.LINE_AA)
    x = 80
    for b in [b for b in bank if b["fed"]][:6]:
        t = thumbs.get(b["frame"])
        if t is not None:
            s[4:4 + THUMB[1], x:x + THUMB[0]] = t
            if b["px"] > 0:
                cv2.rectangle(s, (x, 4), (x + THUMB[0] - 1, 3 + THUMB[1]), CYAN, 2)
        cos = "-" if b["cos"] is None else f"{b['cos']:.2f}"
        cv2.putText(s, f"f{b['frame'] + 1} c{cos} +{b['px'] // 1000}k", (x, STRIP_H - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, WHITE, 1, cv2.LINE_AA)
        x += THUMB[0] + 18
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", required=True,
                    help='"name=options" for sidewalk_system, e.g. "none=--no-yoloe-memory"; 1, 2 or 4 of them')
    ap.add_argument("--blind", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    n = len(a.variant)
    assert 1 <= n <= 6, "give 1-6 --variant"
    a.last = min(a.last, 600)
    variants = [(v.split("=", 1)[0], shlex.split(v.split("=", 1)[1])) for v in a.variant]
    rng = random.Random(a.seed)
    order = list(range(n))
    if a.blind:
        rng.shuffle(order)  # tile k shows variant order[k]
    letters = list("ABCDEF")[:n] if a.blind else [variants[k][0] for k in order]
    key = {letters[k]: {"variant": variants[order[k]][0], "options": " ".join(variants[order[k]][1])} for k in range(n)}
    os.makedirs(f"{a.out}/_all", exist_ok=True)
    json.dump(key, open(f"{a.out}/key.json", "w"), indent=1)

    navs = [default_pipeline(variants[order[k]][1])[0] for k in range(n)]
    paths = sorted(glob.glob(f"{SRC}/*.jpg"))[a.first - 1: a.last]
    span = f"{a.first}-{a.last}"
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    tile_h = EVAL_H + STRIP_H
    cols = 1 if n == 1 else 2 if n in (2, 4) else 3
    nrows = -(-n // cols)
    grid_w = cv2.VideoWriter(f"{a.out}/grid_{span}.mp4", fourcc, FPS, (cols * EVAL_W, nrows * tile_h))
    singles = [cv2.VideoWriter(f"{a.out}/tile_{letters[k]}_{span}.mp4", fourcc, FPS, (EVAL_W, tile_h)) for k in range(n)]

    thumbs, rows = {}, []
    acc = np.zeros((n, 3))
    for i, p in enumerate(paths):
        fr = a.first + i
        frame = cv2.resize(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H))
        thumbs[fr - 1] = cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA)
        gt = gt_mask(p[:-4] + ".json")
        row = {"frame": fr}
        tiles = []
        for k, nav in enumerate(navs):
            r = nav.process(frame, i)
            final, seg = r["focus"], r["segformer_focus"]
            c = np.array([(final & gt).sum(), (final & ~gt).sum(), (~final & gt).sum()])
            acc[k] += c
            fi = c[0] / max(c.sum(), 1)
            status = r["navigation"]["status"] if "navigation" in r else "-"
            mem_px = r.get("yoloe_memory_mask")
            bank = r.get("yoloe_bank", [])
            v = wash(frame, final, gt)
            outline(v, gt, WHITE, 1)
            outline(v, seg, YELLOW, 2)
            if mem_px is not None and mem_px.any():
                outline(v, mem_px & final, CYAN, 2)
            draw_box(v, r["yoloe_box"])
            if "navigation" in r:
                navigation.draw_route(v, r["navigation"], text=False)
            header(v, [f"{letters[k]}   frame {fr}", f"IoU {fi:.3f}   route: {status}",
                       f"prompt box: {'yes' if r['yoloe_box'] is not None else 'NONE'}   "
                       f"memory added {int(mem_px.sum()) // 1000 if mem_px is not None else 0}k px"])
            tile = np.vstack([v, strip(bank, thumbs, EVAL_W)])
            singles[k].write(tile)
            tiles.append(tile)
            row.update({f"{letters[k]}_iou": round(float(fi), 4), f"{letters[k]}_route": status,
                        f"{letters[k]}_box": r["yoloe_box"] is not None,
                        f"{letters[k]}_yoloe_added": int((final & ~seg).sum()),
                        f"{letters[k]}_bank": [(b["frame"] + 1, b["cos"], b["px"]) for b in bank if b["fed"]]})
        pad = tiles + [np.zeros_like(tiles[0])] * (nrows * cols - n)
        grid = np.vstack([np.hstack(pad[j:j + cols]) for j in range(0, nrows * cols, cols)])
        grid_w.write(grid)
        cv2.imwrite(f"{a.out}/_all/{fr:04d}.jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append(row)
        if fr % 50 == 0:
            print(f"frame {fr}: " + "  ".join(f"{letters[k]} {acc[k][0] / max(acc[k].sum(), 1):.3f}" for k in range(n)),
                  flush=True)
    grid_w.release()
    for w in singles:
        w.release()

    # stills: the no-memory variant (if any) defines no_box / weak
    def no_memory(opts):
        return "--no-yoloe-memory" in opts
    base_k = next((k for k in range(n) if no_memory(variants[order[k]][1])), 0)
    bl = letters[base_k]
    chosen = {}
    no_box = [r["frame"] for r in rows if not r[f"{bl}_box"]]
    chosen["no_box"] = no_box
    prompted = [r for r in rows if r[f"{bl}_box"]]
    cut = np.percentile([r[f"{bl}_yoloe_added"] for r in prompted], 20) if prompted else 0
    weak = [r for r in prompted if r[f"{bl}_yoloe_added"] <= cut or r[f"{bl}_route"] == "no_path"]
    chosen["weak"] = [r["frame"] for r in sorted(weak, key=lambda r: r[f"{bl}_iou"])[:15]]
    used = set(chosen["no_box"]) | set(chosen["weak"])
    spread = sorted((r for r in rows if r["frame"] not in used),
                    key=lambda r: -(max(r[f"{x}_iou"] for x in letters) - min(r[f"{x}_iou"] for x in letters)))
    chosen["disagree"] = [r["frame"] for r in spread[:15]]
    used |= set(chosen["disagree"])
    rest = [r["frame"] for r in rows if r["frame"] not in used]
    chosen["random"] = sorted(rng.sample(rest, min(10, len(rest))))
    for folder, frames in chosen.items():
        os.makedirs(f"{a.out}/{folder}", exist_ok=True)
        for fr in frames:
            shutil.copy(f"{a.out}/_all/{fr:04d}.jpg", f"{a.out}/{folder}/{fr:04d}.jpg")
    shutil.rmtree(f"{a.out}/_all")

    with open(f"{a.out}/per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {"frames": [a.first, a.last], "stills": chosen,
            "pooled_iou": {letters[k]: round(float(acc[k][0] / max(acc[k].sum(), 1)), 4) for k in range(n)},
            "routes_ok": {x: sum(r[f"{x}_route"] == "ok" for r in rows) for x in letters}}
    json.dump(summ, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "stills"}, indent=1))
    print({k: len(v) for k, v in chosen.items()})


if __name__ == "__main__":
    main()
