"""Few large prompt boxes or many small ones, passed separately or merged? dataset_flip walk A, every 15th frame of
1-600, YOLOE-v8-S at 640 (conf 0.05), this frame's prompt only (no memory, so no veto).

Box sets, all fully inside the SegFormer focus area (largest region with walkable P > 0.8):
  A  largest     today's prompt: the largest rectangle inside the focus area (yoloe_expand.inscribed_box)
  B  large fill  A + overlapping boxes >= 72 px (squares 72/96/144, wide 96x72/144x72/216x72/288x96), each placed where
                 it covers the most still-uncovered focus area (>= 10% new), up to 16 more
  C  small fill  A + overlapping 48-px squares, same placement, up to 24 more
  D  mixed fill  A + boxes >= 72 px, then 48-px, then 36-px squares, up to 24 more
  E  48 tiles    overlapping 48-px squares only (no largest box), up to 24
  F  36 tiles    overlapping 36-px squares only, up to 32
Input modes: "each" (one class per box, one embedding each), "merged" (all boxes one class, one embedding), "each+merged"
(both in one pass: the merged class plus one class per box).

Per set and mode: labelled sidewalk / wrong pixels the matches add outside the focus area, precision of the additions,
instances, YOLOE ms, boxes, and focus coverage by the boxes near -> far. For "each": what each box size contributes
on its own (pixels added by its class's matches) and how often it matches at all. Embedding variety: mean pairwise
cosine of the per-box embeddings. Stills: a few frames, the sets side by side.

Writes runs/yoloe_box_strategy/summary.json, table.md, by_box_size.md, stills/.

  python3 "Evaluation and Overlays/eval_yoloe_box_strategy.py"
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))  # the model's modules (sidewalk_system, yoloe_expand, ...)
import glob
import json
import os
import time

import cv2
import numpy as np
import torch

from eval_sidewalk import EVAL_H, EVAL_W, gt_mask
from overlay_draw import header, outline, wash, WHITE, YELLOW
from sidewalk_system import SidewalkNavigator
from simulate_sidewalk import SRC
from yoloe_expand import YoloeVP, _sync, inscribed_box

OUT = "runs/yoloe_box_strategy"
CELL = 4
LARGE = [(72, 72), (96, 96), (144, 144), (96, 72), (144, 72), (216, 72), (288, 96)]
STILL_FRAMES = (61, 151, 251, 551)
Q = 4


def _wsum(ii, kh, kw):
    return ii[kh:, kw:] - ii[:-kh, kw:] - ii[kh:, :-kw] + ii[:-kh, :-kw]


def cover(focus, shapes, kmax, covered=None, min_new=0.10):
    """Boxes (any of shapes, (w, h) px) fully inside focus, each placed where it covers the most still-uncovered focus
    area (on 4-px cells, overlap allowed), until kmax boxes or no box adds >= min_new of its own area."""
    H, W = focus.shape
    hc, wc = H // CELL, W // CELL
    cells = focus[:hc * CELL, :wc * CELL].reshape(hc, CELL, wc, CELL).all(axis=(1, 3))
    unc = cells.copy()
    if covered is not None:
        unc &= ~covered[:hc * CELL, :wc * CELL].reshape(hc, CELL, wc, CELL).any(axis=(1, 3))
    iif, out = cv2.integral(cells.astype(np.uint8)), []
    for _ in range(kmax):
        iiu, best = cv2.integral(unc.astype(np.uint8)), (0, None)
        for w, h in shapes:
            kw, kh = w // CELL, h // CELL
            if kh > hc or kw > wc:
                continue
            gain = np.where(_wsum(iif, kh, kw) == kh * kw, _wsum(iiu, kh, kw), -1)
            j = int(np.argmax(gain))
            g = gain.flat[j]
            if g > best[0] and g >= min_new * kh * kw:
                best = (g, (j // gain.shape[1], j % gain.shape[1], kh, kw))
        if best[1] is None:
            break
        r, c, kh, kw = best[1]
        unc[r:r + kh, c:c + kw] = False
        out.append([c * CELL, r * CELL, (c + kw) * CELL - 1, (r + kh) * CELL - 1])
    return out


def box_mask(shape, boxes):
    m = np.zeros(shape, bool)
    for b in boxes:
        m[b[1]:b[3] + 1, b[0]:b[2] + 1] = True
    return m


def box_sets(focus):
    a = inscribed_box(focus)
    if a is None:
        return {}
    first = box_mask(focus.shape, [a])
    mixed = [a] + cover(focus, LARGE, 24, first)
    mixed += cover(focus, [(48, 48)], 24 - len(mixed) + 1, box_mask(focus.shape, mixed))
    mixed += cover(focus, [(36, 36)], max(0, 25 - len(mixed)), box_mask(focus.shape, mixed))
    return {"A largest": [a], "B large fill": [a] + cover(focus, LARGE, 16, first),
            "C small fill": [a] + cover(focus, [(48, 48)], 24, first), "D mixed fill": mixed[:25],
            "E 48 tiles": cover(focus, [(48, 48)], 24), "F 36 tiles": cover(focus, [(36, 36)], 32)}


def run(vp, frame, boxes, cls):
    """One YOLOE pass with per-box class ids; returns masks, conf, cls, the prompt classes' embeddings and ms."""
    pred = vp.model.predictor
    if not (isinstance(pred, vp.predictor_cls) and pred.model is not None):
        vp.run(frame, [boxes[0]])
        pred = vp.model.predictor
    head, cap = vp._head(pred), {}

    def get_vpe(x, v):
        cap["e"] = type(head).get_vpe(head, x, v)
        return cap["e"]

    t0 = time.perf_counter()
    pred.set_prompts({"bboxes": np.array(boxes, np.float32), "cls": np.asarray(cls, int)})
    pred.model.names = {i: f"object{i}" for i in range(int(max(cls)) + 1)}
    head.get_vpe = get_vpe
    try:
        r = list(pred(source=frame, stream=False))[0]
    finally:
        del head.get_vpe
        pred.model.names = {0: "object0"}
    if r.masks is None or len(r.boxes) == 0:
        masks, conf, c = np.zeros((0,) + frame.shape[:2], bool), np.zeros(0), np.zeros(0, int)
    else:
        masks, conf = r.masks.data.cpu().numpy() > 0.5, r.boxes.conf.cpu().numpy()
        c = r.boxes.cls.cpu().numpy().astype(int)
    _sync(vp.device)
    return masks, conf, c, cap["e"][0].float().cpu().numpy(), 1000 * (time.perf_counter() - t0)


def main():
    os.makedirs(f"{OUT}/stills", exist_ok=True)
    nav = SidewalkNavigator()
    vp = YoloeVP(nav.device)
    paths = sorted(glob.glob(f"{SRC}/*.jpg"))[:600]
    modes = ("each", "merged", "each+merged")
    acc, by_size, variety = {}, {}, {}
    for i in range(0, 600, 15):
        frame = cv2.resize(cv2.imread(paths[i], cv2.IMREAD_REDUCED_COLOR_4), (EVAL_W, EVAL_H))
        focus = nav._largest_region(nav.segment(frame))
        sets = box_sets(focus)
        if not sets:
            continue
        gt = gt_mask(paths[i][:-4] + ".json")
        ys = np.nonzero(focus)[0]
        y_near, y_far = ys.max(), ys.min()
        band = np.clip(((y_near - np.arange(EVAL_H)) / max(y_near - y_far, 1) * Q).astype(int), 0, Q - 1)
        band = band[:, None] * np.ones((1, EVAL_W), int)
        tiles = []
        for name, boxes in sets.items():
            if not boxes:
                continue
            k = len(boxes)
            cov = box_mask(focus.shape, boxes) & focus
            for mode in (("each",) if k == 1 else modes):
                cls = (list(range(k)) if mode == "each" else [0] * k if mode == "merged"
                       else [0] * k + list(range(1, k + 1)))
                bx = boxes if mode != "each+merged" else boxes + boxes
                masks, conf, c, emb, ms = run(vp, frame, bx, cls)
                union = masks.any(0) if len(masks) else np.zeros_like(focus)
                add = union & ~focus
                key = f"{name} | {mode}" if k > 1 else f"{name} | single"
                a = acc.setdefault(key, {"side": 0, "wrong": 0, "inst": [], "ms": [], "boxes": [], "fpx": np.zeros(Q),
                                         "fcov": np.zeros(Q)})
                a["side"] += int((add & gt).sum())
                a["wrong"] += int((add & ~gt).sum())
                a["inst"].append(len(conf))
                a["ms"].append(ms)
                a["boxes"].append(k)
                for q in range(Q):
                    a["fpx"][q] += (focus & (band == q)).sum()
                    a["fcov"][q] += (cov & (band == q)).sum()
                if mode == "each":
                    if k > 1:
                        sims = emb @ emb.T
                        variety.setdefault(name, []).append(float(sims[np.triu_indices(k, 1)].mean()))
                    for j, b in enumerate(boxes):  # what each box's own class adds
                        side_px = min(b[2] - b[0] + 1, b[3] - b[1] + 1)
                        sz = "largest" if (j == 0 and name[0] in "ABCD") else ("<=36" if side_px <= 36 else
                                                                                 "48" if side_px <= 48 else ">=72")
                        m = masks[c == j].any(0) & ~focus if (c == j).any() else np.zeros_like(focus)
                        s = by_size.setdefault(sz, {"n": 0, "matched": 0, "side": 0, "wrong": 0})
                        s["n"] += 1
                        s["matched"] += int((c == j).any())
                        s["side"] += int((m & gt).sum())
                        s["wrong"] += int((m & ~gt).sum())
                if i + 1 in STILL_FRAMES and mode in ("each", "single") or (i + 1 in STILL_FRAMES and k == 1):
                    v = wash(frame, union | focus, gt)
                    outline(v, gt, WHITE, 1)
                    outline(v, focus, YELLOW, 2)
                    for b in boxes:
                        cv2.rectangle(v, tuple(b[:2]), tuple(b[2:]), (0, 140, 255), 2)
                    header(v, [f"frame {i + 1}  {name}, {k} box{'es' if k > 1 else ''}, {mode if k > 1 else 'single'}",
                               f"adds {int((add & gt).sum()) // 1000}k sidewalk / {int((add & ~gt).sum()) // 1000}k wrong",
                               f"{len(conf)} matches  {ms:.0f} ms"])
                    tiles.append(cv2.resize(v, (EVAL_W // 2, EVAL_H // 2), interpolation=cv2.INTER_AREA))
        if tiles:
            while len(tiles) % 3:
                tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(f"{OUT}/stills/frame_{i + 1:04d}.jpg",
                        np.vstack([np.hstack(tiles[j:j + 3]) for j in range(0, len(tiles), 3)]),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"frame {i + 1}: " + ", ".join(f"{n[0]} {len(b)}" for n, b in sets.items()), flush=True)

    summary = {"sets": {}, "by_box_size": by_size, "variety_mean_pairwise_cos": {k: float(np.mean(v)) for k, v in variety.items()}}
    lines = ["| box set | input | boxes | focus covered (near -> far quarters) | sidewalk / wrong added (Mpx) | precision | "
             "matches | YOLOE ms median / p90 |", "|" + "---|" * 8]
    for key, a in acc.items():
        p = a["side"] / max(a["side"] + a["wrong"], 1)
        cov = a["fcov"] / np.maximum(a["fpx"], 1)
        tot = a["fcov"].sum() / max(a["fpx"].sum(), 1)
        s = {"boxes": round(float(np.mean(a["boxes"])), 1), "coverage": round(float(tot), 3),
             "coverage_bands": [round(float(x), 3) for x in cov], "side_mpx": round(a["side"] / 1e6, 3),
             "wrong_mpx": round(a["wrong"] / 1e6, 3), "precision": round(p, 3),
             "instances": round(float(np.mean(a["inst"])), 1), "ms_median": round(float(np.median(a["ms"])), 1),
             "ms_p90": round(float(np.percentile(a["ms"], 90)), 1)}
        summary["sets"][key] = s
        name, mode = key.split(" | ")
        lines.append(f"| {name} | {mode} | {s['boxes']} | {100 * tot:.0f}% ({' / '.join(f'{100 * x:.0f}' for x in cov)}) | "
                     f"{s['side_mpx']:.3f} / {s['wrong_mpx']:.3f} | {p:.2f} | {s['instances']} | "
                     f"{s['ms_median']} / {s['ms_p90']} |")
    size_lines = ["| box size (each mode) | boxes | matched on its own | sidewalk / wrong added by its class (kpx per box) | "
                  "precision |", "|---|---|---|---|---|"]
    for sz in ("largest", ">=72", "48", "<=36"):
        s = by_size.get(sz)
        if s:
            size_lines.append(f"| {sz} | {s['n']} | {100 * s['matched'] / s['n']:.0f}% | {s['side'] / s['n'] / 1e3:.1f} / "
                              f"{s['wrong'] / s['n'] / 1e3:.1f} | {s['side'] / max(s['side'] + s['wrong'], 1):.2f} |")
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
    open(f"{OUT}/table.md", "w").write("\n".join(lines) + "\n")
    open(f"{OUT}/by_box_size.md", "w").write("\n".join(size_lines) + "\n")
    print("\n".join(lines))
    print()
    print("\n".join(size_lines))
    print("variety (mean pairwise cosine of per-box embeddings):", summary["variety_mean_pairwise_cos"])


if __name__ == "__main__":
    main()
