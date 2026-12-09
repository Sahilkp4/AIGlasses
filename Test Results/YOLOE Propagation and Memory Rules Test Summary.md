# YOLOE Propagation, Prompt Boxes and Memory Rules: Summary

**Date:** November 27, 2026

**Goal:** maximise the correct sidewalk YOLOE adds beyond SegFormer's focus area, while keeping road out of the walkable area.

**Outcome:** three logic changes were adopted (Sections 3 and 20). Every other idea was tested and **not taken forward**:
- **Adopted: no 4-connectivity filter.** YOLOE now always propagates: every kept match is added to SegFormer's focus area (the baseline), connected to it or not. The obstacle cut removes only YOLOE pixels inside confirmed obstacle boxes.
- **Adopted later the same day (Section 20):** the SegFormer veto (non-walkable > 0.8) now covers **every YOLOE match**, the frame's own box included, and the memory is a **sliding window of the last 8 embeddings** (gated; not updated on frames with no focus area) instead of the novelty bank.
- **Kept as is:** the inside prompt box at confidence 0.05 and the veto threshold 0.8.
- **Not taken forward:**
  - multi-box prompting;
  - grid-anchored boxes;
  - overriding or relaxing the veto;
  - forget rules (time-to-live; a sliding window *without* the veto, Section 17);
  - a cosine-based veto;
  - combinations of fresh-only memory, a similarity filter and a tiered "close-match" veto.

  Their options were removed from the code on Nov 27, when it was reduced to the adopted logic (see [Options added during testing](#options-added-during-testing-removed-nov-27)).

**Full pipeline, walk A frames 1–600, every frame:**

| | IoU | Precision | Correct / wrong added (Mpx) | Routes ok / unsafe / no path |
|---|---|---|---|---|
| No connectivity filter, novelty memory, veto on memory only (Sections 3–19) | 0.841 | 0.936 | 5.56 / 1.97 | 373 / 52 / 94 |
| **Current: + veto on every match, sliding window of 8 (Section 20)** | **0.846** | **0.960** | 4.83 / **0.81** | 369 / 46 / 90 |

These numbers come from the every-frame evaluation (`eval_yoloe_multibox.py`), not the live 2-fps run in [YOLOE Embedding Memory Test Summary.md](YOLOE%20Embedding%20Memory%20Test%20Summary.md), so they are not directly comparable to the live scores (0.809 before, 0.821 now).

**Main lessons:**
1. **The SegFormer veto is the only rule that keeps memory off road.** Without it, memory adds 24 Mpx of wrong pixels over the walk, about 12× today. Forgetting, age windows and cosine rules all failed to replace it.
2. **The road errors come from good embeddings of real sidewalk, used on a later surface.** 87% come from a previous surface, mostly the first crossing's kerbs and islands. Their cosine to the current frame does not separate them from helpful entries.
3. **The cost of the veto is the brick lane on frames 1–100,** which SegFormer calls road (most of it at non-walkable 0.8–0.99). That accounts for about half of the 0.92 Mpx of real sidewalk the veto removes over the walk.
4. **More prompt boxes give only small gains** (+4–9% correct sidewalk on frames 1–100), because memory already finds most of what they would. Boxes can only sit inside the focus area, so they can never sample the lane SegFormer calls road.

## What was tested, in order

| # | Test | Frames | Result | Kept? |
|---|---|---|---|---|
| 1 | Correct sidewalk added: current vs the old bounding-box run | 1–600 | Current adds 12% less correct (4.67 vs 5.33 Mpx) but 70% less wrong (1.42 vs 4.81) | Led to the tests below |
| 2 | Does YOLOE propagate on frames with no prompt box? | – | Before Section 3: only when there is some focus area. Since: memory's vetoed matches are added on frames with no focus area too (kept, user's choice) | – |
| 3 | **Drop the 4-connectivity filter** | 1–100 | IoU 0.807 → 0.811; correct added +4% | **Yes** |
| 4 | Veto audit: what the veto removes | 1–600 | 0.92 Mpx sidewalk vs 30.98 Mpx non-sidewalk (97% correct) | Veto kept |
| 5 | Let YOLOE override the veto (by YOLOE confidence, or a higher SegFormer threshold) | 1–600 | Every option lets as much or more road through as sidewalk recovered | No |
| 6 | Multi-box prompts: count, cost, merged vs separate | 32–40 | No box limit; merged loses variety; 4 merged boxes find 85% more than 1 (no memory) | – |
| 7 | Box size study | 40 (~470 boxes) | Boxes < 72 px are unreliable; YOLOE input 640 best | – |
| 8 | Box placement coverage | 35 | Overlapping boxes ≥ 72 px cover 77% (60% of far quarter) in 3 ms | – |
| 9 | Box sets × separate / merged (no memory) | 40 | Small boxes only work merged; large boxes work separately | – |
| 10 | Box strategies in the full pipeline | 1–100 | hybrid / large +8–9% correct, mixed +4%; more wrong pixels and up to +48 ms | No |
| 11 | Grid-anchored boxes | 1–100 | No change (IoU 0.811 → 0.812) | No |
| 12 | Frames 36–41: why the lane is lost after frame 37 | 36–41 | Veto on memory matches, class competition, prompt box turns into a wide strip | Explained |
| 13 | Memory not vetoed | 1–600 | Lane recovered (0.83 → 0.91), but IoU 0.841 → 0.596, wrong 1.97 → 24.2 Mpx | No |
| 14 | Where the road errors come from; SegFormer confidence on them | 1–600 | Memory, from earlier surfaces; later road is non-walkable ≈ 1.000 | – |
| 15 | Surface cosine: same vs different surface | 1–600 | 0.77 vs 0.68, heavy overlap; sidewalk vs road 0.45–0.50 | – |
| 16 | Forget unused embeddings (time-to-live), no veto | 1–600 | 20–33 Mpx wrong | No |
| 17 | Sliding window (age limit), no veto | 1–600 | Best (10 frames): IoU 0.768, 6.45 Mpx wrong | No |
| 18 | Cosine veto instead of SegFormer veto | 1–600 | Best (< 0.80): IoU 0.739, 6.41 Mpx wrong, fewer correct | No |
| 19 | Combinations: fresh + similarity filter + close-match veto (SegFormer < 0.9) | 1–600 | Best: close-match at cos ≥ 0.85, +0.11 Mpx correct / +0.05 wrong; the rest lose sidewalk | No |
| 20 | Veto on every YOLOE match, then a sliding window of 8 (with the veto) | 1–600 | Own-box road 0.71 → 0.09 Mpx; wrong 1.97 → 1.20 → 0.81 Mpx; IoU 0.841 → 0.850 → 0.846 | **Yes** |

## 1. Correct sidewalk added: current vs old
`runs/sidewalk_yoloe_boxcut` (bounding box at 0.25, no memory) against the inside box at 0.05 with memory and veto. Both were measured through the full pipeline, frames 1–600, with the 4-connectivity filter still on.

| | Old | Current (then) |
|---|---|---|
| Correct sidewalk added | **5.33 Mpx** | 4.67 Mpx (3.58 from memory) |
| Wrong pixels added | 4.81 Mpx | **1.42 Mpx** |
| Share of the 10.75 Mpx of labelled sidewalk outside the focus area recovered | **50%** | 43% |

Of the 1.71 Mpx only the old run adds:
- 62% is never matched by the current pipeline (the brick lane on frames 1–100: the bounding box covered the whole lane);
- 33% is removed by the veto (SegFormer calls the lane road).

Settings had been chosen by IoU and precision, not by correct sidewalk added. From here on, **correct sidewalk added** (with wrong pixels as a limit) was the main measure.

## 2. Propagation without a prompt box
| Case | YOLOE runs? | Propagates? |
|---|---|---|
| Focus area exists but is too small or thin for a box | Yes, stored embeddings only | Yes (veto applies) |
| No focus area (crossings on walk A; Aria 1:50) | Yes, stored embeddings only | Before Nov 27: no (nothing to connect to). Since the no-connectivity change: **yes**, the vetoed memory matches are added (kept on Nov 27, user's choice) |
| No box and empty memory | No | No |

## 3. No 4-connectivity filter (adopted)
**Change:** expansion = SegFormer's focus area ∪ every kept YOLOE match, after the veto. This applies with memory and with `--no-yoloe-memory`. The obstacle cut now removes only YOLOE pixels **inside** confirmed obstacle boxes, so sidewalk beyond an obstacle is kept.

| Frames 1–100, full pipeline | IoU | P | R | Correct / wrong added (Mpx) | Routes ok / unsafe / no path |
|---|---|---|---|---|---|
| SegFormer only | 0.701 | 0.975 | 0.714 | – | – |
| Connected to the focus area (before) | 0.807 | 0.969 | 0.828 | 1.534 / 0.106 | 81 / 16 / 3 |
| **No connectivity filter (now)** | **0.811** | 0.969 | **0.833** | **1.600 / 0.108** | 80 / 18 / 2 |

- **Frame 26 (IoU 0.20 → 0.62):** the matched near sidewalk survives. The false 492×163 obstacle box was not confirmed in this run.
- **Frame 61 (0.62 → 0.69):** a correct patch separated from the focus area by a lane marking is now added.
- **Over all 600 frames** (with the veto): correct added 4.67 → 5.56 Mpx, wrong 1.42 → 1.97 Mpx.
- **Frames 1–100 have no no-focus frames.** All 43 lie in the crossings (frames 349–496).

Overlays:
- `runs/sidewalk_noconnect_first100/overlay_walkA.mp4`;
- the same with the tracking grid: `runs/sidewalk_noconnect_first100_grid/` (the new `simulate_sidewalk.py --grid` option);
- before/after stills: `runs/yoloe_noconnect_stills/`.

## 4. Veto audit
**How the veto works:**
- `SidewalkNavigator.veto_mask` sums SegFormer's probabilities for every class except sidewalk and path, at 1/4 resolution, nearest-upsampled.
- Pixels above 0.8 may not be added by **memory matches** (and further boxes, when used).
- This frame's largest box and SegFormer's focus area are never vetoed.

| Frames 1–600 | Mpx |
|---|---|
| All labelled sidewalk | 47.94 |
| Labelled sidewalk outside the focus area | 10.75 |
| …of which SegFormer gives non-walkable > 0.8 (the most the veto could cost) | 2.42 |
| **Labelled sidewalk memory matched that the veto removed** | **0.92** (8.6% of what YOLOE could add) |
| **Non-sidewalk memory matched that the veto removed** | **30.98** |

- **What SegFormer calls the pixels the veto removes:** the removed sidewalk is 86% road; the removed non-sidewalk is 98% road.
- **By frame range:**

  | Frames | 1–100 | 101–200 | 201–300 | 301–400 | 401–500 | 501–600 |
  |---|---|---|---|---|---|---|
  | Sidewalk removed (Mpx) | **0.42** | 0.22 | 0.06 | 0.01 | 0.06 | 0.14 |
  | Non-sidewalk removed (Mpx) | 0.13 | 0.81 | 1.23 | 7.00 | 11.19 | 10.62 |

  Almost half the lost sidewalk is the brick lane on frames 1–100.
- **The veto practically never touches pixels SegFormer calls walkable:** 1 px on frames 36–41. Its blocky 1/4-resolution edges reach a few hundred pixels with walkable probability 0.2–0.54.

The audit is in `runs/yoloe_veto_audit.json`.

## 5. Letting YOLOE override the veto (pixel-level estimates)
**A. Memory matches above YOLOE confidence c go through the veto:**

| c ≥ | 0.05 (veto off) | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|
| Sidewalk recovered (Mpx) | +0.92 | +0.52 | +0.22 | +0.10 | +0.01 |
| Non-sidewalk added (Mpx) | +30.98 | +21.61 | +13.12 | +8.97 | +2.58 |

YOLOE's most confident memory matches are almost all road.

**B. Veto only above SegFormer non-walkable t:**

| t | 0.9 | 0.95 | 0.99 | 0.999 |
|---|---|---|---|---|
| Sidewalk recovered (Mpx) | +0.37 | +0.59 | +0.83 | +0.91 |
| Non-sidewalk added (Mpx) | +0.41 | +0.83 | +1.92 | +3.93 |

**SegFormer's confidence is the better dial, but each extra sidewalk pixel costs about 1–2 wrong ones.** Not taken forward; the user kept the veto at 0.8. These figures are in `runs/yoloe_veto_override.json`. They count only the vetoed pixels, with no knock-on effects.

## 6. Multiple prompt boxes: what YOLOE accepts, cost, merging
**What YOLOE accepts:**
- Any number of boxes per frame. The head sets its class count from the embeddings on every pass (`head.py:1312`); the only cap is 300 matches (`max_det`).
- Boxes sharing a class are OR-ed into one prompt region and give one embedding. Separate classes give one embedding each.

**Cost** (40 frames, every 15th; greedy non-overlapping boxes; no veto):

| Prompt | YOLOE ms | Matches | Sidewalk / wrong added (Mpx) |
|---|---|---|---|
| 1 box | 23 | 7 | 0.21 / 0.10 |
| 1 box + 8 memory | 34 | 14 | 0.37 / 0.38 |
| 4 boxes, one class | 35 | 17 | **0.39 / 0.17** |
| 4 boxes, own class each | 44 | 23 | 0.28 / 0.13 |
| 4 boxes each + 8 memory | 46 | 28 | 0.42 / 0.41 |

The cost follows the number of matches (mask post-processing), not the number of embeddings.

**Merging loses variety** (32 frames with ≥ 2 boxes):
- Separate box embeddings have a mean cosine of 0.49 to each other.
- The merged embedding has cosine **0.90** to the largest box, against 0.66 / 0.64 / 0.56 to boxes 2–4. The largest box dominates SAVPE's pooling.

**Coverage** (greedy boxes ≥ 16 px):
- 1 / 2 / 4 / 8 / 16 / 64 boxes cover 47 / 62 / 74 / 82 / 87 / 89% of the focus area.
- Far half: 32% with 1 box, 75% with 8.
- Boxes banded by tracking-grid row cover less, because the focus area barely reaches row R2.

Output: `runs/yoloe_multibox/`.

## 7. Box size
`eval_yoloe_box_size.py`, `runs/yoloe_box_size/`. Square boxes fully inside the focus area, each used alone (no memory, conf 0.05), 40 frames:

| Box | Boxes | Matched anything | Top conf | Sidewalk / wrong added per box (kpx) | Precision of additions | Cosine to today's box |
|---|---|---|---|---|---|---|
| Largest rectangle (today) | 37 | 86% | 0.23 | 5.6 / 2.6 | 0.68 | 1.00 |
| 12 px (1 prompt cell) | 139 | 14% | 0.02 | 0.1 / 0.3 | 0.30 | 0.31 |
| 24 px | 130 | 44% | 0.07 | 0.3 / 0.4 | 0.40 | 0.40 |
| 36 px | 116 | 61% | 0.11 | 0.4 / 0.4 | 0.49 | 0.41 |
| 48 px | 99 | 67% | 0.10 | 0.3 / 0.5 | 0.39 | 0.44 |
| **72 px (6 cells)** | 75 | 80% | 0.13 | 1.2 / 0.3 | **0.80** | 0.52 |
| 96 px | 49 | 90% | 0.17 | 2.7 / 0.6 | 0.81 | 0.59 |
| 144 px | 16 | 100% | 0.28 | 5.9 / 1.3 | 0.82 | 0.71 |

**Why 72 px:**

| Step | Size |
|---|---|
| Camera / dataset frame | 3840×2160 |
| Pipeline frame | 960×540 |
| SegFormer input | 512×512 (squashed); its 128×128 output makes the focus area's edges ragged (≈ 7.5 × 4.2 px blocks) |
| YOLOE input | letterboxed to 640×360 |

- YOLOE reads the prompt at 1/8, so one prompt cell is about 12 frame px.
- Its deepest features come from a 32-px grid (48 frame px), so a 72-px box is only 1.5 × 1.5 deep cells.

**A larger YOLOE input does not help** (30 frames):

| YOLOE input | 72 px precision | 96 px precision | ms |
|---|---|---|---|
| **640** | **0.86** | **0.89** | 22–28 |
| 960 | 0.58 | 0.65 | 30–33 |
| 1280 (1920×1080 frame) | 0.57 | 0.73 | 47–51 |

## 8. Box placement
| Placement | Boxes | Focus covered | Near → far quarters | CPU |
|---|---|---|---|---|
| Today (1 box) | 1 | 47% | far half 32% | 7 ms |
| Greedy, no overlap, ≥ 72×72 area | 2.4 | 69% | 77 / 72 / 64 / 37% | 38 ms |
| **Overlapping, ≥ 72 px, up to 16** (`cover_boxes`) | 8.6 | **77%** | 78 / 82 / 76 / **60%** | **3 ms** |
| Ceiling (any 72-px square) | – | 90% | 93 / 90 / 87 / 78% | – |

73% of what stays uncovered lies within 18 px of the focus area's edge, where no 72-px box fits.

## 9. Box sets × separate / merged (no memory, no veto, 40 frames)
`eval_yoloe_box_strategy.py`, `runs/yoloe_box_strategy/`.

| Box set | Boxes | Focus covered (near → far) | Input | Sidewalk / wrong (Mpx) | Precision | YOLOE ms |
|---|---|---|---|---|---|---|
| A largest only | 1 | 48% (59/63/27/0) | – | 0.208 / 0.098 | 0.68 | 36 |
| B largest + ≥ 72-px fill | 8.3 | 79% (80/84/78/61) | **separate** | 0.319 / 0.166 | 0.66 | 65 |
| | | | merged | 0.294 / 0.189 | 0.61 | 44 |
| | | | both | 0.373 / 0.257 | 0.59 | 67 |
| C largest + 48-px fill | 20.4 | 86% | separate | 0.305 / 0.227 | 0.57 | 72 |
| | | | **merged** | 0.293 / 0.138 | 0.68 | 53 |
| D largest + mixed fill | 21.5 | 90% (92/92/89/79) | separate | 0.369 / 0.228 | 0.62 | 80 |
| | | | merged | 0.405 / 0.260 | 0.61 | 54 |
| | | | both | 0.476 / 0.376 | 0.56 | 88 |
| E 48-px tiles | 23 | 63% | separate | 0.171 / 0.174 | 0.50 | 78 |
| | | | **merged** | 0.327 / 0.127 | **0.72** | 69 |
| F 36-px tiles | 30 | 52% | separate / merged | 0.24–0.26 / 0.19–0.22 | 0.54–0.56 | 66–79 |

- **Small boxes only work merged.**
- **Large boxes work separately.**
- **"Both" finds the most sidewalk at the lowest precision.**
- **Small boxes add no more variety:** per-box cosine is 0.55–0.60 in every set.

## 10. Box strategies in the full pipeline (frames 1–100)
`--yoloe-boxes`, `eval_yoloe_multibox.py`, `runs/yoloe_multibox_eval/`. Memory was on; the further boxes were vetoed (user's choice), and the largest box stays exempt.

| Boxes | Boxes / frame | IoU | P | Correct / wrong added (Mpx) | Further boxes alone: correct / wrong | Routes ok / unsafe / no path | YOLOE ms mean / p95 |
|---|---|---|---|---|---|---|---|
| largest (today) | 1.0 | 0.811 | 0.969 | 1.600 / 0.108 | – | 80 / 18 / 2 | 69 / 102 |
| large (≥ 72 px, separate) | 9.8 | **0.818** | 0.966 | 1.721 / 0.146 | 0.517 / 0.067 | **82** / 16 / 2 | 105 / 157 |
| hybrid (large separate + small merged) | 26.2 | **0.818** | 0.965 | **1.738** / 0.159 | 0.713 / 0.087 | 80 / 16 / 4 | 117 / 183 |
| mixed (all boxes one class) | 27.2 | 0.816 | 0.969 | 1.669 / 0.114 | 1.040 / 0.080 | **82** / 14 / 4 | 72 / 100 |
| tiles48 (48-px tiles one class) | 24.6 | 0.815 | 0.969 | 1.662 / 0.113 | 0.772 / 0.036 | 79 / 18 / 3 | 96 / 155 |

- **hybrid / large:** +8–9% correct sidewalk, but +35–47% wrong pixels and +36–48 ms.
- **mixed:** +4% correct sidewalk at almost no extra wrong pixels and about +3 ms.
- **Not confirmed on 600 frames.**

Overlays: `runs/yoloe_multibox_overlay/` (`grid_1-100.mp4`, one video per strategy, stills).

## 11. Grid-anchored boxes (frames 1–100)
`--yoloe-boxes grid`: per tracking-grid cell, the largest rectangle through it (not confined to the cell). Output: `runs/yoloe_grid_eval/`.

| | Boxes / frame | IoU | Correct / wrong added (Mpx) | YOLOE ms |
|---|---|---|---|---|
| Largest only | 1.0 | 0.811 | 1.600 / 0.108 | 71 |
| Grid, vetoed | 2.4 | 0.812 | 1.612 / 0.109 | 66 |
| Grid, not vetoed | 2.4 | 0.811 | 1.628 / 0.140 | 61 |

- **No real change.** The focus area sits almost entirely in the bottom grid row, so each cell's box is the same near-field box.
- **No box strategy can sample the far lane:** SegFormer calls it road, so it is not in the focus area.

## 12. Frames 36–41: why the lane is lost after frame 37
Run: `runs/sidewalk_noconnect_first100_grid`.

| Frame | 36 | 37 | 38 | 39 | 40 | 41 |
|---|---|---|---|---|---|---|
| IoU (that run) | 0.931 | 0.928 | 0.816 | 0.824 | 0.795 | 0.838 |
| Prompt box w × h (px) | 340 × 160 | 456 × 160 | 640 × 108 | 608 × 116 | 636 × 100 | 492 × 88 |
| Vetoed px (labelled sidewalk) | 0k | 0k | 25k (18k) | 17k (13k) | 14k (12k) | 1k (1k) |
| Correct added: pipeline / own box alone | 22k / 23k | 19k / 17k | 12k / 17k | 18k / 31k | 12k / 3k | 24k / 8k |

**Causes:**
1. **The far lane is sidewalk SegFormer calls road** (top class road on every vetoed pixel). Memory matches it, using the frame-36/37 embeddings (cosine 0.91–0.94), but memory matches there are vetoed.
2. **Class competition.** YOLOE gives each location to its single best-scoring class. Where a stored embedding outscores this frame's box, the match counts as memory and is vetoed, so the box's own (unvetoed) match is lost. On frame 39 the box alone would add 31k, and the pipeline keeps 18k.
3. **The prompt box changed shape.** On frames 36–37 it was tall (160 px) and reached up the lane. From frame 38 it is a wide, short strip at the user's feet that matches the lane weakly.

**Options proposed, not tested:**
1. Remove overlaps per class, so this frame's box keeps its match.
2. Don't veto where this frame's box alone also matches (needs a second YOLOE pass, about +20 ms).
3. Choose a taller or farther prompt box.

## 13. Memory not vetoed (frames 1–600)
`runs/yoloe_noveto_eval/`.

| | IoU | P | Correct / wrong added (Mpx) | Routes ok / unsafe / no path | 1–100 | 101–200 | 201–300 | 301–400 | 401–500 | 501–600 | Frames 38–40 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Veto 0.8 | **0.841** | **0.936** | 5.56 / **1.97** | 373 / **52** / 94 | 0.807 | **0.884** | **0.889** | **0.578** | **0.552** | **0.773** | 0.83 / 0.83 / 0.82 |
| Not vetoed | 0.596 | 0.634 | 6.34 / 24.21 | 394 / 117 / 73 | **0.831** | 0.855 | 0.807 | 0.434 | 0.351 | 0.346 | **0.91 / 0.90 / 0.91** |

Removing the veto gains 0.79 Mpx of real sidewalk for 22 Mpx of non-sidewalk, about 28 wrong pixels per correct one.

## 14. Where the road errors come from
**With the veto off, almost all wrong pixels come from memory:**

| Frames | Memory adds: sidewalk / not sidewalk (Mpx) | This frame's box adds: not sidewalk |
|---|---|---|
| 1–100 | 1.52 / 0.19 | 0.04 |
| 101–300 | 1.83 / 1.92 | 0.14 |
| 301–600 | 1.71 / **21.09** | 0.83 |

**Where the harmful embeddings came from** (23.2 Mpx attributed):
- **Source surface:** **87% from a previous surface**, 13% from the current one.
- **The embeddings were all real sidewalk:** every one came from a prompt box ≥ 90% labelled sidewalk.
- **Age:** 5% ≤ 10 frames old, 17% 11–50, **60% 51–150**, 18% older.
- **Worst pairs:**
  - crossing 1 → crossing 2 (24%);
  - red brick → crossing 1 (19%);
  - crossing 1 → pink brick (17%);
  - crossing 1 → plaza (11%);
  - plaza → crossing 2 / pink brick (11%).
- **The first crossing's kerbs and islands are the main source.** SegFormer calls them walkable, so they are stored, and later they match grey asphalt.

**SegFormer's non-walkable confidence on memory-matched pixels** (sampled pixels, ≤ 2,000 per frame):

| Pixels | Median | > 0.8 | > 0.9 | > 0.95 | > 0.99 | > 0.999 |
|---|---|---|---|---|---|---|
| Frames 1–100, labelled sidewalk (the lane) | 0.505 | 23% | 15% | 10% | 3% | 0% |
| Frames 1–100, not sidewalk | 0.877 | 60% | 46% | 34% | 16% | 6% |
| Frames 101–300, sidewalk / not sidewalk | 0.351 / 0.971 | 8% / 67% | 4% / 60% | 2% / 54% | 0% / 44% | 0% / 32% |
| Frames 301–600, sidewalk | 0.375 | 10% | 5% | 3% | 1% | 0% |
| **Frames 301–600, not sidewalk** | **1.000** | 89% | 86% | 84% | 78% | 70% |

## 15. Surface cosine
`runs/yoloe_surface_cosine/`. Prompt-box embeddings (≥ 72 px), pairs ≥ 20 frames apart, walk A split into 7 surfaces.

| Comparison | Mean | Median | 10th–90th percentile |
|---|---|---|---|
| Sidewalk, same surface | **0.77** | 0.80 | 0.61 – 0.91 |
| Sidewalk, different surface | **0.68** | 0.71 | 0.52 – 0.82 |
| Road vs road | 0.59 | 0.60 | 0.37 – 0.79 |
| Sidewalk vs road, same stretch | **0.45** | 0.45 | 0.30 – 0.60 |
| Sidewalk vs road, any stretch | 0.50 | 0.50 | 0.30 – 0.68 |

**Within-surface cosine:**

| Surface | Frames | Within | vs road, same stretch |
|---|---|---|---|
| S1 grey brick lane | 1–120 | **0.85** | 0.36 |
| S2 grey brick + red band | 121–200 | 0.75 | 0.44 |
| S3 red brick, tree-lined | 201–310 | 0.69 | 0.46 |
| S4 crossing 1 | 321–440 | 0.74 | 0.50 |
| S5 grey-paver plaza | 441–490 | 0.66 | 0.50 |
| S6 crossing 2 | 501–540 | – | 0.46 |
| S7 pink brick + tactile strip | 541–600 | **0.84** | 0.45 |

- **Same and different surfaces overlap heavily,** so a cosine threshold cannot reliably say "same surface".
- **Shade varies an embedding about as much as surface type does** (S3 is 0.69 within itself, 0.70 to S7).
- **S1 vs S4 is 0.72:** grey brick and grey concrete look alike to YOLOE.

## 16–19. Memory rules in place of, or alongside, the SegFormer veto (frames 1–600)
`eval_yoloe_multibox.py --variant`. Output: `runs/yoloe_ttl_eval/`, `runs/yoloe_age_cos_eval/`, `runs/yoloe_combo_eval/`.

**Rules tested:**
- **Time-to-live** (`--yoloe-memory-ttl N --yoloe-memory-ttl-use added|focus`): forget an entry not *used* for N frames. "Used" means it added pixels (`added`), or it still matched inside SegFormer's focus area (`focus`).
- **Sliding window** (`--yoloe-memory-max-age N`): forget an entry not stored or refreshed in the last N frames, used or not.
- **Cosine veto / similarity filter** (`--yoloe-memory-use relevant --yoloe-memory-rel-cos c`): drop matches of stored entries with cosine < c to this frame's embedding.
- **Close-match (tiered) veto** (`--yoloe-memory-close-cos c --yoloe-memory-close-prob 0.9`): a stored entry with cosine ≥ c to this frame's embedding may add pixels up to SegFormer non-walkable 0.9. The others keep the 0.8 limit.

**Results** (memory-only columns are the pixels only memory added):

| Variant | IoU | P | Correct / wrong added (Mpx) | Memory only: correct / wrong | Routes ok / unsafe / no path |
|---|---|---|---|---|---|
| **Veto 0.8 (today)** | **0.841** | **0.936** | **5.56 / 1.97** | 4.21 / 0.97 | 373 / 52 / 94 |
| No veto, keep all | 0.596 | 0.634 | 6.34 / 24.21 | 5.06 / 23.20 | 394 / 117 / 73 |
| **16. Time-to-live** | | | | | |
| No veto, unused > 10 (added) | 0.532 | 0.560 | 6.51 / 33.33 | 5.27 / 32.47 | 423 / 122 / 53 |
| No veto, unused > 10 (focus) | 0.633 | 0.676 | 6.38 / 19.90 | 5.03 / 18.81 | 397 / 81 / 60 |
| No veto, unused > 30 (focus) | 0.535 | 0.566 | 6.37 / 32.51 | 5.07 / 31.66 | 424 / 121 / 53 |
| Veto 0.8 + unused > 10 (focus) | 0.841 | 0.938 | 5.51 / 1.90 | 4.13 / 0.76 | 381 / 48 / 89 |
| **17. Sliding window, no veto** | | | | | |
| 10 frames | 0.768 | 0.852 | 5.29 / 6.45 | 3.64 / 5.04 | 370 / 69 / 80 |
| 25 frames | 0.720 | 0.784 | 5.88 / 10.91 | 4.47 / 9.71 | 382 / 83 / 72 |
| 50 frames | 0.659 | 0.711 | 6.00 / 16.63 | 4.61 / 15.54 | 388 / 104 / 67 |
| 100 frames | 0.594 | 0.631 | 6.38 / 24.49 | 5.12 / 23.46 | 399 / 119 / 68 |
| **18. Cosine veto instead of SegFormer** | | | | | |
| cos < 0.70 | 0.721 | 0.804 | 4.74 / 9.26 | 3.50 / 8.16 | 360 / 72 / 111 |
| cos < 0.80 | 0.739 | 0.848 | 3.68 / 6.41 | 2.39 / 5.30 | 348 / 60 / 129 |
| cos < 0.85 | 0.722 | 0.839 | 3.01 / 6.80 | 1.72 / 5.70 | 347 / 58 / 132 |
| cos < 0.90 | 0.716 | 0.842 | 2.45 / 6.51 | 1.08 / 5.25 | 344 / 61 / 129 |
| **19. Combinations (SegFormer veto 0.8 kept unless stated)** | | | | | |
| Close-match, cos ≥ 0.85 | **0.842** | 0.935 | **5.67** / 2.02 | 4.32 / 1.02 | 373 / 51 / 95 |
| Close-match, cos ≥ 0.90 | 0.842 | 0.936 | 5.63 / 2.00 | 4.28 / 0.99 | 373 / 52 / 94 |
| Close-match, cos ≥ 0.95 | 0.841 | 0.936 | 5.57 / 1.98 | 4.22 / 0.97 | 373 / 51 / 95 |
| Window 25 + close-match 0.90 | 0.836 | 0.939 | 5.21 / 1.81 | 3.80 / 0.58 | 373 / 46 / 91 |
| Window 50 + close-match 0.90 | 0.839 | 0.939 | 5.35 / 1.82 | 3.97 / 0.72 | 370 / 52 / 96 |
| Filter ≥ 0.70 + close-match 0.90 | 0.820 | 0.942 | 4.21 / 1.60 | 2.90 / 0.47 | 359 / 40 / 99 |
| Window 25 + filter 0.70 + close-match 0.90 | 0.819 | 0.941 | 4.18 / 1.64 | 2.77 / 0.40 | 354 / 44 / 100 |
| Window 25 + filter 0.70 | 0.818 | 0.942 | 4.10 / 1.60 | 2.69 / 0.37 | 354 / 44 / 100 |
| Window 50 + filter 0.70 | 0.819 | 0.944 | 4.10 / 1.52 | 2.78 / 0.42 | 357 / 40 / 102 |
| Window 25 + filter 0.80 + close-match 0.90 | 0.805 | 0.941 | 3.45 / 1.59 | 2.00 / 0.30 | 351 / 38 / 109 |
| No veto, window 10 + filter 0.80 | 0.791 | 0.916 | 3.67 / 2.81 | 2.01 / 1.40 | 348 / 44 / 111 |

**Mean IoU per 100 frames (the best of each group):**

| Variant | 1–100 | 101–200 | 201–300 | 301–400 | 401–500 | 501–600 | Frames 38–41 |
|---|---|---|---|---|---|---|---|
| Veto 0.8 (today) | 0.807 | 0.884 | **0.889** | **0.578** | **0.552** | 0.773 | 0.83 0.83 0.82 0.87 |
| No veto, unused > 10 (focus) | **0.835** | 0.849 | 0.796 | 0.514 | 0.383 | 0.359 | 0.87–0.91 |
| No veto, window 10 | 0.819 | 0.873 | 0.860 | 0.543 | 0.413 | 0.706 | **0.91 0.90 0.90** 0.75 |
| Cosine veto < 0.80 | 0.807 | 0.859 | 0.806 | 0.533 | 0.446 | 0.729 | **0.91 0.90 0.91** 0.86 |
| Close-match, cos ≥ 0.85 | 0.812 | **0.885** | **0.889** | 0.577 | **0.552** | **0.774** | 0.85 0.83 0.86 0.87 |
| Window 50 + close-match 0.90 | 0.804 | 0.883 | 0.885 | 0.575 | 0.542 | 0.770 | 0.85 0.83 0.82 0.87 |
| Filter ≥ 0.70 + close-match 0.90 | 0.800 | 0.868 | 0.851 | 0.554 | 0.487 | 0.755 | 0.85 0.83 0.82 0.85 |
| No veto, window 10 + filter 0.80 | 0.800 | 0.858 | 0.816 | 0.538 | 0.454 | 0.732 | 0.91 0.90 0.90 0.75 |

**Why none replaces the SegFormer veto:**
- **Time-to-live:** a matching entry counts as "used" when it matches road, so the bad entries stay. Freed slots refill faster, which made it worse (33 Mpx wrong).
- **Sliding window:** shorter windows help steadily, but even 10 frames gives 3.3× today's wrong pixels. Kerb and island embeddings stored a few frames earlier already match the asphalt beside them. It also throws away the variety the memory exists to keep.
- **Cosine veto:** it removes good matches as well as bad ones (correct 5.56 → 2.5–4.7 Mpx) while wrong stays 6.4–9.3 Mpx, because same- and different-surface cosines overlap (Section 15). "No path" rises from 94 to 111–132.

**With the SegFormer veto kept:**
- **Close-match veto:** the only rule that adds correct sidewalk at no real cost: +0.11 Mpx correct for +0.05 wrong at cos ≥ 0.85, with the same IoU and routes. Few stored entries are that close to the current frame, so the gain is small. The lane is mostly above 0.9 non-walkable, so it is barely recovered (frames 38–40: 0.83 / 0.83 / 0.82 → 0.85 / 0.83 / 0.86).
- **Fresh-only (window 25–50):** cuts memory's wrong pixels by 25–40% but loses 0.2–0.35 Mpx of correct sidewalk.
- **Similarity filter:** the cleanest output (1.5–1.6 Mpx wrong, the fewest unsafe routes) but loses about 1.4 Mpx of correct sidewalk: IoU 0.82, "no path" 99–109.
- **The time-to-live with the veto** was also a small plus (381 ok routes, 1.90 Mpx wrong) but loses 0.05 Mpx of correct sidewalk.

**Decision (user, Nov 27): none of these move forward.** The memory stayed: novelty bank, 8 entries, add < 0.9, use all, non-walkable veto 0.8. Later that day the memory was changed to a sliding window *with* the veto, and the veto extended to the frame's own box (Section 20).

## 20. Veto on every YOLOE match, then a sliding window (adopted Nov 27, frames 1–600)
`eval_yoloe_multibox.py`, `runs/yoloe_veto_all_eval/`, `runs/yoloe_window8_eval/`. The labelled-road split (`road` polygons in the labels) is in `runs/own_box_road*.npy`.

| | IoU | P | Correct / wrong added (Mpx) | Road added: box / memory (Mpx) | Box frames with > 5k px road | Routes ok / unsafe / no path |
|---|---|---|---|---|---|---|
| Novelty bank, own box exempt from the veto | 0.841 | 0.936 | 5.56 / 1.97 | 0.71 / 0.46 | 19 (worst: frame 440, 91k px) | 373 / 52 / 94 |
| **Veto on every match** | **0.850** | 0.952 | 5.39 / 1.20 | 0.09 / 0.46 | 1 | 373 / 47 / 99 |
| **+ sliding window of 8, not updated without a focus area (current)** | 0.846 | **0.960** | 4.83 / **0.81** | 0.11 / **0.19** | 1 | 369 / **46** / **90** |

- **The frame's own box was the largest single source of road** once memory was vetoed. Its matches on the crossings and plaza (frames 401–600) covered asphalt next to the box. 87% of that road was above the veto.
- **The road YOLOE still adds sits below SegFormer's 0.8 non-walkable threshold,** so no veto at 0.8 removes it.
- **Window vs novelty bank** (both with the full veto): wrong pixels −32%, memory road −59%, but −0.56 Mpx correct sidewalk.

  | Mean IoU per 100 frames | 1–100 | 101–200 | 201–300 | 301–400 | 401–500 | 501–600 | Frames 38–41 |
  |---|---|---|---|---|---|---|---|
  | Veto on every match, novelty bank | 0.801 | 0.885 | 0.893 | 0.586 | 0.584 | 0.788 | 0.83 0.82 0.82 0.85 |
  | + sliding window of 8 | 0.793 | 0.883 | 0.885 | 0.586 | 0.554 | 0.780 | 0.83 0.82 0.82 0.74 |

## Options added during testing (removed Nov 27)
These were removed when the code was reduced to the adopted logic; the scripts that used them are `*_RETIRED.py`. Only `simulate_sidewalk.py --grid` remains.

| Option | What it did |
|---|---|
| `--yoloe-boxes largest\|large\|hybrid\|mixed\|tiles48\|grid` | Prompt box strategy (default `largest`, the single box) |
| `--yoloe-boxes-veto` / `--no-yoloe-boxes-veto` | Veto the further boxes' matches too (default on) |
| `--yoloe-memory-ttl N`, `--yoloe-memory-ttl-use added\|focus` | Forget entries not used for N frames |
| `--yoloe-memory-max-age N` | Sliding window: forget entries not stored or refreshed in the last N frames |
| `--yoloe-memory-close-cos c`, `--yoloe-memory-close-prob p` | Tiered veto: entries with cosine ≥ c to the frame's own embedding are vetoed only above p (0.9) |
| `simulate_sidewalk.py --grid` | Draw the feature-tracking grid on the overlay video (display only) |

## Open options not tested
- **Keep pixels this frame's own box also matches** (options 1 and 2 in Section 12). This is the narrowest fix for the lane: memory still cannot add road on its own.
- **A full-pipeline run at veto 0.95 / 0.99** (now `--yoloe-veto-prob`). So far there are only pixel-level estimates (Section 5). On the Aria video, 32–80% of the walkway is above 0.99 non-walkable, so this would recover only part of it there.
- **hybrid / large / mixed boxes on all 600 frames.**
- **Storing per-box embeddings in memory.**

## Method
- **Data and labels:**
  - Data: dataset_flip walk A, frames 1–600 only, at 960×540.
  - Labels: `eval_sidewalk.gt_mask` (sidewalk polygons minus occluders).
- **Hardware:** Apple M5 (MPS), system Python 3.9, ultralytics 8.4.174.
- **Full-pipeline tests** (`eval_yoloe_multibox.py`) ran every frame in order with `sidewalk_system` defaults plus the variant's options (`eval_yoloe_embeddings_pipeline.default_pipeline`).
- **Metrics:**
  - **IoU / P / R:** pooled over pixels of the final focus area.
  - **Correct / wrong added:** pixels in the final focus area but outside SegFormer's focus area, labelled sidewalk or not.
  - **Routes:** navigation's status per frame.
- **The box studies (Sections 6–9)** ran YOLOE alone on 30–40 sampled frames (every 15th) with no memory or veto.
- **Sections 5 and 14** are pixel-level estimates from one run, with no knock-on effects through the checks, tracking or what memory stores.

| Output | Where |
|---|---|
| Old vs current correct-added comparison | `runs/sidewalk_yoloe_boxcut/`, `runs/sidewalk_yoloe_memory/` |
| No-connectivity scores, overlays | `runs/yoloe_noconnect_score_*.npz`, `runs/sidewalk_noconnect_first100*/`, `runs/yoloe_noconnect_stills/` |
| Veto audit and override estimates | `runs/yoloe_veto_audit.json`, `runs/yoloe_veto_override.json` |
| Multi-box benchmark | `runs/yoloe_multibox/` |
| Box size | `runs/yoloe_box_size/` |
| Box sets | `runs/yoloe_box_strategy/` |
| Box strategies, full pipeline + overlays | `runs/yoloe_multibox_eval/`, `runs/yoloe_multibox_overlay/` |
| Grid boxes | `runs/yoloe_grid_eval/` |
| No veto | `runs/yoloe_noveto_eval/` |
| Surface cosine | `runs/yoloe_surface_cosine/` |
| Time-to-live, sliding window / cosine veto, combinations | `runs/yoloe_ttl_eval/`, `runs/yoloe_age_cos_eval/`, `runs/yoloe_combo_eval/` |
| Scripts | `eval_yoloe_box_size.py`, `eval_yoloe_box_strategy.py`, `eval_yoloe_multibox.py`, `render_yoloe_memory.py` |
