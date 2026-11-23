# SAM 2 Prompt Tests: Summary

**Date:** November 21, 2026

**Outcome:** The SAM 2 expansion now earns its place. Its job is to **recover sidewalk SegFormer missed**, and the new default prompting does that without adding more wrong ground than correct ground. On dataset_flip walk A (frames 1–600, full pipeline, live at 2 FPS):

| | IoU | P | R | Near-field coverage | Latency (mean) |
|---|---|---|---|---|---|
| SAM off | 0.821 | 0.943 | 0.864 | 90.0% | 82 ms |
| Earlier SAM default | 0.786 | 0.853 | 0.910 | 94.1% | 227 ms |
| **Current SAM default** | **0.823** | 0.920 | 0.886 | 91.5% | 220 ms |

- **Accuracy:** the earlier default *lowered* IoU by 0.035 because it added about three wrong pixels for every one it recovered. The current default is slightly above SAM off. Offline it recovers 23% of the sidewalk SegFormer misses, at about one wrong pixel per recovered pixel.
- **Cost:** SAM takes 132 ms per frame (p95 137 ms), plus 10 ms for the flag cut-off. There are no dropped frames at 2 FPS.
- **Main open problems:**
  - About one wrong pixel is still added per recovered one.
  - On the HoloLens window, SegFormer often labels the ground right under the wearer as road. SAM does not recover it, because none of its prompts reach that patch.

## Current system: how SAM 2 works now

SAM 2 runs once per frame, right after SegFormer and before the Sobel and colour checks, feature tracking and navigation. All later stages use the expanded focus area. The code is in `sam_expand.py`, wired in through `SidewalkNavigator.process` and the `--sam-*` options in `sidewalk_system.py`. Those options are shared with `simulate_sidewalk.py` and `navigation.py`.

| Step | What it does | Default (constant in `sam_expand.py`) |
|---|---|---|
| 0. Focus area | The largest 4-connected region SegFormer labels sidewalk or path. SAM is anchored to it. | — |
| 1. Box prompt | The largest axis-aligned rectangle lying **entirely inside** the focus area (`inscribed_box`). It is searched on 4×4 px cells that must be wholly focus, so it never covers holes, road or cars. | `BOX = "inside"` |
| 2. Positive points | Up to 16, only on focus pixels whose summed sidewalk + path softmax is above 0.95. They are spread on a 4×4 grid over that region, each at the spot deepest inside it (15 px erosion). | `N_POS = 16`, `POS_PROB = 0.95` |
| 3. Negative points | Up to 8, only on pixels whose summed softmax over **every non-walkable class** is above 0.95. They go only in **feature-tracking grid columns** (25% / 50% / 25% of the width, `feature_tracking.column_lefts`) that hold no focus area, no positive point and no part of the box (`negative_zone`). When the focus area touches every column, SAM gets no negatives. | `N_NEG = 8`, `NEG_CLASSES = ("non-walkable",)`, `ROAD_PROB = 0.95`, `NEG_ZONE = "columns"` |
| 4. SAM 2 | `facebook/sam2.1-hiera-tiny`, fp16 on the GPU. It runs on the whole frame with all prompts as one object (`multimask_output=False`). | `MODEL` |
| 5. Grid-cell limit | SAM's mask is kept only in **feature-tracking grid cells** (4 regions × 3 columns) that already contain focus area (`focus_zone`). | `KEEP_ZONE = "cells"` |
| 6. Flag cut-off | Sobel and colour score the candidate area (SegFormer focus area + SAM's kept mask + the user's forward box). The 4-connected components are rebuilt with **every flagged pixel as a barrier** (`grow`). A SAM pixel joins the focus area only through unflagged pixels, whether or not the flag is inside a confirmed obstacle box. Focus pixels are never dropped here; the refine stage still rejects flagged ones later. The checks then run again on the final area. | `FLAG_BREAK = True` |

What SAM never changes:
- SegFormer's sidewalk mask is left as it is.
- The checks learn their references only from SegFormer focus & sidewalk pixels. SAM-added pixels are scored but never feed a reference.
- Navigation may route over SAM-added pixels, which are part of the `walkable` mask.

The overlay of `simulate_sidewalk.py` draws all of it:

| Colour in the overlay | What it shows |
|---|---|
| White wash | Pixels SAM added |
| Brown wash | SAM pixels cut off by flags |
| Orange rectangle | Box prompt |
| Green dots | Positive points |
| Red dots | Negative points |
| Thin red outline | Grid columns negatives were allowed in |
| Thin light-blue outline | Grid cells SAM may add pixels in |

**Switching steps off.** Each step has an option: `--sam-box none|inside|points|focus`, `--sam-pos-prob 0`, `--sam-neg-classes road …`, `--sam-neg-zone none|columns|cells`, `--sam-keep-zone none|cells|columns`, `--no-sam-flag-break` and `--sam-points POS NEG`. Two more options exist but are off by default: `--sam-mask-prompt` and `--sam-input-zone crop|blackout`.

**The earlier default** is:
```
--sam-box none --sam-pos-prob 0 --sam-neg-classes road --sam-neg-zone none --sam-keep-zone none --no-sam-flag-break
```

## Goal
SAM 2 (positives spread over the whole focus area, negatives on certain road, no box) lowered full-pipeline IoU from 0.821 to 0.786. The goals were:
1. Find prompting that makes SAM recover sidewalk SegFormer missed.
2. Stop it adding road, cars and planting.
3. Join it to the obstacle checks.

## Method
- **Data.** dataset_flip **frames 1–600 only** (walk A; walk B is a mirrored copy and was not used). The HoloLens 2 video was used **only in the 1:30–2:30 window**. Labels come from `eval_sidewalk.gt_mask`: sidewalk polygons minus occluders, at 960×540.
- **Offline sweep** (`eval_sam_prompts.py`):
  - Each frame runs once through SegFormer and once through the SAM 2 image encoder. Each variant then runs only SAM's prompt decoder on the shared embedding, so all variants see identical inputs. The cached path was checked against `SamExpand.expand`.
  - Its "current" baseline is pinned to the earlier default.
  - Variants with the flag cut-off run the default Sobel and colour checks.
  - Variants that change SAM's input (crop, blackout) run their own encoder pass.
- **Scores.** Every pixel SAM adds to the focus area falls into one of three groups:

  | Group | Meaning |
  |---|---|
  | Recovered | Labelled sidewalk that SegFormer did not label sidewalk at all. This is the gain SAM is there for. |
  | Relabelled | Labelled sidewalk that SegFormer labelled sidewalk outside the focus area. SAM connected it. |
  | Wrong | Not labelled sidewalk. |

  - **Recovery** is recovered / all labelled sidewalk SegFormer missed. Over frames 1–600 SegFormer missed **4.58 Mpx**.
  - **Recovered − wrong** is the net balance used to compare variants.
  - The sweep also scores IoU, precision and recall of the focus area before the checks, per-half IoU (frames 1–300 / 301–600), and frames better or worse than the baseline by more than 0.02 IoU.
- **Full-pipeline confirmation** with `simulate_sidewalk.py --walks A`, covering checks, tracking, navigation, live timing and drops. It used frames 1–600, or frames 1–100 (`--limit 100`) when rendering overlays.
- "Confident" means the summed softmax of a class set is above P at SegFormer's 1/4 output resolution, nearest-upsampled.

## Round 1: tests 1–3 against the earlier prompting
Each test changed one thing.
- **Test 1:** negatives on confusable non-walkable classes.
- **Test 2:** a wider walkable class set with confident positives.
- **Test 3:** a box around the confident walkable pixels.

**Step 0, frames 1–600.** SegFormer's top class on the pixels in question:

| Pixels | Top classes |
|---|---|
| Labelled sidewalk | sidewalk 90.2%, road 7.6%, plant 0.8%, earth 0.3% |
| Added wrongly by the earlier prompting | car 24.9%, plant 22.5%, road 19.2%, tree 9.4%, earth 3.9%, wall 3.6%, pole 3.0% |
| Off-label pixels with walkable as runner-up | road 88.2%, plant 3.4%, earth 1.7% |

ADE20K has no curb class, and floor is never SegFormer's top class on this data.

**Offline (focus IoU before the checks):**

| Variant | Focus IoU | Halves |
|---|---|---|
| SegFormer alone | 0.837 | 0.841 / 0.828 |
| Earlier prompting | 0.785 | 0.817 / 0.725 |
| T1, planned confusable surfaces¹, P > 0.8 | 0.792 | 0.822 / 0.735 |
| T1, step 0 classes², P > 0.8 | 0.834 | 0.857 / 0.789 |
| T2, + earth in the walkable set (no SAM) | 0.802 | 0.841 / 0.733 |
| T2, positives where walkable P > 0.9 | 0.807 | 0.826 / 0.769 |
| **T3, box around confident walkable (P > 0.8) + those positives + planned negatives** | **0.842** | 0.855 / 0.816 |

¹ road, grass, earth, field, sand, dirt track, land, runway, step, stairs. ² road, car, plant, tree, earth, wall, pole, building, minibike, van, grass, fence.

**Full pipeline, walk A:**

| Variant | IoU | P | R | SAM ms (mean / p95) |
|---|---|---|---|---|
| T1 (step 0 negatives, P > 0.8) | 0.819 | 0.890 | 0.911 | 130 / 184 |
| T2 (positives P > 0.9) | 0.807 | 0.879 | 0.908 | 113 / 125 |
| T3 | **0.828** | 0.922 | 0.890 | 116 / 124 |

**Findings:**
- **SAM's wrong additions are mostly objects next to the sidewalk**, not only road.
- **Adding floor changes nothing**, and adding earth costs 0.035 IoU, because the focus area then joins planting beds.
- **T3 was the only variant above SAM off.** However, the overlays showed its negative points (road and other classes at P > 0.8) **landing on real sidewalk** that SegFormer called road. Road is 7.6% of labelled sidewalk.

## Round 2: polygon instead of a box
**Request:** the box should cover only SegFormer walkable pixels, as a polygon joining the confident walkable points with non-sidewalk removed; no negative points.

**Implementation:** SAM 2's box prompt is an axis-aligned rectangle only. The polygon was therefore passed as SAM's mask prompt (`walkable_polygon`, `--sam-mask-prompt`, ±10 logits at 256×256).

**Result, frames 1–100, full pipeline:**

| Variant | IoU | P | R |
|---|---|---|---|
| SAM off | 0.788 | 0.968 | 0.810 |
| T3 | 0.819 | 0.952 | 0.855 |
| Polygon + positives | 0.788 | 0.968 | 0.810 |

The polygon gave **exactly the same result as SAM off**. SAM follows a strong mask prompt closely and hands back the polygon, which is already focus area, so it adds nothing. Rejected.

## Round 3: score by recovery; box spanning the focus area
**Change of score:** from here on, SAM is judged on recovered vs wrong pixels.

**Offline, frames 1–600** (SegFormer missed 4.58 Mpx):

| Variant | Recovered | Wrong | Recovered − wrong | Focus IoU |
|---|---|---|---|---|
| Earlier prompting | 2.26 Mpx (49%) | 6.52 Mpx | −4.26 | 0.785 |
| T3 | 1.35 Mpx (29%) | 1.31 Mpx | +0.04 | 0.842 |
| Box bounding the whole focus area, no points | 2.11 Mpx (46%) | 4.49 Mpx | −2.37 | 0.807 |
| Focus bounding box + positives, no negatives | **3.05 Mpx (67%)** | 12.18 Mpx | −9.13 | 0.725 |
| Focus bounding box + positives P > 0.95, no negatives | 3.07 Mpx (67%) | 11.30 Mpx | −8.23 | 0.735 |
| Focus bounding box + positives + road negatives | 1.82 Mpx (40%) | 2.35 Mpx | −0.53 | 0.834 |

**Findings:**
- **Removing the negatives confirmed they were blocking real sidewalk.** Recovery rose from 40% to 67%.
- **Without negatives, SAM floods the box.** A box bounding the focus area spans road and cars, and wrong additions rose five-fold. Rejected.

## Round 4: box entirely inside the focus area, positives only
**Logic:** the largest rectangle lying entirely inside the focus area (`inscribed_box`), plus positive points on focus pixels above a walkable-probability threshold, with no negatives. Every prompt pixel is SegFormer walkable.

| Variant (frames 1–600) | Recovered | Wrong | Recovered − wrong | Focus IoU |
|---|---|---|---|---|
| Inside box + positives P > 0.8 | 1.52 Mpx (33%) | 3.06 Mpx | −1.55 | 0.820 |
| Inside box + positives P > 0.9 | 1.59 Mpx (35%) | 3.02 Mpx | −1.43 | 0.821 |
| **Inside box + positives P > 0.95** | 1.60 Mpx (35%) | 3.02 Mpx | −1.42 | 0.821 |

**Findings:**
- **Clean on most frames.** It is cleaner than the bounding box (3.0 vs 12.2 Mpx wrong) and recovers more than T3 (35% vs 29%). The threshold barely matters.
- **Frames 1–100, full pipeline:** IoU 0.800.
- **The overlay showed where it still spills:** up the road between parked cars far ahead (frame 41).

## Round 5: negative points in grid columns free of focus area
**Logic:** negatives only on pixels with summed non-walkable softmax above P, and only in feature-tracking grid columns holding no focus area, no positive point and no part of the box. Grid cells (region × column) were scored as a reference.

| Variant (inside box + positives P > 0.95) | Recovered | Wrong | Recovered − wrong | Focus IoU | Frames given negatives |
|---|---|---|---|---|---|
| No negatives | 1.60 Mpx (35%) | 3.02 Mpx | −1.42 | 0.821 | 0 |
| **Negatives in free columns** | 1.43 Mpx (31%) | 2.17 Mpx | −0.74 | 0.830 | **439 of 600** |
| Negatives in free cells (reference) | 0.51 Mpx (11%) | 0.26 Mpx | +0.25 | 0.843 | 599 of 600 |

**Findings:**
- **The P threshold (0.8 / 0.9 / 0.95) made no difference.** Pixels in free columns are almost always near-certain non-walkable.
- **"Frames given negatives" counts only frames where SAM ran.** The eval's raw count was 440 and 600. It included one frame with no focus area, where SAM did not run, so its sampled negatives were never used.
- **On about 27% of frames there is no free column**, so SAM gets no negatives.
- **Free columns cut wrong additions by 28%** for a small loss of recovery.
- **Free cells are the cleanest, but recover only 11%.** Negatives in cells beside the sidewalk stop SAM growing at all.
- **Frames 1–100, full pipeline:** IoU 0.798. Frame 81 shows negatives on parked cars, none on the sidewalk.

## Round 6: SAM's mask kept to grid cells that hold focus area
**Logic:** SAM's mask is clipped to the feature-tracking grid cells (4 regions × 3 columns) that contain focus area (`focus_zone`).

| Variant (frames 1–600) | Recovered | Wrong | Recovered − wrong | Focus IoU |
|---|---|---|---|---|
| Free-column negatives | 1.43 Mpx (31%) | 2.17 Mpx | −0.74 | 0.830 |
| **+ keep SAM to focus cells** | 1.34 Mpx (29%) | 1.80 Mpx | −0.46 | 0.834 |

**Findings:**
- **Wrong additions fall by 17%.**
- **Frames 1–100, full pipeline:** IoU 0.804.
- **It cannot stop spill beside the sidewalk inside a cell that also holds sidewalk**, such as the far road in frame 41.

## Round 7: Sobel / colour flags break the connection, and clip vs crop vs blackout
**Logic:** the flag cut-off described in step 6 of the current system. This round also compared three ways of handling cells without focus area:
- **clip:** drop SAM's output there (round 6);
- **crop:** crop SAM's input to the focus cells' bounding rectangle;
- **blackout:** black out the other cells in SAM's input.

| Variant (frames 1–600) | Recovered | Wrong | Recovered − wrong | Focus IoU | Halves | SAM stage ms |
|---|---|---|---|---|---|---|
| Free-column negatives, no limit | 1.43 Mpx (31%) | 2.17 Mpx | −0.74 | 0.830 | 0.834 / 0.820 | 120 |
| Clip to focus cells | 1.34 Mpx (29%) | 1.80 Mpx | −0.46 | 0.834 | 0.840 / 0.821 | 118 |
| Flags only | 1.11 Mpx (24%) | 1.36 Mpx | −0.24 | 0.837 | 0.844 / 0.821 | 125 |
| **Clip + flags (current default)** | 1.06 Mpx (23%) | **1.15 Mpx** | **−0.09** | **0.839** | 0.847 / 0.822 | 125 |
| Crop SAM's input + flags | 1.23 Mpx (27%) | 2.03 Mpx | −0.80 | 0.829 | 0.848 / 0.791 | 123 |
| Black out SAM's input + flags | 0.71 Mpx (16%) | 0.98 Mpx | −0.27 | 0.835 | 0.845 / 0.815 | 130 |

"SAM stage ms" covers the image encoder, the decoder and, with flags, the extra check run.

**Findings:**
- **The flags cut wrong additions by 37%.** Many wrong SAM regions joined the sidewalk only through pixels Sobel or colour had already flagged. In frame 41 the road spill between the cars is now cut off (brown in the overlay).
- **Clipping SAM's output is the better way to limit SAM to the grid**, rather than keeping SAM from seeing those cells:
  - **Speed:** SAM resizes every input to 1024×1024 and its encoder (about 110 ms) costs the same regardless. All three options run within about 5% of each other.
  - **Cropping** zooms SAM in. It recovers a little more but adds far more wrong, especially in the second half.
  - **Blacking out** creates artificial edges and recovers the least.
- **Frames 1–100, full pipeline:** IoU **0.809**, the best of any version on that stretch (`runs/sam_keepcells_flags_first100/overlay_walkA.mp4`).

## Adoption and confirmation
Clip + flags with free-column negatives, the inside box and positives at P > 0.95 became the system default.
- **Frames 1–100 with no SAM options:** IoU 0.809, identical to the overlay run.
- **Walk A, frames 1–600** (`runs/sam_default_walkA/`):

  | Live IoU | P | R | F1 | Near-field coverage |
  |---|---|---|---|---|
  | 0.823 | 0.920 | 0.886 | 0.903 | 91.5% |

  | Stage | Mean | p95 |
  |---|---|---|
  | SAM | 132 ms | 137 ms |
  | Flag cut-off | 10 ms | 15 ms |
  | Total latency | 220 ms | 250 ms |

  No frames were dropped.
- **Bug found and fixed.** The first walk A run crashed at the end with `KeyError: 'sam_flags_ms'`. On one frame SegFormer found no focus area, SAM had no prompt, and the flag cut-off recorded no timing. The cut-off now records 0 ms on such frames. The fix is in `SidewalkNavigator.process`; only timing changed, no masks.

## HoloLens 2, 1:30–2:30 window (unlabelled)
The native video is 1280×720 at 20 FPS. The live loop gives the navigator 960×540 frames. The window holds 969 camera frames. Overlay: `runs/holo2_0130_0230_samdefault/overlay_walkMicrosoftHolo2.mp4`.

| Run | Frames processed | Latency mean / p95 | SAM ms (mean / p95) | Route `ok` | `no_path` | `no_destination` | `unsafe` |
|---|---|---|---|---|---|---|---|
| SAM off (`runs/holo2_0130_0230_default_b2fp16`) | 734 | 74 / 100 ms | — | not recorded | | | |
| Earlier SAM default (`runs/holo2_0130_0230_sam`) | 200 (79% dropped) | 300 / 346 ms | — | 47 (24%) | 97 | 26 | 30 |
| **Current SAM default** | **333** (66% dropped) | **180 / 211 ms** | 121 / 132 (+8 flag cut-off) | 67 (20%) | 199 | 59 | 8 |

**Findings:**
- **Speed:** the current default processes two-thirds more frames than the earlier SAM default, at 40% lower latency. It is still about 2.5× slower than SAM off, so most frames are dropped at 20 FPS.
- **Where it works:** at 2:10 the box, points, free-column negatives and grid cells behave as designed.
- **Where it doesn't:** at 1:45, SegFormer labels almost none of the walkway (focus area 1.2% of the frame). SAM only grows from what SegFormer finds, so it cannot help.
- **Routes:** most route failures are `no_path` with a blocked start, as in the navigation summary.

### Why the ground at the wearer's feet is missed
Every 10th frame of the window was probed (120 frames). In 52 of them SegFormer finds the walkway ahead (more than 50% of the band 55–75% down the frame).

| On those 52 frames | Ground ahead | Ground at the feet (bottom 15%, centre 50%) |
|---|---|---|
| Labelled sidewalk / path | 69% | 50% (under 30% in 18 frames) |
| Mean summed walkable softmax | | 0.45 |
| Sharpness (Laplacian variance) | 398 | **956** |
| Walkable at the feet with SegFormer input 912×512 | | 38% |
| Walkable at the feet at native 1280×720 | | 43% |

SegFormer's top class at the feet: sidewalk 47%, **road 37%**, wall 7%, path 3%.

- **The resolution is not too low.** The ground at the feet is the sharpest part of the frame, and more input resolution makes the feet *worse*.
- **The ground is seen so close that its grain and aggregate look like asphalt.** SegFormer's ADE20K training scenes rarely show ground less than a metre away. At 107 s the whole walkway ahead is sidewalk, but the patch under the wearer, the same surface, is road.
- **SAM does not recover it.** At 106.5–107.5 s its mask covers 0–1% of that patch, and the flags cut nothing there. The inside box and the positive points all sit on the confident walkway further up, and SAM treats the differently textured near patch as a separate object.

## Current status and open issues
- **Default:** the logic in "Current system" above, in `sam_expand.py` and `sidewalk_system.py`.
- **SAM still adds about one wrong pixel per recovered one.** It recovers 23% of the missed sidewalk. What remains is mostly spill beside the sidewalk inside grid cells that also hold sidewalk. A tighter limit than a grid cell (for example a distance from the focus edge) is untested.
- **T3 scored higher in the full pipeline** (0.828 vs 0.823), but only by letting negatives land on real sidewalk. The current default does not allow that.
- **Ground at the wearer's feet** (HoloLens) is often labelled road and not recovered. Candidate fixes, none tested yet:
  1. A positive SAM point or near-field prior at the bottom centre when the focus area reaches the near field.
  2. Carry the label forward from earlier frames, using feature-tracking motion.
  3. Smooth the near-field texture before SegFormer.
- **Speed:** SAM is about 60% of per-frame latency. On the 20 FPS HoloLens video the system processes 5.6 frames per second.
- **Independent checks are limited.** Walk B mirrors walk A, and the HoloLens window has no labels, so all accuracy numbers come from one 600-frame walk.

## Files
**Code:**

| File | Contents |
|---|---|
| `sam_expand.py` | `inscribed_box`, `sample_points`, `negative_zone`, `focus_zone`, `grow`, `walkable_polygon`, `mask_box`, `SamExpand` (`embed`, `sam_mask`, `expand`), `draw_points` |
| `sidewalk_system.py` | `add_sam_args`, `sam_check`, `SidewalkNavigator.class_probs` and the flag cut-off in `SidewalkNavigator.process` |
| `simulate_sidewalk.py` | Overlay layers for SAM |
| `eval_sam_prompts.py` | The offline sweep: `--set tests` for round 1, `box` (default) for rounds 3–5, `zone` for round 7 |

**Runs** (all under `runs/`):

| Runs | Round |
|---|---|
| `sam_prompt_eval`, `sam_prompt_eval_step0` | 1 |
| `sam_T1_neg08`, `sam_T2_pos09`, `sam_T3_boxpts08` | 1 |
| `sam_polygon_pos08_first100` | 2 |
| `sam_prompt_eval_fbox` | 3 |
| `sam_prompt_eval_ibox`, `sam_ibox_pos095_first100` | 4 |
| `sam_prompt_eval_negzone`, `sam_ibox_pos095_negcol_first100` | 5 |
| `sam_prompt_eval_keepcells`, `sam_negcol_keepcells_first100` | 6 |
| `sam_prompt_eval_zone`, `sam_keepcells_flags_first100` | 7 |
| `sam_default_walkA` | Adoption |
| `holo2_0130_0230_samdefault` | HoloLens |
| `sam_off`, `sam_on`, `sam_off_first100` | Baselines |

## How to reproduce
```
# offline sweeps (dataset_flip frames 1-600)
python3 eval_sam_prompts.py --set tests                         # round 1, planned class sets
python3 eval_sam_prompts.py --set tests --confusable road car plant tree earth wall pole building minibike van grass fence \
    --walkable-wide sidewalk path floor earth --out runs/sam_prompt_eval_step0
python3 eval_sam_prompts.py                                     # rounds 3-5 (box set)
python3 eval_sam_prompts.py --set zone --out runs/sam_prompt_eval_zone   # round 7

# full pipeline, current default
python3 simulate_sidewalk.py --walks A --out runs/sam_default_walkA
python3 simulate_sidewalk.py --walks A --limit 100 --video --out runs/sam_keepcells_flags_first100
python3 simulate_sidewalk.py --source data/MicrosoftHolo2/rgb.mp4 --start 1:30 --end 2:30 --video \
    --out runs/holo2_0130_0230_samdefault

# earlier logic and T3 (the new defaults must be switched off explicitly)
OLD="--sam-neg-zone none --sam-keep-zone none --no-sam-flag-break"
python3 simulate_sidewalk.py --walks A --out runs/sam_on --sam-box none --sam-pos-prob 0 --sam-neg-classes road $OLD
python3 simulate_sidewalk.py --walks A --out runs/sam_T3_boxpts08 --sam-box points --sam-pos-prob 0.8 \
    --sam-neg-classes road grass earth field sand "dirt track" land runway step stairs --sam-road-prob 0.8 $OLD
```
