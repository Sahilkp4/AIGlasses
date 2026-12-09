# Focus Model Tests: Summary

**Date:** November 22, 2026 (Round 7 added November 26, Round 8 November 27, 2026)

**Outcome:** SAM 2 is replaced by **YOLOE-v8-S** as the model that recovers sidewalk SegFormer missed, and the focus area now uses a **confidence gate** (summed sidewalk + path probability > 0.8). YOLOE was chosen after reviewing side-by-side overlays of three candidate models.

The full system (dataset_flip walk A, frames 1–600, live at 2 FPS) scored **IoU 0.809, precision 0.951** at **172 ms** mean latency after Round 8, against 0.823 at 220 ms for the SAM 2 system it replaces. After the November 27 changes (no connectivity filter, veto on every YOLOE match, sliding-window memory) it scores **IoU 0.821, precision 0.962 at 132 ms**: see [YOLOE System Summary.md](YOLOE%20System%20Summary.md).

- **Round 7:** YOLOE is prompted with a box inside the focus area at confidence 0.05.
- **Round 8:** up to 8 past prompt embeddings are scored in the same YOLOE pass. A SegFormer veto stops them from adding non-walkable pixels. (Changed Nov 27: the memory is now a sliding window of the last 8, and the veto covers every YOLOE match.)
- **Against the bounding-box version:** precision 0.888 → 0.951 and IoU 0.773 → 0.809, with 371 against 378 routes, and 66 ms slower.

On the offline numbers, DINOv3 seed matching was the most accurate candidate (IoU 0.876 alone, 76 ms). YOLOE was the fastest (~25 ms). How the system works now is described in [YOLOE System Summary.md](YOLOE%20System%20Summary.md).

| Full system, walk A, live at 2 FPS | IoU | P | R | Near-field coverage | Routes found (of 600) | Latency mean / p95 |
|---|---|---|---|---|---|---|
| Margin focus, no expansion (before SAM 2) | 0.821 | 0.943 | 0.864 | 90.0% | – | 82 ms |
| Margin focus + SAM 2 (previous default) | 0.823 | 0.920 | 0.886 | 91.5% | – | 220 ms |
| P > 0.8 focus, no expansion | 0.743 | 0.976 | 0.757 | 81.0% | 334 | 73 / 100 ms |
| P > 0.8 focus + YOLOE, first version (cell limit, every flag cuts) | 0.786 | 0.912 | 0.851 | 88.9% | 368 | 114 / 156 ms |
| P > 0.8 focus + YOLOE, bounding box, conf 0.25 (any cell, confirmed-box cut) | **0.773** | 0.888 | 0.857 | 89.4% | **378** | **106 / 141 ms** |
| P > 0.8 focus + YOLOE, inside box, conf 0.05 | 0.769 | 0.948 | 0.804 | 85.0% | 339 | 141 / 198 ms |
| **P > 0.8 focus + YOLOE, current: inside box, conf 0.05 + embedding memory** | 0.809 | **0.951** | 0.844 | 88.6% | 371 | 172 / 242 ms |

No frames were dropped in any run.

## What was tested, in order

| Round | Question | Result |
|---|---|---|
| 1 | Does a confidence gate (walkable P > 0.8) improve the SegFormer focus area? | Precision up, recall down a lot: focus IoU 0.837 → 0.761 |
| 2 | Given the gated focus area as a prompt, which model best marks the true sidewalk: DINOv3-S seed matching, YOLOE-v8-S or EfficientSAM3? (SAM 2 as reference) | DINOv3 most accurate (0.876), YOLOE fastest (~25 ms), EfficientSAM3 too slow (~375 ms) |
| 3 | Side-by-side overlay, frames 1–100 | DINOv3 best on 58 of 100 frames; the user preferred YOLOE with the bounding box on review |
| 4 | Does YOLOE work better with the focus area as a mask prompt instead of a box? | No: IoU 0.386 against 0.724 for the box |
| 5 | Replace SAM 2 with YOLOE in the full system | IoU 0.786, latency halved (114 ms) |
| 6 | Let YOLOE add pixels in any grid cell, and cut its expansion only at confirmed obstacle boxes | IoU 0.773, more routes found (378), 106 ms |
| 7 | Prompt with a box holding only SegFormer-confident sidewalk (inside box) instead of the bounding box, at conf 0.25 and 0.05 | Inside box at 0.05 adopted: same IoU, precision 0.888 → 0.948, but 339 routes and 141 ms |
| 8 | Keep past prompt embeddings and score them with the current one (which to keep, how to use them, SegFormer veto, bank size), chosen on blind overlays | 8-entry novelty bank, cosine < 0.9 to store, non-walkable veto > 0.8: IoU 0.769 → 0.809, routes 339 → 371, 172 ms |

## Round 1: confidence gate
A pixel counts as walkable only where SegFormer's summed softmax over sidewalk + path is above 0.8. The probability is computed at SegFormer's 1/4 output resolution in fp32 and bilinearly upsampled, the same way the margin is. The focus area is the largest 4-connected region of that mask. It is now the default (`--min-walk-prob`, `MIN_WALK_PROB` in `sidewalk_system.py`); `--min-walk-prob 0` restores the margin method (top class walkable).

| SegFormer, walk A frames 1–600 | IoU | P | R | Halves (1–300 / 301–600) |
|---|---|---|---|---|
| Margin focus (earlier default) | 0.837 | 0.938 | 0.886 | 0.841 / 0.828 |
| Margin sidewalk (all regions) | 0.844 | 0.927 | 0.904 | 0.844 / 0.843 |
| P > 0.8 sidewalk | 0.786 | 0.974 | 0.803 | 0.782 / 0.795 |
| **P > 0.8 focus** | **0.761** | 0.975 | 0.776 | 0.762 / 0.759 |

The gate removes about 60% of the focus area's wrong pixels, but it costs 11 points of recall. The gated focus area is better than the margin focus in 6 frames and worse in 143. In the full system it costs 8 IoU points before any expansion (0.821 → 0.743).

## Round 2: three models prompted with the focus area
Each model was given what its documentation says it accepts (`focus_models.py`, `eval_focus_models_RETIRED.py`):

| Model | Checkpoint | Takes | Given |
|---|---|---|---|
| DINOv3 ViT-S/16 + seed matching | `timm/vit_small_patch16_dinov3.lvd1689m` (same weights as the gated `facebook/dinov3-vits16-pretrain-lvd1689m`), bf16, 960×544 input | No prompts: it is a feature extractor | Focus-area patches (≥ 90% inside) as positive seeds. A patch's score is its mean cosine similarity to its 10 most similar seeds. Negatives: none, certain road, or every non-walkable class at P > 0.95. Walkable where positive score > negative score. |
| YOLOE-v8-S | `yoloe-v8s-seg.pt` (ultralytics), fp32, 640 px | Visual prompts: boxes (or masks), not points | **Inside box**: the largest rectangle entirely inside the focus area. **Bounding box**: the focus area's bounding rectangle. Instances above a confidence are merged. |
| EfficientSAM3 EV-M | `Simon7108528/EfficientSAM3` `efficientsam3_ft/efficientsam3_efficientvit.pt` (EfficientViT-B1 + MobileCLIP-S0), fp16 | Boxes, points and text, through SAM3's detector | Inside box, bounding box, 16 positive points, box + points, text "sidewalk", box + text. Instances above a score are merged. |

**Scores, walk A frames 1–600.**
- **Raw** is the model's own mask.
- **Grown** is the P > 0.8 focus area plus the model pixels 4-connected to it.
- **+cells** keeps model pixels only in grid cells holding focus area.
- **Recovered** is labelled sidewalk added that the margin front end missed. **Wrong** is added pixels that are not labelled.

| Variant | Raw IoU | Raw P / R | Grown IoU | Recovered / wrong (Mpx) | ms mean / p95 |
|---|---|---|---|---|---|
| **DINOv3, non-walkable negatives** | **0.876** | 0.931 / 0.936 | 0.867 | 2.37 / 2.31 | 76 / 84 |
| DINOv3, no negatives | 0.730 | 0.983 / 0.739 | 0.778 | 0.06 / 0.05 | 78 / 91 |
| DINOv3, road-only negatives | 0.296 | 0.301 / 0.950 | 0.305 | 3.26 / 101 | – |
| YOLOE, inside box, conf 0.1 | 0.425 | 0.953 / 0.434 | 0.779 | 0.41 / 0.56 | 29 / 45 |
| YOLOE, bounding box, conf 0.25 | 0.724 | 0.850 / 0.830 | 0.796 (+cells 0.808) | 2.52 / 5.16 | 26 / 37 |
| EfficientSAM3, inside box, score 0.5 | 0.377 | 0.897 / 0.394 | 0.791 | 0.99 / 0.45 | 387 / 435 |
| EfficientSAM3, bounding box, score 0.5 | 0.691 | 0.862 / 0.777 | 0.826 | 1.90 / 1.30 | 374 / 406 |
| EfficientSAM3, box + text "sidewalk", score 0.3 | 0.604 | 0.931 / 0.632 | 0.819 | 1.50 / 0.85 | 378 / 411 |
| EfficientSAM3, 16 points, score 0.5 | 0.611 | 0.642 / 0.927 | 0.680 | 3.37 / 16.97 | 381 / 416 |
| SAM 2 tiny, its default prompts (reference) | 0.539 | 0.912 / 0.568 | 0.777 | 0.99 / 1.92 | 138 / 146 |

Model times are on top of SegFormer's ~41 ms.

**Findings:**
- **DINOv3 seed matching needs negatives from every non-walkable class.**
  - With road-only negatives, buildings, cars and planting have no negatives near them and match the sidewalk better than road (precision 0.30).
  - With no negatives it barely grows past the seeds.
  - With non-walkable negatives it is the only variant above the margin focus. The gain holds in both halves (0.890 / 0.848), and it beats the gated focus on 402 frames, losing on 88.
  - Its output is 16-pixel patches, so edges are blocky and spill onto kerbs.
- **YOLOE needs the bounding box, not the inside box.**
  - Inside the small inscribed box its confidence rarely reaches 0.25 (raw IoU 0.17).
  - The bounding box also covers road and cars, so YOLOE marks some road: in grown pixels it adds about twice as much wrong ground as recovered sidewalk.
  - It is by far the fastest model.
- **EfficientSAM3 recovers more than SAM 2 at a similar error rate, but costs ~375 ms per frame.** That is too slow for the 2 FPS live loop.
  - Points make it worse.
  - Box + text is the cleanest addition.
  - The released checkpoint has no weights for its SAM1-style point/box predictor, so prompts went through the SAM3 detector.
- **No prompted model joined to the gated focus area beat the margin focus area (0.837).**

## Round 3: side-by-side overlay, frames 1–100
`render_focus_models_RETIRED.py` renders a 2×2 grid per frame:

| Tile | Shows |
|---|---|
| Top left | Input: the P > 0.8 focus area and every prompt (inside box, bounding box, points, DINOv3 seeds) |
| Top right | DINOv3, non-walkable negatives |
| Bottom left | YOLOE, bounding box, conf ≥ 0.25 |
| Bottom right | EfficientSAM3, bounding box, score ≥ 0.5 |

The output is in `runs/focus_model_overlay/`. Model tiles show the raw mask: green correct, red marked but not labelled, blue missed.

On frames 1–100 (mean per-frame IoU; these frames are harder, with the margin focus at 0.796 against ~0.84 over the walk):

| Best setting of each | Mean IoU, frames 1–100 |
|---|---|
| DINOv3, non-walkable negatives | 0.874 |
| YOLOE, bounding box, conf ≥ 0.1 | 0.860 |
| EfficientSAM3, bounding box, score ≥ 0.3, grown + cells | 0.856 |
| Margin focus | 0.796 |
| SAM 2, grown | 0.738 |
| P > 0.8 focus | 0.693 |

The settings drawn in the overlay scored lower on these frames: YOLOE at conf ≥ 0.25 got 0.774 and EfficientSAM3 at score ≥ 0.5 got 0.739. Best of the five per frame: DINOv3 58, EfficientSAM3 16, YOLOE 14, margin focus 10, P > 0.8 focus 2.

**Decision:** on review of the overlay, YOLOE with the bounding box was judged best. Its masks are full-resolution object outlines with clean edges, where DINOv3 labels 16-pixel patches. IoU weighs every pixel equally, so it does not capture edge quality or where in the frame an error sits.

**Why the bounding box works for YOLOE:**
- YOLOE is trained on visual prompts that box whole objects. The focus area's bounding box looks like that, and the box inside the focus area is a crop of part of a surface.
- YOLOE proposes the sidewalk as one instance spanning the whole surface. That instance matches a whole-surface box strongly, and a partial crop weakly.
- The cost is that the box's road and car content broadens the prompt, so YOLOE marks some road.

## Round 4: YOLOE with a mask prompt, frames 1–600
YOLOE also takes a mask as its visual prompt. `YOLOE.predict` only accepts boxes, and ultralytics' mask path fails at inference: the letterboxed mask keeps a channel axis. `yoloe_expand.YoloeVP` fixes this with a predictor subclass. The prompt was the P > 0.8 focus area itself. The 600-frame overlay (`render_focus_models_RETIRED.py --last 600 --fourth yoloe-mask`, `runs/focus_model_overlay_600/`) shows the input, DINOv3, YOLOE with the box and YOLOE with the mask.

| Raw mask, frames 1–600 | IoU | P | R | Frames with nothing marked | ms |
|---|---|---|---|---|---|
| DINOv3, non-walkable negatives | 0.876 | 0.931 | 0.936 | – | 85 |
| YOLOE, bounding box, conf ≥ 0.25 | 0.724 | 0.850 | 0.830 | 100 | 22 |
| YOLOE, focus mask, conf ≥ 0.25 | 0.386 | 0.950 | 0.393 | 172 | 40 |
| P > 0.8 focus (input) | 0.761 | 0.975 | 0.776 | – | – |

The mask prompt is precise but rarely confident. It beat the box on 74 frames and lost on 345, with mean per-frame IoU 0.18 on frames 1–100 and 0.47 on frames 301–600. Like the inside box, a sidewalk-only, irregular prompt matches YOLOE's whole-sidewalk instance weakly. A lower confidence cutoff for the mask prompt was not tried.

## Round 5: YOLOE replaces SAM 2 in the full system
`yoloe_expand.py` replaced `sam_expand.py`. The first version kept SAM 2's expansion rules:
- YOLOE's mask was kept only in grid cells already holding focus area.
- The focus area grew by YOLOE pixels 4-connected to it.
- Every Sobel or colour flag was a barrier to that connection.

The test overlays had shown YOLOE's raw mask, so these rules were extra post-processing on top of what was reviewed.

Full system (`simulate_sidewalk.py --walks A`, `runs/sidewalk_yoloe/`, overlay in `runs/sidewalk_yoloe_video/`):
- IoU 0.786 against 0.743 with the gate and no expansion: YOLOE recovers 4.3 of the 8 points the gate costs.
- 3.7 points below the SAM 2 system (0.823) at half its latency. The expansion stage takes YOLOE 25 ms + flag cut 11 ms, against SAM 2's 132 ms + 10 ms.
- In the overlay, a rust-red patch (the brown wash at 45%) often appeared on road and other unmarked surfaces. These were YOLOE pixels cut off by Sobel/colour flags. On frame 251, 37% of the cut pixels were labelled sidewalk and 71% of the YOLOE pixels kept were.

## Round 6: any grid cell, confirmed-box cut
Two changes:
1. **Any grid cell.** YOLOE pixels may be added in any grid cell (`--yoloe-keep-zone none`), still only where 4-connected to the focus area.
2. **Confirmed-box cut.** Only pixels inside this frame's confirmed obstacle boxes (guaranteed tracks, including coasting ones) cut YOLOE's connection (`--yoloe-cut boxes`). Sobel/colour flags elsewhere no longer cut anything. This needed a new order:
   1. YOLOE expands the focus area.
   2. The checks and tracking run once on the expanded area.
   3. The expansion is rebuilt with confirmed boxes as barriers.

Full system (`runs/sidewalk_yoloe_boxcut/`, overlay `overlay_walkA.mp4`), against the first YOLOE version:
- IoU 0.786 → 0.773. Precision is down 2.4 points (likely more road and kerb joining the focus area), and recall is up 0.6.
- Near-field coverage 88.9% → 89.4%.
- Routes:

  | Route status (of 600 frames) | First YOLOE version | Current |
  |---|---|---|
  | ok | 368 | 378 |
  | no path | 87 | 76 |
  | unsafe | 33 | 38 |
  | no destination | 112 | 108 |

- Latency 114 → 106 ms. The cut costs 1 ms, where the second run of the checks cost 11 ms. The colour check finds more objects (675 against 379) because it scores a larger area.
- On the first 30 frames, 95% of the pixels the box cut removed were labelled sidewalk lying beyond a confirmed obstacle.

## Round 7: inside box and confidence cutoff
The bounding-box prompt covers road, cars and planting as well as sidewalk, so YOLOE's embedding partly describes them and it marks road as walkable. The alternative is the largest rectangle lying entirely inside the focus area (`--yoloe-box inside`), which holds only pixels SegFormer is confident are sidewalk. Each box was tried at the old cutoff (0.25) and at ultralytics' visual-prompt default (0.05).

Four full pipelines, every frame of walk A in order (no real-time dropping), scored on the final focus area after the box cut (`render_yoloe_box_conf_RETIRED.py`, `runs/yoloe_box_conf_overlay/`):

| Variant | IoU | P | R | Sidewalk / wrong added (Mpx) | Frames better / worse than SegFormer alone | Frames YOLOE kept nothing |
|---|---|---|---|---|---|---|
| SegFormer focus only | 0.761 | 0.975 | 0.776 | – | – | – |
| Bounding box, 0.25 | **0.792** | 0.881 | 0.887 | 5.33 / 4.81 | 275 / 107 | 91 |
| Bounding box, 0.05 | 0.718 | 0.766 | 0.919 | 6.88 / 12.50 | 233 / 226 | 37 |
| Inside box, 0.25 | 0.765 | 0.972 | 0.783 | 0.33 / 0.14 | 38 / 4 | 322 |
| **Inside box, 0.05** | 0.790 | **0.944** | 0.829 | 2.54 / 1.43 | 222 / **36** | 59 |

- The bounding box wins only on frames 1–100 (mean frame IoU 0.826 against 0.772), the narrow path between parked cars. On frames 101–300 and 501–600 the inside box at 0.05 is ahead. On frame 451 the bounding box marks the whole red road (IoU 0.45 against SegFormer's 0.78).
- A frames 1–100 sweep of the cutoff with the bounding box (`eval_yoloe_conf_RETIRED.py`, `runs/yoloe_conf/`) peaked at 0.1 (IoU 0.856 against 0.831 at 0.25). Over all 600 frames the bounding box at 0.05 is the worst variant, so that sweep did not generalise.
- The cutoff does not change YOLOE's prompt embedding; it only filters the matched instances.

Adopted: inside box at 0.05 (`BOX = "inside"`, `CONF = 0.05`). Standard full-system run (`simulate_sidewalk.py --walks A`, `runs/sidewalk_yoloe_inside005/`, overlay `overlay_walkA.mp4`), against Round 6:
- IoU 0.773 → 0.769, precision 0.888 → 0.948, recall 0.857 → 0.804.
- Near-field coverage 89.4% → 85.0%.
- Routes:

  | Route status (of 600 frames) | Round 6 | Current |
  |---|---|---|
  | ok | 378 | 339 |
  | no path | 76 | 113 |
  | unsafe | 38 | 43 |
  | no destination | 108 | 105 |

- Latency 106 → 141 ms mean (p95 141 → 198 ms). YOLOE 24 → 50 ms: at 0.05 it keeps about 6 instances per frame, each a mask to upsample and merge. Navigation 13 → 18 ms. No frames dropped at 2 FPS.
- The colour check finds fewer objects (424 against 675) because it scores a smaller area.

## Round 8: embedding memory (superseded Nov 27 by the sliding window and full veto; see YOLOE System Summary.md)
Full results, tables and overlays: [YOLOE Embedding Memory Test Summary.md](YOLOE%20Embedding%20Memory%20Test%20Summary.md).

**What it does:**
- Each frame's prompt embedding (512-d, 2 KB) can be stored.
- Up to 8 are scored in the same YOLOE pass as the current prompt, one class each, so no extra backbone pass is needed.
- Their matches are unioned and grown from the focus area as before.

**What was learned:**
- **Memory alone matched road after the crossings** (frames 501–600: 0.73 → 0.36). The stored embeddings were real sidewalk, but grey-paver sidewalk from the crossing matched the grey road after it.
- **Filtering by cosine to the current prompt cannot separate good from bad entries.**
- **A SegFormer veto fixes it:** memory may not add pixels with a non-walkable class > 0.8, taken from the frame's own SegFormer output. Every veto variant beat no memory.
- **Bank size:** 4 / 8 / 12 / 16 entries gave IoU 0.825 / 0.836 / 0.837 / 0.839 offline. 8 was chosen.
- **Blind overlay scoring** (no memory against three variants): the 8-entry novelty bank with veto 0.8 was best. IoU 0.832, 371 routes, best tile on 256 of 600 frames.
- **Frames with no focus area stay unlabelled** (user rule: memory never labels what SegFormer does not classify as walkable).

Standard run (`runs/sidewalk_yoloe_memory/`) against Round 7:
- IoU 0.769 → 0.809, precision 0.948 → 0.951, recall 0.804 → 0.844.
- Near-field coverage 85.0% → 88.6%.
- Routes:

  | Route status (of 600 frames) | Round 7 | Current |
  |---|---|---|
  | ok | 339 | 371 |
  | no path | 113 | 87 |
  | unsafe | 43 | 49 |
  | no destination | 105 | 93 |

- Latency 141 → 172 ms mean (p95 198 → 242 ms). YOLOE 50 → 79 ms. No frames dropped at 2 FPS.

## Method
- **Data:** dataset_flip walk A, frames 1–600 at 960×540, labels from `eval_sidewalk.gt_mask` (sidewalk polygons minus occluders). Pixels are pooled over frames unless "mean per-frame IoU" is stated. Walk B mirrors walk A, so it was not used.
- **Hardware:** Apple M5, MPS. Times are per frame with GPU sync, first frame excluded.
- **Offline rounds 1–4** ran the front end only: no Sobel/colour checks, tracking or navigation. The SAM 2 reference therefore had no flag cut.
- **Full-system rounds 5–8** used `simulate_sidewalk.py --walks A`: live replay at 2 FPS with dropped frames counted, then the checks, tracking and navigation.
- **Environment:**
  - EfficientSAM3 needs Python ≥ 3.12, so rounds 2–4 ran in a separate 3.12 venv (built with `uv` in the session scratchpad).
  - The full system, including YOLOE, runs on the system Python 3.9.
- **MPS notes:**
  - DINOv3 gives NaN features in fp16, so it runs in bf16 (cosine 0.9999 to fp32; 59 against 102 ms).
  - YOLOE fp16 was slower than fp32.
  - `YOLOE.predict` re-copies the model on every visual-prompt call (~95 ms), so `YoloeVP` reuses the set-up predictor (identical output).
  - SAM3's `torch._assert_async` (a padding check) is missing on MPS and is made a no-op in `EfficientSam3`.

| Output | Where |
|---|---|
| Offline scores | `runs/focus_model_eval/`, `runs/focus_model_eval_dino/` (summary.json, per_frame.csv) |
| Model overlays | `runs/focus_model_overlay/` (frames 1–100), `runs/focus_model_overlay_600/` (frames 1–600, with per_frame.csv) |
| Full-system runs | `runs/sidewalk_yoloe/`, `runs/sidewalk_gate_no_yoloe/`, `runs/sidewalk_yoloe_video/`, `runs/sidewalk_yoloe_boxcut/`, `runs/sidewalk_yoloe_inside005/` |
| Prompt box / cutoff (Round 7) | `runs/yoloe_box_conf_overlay/` (four-variant overlays, per_frame.csv), `runs/yoloe_conf/` (cutoff sweep, frames 1–100) |
| Embedding memory (Round 8) | `runs/yoloe_memory_eval/`, `_r2/`, `_r3/` (sweeps), `runs/yoloe_memory_overlay/` (blind overlays, key.json), `runs/sidewalk_yoloe_memory/` (standard run), `runs/yoloe_memory_current_overlay/` |
| Scripts | `focus_models.py`, `eval_focus_models_RETIRED.py`, `render_focus_models_RETIRED.py`, `yoloe_expand.py`, `simulate_sidewalk.py`, `render_yoloe_box_conf_RETIRED.py`, `eval_yoloe_conf_RETIRED.py`, `yoloe_memory.py`, `eval_yoloe_memory_RETIRED.py`, `render_yoloe_memory.py` |

## Open questions and next steps
- **The current system is 5 IoU points below the SAM 2 system.** The gate's lost recall is only partly recovered. Options:
  - Run YOLOE on the margin focus area instead of the gated one.
  - Lower the gate (e.g. 0.6).
  - ~~Try `--yoloe-cut box-flags` or `--yoloe-keep-zone cells` with the confirmed-box cut.~~ Both options were removed on Nov 27.
- **Precision fell with the any-cell rule.** Road joined through the bounding-box prompt was the cause; the inside box (Round 7) restored it (0.948), at the cost of recall and routes.
- **Routes fell with the inside box (378 → 339); the memory recovered most of them (371).** Unsafe routes rose 43 → 49 with the wider area.
- **False obstacle boxes delete matched sidewalk** (frame 26: 54k px). Cap box size, or skip the cut when SegFormer's focus area collapses.
- **A spatial memory is untested.** Carrying the previous frame's sidewalk forward with the camera motion would complement the appearance memory.
- **The box cut drops real sidewalk beyond confirmed obstacles.** That is by design, but navigation could instead route around the box and keep the far side.
- **DINOv3 was never tried in the full system.** It was the most accurate model offline, but its negative-seed source was chosen on the same frames it was scored on.
- **No independent check.** All scores come from one labelled walk. The HoloLens window (1:30–2:30) is unlabelled; it can still show whether YOLOE keeps the walkway SegFormer calls road.
