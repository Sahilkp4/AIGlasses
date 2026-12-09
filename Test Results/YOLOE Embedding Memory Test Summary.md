# YOLOE Prompt and Embedding Memory Tests: Summary

**Date:** November 26–27, 2026

**Update (Nov 27, later the same day):** two rules here have since changed. The memory is now a **sliding window of the last 8 embeddings** (gated; not updated on frames with no focus area) instead of the novelty bank, and the SegFormer veto now applies to **every YOLOE match**, the frame's own box included. Current logic and numbers: [YOLOE System Summary.md](YOLOE%20System%20Summary.md); the tests behind the change: [YOLOE Propagation and Memory Rules Test Summary.md](YOLOE%20Propagation%20and%20Memory%20Rules%20Test%20Summary.md), Section 20.

**Outcome:** YOLOE is now prompted with the **box inside the focus area** at **confidence 0.05**. It also keeps an **embedding memory**: up to **8 past prompt embeddings**, scored in the same YOLOE pass as the current prompt. A **SegFormer veto** stops memory matches from adding anything SegFormer gives a non-walkable class with probability > 0.8.

On dataset_flip walk A (frames 1–600, full pipeline, every frame), the memory raises IoU from **0.790 to 0.832** and routes found from **339 to 371**. It was chosen on blind side-by-side overlays.

Standard full-system run (`simulate_sidewalk.py --walks A`, live at 2 FPS):

| Full system, walk A | IoU | P | R | Near-field coverage | Routes found (of 600) | Latency mean / p95 |
|---|---|---|---|---|---|---|
| Bounding box, conf 0.25 (until Nov 26) | 0.773 | 0.888 | 0.857 | 89.4% | 378 | 106 / 141 ms |
| Inside box, conf 0.05, no memory (Nov 26) | 0.769 | 0.948 | 0.804 | 85.0% | 339 | 141 / 198 ms |
| **Inside box, conf 0.05 + novelty memory (Nov 27 morning)** | **0.809** | **0.951** | 0.844 | 88.6% | 371 | 172 / 242 ms |

- **Memory against no memory** (standard run): IoU +0.040, precision +0.003, recall +0.040, near-field coverage +3.6 points, routes +32. "No path" falls 113 → 87, "unsafe" rises 43 → 49.
- **Against the bounding-box system of Nov 22:** IoU 0.773 → 0.809 and precision 0.888 → 0.951, but 7 fewer routes and 66 ms slower.
- **Cost:** YOLOE takes 79 ms against 50 (mean, p95 119 ms): more classes and more matched masks per frame. Navigation and the checks grow slightly with the larger area. No frames were dropped at 2 FPS.

How the system works now: [YOLOE System Summary.md](YOLOE%20System%20Summary.md). Later tests (no connectivity filter, veto audit, multi-box prompts, memory rules against the veto): [YOLOE Propagation and Memory Rules Test Summary.md](YOLOE%20Propagation%20and%20Memory%20Rules%20Test%20Summary.md). Earlier model choice: [Focus Model Test Summary.md](Focus%20Model%20Test%20Summary.md) (Rounds 1–7; this file covers Round 7 in full and Round 8).

## What was tested, in order

| # | Question | Result |
|---|---|---|
| 1 | What does YOLOE accept as a visual prompt, and can prompts from several frames be combined? | Boxes (`bboxes` + `cls`); same-class boxes merge into one prompt region. Prompts can come from one other image (`refer_image`). The 512-d embedding can be stored and fed back. |
| 2 | How much do prompt embeddings change along the walk? | Consecutive frames 0.92 mean cosine; drifts to ~0.81 over 50 frames. Changes follow the prompt box more than the scene. |
| 3 | How big is an embedding? | 2 KB (512 × fp32); 1 KB in fp16 with no loss |
| 4 | Confidence cutoff, bounding-box prompt, frames 1–100 | 0.1 best there (IoU 0.856 vs 0.831 at 0.25); did not hold over 600 frames |
| 5 | Bounding box vs inside box × conf 0.25 vs 0.05, frames 1–600, with overlays | Inside box at 0.05 adopted: same IoU as before, precision 0.881 → 0.944 |
| 6 | Memory, round 1: which embeddings to keep and how to use them | Helped on frames 1–300, but collapsed after the crossings (frames 501–600: 0.73 → 0.36) |
| 7 | Memory, round 2: SegFormer veto on memory-added pixels | Fixed it. Non-walkable veto > 0.8 + 8-entry novelty bank: IoU 0.790 → 0.836 offline |
| 8 | Memory, round 3: bank size × add threshold | Gains level off at 8 entries; add threshold 0.90–0.95 best |
| 9 | Blind overlays: no memory vs 3 memory variants | 8-entry novelty bank with veto 0.8 best (IoU 0.832, 371 routes, best tile on 256 frames) |
| 10 | Why is sidewalk found in one frame still missed in the next? | No YOLOE match 53%, not connected 24%, veto 17%, obstacle cut 6%. Frame 26: false obstacle box and a brick lane SegFormer calls road |

## 1. What YOLOE accepts (docs and installed source)
Sources: https://docs.ultralytics.com/models/yoloe and ultralytics 8.4.174 as installed.

- **Visual prompts:**
  - Format: `{"bboxes": (N, 4) xyxy pixels, "cls": (N,)}`. Class ids run 0, 1, 2… with no gaps, and results come back as `object0`, `object1`…
  - Masks work through the predictor but are not documented (`yoloe_expand.MaskPromptPredictor` works around a bug).
- **Several boxes, same class:** their masks are OR-ed into one prompt region, which gives one embedding (`LoadVisualPrompt.get_visuals`). Nothing is averaged.
- **Several classes:** one embedding each, each matched separately.
- **`refer_image`:** takes the prompt from **one** other image. It also writes the classes into the model (`set_classes`).
- **Batch:** a nested `bboxes` / `cls` per source image, but each image's prompt applies only to that image.
- **No built-in multi-frame input.** The building blocks exist:
  - `predictor.get_vpe` returns the embedding;
  - the validator averages embeddings across a dataset (`val(load_vp=True)`);
  - `YOLOEDetect.get_vpe` passes (B, N, D) embeddings straight through;
  - `YOLOEModel.predict` concatenates any number of class embeddings.
- **The embedding** comes from SAVPE: an attention-weighted pool of the features under the prompt, L2-normalised, **512-d**. It records what the surface looks like, not where it is or how big the box was. It depends on the frame and on the checkpoint.
- **Docs notes:**
  - Visual prompts default to **conf 0.05**; the docs say 0.25 misses 44–55% of instances.
  - The model must be unfused (`*-seg.pt`).
  - Embeddings can be saved and loaded (`save_prompt_embeddings` / `load_prompt_embeddings`).

## 2. How much embeddings change along the walk
**Sampled frames** (12 frames, every 50th; `eval_yoloe_embeddings_RETIRED.py`, `runs/yoloe_embeddings/`). Frames 401 and 501 are crossings whose focus area is a sliver (690 / 1,257 px). Leaving those out:

| Comparison | Mean cosine | Min | Max |
|---|---|---|---|
| Bounding box vs bounding box, different frames | 0.70 | 0.43 | 0.87 |
| Inside box vs inside box, different frames | 0.74 | 0.49 | 0.93 |
| **Bounding box vs inside box, same frame** | **0.59** | 0.44 | 0.73 |
| Bounding box vs a box on certain road (baseline) | 0.33 | −0.04 | 0.76 |
| Road box vs road box, different frames | 0.54 | 0.15 | 0.85 |

- **Drift follows the scene:** the stretches of walk are internally consistent (0.79–0.87), and the cosine drops to 0.45–0.65 between them.
- **Box placement changes the embedding more than walking does.**

**Every frame 1–100, exactly as the pipeline produces them** (`eval_yoloe_embeddings_pipeline.py`, `runs/yoloe_embeddings_pipeline/`, bounding-box prompt). The embedding was captured inside the pipeline's own YOLOE pass.

| Comparison | Mean | Median | Worst 5% | Min |
|---|---|---|---|---|
| vs previous frame | 0.92 | 0.93 | 0.86 | 0.70 |
| vs average of previous 5 | 0.93 | 0.94 | 0.87 | 0.73 |
| vs frame 1 | 0.70 | 0.70 | 0.63 | 0.60 |
| All pairs | 0.83 | 0.85 | 0.70 | 0.47 |

- **Mean cosine by frame gap:** 0.92 (1), 0.90 (2), 0.88 (5), 0.85 (10), 0.83 (25), 0.81 (50).
- **The frame-to-frame cosine follows the prompt box's overlap with its previous position** (correlation 0.80). The two biggest drops are frames 25 → 26 → 27 (SegFormer's focus area shrank to a patch beside a tree) and 54–56.
- **Size:** 512 × fp32 = **2 KB**. In fp16 it is 1 KB, with cosine to fp32 ≥ 0.9999999. 600 frames take 1.2 MB, and one 960×540 frame is about 1.5 MB.

## 3. Confidence cutoff, bounding-box prompt (frames 1–100)
`eval_yoloe_conf_RETIRED.py`, `runs/yoloe_conf/`: full pipeline, every frame. The cutoff only filters matched instances; it does not change the embedding.

| Cutoff | Final IoU | P | R | Frames YOLOE kept nothing | Frames worse than SegFormer alone |
|---|---|---|---|---|---|
| 0.05 | 0.849 | 0.898 | 0.939 | 0 | 15 |
| **0.1** | **0.856** | 0.918 | 0.927 | 0 | 9 |
| 0.25 | 0.831 | 0.941 | 0.877 | 7 | 2 |
| 0.5 | 0.789 | 0.947 | 0.825 | 24 | 2 |

Frames 1–100 favoured low cutoffs. Over all 600 frames the bounding box at 0.05 was the worst setting (Section 4), so **tuning on frames 1–100 alone misleads**.

## 4. Prompt box × cutoff (frames 1–600)
`render_yoloe_box_conf_RETIRED.py`, `runs/yoloe_box_conf_overlay/`: four full pipelines, every frame, with overlays.

| Variant | IoU | P | R | Sidewalk / wrong added (Mpx) | Frames better / worse than SegFormer alone | Frames YOLOE kept nothing |
|---|---|---|---|---|---|---|
| SegFormer focus only | 0.761 | 0.975 | 0.776 | – | – | – |
| Bounding box, 0.25 | 0.792 | 0.881 | 0.887 | 5.33 / 4.81 | 275 / 107 | 91 |
| Bounding box, 0.05 | 0.718 | 0.766 | 0.919 | 6.88 / 12.50 | 233 / 226 | 37 |
| Inside box, 0.25 | 0.765 | 0.972 | 0.783 | 0.33 / 0.14 | 38 / 4 | 322 |
| **Inside box, 0.05** | 0.790 | **0.944** | 0.829 | 2.54 / 1.43 | 222 / **36** | 59 |

- **The bounding box covers road and cars, so its embedding matches them.** On frame 451 it marks the whole red road (IoU 0.45 against SegFormer's 0.78).
- **The inside box holds only SegFormer-confident sidewalk.** It matches weakly, hence the low cutoff.
- **Adopted Nov 26: inside box, 0.05.**
  - Standard run (`runs/sidewalk_yoloe_inside005/`): IoU 0.769, precision 0.888 → 0.948, recall 0.857 → 0.804.
  - Routes found fell 378 → 339, and latency rose 106 → 141 ms (YOLOE 24 → 50 ms: about 6 instances kept per frame).

## 5. Embedding memory
**Goal:** reuse past prompt embeddings, so more sidewalk is propagated on frames whose own prompt matches weakly.

**Mechanism** (`yoloe_memory.py`, `YoloeVP.run(extra=...)`): stored embeddings are appended to the current prompt's in the head (`YOLOEDetect.get_vpe` wrapped per call), one class each.
- That is **one backbone pass**; the extra cost is only the extra matched masks.
- **Checks:**
  - with no stored embeddings, the output is pixel-identical to the old code;
  - the embedding captured in the shared pass equals a standalone `get_vpe` (cosine 1.000000).

**What gets saved:**
- **Save gate:** the prompt box must cover ≥ 1% of the frame, and the frame's own prompt must have matched something.

**Which embeddings are kept (policies tested):**
- **FIFO:** the last N saved.
- **Novelty bank:** store only embeddings whose cosine to every stored one is < τ. Otherwise refresh the nearest stored entry. When full, evict the entry that recently added the fewest pixels.
- **EMA:** one running prototype.

**How memory is used:** always (all entries), relevant only (cosine to the current prompt ≥ ρ), or fallback (second pass only when the prompt alone adds < 2% of the frame).

**Offline sweeps:** `eval_yoloe_memory_RETIRED.py` measures the focus area up to the expansion, without the checks or the cut. Results are in `runs/yoloe_memory_eval/`, `_r2/` and `_r3/`.

### Round 1: memory without a veto
| Variant | IoU | P | R | Wrong added (Mpx) | Frames better / worse |
|---|---|---|---|---|---|
| No memory | **0.790** | 0.942 | 0.831 | 1.51 | – |
| FIFO 5 | 0.764 | 0.856 | 0.877 | 6.14 | 168 / 58 |
| EMA | 0.740 | 0.825 | 0.877 | 7.98 | 170 / 68 |
| Novelty, 8 entries, τ 0.90 | 0.659 | 0.714 | 0.895 | 16.21 | 161 / 161 |
| Novelty 8, relevant only (≥ 0.8) | **0.794** | 0.928 | 0.846 | 2.21 | 89 / 44 |
| Novelty 8, fallback (2nd pass) | 0.664 | 0.732 | 0.876 | 14.43 | 120 / 126 |
| Novelty 8, memory matches at conf ≥ 0.1 | 0.673 | 0.751 | 0.866 | 12.80 | 127 / 125 |

- **Memory helped on frames 1–300:** +2 to +6 IoU points per 100 frames.
- **It collapsed on frames 501–600** (novelty bank 0.730 → 0.363).
- **Cause, traced per stored entry:**
  - The harmful entries came from the crossing plaza (frames 440–493).
  - Those entries were accurate: 93–100% of each source frame's focus area was labelled sidewalk.
  - But they are grey-paver sidewalk, and after the crossing they matched the grey road.
- **Cosine to the current prompt hardly separates helpful from harmful entries** (median 0.59 vs 0.53). That is why the relevance filter cut the gains along with the errors.
- **"Trusted" embeddings can still match a different surface in a later scene.**
- **Frames with no prompt box:**
  - All 43 lie in the crossings (frames 349–496), where there is almost no labelled sidewalk.
  - Growing memory matches there from the previous frame's focus area, from the user's forward corridor or from the bottom rows made no useful difference.
  - Rule set by the user: frames where SegFormer finds no sidewalk **stay unlabelled** (no anchor).

### Round 2: SegFormer veto on memory-added pixels
Memory matches may not add pixels SegFormer is confident (> p) are road, or any non-walkable class. This reuses the frame's own SegFormer output (`SidewalkNavigator.veto_mask`).

| Variant | IoU | P | R | Wrong added (Mpx) | Frames better / worse | Frames 501–600 |
|---|---|---|---|---|---|---|
| No memory | 0.790 | 0.942 | 0.831 | 1.51 | – | 0.730 |
| FIFO 5, road > 0.5 | 0.810 | 0.946 | 0.849 | 1.36 | 157 / 41 | 0.749 |
| FIFO 5, non-walkable > 0.5 | 0.808 | 0.952 | 0.843 | 1.11 | 150 / 36 | 0.745 |
| FIFO 5, non-walkable > 0.8 | 0.823 | 0.948 | 0.862 | 1.34 | 189 / 26 | 0.755 |
| FIFO 3 / 10, non-walkable > 0.5 | 0.806 / 0.812 | 0.951 / 0.952 | – | – | – | – |
| EMA, non-walkable > 0.5 | 0.808 | 0.951 | 0.843 | 1.12 | 152 / 42 | 0.753 |
| Novelty 8, non-walkable > 0.5 | 0.816 | **0.956** | 0.849 | 0.95 | 204 / 46 | 0.768 |
| **Novelty 8, non-walkable > 0.8** | **0.836** | 0.946 | **0.877** | 1.45 | **261 / 43** | **0.777** |

### Round 3: bank size × add threshold (non-walkable veto > 0.8, no anchor)
| Entries | τ 0.85 | τ 0.90 | τ 0.95 | Frames worse |
|---|---|---|---|---|
| 4 | 0.820 | 0.825 | 0.826 | 30–34 |
| **8** | 0.830 | **0.836** | 0.835 | 37–43 |
| 12 | 0.832 | 0.837 | 0.836 | 48 |
| 16 | 0.834 | 0.838 | 0.839 | 47–52 |

- **The gain levels off at 8 entries:** 4 → 8 adds +0.011, and 8 → 16 adds only +0.003 while making more frames worse.
- **τ 0.85 is slightly worse at every size.** Most embeddings sit near 0.9 to each other, so storing only those below 0.85 rejects useful ones.
- **Banks stay full** (8 holds 7.9 on average), so eviction by usefulness decides what is kept.
- **Precision is 0.945–0.949 at every size.**

### Blind overlays (full pipeline, frames 1–600)
`render_yoloe_memory.py`, `runs/yoloe_memory_overlay/`: tiles A–D in random order, key in `key.json`. Stills are in `no_box/` (43), `weak/` (15), `disagree/` (15) and `random/` (10), plus videos.

| Tile | Method | IoU | Routes found | Unsafe routes | Best tile on |
|---|---|---|---|---|---|
| **C** | **Novelty 8, τ 0.90, non-walkable veto > 0.8** | **0.832** | **371** | 49 | **256** |
| A | FIFO 5, non-walkable veto > 0.8 | 0.819 | 361 | 50 | 193 |
| D | Novelty 8, τ 0.90, non-walkable veto > 0.5 | 0.815 | 362 | 40 | 96 |
| B | No memory | 0.790 | 339 | 43 | 55 |

- **Mean IoU per 100 frames, C vs B:**

  | Frames | No memory (B) | C |
  |---|---|---|
  | 1–100 | 0.772 | 0.801 |
  | 101–200 | 0.853 | 0.881 |
  | 201–300 | 0.803 | 0.868 |
  | 301–400 | 0.533 | 0.560 |
  | 401–500 | 0.468 | 0.513 |
  | 501–600 | 0.726 | 0.773 |

- **C was adopted (Nov 27).**
- **The lower veto (D, 0.5) leaves blocky holes:** SegFormer's 1/4-resolution output removes shadowed paving. That is visible in `disagree/0208.jpg`.

### Why sidewalk found in one frame is missed in the next
The test took C through the full pipeline, frames 1–600. It measured labelled sidewalk that the previous frame's final focus area covered but this frame's misses, at the same pixels, so it is approximate while the camera moves. That is **4.6%** of all labelled sidewalk.

| Cause | Share |
|---|---|
| No YOLOE match there (current prompt or memory) | 53% |
| Matched, but not 4-connected to SegFormer's focus area | 24% |
| Vetoed (SegFormer non-walkable > 0.8) | 17% |
| Removed by the obstacle cut | 6% |

- **Memory stores what sidewalk looks like, not where it was.** Nothing carries a region forward directly.
- **Frame 26 (the largest single loss, 68k px):**
  - YOLOE with memory matched almost the whole sidewalk.
  - **54k px** were removed by the obstacle cut: SegFormer's focus area collapsed from 50k to 7.5k px, and tracking reported a false 492×163 px "confirmed obstacle" over the near pavement. It was gone by frame 27.
  - **12k px** were vetoed: SegFormer calls this brick lane between parked cars **road** (97–100% of the vetoed sidewalk on frames 25–27 and 60). The veto removes 17–34% of the labelled sidewalk on frames 25–27.
- **Decision (user):** keep the veto as is. "We lose this lane, but road stays safe." Memory never labels what SegFormer classifies as another class.

## Method
- **Data:** dataset_flip walk A, frames 1–600 only, at 960×540. Labels come from `eval_sidewalk.gt_mask`. Walk B mirrors walk A and was not used.
- **Hardware:** Apple M5 (MPS), system Python 3.9, ultralytics 8.4.174.
- **Full-pipeline tests** ran every frame in order (no real-time dropping), with `sidewalk_system` defaults except for the variant's options (`eval_yoloe_embeddings_pipeline.default_pipeline`).
  - The standard runs used `simulate_sidewalk.py --walks A`: live at 2 FPS, scoring the refined focus area.
  - The simulator now clears the memory after its warm-up frames.
- **Offline memory sweeps** cached SegFormer's focus areas, labels and veto masks once, and ran YOLOE + memory + growth per variant. They had no checks, tracking or cut.
  - Rounds 1–2 grew from the previous frame's focus area on no-box frames; round 3 used no anchor.
  - Times in round 3 are unreliable: it shared the GPU with a render.
- **IoU** is pooled over pixels unless "mean per-frame" is stated.

| Output | Where |
|---|---|
| Embedding studies | `runs/yoloe_embeddings/`, `runs/yoloe_embeddings_pipeline/` |
| Cutoff sweep (frames 1–100) | `runs/yoloe_conf/` |
| Box × cutoff overlays | `runs/yoloe_box_conf_overlay/` |
| Memory sweeps | `runs/yoloe_memory_eval/` (round 1), `_r2/` (veto), `_r3/` (size × threshold) |
| Blind memory overlays | `runs/yoloe_memory_overlay/` (`key.json`) |
| Standard runs | `runs/sidewalk_yoloe_inside005/` (no memory), `runs/sidewalk_yoloe_memory/` (novelty memory), `runs/sidewalk_yoloe_window8/` (current logic) |
| Current-logic overlay | `runs/yoloe_memory_current_overlay/` |
| Scripts | `eval_yoloe_embeddings_RETIRED.py`, `eval_yoloe_embeddings_pipeline.py`, `eval_yoloe_conf_RETIRED.py`, `render_yoloe_box_conf_RETIRED.py`, `eval_yoloe_memory_RETIRED.py`, `render_yoloe_memory.py`, `yoloe_memory.py` |

## Open questions and next steps
- **False obstacle boxes delete matched sidewalk** (frame 26). Options:
  - cap the box size;
  - skip the cut on frames where SegFormer's focus area collapses;
  - stop boxes that mostly cover YOLOE-matched sidewalk from being cut.
- **More unsafe routes with memory** (49 against 43). The wider walkable area reaches more flagged places; this needs a route-level look.
- **No spatial memory.** Carrying the previous frame's sidewalk forward with the camera motion (feature tracking already estimates it) could recover the "found last frame, missed now" pixels. It would sit alongside the embedding memory.
- **24% of the misses are matched but not connected** to SegFormer's focus area. **Resolved Nov 27:** the connectivity filter was dropped (see the Propagation and Memory Rules summary).
- **One labelled walk.** All scores come from walk A. The HoloLens window (1:30–2:30) can show behaviour on unlabelled footage.
