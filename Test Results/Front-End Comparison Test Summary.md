# Front-End Comparison: My Model vs Off-the-Shelf Segmenters

**Date:** November 30, 2026

**Question:** does my model find the sidewalk better than well-known off-the-shelf segmentation models, used out of the box?

**How it was tested:**
- Each comparison model replaces only my segmentation step. Its sidewalk mask then goes through the rest of my pipeline unchanged: largest region → focus area, Sobel check, colour check, feature tracking and navigation.
- The YOLOE expansion runs only on my model. That was the user's choice, so the comparison models run without it.
- Every model is replayed live like `simulate_sidewalk.py`: dataset_flip walk A frames 1–100, arriving at 2 FPS. The pipeline always takes the newest frame and drops frames that arrive while it is busy. Lag and dropped frames count against the score.
- Accuracy is per pixel at 960×540 against the labelled sidewalk.
- Apple MPS GPU. Each model ran in its own process, so its memory and CPU figures are its own.

**Update, December 6:** the comparison was rerun on the current pipeline (DP planner) at a **10 FPS** camera, adding NVIDIA's smallest SegFormer (**B0**), and on WalkingTours 8:00–10:00. See [Rerun on the current pipeline at 10 FPS](#rerun-on-the-current-pipeline-at-10-fps-december-6). At 10 FPS my model keeps up (≈74 ms), SegFormer-B5 and DINOv2-S drop 65–79% of frames, and **SegFormer-B0 nearly matches my model on walk A (live IoU 0.800 vs 0.812) at lower latency (62 ms) but lower precision (0.891 vs 0.956)**.

**Answer:** on these 100 frames my model had the highest live IoU (**0.780**) of the 9 off-the-shelf models tested, and the lowest latency apart from YOLOE's text prompt (66 ms), which found almost no sidewalk. The closest was Meta's **DINOv2 ViT-S/14 with its ADE20K head (0.717)**. This does **not** yet show that my model generally beats them: the test frames are part of the data my model was tuned on (see Limits).

## Results at a glance

| Model | Trained on | Live IoU | Precision | Recall | F1 | Front end only IoU | Frames processed | Latency mean |
|---|---|---|---|---|---|---|---|---|
| **Mine** (SegFormer-B2, 0.8 cutoff, YOLOE expansion) | ADE20K | **0.780** | **0.973** | **0.798** | **0.877** | 0.723 | 100/100 | 150 ms |
| DINOv2 ViT-S/14 + Meta ADE20K head | ADE20K | 0.717 | 0.967 | 0.735 | 0.835 | **0.739** | 100/100 | 403 ms |
| SegFormer-B5 (640) | ADE20K | 0.548 | 0.942 | 0.568 | 0.708 | 0.568 | 100/100 | 317 ms |
| DINOv2 ViT-B/14 + Meta ADE20K head | ADE20K | 0.522 | 0.934 | 0.542 | 0.686 | 0.611 | 62/100 | 807 ms |
| DINOv2 ViT-L/14 + Meta ADE20K head | ADE20K | 0.408 | 0.880 | 0.432 | 0.580 | 0.524 | 21/100 | 2386 ms |
| SAM 2.1-L, prompted with my focus box | – | 0.251 | 0.960 | 0.254 | 0.401 | 0.282 | 54/100 | 929 ms |
| SegFormer-B5 (1024) | Cityscapes | 0.013 | 0.676 | 0.013 | 0.026 | 0.021 | 58/100 | 866 ms |
| YOLOE-11L, text prompt "sidewalk" | – | 0.010 | 0.995 | 0.010 | 0.020 | 0.011 | 100/100 | 67 ms |
| Mask2Former Swin-L (1824×1024) | Cityscapes | 0.003 | 0.352 | 0.003 | 0.005 | 0.007 | 21/100 | 2480 ms |
| PIDNet-L (1824×1024) | Cityscapes | 0.000 | 0.058 | 0.000 | 0.000 | 0.000 | 100/100 | 220 ms |

- **Live** scores every camera frame with the newest result that was ready, so slow models are penalised.
- **Front end only** scores each model's own sidewalk mask on the frames it processed, with no lag and no pipeline.
- SAM 2 and YOLOE ran in both the Cityscapes and ADE20K runs. The table shows the Cityscapes run; the ADE20K run gave SAM 2 0.241 and YOLOE 0.010.

## Final run: Mine vs DINOv2 ViT-S on all 600 frames of walk A
- Same live test at 2 FPS, frames 1–600 (`runs/front_end_comparison_ade20k_600/`).
- Overlay: `final_mine_vs_dinov2_s_600.mp4`, mine on the left, DINOv2-S on the right.

| Model | Live IoU | Precision | Recall | F1 | Front end only IoU | Frames processed | Latency mean / p95 | Result age mean | Near-field coverage | Routes ok / unsafe / no path / no destination |
|---|---|---|---|---|---|---|---|---|---|---|
| **Mine** | **0.821** | **0.962** | **0.849** | **0.902** | 0.786 | **600/600** | **137 / 179 ms** | **142 ms** | **89.6%** | 369 / 46 / 90 / 95 |
| DINOv2 ViT-S/14 ADE20K | 0.694 | 0.859 | 0.783 | 0.819 | 0.788 | 417/600 | 709 / 916 ms | 928 ms | 86.0% | 217 / 44 / 107 / 49 |

- **My model's 0.821** matches the YOLOE System Summary's live result on the same frames, so the comparison harness reproduces the earlier test.
- **The front ends are tied over the whole walk** (0.786 vs 0.788). Live, mine leads by 0.127 IoU, with much higher precision (0.962 vs 0.859) and a result about 6.5× fresher.
- **DINOv2-S ran slower here than on the 100-frame run.**
  - Its segmentation step rose from ~450 ms on frames 1–100 to 600–630 ms for the rest of the walk, against 368 ms in the 100-frame run. It therefore dropped 30% of frames.
  - My model held steady at ~38 ms throughout.
  - DINOv2-S does the same compute on every frame, so the slowdown came from the machine, not the footage.
  - Right after the run, macOS background jobs were busy: an XProtect scan (92% CPU) and `mediaanalysisd` (56% CPU), Photos' image analysis, which also uses the GPU. GPU-heavy DINOv2-S suffers far more from sharing than my model. It is likely, though not proven, that these jobs overlapped its run.
  - On an idle machine, expect DINOv2-S closer to its 100-frame speed (~400 ms, about 100% of frames at 2 FPS) and a smaller live gap. Its front-end accuracy is unaffected.

## What we learned

### 1. Cityscapes models call the walkway "road"
- SegFormer-B5, Mask2Former Swin-L and PIDNet-L, all trained on Cityscapes, scored about 0.
- They label **97–100% of the labelled sidewalk `road`**.
- It is not a bug in the test. On the same frames they label the real road right (93–96%), and vegetation, buildings and sky largely right (PIDNet 98% vegetation, 86% road, 69% sky; B5 99% vegetation, 70% building).
- Cityscapes was filmed from a car, so these models treat all flat ground ahead of the camera as road, and have no separate class for this walkway.
- In the class-mapping check, adding `terrain` to their sidewalk class changed nothing that mattered.

### 2. Counting road as walkable makes them look good, misleadingly
- I reran the three Cityscapes models live with `road` counted as walkable, as a diagnostic.
  - PIDNet-L: live IoU 0.823, above my 0.780.
  - SegFormer-B5: 0.730.
  - Mask2Former: 0.687.
- Precision falls to 0.78–0.84, against my 0.973. Those models then mark the real roadway walkable; the overlay shows the walkable area spilling past the kerb onto the road.
- These frames hold little road (2.6% of pixels, against 26% sidewalk), so this costs them little here. On a real street it would send the wearer into traffic.
- This run is kept out of every ranking. Its overlays carry a red "ROAD COUNTED AS WALKABLE" banner.

### 3. ADE20K models are the real competition
- With ADE20K-trained models, counting ADE `sidewalk` + `path` as walkable like my model, the gap closes.
- **DINOv2 ViT-S** came closest: live IoU 0.717 against my 0.780. Its own sidewalk mask is slightly better than mine, 0.739 vs 0.723.
- That front-end comparison is lopsided. My 0.723 is after the 0.8 confidence cutoff; DINOv2's is its raw best-guess mask. Raw against raw, my SegFormer-B2 scores **0.806** against DINOv2-S's 0.739.
- So my front end is already stronger on these frames. The confidence cutoff gives up some coverage for precision, and the YOLOE expansion and later stages win it back live.
- All the ADE20K models miss sidewalk the same way: SegFormer-B5 and DINOv2-S label 99–100% of their missed sidewalk `road`. My misses are 61% `road` and 37% sidewalk that fell below the 0.8 cutoff.

### 4. Bigger is not better on this footage
- **DINOv2:** front-end-only IoU fell as the model grew. ViT-S scored 0.739, ViT-B 0.611 and ViT-L 0.524, measured with no time pressure. ViT-B and ViT-L are also too slow for 2 FPS and dropped 38% and 79% of frames.
- **SegFormer:** ADE20K B5 scored 0.568 raw, against my B2's 0.806 raw.
- Rankings between off-the-shelf models look unstable on a stretch this short.

### 5. Speed
- 2 FPS gives a 500 ms budget per frame. Speeds below are the most frames per second each model could take without dropping any (1000 ms ÷ its slowest frame).

| Model | Latency mean / p95 / max | Segmentation only (mean) | Top speed with no drops | Updates per second at a faster camera |
|---|---|---|---|---|
| Mine | 150 / 194 / 218 ms | 50 ms | ~4.5 FPS | ~6.5 |
| DINOv2 ViT-S | 403 / 443 / 492 ms | 368 ms | ~2 FPS | ~2.5 |

- DINOv2-S kept up with all 100 frames, but only just: its slowest frame took 492 ms.
- At a 30 FPS camera neither model processes every frame, so freshness matters.
  - **Mine:** results ~0.15–0.2 s old, about 0.2–0.3 m of walking at 1.4 m/s.
  - **DINOv2-S:** results ~0.4 s old, about 0.6 m.
- A faster frame rate was not tested. dataset_flip frames are about one step apart, so replaying them faster would simulate walking faster, not a faster camera.

### 6. Text and prompt models
- **YOLOE text prompt.** Its text prompts find objects, not ground surfaces. Asked for "car", it found cars at 0.91 confidence; "sidewalk" never scored above 0.033, against a default cutoff of 0.25.
- **SAM 2.1-L.** Prompted with my own focus box, it returned only part of the sidewalk: precision 0.96, recall 0.25. It was also too slow at about 0.93 s per frame.

## Class-definition skew checks
Script: `check_class_skew.py`. It runs four checks:
- Live IoU ranking with a ±5 px band around the labelled sidewalk edge left out, to remove the kerb-line convention.
- Live F1 ranking with the same band left out.
- Front-end ranking under each model's best other class set: sidewalk only, + terrain, + earth + grass.
- No model's IoU moving by more than 0.03 under any of those class sets.

| Run | Verdict | Detail |
|---|---|---|
| Cityscapes | 3 of 4 checks passed | The one failure: Mask2Former and YOLOE swap 4th and 5th place when terrain counts (0.012 vs 0.011). Rerun live: Mask2Former 0.011 vs YOLOE 0.010. The top three never moved. |
| ADE20K | **Not skewed**, 4 of 4 passed | No model's score moved with other ADE classes. Every ADE model used the same sidewalk + path classes as mine. |

- The labels themselves are Cityscapes-style: sidewalk, road, vegetation, building, sky, car, pole, rider. There are no path, terrain, kerb or crosswalk labels, so any built-in bias would favour the Cityscapes models.
- 97% of my false positives fall on unlabelled pixels.

## Limits
1. **Tuned on the test data.**
   - My 0.8 confidence cutoff, the YOLOE settings, and the Sobel and colour thresholds were all chosen on dataset_flip walk A frames 1–600.
   - The steps after the front end were tuned on SegFormer-B0/B2 masks.
   - This test uses frames 1–100 of that walk, so my model is tested in-sample. This is the main reason the result cannot be generalised yet.
2. **One short stretch.** About 50–70 m of one sidewalk, in one city, in daylight.
3. **Strong models not tested.**
   - Mapillary Vistas models (street-level imagery from many viewpoints, with sidewalk, kerb and crosswalk classes), e.g. `facebook/mask2former-swin-large-mapillary-vistas-semantic`.
   - OneFormer, Mask2Former, BEiT and InternImage trained on ADE20K.
   - Sidewalk-specific checkpoints, e.g. tobiasc SegFormer B0/B3, already in the Hugging Face cache.
4. **DINOv2 ran single-scale.** Meta's published scores use multi-scale testing, which is more accurate but slower.
5. **No ADE20K PIDNet exists.** The official release and MMSegmentation only have Cityscapes and CamVid weights, so PIDNet was dropped from the ADE20K run.

**To settle it:**
- Label 50–100 frames my model was not tuned on (e.g. HoloLens 2, 1:30–2:30) and rerun both comparisons.
- Add a Mapillary Vistas Mask2Former and a sidewalk-specific checkpoint.

## Model setup

| Model | Checkpoint | Input | Walkable classes |
|---|---|---|---|
| Mine | `nvidia/segformer-b2-finetuned-ade-512-512`, fp16, + YOLOE-v8-S | 512×512 | sidewalk + path, summed softmax > 0.8 |
| SegFormer-B5 ADE20K | `nvidia/segformer-b5-finetuned-ade-640-640`, fp32 | 640×640 (processor default) | sidewalk + path |
| DINOv2 S / B / L | `facebook/dinov2-{small,base,large}` + Meta's `dinov2_vit{s,b,l}14_ade20k_ms_head.pth` | short side 640, 640 px windows at stride 320 | sidewalk + path |
| SegFormer-B5 Cityscapes | `nvidia/segformer-b5-finetuned-cityscapes-1024-1024` | 1024×1024 (processor default) | sidewalk |
| Mask2Former Swin-L | `facebook/mask2former-swin-large-cityscapes-semantic` | 1824×1024 (the default squashes frames to 384×384) | sidewalk |
| PIDNet-L | official model code (`pidnet_model.py`) + `LibreYOLO/LibrePIDNetl-sem` weights | 1824×1024 | sidewalk |
| SAM 2.1-L | `facebook/sam2.1-hiera-large`, box = largest rectangle in my focus area | 1024 (processor default) | its mask |
| YOLOE-11L | `yoloe-11l-seg.pt`, text prompt "sidewalk", conf 0.25 | 640 | its masks |

- The DINOv2 heads are Meta's released ones: BatchNorm + 1×1 conv over the final-normed patch tokens of the last 4 layers.
- I rebuilt Meta's sliding-window inference without mmsegmentation. On test frames it labels road 89–94%, vegetation 93%, building 98% and sky 86–88% correctly.
- The windows run one at a time; batched, ViT-L took 21 s per frame instead of 2.3 s.

## Files
- **Scripts** (`Evaluation and Overlays/`):
  - `compare_front_ends.py`: `--suite cityscapes` or `--suite ade20k`, `--variant`, `--walkable`, `--summarize`.
  - `check_class_skew.py`: the skew checks.
  - `pidnet_model.py`: the official PIDNet code, MIT licence.
- **Cityscapes run:** `runs/front_end_comparison/`.
  - `comparison.md`, `class_skew.md`, `comparison_grid.mp4`.
  - Road diagnostic: `comparison_grid__ROAD_WALKABLE.mp4`, `*__sidewalk+road/`.
  - Terrain rerun: `mask2former_swinl__sidewalk+terrain/`.
- **ADE20K run:** `runs/front_end_comparison_ade20k/`.
  - `comparison.md`, `dinov2_comparison.md`, `class_skew.md`, `comparison_grid.mp4`, `dinov2_comparison_grid.mp4`.
  - 100-frame overlay, mine vs DINOv2 ViT-S: `final_mine_vs_dinov2_s.mp4`.
- **600-frame final run:** `runs/front_end_comparison_ade20k_600/`.
  - **Final overlay, mine vs DINOv2 ViT-S, all 600 frames:** `final_mine_vs_dinov2_s_600.mp4`.
- **Overlay quirk:** the legend on comparison-model tiles still says "SegFormer sidewalk outside focus". The legend text comes from `simulate_sidewalk.py`; on those tiles it means that model's sidewalk.

## Other changes this session
- **Codebase split into two folders.**
  - `AI Glasses Model/` holds only the 7 modules `sidewalk_system.py` runs: `sidewalk_system`, `sobel_texture`, `color_difference`, `feature_tracking`, `navigation`, `yoloe_expand`, `yoloe_memory`.
  - Everything else went to `Evaluation and Overlays/`.
  - Eval scripts add the model folder to `sys.path`, and script paths in docstrings and the README point to the new folders.
  - Scripts must be run from the repo root.
- **`gmm_color_RETIRED.py`:** stray characters at the top were fixed by the user.
- **Retired scripts that still fail to import** (this predates the move):
  - `eval_focus_models`, `render_focus_models`, `eval_yoloe_conf`, `eval_yoloe_embeddings` and `eval_yoloe_memory` use functions since removed from `yoloe_expand`.
  - `render_yoloe_box_conf_RETIRED.py` imports the old name `render_focus_models`.
- **Installed:** `scipy`, `ftfy` and `clip`.
  - `clip` came from Ultralytics' CLIP repository with a classic `setup.py` added, because the system pip 21.2.4 and setuptools 58 can't build it.
  - An empty `UNKNOWN` package, left by Ultralytics' own auto-install, was removed.
- **Weights:**
  - PIDNet's official Google Drive links return 404; the Hugging Face copy of the official checkpoint is used instead.
  - All new weights are in `runs/weights/`.

## Held-out check: Aria walk 1, 0:30-2:30 (unlabelled fisheye)
Run with `Evaluation and Overlays/compare_aria.py`. The replay is live at the video's 10 FPS camera with frames at 960x720, and the Mac was idle. Outputs are in `runs/front_end_comparison_aria/`, including the side-by-side overlay `aria_mine_vs_dinov2_s.mp4`. There are no labels, so there is no IoU. The near field is the bottom 40% of the frame, which is mostly walkway in this section.

| | Mine | DINOv2-S |
|---|---|---|
| Frames processed | 1151/1200 | 435/1200 |
| Latency mean (front-end inference) | 97 ms (27 ms) | 276 ms (204 ms; 4:3 needs 2 windows, not 3) |
| Near field walkable, live | 10.7% | 9.3% |
| Near field walkable, front end only | 7.1% | 11.8% |
| Near field called "road" (ADE argmax) | 49.7% | 55.6% |
| Routes found | 103 (+15 unsafe) | 0 |

**Result:** DINOv2-S does not fix the fisheye domain shift. It calls slightly more of the walkway "road" than SegFormer-B2 does (56% against 50%). Its front end marks somewhat more walkway (12% against 7%). After the pipeline, it ends up below your model live, and it found no routes. The held-out check does not show better generalisation, so there is no case for speeding DINOv2 up. The Aria problem is the camera and taxonomy (the walkway reads as "road"). Possible fixes are fine-tuning on head-worn or fisheye footage, or undistorting frames before segmentation. Swapping the backbone does not fix it.

## Rerun on the current pipeline at 10 FPS (December 6)
Script: `Evaluation and Overlays/compare_models_overlay.py`. Outputs: `runs/model_comparison/`.

**What changed from the Nov 30 runs:**
- **Current pipeline:** DP route planner, horizon crop, and the rest of the current defaults. My model is built by `simulate_sidewalk.build_navigator`, exactly as the live simulation builds it.
- **Camera rate 10 FPS**, up from 2 FPS, so each model has a 100 ms budget per frame instead of 500 ms.
  - **Walk A** frames 1–600 was recorded at ~2 FPS, with frames about one step apart. It is replayed **5× faster** (`--playback-speed 5`), so frames arrive every 100 ms. The tracker's motion stays per recorded frame. This is the walk at 5× walking speed, so treat it as a load test that matches a 10 FPS camera's arrival rate.
  - **WalkingTours** 8:00–10:00 is a true 10 FPS camera: every 3rd frame of the 30 FPS video.
- **Fixed machine settings** (`bench_env`) on every run: mains power, pinned threads, busy-wait idle. Every run is marked `controlled: true`.
- **One model per process.** Each dataset runs each model once, and the comparisons share those runs.
- **Models.**
  - Best set: NVIDIA SegFormer-B5 ADE20K (640) and Meta DINOv2 ViT-S/14 + ADE20K head, the best and also the lightest NVIDIA and Meta models of the Nov 30 test.
  - Light set: NVIDIA **SegFormer-B0 ADE20K** (512, 3.7 M parameters, argmax sidewalk + path, fp32, out of the box) and DINOv2 ViT-S/14.
  - **SAM 2.1-tiny was left out** (user's decision). It segments only inside a box taken from my SegFormer-B2 focus area, so it is not a stand-alone Meta model: its result depends on my front end. DINOv2 ViT-S remains the lightest Meta model that segments on its own.

### Walk A, frames 1–600, live at 10 FPS (labelled)

| | My model | NVIDIA SegFormer-B0 | NVIDIA SegFormer-B5 | Meta DINOv2 ViT-S |
|---|---|---|---|---|
| Live IoU | **0.812** | 0.800 | 0.568 | 0.587 |
| Precision / recall | **0.956** / 0.843 | 0.891 / **0.887** | 0.796 / 0.664 | 0.779 / 0.703 |
| F1 | **0.896** | 0.889 | 0.724 | 0.739 |
| Front end only IoU (no lag, no pipeline) | 0.787 | **0.808** | 0.775 | 0.788 |
| Frames processed | 598/600 | **600/600** | 212/600 (65% dropped) | 151/600 (75% dropped) |
| Latency mean / p95 | 74 / 101 ms | **62 / 68 ms** | 283 / 289 ms | 399 / 420 ms |
| Result age (capture to result), mean | 76 ms | **62 ms** | 333 ms | 448 ms |
| Routes ok / no path / no destination | **418** / 111 / 69 | 409 / 133 / 58 | 126 / 66 / 20 | 95 / 49 / 7 |

### WalkingTours Singapore 8:00–10:00, live at 10 FPS (unlabelled: no IoU)

| | My model | NVIDIA SegFormer-B0 | NVIDIA SegFormer-B5 | Meta DINOv2 ViT-S |
|---|---|---|---|---|
| Frames processed | 1,189/1,199 | **1,199/1,199** | 391/1,199 (67% dropped) | 252/1,199 (79% dropped) |
| Latency mean / p95 | 75 / 108 ms | **61 / 65 ms** | 308 / 328 ms | 476 / 603 ms |
| Result age, mean | 78 ms | **61 ms** | 358 ms | 527 ms |
| Routes ok / no path / no destination | **767** / 259 / 163 | 670 / 380 / 149 | 271 / 69 / 51 | 172 / 50 / 30 |

### What we learned
1. **At 10 FPS, speed decides the live score.**
   - On walk A, the three front ends' own masks are almost equally good: front-end-only IoU 0.775–0.808.
   - SegFormer-B5 and DINOv2-S keep only 25–35% of frames, and their results are 0.33–0.45 s old.
   - That lag pulls their live IoU down to 0.57–0.59 and their precision below 0.80. Each mask is drawn on ground the wearer has already moved past.
   - At 2 FPS (Nov 30), DINOv2-S scored 0.694 live on the same frames. At 10 FPS it scores 0.587.
2. **SegFormer-B0 is a serious contender.**
   - It is the only model faster than mine (62 ms against 74 ms), and it never drops a frame.
   - On walk A, its own mask is the best of the four (0.808 against my 0.787). Live, it is almost level with my model: IoU 0.800 vs 0.812, F1 0.889 vs 0.896.
   - My model's lead is **precision**: 0.956 against 0.891. B0 marks more ground walkable that is not labelled sidewalk; on a real street that is the dangerous error. That precision comes from my 0.8 confidence cutoff and the YOLOE stage.
   - **On WalkingTours, B0 finds fewer routes** (670 against 767) and returns no path more often (380 against 259), while keeping every frame. That footage has no labels, so this is a difference in routes found, not proof of wrong masks.
   - Walk A is in-sample for my model (its thresholds were tuned on it); B0 ran out of the box.
   - **Done (Dec 6, SegFormer Front End Test Summary):** inside my model, B0 with the 0.8 cutoff and YOLOE fell to 0.770. B1 matched B2 on IoU, but **B2 was kept**: on review, B1 labels sidewalk-like objects such as light-coloured tree trunks as sidewalk, and B2 does not.
3. **My model meets the latency target live** on both datasets: mean 74–75 ms, under 100 ms. Its p95 is 101–108 ms, so the slowest 5% of frames go over. It drops 0.3–0.8% of frames.
4. **Repeatability.** Walk A was run twice with the same settings, before and after the overlay rework. Results agreed within about 0.01 IoU and 1 ms of my latency:

   | | First run | Second run |
   |---|---|---|
   | My model, live IoU / latency | 0.814 / 74 ms | 0.812 / 74 ms |
   | SegFormer-B5, live IoU | 0.579 | 0.568 |
   | DINOv2-S, live IoU | 0.597 | 0.587 |

   - The slow models move most, because which frames they catch varies from run to run.

### Overlays
Each overlay is in its own folder, and each video's file name repeats the folder name plus the dataset.

```
runs/model_comparison/
  walkA_frames1-600_10fps/ and WalkingTours_8m00s-10m00s_10fps/, each with:
    mine_only/                                                             my model alone
    mine_vs_nvidia-segformer-b5-ade20k_vs_meta-dinov2-vits14-ade20k/       best set
    mine_vs_nvidia-segformer-b0-ade20k_vs_meta-dinov2-vits14-ade20k/       light set
    model_runs/<model>/   summary.json, per_frame.csv, routes.json, plus the run logs
```

- **Style:** the presentation overlay's guide line, drawn on each frame. Nothing else is drawn; frames with no route are left plain.
- **Labels:** a title bar, then one label bar per model with its live numbers. Each company's logo sits top right of its tile.
- **Size:** 1280×720 tiles, so a comparison is 3840×840.
- **Timing:** the video runs at 10 FPS, in real time. Each tile holds **the frame its model last processed**, until the next result finishes, so a slow model freezes and jumps.
- **Drawing:** done after the live run, from the saved routes. It is never timed.
- **Earlier videos:** the first, technical-style comparison videos (masks and legend, which showed the camera's newest frame) are kept in `old_technical_style__mine_vs_nvidia-segformer-b5-ade20k_vs_meta-dinov2-vits14/`.

### Fixes and additions this round
- **`compare_front_ends.FrontEndNavigator`:** it was missing the DP planner state (`nav_planner`, `_nav_b`), so swapped-in front ends crashed on the current pipeline. Both are now set as in `SidewalkNavigator`.
- **New front ends:** `segformer_b0_ade` and `sam2_tiny` were added. `Sam2Box` now takes a checkpoint. `sam2_tiny` is registered but not used.
- **`simulate_sidewalk.render(show_processed=True)`:** each video frame shows the frame the newest finished result was computed on, held until the next result. The header gives both the processed frame and the camera's frame. The video then plays at the wall-clock rate.

