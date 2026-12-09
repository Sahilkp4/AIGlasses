# SegFormer Front End Tests: Summary

**Dates:** November 9, 2026 (B0 front end, margin method); November 20, 2026 (resolution, model choice, fp16, HoloLens 2); December 6, 2026 (NVIDIA B0 / B1 / B2 inside my model)

**Current outcome (November 20):** the default segmentation model is now **SegFormer-B2 trained on ADE20K by the SegFormer authors** (`nvidia/segformer-b2-finetuned-ade-512-512`). It runs in **fp16 on a GPU**, at a **512 x 512** input, with ADE20K `sidewalk` and `path` counted as walkable. It replaced the community B0 fine-tune (`tobiasc/segformer-b0-finetuned-segments-sidewalk`).

On labelled walk A, the full model's refined focus IoU rose from 0.654 to 0.821, and near-field coverage from 76.1% to 90.0%. On the HoloLens 2 recording (1:30-2:30), it plans a route in 18% of frames against 4% for B0, at 12.2 Hz.

The margin method, the frame shrink to 960 x 540 and the 512 x 512 squash from November 9 are unchanged. Two safety questions remain open:
- The HoloLens footage has no labels.
- B2 labels more of each hazard as walkable before the checks run (see Hazards left walkable).

**Update, December 6:** NVIDIA's own ADE20K **B0 and B1** were tested inside my model for the first time. The B0 adopted against on November 20 was the community `tobiasc` fine-tune, not NVIDIA's.
- **B1 with the 0.8 cutoff and YOLOE matched B2 on walk A** (live IoU 0.819 vs 0.814, 431 vs 416 routes) at **64 vs 73 ms**.
- **B0 with the same cutoff was worse** (0.770): the cutoff, tuned on B2, removes too much of B0's less-confident sidewalk.
- **B0 on its own labels** scored 0.797 at 26 ms, with lower precision (0.906).
- **Decision: B2 stays the default.** The user reviewed the overlay. B2 is the most accurate: many surfaces that look like sidewalk, such as light-coloured tree trunks, B2 correctly does not label sidewalk, but B1 does. See [December 6](#december-6-nvidia-b0--b1--b2-inside-my-model).

## Current status
### Current design
| Setting | Value | Changed on Nov 20? |
|---|---|---|
| Frame shrink | Wider than 960 px: `INTER_AREA` to 960 wide (`camera_frame`) | No |
| Model | `nvidia/segformer-b2-finetuned-ade-512-512` (ADE20K, 150 classes) | **Yes** (was `tobiasc/segformer-b0-finetuned-segments-sidewalk`, 35 classes) |
| Walkable classes | `sidewalk`, `path` (`ADE20K_WALKABLE`), picked automatically from the checkpoint's labels | **Yes** (was `flat-sidewalk`, `flat-cyclinglane`, `flat-parkingdriveway`) |
| Model input | 512 x 512, OpenCV `INTER_LINEAR`, aspect squashed | No (912 x 512 tested and not adopted) |
| Precision | fp16 weights and input on a GPU (MPS, CUDA); fp32 on the CPU. Logits go back to fp32 before the margin | **Yes** (was fp32) |
| Colour and normalisation | BGR to RGB, ImageNet mean and SD | No |
| Post-processing | Margin method: best walkable logit minus best other logit at 1/4 resolution, bilinear upsample, > 0 | No |
| Checks, tracking, navigation | Unchanged; still tuned on B0's masks | No |

### Performance of the current model
| | B0 fp32 (old default) | **B2 ADE20K fp16 (new default)** |
|---|---|---|
| Walk A, full model, refined focus IoU (P / R) | 0.654 (0.861 / 0.731) | **0.821** (0.943 / 0.864) |
| Walk A, focus covers near-field sidewalk | 76.1% | **90.0%** |
| Walk A, route found (ok) / no path / unsafe | 353 / 166 / 17 of 600 | **398 / 109 / 9** of 600 |
| Walk A, latency mean / p95 (2 FPS) | 68 / 110 ms | 90 / 123 ms |
| HoloLens 1:30-2:30, route found | 35 of 953 processed frames (3.7%) | **131 of 734 (17.8%)** |
| HoloLens, update rate / frames dropped (20 FPS camera) | 15.9 Hz / 1.7% | 12.2 Hz / 24.3% |
| HoloLens, SegFormer inference / latency mean | 20 / 43 ms | 39 / 74 ms |
| HoloLens, capture to result, mean / p95 | 47 / 80 ms | 97 / 139 ms |

Both walk A rows come from the same current pipeline (`simulate_sidewalk.py --walks A`), so they compare like with like:
- B2: `runs/sidewalk_system_b2fp16/`.
- B0: `runs/sidewalk_system_b0_ref/`, run with `--model tobiasc/segformer-b0-finetuned-segments-sidewalk --no-fp16`.
- The simulator's "raw_model_baseline" line still scores raw B0 (`eval_sidewalk.MODEL`), so it reads 0.534 in both runs. It is a fixed reference, not the new model.

### Known limits of the current model
- **HoloLens accuracy is unmeasured.** There are no labels for that footage. "Route found" and "walkable share" measure how much is marked walkable, not whether it is right.
- **More hazard area enters the walkable mask.** The checks remove most of it, but the racks and the cover end up slightly more walkable than with B0 (see Hazards left walkable).
- **No bike-lane class.** ADE20K has none, so shared bike lanes are not walkable. Around 1:40 in the HoloLens clip, B0 covered the red bike lane and B2 does not.
- **The checks were tuned on B0.** With B2, the HoloLens run found 181 colour objects against 24 with B0, because the larger focus area gives the checks more to score. It has not been checked how many of these are false alarms.
- **Licence.** NVIDIA released the official SegFormer weights under its own source-code licence, which may restrict use to non-commercial research. Check before any commercial use.
- **Speed was measured on a Mac GPU (MPS) only,** not on the target device.

## November 20 tests
### Data and resolution
| Dataset | Resolution | Notes |
|---|---|---|
| `data/dataset_flip` | 3840 x 2160 JPEG, 1,200 frames | Frames 601-1200 mirror 1-600. Labels are polygons at 4K |
| `data/MicrosoftHolo2/rgb.mp4` | 1280 x 720, 20 fps, 13,273 frames | HoloLens 2 photo/video camera. About 4.3 Mbit/s (215 kbit per frame). No labels. `rgb_frames.jsonl` gives `pv_resolution` 1280 x 720 |

How a frame reaches SegFormer (unchanged):
- 4K or 1280 x 720 is shrunk to 960 x 540 (`INTER_AREA`, `camera_frame`, `LIVE_W = 960`).
- That is squashed to 512 x 512 (`INTER_LINEAR`, `_preprocess`).
- The logits come out at 128 x 128.
- The margin map is upsampled back to 960 x 540.

SegFormer therefore sees about 3% of a 4K frame's pixels, or about 28% of a HoloLens frame's.

The HoloLens window 1:30-2:30 has 1,200 frame slots. Of these, 969 are new camera frames and 231 are encoder repeats, which are left out. Live runs replay it at 20 FPS. Each frame that arrives while the model is busy is dropped.

### Test 5: full-resolution frames (SegFormer still at 512 x 512)
New `simulate_sidewalk.py --full-res` skips the 960 shrink, so the checks, tracking and navigation run on 1280 x 720 frames. SegFormer still squashes to 512 x 512, so segmentation barely changes. Output: `runs/holo2_0130_0230_fullres/`, overlay `runs/holo2_0130_0230_resolution_compare.mp4`.

| | 960 x 540 frames | 1280 x 720 frames |
|---|---|---|
| Latency mean / p95 | 43.0 / 59.4 ms | 57.4 / 82.3 ms |
| Frames dropped / update rate | 1.7% / 15.9 Hz | 9.4% / 14.6 Hz |
| Sobel / colour / navigation | 5.4 / 2.9 / 5.8 ms | 9.5 / 4.7 / 11.3 ms |
| Colour objects | 24 | 35 |

The stages after SegFormer cost about twice as much. Sobel flagged far more: about 19,000 px against 570 px at 2:00, much of it the textured path in front of the wearer. Pixel-tuned settings (Sobel 31 x 5 window, 50 px minimum blob, tracker priors, 8 px navigation grid) were left at their 960 values. **Not adopted.**

### Test 6: full-resolution SegFormer input (1280 x 720)
New `--model-in WxH|frame`. With `--full-res --model-in frame`, the whole system including SegFormer runs at 1280 x 720. Output: `runs/holo2_0130_0230_fullres_segformer/`, overlay `runs/holo2_0130_0230_segformer_fullres_compare.mp4`.

| | B0, 512 x 512 | B0, 1280 x 720 |
|---|---|---|
| Inference / latency mean | 19.9 / 43 ms | 153.8 / 196 ms |
| Update rate / frames dropped | 15.9 Hz / 1.7% | 5.1 Hz / 68.4% |
| Route found | 35 of 953 frames | 3 of 306 frames |
| Offline, 120 frames: frame labelled sidewalk | 9.2% | 4.8% |
| Offline: focus area | 6.2% | 2.1% |
| Offline: sidewalk in the bottom-centre (path ahead) | 16.8% | 7.5% |

B0 found less than half as much sidewalk at full resolution, and the focus area often landed on bushes. B0 was fine-tuned only on fixed 512 x 512 squashes with no random rescaling, so larger inputs make objects look bigger than anything it saw in training. This matches Test 1's larger squares. **Not adopted.**

### Which checkpoints are we using?
- **`tobiasc/segformer-b0-…` and `tobiasc/segformer-b3-…` are community fine-tunes.** They come from the Hugging Face fine-tuning blog, trained on `segments/sidewalk-semantic` (about 1,000 images, 35 classes). They use NVIDIA's ImageNet-pretrained MiT encoders (`nvidia/mit-b0`, `nvidia/mit-b3`), but the decode head and final weights are third-party. The paper's numbers do not describe them.
- **The paper's own checkpoints** are `nvidia/segformer-b{0..5}-finetuned-ade-512-512` (ADE20K, 150 classes, including `sidewalk`, `road`, `path`) and `nvidia/segformer-b{0..5}-finetuned-cityscapes-…` (19 classes, including `sidewalk`, `road`). They were trained with the paper's multi-scale recipe.
- **No SegFormer-B2 fine-tuned on `sidewalk-semantic` exists on Hugging Face.** The repos named "segformer-b2-…-sidewalk" are knife/gun and phone/laptop detectors (3 and 6 classes) or empty. The other sidewalk-semantic sizes available are B1 (`chainyo/segformer-b1-sidewalk`), B3 (tobiasc) and B4 (`nickmuchi`).

### Test 7: B0 against B3 (same author and dataset)
New `--model`. Output: `runs/holo2_0130_0230_b3/`, overlay `runs/holo2_0130_0230_b0_vs_b3.mp4`.

| | B0 | B3 |
|---|---|---|
| dataset_flip walk A, every 5th frame (120), sidewalk IoU | 0.673 | 0.804 |
| Focus IoU (P / R) | 0.667 (0.858 / 0.750) | 0.803 (0.916 / 0.867) |
| HoloLens live: inference / latency mean | 19.9 / 43 ms | 154.6 / 176 ms |
| HoloLens live: update rate / frames dropped | 15.9 Hz / 1.7% | 5.7 Hz / 64.9% |
| HoloLens live: route found | 35 of 953 | 13 of 340 |

B3 is a much better segmenter, but it is too slow for a 20 FPS camera in fp32. On the HoloLens walkway it also mostly fails to find the path. **Not adopted.**

### Why the HoloLens recording is hard
What B0 labels the path directly ahead as (bottom 35%, middle 40% of the frame, 30 frames per set):

| | dataset_flip | HoloLens, whole video | HoloLens, 1:30-2:30 |
|---|---|---|---|
| flat-sidewalk | 45% | 9% | 3% |
| flat-road | 14% | 49% | 69% |
| flat-cyclinglane | 10% | 15% | 12% |
| Mean top-class confidence | 0.90 | 0.84 | 0.88 |

Image quality, measured on the ground area (bottom 35% of the frame), median Laplacian variance:

| | dataset_flip | HoloLens |
|---|---|---|
| At 1280 x 720 | 2,800 | 408 |
| At 960 x 540 (what the system uses) | 3,136 | 525 |

- **The model is confident the path is road.** The HoloLens walkway is a wide, smooth grey aggregate surface. In dataset_flip and in `sidewalk-semantic`, sidewalks are pavers with kerbs beside an obvious road.
- **The recording itself is soft, about 7x less ground detail at the same resolution.** It is not our downscaling: shrinking 1280 to 960 removes almost nothing, and the score even rises. A crop shows smeared 8-16 px compression blocks on the aggregate. The likely causes are the low bitrate (4.3 Mbit/s for a moving, textured 720p scene) and the camera's own processing.
- **It is not motion blur.** In this window the exposure is about 0.4 ms at ISO 100, and the whole-video median is 0.6 ms at ISO 100. An earlier remark in this session about ISO 3200 and 33 ms described only the first frames and was wrong for this window.
- **The pixel-tuned stages were calibrated on dataset_flip:** Sobel threshold, tracker horizon row (`HORIZON_FRAC = 264/540`), motion priors and camera height.

### Test 8: NVIDIA's own B2, out of the box
Every 10th frame of walk A (60), argmax, against the labels. On the HoloLens video, what each model calls the path ahead. Only `sidewalk` counted for NVIDIA models. Script: `b2_test.py` (scratch).

| Model, input | dataset_flip sidewalk IoU (P / R) | HoloLens 1:30-2:30, path ahead | HoloLens whole video |
|---|---|---|---|
| tobiasc B0, 512 x 512 | 0.643 (0.79 / 0.77) | road 69%, sidewalk 0% | road 50%, sidewalk 10% |
| NVIDIA B2 Cityscapes, 1024 x 576 | 0.165 (0.77 / 0.17) | road 92%, sidewalk 1% | road 62%, sidewalk 4% |
| NVIDIA B2 Cityscapes, 1920 x 1080 | 0.129 (0.65 / 0.14) | road 78%, sidewalk 3% | road 59%, sidewalk 3% |
| **NVIDIA B2 ADE20K, 912 x 512** | **0.867 (0.91 / 0.95)** | road 52%, sidewalk 30%, path 3% | road 35%, sidewalk 20% |
| NVIDIA B2 ADE20K, 512 x 512 | 0.829 (0.92 / 0.89) | road 43%, sidewalk 35%, path 3% | road 30%, sidewalk 25% |

- **Cityscapes is unusable here.** It was trained from a car's dashboard, where sidewalks are thin strips at the frame edges.
- **ADE20K B2 was the most accurate model on dataset_flip without any fine-tuning.** It was also the least biased towards "road" on the HoloLens walkway, though road still wins there.

### Test 9: ADE20K B2 in the full pipeline (fp32, 512 x 512)
New `--walkable` option and automatic walkable classes: `sidewalk` and `path` for ADE20K. Output: `runs/holo2_0130_0230_b2_ade/`, overlay `runs/holo2_0130_0230_b0_vs_b2_ade.mp4`.

| HoloLens 1:30-2:30, live | B0 | B2 ADE20K fp32 |
|---|---|---|
| Route found | 35 of 953 (3.7%) | 75 of 387 (19.4%) |
| No destination | 260 (27%) | 60 (16%) |
| Inference / latency mean / p95 | 19.9 / 43 / 59 ms | 119 / 154 / 187 ms |
| Update rate / frames dropped | 15.9 Hz / 1.7% | 6.5 Hz / 60.1% |
| Colour objects | 24 | 103 |

In the overlay:
- **2:00:** B2's focus area covers the walkway (34% of the frame against 1%). The gravel tree pit is a hole and the route says "steer right".
- **2:20:** a route along the walkway, "steer straight".
- **1:40, the bike-lane stretch:** B2 loses the red bike lane and the footpath beside it (focus 0.6%, no destination), while B0 covers the bike lane.

### Test 10: aspect-preserving input, 912 x 512
`--model-in 912x512`, ADE20K B2, fp32:
- **The input was verified.** A forward hook on SegFormer's first layer saw a `(1, 3, 512, 912)` tensor, and the logits were `(1, 150, 128, 228)`. Nothing inside the model resizes: the pipeline calls the model directly, not through the Hugging Face image processor.
- **Every run now records the input.** `summary.json` stores `segformer_pixel_values_shape` and `segformer_logits_shape`.
- **Outputs:** `runs/holo2_0130_0230_b2_ade_912x512/`, overlay `runs/holo2_0130_0230_b2_ade_512_vs_912.mp4`.

The live run (234 ms inference, 3.6 Hz, 77.5% dropped) was distorted by lag, so the comparison below is lag-free. It ran all 969 HoloLens frames in order through the full pipeline, and every 5th frame of walk A (120). Results: `offline_aspect_compare.json`.

| | 512 x 512 | 912 x 512 |
|---|---|---|
| Inference | 120 ms | 243 ms |
| dataset_flip focus IoU (P / R) | 0.833 (0.941 / 0.878) | **0.868** (0.939 / 0.919) |
| dataset_flip sidewalk IoU | 0.842 | 0.870 |
| HoloLens route found | **20.1%** | 16.4% |
| HoloLens no path / no destination | 65% / 13% | 73% / 10% |
| HoloLens focus area, mean | 16.7% | 16.5% |
| HoloLens walkable share of path ahead | 33.9% | 32.8% |
| HoloLens colour objects | 236 | 103 |
| HoloLens tracked boxes per frame | 4.67 | 4.34 |

- **On sharp images it helps.** It adds 3.5 IoU points on dataset_flip, all from recall.
- **On the soft HoloLens video it doesn't.** Coverage is the same and routes are found less often, because the region is shaped differently, often with gaps near the wearer's feet. At 1:40 it marked the grass median as walkable.
- **It doubles inference time.** **Not adopted** for now; worth retesting once the footage is sharper.

### Test 11: fp16
New `--fp16`. Weights and input are half precision; logits go back to fp32 before the margin and upsampling.

| ADE20K B2, 512 x 512 | fp32 | fp16 |
|---|---|---|
| Offline inference mean / p95 | 123.8 / 128.2 ms | **50.1 / 51.6 ms** |
| dataset_flip focus IoU (P / R) | 0.8325 (0.941 / 0.878) | 0.8325 (0.941 / 0.878) |
| HoloLens mask pixels that differ (243 frames) | | 0.031% |
| Live inference / latency mean / p95 | 119 / 154 / 187 ms | **39 / 74 / 101 ms** |
| Live capture to result, mean / p95 | 191 / 267 ms | **97 / 139 ms** |
| Live update rate / frames dropped | 6.5 Hz / 60.1% | **12.2 Hz / 24.4%** |
| Live route found | 19.4% of processed frames | 18.0% |

fp16 is 2.5x faster at the same accuracy. In the side-by-side overlay (`runs/holo2_0130_0230_b2_ade_fp32_vs_fp16.mp4`), both show the same mask and route at the same moment; the fp16 side updates twice as often. About 100 ms from capture to result is about 14 cm of travel at walking pace. **Adopted.**

### Hazards left walkable (current pipeline, walk A)
This uses the November 9 metric: the share of each hand-outlined target inside the walkable mask, the focus area, and the refined focus after the checks. The full current pipeline (Sobel, colour, tracking, navigation) ran over all 600 frames in order. Frames: pothole and cone 129-135, racks 445/451/463, cover 21. Results: `runs/sidewalk_system_b2fp16/hazards_walkable.json`.

| Target | B0 fp32: walkable mask | B0: refined focus | B2 ADE20K fp16: walkable mask | B2: refined focus |
|---|---|---|---|---|
| Pothole | 52.8% | 32.0% | 65.2% | 31.4% |
| Cover | 100% | 77.6% | 100% | 82.8% |
| Cone | 17.0% | 6.2% | 47.1% | 7.8% |
| Racks | 16.9% | 0.3% | 72.7% | 5.7% |

- **B0's refined figures match November 9** (pothole 31.6%, cover 77.4%, cone 5.2%, racks 0.5%), so the measurement is consistent.
- **B2 itself labels much more of each hazard as walkable.** That is 3x as much of the cone and 4x as much of the racks. ADE20K seems to treat objects standing on the pavement as part of the sidewalk.
- **The checks and tracking remove most of it.** The pothole ends up the same, and the cone is within 2 points. But the **racks rise from 0.3% to 5.7%** and the **cover from 77.6% to 82.8%**. B2 depends more on the checks for safety than B0 did.
- **The same limits as before apply:** one pothole, one cover and three rack frames.

### Adopting the new front end
- **`sidewalk_system.py`:**
  - `MODEL = "nvidia/segformer-b2-finetuned-ade-512-512"`. The old checkpoint is kept as `B0_MODEL`.
  - New `ADE20K_WALKABLE = ("sidewalk", "path")` and `walkable_classes()`, which picks `SIDEWALK` or `ADE20K_WALKABLE` from the checkpoint's labels.
  - New `SidewalkNavigator` arguments: `model`, `model_in` (WxH or `"frame"`), `walkable`, `fp16`. With `fp16=None`, the default, fp16 is on for MPS or CUDA and off on the CPU.
  - `last_input_shape` and `last_logits_shape` record what SegFormer received and returned.
  - New command-line options: `--model`, `--model-in`, `--walkable`, `--fp16/--no-fp16` (in `add_model_in_arg`, shared with the simulator).
  - The docstring records the reasons and limits above.
- **`simulate_sidewalk.py`:**
  - New `--full-res`, which keeps a video source's own frame size. Masks now follow the frame size (`FRAME_W`, `FRAME_H`) instead of a fixed 960 x 540. The labelled dataset_flip path is unchanged.
  - The same model options as above.
  - `summary.json` records `model`, `walkable`, `dtype`, `frame_size`, `model_in` and the SegFormer tensor shapes.
- **`render_resolution_compare.py` (new):** puts any two overlay runs side by side, with each run's summary in a title bar.
- **`eval_segformer_input.py`, `eval_segformer_pipeline.py`:** pinned to `B0_MODEL` in fp32, because their recorded results (November 9 sections below) were measured on B0.
- **`README.md`:** the segmentation stage now describes the new default.
- **Restoring the old front end:** `--model tobiasc/segformer-b0-finetuned-segments-sidewalk --no-fp16`.

**Checks:**
- With no arguments, `SidewalkNavigator()` loads ADE20K B2 in `float16` on MPS (`float32` with `device="cpu"`), walkable `('sidewalk', 'path')`, input `(1, 3, 512, 512)`.
- `sidewalk_system.py --source data/dataset_flip --first 1 --last 4` printed JSON for every frame, at about 85 ms per frame after warm-up.
- A default HoloLens run (`runs/holo2_0130_0230_default_b2fp16/`) reproduced the fp16 run: 12.23 Hz, 24.3% dropped, 73.7 ms mean latency, a route in 131 of 734 frames.
- All changed scripts compile.

### Recommendations (November 20)
- **Label 50-100 HoloLens frames,** including the bike-lane stretch, grass edges and any obstacles. Score IoU and hazard walkability. Until then, the HoloLens gains count as coverage, not proven accuracy.
- **Re-tune the Sobel and colour checks on B2's masks,** watching the racks and the cover in particular, and the larger number of colour objects.
- **Improve the capture:** record at 1080p and 20+ Mbit/s, or save high-quality JPEG frames. Then retest 912 x 512, which gained 3.5 IoU points on sharp footage.
- **Fine-tune ADE20K B2 on HoloLens footage** (and `sidewalk-semantic`, with multi-scale augmentation). This would add a bike-lane or shared-path class and fix the "smooth path is road" confusion.
- **Benchmark on the target device.** All timings are from a Mac GPU.
- **Speed up the next stages.** Navigation (12 ms mean, 32 ms p95) and Sobel (8 ms) are now about a third of latency. Moving normalisation to the GPU (November 9 recommendation) is still untested.
- **Check NVIDIA's SegFormer licence** before any commercial use.
- **Still open from November 9:** stabilising the focus area on fragmented frames, and a fallback for frames with no Sobel reference.

### Limits (November 20)
- **One HoloLens clip (60 s) and no HoloLens labels.**
- **One labelled walk.** Walk B only mirrors it.
- **Sampled frames.** Several offline comparisons used every 5th or 10th frame (60-120 frames): the ranking is solid, the decimals are not.
- **Live timings vary between runs.** For example, ADE20K B2 fp32 inference measured 119 ms live and 124 ms offline.
- **One machine** (Apple GPU, MPS).

### Files (November 20)
- **Runs:**
  - `runs/holo2_0130_0230_live` (B0 reference)
  - `runs/holo2_0130_0230_fullres`, `runs/holo2_0130_0230_fullres_segformer`
  - `runs/holo2_0130_0230_b3`
  - `runs/holo2_0130_0230_b2_ade`, `runs/holo2_0130_0230_b2_ade_912x512`, `runs/holo2_0130_0230_b2_ade_fp16`
  - `runs/holo2_0130_0230_default_b2fp16`
  - `runs/sidewalk_system_b2fp16`, `runs/sidewalk_system_b0_ref`
- **Side-by-side overlays in `runs/`:**
  - `holo2_0130_0230_resolution_compare.mp4`
  - `holo2_0130_0230_segformer_fullres_compare.mp4`
  - `holo2_0130_0230_b0_vs_b3.mp4`
  - `holo2_0130_0230_b0_vs_b2_ade.mp4`
  - `holo2_0130_0230_b2_ade_512_vs_912.mp4`
  - `holo2_0130_0230_b2_ade_fp32_vs_fp16.mp4`
- **Saved results:** `offline_aspect_compare.json` and `hazards_walkable.json`, in the run folders above.
- **Scratch scripts, not in the repo:** the model-provenance checks, the out-of-the-box B2 test, the image-quality and class-distribution analysis, the lag-free 912 x 512 comparison, the fp16 benchmark and the hazard measurement were run from a scratch folder.

## November 9 tests: B0 front end and margin method
These sections are kept as written on November 9. Where later work changed a decision (model, precision), the Current status section above takes precedence.

**November 9 outcome:** Margin method adopted. `sidewalk_system.py` now builds the sidewalk mask with the margin method instead of argmax followed by a nearest upsample. The 512 x 512 input, the resize chain and the RGB conversion are unchanged. A 672 x 384 aspect-preserving input was tested and rejected: it scored higher IoU but left much more of the pothole walkable, and its overlay was judged poor on review.

On all 600 frames of walk A, the full model with the margin method scored 0.6529 IoU against 0.6496 before. Segmentation post-processing plus mask building fell from 2.33 to 1.44 ms per frame. No other output changed format, and the raw-model baseline was identical on every frame.

### Goal
Check whether stage 0 (shrinking the frame) and stage 1 (SegFormer preprocessing, inference and post-processing) let SegFormer label sidewalk as well as it can, while keeping runtime down and the model light. Each design detail was tested on its own:
- Shrinking the 4K frame to 960 x 540 before resizing to the model input
- BGR to RGB conversion
- Running argmax before upsampling
- Model input size and shape
- Precision (fp16)

### What SegFormer recommends
| Source | Recommendation |
|---|---|
| Checkpoint `preprocessor_config.json` (`tobiasc/segformer-b0-finetuned-segments-sidewalk`) | Squash to 512 x 512 with PIL bilinear (`resample: 2`), RGB, ImageNet mean and SD |
| HF fine-tuning blog that produced the checkpoint | Default processor (512 x 512), colour jitter, no random rescaling. At inference, upsample logits bilinearly, then argmax |
| SegFormer paper (Xie et al. 2021) | Train on random rescale 0.5-2.0 with 512 or 1024 crops. At test time, rescale the short side to the crop size **and keep the aspect ratio** (ADE20K). B0 on Cityscapes: 71.9 mIoU at short side 512, 76.2 at 1024 |
| `transformers` SegFormer training loss | Logits are upsampled **bilinearly** (`align_corners=False`) to label size before the loss, so the model learned logits meant to be read after bilinear interpolation |

The checkpoint was fine-tuned on `segments/sidewalk-semantic` (Belgium, 2021), not on `dataset_flip`. That dataset is gated, so its native resolution and aspect ratio could not be checked. `dataset_flip` is an out-of-domain test set: 4K (3840 x 2160) frames with polygon labels.

### Design after November 9 (stage 0 and stage 1; superseded)
| Setting | Value | Changed? |
|---|---|---|
| Frame shrink | Wider than 960 px: `INTER_AREA` to 960 wide (`main()`) | No |
| Model input | 512 x 512, OpenCV `INTER_LINEAR`, aspect squashed | No |
| Colour and normalisation | BGR to RGB, ImageNet mean and SD, fp32 | No |
| Post-processing | **Margin:** at 1/4 resolution, best `SIDEWALK` logit minus best other logit; bilinear upsample of that one map; sidewalk where > 0 | **Yes** (was argmax at 1/4 resolution, nearest upsample of the class map, then `np.isin` on the CPU) |
| `segment()` returns | Boolean sidewalk mask | **Yes** (was a uint8 class map) |

### How the margin method works
SegFormer does not output a label per pixel. For a 512 x 512 input it outputs **logits**: a score for each of the 35 classes at every point of a 128 x 128 grid, 1/4 of the input size. The class with the highest score wins. Turning that coarse grid into a 960 x 540 sidewalk mask can be done three ways.

**Old method: argmax, then nearest upsample.**
```
logits (35 x 128 x 128) -> argmax -> class map (128 x 128) -> nearest upsample -> 540 x 960 -> np.isin(SIDEWALK)
```
Each grid cell's winning class is copied into a block of about 7.5 x 4.2 frame pixels. Edges are staircases snapped to the grid. The full-size class map is then copied to the CPU and checked against the sidewalk classes.

**Documented method: bilinear upsample of all logits, then argmax.**
```
logits (35 x 128 x 128) -> bilinear upsample all 35 -> 35 x 540 x 960 -> argmax -> np.isin(SIDEWALK)
```
Every class score is interpolated smoothly to full resolution before the winner is picked. The edge falls where the scores actually cross, between grid points. This is how SegFormer's training loss reads the logits, but it means interpolating and comparing about 18 million values per frame (30 ms on MPS).

**Margin method (now in `sidewalk_system.py`).**
```
logits (35 x 128 x 128)
  -> margin = (best of the 3 SIDEWALK scores) - (best of the other 32 scores)   (1 x 128 x 128)
  -> bilinear upsample that one map -> 540 x 960 -> sidewalk where margin > 0
```
In code (`SidewalkNavigator.sidewalk_margin`):
```python
margin = logits[:, sidewalk_ids].amax(1, keepdim=True) - logits[:, other_ids].amax(1, keepdim=True)
mask = F.interpolate(margin, size=(h, w), mode="bilinear", align_corners=False)[0, 0] > 0
```

**Why it gives the same decision.** The pipeline never needs to know which non-sidewalk class won, only whether a sidewalk class won. The margin is positive exactly when the best sidewalk score beats the best other score, which is when argmax picks a sidewalk class. So at every one of the 128 x 128 grid points, margin and argmax agree. This was confirmed on every cell of the verification frames.

**Where it differs.** Between grid points, margin interpolates one score map, so edges are smooth and placed where the sidewalk-vs-other margin crosses zero, as in the documented method. Margin and the documented method can disagree slightly where the strongest competing class changes from one cell to the next (for example road on one side, kerb on the other). "Take the max, then interpolate" is not exactly "interpolate, then take the max". Away from edges, all three methods give identical masks.

**Why it is faster.**
- It interpolates 1 map instead of 35.
- It skips the full-size argmax.
- It skips the class-map copy and `np.isin` on the CPU: the mask comes back already boolean.

**Small example.** Two neighbouring grid cells, scored for sidewalk (best of the three sidewalk classes) and road (best other class):

| | Sidewalk score | Best other score | Margin | Old method | Margin method |
|---|---|---|---|---|---|
| Cell A | 4.0 | 1.0 | +3.0 | sidewalk | sidewalk |
| Cell B | 1.0 | 2.0 | -1.0 | not sidewalk | not sidewalk |
| Point 3/4 of the way from A to B | | | 3.0 + 0.75 x (-1.0 - 3.0) = 0.0 | depends on which block it falls in | edge falls here |

The old method switches at the block boundary, halfway between A and B. The margin method puts the edge where the scores actually cross, 3/4 of the way from A to B, because A is much more confident than B.

### Main findings
- **The frame shrink and the RGB conversion are correct and cost nothing.** Feeding BGR cost 8 points of focus IoU. The 960 step had no measurable effect.
- **Input shape mattered more than anything else, but IoU hid a safety cost.** Keeping the 16:9 shape at the same pixel count (672 x 384) raised IoU by about 2 points at no extra cost. It also labelled more of the pothole as sidewalk, so about half the pothole stayed walkable after both checks, against about a third before.
- **IoU cannot judge front-end changes on its own.** The labels count the pothole as sidewalk, so a front end that walks people into it scores better. Front-end changes must also report how much of each hazard is left walkable.
- **The documented post-processing is accurate but too slow.** Bilinear-then-argmax gained about 0.3 points but cost 30 ms on MPS and 55 ms on CPU, more than the model's own inference.
- **The margin method gets the same gain cheaply.** It makes exactly the argmax decision at each output cell and only changes edge pixels. In the real code path it is 2.2x faster than the old post-processing on MPS and 3.7-4.9x on CPU, though that only saves 0.7-1.8 ms per frame.
- **Margin matches how SegFormer was trained.** Under nine simulated camera and condition changes, it stayed 4-5x closer to the training-time recipe than the old method.
- **The focus area's largest-region choice is unstable on fragmented frames.** This existed before these changes; the comparisons exposed it.

### Test 1: each design detail on its own
`python3 eval_segformer_input.py`. This covered walk A, all 600 frames. Each variant changes one detail from the pipeline as it was. Scored on the focus area (largest sidewalk region) against the labels at 960 x 540, pooled over frames. Results are in `runs/segformer_input_eval/accuracy.json` and `per_frame_focus_iou.csv`.

#### Resize chain (512 x 512, RGB)
| Variant | Focus IoU |
|---|---|
| **Current: 4K to 960 `INTER_AREA`, then 512 `INTER_LINEAR`** | **0.6635** |
| 960 from the JPEG 1/4 DCT decode (used by earlier evals), then 512 linear | 0.6631 |
| 4K straight to 512 `INTER_AREA` (no 960 step) | 0.6654 |
| 4K straight to 512 `INTER_LINEAR` | 0.6624 |
| 960 to 512 `INTER_AREA` | 0.6578 |
| 960 to 512 PIL bilinear (the checkpoint's documented resize) | 0.6482 |

The current chain is within noise of the best. The documented PIL resize was slightly worse and about 20x slower (2.68 ms against 0.12 ms).

#### Colour order
| Variant | Focus IoU |
|---|---|
| RGB (current) | 0.6635 |
| BGR fed without the swap | 0.5832 |

#### Post-processing (same logits, 512 x 512 input)
| Method | Sidewalk IoU | Focus IoU | P / R | Frames better / worse vs current |
|---|---|---|---|---|
| Argmax, then nearest (old) | 0.6703 | 0.6635 | 0.855 / 0.748 | |
| Bilinear upsample of all logits, then argmax (documented) | 0.6728 | 0.6666 | 0.853 / 0.753 | 58 / 7 |
| **Margin** | **0.6739** | **0.6664** | **0.855 / 0.752** | **35 / 9** |

Margin beat the old method by 0.2-0.5 focus IoU points on every one of the 18 input variants tested.

#### Input size and shape (old post-processing)
| Input | Focus IoU | P / R | MPS inference | CPU inference |
|---|---|---|---|---|
| 256 x 256 | 0.5759 | 0.707 / 0.756 | | |
| 384 x 384 | 0.6302 | 0.788 / 0.758 | 7.2 ms | 85 ms |
| 448 x 448 | 0.6502 | 0.829 / 0.750 | 10.1 ms | 97 ms |
| **512 x 512 (current)** | **0.6635** | **0.855 / 0.748** | **13.2 ms** | **131 ms** |
| 640 x 640 | 0.6545 | 0.875 / 0.722 | 23.7 ms | 177 ms |
| 768 x 768 | 0.6485 | 0.898 / 0.700 | 46.9 ms | 298 ms |
| 1024 x 1024 | 0.6049 | 0.916 / 0.641 | | |
| 512 x 288 (16:9) | 0.6661 | 0.837 / 0.765 | | |
| 672 x 384 (16:9) | 0.6823 | 0.875 / 0.756 | 13.3 ms | 114 ms |
| 896 x 512 (16:9, the paper's short-side-512 protocol) | 0.6777 | 0.881 / 0.746 | 27.3 ms | 220 ms |
| 960 x 540 (native) | 0.7005 | 0.893 / 0.764 | about 27 ms | |

- Larger squares lose recall, probably because objects look bigger than in training. The checkpoint was fine-tuned on fixed 512 x 512 resizes without random rescaling.
- Keeping 16:9 helped at every size, which matches the paper's test protocol, not the checkpoint's squash.

#### Precision
fp16 on MPS changed 0.01% of focus pixels and cut inference from 13.2 to 8.5 ms (-35%). Not adopted yet (see Recommendations).

#### Timing benchmark (hot loop, median)
`python3 eval_segformer_input.py --timing`. Results are in `runs/segformer_input_eval/timing.json`.

| Step | MPS | CPU |
|---|---|---|
| Decode one 4K JPEG | 23.4 ms | |
| 4K to 960 `INTER_AREA` | 0.63 ms | |
| 4K to 512 `INTER_AREA` | 10.1 ms | |
| Preprocess, NumPy normalise (current) | 3.2 ms | 2.6 ms |
| Preprocess, upload uint8, normalise on device | 0.9 ms | 0.6 ms |
| Post-process: argmax + nearest | 0.69 ms | 2.4 ms |
| Post-process: bilinear all logits + argmax | 30.0 ms | 54.7 ms |
| Post-process: margin | 0.47 ms | 0.43 ms |

These are hot-loop numbers. The live 2 FPS run measured preprocessing at about 11 ms and inference at about 24 ms, likely because the CPU and GPU slow down between frames.

### Test 2: combined settings, walks A and B
Walk B is the mirrored copy of walk A. Results are in `runs/segformer_input_eval/combined.log`.

| Setting | Walk A focus IoU | Walk B focus IoU | Pre + inference + post (MPS) |
|---|---|---|---|
| 512 x 512, fp32, argmax + nearest (old) | 0.6631 | 0.6880 | 14.9 ms |
| 512 x 512, fp16, margin | 0.6663 | 0.6902 | 9.7 ms |
| 672 x 384, fp32, argmax + nearest | 0.6824 | 0.7112 | 15.0 ms |
| 672 x 384, fp16, margin | 0.6861 | 0.7142 | 9.8 ms |
| 960 x 540, fp32, argmax + nearest | 0.6998 | 0.7200 | 36.3 ms |
| 960 x 544, fp16, margin | 0.6852 | 0.7135 | 23.1 ms |

The last row was run by mistake at 960 x 544 rather than 960 x 540, so it is not a clean comparison of native resolution with fp16.

### Test 3: effect on the full model (focus area, Sobel, colour)
`python3 eval_segformer_pipeline.py`. This ran the full model on walk A with default Sobel and colour settings. It compared the old front end with 672 x 384 + margin. Results are in `runs/segformer_pipeline_eval/summary.json`.

| | Old (512 x 512, argmax) | 672 x 384 + margin |
|---|---|---|
| Focus IoU / P / R | 0.663 / 0.856 / 0.747 | 0.686 / 0.874 / 0.761 |
| Refined focus IoU | 0.650 | 0.676 |
| Near-field coverage | 77.5% | 79.3% |
| Holes per frame (px) | 4.96 (872) | 3.38 (397) |
| Frames with no Sobel / colour reference | 27 / 1 | 37 / 4 |
| Sobel false flags (clean frames) | 2.81% | 2.43% |
| Share of Sobel false flags within one window of the focus edge | 32.7% | 34.7% |
| Colour false flags | 0.093% | 0.085% |
| Colour objects per minute | 74.5 | 87.7 |
| Segmentation / total latency (mean) | 25.5 / 32.5 ms | 22.7 / 29.8 ms |
| Sobel / colour time | 2.9 / 1.7 ms | 3.0 / 1.7 ms |

#### What was behind the odd results
- **The two focus areas often disagreed** (mean overlap 0.65, worst tenth 0.26). In 146 frames with overlap under 0.5, the sidewalk is small or in pieces: 49k labelled px against 80k on average. `_largest_region` picks a different piece from small mask changes. In about 70 frames the second-largest region is more than half the largest. Both front ends score about 0.27 IoU on those frames, so this is an existing weakness of the focus area, not of either front end.
- **Ten more frames had no Sobel reference.** Both front ends fail on frames 349-369 and 518-522, where the focus area is about 3,000 px. The new one adds 397, 399, 417, 418, 495, 498, 500 and 523-525. Sobel silently flags nothing on those frames.
- **Smoother edges did not reduce Sobel edge streaks.** The share of false flags at the focus edge stayed at about a third.

#### Hazards left walkable
This is the share of each hand-outlined target inside the refined focus (walkable) after both checks. Frames: cone and pothole 129-135, racks 445/451/463, cover 21.

| Front end | Pothole | Cover | Cone | Racks |
|---|---|---|---|---|
| Old (512 x 512, argmax) | 31.6% | 77.4% | 5.2% | 0.5% |
| Margin only (512 x 512) | 31.7% | 77.2% | 6.2% | 0.2% |
| 672 x 384 only (argmax) | 49.3% | 87.8% | 3.6% | 0.6% |
| 672 x 384 + margin | 50.5% | 88.9% | 4.2% | 0.3% |

- **The 672 x 384 input causes the regression, not the margin method.** With it, SegFormer labels 70.6-71.5% of the pothole as focus sidewalk, against 50.9% before. Sobel removes about 20% of the pothole either way, so the extra pixels stay walkable.
- **Lowering Sobel's threshold does not fix it.** Results are in `runs/segformer_pipeline_eval/sobel_threshold_sweep.log`:

| Front end, Sobel threshold | Sobel false flags | Refined IoU | Pothole walkable |
|---|---|---|---|
| Old, 2.45 | 2.81% | 0.6496 | 31.6% |
| 672 x 384 + margin, 2.45 | 2.43% | 0.6764 | 50.5% |
| 672 x 384 + margin, 2.30 | 2.98% | 0.6734 | 46.9% |
| 672 x 384 + margin, 2.15 | 3.65% | 0.6696 | 43.2% |
| 672 x 384 + margin, 2.00 | 4.49% | 0.6648 | 39.0% |
| 672 x 384 + margin, 1.85 | 5.54% | 0.6586 | 33.1% |

Getting the pothole back to about a third needs threshold 1.85, which roughly doubles false flags and gives back most of the IoU gain.

#### Overlay review
`python3 render_segformer_compare.py` wrote `runs/segformer_compare/overlay_walkA.mp4` and stills of the target frames. It shows three panels side by side: old, margin at 512 x 512, and margin at 672 x 384. Nothing else differs between panels. Panel 1 matched the last full run (`runs/sidewalk_final_color/per_frame.csv`) on all 600 frames. *(Dec 5: the script is retired as `render_segformer_compare_RETIRED.py`. It builds the current model, now SegFormer-B2 ADE20K rather than B0, so it no longer reproduces this comparison or this check.)*

On review, **margin + 672 x 384 performed poorly in accuracy, and margin alone looked identical to the old model.** That matches the measurements: margin changes about 0.4% of focus pixels, all at edges.

### Test 4: is margin faster, and will it hold on other data?
Small samples only. Results are in `runs/segformer_input_eval/margin_check.log`.

#### Speed: real code paths, from logits to the mask `process()` uses
The old path includes copying the full-size class map to the CPU and `np.isin`, which the first benchmark left out. Runs were interleaved over 20 frames.

| Device | Condition | Old | Margin | Saved | Speed-up |
|---|---|---|---|---|---|
| MPS | hot loop | 1.24 ms | 0.56 ms | 0.69 ms | 2.2x |
| MPS | 2 FPS, idle between frames | 2.78 ms | 1.29 ms | 1.49 ms | 2.2x |
| CPU | hot loop | 2.21 ms | 0.45 ms | 1.76 ms | 4.9x |
| CPU | 2 FPS, idle between frames | 2.04 ms | 0.56 ms | 1.48 ms | 3.7x |

That is about 2-4% of a 46 ms frame. The gain is real but small.

#### Robustness: 48 frames (40 spread over walk A + 8 target frames) under simulated changes
"Off-documented" is the share of pixels differing from bilinear-then-argmax, the recipe SegFormer was trained with.

| Condition | Focus IoU old to margin | Frames better / worse | Off-documented: old / margin | Holes per frame: old / margin | Hazard px in focus: old to margin |
|---|---|---|---|---|---|
| None | 0.670 to 0.673 | 10 / 1 | 0.68% / 0.16% | 4.74 / 3.87 | 29.3% to 32.2% |
| Dark (x0.45) | 0.651 to 0.654 | 4 / 1 | 0.64% / 0.14% | 4.72 / 3.68 | 34.7% to 35.3% |
| Bright (gamma 0.6) | 0.685 to 0.693 | 9 / 1 | 0.67% / 0.15% | 5.55 / 4.32 | 35.4% to 35.9% |
| Blur (Gaussian 7, SD 2) | 0.479 to 0.481 | 1 / 1 | 0.60% / 0.12% | 2.55 / 2.02 | 32.7% to 34.1% |
| JPEG quality 15 | 0.586 to 0.592 | 7 / 0 | 0.81% / 0.17% | 5.83 / 4.64 | 30.8% to 31.1% |
| Noise (SD 12) | 0.617 to 0.619 | 4 / 0 | 0.69% / 0.15% | 5.28 / 3.60 | 24.6% to 25.6% |
| Low-res camera (320 x 180) | 0.563 to 0.566 | 5 / 3 | 0.68% / 0.14% | 4.49 / 3.81 | 36.7% to 37.2% |
| Warm colour cast | 0.631 to 0.630 | 6 / 2 | 0.73% / 0.15% | 7.00 / 5.38 | 41.0% to 42.5% |
| Mirrored | 0.710 to 0.712 | 10 / 0 | 0.68% / 0.15% | 5.68 / 4.19 | 24.9% to 25.3% |

- **Margin was equal or better in 8 of 9 conditions.** Warm cast was a tie. Overall, 56 frames improved and 9 got worse.
- **It stayed 4-5x closer to the training recipe in every condition.** Nothing in it is tuned to this data: the threshold of 0 is the argmax decision itself.
- **One consistent cost:** about 20% fewer holes, and slightly more hazard pixels inside the focus area (+0.4 to +2.9 points). Smooth edges close some small gaps the blocky mask left open. In the full model the checks absorb most of this (Test 3: pothole 31.7% against 31.6%), but the cone was 6.2% against 5.2%.

### Adopting the margin method
- **`sidewalk_system.py`:**
  - New `_preprocess()` (the same resize and normalisation as before) and `sidewalk_margin()`.
  - `segment()` returns the boolean mask.
  - `process()` drops `np.isin`.
  - Timing keys and output keys are unchanged.
- **`eval_segformer_pipeline.py`:** its `FrontEnd` keeps the old argmax path as `"current"` for comparisons, and `render_segformer_compare_RETIRED.py` uses it.

#### Checks
- **10 frames:** the new mask is pixel-identical to the margin method tested above. At every output cell it makes the argmax decision. It differs from the old method on 0.3-1.0% of pixels. The focus area stays inside the sidewalk mask.
- **Command line:** `sidewalk_system.py --source clip.mp4 --debug-video panel.mp4` on frames 129-138 printed JSON for every frame (about 38 ms per frame after warm-up) and wrote the panel.
- **Full model:** `python3 simulate_sidewalk.py --walks A --out runs/sidewalk_final_margin`

| | Before (`runs/sidewalk_final_color`) | After (`runs/sidewalk_final_margin`) |
|---|---|---|
| IoU / precision / recall (live and no-lag) | 0.6496 / 0.8629 / 0.7243 | **0.6529** / 0.8613 / 0.7296 |
| Raw-model baseline IoU | 0.5338 | 0.5338 (identical on every frame) |
| Focus covers near-field sidewalk | 75.5% | 76.0% |
| Postprocess + masks (mean) | 2.33 ms | **1.44 ms** |
| Latency mean / p95 / max | 46.2 / 54.7 / 61.6 ms | 45.7 / 55.5 / 76.0 ms |
| Sobel / colour mean | 5.6 / 2.7 ms | 6.1 / 3.2 ms |
| Colour objects | 459 | 488 |
| Dropped frames | 0% | 0% |

- **The output files are compatible.** `summary.json` has the same keys and `per_frame.csv` the same columns and 600 rows.
- **Per-frame changes:** 534 of 600 frames moved by under 0.01 IoU, 47 rose and 19 fell. The largest swings (-0.29 to +0.35) are frames where `_largest_region` picks a different piece of a fragmented sidewalk.
- **Timing noise:** Sobel and colour code did not change, so their small time increases are run-to-run variation. The 76 ms maximum is a single frame.

### Recommendations
- **Keep the 512 x 512 input** unless an aspect-preserving input is paired with a fix for texture hazards inside sidewalk-labelled regions and tested on more potholes and covers.
- **Report hazard walkability for every front-end change,** alongside IoU.
- **Try fp16 next.** It cut inference by 35% and changed 0.01% of focus pixels, but it has not been run through the full model and the hazard check.
- **Move normalisation to the GPU.** This cuts preprocessing from 3.2 to 0.9 ms in a hot loop, and likely more at 2 FPS. Untested in the live pipeline.
- **Stabilise the focus area on fragmented frames.** For example, prefer the region nearest the bottom centre of the frame, or keep the previous frame's choice. This affects about 146 of 600 frames.
- **Handle frames with no Sobel reference** (349-369, 518-525), for example by falling back to the previous frame's reference.
- **Test on a second, genuinely different walk.** The robustness test used synthetic changes to one walk.

### Limits
- **One walk.** Walk B only mirrors it, so it is not independent data.
- **Few hazards.** One pothole on 4 frames (with the cone standing in it), one manhole cover on 1 frame, and racks on 3 frames. The hazard results are consistent in direction but come from very few examples.
- **IoU differences under about 0.5 points are within noise for this data.** Frame-to-frame results are strongly correlated.
- **Synthetic robustness.** Test 4's conditions stand in for other cameras and datasets but are not a real second dataset, and they use 40-48 frames.
- **One machine, mostly hot-loop timings.** Live 2 FPS timings are higher. Relative differences held in both.
- **The training data is gated,** so its resolution and aspect ratio, and why aspect-preserving inputs score higher here, could not be confirmed.

### Files
- **Scripts:**
  - `eval_segformer_input.py` (Test 1 and timing)
  - `eval_segformer_pipeline.py` (Test 3)
  - `render_segformer_compare_RETIRED.py` (overlay, retired Dec 5)
- **Outputs:**
  - `runs/segformer_input_eval/`
  - `runs/segformer_pipeline_eval/`
  - `runs/segformer_compare/`
  - `runs/sidewalk_final_margin/`
- **One-off analyses:** the combined settings, per-frame diagnosis, threshold sweep, front-end split and Test 4 scripts were run from a scratch folder; their logs are saved in the output folders above.

## December 6: NVIDIA B0 / B1 / B2 inside my model
**Question:** can a smaller NVIDIA SegFormer replace B2 inside my model?

**Why now:** this was never actually tested.
- On November 20, B2 replaced the community B0 (`tobiasc/segformer-b0-finetuned-segments-sidewalk`), a small third-party fine-tune.
- NVIDIA's own ADE20K B0 and B1 (`nvidia/segformer-b{0,1}-finetuned-ade-512-512`) were never run in the pipeline.
- On December 6, NVIDIA's B0 ran out of the box in the front-end comparison. It nearly matched my model: live IoU 0.800 vs 0.812, at 62 vs 74 ms.

**Setup:** `Evaluation and Overlays/compare_segformer_sizes.py`.
- **Code:** every configuration is the live simulation's own `SidewalkNavigator` (`simulate_sidewalk.build_navigator`), with only the options below changed.
- **Data:** walk A frames 1–600, live, a frame every 100 ms (10 FPS, the 2 FPS walk at ×5).
- **Pipeline:** current, with the DP planner.
- **Machine:** fixed settings on mains power; one process per configuration; all fp16. All four runs are marked `controlled: true`.

| Config | Options | Meaning |
|---|---|---|
| My model | defaults | SegFormer-B2 ADE20K, 0.8 cutoff, YOLOE, checks, tracking, navigation |
| B0 alone | `--model …b0… --min-walk-prob 0 --no-yoloe` | B0's own sidewalk + path labels (margin method = its argmax), then my Sobel and colour checks, obstacle tracking and navigation |
| B0 integrated | `--model …b0…` | B0 with the 0.8 cutoff and YOLOE |
| B1 integrated | `--model …b1…` | B1 with the 0.8 cutoff and YOLOE |

**Results:**

| | My model (B2) | B0 alone | B0 integrated | B1 integrated |
|---|---|---|---|---|
| Live IoU | 0.814 | 0.797 | 0.770 | **0.819** |
| Precision / recall | **0.957** / 0.844 | 0.906 / **0.869** | 0.944 / 0.807 | 0.944 / 0.861 |
| F1 | 0.897 | 0.887 | 0.870 | **0.901** |
| Front end only IoU (own mask, no lag) | 0.786 | **0.808** | 0.679 | 0.797 |
| Near-field sidewalk covered by focus | 89.6% | 89.2% | 85.5% | **90.0%** |
| Frames processed | 599/600 | 600/600 | 600/600 | 600/600 |
| Latency mean / p95 | 73 / 99 ms | **26 / 34 ms** | 65 / 88 ms | 64 / 84 ms |
| Frames over 100 ms | 4.3% | **0%** | 2.2% | 1.8% |
| SegFormer / YOLOE time | 29.7 / 32.0 ms | 18.1 / – ms | 21.2 / 32.8 ms | 21.5 / 31.4 ms |
| Routes ok / no path / no destination | 416 / 114 / 69 | 390 / 147 / 63 | 384 / 135 / 81 | **431** / **97** / 72 |
| Colour-check objects | **461** | 973 | 555 | 469 |
| Routes crossing unsafe ground | 0 | 0 | 0 | 0 |

**What we learned:**
1. **B1 integrated is as good as B2 and 9 ms faster.**
   - Live IoU 0.819 vs 0.814, F1 0.901 vs 0.897, 15 more routes found and 17 fewer no-path frames.
   - Precision is slightly lower (0.944 vs 0.957).
   - The SegFormer step drops from 29.7 to 21.5 ms, and frames over 100 ms fall from 4.3% to 1.8%.
   - The accuracy gap (0.005 IoU) is inside the run-to-run spread seen on repeat runs (~0.01). So treat B1 as **equal in accuracy, faster**, not better.
2. **B0 does not suit the 0.8 cutoff.**
   - Its own mask is the best of all (0.808 front end only), but after the cutoff only 0.679 is left.
   - B0 is less confident, so the cutoff tuned on B2 throws away much of its correct sidewalk. YOLOE wins only part of it back (live 0.770).
   - If B0 is ever wanted inside my model, its cutoff needs re-tuning (e.g. 0.5–0.7).
3. **B0 alone is very fast but less precise.**
   - 26 ms per frame, with no YOLOE.
   - Live IoU 0.797, but precision 0.906 against 0.957: more non-sidewalk is marked walkable.
   - It sends the colour check twice the work (973 objects vs 461).
   - It also finds fewer routes (390) and more no-path frames (147).
   - My model's cutoff and YOLOE stages are what buy the precision.
4. **The out-of-the-box B0 latency of Dec 6 (62 ms) was mostly preprocessing.** That run went through the Hugging Face processor in fp32. Through my model's own 512×512 input path in fp16, B0 runs the whole pipeline in 26 ms. Its accuracy is about the same: 0.797 here vs 0.800 then.
5. **B2 reproduced its earlier results:** 0.814 / 73 ms here, 0.812 / 74 ms in the comparison run.

**Decision (user's review of the overlay, December 6): keep B2.**
- **B2 is the most accurate on what matters.** Many things look like sidewalk, such as light-coloured tree trunks and other pale surfaces near the walkway. B2 correctly does not classify them as sidewalk, while **B1 does**.
- **Those are exactly the mistakes that matter.** They put walkable ground on obstacles.
- **They barely move the pixel scores:** IoU and precision are within ~0.01.
- **B1's live IoU edge is not the deciding factor.** It is within run-to-run noise (~0.01) on in-sample frames. It is consistent with B1 marking more ground walkable, including some it should not; its precision is lower, 0.944 vs 0.957.
- **The pixel metrics alone pointed at B1** (same IoU, 9 ms faster). The visual review of false sidewalk on sidewalk-like objects overruled them.
- For future model comparisons, look at the overlay for false sidewalk on obstacles, not only IoU.
- **B1's 9 ms saving is not worth these errors.** B2 already meets the target on average: 73 ms mean, with 4.3% of frames over 100 ms.

**Overlay:** `runs/model_comparison/walkA_frames1-600_10fps/segformer_b2_vs_b0_vs_b1_technical/segformer_b2_vs_b0_vs_b1_technical__walkA_frames1-600_10fps.mp4`.
- 2×2 technical panels, 1920×1174 at 10 FPS: my model, B0 alone, B0 integrated, B1 integrated.
- Each panel holds the last frame it processed and shows every overlay class: focus kept, YOLOE added and cut, SegFormer sidewalk outside the focus area, holes, Sobel and colour rejections, labelled outline, tracked boxes, route.
- Per-configuration runs (summary, per-frame CSV, own overlay) are in the same folder, with `comparison.md` and `run.log`.

