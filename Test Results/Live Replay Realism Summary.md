# Live Replay Realism: Summary

**Date:** December 5, 2026

**Goal:**
- Make the evaluation and overlay scripts behave as close as possible to the model running live on the glasses.
- Make sure their performance metrics are accurate.
- Track every metric needed to estimate how the model will run on other hardware.
- Make the frame rate adjustable.

**Outcome:**
- **One shared live replay.** `Evaluation and Overlays/live_replay.py` now holds the camera, the live loop and the
  metrics. `simulate_sidewalk.py`, `compare_front_ends.py`, `compare_aria.py` and the `render_*` overlay scripts
  all use it, instead of their own copies or fixed 2 FPS loops.
- **Six gaps in realism were found and closed.** They are listed below.
- **The frame rate can be changed in every script.**
  - `--fps` is the real camera rate.
  - `--playback-speed` is a separate load test.
  - `--camera-res`, the capture and display latencies, and `--back-to-back` complete the camera options.
- **The model's output is unchanged.** `sidewalk_system.py` gives identical JSON on frames 1–30, timing aside.
- **Scores move slightly** because frames now come through the live image path:
  - IoU 0.821 → 0.820;
  - routes 369 / 46 / 90 / 95 → 372 / 44 / 88 / 96.
  
  With the old decode (`--fast-decode`), the earlier numbers are reproduced exactly.

## What was not realistic before (review findings)
| # | Gap | Effect | Fix |
|---|---|---|---|
| 1 | Simulation bookkeeping (packing about 8 masks per result) ran inside the timed loop, before the next frame was picked up | Could delay the next frame, add drops and age results by time that does not exist on the glasses | Bookkeeping runs as a `post` hook with the camera clock paused. Its time is reported separately as `sim_overhead_ms` (0.14 ms mean) |
| 2 | The default image path was a reduced JPEG decode + resize, not the live `camera_frame` path. Shrinking a larger camera frame was never timed | Slightly different pixels from live; the camera shrink cost was missing | The live path (full decode + `INTER_AREA`) is the default (`--fast-decode` brings back the old one). With `--camera-res` wider than 960, the shrink runs inside the timed call as stage `camera_ms` (0.9 ms at 1920x1080) |
| 3 | `--fps` on dataset_flip only changed the release speed, so the walk sped up. There was no slower camera, and the comparison scripts were fixed at 2 or 10 FPS | No way to test a different camera rate honestly | `--fps` keeps every 2/F-th frame (dataset) or every n-th video frame, and scales the tracker's per-frame motion. Rates the source cannot give are refused. `--playback-speed` is the separate load test, with a warning |
| 4 | Peak RSS included about 0.9 GB of preloaded frames. GPU memory was not measured | Memory looked much larger than the model needs | RSS after model load, preloaded frame size, peak, and peak minus frames are reported. GPU memory is read after every frame |
| 5 | Few metrics for other hardware | No percentiles, spread, deadline misses, CPU vs GPU split, compute size, cold start, drift or machine record | Full metric set below |
| 6 | `compare_front_ends.py` and `compare_aria.py` copied the run, score and CPU code | Their numbers could drift from `simulate_sidewalk.py` | Both use `live_replay.run_live`, `performance_summary`, the hardware profile and the same camera options |

**Three more problems were found while testing, and fixed:**
- **`eval_segformer_pipeline.FrontEnd.segment` crashed.** It did not take the `cpu` argument the timed pipeline now
  passes. This also broke `render_segformer_compare.py`, since retired (below).
- **`render_yoloe_memory.py` crashed with `KeyError: 'fed'`.** The YOLOE bank entries no longer carry this field,
  since every stored embedding is fed. This was a bug from before this work.
- **Memory-strip thumbnails went missing when `--first` > 1.** `render_yoloe_memory.py` stored them under one frame
  number and looked them up under another.

## How the live loop works now
- **Camera:** frame *i* arrives at `slot_i / (fps × playback speed)` plus the capture latency.
- **Frame choice:** when the model is free, it takes the newest frame that has arrived. Frames that arrived while it
  was busy are dropped. If nothing new has arrived, it sleeps until the next frame, so the hardware idles as it would
  live (on the Mac this idle slowdown adds about 40 ms per frame: `Runtime Optimization Test Summary.md`).
- **Tracker:** gets the camera frame number of each processed frame, so motion is scaled over drops and skipped frames.
- **Off the clock:** bookkeeping and overlay drawing run with the camera clock paused.
- **Warm-up:** every walk starts after 10 warm-up frames, then the tracker and YOLOE memory are reset (a fresh
  session). The cold first frame is measured separately.
- **`--back-to-back`:** no clock. Each frame starts as soon as the last ends: the compute-bound benchmark. It replaces
  `eval_frame_cost.py` for timing; that script stays as the scene-feature study.

**Overlay scripts (`render_*`):**
- **Without `--live`,** every camera frame is processed in order, as before: the review view.
- **With `--live`,** the frames are played through the live loop. The video shows, at every camera frame, the result
  the wearer would see: the newest one that had finished. A bar on top marks it:
  - **LIVE:** the frame's own result;
  - **STALE:** an older frame's result, because this frame was dropped or is still processing, with how old it is;
  - **no result yet.**
- **Scripts that compare several pipelines** (`render_yoloe_memory.py`) run each one
  as its own live walk, one after another, so they do not share the GPU. The grid then tiles what each wearer saw.
- **`render_tracking.py`:** its old `--fps` (the review video's rate) is now `--review-fps`, and `--angles` has no
  live mode, since its trackers share one segmentation.
- **Not live on purpose:** `eval_sidewalk.py`, `eval_color_difference.py`, `eval_segformer_*`, `eval_yoloe_*` and
  `eval_targets.py` score per-frame quality, where a frame rate does not apply.

## Metrics and how to use them for other hardware
| Metric | What it is | Use for other hardware |
|---|---|---|
| `latency_ms` mean, std, p50, p90, p95, p99, max | Time of each processed frame | The tail (p95, p99) sets how often a frame misses its deadline |
| `latency_over_budget_pct`, `latency_over_100ms_pct` | Share of frames over the frame gap (1000 / fps) and over `--latency-target-ms` | Pass rates against a budget |
| `capture_to_result_ms`, `capture_to_display_ms` | Camera arrival to finished result (plus `--display-latency-ms`) | The real delay of a warning, including waiting for the model to be free |
| `display_age_ms` (mean, max) | Time-averaged age of what is on screen over the walk | How stale the wearer's view is. At 2 FPS it is about half the frame gap plus capture-to-result |
| `processed`, `dropped_pct`, `longest_drop_run`, `update_hz` | Throughput | Drops start when latency exceeds the frame gap |
| `sustainable_fps` (at mean and at p95 latency) | 1000 / latency | The fastest camera this machine could keep up with |
| `duty_cycle_pct` | Busy time / walk time | Drives idle slowdown and battery use. Low duty cycle means more idle time to lose to power saving |
| `pickup_delay_ms` | Arrival to start of processing | Wake-up delay after sleeping |
| `drift_ms` | Mean latency of the first and last 20% of frames | Thermal throttling over a walk |
| `stages_ms` | Per stage: wall mean / p95, CPU mean, `cpu_wall_ratio`, share of latency, kind | CPU-bound stages scale with the CPU; stages that wait scale with the GPU |
| `yoloe_parts_ms` | YOLOE split: box search (CPU), network pass (mostly GPU), merge (CPU) | How much of YOLOE is GPU work |
| `hardware.compute` | GFLOPs and parameters per network: SegFormer 124.68 GFLOPs / 27.46 M, YOLOE 30.34 GFLOPs / 15.42 M | Divide by a target GPU's achievable TFLOP/s to estimate its inference time |
| `achieved_tflops` | GFLOPs / measured inference time | This machine's efficiency, to compare with a target's |
| `cpu` | CPU ms per frame, % of one core | CPU load to expect on the target |
| `gpu_memory_mb`, `memory` | GPU memory; RSS after load, frames, peak, peak minus frames | Memory the model itself needs |
| `hardware.machine` | CPU model and cores, RAM, OS, power source, battery, Low Power Mode, library versions, thread counts | What the numbers were measured on |
| `cold_start_ms`, `model_load_s` | First frame before warm-up, model load time | Start-up cost |
| `sim_overhead_ms` | Off-clock bookkeeping | Check that the simulation adds nothing to the timings |

**Reading the stage "kind":**
- The CPU / wall ratio is labelled:
  - **waits (GPU / threads):** under 0.5;
  - **mixed:** 0.5–0.8;
  - **CPU:** above 0.8;
  - **CPU, multi-threaded:** above 1.2.
- **On MPS a GPU wait can spin on the CPU.** A GPU-bound stage can therefore show more CPU time than expected, so
  read the ratio, not only the label. SegFormer inference has a ratio of about 0.5 and the YOLOE stage about 0.7, and
  both are mostly GPU work.

**Not modelled:**
- **Energy:** the power counters need root.
- **The real sensor and display pipeline,** beyond the two fixed latency offsets.

## Verification
Apple M5 (4P + 6E cores, 16 GB), MPS, on battery.

### Full live replay, walk A, 2 FPS (`simulate_sidewalk.py --walks A`)
| Metric | Value |
|---|---|
| live IoU / P / R | 0.820 / 0.962 / 0.848 (live image path) |
| routes ok / unsafe / no_path / no_destination | 372 / 44 / 88 / 96 |
| latency mean / p50 / p95 / p99 / max | 123.4 / 118.4 / 165.3 / 200.2 / 216.9 ms |
| over 100 ms | 89.3% (0% over the 500 ms budget) |
| capture to result mean / p95 | 128.6 / 170.7 ms |
| display age mean / max | 378.6 / 722.1 ms |
| processed | 600 / 600, 0 dropped |
| sustainable rate | 8.1 FPS at mean, 6.0 FPS at p95 |
| duty cycle | 24.7% |
| drift (first / last 20%) | 137.1 / 119.3 ms |
| YOLOE split | box 2.1, pass 47.6, merge 1.8 ms |
| CPU | 88.5 ms per frame |
| GPU memory max | 366 MB |
| achieved | SegFormer 3.17 TFLOP/s, YOLOE 0.64 TFLOP/s |
| RSS | 511 MB after load, 890 MB frames, 2814 MB peak (1924 MB without frames) |
| cold first frame | 566 ms |
| simulation overhead | 0.14 ms mean (off the clock) |

### Same walk with the old decode, back to back (`--fast-decode --back-to-back`)
- **Quality:** IoU 0.821, P 0.962, R 0.849, routes 369 / 46 / 90 / 95. These are exactly the earlier results, so the
  score change above comes only from the image path.
- **Latency:** 85.9 ms mean, 119.4 ms p95, 11.7 Hz. This is the compute-bound speed; the gap to the live 123 ms is
  the Mac's idle slowdown.

### Smoke tests (all passed)
- **`simulate_sidewalk.py`:**
  - `--fps 1`: every 2nd frame, forward-px doubled;
  - `--fps 3`: refused;
  - `--playback-speed 2`: warns;
  - `--camera-res 1920x1080`: `camera_ms` about 0.9 ms;
  - `--back-to-back`: no drops.
- **`compare_front_ends.py --variant mine`:** at 2 FPS, and with `--fps 1 --back-to-back`. Writes the hardware,
  memory and run sections.
- **`compare_aria.py`:** both variants, 6 s at `--fps 5` (every 2nd frame of the 10 FPS video).
  - Mine: 30 / 30 frames, 116 ms.
  - DINOv2-S: 22 / 30 frames (27% dropped), 278 ms.
- **`render_yoloe_overlay.py`:** offline, and `--live --fps 1` (live IoU computed from what is on screen).
- **`render_tracking.py`:**
  - `--status --live`;
  - `--fps 1`;
  - `--angles`;
  - `--live --playback-speed 40`: 25 of 40 frames dropped, STALE bars checked in the video.
- **`render_yoloe_memory.py`:** two variants `--live`, and one variant offline at `--fps 1`.
- **`render_segformer_compare.py`:** ran offline with `--fast-decode`, and `--live --fps 1`, but its panel 1 check
  against `runs/sidewalk_final_color` failed on every frame.
  - **Cause:** the Nov 9 version of the script still matches that reference exactly. The reference was made with
    SegFormer-B0 sidewalk; the script now builds today's SegFormer-B2 ADE20K model with the 0.8 walkable gate.
  - **Outcome:** retired as `render_segformer_compare_RETIRED.py`, since its decision (the margin method) was adopted
    long ago.

## Files changed
- **`Evaluation and Overlays/live_replay.py` (new):** camera options, `run_live`, warm-up, hardware profile, metrics,
  and `LiveRender` for the overlay scripts.
- **`Evaluation and Overlays/simulate_sidewalk.py`:** uses `live_replay`. `--fast-decode` replaces `--live-resize`
  (the live path is now the default). Adds the `run`, `hardware` and `memory` sections and the per-frame CSV fields.
- **`Evaluation and Overlays/compare_front_ends.py`, `Evaluation and Overlays/compare_aria.py`:** use the shared loop
  and the camera options. `compare_aria.py` gets `--out`, `--start` and `--end`.
- **The four `render_*` scripts:** `--fps`, `--live` and the other camera options, through the live image path.
  - `render_tracking.py`: its old `--fps` is now `--review-fps`.
  - `render_segformer_compare.py`: got `--out` and `--fast-decode`, then was retired (`*_RETIRED.py`).
- **`AI Glasses Model/sidewalk_system.py`:** timing only, output unchanged.
  - Per-stage CPU time (`cpu_ms`).
  - An optional timed camera shrink (`process(..., shrink=True)`, stage `camera_ms`).
- **`AI Glasses Model/yoloe_expand.py`:** `yoloe_parts_ms` (box / pass / merge).
- **`Evaluation and Overlays/eval_segformer_pipeline.py`:** `segment` accepts the new arguments.
- **`Evaluation and Overlays/eval_frame_cost.py`:** a docstring note pointing timing work to `--back-to-back`.
- **`README.md`:** rows for `live_replay.py`, the comparison scripts, the overlay scripts and this summary.
