# Runtime Optimization Tests: Summary

**Date:** December 5, 2026

**Goal:** process every frame in under 100 ms, using only changes that do not lose significant quality.

**Outcome:**
- **Four changes were adopted.** They keep quality and make every frame faster:
  1. SegFormer normalisation on the GPU;
  2. a vectorised prompt-box search;
  3. navigation skips destinations it cannot reach;
  4. the Sobel and colour checks run in two threads.
- **Live replay (walk A, 2 FPS):** 137.5 → **123.7 ms** mean, 177.9 → **161.9 ms** p95.
- **Quality is unchanged:** IoU 0.821, precision 0.962, recall 0.849, the same 369 routes, and 89.6% near-field coverage.
- **Under 100 ms is not reached on every frame.**
  - Offline, with frames back to back, the mean is now 84 ms, but 16% of frames are still over 100 ms.
  - In the live replay most frames are still over 100 ms, because the Mac slows down while idle between 2 FPS frames.
- **No change tested closes the remaining gap without a significant loss in quality.**

## How the tests were run
- **Data:** dataset_flip walk A, frames 1–600, at 960 x 540 (loaded as `simulate_sidewalk.py` loads them).
- **Score:** the full pipeline was scored against the labels with pooled IoU, precision and recall of the refined
  focus area, near-field coverage and route status.
- **Comparison:** each option was compared with the unchanged model, frame by frame (identical masks and identical
  route status).
- **Two timing conditions:**
  - **Back to back:** each frame starts as soon as the last one ends. Offline speed.
  - **2 FPS idle:** a 0.4 s pause after each frame, as in the live replay, where a frame arrives every 500 ms and takes
    about 100 ms. The unchanged model averaged 137.3 ms under this condition, matching the live replay's 137.5 ms, so
    the pause reproduces live conditions.
- **Machine:** Apple M5 (MPS), on battery. Timings vary by a few ms between runs.

## Test 1: where the time goes inside each stage
The unchanged model, back to back, averaged 99.3 ms mean and 149.4 ms p95. Each stage was split into its parts.

| Part | Mean (ms) | p95 (ms) |
|---|---|---|
| **YOLOE stage, total** | **46.8** | **82.8** |
| – prompt-box search (`inscribed_box`, Python loop) | 8.0 | 8.7 |
| – veto mask | 1.8 | 1.9 |
| – YOLOE preprocess | 1.4 | 1.7 |
| – YOLOE inference | 11.6 | 14.5 |
| – YOLOE postprocess (NMS + a full-resolution mask per instance) | 19.3 | 47.8 |
| – masks copied to the CPU | 3.4 | 7.9 |
| SegFormer inference | 27.6 | 28.3 |
| SegFormer preprocess (resize 0.6, numpy normalise 2.0, upload 0.9) | 3.5 | 3.7 |
| Navigation | 9.8 | 29.6 |
| Sobel / colour / tracking | 3.5 / 2.4 / 2.7 | 5.5 / 3.8 / 3.2 |

**What this showed:**
- YOLOE's cost is mostly the postprocess. ultralytics upsamples every instance's mask to the full frame
  (`retina_masks`), and wide-sidewalk frames return 30–70 instances.
- The prompt-box search was a pure-Python loop of about 32,500 steps per frame.

## Test 2: the 2 FPS idle slowdown
The same 120 frames were run back to back and with a 0.4 s pause between frames.

| | Total mean | SegFormer inference | SegFormer preprocess (CPU only) | YOLOE |
|---|---|---|---|---|
| Back to back | 111 ms | 27.5 ms | 3.1 ms | 53 ms |
| 0.4 s pause | 165 ms | 47.2 ms | 10.2 ms | 71 ms |

**Most of the gap between offline and live timings is the Mac slowing down between frames.** Both the CPU-only and
the GPU stages are 1.5–3x slower after an idle pause. Ways to prevent it were tried, each with the same pause:

| Method | Mean | Result |
|---|---|---|
| Plain pause | 177.6 ms | reference for this run |
| Thread priority "user interactive" (macOS QoS) | 178.5 ms | no effect |
| Busy-wait instead of sleeping | 126.1 ms | CPU stages recover; GPU inference still 39 ms instead of 27 ms. Wastes a CPU core (battery) |
| 70 ms of tiny GPU work before each frame | 173.8 ms | no effect |

The slowdown comes from the Mac's power management, not from the model. On the glasses hardware it will be different,
so measure it there.

## Test 3: threading and running stages in parallel

| Option | Result |
|---|---|
| SegFormer and YOLOE on the GPU at the same time, from 2 threads | **Crashes.** Metal assertion "Scheduled handler provided after commit call": PyTorch's MPS backend cannot take GPU work from two threads. YOLOE also needs SegFormer's focus area for its prompt box, so the two can only overlap if the previous frame's box is used, which changes the output |
| Sobel and colour checks in 2 threads | 7.6 → 4.6 ms, identical output. OpenCV and numpy release Python's GIL. **Adopted** |
| Navigation's two halves in parallel | Not worth it: A* is pure Python, so threads do not run it in parallel (GIL). The reachability skip (below) removes most of the cost instead |
| Pipelining (next frame's SegFormer during this frame's checks) | Not useful at 2 FPS: the next frame has not arrived yet. It raises throughput, not single-frame latency |

## Test 4: speed options against quality
All runs below are back to back, on 600 frames.

| Option | Mean / p95 (ms) | IoU | Routes ok | Same as now | Decision |
|---|---|---|---|---|---|
| Unchanged model | 96.6 / 133.2 | 0.821 | 369 | – | – |
| SegFormer normalisation on the GPU | 95.8 / 133.6 | 0.821 | 369 | 600/600 masks | **adopted** |
| Sobel and colour checks in 2 threads | 95.0 / 132.0 | 0.821 | 369 | 600/600 | **adopted** |
| Navigation skips unreachable destinations | 93.3 / 125.3 | 0.821 | 369 | 600/600 masks and status | **adopted** |
| Vectorised prompt-box search | 90.4 / 128.8 | 0.8211 | 369 | 587/600 masks, 600/600 status | **adopted** |
| **All four** | **83.5 / 114.8** | **0.8211** | **369** | 587/600, 600/600 | |
| **All four, 2 FPS idle** | **122.6 / 158.6** | 0.8211 | 369 | | unchanged model, idle: 137.3 / 179.6 |
| YOLOE masks merged per class on the GPU (exact) | 97.0 / 134.1 | 0.821 | 369 | 600/600 | no gain: the cost is the upsampling, not the copy |
| YOLOE masks merged at prototype resolution | 92.5 / 127.5 | 0.819 | **349** | 57/600 | rejected: −20 routes |
| Prompt-box cells of 8 px instead of 4 | 90.4 / 123.9 | 0.820 | 367 | 239/600 | replaced by the vectorised search (same speed, no loss) |
| `YOLOE_IMGSZ` 512 | 98.4 / 132.9 | 0.817 | 410 (unsafe 46 → 9) | 46/600 | rejected: no faster, lower IoU |
| `YOLOE_CONF` 0.10 | 86.4 / 113.0 | **0.803** | **354** | 114/600 | rejected: quality loss |
| `NAV_MAX_DEST_TRIES` 6 | 96.1 / 133.4 | 0.821 | **361** | 600/600 masks | rejected: −8 routes for no time |

**Notes:**
- **Prompt-box ties.** The vectorised search finds the same largest area on all 600 label masks. On 13 frames of the
  full pipeline, two rectangles shared the largest area and it picked the other one. The box size is the same, and
  route status is identical on every frame.
- **The first reachability version was not exact.** It turned 46 "unsafe" frames into "no path", because it treated a
  blocked start node as unreachable while A* still starts there. The fixed version counts the start node as always
  reachable and matches A* on every frame.
- **`YOLOE_IMGSZ` 512 found many more "ok" routes (410).** Most came from frames that were "unsafe" before, because the
  focus area changed. It is not a sign of better quality: IoU and precision both fell.

## What was changed
| Change | File | What it does |
|---|---|---|
| GPU normalisation | `AI Glasses Model/sidewalk_system.py` (`_preprocess`) | Only the resize runs on the CPU. The uint8 image is uploaded (4x smaller than float32), and the channel swap and normalisation run on the GPU. Same values as before |
| Vectorised prompt-box search | `AI Glasses Model/yoloe_expand.py` (`inscribed_box`) | Row-by-row maximal-rectangle method (height, left and right per column) in numpy, instead of a per-column Python stack. 7.6 → 0.9 ms; same largest area |
| Unreachable destinations skipped | `AI Glasses Model/navigation.py` (`Planner.reachable`, `Planner.astar`) | One sweep up the grid finds every node a path can reach (moves never go down, so the sweep is exact). A* returns "no path" at once for any other goal. Removes up to 24 failed searches on blocked frames |
| Checks in parallel | `AI Glasses Model/sidewalk_system.py` (`process`), `AI Glasses Model/model_config.py` (`PARALLEL_CHECKS = True`), flag `--parallel-checks / --no-parallel-checks` | With both checks on, Sobel and colour run in a 2-worker thread pool. `timing_ms` then reports their wall time as `checks_ms`; each check's own time is still in `sobel_ms` and `color_ms` of the result |

**Checks after the change:**
- The pipeline's JSON output on walk A frames 1–30 is identical to before, apart from timing fields. This holds with
  parallel checks on and off.
- The colour check runs once per frame.
- The stage times add up to the latency again (164.1 ms against 164.2 ms on a sample frame).
- **Live replay** (`simulate_sidewalk.py --walks A --out runs/speedups_live`): 600/600 frames processed, none dropped.

| | Before (Dec 1) | After (Dec 5) |
|---|---|---|
| Latency mean / p95 | 137.5 / 177.9 ms | **123.7 / 161.9 ms** |
| SegFormer preprocess | 13.1 ms | 6.9 ms |
| YOLOE stage | 59.9 / 94.1 ms | 54.7 / 89.6 ms |
| Navigation | 10.2 / 24.7 ms | 9.6 / 21.8 ms |
| IoU (precision / recall) | 0.821 (0.962 / 0.849) | 0.821 (0.962 / 0.849) |
| Routes ok / unsafe / no path / no destination | 369 / 46 / 90 / 95 | 369 / 46 / 90 / 95 |
| Near-field sidewalk covered | 89.6% | 89.6% |

- **Offline, back to back** (`eval_frame_cost.py`): 84.3 ms mean, 80.4 ms median and 121.1 ms p95; 15.9% of frames
  are over 100 ms.

## What we learned
- **The live timing on this Mac is mostly set by power management.** The same code takes 84 ms back to back and
  124 ms with 2 FPS pauses. Neither thread priority nor a GPU warm-up prevents the slowdown.
- **Two GPU models cannot share the Mac GPU from two threads.** MPS crashes. Running stages in parallel only helps for
  CPU stages that release the GIL (OpenCV and numpy).
- **Most of YOLOE's cost scales with its instance count.** Every instance gets a full-resolution mask. Every cheaper
  way of making those masks, or of making fewer of them (lower resolution, a smaller input, a higher confidence cut),
  lost routes or IoU.
- **Pure-Python loops were the cheapest wins.** The prompt-box search and repeated failing A* searches cost 8–25 ms
  and could be removed without changing the output.
- **SegFormer's inference (27 ms back to back, 39 ms live) is now the floor.** Earlier tests rejected smaller inputs
  (lower IoU, or more of the pothole left walkable).

## Recommendations
- **Measure on the target glasses hardware before tuning further.** The idle slowdown and the GPU speed will differ.
- **To reach < 100 ms on every frame on this Mac, a quality trade is needed.** The best candidates are:
  - YOLOE's per-instance full-resolution masks (postprocess p95 about 48 ms);
  - a smaller SegFormer input.

  Both lost quality in these tests, so treat either as a deliberate trade-off.
- **Run timing comparisons on mains power and 2–3 times.** All of these runs were on battery.

## Limits
- **Data:** one labelled walk (dataset_flip walk A, frames 1–600) on one machine (M5, MPS, on battery).
- **Runs:** most options were timed once. Differences under about 2 ms are within run-to-run noise.
- **Idle-mode tests:** these used 120 frames. The final idle runs used all 600.

## Files
- **Live replay after the change:** `runs/speedups_live/` (`summary.json`, `per_frame.csv`).
- **Test 4 results:** `runs/runtime_optimization/variant_*.json`.
- **Offline per-frame cost after the change:** `runs/runtime_optimization/frame_cost_after.csv`.
- **Test scripts:** `runs/runtime_optimization/`. They patch the **pre-Dec 5** code at run time, so on the current
  code their "base" run already includes the four changes.

  | Script | Tests |
  |---|---|
  | `profile_stages.py` | Test 1 |
  | `idle_tests.py`, `parallel_tests.py` | Tests 2 and 3 |
  | `variants.py` | Test 4 |
  | `boxcheck.py` | prompt-box search check |

- **Reproduce the live replay:**
  `python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --out runs/speedups_live`
