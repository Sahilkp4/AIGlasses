# Speed and Memory Size Tests: Summary

**Date:** December 1, 2026

**Follow-up (December 5):** four changes that keep quality brought the live replay from 137.5 to 123.7 ms mean. The timings below are from before them. See [Runtime Optimization Test Summary.md](Runtime%20Optimization%20Test%20Summary.md).

**Outcome:**
- **The YOLOE memory stays at 8.** A memory of 5 made each frame about 2.5% faster (−3.4 ms mean). It found 8 fewer routes (361 against 369 of 600 frames), and IoU fell from 0.821 to 0.816.
- **The slowest frames are not caused by road in view.** Frames with more road are faster. The slowest 5% have two causes:
  - wide sidewalk scenes, where YOLOE returns many instances;
  - confirmed obstacles that block the route, which make navigation search both halves of the street.

The same session also moved every tunable value into one file, `AI Glasses Model/model_config.py`, and shortened the opening descriptions of the model scripts. Neither change altered the model's output (see Code changes).

## Goal
1. Find which stages take the most time per frame.
2. Measure how much faster the model gets with the YOLOE embedding memory cut from 8 to 5, and how many routes that costs.
3. Find what makes the slowest frames slow: road in view, obstacles on the sidewalk, or something else.

## Main findings
- **YOLOE and SegFormer take about 80% of each frame.** YOLOE + memory takes 44% (59.9 ms mean) and SegFormer 38% (preprocess, inference and post-processing). The classical stages (Sobel, colour, tracking, navigation) together take about 15%.
- **The memory size barely affects speed.** The stored embeddings are scored inside the same YOLOE pass as the current prompt, so a smaller window only removes classes, not passes. Going from 8 to 5 saved 2.3 ms of YOLOE time on the mean and 7.3 ms at p95.
- **A smaller memory loses routes.** At size 5, 10 frames lost a route and 2 gained one, a net loss of 8. "No path" frames rose from 90 to 97.
- **YOLOE's time grows with its instance count.** It ranged from about 25 ms with no instances to about 52 ms on average with more than 10, and up to 160 ms on wide sidewalk frames with 40–70 instances. Each instance gets a full-resolution mask.
- **Navigation's time explodes when a route is blocked.**
  - A confirmed obstacle in the straight way ahead drops the side-of-street flag, so A* is run to up to 12 destination rows in each half.
  - When none is reachable, all of them run. On frames 567–571, navigation took 95–117 ms instead of about 8 ms.
- **The first processed frame is slow (668 ms)** because YOLOE sets itself up on the GPU. That cost is one-off, not caused by the scene.
- **Today's memory-8 run reproduced the November 27 results** (IoU 0.821, precision 0.962, 369 routes), so the current code and machine match the documented system.

## Reading the timing tables
- **Mean:** the average over all processed frames.
- **p95:** the 95th percentile. 95% of frames took this long or less; only the slowest 5% took longer. It is not "the share of frames slower than the mean". On walk A, 42% of frames were above the mean of 137.5 ms, and the median was 133.5 ms.

## Test 1: where the time goes (memory 8, current defaults)
`simulate_sidewalk.py --walks A --out runs/memsize_8`: live replay of walk A at 2 FPS on an Apple M5 (MPS), 600 of 600 frames processed, 0 dropped.

| Stage | Mean (ms) | p95 (ms) | Share of mean |
|---|---|---|---|
| **YOLOE expansion + memory** | **59.9** | **94.1** | **43.6%** |
| SegFormer inference | 38.8 | 39.2 | 28.2% |
| SegFormer preprocess | 13.1 | 16.9 | 9.5% |
| Navigation | 10.2 | 24.7 | 7.4% |
| Sobel texture check | 4.6 | 7.4 | 3.4% |
| Masks (largest region) | 3.5 | 5.2 | 2.6% |
| Feature tracking | 3.3 | 4.0 | 2.4% |
| Colour check | 3.0 | 4.6 | 2.2% |
| SegFormer post-process, YOLOE cut, refine | 1.0 | 1.2 | 0.6% |
| **Total latency** | **137.5** | **177.9** | |

Latency percentiles 50 / 75 / 90 / 95 / 99: 133.5 / 148.0 / 166.0 / 177.9 / 212.8 ms. CPU: 96.8 ms per processed frame (19.4% of one core over the walk).

These agree with the November 27 stage table in `YOLOE System Summary.md` (131.6 / 176.3 ms total, YOLOE 57.4 / 92.2 ms).

## Test 2: YOLOE memory size 8 against 5
The same live replay was run twice, back to back on the same machine. Only `--yoloe-memory-size` changed between the runs.

| | Size 8 (default) | Size 5 | Change |
|---|---|---|---|
| YOLOE time, mean / p95 | 59.9 / 94.1 ms | 57.6 / 86.8 ms | −2.3 / −7.3 ms |
| Total latency, mean / p95 | 137.5 / 177.9 ms | 134.1 / 168.9 ms | −3.4 ms (2.5%) / −9.0 ms (5%) |
| Frames processed / dropped | 600 / 0 | 600 / 0 | |
| **Routes found (ok)** | **369** | **361** | **−8** |
| Unsafe / no path / no destination | 46 / 90 / 95 | 45 / 97 / 97 | no path +7 |
| Live IoU (precision / recall) | 0.821 (0.962 / 0.849) | 0.816 (0.963 / 0.842) | −0.005 |
| Near-field sidewalk covered | 89.6% | 89.0% | −0.6 points |

**Route changes per frame:**
- **Lost:** 10 frames had a route ("ok") at size 8 but not at size 5: 65, 66, 115, 210, 212, 242, 255, 272, 287 and 557. On 8 of them the route became "unsafe" (it crossed sidewalk outside the focus area), and on 2 it became "no path".
- **Gained:** 2 frames had a route only at size 5: 30 and 78.

**Decision:** memory size 8 kept. The speed gain is close to run-to-run timing noise (each setting was run once), and the route loss is real.

## Test 3: what makes the slowest frames slow
- **Script:** `Evaluation and Overlays/eval_frame_cost.py` ran the default pipeline on all 600 frames offline (no live clock, no drops).
- **Recorded per frame:** every stage time, plus scene features:
  - labelled road and sidewalk share, from the labelme polygons at 960 x 540;
  - SegFormer focus area and expanded focus area;
  - YOLOE instances and the pixels YOLOE added;
  - flagged share, tracks and confirmed obstacles;
  - whether navigation dropped the side-of-street flag, and the obstacles on the route.
- **Offline timings are lower** than the live run (101.0 / 148.3 ms mean / p95), but the same frames are slow.

**Correlation with latency** (Spearman rank, all 600 frames):

| Feature | vs total latency | vs YOLOE time | vs navigation time |
|---|---|---|---|
| Labelled road share | **−0.49** | −0.34 | −0.50 |
| Labelled sidewalk share | 0.71 | 0.36 | 0.79 |
| Expanded focus area | 0.70 | 0.33 | **0.82** |
| YOLOE instances | 0.61 | **0.71** | 0.28 |
| Tracks | 0.53 | 0.34 | 0.46 |
| Obstacles on the straight route | 0.51 | 0.33 | 0.57 |
| Flag overridden (both halves searched) | 0.44 | 0.31 | 0.36 |
| Confirmed obstacles | 0.41 | 0.24 | 0.41 |

**Slowest 5% against the fastest 50%:**

| | Slowest 5% | Fastest 50% |
|---|---|---|
| Labelled sidewalk in view | 22% of the frame | 10% |
| Labelled road in view | 7% | 20% |
| YOLOE instances | 36 | 10 |
| Tracks / confirmed obstacles | 11.0 / 2.8 | 5.3 / 1.0 |
| Navigation searched both halves | 80% of frames | 20% |
| YOLOE time | 95.5 ms | 39.0 ms |
| Navigation time | 43.2 ms | 4.2 ms |
| SegFormer inference | 31.1 ms | 27.9 ms |

**YOLOE time by instance count:**

| Instances | Frames | YOLOE mean |
|---|---|---|
| 0 | 15 | 25.4 ms |
| 1–2 | 19 | 40.2 ms |
| 3–5 | 52 | 38.7 ms |
| 6–10 | 134 | 44.3 ms |
| 11 or more | 380 | 52.3 ms |

**Navigation time:** 16.0 ms mean on the 196 frames where it searched both halves, against 6.7 ms on the other 404.

**The two kinds of slow frame:**

| Frames | What is in view | What is slow |
|---|---|---|
| 1 | Start of the session | YOLOE set-up on the GPU: 483 ms of a 668 ms frame (one-off) |
| 4–20 | Wide sidewalk (18–32% of the frame), almost no road, 2–6 confirmed obstacles | YOLOE returns 36–72 instances and takes 80–160 ms |
| 567–571 | 1–2 confirmed obstacles, no reachable destination ("no path") | Navigation tries every destination row in both halves: 95–117 ms |

The live run's slow clusters line up with the same causes:
- frames 9–25: wide sidewalk;
- frames 124–132: the cone and the pothole, frames 129–135;
- frames 445–469: the bike racks, frames 441–470;
- frames 560–571: blocked routes.

SegFormer's time is nearly constant from frame to frame and plays no part.

## Code changes in this session
These changes are not tests, but they were checked so that earlier results still hold.
- **`AI Glasses Model/model_config.py`:** every tunable value of the model in one file, grouped by script. Each value has its range and the effect of raising or lowering it.
  - Every model script reads its values from it under its old names, so the evaluation scripts still work unchanged.
  - Command-line flags still override it for one run.
  - Values that were written straight into the code (YOLOE memory size, prompt-box step, mask cut-off, Sobel kernel size, connectivities, debug-video frame rates) are now named entries.
- **Check:**
  - Before and after the change, every constant and function default of the 7 model scripts was identical.
  - The `--help` output of `sidewalk_system.py` and `navigation.py` was identical.
  - The pipeline's JSON output on walk A frames 1–30 was identical (timing fields left out).
  - Editing a value in the config reached the module and the CLI default.
- **Opening descriptions of the model scripts:** shortened to what each script does, its steps, its usage and a pointer to its summary. Test results that were only in the scripts were moved to the summaries:
  - `Sobel Test Summary.md`: the threshold sweep and why the window is wide and short;
  - `Feature Tracking Test Summary.md`: nine limits;
  - `YOLOE System Summary.md`: the ~25 ms reused YOLOE pass.

## Recommendations
- **Keep the YOLOE memory at 8.**
- **To cut the slowest frames, start with navigation.** Lowering `NAV_MAX_DEST_TRIES` (12), or stopping the search once one half's destinations are unreachable, only affects frames that already struggle to find a route. Re-run Test 2's route count to check the cost.
  - **Tested Dec 5** ([Runtime Optimization Test Summary.md](Runtime%20Optimization%20Test%20Summary.md)): `NAV_MAX_DEST_TRIES` 6 lost 8 routes for almost no time, so it was rejected. Skipping unreachable destinations is exact and was adopted.
- **To make YOLOE faster, change the size of each pass, not the memory:**
  - lower `YOLOE_IMGSZ` (640) so each mask costs less;
  - or raise `YOLOE_CONF` (0.05) a little, so fewer low-confidence instances are returned (this will recover less sidewalk).

  Test each with the same 8-against-candidate run (latency, routes, IoU).
  - **Tested Dec 5:** both rejected. `YOLOE_IMGSZ` 512 was slower and lowered IoU (0.817). `YOLOE_CONF` 0.10 saved 10 ms but cost IoU (0.821 → 0.803) and 15 routes.
- **Warm the models up before the first real frame** (one dummy frame at start-up) to hide the 668 ms first frame.
- **Run each timing comparison 2–3 times.** Differences of a few milliseconds are within run-to-run noise.

## Limits
- **One labelled walk.** All results are from dataset_flip walk A, frames 1–600.
- **One run per setting.** The memory 8 vs 5 timing difference is small enough to be partly noise.
- **Mac GPU only.** All timings are on an Apple M5 (MPS), not the target glasses hardware.
- **Rough labels.** The road and sidewalk shares come from the labelme polygons, which are approximate.
- **Correlation, not cause.** Wide sidewalk, many instances and confirmed obstacles tend to occur together, so their effects overlap. The instance-count bins and the frame 567–571 case separate them only roughly.
- **Peak memory differed between the runs:** 2161 MB at size 8 and 3731 MB at size 5. The cause was not investigated; a smaller window should use less memory, not more.

## Files
- `runs/memsize_8/`, `runs/memsize_5/`: `summary.json` and `per_frame.csv` of the two live runs.
- `runs/frame_cost/per_frame_cost.csv`: per-frame stage times and scene features (Test 3).
- `Evaluation and Overlays/eval_frame_cost.py`: produces Test 3's CSV.
  `python3 "Evaluation and Overlays/eval_frame_cost.py" runs/frame_cost/per_frame_cost.csv`
- Reproduce Test 2:
  `python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --yoloe-memory-size 8 --out runs/memsize_8`, then the same with `5`.
