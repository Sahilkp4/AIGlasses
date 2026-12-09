# Navigation Tests: Summary

**Date:** November 18, 2026

**Update (December 5):** the figures below are from November 18 and predate YOLOE, the reachability skip and the new planner.
- **Current A\* planner, full pipeline on walk A** (fixed machine settings):
  - navigation 7.6 ms mean, 18.4 ms p95;
  - routes ok / unsafe / no_path / no_destination: 371 / 42 / 90 / 97.
- **New `dp` planner** (Point C anywhere safe, toward the last frame's destination):
  - navigation 2.8 ms mean, 3.7 ms p95;
  - 420 route frames.
- See [Navigation Planner Test Summary.md](Navigation%20Planner%20Test%20Summary.md).

**Outcome:** Navigation (`navigation.py`) is built, part of the full model, and on by default with the side-of-street flag set to right. It plans a route for the wearer's body, padded to 1.5 times the user's width, from the bottom centre of the frame to a destination ahead. The route goes around confirmed obstacles and stays on sidewalk-labelled ground.

**Full walk A, current logic** (600 frames, live at 2 FPS, `runs/nav/centre_dest_1_600/`):

| | Frames |
|---|---|
| Route found, wholly on safe sidewalk (`ok`) | 353 |
| Route found, uses sidewalk outside the focus area (`unsafe`) | 17 |
| No route (`no_path`) | 166 |
| No destination fits (`no_destination`) | 64 |
| Route through a confirmed obstacle box | **0** |

- **Accuracy:** sidewalk IoU is unchanged at 0.654. Navigation only reads the masks; it never changes them.
- **Cost:** navigation takes 16.6 ms per frame on average (p95 54.9 ms). Total latency is 66.4 ms (p95 106.5 ms), with no dropped frames.
- **Main open problem:** 156 of the 166 no-route frames have a blocked start. The padded band at the wearer's feet already touches ground the model did not label as sidewalk, or a confirmed box. Without those, only 10 frames have no route.

## Goal
The earlier stages say which pixels are sidewalk, which flags persist, and which boxes are confirmed obstacles. Nothing turned that into guidance for a blind wearer. The goal was:
1. Estimate the wearer's width in pixels from the test frames. The user is 20 inches wide.
2. Propagate that width forward as the user's bounding box, the space the wearer takes up walking ahead. Have the obstacle checks score it too.
3. Split the centre column of the feature-tracking grid into a left and a right half.
4. Pick a destination ahead, in the half matching a side-of-street flag.
5. Route the user's bounding box there:
   - never through a confirmed obstacle box;
   - around each obstacle on the side with more safe sidewalk;
   - safest route first, then shortest.

## Final design (`navigation.py`)
| Setting | Value |
|---|---|
| User width | `USER_WIDTH_M` 0.508 m (20 in) |
| Width in pixels at row y | `0.508 × (y − horizon) / camera height`, 0 at and above the horizon |
| Horizon | `feature_tracking.HORIZON_FRAC` (row 264 at 960 x 540) |
| Camera height | `CAMERA_HEIGHT_M` 1.58 m, from labelled people (`--calibrate`, `--camera-height`) |
| User width at the bottom row | 88.5 px at 960 x 540 |
| Forward box scored by the checks | 1 user width, centred, bottom row up to the horizon (`user_corridor`) |
| Route footprint | `PATH_WIDTH_FACTOR` 1.5 user widths wide, 8 rows high (`CELL`) |
| Planning grid | Nodes every 8 px, rows while the user is at least 3 px wide (`MIN_WIDTH_PX`) |
| Moves | Up, diagonally up, sideways; never back |
| Hard blocks | Confirmed track boxes (coasting included), any pixel not labelled sidewalk (holes and road included), off-frame (`SIDEWALK_ONLY`) |
| Ignored | Tentative track boxes |
| Safe ground | Focus area minus confirmed boxes |
| Step cost | `1000 × unsafe share` + `50 × share on an obstacle's less clear side` + length in user widths |
| Destination cells | Close cell (R1) of the flag's half, plus the middle centre cell (R2, full centre-column width) |
| Destination rows tried | Up to 12 per half (`MAX_DEST_TRIES`) |
| Side-of-street flag | `--side right` (default) or `left`; dropped when an obstacle is in the way |
| Steering | Sideways offset of the route about 2 user widths (~1 m) ahead; under 0.15 m is "straight" |

Command line:
- **`sidewalk_system.py`, `simulate_sidewalk.py`:** `--navigation/--no-navigation`, `--side`, `--camera-height`.
- **`navigation.py`:** `--calibrate`, plus `--source`, `--first`, `--last` for JSON lines only.

## How navigation works
### Terms
- **Focus area:** the largest connected region SegFormer labels sidewalk (`sidewalk_system.py`).
- **Confirmed box:** a tracker box with state `guaranteed`, including coasting ones (`feature_tracking.py`).
- **Footprint:** the part of the frame the padded user occupies at one grid node. It is the 8 rows above the node and 1.5 user widths wide, centred on the node. The **route line** is the footprints' centres. The **padding band** is all footprints along the route put together.
- **Flag's half:** the half of the centre column (x 240–720) matching `--side`, split at x 480. Right is x 480–720, left is x 240–480.
- **Close, middle, far:** regions R1 (rows 351–540), R2 (254–351) and R3 (205–254) from `feature_tracking.region_tops`.

### Geometry
On flat ground, a camera at height `h` sees a ground width `W` at image row `y` as `W × (y − horizon) / h` pixels. This is true whatever the focal length, so the camera height is the only constant to calibrate.

`calibrate_camera_height()` reads every `person` polygon in walk A's labels and assumes each person is 1.7 m tall. It skips people whose feet are less than 26 px below the horizon, or who are under 20 px tall. Each person gives `h = 1.7 × (feet row − horizon) / person height in px`.
- **Result:** 38 people, median 1.585 m.
- **Spread:** percentiles 10/25/50/75/90 are 1.14/1.33/1.58/2.64/6.47 m. Partly hidden people make it wide, which is why the median is used.

### Step by step, each frame
1. **The forward box is scored by the checks.** `SidewalkNavigator.process` passes the 1-user-width forward box as `extra_area`. `SobelTexture.verify` and `ColorDifference.verify` then score the focus area, its holes, and this box. Their references still come from sidewalk-labelled focus pixels only. Flags in the box flow into the tracker like any other flag.
2. **Safety maps.**
   - **hard:** confirmed boxes.
   - **safe:** the focus area minus hard.
   - **allowed:** the sidewalk label.
3. **Footprint costs per grid node.** Integral images give each node's footprint, in constant time per node:
   - its unsafe share: pixels not in safe, plus any part off the frame;
   - whether it is blocked: it touches hard, a non-sidewalk pixel, or the frame edge.
4. **Destination candidates.** Two cells are searched:
   - the flag's half of the close region;
   - the middle region across the whole centre column.

   For each grid row, top down, and for each half, the planner finds the nodes whose footprint is wholly safe and not blocked, and takes the middle of the widest run. Candidates are ordered highest first, so the destination is as far ahead as the sidewalk allows. The other half can only offer destinations in the middle region.
5. **Side choice per obstacle** (`choose_sides`). For each confirmed box that the straight band from the start to a destination runs into, safe pixels are counted in a strip one footprint wide on each side of the box, over its rows. The side with more is preferred; ties go to the side nearer the straight line. Passing through the other side's strip costs `SIDE_PENALTY` per footprint share, but it is not forbidden.
6. **Route search** (`Planner.astar`). A* from the bottom centre node (x 480, row 539) to the destination.
   - **Each step costs:** `1000 × unsafe share + 50 × penalty share + step length / mean user width`.
   - **That makes the order:** safest first, then the clearer side of each obstacle, then shortest.
   - **Heuristic:** the straight-line distance divided by the widest user width, which never overestimates.
   - **Unreachable destinations are skipped** (since Dec 5, `Planner.reachable`). One sweep up the grid finds every node a path can reach. A destination outside that set returns "no path" at once instead of a full failed search. Results are identical on all 600 frames of walk A; the navigation p95 fell from 21 to 17 ms ([Runtime Optimization Test Summary.md](Runtime%20Optimization%20Test%20Summary.md)).
   - The start node itself may be blocked, but every node after it must be free.
7. **Side-of-street flag.**
   - **Free path:** if the straight way to the best destination in the flag's half meets no confirmed box, and a route reaches it, that route is used.
   - **Obstacle in the way:** otherwise (`flag_overridden`), the planner tries each half's candidates top down, up to 12 rows, and keeps the first route that reaches one. Between the two halves it picks, in order:
     1. least unsafe ground;
     2. furthest destination;
     3. shortest length;
     4. the flag's half on a full tie.

   So an obstacle on the right can be passed on the left, and routes can weave through several boxes.
8. **Outputs.**
   - **Route shape:** the destination, and the route line simplified to its turning points.
   - **Padding band:** the band itself, the share of it on unsafe ground, and the confirmed-box pixels it touches (start footprint excluded; always 0).
   - **Obstacles:** each one's side choice, safe-pixel counts and the side the route actually passed (`passed`).
   - **Flag:** `flag_overridden` and `chosen_half`.
   - **Steering:** `lateral_m` and `steer`.
   - **Status and timing:** `start_blocked`, `status` and `nav_ms`.

### Status values
| Status | Meaning |
|---|---|
| `ok` | Route found; the padding band is wholly on safe sidewalk |
| `unsafe` | Route found, but the band touches sidewalk outside the focus area, or the start footprint touches non-safe ground |
| `no_path` | Destinations exist, but no route reaches any tried one |
| `no_destination` | No node in the destination cells has a wholly safe, unblocked footprint |

### Overlay (`simulate_sidewalk.py --video`)
The route is drawn on the existing fullscreen overlay, the one with the legend at the top, by `navigation.draw_route`:
- **Padding band:** cyan, with its edge outlined.
- **Route line:** white over a black edge.
- **Destination:** a magenta circle.
- **Header:** a third line shows the status, side, steer and offset, unsafe share, flag override, the side each obstacle was passed on, whether the start is blocked, and navigation time.
- **Legend:** adds "route line", "route padding (1.5x user width)" and "destination".

## Main findings
- **No route ever crossed a confirmed obstacle,** in any configuration tested.
- **The blocked start is now the main failure.** A 1.5x footprint at the bottom row is about 132 px wide. It often touches the painted centre stripe (a hole, not sidewalk), a gap where SegFormer missed the sidewalk at the frame's bottom edge, or a thin confirmed box at the feet. The A* cannot leave the start, and the frame stops.
- **Making routes stay inside the focus area traded unsafe routes for no routes.** Routes that leave safe sidewalk fell from 172 to 17 frames. Frames with no route rose from 6 to 135.
- **The extra centre cell gives further destinations and fewer frames with nowhere to go.** 244 of 370 destinations moved into the middle region. No-destination frames fell from 99 to 64. The median destination row on frames 1–60 rose from about 355 to 291.
- **Soft side penalties replaced hard walls.**
  - **Walls:** blocking the losing side from the box to the frame edge failed 6 of 42 times at 1.5x width, falling back to no side rule at all.
  - **Penalties:** routes passed 62 of 64 obstacles on the clearer side, and routes stay possible through several boxes.
- **Dropping the flag lets the route go left of obstacles.** With the current logic, 260 of 600 frames dropped the flag, and 18 of them routed through the left half.
- **Planning to both halves costs time.** Navigation went from 8.5 to 16.6 ms on average, with a tail up to 236 ms on one frame.
- **Navigation does not change detection accuracy.** IoU stayed 0.654 in every full run. Scoring the forward box adds flags outside the focus area, but the refined focus is unchanged.

## Code changes
| File | Change |
|---|---|
| `navigation.py` (new) | Calibration, the user's forward box, the grid halves, the planner, `navigate()`, `draw_route()`, and a JSON-lines runner |
| `sobel_texture.py` | `verify(..., extra=None)`: also scores `extra`, crop widened to cover it; reference unchanged |
| `color_difference.py` | `verify(..., extra=None)`: same pattern |
| `sidewalk_system.py` | `SidewalkNavigator(side=None, camera_height=...)`. With a side, `process()` builds and passes the forward box, runs `navigate()` last, and returns `navigation`, `corridor` and `navigation_ms`. CLI: navigation on by default, `--side right`, `--source` accepts a jpg directory with `--first` / `--last` |
| `simulate_sidewalk.py` | Navigation on by default (`--side right`); route drawn on the overlay; navigation masks packed per result to save memory |

`extra_area=None` and `side=None` keep the earlier behaviour, so the evals that build their own navigator are unaffected.

## Evaluation method
- **Route counts and checks:** `navigation.py --source data/dataset_flip --last N --side right` prints one JSON line per frame. It runs the full pipeline offline, one frame after another. Per-frame destinations, statuses and side choices come from these files (`navigation.jsonl` in each run folder).
- **What was checked on every run:**
  - routes never touch a confirmed box after the start (`path_hard_px` = 0);
  - destinations lie in the allowed cells.
- **Overlay and timing:** `simulate_sidewalk.py --walks A --video` replays walk A live at 2 FPS on MPS. It gives IoU, per-stage latency, CPU and memory, and the overlay video. Its route statuses can differ slightly from the offline counts, because the live replay processes frames on a wall clock; with 0 drops here, the frames are the same.
- **Debug runs:** frames with no route were investigated by replaying frames 1–50 and inspecting the planner state (start footprint, blocked nodes, what blocks them).

## Development tests
All on walk A, side right, unless noted.

### 1. First planner: user width 1x, walls around obstacles
- **Destinations:** the flag's half of R1–R3.
- **Obstacles:** confirmed boxes were hard walls. Tentative flags and non-focus ground were unsafe but passable.
- **Side choice:** the losing side was walled off from the box to the frame edge.

| Frames | ok | Through tentative | unsafe | no_path | no_dest |
|---|---|---|---|---|---|
| 1–30 | 23 | 4 | 3 | 0 | 0 |
| 1–60, right | 39 | 14 | 6 | 1 | 0 |
| 1–60, left | 33 | 18 | 6 | 1 | 2 |

- **Side choices:** 22, all held.
- **Navigation time:** 20 ms on average, 33 ms at most.
- **Frame 21:** the route went right around the manhole cover (#149), with 1,891 safe px on that side against 618 on the left.
- **Frame 23:** the route swung about 1 m left to avoid tentative flags.

### 2. Tentative boxes ignored
Only confirmed boxes count. Safe ground became the focus area minus confirmed boxes, and the overlay stopped drawing tentative boxes.

| Frames 1–60 | ok | unsafe | no_path |
|---|---|---|---|
| Before | 39 | 6 (+14 through tentative) | 1 |
| Tentative ignored | 48 | 11 | 1 |

The frame 23 detour shrank from 0.96 m to 0.49 m.

### 3. Padding to 1.5x the user width
The footprint, destination fit and side strips all use 1.5 user widths, so about 5 in of clearance either side of the body.

| Frames 1–60 | ok | unsafe | no_path | Side choices | Not held |
|---|---|---|---|---|---|
| 1x | 48 | 11 | 1 | 22 | 0 |
| 1.5x | 45 | 14 | 1 | 42 | 6 |

### 4. Frame 50: obstacle at the feet
- **The box:** track #352, 68 x 5 px at x 391–459, rows 531–536, confirmed after 4 frames. It is probably a seam or shadow edge that the size check could not discard, because it is clipped at the frame edge.
- **Why there's no route:** the start footprint (x 414–547) and every node from x 328 to 520 in the bottom two grid rows overlap it, so A* cannot leave the start. 33 destinations existed. At 1x width the frame also had no route.
- **Status:** the fix (step out of a blocked start, or ignore the bottom rows) has not been chosen.

### 5. Integration into the full system
- **Command:** `sidewalk_system.py --source data/dataset_flip --last 600`, with destinations in R1–R3.

| ok | unsafe | no_dest | no_path |
|---|---|---|---|
| 308 | 204 | 82 | 6 |

- **No-route frames:** 50, 135, 212, 320, 340, 383.
- **Blocked start:** 13 frames.
- **Side choices:** 99, of which 9 were not held.
- **Discarded layouts:** the first route overlays were a custom full-frame view and the 2x2 debug panel. They were replaced by the existing fullscreen overlay, with the route added (`runs/nav/full_system_overlay/`). There, IoU was 0.654, latency 62.7 ms (p95 88.0), and navigation 12.7 ms (p95 29.8).

### 6. Destination in the foreground cell only
- **Rule:** destinations only from the close (R1) cell of the flag's half, rows 351–540, x 480–720.
- **Frames 1–60:** all 59 destinations were inside the cell (x 480–712, rows 355–435). 47 ok, 12 unsafe, 1 no_path.
- **Frames 1–600:**

| ok | unsafe | no_path | no_dest |
|---|---|---|---|
| 323 | 172 | 6 | 99 |

- **Speed:** navigation 8.5 ms (p95 15.2), total latency 58.1 ms (p95 71.5), IoU 0.654. Output: `runs/nav/foreground_dest_1_600/`.

### 7. Route kept inside the focus area
- **Rule:** any footprint touching a pixel outside the focus area or the frame was blocked, with holes counting as outside.
- **Frames 1–600:**

| ok | unsafe | no_path | no_dest |
|---|---|---|---|
| 349 | 17 | 135 | 99 |

- **Blocked start:** 121 of the no-route frames.
- **Speed:** navigation 8.7 ms (p95 17.8), latency 59.0 ms (p95 73.5). Output: `runs/nav/focus_only_1_600/`.
- **Result:** superseded by step 8.

### 8. Current logic
- **Sidewalk outside the focus area passable again,** costed as unsafe. Non-sidewalk ground still blocks.
- **Destinations also in the middle centre cell.**
- **Flag dropped when an obstacle is in the way.**
- **Soft side penalties** instead of walls.
- **Up to 12 destination rows tried per half.**

**Frames 1–60:**
- **Counts:** 47 ok, 3 unsafe, 10 no_path.
- **Destinations:** median row 291.
- **Flag:** dropped in 35 frames; 6 of those chose the left half.
- **Obstacle sides:** 36 of 38 passed on the clearer side.
- **Navigation time:** 28.2 ms on average, 75.5 ms at most.

The no-route frames, diagnosed:

| Frame | Cause |
|---|---|
| 32, 37 | The whole start band (1,064 px) is unlabelled: SegFormer missed the sidewalk at the bottom edge |
| 1, 38 | Part of the start band is unlabelled (109 and 618 px) |
| 4, 40 | The start is free, but unlabelled ground blocks every way further on |
| 50 | The confirmed box at the feet (180 px of the start band) |

**Frames 1–600:** see the full live run below.

## Full live run (`simulate_sidewalk.py --walks A --video`, 2 FPS, MPS)
| | Foreground only | Focus only | **Current** |
|---|---|---|---|
| ok | 323 | 349 | **353** |
| unsafe | 172 | 17 | **17** |
| no_path (of which start blocked) | 6 (6) | 135 (121) | **166 (156)** |
| no_destination | 99 | 99 | **64** |
| Through a confirmed box | 0 | 0 | **0** |
| Destinations in R2 | 0 | 0 | **244 of 370** |
| Flag dropped / left half chosen | – | – | **260 / 18** |
| Navigation mean / p95 ms | 8.5 / 15.2 | 8.7 / 17.8 | **16.6 / 54.9** |
| Latency mean / p95 ms | 58.1 / 71.5 | 59.0 / 73.5 | **66.4 / 106.5** |
| IoU (live) | 0.654 | 0.654 | **0.654** |

- **Current run's machine load:** CPU 58.5 ms per processed frame (11.7% of one core), peak memory 2.1 GB. Most of that memory is the replay preloading 600 frames.
- **No-route count went up:** against the focus-only run, the extra destination cell gave 35 more frames a destination, while no-route frames rose by 31 and `ok` frames by 4. Most of the newly reachable destinations sit behind a blocked start (156 of the 166 no-route frames have one).

Outputs: `runs/nav/centre_dest_1_600/`, with:
- `overlay_walkA.mp4`
- `navigation.jsonl`
- `summary.json`
- `per_frame.csv`

## Performance on wearable hardware
**Per-stage times.** These are from the step 5 run (`sidewalk_system.py`, 599 frames after warm-up), on an Apple M5 with 16 GB and SegFormer on MPS:

| Stage | Mean ms | p50 | p95 | Max |
|---|---|---|---|---|
| Segmentation and pre/post-processing | 26.1 | 26.1 | 31.6 | 48.9 |
| Sobel | 6.6 | 6.2 | 11.5 | 12.6 |
| Colour | 3.4 | 3.1 | 5.5 | 6.1 |
| Tracking | 2.0 | 1.8 | 3.1 | 4.9 |
| Navigation | 12.5 | 10.4 | 29.6 | 46.7 |
| **Total** | **50.5** | **47.8** | **78.2** | **94.6** |

**Assessment:**
- **The model is small.** SegFormer-B0 has 3.7 M parameters and is about 8 GFLOPs at 512 x 512 (the published figure, not measured). The non-model stages are about 24 ms of CPU.
- **On a wearable chip with a GPU or NPU,** with the model exported (TensorRT, Core ML, TFLite) and in FP16 or INT8, several to 10+ FPS is a reasonable expectation. Walk A's frames are about 2 FPS apart.
- **On a CPU-only board,** about 1–3 FPS is likely.
- **These device figures are estimates.** Nothing was measured on device. The navigation tail has also grown since this table (current p95 54.9 ms).

## Recommendations
- **Handle a blocked start.** This is the biggest remaining failure: 156 frames. Options:
  - let A* leave a blocked start through blocked nodes at high cost, until the first free node;
  - or ignore the bottom few rows, which the wearer is already standing on.

  The first keeps every later check strict.
- **Speed up the planner.** The route search is plain Python, and with two halves it reaches 236 ms on bad frames. Options: compile it (numba or C), use a coarser grid near the bottom, or skip planning the second half when the first already has a clean, far route.
- **Look at the confirmed boxes at the feet.** Thin boxes clipped at the bottom edge, like #352, survive the size check. Excluding boxes clipped at the bottom edge from confirmation would remove false stops.
- **Validate the steering output on real walking.** `lateral_m` and `steer` exist, but have not been turned into audio or haptics or checked with a user.
- **Measure on the target device** before tuning further for speed.

## Limits
- **Calibration rests on this dataset.** `CAMERA_HEIGHT_M` comes from 38 labelled people, assumed 1.7 m tall, in one walk. `HORIZON_FRAC` is calibrated on the same dataset. A different wearer, mounting or head pitch needs new values.
- **Flat-ground assumption.** Widths are wrong on slopes, steps and kerbs.
- **R3 never holds a destination here.** R3 lies wholly above the horizon on walk A, where the ground has no width.
- **Steering is approximate.** "Shortest" is in user widths along the image, which approximates ground distance sideways but not exactly forwards. `lateral_m` needs no focal length; a heading angle would need one, so none is reported.
- **Navigation depends on the earlier stages.**
  - It inherits SegFormer's misses. Unlabelled sidewalk blocks the route, including at the wearer's feet.
  - It ignores tentative boxes, so a real obstacle is avoided only once the tracker confirms it, after 3 frames.
  - False confirmed boxes, such as off-sidewalk ground flagged inside the forward box or seams at the bottom edge, block routes as if they were real.
- **No memory between frames.** The destination and route are re-planned every frame, so the steer can change from frame to frame.
- **Old outputs in `runs/nav/`.** `right_1_30.mp4`, `right_1_60.mp4`, `left_1_60.mp4` and `full_system_1_600.mp4` use earlier logic and discarded layouts.
- **Nothing is committed yet.**
