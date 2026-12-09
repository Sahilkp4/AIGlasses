# Navigation Planner Tests: Summary

**Date:** December 5, 2026

**Goal:** a fast destination planner that runs each frame on its own. Each frame it gets:
- Point A, the wearer;
- Point B, the last frame's destination;
- the safe-ground mask, the user's width and the side flag (RIGHT by default).

It picks **Point C**:
- on safe ground and reachable;
- with the user's whole width clear along the entire route;
- as far forward as possible and close to B;
- centred between obstacles.

Safety comes before forward progress and side preference.

**Outcome:**
- **The custom planner (`dp`) meets the spec and is the fastest planner that does.**
  - On cached walk A inputs, navigation takes **2.6 ms mean, 3.4 ms p95 and 3.5 ms at most**, against A*'s 7.3 / 17.8 / 36.3 ms.
  - Its time barely changes with the scene, because blocked frames no longer trigger repeated searches.
- **Full pipeline (walk A, fixed machine settings):**
  - Live: **89.3 → 84.4 ms mean**, 117.6 → 109.6 ms p95, frames over 100 ms 20.7% → **11.7%**.
  - Back to back: **77.9 → 72.4 ms mean**, 106.4 → 97.4 ms p95, frames over 100 ms 9.3% → **3.5%**.
- **More routes, more clearance:**
  - 420 route frames against 413;
  - destination in R2 on 343 frames against 323;
  - mean smallest clearance along the route 1.66 user widths against 1.40;
  - no route ever touches ground the model did not mark safe (A*: 1 frame).
- **IoU is unchanged (0.819).** The planner does not touch the masks.
- **Trade-offs:**
  - C is on the preferred half on 79% of route frames (A*: 96%);
  - the steer word changes left↔right 26 times on the walk (A*: 9);
  - the route touches human-labelled non-sidewalk on 118 frames (A*: 86). Those pixels are mask errors, not a broken rule (see Test 3).

## The planner (`AI Glasses Model/nav_planners.py`)
**Shared front end:**
1. **Grid:** nodes 8 px apart, from the bottom row up to just below the horizon (the user at least 0.5 px wide).
   **There are no other limits on C.** A* could only choose destinations in the close and middle cells of the centre column, and tried at most 12 rows per half; neither limit applies here.
2. **Clearance:**
   - per pixel, the sideways distance to the nearest unsafe pixel;
   - for each node, the smallest over its 8 rows, less 1 px, in user widths.
   
   Safe means the focus area minus confirmed obstacle boxes; everything else is forbidden.
3. **Feasible:** clearance ≥ 0.75 user widths, so the 1.5-width footprint fits. The wearer's own node is exempt.
4. **Choosing C:** among the reachable nodes on the furthest reachable row, the lowest of:
   - the route's clearance cost,
   - + 4 × distance to B (in frame widths),
   - + 1 if C is not on the preferred half.

   The route's length is left out of this score. Near the horizon one 8 px column is about 8 user widths, which would swamp the B and side terms.

**`dp` route:** an exact dynamic programme, one sweep up the rows, over A*'s moves (up, diagonal up, sideways).
- Step cost: length in user widths + 1 / clearance (clearance capped at 4 widths).
- It gives the cost to every node at once, so C is chosen with no further searches.
- The 1 / clearance term pulls the route to the middle of any space between obstacles.

**Other planners tested, all on the same front end:**
- JPS (Jump Point Search);
- greedy lookahead toward C;
- beam search (8 positions per row);
- medial axis (following the line of most clearance).

**Point B** is the last frame's destination in raw pixels (`SidewalkNavigator._nav_b`). It is the only memory kept between frames and is reset at the start of each session. Choose the planner with `NAV_PLANNER` or `--nav-planner`.

## How the tests were run
- **Data:** dataset_flip walk A, frames 1–600, 960 x 540.
- **Cached inputs (Tests 1–3):** the full default pipeline was run once. Each frame's focus area, walkable mask, confirmed tracks and labels were saved, so every planner ran on identical inputs (`eval_nav_planners.py --cache`).
- **Full pipeline (Test 5):** `simulate_sidewalk.py --walks A`, live (2 FPS camera clock) and `--back-to-back`.
- **Fixed machine settings** (`Evaluation and Overlays/bench_env.py`, new; all runs marked `controlled: true`):
  - plugged in, Low Power Mode off, no thermal warning;
  - `caffeinate`;
  - PyTorch 4 threads, OpenCV 10;
  - QoS user-interactive;
  - between live frames the clock **busy-waits** instead of sleeping (see Test 6).
- **Machine:** Apple M5 (MPS), on mains power.

## Test 1: synthetic scenes
Six hand-made scenes with a known right answer (`eval_nav_planners.py --synthetic`).

| Scene | astar | **dp** | jps | greedy | beam | medial |
|---|---|---|---|---|---|---|
| Centred in an off-centre gap between two obstacles | fail | **pass** | fail | fail | fail | fail |
| Preferred (right) half blocked: switches to the left | fail | **pass** | pass | pass | pass | pass |
| Preference LEFT, tight gap on the left: passes on the clearer right | pass | **pass** | fail | fail | fail | pass |
| Gap narrower than the footprint: no route through | pass | **pass** | pass | pass | pass | pass |
| Dead end: `no_path` | pass | **pass** | pass | pass | pass | pass |
| B on the far left of an open sidewalk: C follows B | fail | **pass** | pass | pass | pass | pass |

Why the others fail:
- **astar:** its destinations are fixed cells, so it cannot follow B or switch halves freely.
- **jps:** uniform cost, so it does not centre.
- **greedy and beam:** they head for a C chosen before the route, so they take a tight gap that points toward it.

## Test 2: planners on walk A (cached inputs, navigation step only)

| | astar | **dp** | jps | greedy | beam | medial |
|---|---|---|---|---|---|---|
| Time mean / p95 / max (ms) | 7.34 / 17.83 / 36.32 | **2.56 / 3.43 / 3.53** | 2.50 / 3.96 / 114.13 | 1.81 / 2.16 / 2.73 | 3.83 / 5.81 / 5.99 | 1.90 / 2.37 / 2.54 |
| Route frames (ok + unsafe) | 413 (371 + 42) | **420** | 413 | 420 | 420 | 420 |
| no_path / no_destination | 90 / 97 | 111 / 69 | 118 / 69 | 111 / 69 | 111 / 69 | 111 / 69 |
| Destination in R1 / R2 | 90 / 323 | 77 / **343** | 75 / 338 | 77 / 343 | 77 / 343 | 77 / 343 |
| Smallest clearance along route, mean / p5 (user widths) | 1.40 / 0.76 | **1.66 / 0.81** | 1.45 / 0.81 | 1.50 / 0.83 | 1.51 / 0.78 | 1.62 / 0.76 |
| Mean clearance along route (capped at 3) | 2.26 | **2.53** | 2.34 | 2.32 | 2.41 | 2.59 |
| Route frames touching model-unsafe ground | 1 | **0** | 0 | 0 | 0 | 0 |
| C on the preferred half | 95.6% | 79.0% | 79.9% | 79.8% | 79.8% | 79.8% |
| C outside the centre column (frames) | 0 | 6 | 8 | 8 | 8 | 8 |
| C jump between frames, mean / p95 (px) | 28.2 / 120 | 31.1 / 120 | 29.3 / 120 | 31.0 / 130 | 31.0 / 130 | 31.0 / 130 |
| Steer flips left↔right | 9 | 26 | 12 | 11 | 11 | 22 |

**What this showed:**
- **Every new planner is 3–4 times faster than A* on the mean, and has no slow tail apart from JPS.** JPS is pure Python, and one frame took 114 ms. The front end (grid and clearance) costs 1.2 ms of each.
- **Greedy and medial are the fastest, but fail synthetic scenes** (centring; the clearer side).
  - `dp` costs 0.7 ms more and passes all six scenes.
  - It also has the highest smallest clearance, which is the safety measure.
- **The extra routes come from frames A* gives up on.** For example:
  - frames 567–571 (a confirmed box across the sidewalk);
  - frames where the only safe ground ahead is outside A*'s centre-column cells.

  On frame 569, A* returns `no_path`, while `dp` plans up to just below the box.
- **`no_path` rises (90 → 111) and `no_destination` falls (97 → 69)** because the two planners use these labels differently. `dp` sets `no_destination` only when no safe node exists at all.

## Test 3: labelled-ground check
Footprint pixels (the wearer's bottom band excluded) that the **human labels** do not mark as sidewalk, or mark as an occluder (pole, person, car). The planners never see the labels, so this is a check on the masks as much as on the planner.

| On the 412 frames both route | astar | dp |
|---|---|---|
| Frames with any such pixel | 86 | 114 |
| Share of footprint pixels | 0.65% | 0.70% |
| Pixels in R1 / rows 300–351 / above row 300 | 36,140 / 7,676 / 460 | 38,149 / 9,843 / 1,004 |

- **`dp` never routes on ground the model marked unsafe** (0 frames). These pixels are places where **the model calls the ground safe but the labeller did not**:
  - thin posts inside the focus area (frame 234: the labels cut them out, the masks do not show them);
  - the focus area spilling a few pixels past the real kerb.
- **`dp` touches them a little more often for two reasons:**
  - it goes further, to the far end of the sidewalk instead of stopping in R2;
  - it centres in the *model's* safe area, which can be shifted from the true sidewalk.
- **The fix is in the masks, not the planner.** Posts should become holes in the focus area, or confirmed obstacles.

## Test 4: clearance by distance transform or binary erosion
`eval_nav_planners.py --feasibility`, 100 frames.

| | Time per frame | Agrees with the distance method |
|---|---|---|
| Sideways distance (whole Grid) | 1.19 ms | – |
| Row-banded binary erosion (feasibility only) | 0.51 ms | 99.46% of nodes |

Erosion only says yes or no. Centring needs the clearance value, so the distance method stays.

A 2-D Euclidean distance transform was tried first and dropped. It also counts the ground *ahead* of a node, so every node at the far edge of the safe ground looked unsafe, and it lost 66 route frames.

## Test 5: full pipeline, fixed machine settings

| Walk A, 600 frames | astar live | **dp live** | astar back to back | **dp back to back** |
|---|---|---|---|---|
| Latency mean | 89.3 ms | **84.4 ms** | 77.9 ms | **72.4 ms** |
| p50 / p95 / p99 | 85.8 / 117.6 / 138.1 | **81.7 / 109.6 / 124.0** | 74.8 / 106.4 / 128.1 | **69.6 / 97.4 / 113.6** |
| Max | 197.1 ms | 196.5 ms | 169.8 ms | 164.8 ms |
| Frames over 100 ms | 20.7% | **11.7%** | 9.3% | **3.5%** |
| Navigation stage mean / p95 | 7.62 / 18.35 ms | **2.79 / 3.73 ms** | 7.62 / 18.23 ms | **2.82 / 3.76 ms** |
| Frames processed (dropped) | 600 (0) | 600 (0) | 600 | 600 |
| IoU (precision / recall) | 0.819 (0.960 / 0.848) | 0.819 | 0.819 | 0.819 |
| Route status ok / unsafe / no_path / no_destination | 371 / 42 / 90 / 97 | 420 / 0 / 111 / 69 | same as live | same as live |

- **The frame time drops by about the navigation saving** (−4.9 ms live, −5.5 ms back to back), and the p95 by more (−8 / −9 ms). Navigation was a large part of the slow frames.
- **The slowest frames do not change** (~165–197 ms). They are wide-sidewalk frames, where YOLOE returns many instances.

## Test 6: repeatability of the fixed settings
- **The same A* live replay run twice:** 89.3 / 88.2 ms mean, 117.6 / 115.7 ms p95. Run-to-run variation is now about 1 ms.
- **Before the fixed settings,** the A* and DP live replays were run on battery, sleeping between frames, one after the other. DP then came out **24 ms slower** live (112.6 against 88.9 ms), even though its navigation was 3.5 ms faster. That is the Mac's power state drifting, not the model.
- **Why busy-wait is the realistic setting:**
  - On the glasses the camera runs at ~30 FPS and the live loop always has a frame waiting, so the processor never idles for the 400 ms that dataset_flip's ~2 FPS leaves.
  - Sleeping in that gap measured macOS power management instead.
  - `--idle sleep` brings the old behaviour back.

## What we learned
- **Most of the old cost was repeated searches.** A* ran one search per destination row, in both halves. One sweep up the rows gives the cost of every node; choosing C on those costs needs no search at all.
- **Clearance should be measured sideways.** The footprint is a sideways box; counting ground ahead blocks every node at the far edge of the sidewalk.
- **Removing the destination limits finds routes A* missed,** but "as far forward as possible" puts C near the vanishing point. There the sidewalk narrows towards the frame centre, so the side flag (screen halves) carries less meaning far ahead.
- **Timings are only comparable from a controlled machine state.** Plugged in, busy-wait idle, fixed threads.

## Recommendations
- **Adopted: `dp` is the default planner** (`NAV_PLANNER = "dp"` in `model_config.py`, Dec 5). It is faster, finds more routes with more clearance, and meets every point of the spec. A* stays available with `--nav-planner astar`.
- **Smooth the steering cue.** The route follows the middle of a noisy mask, so the steer word flips more often (26 against 9 on walk A). Smoothing `lateral_m` over 2–3 frames, or adding a small cost for changing direction, should help.
- **Consider the side flag as a half of the sidewalk, not of the screen,** if keeping to one side matters far ahead.
- **Fix posts and thin obstacles in the masks.** Neither planner can avoid an obstacle the focus area does not show.
- **Only compare timings from runs marked `controlled: true` with the same `--idle` mode.** Timings in summaries before this date were mostly taken on battery, sleeping between frames.

## WalkingTours check (visual)
WalkingTours Singapore 8:00–10:00 at 10 FPS (1,199 frames, no labels): `runs/nav_planners/WalkingTours_0800_1000_10fps/compare_astar_vs_dp_1_1199.mp4`.

| | A* | DP |
|---|---|---|
| Route frames | 769 (744 ok + 25 unsafe) | **775 (all ok)** |
| no_path / no_destination | 189 / 241 | 260 / 164 |
| Steer flips | 27 | 23 |

- The DP routes further along the street and through the openings between obstacles.
- Many confirmed boxes there sit on shadows and drain covers. That is a tracking issue, and it affects both planners.

## Full pipeline live on WalkingTours with DP (December 6, presentation overlay)
`Evaluation and Overlays/presentation_overlay.py`, at the defaults:
- full model with the DP planner;
- WalkingTours Singapore 8:00–10:00 as a live **10 FPS** camera, where the newest frame wins and busy frames are dropped;
- fixed machine settings, on mains power.

| Run | Frames processed / dropped | Latency mean / p95 | Route shown | No route |
|---|---|---|---|---|
| 20 s check, 8:00–8:20 | 200 / 0 | 77.4 / 104.1 ms | 107 (54%) | 93 (no path 82, no destination 11) |
| Full window, run 1 | 1,188 / 11 (0.9%) | 74.8 / 107.8 ms | 766 (64%) | 422 (no path 259, no destination 163) |
| Full window, run 2 | 1,185 / 14 (1.2%) | 75.2 / 110.0 ms | 764 (64%) | 421 (no path 257, no destination 164) |

- **It agrees with the cached-input DP check above:** 775 routes, and 260 / 164 with no path or no destination. The live run processes slightly fewer frames, so it finds slightly fewer routes.
- **The mean is under the 100 ms target, but the p95 is not** (104–110 ms). The slowest 5% of frames cause the ~1% drops.
- **A third of frames have no route.** Some are right: the walker turns towards shop walls in the first seconds. Others are not: several no-path frames fall on a fairly open pedestrian street, where the safe mask breaks up in crowds. That is a segmentation or tracking problem, not a planner one.
- **The overlay draws only the route.** It is a "guide line": a blue line with a white outline and a soft shadow, ending in an arrowhead at Point C, narrowing with distance.
  - Frames with no route are left plain: the STOP sign and lettering were removed by request.
  - It was chosen from 5 styles: band, edge rails, guide line, dots and glow carpet. Then the guide line was chosen from 6 variants of it.
  - Drawing takes about 5 ms per 1080p frame, down from ~60 ms for the first band design. It runs after the live run and is never timed.
- **Output:** `runs/presentation/WalkingTours_0800_1000_10fps/presentation.mp4` (1920×1080) and `summary.json`.
  - The video holds only the frames the model processed, each with its own route, written at the processing rate (~9.9 FPS), so it plays in real time.

## Point C kept close to B (December 6)
**Problem:** C moved too much from frame to frame. With the weighted score, the route-clearance sum (1/clearance added over ~30 nodes) outweighed the B term (4 × distance in frame widths), so C went wherever the route had most room. Also, C had to sit on the single furthest reachable row, so when that row changed by one grid row, C was forced to a different place.

**Change:** `NAV_C_RULE = "b_first"` and `NAV_FRONTIER_ROWS = 3` (were `"weighted"` and 1).
- Candidates are still only reachable, feasible nodes, so the padded body fits along the whole route: safety comes first, unchanged.
- Among the 3 furthest reachable rows, C is the node **closest to B** (in 8 px steps); then the lowest route-clearance cost; then the side flag.
- The first frame (no B) still uses the weighted score.

**Walk A, cached inputs, `dp`, 600 frames** (scratch script over `eval_nav_planners` inputs; jumps are between consecutive frames with a route):

| C rule | Frontier rows | Routes | C jump mean / p95 (px) | Sideways jump mean (px) | Jumps > 100 px | Dest. row mean | Smallest clearance mean / p5 (widths) | Off-label frames | Steer flips |
|---|---|---|---|---|---|---|---|---|---|
| weighted (old) | 1 | 420 | 31.1 / 120.3 | 23.8 | 32 | 319.1 | 1.66 / 0.81 | 118 | 26 |
| weighted, `NAV_B_WEIGHT` 40 | 1 | 420 | 26.9 / 112.5 | 19.0 | 26 | 319.1 | 1.65 / 0.81 | 121 | 24 |
| weighted | 3 | 420 | 25.3 / 106.1 | 16.1 | 22 | 335.1 | 1.77 / 0.81 | 64 | 20 |
| b_first | 1 | 420 | 26.2 / 112.3 | 18.7 | 26 | 319.1 | 1.64 / 0.80 | 129 | 26 |
| b_first | 2 | 420 | 20.1 / 91.2 | 13.0 | 18 | 324.9 | 1.66 / 0.80 | 123 | 21 |
| **b_first** | **3** | **420** | **16.7 / 80.7** | **9.6** | **12** | **330.7** | **1.68 / 0.80** | **100** | **20** |
| b_first | 4 | 420 | 14.6 / 75.9 | 8.2 | 11 | 336.2 | 1.71 / 0.81 | 81 | 21 |
| b_first | 5 | 420 | 13.0 / 66.0 | 7.5 | 12 | 342.7 | 1.73 / 0.81 | 71 | 19 |
| b_first | 6 | 420 | 12.2 / 59.8 | 7.1 | 14 | 349.1 | 1.73 / 0.81 | 60 | 19 |

- **Sideways jumps fall by 60%** (23.8 → 9.6 px), and jumps over 100 px from 32 to 12. Routes, clearance and safety are unchanged; no route touches unsafe ground in any variant. Navigation time is unchanged (2.6 ms).
- **Closest-to-B alone helps little** (1 row: 23.8 → 18.7 px). Most of the movement came from the furthest row changing, so the wider band matters most.
- **Cost: C sits a little nearer.** The mean destination row moves 11.6 px down (319 → 331); on flat ground that is roughly 17% nearer on average. Wider bands keep cutting jumps but give up more look-ahead, and gains flatten after 3–4 rows.
- Fewer off-label frames for wider bands is mostly because routes are shorter.
- Synthetic scenes: unchanged (`dp` passes all six).
- Not yet checked on overlays or on WalkingTours.

## Straight ahead first (December 6)
**Goal:** keep the wearer walking straight while the ground in front is safe, so they do not keep pivoting. Point B was meant to do this, but it is the last C in raw pixels and is not corrected for head turns, so it means "the same place in the image", not "the same heading".

**Change:** `NAV_C_RULE = "straight"` (was `"b_first"`):
1. **Straight first.** Straight ahead is the frame's centre column, as for `lateral_m` and the steer cue. If the padded footprint is feasible straight up that column, from the wearer to the row where the user is `NAV_STRAIGHT_CLEAR_WIDTH_PX` (45 px) wide, C is the furthest feasible node on it. The route is that straight line, so the cue says straight.
2. **Hysteresis, from B alone.** B on the centre column means the last frame went straight. Staying straight then needs clear ground only up to 45 × `NAV_STRAIGHT_KEEP_FACTOR` (1.5) = 67.5 px. No new memory: B is still the only thing carried between frames.
3. **Otherwise a detour:** the `b_first` rule above (3 frontier rows, closest to B). B keeps the detour on the same side.

All candidate nodes are feasible, as before, so the padded body fits along the whole route. The straight route is not centred between obstacles: it can pass with the minimum quarter-width margin each side.

**Distances (rough):** 45 px is row 404 and 67.5 px row 474 of 540. With dataset_flip's camera (1.58 m, assumed ~70° lens, f ≈ 700 px) that is ~8 m and ~5.3 m ahead; the bottom of the frame is already ~4 m ahead. WalkingTours has an unknown, probably wider, lens, so its distances are shorter.

**Results, cached inputs, `dp`** (jumps are between consecutive frames with a route; changes count any change of the steer word between routed frames):

| Clip | Rule | Steer says straight | Steer changes | Left↔right flips | Mean lateral at 1 m | C sideways jump mean | Smallest clearance mean / p5 | Off-label frames |
|---|---|---|---|---|---|---|---|---|
| Walk A (600) | weighted, 1 row (before Dec 6) | 21.9% | 98 | 26 | 0.37 m | 23.8 px | 1.66 / 0.81 | 118 |
| Walk A | b_first, 3 rows | 24.0% | 93 | 20 | 0.36 m | 9.6 px | 1.68 / 0.80 | 100 |
| Walk A | straight 45, no hysteresis | 78.3% | 78 | 2 | 0.13 m | 9.0 px | 1.61 / 0.81 | 79 |
| **Walk A** | **straight 45, keep 1.5** | **87.1%** | **48** | **1** | **0.08 m** | **6.5 px** | **1.69 / 0.82** | **73** |
| Walk A | straight 60, keep 1.3 | 91.4% | 33 | 0 | 0.06 m | 4.8 px | 1.75 / 0.84 | 73 |
| WalkingTours 8–10 (1,199) | weighted, 1 row | 13.5% | 88 | 21 | 0.61 m | 19.4 px | 1.16 / 0.77 | – |
| WalkingTours | b_first, 3 rows | 12.8% | 55 | 9 | 0.59 m | 6.0 px | 1.26 / 0.77 | – |
| WalkingTours | straight 45, no hysteresis | 32.0% | 71 | 6 | 0.50 m | 6.9 px | 1.26 / 0.77 | – |
| **WalkingTours** | **straight 45, keep 1.5** | **43.5%** | **49** | **5** | **0.41 m** | **5.7 px** | **1.31 / 0.78** | – |
| WalkingTours | straight 60, keep 1.3 | 77.0% | 49 | 0 | 0.17 m | 5.1 px | 1.54 / 0.78 | – |

- **Walk A: the cue says straight 87% of the time instead of 24%**, steer changes halve (93 → 48), and left/right flips go from 20 to 1. Routes (420 / 775) are unchanged in every variant, and no route touches unsafe ground.
- **Without hysteresis, WalkingTours toggles** between straight and detour in the crowded alleys: steer changes rise from 55 to 71. The hysteresis brings them back to 49.
- **WalkingTours goes straight less** (43%): crowds often block the centre column within ~8 m. 60 px / keep 1.3 (start a detour at ~6 m, stay straight while ~4.6 m is clear) goes straight 77% of the time with no flips. But it leaves less room to react, and 60 × 1.5 = 90 px would mean "stay straight while even the first grid row is clear". **45 / 1.5 was kept as the default** for its margin.
- **The 3 frontier rows still help, but only in detours:** at 45 / 1.5 with 1 row, WalkingTours has 12 flips (against 5) and 27 C jumps over 100 px (against 10).
- **Synthetic scenes:** "C follows B" (open ground, B far left) now goes straight by design. It was replaced by "detour follows B" (an obstacle straight ahead, B far left: the detour passes on the left) and "open ground: straight". `dp` passes all 7.
- Not yet checked on overlays or in a live run.

## Smooth, continuous routes (December 6, later)
**Goal:** routes that change as little as possible between frames, so the wearer only makes small, gradual corrections, without losing safety or adding much run time.

**What was wrong with the "straight" rule:**
- a hard switch between straight and detour: the cue jumped from 0 to 0.47 m in one frame, once a gap was ~5 m away;
- every frame planned from scratch, with only Point B remembered;
- a grid route with corners, and a cue read at grid nodes;
- no centring when going straight.

**Change:** `NAV_C_RULE = "smooth"`, one continuous planner with no modes (`nav_planners.py`):
1. **Memory:** the last route and the last cue are carried between frames as well as B (`navigation.carry()`, `SidewalkNavigator._nav_b`). They are reset when a frame has no route and at each session start. Time-based settings use `dt` from the frame index and `SidewalkNavigator.camera_fps`; the live simulations set it.
2. **Reference:** the last route, row by row. Above its end it continues along its last heading; with no history it is straight ahead. Its offset from straight ahead shrinks by `NAV_REF_KEEP_PER_S` (0.85 kept per second) and `NAV_REF_RETURN_PX_PER_S` (40 px/s), so routes ease back to straight. The fixed return stops the route stalling between 8 px grid columns, which happened in testing.
3. **DP node cost** (replaces the clearance-only cost):
   - **Deviation:** `NAV_DEV_WEIGHT` (2) × Huber(pixel offset from the reference). A pixel offset is a bearing difference, so it weighs the same near and far. Measuring it in user widths made far rows dominate, and the route cut corners out of gaps.
   - **Margin penalty:** `NAV_SMOOTH_CLEAR_WEIGHT` (10) at the minimum clearance, falling quadratically to 0 at `NAV_SMOOTH_CLEAR_CAP_WIDTHS` (1.25). With the 1/clearance cost, routes hugged obstacle corners at the minimum 0.75 widths.
   - **Sideways travel:** `NAV_TURN_WEIGHT` (2) per deviation unit on diagonal and sideways steps, so an S-bend costs more than one bend.
4. **C:** the lowest DP route cost on the 3 furthest reachable rows, plus the B term. The side flag counts only on a first frame.
5. **Output:**
   - The route as a smooth line (Chaikin), used only if every point is as safe as a feasible node; otherwise the grid route. The Chaikin and resample helpers moved into `navigation.py`.
   - The cue is read on that line ~1 m ahead, interpolated rather than taken at a node.
   - The cue changes by at most `NAV_MAX_LATERAL_RATE` (0.3 m/s), but is always clamped into the safe run at the look-ahead row, so a new obstacle wins over smoothness.
   - Steer word hysteresis: the cue turns at 0.15 m and returns to "straight" only below `NAV_STRAIGHT_EXIT_M` (0.10 m).

**Results, cached inputs, `dp`, state carried at the camera rate:**
- **Route change:** the route's lateral position at 4 ground rows (~4.4–11.8 m), compared between consecutive routed frames.
- **Cue step:** the change of `lateral_m` per frame.
- **Zigzags:** direction reversals per route.

| Clip | Rule | Route change mean / p95 (m) | Cue step mean / p95 (m) | Zigzags | Steer changes / flips | Says straight | Smallest clearance mean / p5 | Off-label | Nav ms mean / p95* |
|---|---|---|---|---|---|---|---|---|---|
| Walk A (2 FPS) | weighted (Dec 5) | 0.199 / 0.81 | 0.206 / 0.78 | 1.28 | 98 / 26 | 22% | 1.66 / 0.81 | 118 | 2.69 / 3.62 |
| Walk A | b_first | 0.171 / 0.63 | 0.180 / 0.69 | 1.27 | 93 / 20 | 24% | 1.68 / 0.80 | 100 | 2.65 / 3.58 |
| Walk A | straight | **0.065** / 0.41 | 0.074 / 0.58 | 1.16 | **48** / 1 | **87%** | 1.69 / 0.82 | 73 | 2.63 / 3.56 |
| **Walk A** | **smooth** | 0.090 / **0.41** | **0.059 / 0.15** | **0.52** | 67 / **1** | 74% | 1.58 / **0.88** | **62** | 2.77 / 3.73 |
| WalkingTours (10 FPS) | weighted | 0.107 / 0.46 | 0.128 / 0.67 | 0.90 | 88 / 21 | 14% | 1.16 / 0.77 | – | 2.24 / 3.02 |
| WalkingTours | b_first | 0.079 / 0.36 | 0.085 / 0.38 | 0.77 | 55 / 9 | 13% | 1.26 / 0.77 | – | 2.22 / 3.00 |
| WalkingTours | straight | 0.071 / 0.38 | 0.074 / 0.47 | 0.84 | 49 / 5 | 44% | 1.31 / 0.78 | – | 2.23 / 3.01 |
| **WalkingTours** | **smooth** | **0.055 / 0.22** | **0.036 / 0.05** | **0.51** | **35 / 4** | 26% | **1.35 / 0.82** | – | 2.35 / 3.21 |

\* Uncontrolled timings: the Mac was on battery, so `bench_env` refused the controlled run. All rows were measured in the same session and can be compared with each other. The controlled timing and the full-pipeline live replay are still to do.

- **WalkingTours is smoother on every measure.** The route moves 23% less between frames on average and 42% less at p95. The cue's p95 step falls from 0.47 to 0.05 m, steer changes from 49 to 35, and routes have 40% fewer zigzags, with more clearance.
- **Walk A:** the cue never jumps (p95 0.15 m against 0.58 m, the rate limit at 2 FPS), zigzags halve, and the 5th-percentile clearance is higher (0.88 against 0.82 widths). But the mean route change is higher than "straight" (0.090 against 0.065 m). "Straight" redraws the same centre line on 87% of frames, so its route does not move at all there. At 2 FPS, 0.5 s passes between frames, so the remembered route is staler.
- **"Says straight" is lower than "straight"** because the cue now follows the route continuously, including small offsets kept for margin. Steer changes are still far below the Dec 5 rule.
- **Safety:** routes are unchanged (420 / 775), no route touches unsafe ground, and fewer walk A routes cross unlabelled ground (62 against 73).
- **Run time:** +0.1–0.15 ms mean (2.6 → 2.8 ms on walk A).

**Synthetic scenes:** `dp` passes all 10.
- New sequences carry the state at 10 FPS:
  - **"approaching tight gap"** (5 frames): the route threads the gap with ≥ 85% of the margin cap on both sides, and the largest cue step is 0.03 m;
  - **"return to straight"** (40 frames): the offset only shrinks, and ends straight;
  - **"sudden obstacle"**: avoided in the same frame. The safety clamp overrides the rate limit; the cue jumps 0 → 0.78 m.
- **"Centred in a gap"** now requires 85% of the margin cap on both sides (or the middle of a narrower gap), because the margin penalty stops at the cap.
- **"Open ground: straight"** checks a first frame. With history, the route eases back instead of snapping.

**Tuning swept** (walk A / WalkingTours route change mean, m):
- `NAV_DEV_WEIGHT` 1/2/4 and keep 0.35/0.6/0.85: 0.096–0.116 / 0.050–0.068. Stronger memory is smoother but gives up a little clearance at p5.
- Margin cap 1.0/1.25/1.5: a lower cap is steadier, with nearly the same p5 clearance.
- Turn weight 0–4: zigzags 0.81 → 0.44, change unaffected.
- A 3-row frontier against 1: 1 row is worse on every measure.
- **Tried and dropped: smoothing the route inside its safe corridor** (a taut line between the wearer and C). It halved zigzags but raised route change (walk A 0.091 → 0.106 m) and broke "return to straight": a taut line pivots its whole length whenever C moves.

**Remaining wiggles come from the obstacles, not the planner.** On dataset_flip frames 42–44 the route weaves between two tiny confirmed boxes on plain pavement (39×10 and 30×4 px), likely paving pattern or a drain cover. Filtering such boxes in the tracker would remove these.

**Overlays:** `runs/presentation/dataset_flip/frames_0001_0100/dp_smooth/`, `.../dp_weighted_vs_smooth/`, and the same under `runs/presentation/WalkingTours/0800_1000_10fps/`.

## No-route marker, speed and algorithm review (December 6, latest)

### Red sidestep marker (overlay only)
On frames with no route (`no_path` / `no_destination`), the overlays now draw a **red** guide line instead of nothing. It runs sideways along the bottom of the frame, then leads into the closest safe space (`nav_planners.recovery_marker`). It is computed after the timed run and never changes the planner, its state or its cue.

| Kind | What it shows | Walk A frames | WalkingTours 8–10 frames |
|---|---|---|---|
| sidestep | Step sideways, then a real dp route into safe space | 49 | 243 |
| island | Safe space exists but cannot be reached: up to the nearest feasible node | 62 | 19 |
| narrow | Nothing wide enough for the padded body: up to where the body itself fits | 45 | 25 |
| none | Nothing safe in view | 24 | 137 |

- **Cost:** 1.9 ms mean, 4 ms p95, off the clock.
- **Tests:** new synthetic scenes "marker: sidestep / island / narrow / nothing safe" all pass. Overlays regenerated (`render_c_rule_overlay.py --flip 1 100 --walkingtours`) and checked by eye.

### Speed of the navigation logic (plugged in, fixed bench settings)
**Navigation alone** (`eval_nav_planners.py`, now also on the WalkingTours cache with `--source … --start 8:00 --end 10:00`):

| | Mean | p95 | Max |
|---|---|---|---|
| Walk A, dp + smooth | **2.80 ms** | 3.76 ms | 7.3 ms |
| Walk A, A\* (old) | 7.47 ms | 18.07 ms | 35.0 ms |
| WalkingTours, dp + smooth | **2.33 ms** | 3.17 ms | 7.3 ms |

**Stage times** (new `nav_stages_ms` output, walk A / WalkingTours, mean in ms):

| Grid | Search | Choose C | Route | Output (checks, smoothing, cue) |
|---|---|---|---|---|
| 1.29 / 1.28 | 1.06 / 0.65 | 0.01 / 0.01 | 0.004 / 0.003 | 0.44 / 0.38 |

Building the grid (clearance, feasibility, costs) and the dp sweep are almost all of it.

**Rules compared under the same settings:**

| | Nav ms mean | Route change mean / p95 (m) | Cue step p95 (m) | Zigzags | Steer changes / flips | Clearance p5 |
|---|---|---|---|---|---|---|
| Walk A, weighted | 2.63 | 0.199 / 0.81 | 0.78 | 1.28 | 98 / 26 | 0.81 |
| Walk A, straight | 2.63 | 0.065 / 0.41 | 0.58 | 1.16 | 48 / 1 | 0.82 |
| Walk A, **smooth** | 2.74 | 0.090 / 0.41 | **0.15** | **0.52** | 67 / 1 | **0.88** |
| WalkingTours, weighted | 2.25 | 0.107 / 0.46 | 0.67 | 0.90 | 88 / 21 | 0.77 |
| WalkingTours, straight | 2.23 | 0.071 / 0.38 | 0.47 | 0.84 | 49 / 5 | 0.78 |
| WalkingTours, **smooth** | 2.33 | **0.055 / 0.22** | **0.05** | **0.51** | **35 / 4** | **0.82** |

**Full pipeline** (`simulate_sidewalk.py`):

| | Latency mean | p95 | Over 100 ms | Processed (dropped) | Navigation stage mean / p95 |
|---|---|---|---|---|---|
| Walk A live | 86.2 ms (Dec 5: 84.4) | 118.0 ms | 16.2% | 600 (0) | 3.00 / 4.09 ms |
| Walk A back to back | 72.7 ms (Dec 5: 72.4) | 98.1 ms | 4.0% | 600 | 2.97 / 3.99 ms |
| WalkingTours 8:00–10:00 live (60 FPS video) | 74.0 ms | 105.4 ms | 6.9% | 1619 of 7094 camera frames (13.5 Hz) | 2.49 / 3.50 ms |

- IoU on walk A is unchanged at 0.819, and the route statuses are unchanged (420 / 0 / 111 / 69).
- No route crosses unsafe ground.
- The live walk A mean is 1.8 ms above Dec 5, within run-to-run variation.
- The navigation stage is about 3.5% of the frame time.

### Smooth path algorithm review
See `Smooth Path Algorithms Review.md`:
- **The review:** 13 methods compared against our requirements.
- **Main finding:** the current two-step design (dp picks the corridor, then smoothing and a pure-pursuit-style cue) matches the literature's recommended structure for this problem.
- **Prototype:** the best-fitting alternative, an Apollo-style corridor QP (`NAV_SMOOTHER = "qp"`), cut zigzags by 30–40%. But it lost clearance (p5 0.88 → 0.81–0.83), made the WalkingTours cue jumpier and added 1.3–1.9 ms. **Not adopted**; Chaikin stays the default.

## Limits of these tests
- One labelled walk (walk A) on one machine (M5).
- The synthetic scenes check behaviour, not tuning. The cost weights (`NAV_CLEAR_WEIGHT` 1, `NAV_B_WEIGHT` 4, `NAV_SIDE_WEIGHT` 1, `NAV_CLEAR_CAP_WIDTHS` 4) were set by hand and not swept.
- Busy-wait keeps the CPU at speed but not the GPU, so the live replay may still be slightly pessimistic.

## Files
- **Planner:** `AI Glasses Model/nav_planners.py`
  - dispatch: `navigation.navigate(..., prev_dest, planner)`;
  - settings: `NAV_PLANNER`, `NAV_C_MIN_WIDTH_PX`, `NAV_CLEAR_CAP_WIDTHS`, `NAV_CLEAR_WEIGHT`, `NAV_B_WEIGHT`, `NAV_SIDE_WEIGHT`, `NAV_FRONTIER_ROWS`, `NAV_C_RULE`, `NAV_STRAIGHT_CLEAR_WIDTH_PX`, `NAV_STRAIGHT_KEEP_FACTOR`, `NAV_DEV_*`, `NAV_REF_*`, `NAV_SMOOTH_CLEAR_*`, `NAV_TURN_WEIGHT`, `NAV_MAX_LATERAL_RATE`, `NAV_STRAIGHT_EXIT_M`, `NAV_CAMERA_FPS`, `NAV_BEAM_K` in `model_config.py`.
- **Point B:** `SidewalkNavigator._nav_b` and `reset_navigation()` (`sidewalk_system.py`), reset by `live_replay` at each session start.
- **Fixed machine settings:** `Evaluation and Overlays/bench_env.py`
  - applied by `live_replay.run_live`, `simulate_sidewalk.py`, `eval_frame_cost.py`, `eval_nav_planners.py` and the `--live` overlay scripts;
  - flags `--idle busy|sleep` and `--allow-unplugged`.
- **Demo video:** `Evaluation and Overlays/presentation_overlay.py`. It shares `simulate_sidewalk.add_model_args` and `build_navigator` with the live simulation.
- **Tests:** `Evaluation and Overlays/eval_nav_planners.py` (`--synthetic`, `--cache`, `--feasibility`, `--render`).
  - Outputs: `runs/nav_planners/` (`summary.json`, `per_frame.csv`, `synthetic.json`, `feasibility.json`, `overlays/`, `inputs.npz`).
- **Full-pipeline runs:** `runs/nav_fixed_live_{astar,dp}/`, `runs/nav_fixed_b2b_{astar,dp}/` and `runs/nav_fixed_live_astar_repeat/`.
- **Reproduce:**
  - `python3 "Evaluation and Overlays/eval_nav_planners.py" --cache`
  - `python3 "Evaluation and Overlays/eval_nav_planners.py" --planners astar dp jps greedy beam medial`
  - `python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --nav-planner dp --out runs/nav_fixed_live_dp` (add `--back-to-back` for the compute-bound run)
