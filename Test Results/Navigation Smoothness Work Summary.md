# Navigation Smoothness Work: Summary
**Date:** December 6, 2026

**Goal:** guidance a walking user can follow with small, gradual corrections. The route should be stable from frame to frame, go straight while that is safe, keep a margin from obstacles, and never cost safety or noticeable run time.

This page gives the tests, results and lessons in brief. The detailed write-ups:
- `Navigation Planner Test Summary.md`: sections from "Point C kept close to B" onward.
- `Head Turn Tracking Study Summary.md`.
- `Smooth Path Algorithms Review.md`.

## Where we ended up
| Setting | Before (Dec 5) | Now |
|---|---|---|
| How Point C is chosen (`NAV_C_RULE`) | `weighted`: one summed score, furthest row only | **`smooth`**: one continuous planner that remembers the last route |
| Rows C may sit on (`NAV_FRONTIER_ROWS`) | 1 | **3** |
| Route smoothing (`NAV_SMOOTHER`) | none (grid corners) | **`chaikin`**, used only if the smooth line is as safe as the grid route |
| Cue | read at a grid node, no limits | read on the smooth line ~1 m ahead, rate-limited to 0.3 m/s, always clamped to safe ground, hysteresis on the steer word |
| No-route overlay | nothing drawn | **red sidestep marker** (overlay only) |
| Head-turn compensation | none | still none: needs your approval; a gyro is recommended |

## What we tested, in order

### 1. Keep C close to Point B (`b_first`)
**Problem:** C jumped around because route clearance outweighed the pull toward B, and because C had to sit on the single furthest row.

**Result** (walk A): sideways jumps of C fell 60% (23.8 → 9.6 px), and jumps over 100 px went from 32 to 12. Safety was unchanged.

**Learned:**
- Most of the movement came from the furthest row changing. Letting C sit on any of the 3 furthest rows mattered more than the closest-to-B rule itself.
- The cost is a slightly nearer C (~17%).

### 2. Walk straight while it is safe (`straight`)
**Problem:** B is in image pixels, so it means "the same place in the image", not "the same heading". It did not stop the user pivoting.

**Result** (walk A): the cue said straight 87% of the time (was 22–24%). Steer changes halved and left/right flips went 20 → 1.

**Learned:**
- Without hysteresis it toggled between straight and detour in crowds.
- Its hard switch between modes made the cue jump ~0.5 m in one frame.
- It does not centre between obstacles.

### 3. Smooth, continuous routes (`smooth`, adopted)
**Change:** carry the last route and cue between frames. Each new route costs:
- deviation from the last route (measured as a bearing);
- a margin penalty near obstacles;
- sideways travel.

The route is then smoothed, and the cue is rate-limited, clamped to safe ground and given hysteresis.

**Result:** smoother on nearly every measure. Full numbers are in the table under "Final comparison".

**Learned:**
- **Measure deviation in pixels (bearing), not user widths.** Widths made far rows dominate, and routes cut corners out of gaps.
- **A quadratic margin penalty** stops routes hugging obstacles. The old 1/clearance cost did not.
- **A fixed return-to-straight speed** is needed, or the remembered route stalls between grid columns.
- **A taut line between the wearer and C is the wrong smoother.** The whole line pivots whenever C moves, so route change rose.
- **Remaining wiggles come from tiny tracker boxes** on plain pavement (dataset_flip frames 42–44), not from the planner.

### 4. Can the camera track head turns? (study only, nothing integrated)
**Method:** phase correlation on the strip above the horizon, checked against the HoloLens head pose.

**Result:** exact on synthetic shifts (0.1 px max error), but weak on real head motion: correlation 0.3–0.7, with errors as large as the turns themselves. Large turns were the worst.

**Learned:**
- The only clip with poses is an indoor office (blank walls, near desks, motion blur), so this is not a verdict on outdoor use.
- Use the glasses' gyroscope.
- To test the image method fairly, use outdoor data with poses (Aria Gen 2 pilot data).

### 5. Red sidestep marker for frames with no route
**What it is:** when there is no safe route, the overlay now shows a red line along the bottom of the frame (step sideways), then into the closest safe space.

**Three kinds:**
- **sidestep:** a real route after the step;
- **island:** safe space that cannot be reached;
- **narrow:** nothing wide enough for the padded body.

**Result:**
- Walk A: 49 / 62 / 45 frames by kind, 24 with nothing safe.
- WalkingTours: 243 / 19 / 25 by kind, 137 with nothing safe.
- 1.9 ms per frame, computed after the timed run, so it changes nothing in the planner or the timings.
- Four new synthetic scenes pass.

### 6. Speed and performance (plugged in, fixed bench settings)
**Navigation step alone:**

| | Mean | p95 | Max |
|---|---|---|---|
| Walk A | 2.8 ms | 3.8 ms | 7.3 ms |
| WalkingTours | 2.3 ms | 3.2 ms | 7.3 ms |
| Old A\* planner (walk A) | 7.5 ms | 18 ms | 35 ms |

- Grid building is ~1.3 ms and the search 0.7–1.1 ms. Choosing C and tracing the route are negligible.

**Full pipeline:**

| | Mean | p95 | Frames over 100 ms |
|---|---|---|---|
| Walk A live | 86.2 ms (Dec 5: 84.4) | 118 ms | 16.2% |
| Walk A back to back | 72.7 ms (Dec 5: 72.4) | 98 ms | 4.0% |
| WalkingTours live | 74.0 ms | 105 ms | 6.9% |

- IoU on walk A is unchanged (0.819), there are no dropped frames on walk A, and no route touches unsafe ground.
- Navigation is ~3.5% of the frame time.

### 7. Published smooth-path algorithms, and one prototype
**Reviewed:** 13 methods against our requirements:
- grid search: A\*, Theta\*, Hybrid A\*, D\* Lite;
- path optimisers: elastic bands / TEB, CHOMP / STOMP, Apollo's corridor QP, Bézier / B-spline;
- samplers and reactive methods: Frenet sampling, DWA, MPPI, VFH+, pure pursuit;
- wearable assistive systems.

**Learned:**
- Our two-step design (a dynamic-programming search picks which side of each obstacle to pass, then smoothing and a pure-pursuit-style cue) is the standard structure for this problem. The closest published system, RGB-D glasses for jogging (ICRA 2024), also uses a DP search for the path.
- The others do not fit:
  - car planners assume a turning radius and a lane;
  - DWA and MPPI need a motion model and odometry we do not have;
  - heavy optimisers are too slow on the CPU;
  - incremental replanners assume a fixed map, while ours moves with the head.

**Prototype:** Apollo's corridor QP in place of Chaikin smoothing (`NAV_SMOOTHER = "qp"`).
- **Better:** 30–40% fewer wiggles.
- **Worse:**
  - clearance p5 0.88 → 0.81–0.83;
  - a jumpier cue on WalkingTours (p95 0.05 → 0.07–0.12 m);
  - +1.3–1.9 ms;
  - the stiffest weights broke centring.
- **Not adopted.** It stays as an option, off by default.

## Final comparison (dp planner, cached inputs, controlled timing)
| | Rule | Cue step p95 | Route change mean / p95 | Zigzags per route | Steer changes / flips | Clearance p5 | Nav ms |
|---|---|---|---|---|---|---|---|
| Walk A | weighted (Dec 5) | 0.78 m | 0.199 / 0.81 m | 1.28 | 98 / 26 | 0.81 | 2.63 |
| Walk A | straight | 0.58 m | **0.065** / 0.41 m | 1.16 | **48** / 1 | 0.82 | 2.63 |
| Walk A | **smooth (adopted)** | **0.15 m** | 0.090 / 0.41 m | 0.52 | 67 / 1 | **0.88** | 2.74 |
| Walk A | smooth + QP | 0.15 m | 0.086 / 0.40 m | **0.31** | 54 / 1 | 0.83 | 4.67 |
| WalkingTours | weighted (Dec 5) | 0.67 m | 0.107 / 0.46 m | 0.90 | 88 / 21 | 0.77 | 2.25 |
| WalkingTours | straight | 0.47 m | 0.071 / 0.38 m | 0.84 | 49 / 5 | 0.78 | 2.23 |
| WalkingTours | **smooth (adopted)** | **0.05 m** | **0.055 / 0.22 m** | 0.51 | 35 / **4** | **0.82** | 2.33 |
| WalkingTours | smooth + QP | 0.12 m | 0.063 / 0.25 m | **0.36** | **29** / 6 | 0.80 | 3.73 |

The smooth + QP rows use the weights (0.3, 100, 30).

**Smooth is the best overall:**
- the steadiest cue;
- the widest clearance;
- the least route change on WalkingTours;
- about 0.1 ms over the cheapest rule.

The other rules each win on a single measure only. "Straight" redraws the same centre line, so it moves less on walk A, but its cue jumps four times as far.

## Open items
- **Head turns:** a gyro, if you approve. That would shift the remembered route by f·tan(Δyaw).
- **Tiny tracker boxes** on plain pavement cause the remaining wiggles. They could be filtered in the tracker.
- **The QP prototype** could compete if the margin were added to its cost and its set-up vectorised.
- **Walk A at 2 FPS** leaves 0.5 s between frames, so the remembered route is staler than on a 10 FPS camera.

## Overlays and files
- **Overlays** (current planner with red markers):
  - `runs/presentation/dataset_flip/frames_0001_0100/dp_smooth/overlay.mp4`
  - `runs/presentation/WalkingTours/0800_1000_10fps/dp_smooth/overlay.mp4`
  - plus `dp_weighted_vs_smooth/` side-by-sides for each.
- **Code:**
  - `AI Glasses Model/nav_planners.py`: the smooth rule, `recovery_marker`, `qp_route`, `nav_stages_ms`.
  - `AI Glasses Model/model_config.py`: the `NAV_*` settings.
  - `AI Glasses Model/navigation.py`: `carry`, `chaikin`, `resample`.
- **Evaluation:**
  - `Evaluation and Overlays/eval_nav_planners.py`: synthetic scenes, metrics, `--source` caches.
  - `render_c_rule_overlay.py`, `presentation_overlay.py`, `eval_head_yaw.py`.
- **Timing runs:** `runs/nav_speed_dec6/` (walk A live and back to back, WalkingTours live).
