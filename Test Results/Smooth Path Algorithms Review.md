# Smooth Path Algorithms Review
December 6, 2026. How established smooth path-planning methods compare with our navigation planner (`nav_planners.py`, rule `NAV_C_RULE = "smooth"`), and how the most promising one did when prototyped.

## 1. What our planner must do
Taken from the code, the earlier test summaries and the requests that shaped the planner.

| # | Requirement | Where it comes from |
|---|---|---|
| R1 | **Plan from one binary safe mask in image space** (focus area minus confirmed obstacle boxes), with perspective: the user's width per row comes from camera height (1.58 m) and body width (0.508 m). No depth, no map, no odometry. | Pipeline design |
| R2 | **Hard safety:** every route node must fit the padded body (clearance ≥ 0.75 user widths). A route never goes through a confirmed obstacle. | Navigation summary, "sudden obstacle" test |
| R3 | **Keep a margin** from obstacles when there is room, and pass through the middle of a gap between two obstacles. | "Does this new logic allow slight steering… through the middle of two obstacles" |
| R4 | **Walk straight while it is safe.** The user should not pivot when the ground ahead is clear. | "prioritize walking straight as long as it is safe" |
| R5 | **Frame-to-frame continuity:** the route and the cue change as little as possible between frames. The only memory allowed is the previous route and cue. | "as smooth and continuous as possible so that a user can minimally adjust" (Dec 6) |
| R6 | **Consistent passing side.** Do not flip between left and right of an obstacle. | Steer-flip metric |
| R7 | **A few milliseconds on the CPU, in numpy.** The whole frame must stay under 100 ms. | Latency target |
| R8 | **Handle no-path frames gracefully.** The overlay shows a red sidestep marker (overlay only). | Dec 6 request |
| R9 | **No head-turn compensation** without the user's approval. A gyro is the recommended source. | Head Turn Tracking Study |

## 2. Methods reviewed

| Method | Idea | Fit to our requirements | Cost per frame (our grid, ~35×120 nodes) |
|---|---|---|---|
| **A\*** (what we started with) | Best-first search on the grid | R1, R2 yes. Jagged 8-neighbour routes and an unstable goal choice break R5. Measured 7.5 ms mean, 35 ms max. | Medium, irregular |
| **Our row-by-row DP + smooth rule** (current) | Every row's cost in one sweep (the route always moves up the image), with costs for deviation from the last route, margin and turning; Chaikin smoothing with a safety check; rate-limited cue | All of R1–R8 by design. Measured 2.3–2.8 ms. | Low, fixed |
| **Theta\* / Lazy Theta\*** ([Nash et al.](https://arxiv.org/pdf/1401.3843), [overview](https://en.wikipedia.org/wiki/Any-angle_path_planning)) | A\* that skips nodes when line of sight allows (any-angle) | Shorter, straighter lines (helps R4). But a shortest path hugs corners (breaks R3), and it has no notion of the last route (R5). | ~A\* plus line-of-sight checks |
| **Hybrid A\*, state lattices** ([survey](https://arxiv.org/pdf/2507.15469)) | Search over motion primitives with heading | Built for vehicles with a turning radius. A walking person can step sideways, so the constraints are wrong. Too slow in numpy. | High |
| **D\* Lite** ([Koenig and Likhachev](https://www.wikipedia.org/wiki/D*)) | Incremental replanning when the map changes | Assumes a fixed world frame. Ours moves with the head every frame, so nearly everything "changes" and the reuse is lost. | Medium |
| **Elastic band / Timed Elastic Band** ([Rösmann](https://rst.etit.tu-dortmund.de/en/research/robotics/online-trajectory-optimization-based-on-timed-elastic-ban/), [ROS](https://wiki.ros.org/teb_local_planner)) | Deform the previous path under smoothness and obstacle forces | Strong match for R3 and R5: it literally carries the last path. But it is a local optimiser that gets stuck on the wrong side of obstacles ("homotopy" problem) and needs a solver (g2o). | Medium–high |
| **CHOMP / STOMP** ([comparison note](https://rst.etit.tu-dortmund.de/storages/rst-etit/r/Global/Paper/Roesmann/2013_Roesmann_ECMR.PDF)) | Gradient (CHOMP) or sampled (STOMP) trajectory optimisation | Same strengths and weaknesses as elastic bands, slower; aimed at robot arms. | High |
| **Piecewise-jerk path QP in a safe corridor** ([Apollo, Zhang et al.](https://arxiv.org/pdf/2112.02132), [Apollo spline QP](https://apolloauto.readthedocs.io/en/latest/specs/qp_spline_path_optimizer/), [DL-IAPS/PJSO](https://arxiv.org/pdf/2009.11135.pdf)) | A search picks the corridor (which side of each obstacle); a small QP then optimises one lateral offset per station for smoothness, inside the corridor bounds | The best structural match: our DP already picks the corridor, and our rows are the "stations". Smoothness becomes optimal rather than heuristic (Chaikin), and the hard bounds keep R2. | Low (~35 variables) |
| **B-spline / Bézier in safe corridors** ([piece-wise Bézier with margins](https://arxiv.org/pdf/2510.24972), [polytope toolbox](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10099157/)) | Fit a curve whose control points stay inside safe polygons | Similar to the corridor QP, with more set-up. Corner cutting is a known risk, which is why ours checks safety after smoothing. | Low–medium |
| **Frenet-frame sampling** ([Werling et al. 2010](https://researchr.org/publication/WerlingZKT10/bibtex), [MathWorks example](https://ch.mathworks.com/help/nav/ug/optimal-trajectory-generation-for-urban-driving.html)) | Sample quintic lateral profiles, pick the cheapest safe one | Good continuity (it starts from the current state), but it needs a reference lane, which a sidewalk mask does not give, and it samples rather than searches. | Medium |
| **Dynamic Window Approach / MPPI** ([DWA benchmark](https://arxiv.org/pdf/2211.01812), [MPPI](https://arxiv.org/pdf/2503.20134)) | Sample velocity commands (DWA) or noisy control sequences (MPPI) through a robot model | Need a motion model and odometry we do not have. MPPI needs a GPU to be fast, and both get stuck in local minima. | Medium–high |
| **VFH / VFH+** ([VFH+ paper](https://www2.cs.sfu.ca/~vaughan/teaching/415/papers/VFH+.pdf), [overview](https://en.wikipedia.org/wiki/Vector_Field_Histogram)) | A polar histogram of free directions; pick the valley nearest the target and the previous heading | Built for a blind travel aid (NavBelt, GuideCane). Its "keep the previous heading" cost is the same idea as our reference path. It gives a heading, not a route, so on its own it misses R3's route-level margin and the route overlay. | Very low |
| **Pure pursuit / Stanley** | Turn a route into a steering command via a look-ahead point | Our cue already does this: the look-ahead point, then the rate limit and hysteresis. | Very low |

**Assistive-navigation systems** pair segmentation with a simple planner and turn it into audio cues:
- [Yang et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5982125): segmentation plus depth, field-tested with blind users.
- [Lin et al. 2019](https://openaccess.thecvf.com/content_ICCVW_2019/papers/ACVR/Lin_Deep_Learning_Based_Wearable_Assistive_System_for_Visually_Impaired_People_ICCVW_2019_paper.pdf): A\* with IMU heading.
- [Liu et al., ICRA 2024](https://arxiv.org/abs/2408.00332): RGB-D glasses for jogging, with dynamic programming for the path and a QP for speed.

The last is the closest published system to ours: DP for the path, then turned into voice commands. None of them made cue stability their main topic, and head motion is noted as an open problem ([1904.13037](https://arxiv.org/pdf/1904.13037)).

## 3. Conclusions from the review
- **Our design already matches the usual two-stage structure.** A search step picks the corridor (row-by-row DP, the same as in the jogging system), then a smoothing step and a pure-pursuit-style cue. The literature does not suggest replacing the DP: on a mask that moves with the head every frame, incremental and local optimisers lose their advantages.
- **Two parts of the literature suggest improvements we can test cheaply:**
  1. **A corridor QP in place of Chaikin smoothing.** Apollo's piecewise-jerk optimiser fits our rows directly and makes the smoothing optimal inside hard safety bounds. Prototyped below.
  2. **VFH+'s cost on heading change.** We already have this as the reference path and turn penalty, so it was not prototyped separately.
- **Not suitable:**
  - Vehicle methods: Hybrid A\*, lattices, Frenet sampling.
  - Model-based samplers: DWA, MPPI.
  - Heavy optimisers: CHOMP, STOMP, TEB.
  - Their reasons are the missing motion model and odometry, and the CPU budget.

## 4. Prototype: corridor QP (`NAV_SMOOTHER = "qp"`)
`nav_planners.qp_route`:
- **Variables:** one x per grid row of the dp route (up to ~35 values).
- **Cost:** (x − dp route)² + `NAV_QP_REF_WEIGHT`·(x − last frame's route)² + `NAV_QP_BEND_WEIGHT`·(2nd difference)² + `NAV_QP_JERK_WEIGHT`·(3rd difference)².
- **Bounds:** x stays inside the run of feasible nodes the dp route uses on each row. This keeps the passing side and the hard safety (R2, R6).
- **Fixed point:** the wearer's own row.
- **Solver:** a small active-set loop on a dense system.
- **Fallback:** Chaikin when the line between rows would cut too close.

It was tested with the same harness as "smooth" (controlled timing, plugged in) and all the synthetic scenes.

| dp + smooth rule | Nav ms mean / p95 | Route change mean / p95 (m) | Cue step p95 | Zigzags per route | Steer changes / flips | Clearance p5 | Synthetic |
|---|---|---|---|---|---|---|---|
| Walk A, Chaikin (current) | **2.79 / 3.74** | 0.090 / 0.41 | 0.15 | 0.52 | 67 / 1 | **0.88** | all pass |
| Walk A, QP (0.3, 30, 10) | 4.61 / 8.82 | 0.085 / 0.39 | 0.15 | 0.38 | 54 / 1 | 0.83 | all pass |
| Walk A, QP (0.3, 100, 30) | 4.67 / 8.89 | 0.086 / 0.40 | 0.15 | **0.31** | 54 / 1 | 0.83 | all pass |
| Walk A, QP (1.0, 100, 30) | 4.73 / 8.88 | **0.084** / 0.40 | 0.15 | 0.34 | 49 / 1 | 0.81 | all pass |
| Walk A, QP (0.3, 300, 100) | 4.79 / 8.98 | 0.089 / 0.41 | 0.15 | 0.30 | **48** / 2 | 0.81 | "centred in a gap" fails |
| WalkingTours, Chaikin (current) | **2.32 / 3.15** | **0.055 / 0.22** | **0.05** | 0.51 | 35 / **4** | **0.82** | – |
| WalkingTours, QP (0.3, 30, 10) | 3.62 / 7.35 | 0.061 / 0.23 | 0.11 | 0.42 | 32 / 6 | 0.80 | – |
| WalkingTours, QP (0.3, 100, 30) | 3.73 / 7.42 | 0.063 / 0.25 | 0.12 | **0.36** | **29** / 6 | 0.80 | – |
| WalkingTours, QP (1.0, 100, 30) | 3.80 / 7.51 | 0.063 / 0.24 | 0.07 | 0.39 | 32 / 5 | 0.80 | – |

The weights in brackets are (ref, bend, jerk).

**Where the QP is better:**
- Fewer wiggles inside each route: 30–40% fewer zigzags.
- Somewhat fewer steer-word changes.

**Where it is worse:**
- **Clearance:** the 5th percentile drops by 0.02–0.07 user widths. A route bent for smoothness cuts toward the edge of its corridor, giving up the margin the dp chose (R3).
- **Cue on WalkingTours:** it is jumpier (p95 step 0.05 → 0.07–0.12 m), and left/right flips go 4 → 5–6. The cue is read on the route, so moving the route between frames moves the cue (R5).
- **Time:** +1.3–1.9 ms mean, and the p95 doubles to 7–9 ms, mostly from the Python per-row set-up. That could be vectorised, but the quality results do not justify it.
- **Centring:** the stiffest weights break "centred in a gap".

**Decision:** not adopted. Chaikin smoothing stays the default (`NAV_SMOOTHER = "chaikin"`), and the QP stays as an option for later work. Two changes could make it competitive: adding the margin to the QP cost (a pull toward each run's centre where it is narrow), and vectorising the set-up.

**Overall:** our current planner already does what the literature recommends for this problem, and the one tested alternative trades safety margin and cue steadiness for in-route smoothness. Smoothness gains from here are more likely to come from upstream (steadier obstacle boxes; see the dataset_flip frame 42–44 wiggles caused by tiny tracker boxes) and from a gyro for head turns (pending your approval) than from a different path algorithm.
