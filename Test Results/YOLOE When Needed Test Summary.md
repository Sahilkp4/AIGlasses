# YOLOE Only When Needed: Test Summary (Dec 5)

**Outcome:** the horizon crop is adopted as the default (`YOLOE_CROP_TOP = 264 / 540`). YOLOE still runs on every
frame, on the rows below the horizon only. Live on walk A: 123 / 163 → 118 / 152 ms (mean / p95), routes 69.3 → 68.8%,
IoU 0.820 → 0.819. The gates (YOLOE only on some frames) were tested and not adopted: they stay available, with default
off. This file records every test in this round, including the first route-based gate (detailed in
`YOLOE Navigation Gate Test Summary.md`).

## Goal
YOLOE (`yoloe_expand.py`) is there to:
1. **Label more sidewalk** when SegFormer's output is too thin to give the wearer a forward path.
2. **Fill the gaps SegFormer misses**, so paths are better.

**What counts:**
- The wearer always has a path forward.
- The path has enough walkable room to plan around obstacles.
- The path does not keep changing the wearer's direction.
- Calling some sidewalk an obstacle is an acceptable trade-off.
- YOLOE should not run when SegFormer's own label is already sufficient, so frames are as fast as possible.

**Test data:** dataset_flip walk A, frames 1–600, at the user's request. The Aria and HoloLens walks, where SegFormer
fails most, were not used.

**Decision rule:** the user asked to see the trade-offs. No pass rule was set in advance. After seeing them, the user
chose the horizon crop.

## How paths are scored (new: `path` section of `summary.json`)
Paths are scored on the camera frames the wearer sees, so a live run counts lag and dropped frames.

| Metric | Meaning |
|---|---|
| `route_pct` | Frames with a route |
| `reach_r2_pct` | Frames whose route ends in grid row R2 (goes forward, not just one step) |
| `no_route_runs` | Stretches without a route: count, longest, and frames in stretches of 3+ ("always a path") |
| `steer_changes_per_min` | Changes of the steer word (left / straight / right) |
| `lateral_jump_m` | Mean / p95 of the change in the route's sideways offset between routes ("not constantly changing direction") |
| `corridor_walkable` | Walkable share of the wearer's forward corridor in R1 / R2 ("room to plan around obstacles") |

Pixel IoU, precision and recall are still reported, but they come second.

**Note:** frames 349–437 (44.5 s) have no route in every configuration, with or without YOLOE. The wearer is crossing a
road at a crosswalk, with no sidewalk in view. This stretch is the "longest no-route run" in every row below.

## The system grid
Frame 960 x 540, from `TRACK_REGION_FRACS` (0.35 / 0.18 / 0.09 / 0.38, bottom up):

| Row | Image rows | Used by navigation |
|---|---|---|
| R1 (near) | 351–540 | Yes: close destinations |
| R2 | 254–351 | Yes: forward destinations (rows 275 and below) |
| R3 | 205–254 | No (tracking only) |
| R4 (far) | 0–205 | No (tracking only) |

- **Columns:** 0–240, 240–720, 720–960.
- **Horizon:** row 264. A* plans 34 rows, from row 539 up to row 275.

## Designs tested
**The sufficiency trigger** (`--yoloe-gate retry --yoloe-gate-rule sufficient`):
- First the frame runs without YOLOE.
- YOLOE reruns the frame, with the tracker rolled back, if SegFormer's route:
  - is missing (`no_path` / `no_destination`);
  - does not reach R2 (`not_r2`);
  - has too little room: R1 or R2 corridor coverage under `--yoloe-gate-min-room` (`low_room`);
  - or jumps sideways more than `--yoloe-gate-jump-m` from the last route shown (`lateral_jump`).
- `unsafe` is not a trigger: on walk A it only ever comes from the wearer's start footprint.

**Hold** (`--yoloe-gate-hold N`): after a trigger, YOLOE runs directly on the next N frames, without the first pass.

**Horizon crop** (`--yoloe-crop-top 0.4889`):
- YOLOE sees only rows 264–540, below the horizon. Navigation never plans above row 275.
- **Rows cut from YOLOE:**
  - all of R4 and R3;
  - the top 10 of R2's 97 rows (254–263), which navigation never uses.
- **Kept:** all of R1, and all three columns.
- SegFormer's sidewalk above the horizon is kept. Only YOLOE's additions there are lost, so far-field tracking relies
  on SegFormer alone.
- **How it runs:**
  - the prompt box is clipped to the crop (no box if it lies wholly above, which then counts as an unprompted frame);
  - masks are pasted back in place.
- **Input size:** ultralytics' minimal letterbox makes the network input about half the size.

**The first route-based gate** (`--yoloe-gate retry | previous`, rule `route`; the earlier test of the same day):
- YOLOE runs when SegFormer's route has `no_path`, `no_destination`, `unsafe`, or a destination in R1.
- **retry:** the same frame is rerun with YOLOE.
- **previous:** YOLOE runs on the next frame.

## First test: route-based gate (judged on pixels and route counts)
Walk A, live at 2 FPS and back to back (details in `YOLOE Navigation Gate Test Summary.md`):

| | YOLOE every frame | Retry gate | Previous gate | No YOLOE |
|---|---|---|---|---|
| YOLOE ran on | 100% | 60.7% | 56.8% | 0% |
| Live mean / p95 ms | 123.1 / 161.1 | 111.8 / 165.5 | 102.6 / 152.8 | – |
| Live frames over 100 ms | 90.3% | 57.3% | 48.8% | – |
| Back to back mean / p95 ms | 85.1 / 118.6 | 74.2 / 118.7 | 67.9 / 111.5 | 43.7 / 56.4 |
| IoU / precision / recall | 0.820 / 0.962 / 0.848 | 0.788 / 0.967 / 0.810 | 0.783 / 0.967 / 0.805 | 0.744 / 0.976 / 0.757 |
| Routes ok / unsafe / no_path / no_destination | 372 / 44 / 88 / 96 | 362 / 45 / 98 / 95 | 354 / 37 / 114 / 95 | 334 / 15 / 136 / 115 |

- **Not adopted.** Every skipped frame lost about 0.05 IoU, and routes were lost.
- **`unsafe` is a poor trigger.** Every `unsafe` route on walk A is unsafe only because of the wearer's start
  footprint, so YOLOE cannot fix it.
- **This led to the second round below:** judging designs on paths, and a trigger based on whether SegFormer's own
  label is sufficient.

## Results, live at 2 FPS (the finalists)
Walk A, Apple M5, MPS. All runs: 600 of 600 frames processed, 0 dropped, so path quality equals the back-to-back runs.

| Design | YOLOE ran | Mean / p95 ms | Frames > 100 ms | Route % | Reach R2 % | No-route runs | Frames in 3+ runs | Steer chg/min | Lateral jump mean / p95 m | Room R1 / R2 | IoU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLOE every frame (previous default) | 100% | 123.1 / 162.9 | 90.0% | **69.3** | **55.0** | 28 | **159** | 21.8 | 0.179 / 0.662 | 0.724 / **0.496** | **0.820** |
| No YOLOE | 0% | **72.2 / 92.5** | **2.5%** | 58.2 | 40.8 | 43 | 215 | 20.6 | 0.203 / 0.876 | 0.660 / 0.421 | 0.744 |
| Sufficient, room 0.5, hold 2 | 71.5% | 112.3 / 159.5 | 64.7% | 68.5 | 53.5 | 30 | 159 | 23.6 | 0.199 / 0.806 | 0.724 / 0.477 | 0.799 |
| Sufficient, room 0.5, jump 0.3 m | 70.2% | 118.4 / 173.4 | 67.2% | 68.3 | 53.5 | 28 | 162 | **19.6** | **0.163 / 0.566** | 0.725 / 0.478 | 0.796 |
| Horizon crop, every frame | 100% | 118.4 / 152.0 | 87.7% | 68.8 | 53.8 | 28 | 166 | 21.0 | 0.168 / 0.613 | 0.726 / 0.494 | 0.819 |
| Combined: room 0.5, hold 2, jump 0.3, crop | 76.0% | 111.9 / 157.5 | 65.7% | 68.5 | 53.7 | 28 | 168 | 20.4 | 0.165 / 0.591 | 0.726 / 0.487 | 0.803 |

**Display age** (how old the shown result is, on average): 378 ms with YOLOE every frame, 327 ms with no YOLOE, and
367–374 ms for the others.

**What triggered YOLOE in the combined design** (frames):

| Trigger | Frames |
|---|---|
| hold | 304 |
| no_path | 53 |
| no_destination | 40 |
| not_r2 | 35 |
| lateral_jump | 14 |
| low_room | 10 |

**YOLOE cost when it ran:** 48–53 ms.

**Side-by-side video** of all six: `runs/yoloe_needed/live/side_by_side.mp4`. Each tile's label bar shows its latency,
YOLOE share, routes and steering.

## Results, back to back (screening; compute-bound, 0 drops)
| Design | YOLOE ran | Mean / p95 ms | > 100 ms | Route % | R2 % | No-route runs | Frames in 3+ runs | Steer chg/min | Lat. jump mean / p95 m | Room R1 / R2 | IoU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLOE every frame | 100% | 84.0 / 117.6 | 16.0% | 69.3 | 55.0 | 28 | 159 | 21.8 | 0.179 / 0.662 | 0.724 / 0.496 | 0.820 |
| No YOLOE | 0% | 43.3 / 56.2 | 0.0% | 58.2 | 40.8 | 43 | 215 | 20.6 | 0.203 / 0.876 | 0.660 / 0.421 | 0.744 |
| Route gate, retry | 60.7% | 74.2 / 119.8 | 16.8% | 67.8 | 53.0 | 32 | 159 | 24.0 | 0.206 / 0.812 | 0.720 / 0.468 | 0.789 |
| Route gate, previous | 56.8% | 67.9 / 112.1 | 8.7% | 65.2 | 47.7 | 47 | 158 | 22.2 | 0.208 / 0.890 | 0.710 / 0.459 | 0.783 |
| Sufficient | 59.0% | 73.5 / 119.1 | 15.8% | 67.8 | 52.8 | 31 | 162 | 23.6 | 0.209 / 0.812 | 0.719 / 0.467 | 0.787 |
| Sufficient, room 0.5 | 64.3% | 75.8 / 120.8 | 16.5% | 68.2 | 53.3 | 29 | 162 | 23.2 | 0.203 / 0.733 | 0.721 / 0.476 | 0.791 |
| Sufficient, room 0.7 | 69.8% | 79.7 / 126.8 | 20.0% | 68.2 | 54.0 | 31 | 162 | 22.4 | 0.206 / 0.796 | 0.720 / 0.483 | 0.796 |
| Sufficient, room 0.5, hold 2 | 71.5% | 75.4 / 116.0 | 12.7% | 68.5 | 53.5 | 30 | 159 | 23.6 | 0.199 / 0.806 | 0.724 / 0.477 | 0.799 |
| Sufficient, room 0.5, hold 4 | 77.5% | 79.1 / 117.9 | 15.5% | 68.5 | 54.2 | 29 | 159 | 23.6 | 0.190 / 0.701 | 0.723 / 0.485 | 0.805 |
| Sufficient, room 0.5, jump 0.3 m | 70.2% | 80.7 / 126.2 | 20.7% | 68.3 | 53.5 | 28 | 162 | 19.6 | 0.163 / 0.566 | 0.725 / 0.478 | 0.796 |
| Horizon crop, every frame | 100% | 81.9 / 111.9 | 12.7% | 68.8 | 53.8 | 28 | 166 | 21.0 | 0.168 / 0.613 | 0.726 / 0.494 | 0.819 |

## Findings
1. **YOLOE is needed for good paths on walk A.** Without it, the wearer loses a lot:
   - routes drop from 69.3% to 58.2% of frames;
   - forward (R2) routes drop from 55.0% to 40.8%;
   - no-route stretches go from 28 to 43, and frames inside long gaps from 159 to 215;
   - corridor room in R2 falls from 0.50 to 0.42.
2. **SegFormer alone is "insufficient" on most walk A frames.** Even the loosest sufficiency rule triggers YOLOE on 59%
   of frames: without YOLOE, about 4 frames in 10 have no route and about 1 in 6 more stops in R1. So gating can skip
   at most about 40% of YOLOE runs here.
3. **The gates save little time.**
   - **Mean:** the live mean falls by only 5–11 ms (123 → 112–118).
   - **Why so little:**
     - a retried frame pays for the first pass and then for YOLOE;
     - skipped frames are the cheap ones (narrow, easy sidewalk);
     - hold frames still run YOLOE.
   - **p95:** about the same (157–173 ms against 163), because the slowest frames are exactly those that trigger.
   - **Path loss:** about 0.5–1 point of routes and 1–1.5 points of R2 reach.
4. **Hold steadies the mask but not the steering.** It keeps IoU and frames in long gaps closest to YOLOE every frame,
   but steering changes rose to 23.6 a minute.
5. **The jump trigger gives the steadiest directions of any design:**
   - steering changes 21.8 → 19.6 a minute;
   - lateral jump p95 0.66 → 0.57 m;
   - no-route runs unchanged (28).

   Its p95 latency is the worst (173 ms), because jump-triggered frames pay both passes.
6. **The horizon crop is the cleanest single change.** With YOLOE still on every frame:
   - latency: live mean −4.7 ms, p95 −10.8 ms;
   - steering: steadier (21.0 a minute, jump p95 0.61 m);
   - routes: −0.5 points, with the same number of no-route runs;
   - R2 reach: −1.2 points;
   - IoU: unchanged (0.819).

   It saves less than the halved input suggests: YOLOE on MPS is bound by fixed overhead, so only 34.5 → 30.2 ms per
   pass.
7. **The combined design is the fastest that keeps YOLOE** (112 / 158 ms):
   - steering about as steady as the jump trigger;
   - routes −0.8 points, R2 reach −1.3 points;
   - 9 more frames inside long gaps (168 against 159).
8. **No design dominates YOLOE every frame:** each one gives up a little path quality. None reaches the < 100 ms live
   target. Even with no YOLOE, 2.5% of live frames are over 100 ms.

## Trade-off: the cheapest design at each level of path loss
| Path loss you accept | Cheapest design | Live mean / p95 ms |
|---|---|---|
| None | YOLOE every frame (previous default) | 123 / 163 |
| About 0.5 pt routes, 1 pt R2; steadier steering | **Horizon crop (adopted)** | 118 / 152 |
| About 1 pt routes, 1.5 pt R2; steadier steering | Combined (room 0.5, hold 2, jump 0.3, crop) | 112 / 158 |
| 11 pt routes, 14 pt R2, 15 more gaps | No YOLOE | 72 / 93 |

## Conclusion
- **Walk A is mostly a scene where SegFormer's label is not sufficient for a forward path,** so YOLOE has to run on most
  frames. A gate can only save the few milliseconds of the easy frames.
- **The horizon crop is the only change with a clear benefit for little cost.** The user chose it, and it is now the
  default.
- **Of the gates, the combined design is the best balance.** Its gain on walk A (−11 ms mean) is small. It may matter
  more on walks where SegFormer is sufficient more often, but that is not tested here (dataset_flip only).
- **Bigger savings need a cheaper YOLOE pass, not a sharper trigger.** YOLOE's cost grows with the number of
  instances, and each gets a full-resolution mask. The next step is fewer instances or lower-resolution masks.
- **Defaults now:**
  - `YOLOE_CROP_TOP = 264 / 540`: **new**, equal to `TRACK_HORIZON_FRAC`;
  - `YOLOE_GATE = "off"`, `YOLOE_GATE_RULE = "route"`, and min room, hold and jump at 0: unchanged.

  `--yoloe-crop-top 0` restores whole-frame YOLOE.

## Verification
- **Gates off:** output on frames 1–30 is identical to the code before the gate work (30 of 30 frames).
- **Default after adoption:** a 40-frame run on walk A with the new default is identical to the explicit
  `--yoloe-crop-top 0.4889` run on every non-timing field. With `--yoloe-crop-top 0` the run differs (instances, IoU,
  destinations), so the option still turns the crop off.
- **Live runs:** all at 2 FPS on walk A, 600 of 600 frames processed, 0 dropped.

## Limits
- **Only dataset_flip walk A** (frames 1–600) was used, at the user's request.
- **Gates were not tested where SegFormer is sufficient more often,** so their savings there are unknown.
- **The crop was not tested on Aria or HoloLens.** There SegFormer misses far sidewalk, and YOLOE's far-field
  additions may matter more for early obstacle tracking.
- **Path metrics measure stability and availability, not correctness.** A route compared against the labelled
  sidewalk was not scored.

## Reproduce
```
G="--yoloe-gate retry --yoloe-gate-rule sufficient --yoloe-gate-min-room 0.5"
python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --video $G --yoloe-gate-hold 2 --yoloe-gate-jump-m 0.3 --yoloe-crop-top 0.4889 --out runs/yoloe_needed/live/combined
python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --back-to-back --yoloe-crop-top 0.4889 --out runs/yoloe_needed/walkA/crop
python3 "Evaluation and Overlays/tile_overlays.py" runs/yoloe_needed/live/{off,noyoloe,room50_hold2,room50_jump03,crop,combined} --out runs/yoloe_needed/live/side_by_side.mp4
```
- **Results:**
  - `runs/yoloe_needed/walkA/<design>`: back to back;
  - `runs/yoloe_needed/live/<design>`: live, with overlay videos.
- **New per-frame CSV fields:** `nav_lateral_m`, `nav_steer`, `nav_dest_x`, `nav_dest_y`, `corridor_walkable_r1`,
  `corridor_walkable_r2`.

## Files changed
- **`AI Glasses Model/model_config.py`:**
  - `YOLOE_GATE_RULE`, `YOLOE_GATE_MIN_ROOM`, `YOLOE_GATE_HOLD`, `YOLOE_GATE_JUMP_M`, with their measured effects;
  - `YOLOE_CROP_TOP`, now defaulting to `264 / 540`.
- **`AI Glasses Model/navigation.py`:** the `sufficient` rule in `gate_trigger()`, and `corridor_coverage()`.
- **`AI Glasses Model/sidewalk_system.py`:**
  - the new `--yoloe-gate-*` and `--yoloe-crop-top` options;
  - hold;
  - the last route's sideways offset for the jump trigger;
  - memory ticks once per frame.
- **`AI Glasses Model/yoloe_expand.py`:** the crop in `_run()` (box clipped, masks pasted back), and the hold and jump
  state.
- **`Evaluation and Overlays/simulate_sidewalk.py`:** the `path` metrics and the new CSV fields.
- **`Evaluation and Overlays/tile_overlays.py` (new):** tiles several runs' overlay videos side by side.
