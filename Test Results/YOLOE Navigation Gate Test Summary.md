# YOLOE Navigation Gate Tests: Summary

**Date:** December 5, 2026

**Question:** how much faster is the model, and what happens to precision, if YOLOE runs only when navigation needs
it? YOLOE runs when:
- no route is found (`no_path` or `no_destination`), or the route is `unsafe`, or
- the route's destination does not reach past the first row of the system grid.

**Outcome:**
- **Both gates are faster.** Live at 2 FPS:
  - the mean drops from 123 ms to 112 ms with a same-frame retry, and to 103 ms with a previous-frame gate;
  - frames over 100 ms drop from 90% to 57% and 49%.
- **Precision rises slightly** (0.962 → 0.967), because YOLOE adds some wrong pixels. **Recall, IoU and routes fall
  more:**
  - IoU 0.820 → 0.788 (retry) and 0.783 (previous);
  - recall 0.848 → 0.810 / 0.805;
  - ok routes 372 → 362 / 354.
- **The gate is not adopted.** `YOLOE_GATE` stays `"off"`, following the rule that speedups must not lose significant
  quality. The option stays in `model_config.py` (`--yoloe-gate retry | previous`) for anyone who values speed over
  recall.
- **Why it loses quality:** the frames the gate skips lose about 0.05 IoU each on average. YOLOE improves the walkable
  area even on frames where navigation already found a route past R1, so a successful route is a poor sign that YOLOE
  isn't needed.

## The system grid
The tracking grid (`feature_tracking.region_tops` / `column_lefts`, from `TRACK_REGION_FRACS` and `TRACK_COLUMN_FRACS`)
has **4 rows × 3 columns**. At 960 x 540, bottom up:

| Row | Image rows | Share of height | Navigation use |
|---|---|---|---|
| R1 close | 351–540 | 35% | destination cell on the flag's side |
| R2 middle | 254–351 | 18% | destination cells, both halves |
| R3 far | 205–254 | 9% | above the horizon (row 264): never reached |
| R4 | 0–205 | 38% | not used |

- **Columns:** 0–240, 240–720 and 720–960 px.
- **A\* rows:** the planner has 34 node rows, 8 px apart, from row 539 up to row 275, the last row where the wearer is
  at least 3 px wide.
- **Where routes end:** only in R1 or R2. So "not past the first row" means the destination is in R1 (row 351 or
  lower).
- **Ungated model:** 86 destinations in R1, 330 in R2, and 184 frames with no route.

## The two gates
Both trigger on the same rule (`navigation.gate_trigger`): status `no_path`, `no_destination` or `unsafe`, or a
destination in R1.

**`retry` (same frame):**
1. Each frame runs without YOLOE through navigation.
2. If the route triggers, the tracker is restored to its state before the frame (the only stage that keeps state),
   and the frame reruns with YOLOE.
3. The discarded pass stays in the latency, as stage `gate_first_pass_ms`: 8.6 ms back to back, 17.8 ms live.

**`previous`:**
- YOLOE runs on this frame if the previous frame's route triggered. Nothing is run twice. The first frame of a session
  runs YOLOE.

**On frames without YOLOE:**
- the focus area is SegFormer's alone;
- the embedding memory keeps its contents (only its frame counter advances), so stored embeddings are older when
  YOLOE next runs.

**Checks:**
- **Gate off:** output on frames 1–30 is identical to the model before the change.
- **Rollback is exact:** with the trigger forced on every frame, retry gives masks, routes, tracks and memory events
  identical to the ungated model on frames 1–30.

## Results: walk A, frames 1–600 (Apple M5, MPS, on battery)
Quality was the same in the live and back-to-back runs (no frames were dropped).

### Quality
| | Ungated | Retry gate | Previous gate | No YOLOE |
|---|---|---|---|---|
| YOLOE ran on | 100% | 60.7% | 56.8% | 0% |
| IoU | **0.820** | 0.788 | 0.783 | 0.744 |
| Precision | 0.962 | 0.967 | 0.967 | **0.976** |
| Recall | **0.848** | 0.810 | 0.805 | 0.757 |
| Near-field coverage | **89.5%** | 86.2% | 85.7% | 81.0% |
| Routes ok / unsafe / no_path / no_destination | **372** / 44 / 88 / 96 | 362 / 45 / 98 / 95 | 354 / 37 / 114 / 95 | 334 / 15 / 136 / 115 |

### Speed, live at 2 FPS
This is the realistic case: the Mac idles between frames.

| | Ungated | Retry gate | Previous gate |
|---|---|---|---|
| Latency mean | 123.1 ms | 111.8 ms | **102.6 ms** |
| p50 / p95 / p99 | 119.8 / 161.1 / 184.6 | 111.3 / 165.5 / 192.8 | 98.8 / 152.8 / 180.1 |
| Over 100 ms | 90.3% | 57.3% | **48.8%** |
| Capture to result, mean | 128.2 ms | 116.8 ms | 107.9 ms |
| YOLOE stage mean (all frames) | 53.6 ms | 30.8 ms | 31.8 ms |
| Sustainable rate (mean latency) | 8.1 FPS | 9.0 FPS | 9.8 FPS |

### Speed, back to back (compute-bound)
| | Ungated | Retry gate | Previous gate | No YOLOE |
|---|---|---|---|---|
| Latency mean | 85.1 ms | 74.2 ms | 67.9 ms | 43.7 ms |
| p95 / p99 | 118.6 / 150.3 | 118.7 / 148.7 | 111.5 / 132.5 | 56.4 / 66.1 |
| Over 100 ms | 16.7% | 16.8% | 8.7% | 0% |

**The retry gate's slow tail does not improve** (live p95 161 → 166 ms). The slowest frames are the wide-sidewalk
frames with many YOLOE instances. Those frames tend to trigger the gate anyway, and then also pay for the discarded
first pass.

### What triggered YOLOE
| | no_path | no_destination | unsafe | R1 destination |
|---|---|---|---|---|
| Retry (on the first pass without YOLOE) | 139 | 115 | 13 | 97 |
| Previous (on the previous frame's route) | 114 | 95 | 37 | 95 |

**Every `unsafe` route is unsafe only because of the wearer's starting footprint**: 44 of 44 ungated, 45 of 45 with
retry, 37 of 37 with previous. None crosses unsafe ground after the start (new diagnostic
`navigation.path_unsafe_after_start_px`).
- In this navigator, `unsafe` means "the wearer is standing partly off the focus area or at a box edge". It doesn't
  mean the route crosses risky ground.
- So the `unsafe` trigger doesn't pick out frames where extending the focus area could help.

### Where the quality is lost (refined IoU per frame against the ungated model)
**Retry:**

| Frames | Count | Mean IoU change | Frames losing > 0.02 |
|---|---|---|---|
| YOLOE ran (no_destination) | 99 | +0.007 | 6 |
| YOLOE ran (no_path) | 139 | −0.002 | 16 |
| YOLOE ran (R1 destination) | 97 | −0.002 | 5 |
| YOLOE ran (unsafe) | 13 | −0.010 | 4 |
| **YOLOE skipped** | **236** | **−0.056** | **173** |

**Previous:**

| Frames | Count | Mean IoU change | Frames losing > 0.02 |
|---|---|---|---|
| YOLOE ran, triggered again this frame | 261 | about 0 | 11 |
| YOLOE ran, not needed this frame | 64 | −0.005 | 5 |
| YOLOE skipped, not needed | 195 | −0.052 | 142 |
| **YOLOE skipped, but this frame needed it (one frame late)** | **64** | **−0.103** | **54** |

- **Frames where YOLOE ran score about the same as the ungated model.** The rollback and the memory stay sound when
  YOLOE runs only some of the time.
- **Almost all of the loss is on skipped frames.** About 3 in 4 skipped frames lose more than 0.02 IoU: YOLOE was
  adding correct sidewalk that the route simply didn't need.
- **The previous gate also loses on the frames it reacts to one frame late** (−0.10 IoU on 64 frames). It also turns
  more routes into `no_path`: 29 frames, against 10 with retry.

## Conclusion
- **Navigation's route is not a good guide to when YOLOE helps.** The gate saves 11–20 ms on the mean, but costs 0.03
  to 0.04 IoU, 0.04 recall, and 10–18 ok routes.
- **The speed gain is also smaller than hoped.**
  - Retry doesn't shorten the slow tail.
  - Even the previous gate leaves half the live frames over 100 ms.
- **The default stays `YOLOE_GATE = "off"`.**
- **What could work better:** gating on something tied to what YOLOE adds, rather than to the route. For example,
  skip YOLOE only when SegFormer's focus area already covers most of the near-field corridor. This has not been
  tested.
- **Follow-up (Dec 5, `YOLOE When Needed Test Summary.md`):** re-judged on path metrics (forward reach, gaps, steering
  stability, corridor room) and with a sufficiency trigger (route missing, not reaching R2, low corridor room, sideways
  jump), hold and a horizon crop. On walk A, SegFormer alone is insufficient on most frames, so every gate still runs
  YOLOE on 59–78% of frames and saves only 5–11 ms on the live mean, for about 1 point of routes. The gate default stays
  off; the horizon crop (YOLOE below row 264 only) was adopted instead.

## Reproduce
```
python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --yoloe-gate retry --out runs/yoloe_gate/live_retry
python3 "Evaluation and Overlays/simulate_sidewalk.py" --walks A --yoloe-gate previous --back-to-back --out runs/yoloe_gate/b2b_previous
```
- **Results:** `runs/yoloe_gate/{b2b,live}_{off,retry,previous}` and `runs/yoloe_gate/b2b_noyoloe`.
- **New per-frame CSV fields:** `gate_ran`, `gate_reason`, `gate_first_status`, `gate_first_dest_row`, `nav_dest_row`,
  `nav_unsafe_after_start_px`.
- **New `summary.json` sections:** `yoloe_gate`, `destination_row` and `unsafe_routes`.

## Files changed
- **`AI Glasses Model/model_config.py`:** `YOLOE_GATE`, default `"off"`, with the measured effect.
- **`AI Glasses Model/sidewalk_system.py`:**
  - `--yoloe-gate`;
  - `process()` split into the front part and `_finish()` (the stages after the focus area), so a frame can be
    rerun;
  - the gate and the `yoloe_gate` output.
- **`AI Glasses Model/navigation.py`:** `gate_trigger()`, `dest_row()`, and the `path_unsafe_after_start_px`
  diagnostic. Routes are unchanged.
- **`AI Glasses Model/yoloe_expand.py`:** the gate state, and `skip()` (the not-run output).
- **`Evaluation and Overlays/live_replay.py`:** resets the gate with each session.
- **`Evaluation and Overlays/simulate_sidewalk.py`:** the gate and route statistics.
