# Head Turn Tracking Study: Summary

**Date:** December 6, 2026

**Question:** the "smooth" route planner remembers the last route in image pixels. When the head turns, the whole image slides sideways, so the remembered route turns with the head. A 10° glance moves it ~120 px on dataset_flip. Can the camera image measure head turns well enough to correct this, before anything is built into the planner?

**Outcome: not on this evidence.** The method measures a known image shift exactly. On real head motion, though, its agreement with the HoloLens head pose is weak: correlation 0.3–0.7, and an error about as large as a typical frame-to-frame turn. The only data with ground-truth poses is an unrepresentative indoor clip, so this is not a verdict on outdoor use. **Nothing was integrated.**

## Method (candidate)
- **Input:** the navigator's 960-px frame, grey and downscaled ×4 (240 px wide), keeping only the strip above the horizon. Distant scene there moves mostly through rotation, while the ground below is dominated by walking forward.
- **Measure:** `cv2.phaseCorrelate` between consecutive frames, with a Hann window, gives the sideways shift dx and a confidence. Yaw = atan(4·dx / f), with f the focal length at 960 px (743 px for the HoloLens camera).
- **Variant:** the median of 3 strips (left, centre, right), to resist a single moving object.
- **Cost:** **0.16 ms** per measurement (p95 0.17 ms), uncontrolled, on battery.

## Checks
**1. Known shifts (implementation check).**
- dataset_flip frames 1, 150, 300, 450 and 600, shifted sideways by −80 to +80 px.
- Measured shift error: **0.0 px mean, 0.1 px max** in 35 cases. Confidence 0.95–1.0.

**2. Real head motion against the HoloLens pose.**
- **Data:** `data/MicrosoftHolo2/rgb_frames.jsonl` holds a 4×4 head pose per frame only for 0:21.6–1:00.5 (and 600–609 s); every other frame has zeros.
- **Matching:** the 20 FPS video (13,273 frames) and the pose log (15,714 records, ~30 FPS) both span 663.6 s, so they were matched by time.
- **Ground truth:** heading = the camera's forward axis in the horizontal plane. Per-pair differences are wrapped into ±180°; without this, the first pass showed false 311° turns.

| Rate | Strips | Pairs | True turn mean / p95 | Correlation | Error mean / p95 |
|---|---|---|---|---|---|
| 20 FPS | 1 | 425 | 1.24° / 4.6° | 0.30 | 1.20° / 4.3° (16 px) |
| 20 FPS | 3 | 425 | 1.24° / 4.6° | 0.41 | 1.01° / 3.6° (13 px) |
| 10 FPS | 1 | 200 | 2.04° / 6.4° | 0.67 | 1.27° / 4.5° (16 px) |
| 10 FPS | 3 | 200 | 2.04° / 6.4° | 0.41 | 1.39° / 4.7° (18 px) |
| 2 FPS | 1 | 35 | 11.0° / 33.7° | 0.22 | 8.8° / 40.8° (114 px) |

Pose read by matrix columns; reading by rows gives nearly the same numbers.

- **Timing is part of the problem.** Shifting the pose time by −0.05 s raises the 20 FPS correlation from 0.30 to 0.54, so the video and pose clocks are slightly misaligned. No offset gives better than 0.54.
- **Error by turn size** (20 FPS, best offset): turns ≥ 1° have a median error of 0.9° (47% of the turn), turns ≥ 4° 5.4° (80%). The large turns, which are the ones that matter, are measured worst. They are also the most motion-blurred.
- **The confidence value does not help:** 94–98% of pairs pass a 0.1 threshold, and their error is the same.
- **The scene is the worst case for this method.** It is an indoor office with the head pitched down, so the "far" strip is mostly blank white wall. Desks a few metres away shift with every step (parallax), and the turns are blurred. A street, with buildings and edges at distance, should be much easier, but no outdoor data with poses is available here.

## Recommendation
- **On the glasses, use the gyroscope.** It measures yaw directly at a few hundred Hz, at almost no cost, and would plug into the planner the same way, by shifting the remembered route and B by f·tan(Δyaw).
- **To decide on the image method,** test it outdoors with ground truth. The full Aria Gen 2 pilot data includes head trajectories and IMU (`data/Aria` holds only the preview video). Its 10 FPS rate is the one that matters, and an outdoor scene would show whether the indoor weakness carries over.
- **Without either,** the "smooth" planner already limits the damage. The reference eases back to straight ahead (`NAV_REF_KEEP_PER_S`, `NAV_REF_RETURN_PX_PER_S`), and the cue is rate-limited and clamped to safe ground.

## Files
- `Evaluation and Overlays/eval_head_yaw.py` (study only; nothing in the planner uses it). It writes a scene sample to `runs/head_yaw_scene.jpg`.
- Plan context: `Test Results/Navigation Planner Test Summary.md`, section "Smooth, continuous routes".
