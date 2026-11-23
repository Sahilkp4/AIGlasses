# YOLOE System: Current Logic

**Date:** November 22, 2026

**What it is:** each camera frame, SegFormer finds the sidewalk it is confident about (the **focus area**), and **YOLOE-v8-S** finds more of the same surface that SegFormer missed. The obstacle checks, tracking and navigation then run on the combined area. YOLOE replaced SAM 2 in this role (`sam_expand_RETIRED.py`).

**How it performs** (dataset_flip walk A, frames 1–600, live at 2 FPS on an Apple M5):

| | IoU | Precision | Recall | Near-field coverage | Routes found | Latency mean / p95 | Dropped frames |
|---|---|---|---|---|---|---|---|
| **Current system** | **0.773** | 0.888 | 0.857 | 89.4% | 378 of 600 | **106 / 141 ms** | 0% |
| Previous system (SAM 2) | 0.823 | 0.920 | 0.886 | 91.5% | – | 220 ms | 0% |

How the system was chosen and tested: [Focus Model Test Summary.md](Focus%20Model%20Test%20Summary.md).

## Pipeline, per frame
`SidewalkNavigator.process` in `sidewalk_system.py`; the YOLOE steps are in `yoloe_expand.py`.

| # | Step | What happens | Default |
|---|---|---|---|
| 1 | Segmentation | SegFormer-B2 (ADE20K, `nvidia/segformer-b2-finetuned-ade-512-512`), 512×512 input, fp16 on the GPU | – |
| 2 | Confidence gate | A pixel is sidewalk only where the summed softmax of **sidewalk + path** is above 0.8. It is computed at SegFormer's 1/4 output resolution and bilinearly upsampled to the frame. | `MIN_WALK_PROB = 0.8` |
| 3 | Focus area | The largest 4-connected region of that sidewalk mask | – |
| 4 | YOLOE prompt | The focus area's **bounding rectangle**, as one visual-prompt box of one class | `BOX = "focus"` |
| 5 | YOLOE | YOLOE-v8-S (`yoloe-v8s-seg.pt`, 640 px, fp32) turns the image inside the box into a "what this surface looks like" embedding and segments **every region in the frame that matches it**. Instances with confidence ≥ 0.25 are merged into one mask at frame resolution. | `CONF = 0.25` |
| 6 | Expansion | Focus area + every YOLOE pixel **4-connected** to it, in **any part of the frame** (no grid-cell limit) | `KEEP_ZONE = None` |
| 7 | Checks | Sobel texture and colour difference checks run **once** on the expanded area. They learn their reference only from SegFormer's own sidewalk, so YOLOE pixels are scored but never teach the checks what pavement looks like. | – |
| 8 | Tracking | Feature tracking links flagged blobs across frames; a blob seen in 3 frames in a row becomes a **confirmed obstacle** (guaranteed track) | – |
| 9 | Obstacle cut | The expansion is rebuilt with **every pixel inside this frame's confirmed obstacle boxes** (coasting tracks included) as a barrier. YOLOE pixels reachable only through a confirmed box are dropped. The focus area itself is always kept. | `CUT = "boxes"` |
| 10 | Refine | Refined focus = focus minus everything tracking rejected | – |
| 11 | Navigation | Route over the walkable mask (SegFormer sidewalk ∪ expanded focus), around confirmed boxes, towards the chosen side of the street | `--side right` |

**Notes:**
- **Why the bounding box.** YOLOE is trained on prompts that box whole objects. A box around the whole focus area matches YOLOE's whole-sidewalk detection strongly. A box inside the focus area, or the focus area itself as a mask prompt, matches weakly and often returns nothing. The cost is that the box also covers some road and cars, so YOLOE marks some road too.
- **Why the checks run before the cut.** Confirmed boxes come from tracking, and tracking needs the checks' flags. So the checks and tracking see the expanded area first, and the cut follows. Flags outside confirmed boxes no longer cut YOLOE's expansion. They are still removed from the refined focus area.
- **Speed.** `yoloe_expand.YoloeVP` reuses ultralytics' set-up predictor and swaps in only the new box each frame. Calling `YOLOE.predict` directly copies the model to the GPU again on every call, about 95 ms. The output is identical.
- **Weights.** Ultralytics downloads `yoloe-v8s-seg.pt` to `runs/weights/` on first use. The system runs on the system Python 3.9.

**Stage times** (mean / p95 ms, walk A):

| SegFormer (pre + inference + post) | Masks | YOLOE | Sobel | Colour | Tracking | Cut | Navigation | Total |
|---|---|---|---|---|---|---|---|---|
| 50.3 / 54.4* | 4.0 / 5.2 | 24.0 / 34.3 | 5.6 / 9.1 | 3.4 / 5.4 | 4.0 / 4.9 | 1.1 / 1.9 | 13.2 / 38.0 | 105.6 / 140.7 |

\* Sum of the three SegFormer stages' p95s.

## Options
Shared by `sidewalk_system.py`, `simulate_sidewalk.py` and `navigation.py` (`add_yoloe_args`). `--min-walk-prob` is not in `navigation.py`, which always uses 0.8.

| Option | Default | Other values |
|---|---|---|
| `--min-walk-prob` | 0.8 | Any probability; **0** = the earlier margin method (top class walkable) |
| `--yoloe` / `--no-yoloe` | on | off: SegFormer's focus area only |
| `--yoloe-box` | `focus` (bounding rectangle) | `inside`: largest rectangle inside the focus area |
| `--yoloe-conf` | 0.25 | Instance confidence cutoff |
| `--yoloe-keep-zone` | `none` | `cells` / `columns`: only in grid cells / columns that hold focus area |
| `--yoloe-cut` | `boxes` | `box-flags`: only flagged pixels inside confirmed boxes; `flags`: every Sobel/colour flag (the first YOLOE version); `none` |
| `--yoloe-weights`, `--yoloe-imgsz` | `runs/weights/yoloe-v8s-seg.pt`, 640 | – |

`--yoloe-cut boxes` and `box-flags` need tracking. With `--no-tracking` nothing is cut.

## Outputs
**`process()` result keys added by YOLOE:**

| Key | Meaning |
|---|---|
| `segformer_focus` | The focus area before YOLOE |
| `focus` | The expanded focus area after the cut |
| `yoloe_mask` | YOLOE's merged mask |
| `yoloe_box` | The prompt box |
| `yoloe_conf` | The kept instances' confidences |
| `yoloe_ran` | False when there was no focus area to prompt with |
| `yoloe_cut` | YOLOE pixels the cut removed |
| `walkable` | SegFormer sidewalk ∪ expanded focus |

The stage timings are `yoloe_ms` and `yoloe_cut_ms`.

**JSON per frame** (`sidewalk_system.py`): `yoloe_added_frac` (share of the frame added by YOLOE), `yoloe_instances`, `yoloe_conf` (first 5), `yoloe_ms`.

**Overlay** (`simulate_sidewalk.py --video`):

| Colour | Meaning |
|---|---|
| Green | Focus area, kept |
| White wash | Added by YOLOE |
| Brown wash (looks rust-red on road) | YOLOE pixels cut off by confirmed obstacle boxes |
| Orange rectangle | YOLOE prompt box |
| Magenta / yellow / red | Rejected on sidewalk by Sobel / colour / both checks |
| Purple / orange / dark red | The same, inside a hole in the focus area |
| Yellow / red boxes | Tentative / confirmed tracked obstacles |
| White line + cyan band | Route and its 1.5× user-width padding; magenta dot: destination |
| White outline | Labelled sidewalk |

Latest overlay: `runs/sidewalk_yoloe_boxcut/overlay_walkA.mp4` (frames 1–600, 2 FPS).

## What was tested
Full results are in [Focus Model Test Summary.md](Focus%20Model%20Test%20Summary.md).

| Test | Result | Kept? |
|---|---|---|
| Confidence gate, walkable P > 0.8 | Focus precision 0.938 → 0.975, recall 0.886 → 0.776; IoU 0.837 → 0.761 | Yes (default) |
| DINOv3-S seed matching, non-walkable negatives | Most accurate offline: IoU 0.876 at 76 ms; blocky 16-px edges | No (not tried in the full system) |
| YOLOE-v8-S, bounding-box prompt | Raw IoU 0.724 at ~25 ms; 0.808 when joined to the focus area | **Yes**, chosen on overlay review |
| YOLOE, box inside the focus area | Rarely confident: raw IoU 0.17 at conf 0.25 | No (`--yoloe-box inside`) |
| YOLOE, focus area as a mask prompt | Raw IoU 0.386; nothing marked on 172 of 600 frames | No |
| EfficientSAM3 EV-M (box, points, text) | Best 0.826 joined to the focus area, but ~375 ms per frame | No |
| SAM 2 tiny (reference) | 0.777 joined to the gated focus area, 138 ms | Retired |
| Full system, first YOLOE version (cell limit, every flag cuts) | IoU 0.786, 114 ms, 368 routes | Superseded (`--yoloe-keep-zone cells --yoloe-cut flags`) |
| Full system, any cell + confirmed-box cut | IoU 0.773, 106 ms, 378 routes | **Yes (current)** |

## Known limitations
- **Below the SAM 2 system.** The current system is 5 IoU points below SAM 2 (0.773 against 0.823), mainly because the 0.8 gate drops real sidewalk that YOLOE only partly recovers.
- **YOLOE marks some road.** The bounding-box prompt includes road and cars, and with no grid-cell limit, road connected to the focus area is kept. The overlay shows YOLOE spilling onto parked cars at the sidewalk edge.
- **The box cut also removes real sidewalk.** On the first 30 frames, 95% of cut pixels were labelled sidewalk lying beyond a confirmed obstacle.
- **One labelled walk.** All scores come from dataset_flip walk A; the HoloLens footage is unlabelled.
