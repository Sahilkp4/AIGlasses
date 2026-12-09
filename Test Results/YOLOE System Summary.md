# YOLOE System: Current Logic

**Date:** November 22, 2026 (prompt box and confidence cutoff changed November 26; embedding memory added, the 4-connectivity filter dropped, the veto extended to every YOLOE match and the memory changed to a sliding window November 27, 2026)

**What it is:** each camera frame, SegFormer finds the sidewalk it is confident about (the **focus area**). **YOLOE-v8-S** then finds more of the same surface that SegFormer missed. It uses this frame's prompt and the **last 8 stored prompt embeddings** (a sliding window). No YOLOE pixel may be added where SegFormer is confident (> 0.8) the pixel is not walkable. The obstacle checks, tracking and navigation then run on the combined area. YOLOE replaced SAM 2 in this role (`sam_expand_RETIRED.py`).

**How it performs** (dataset_flip walk A, frames 1–600, live at 2 FPS on an Apple M5):

| | IoU | Precision | Recall | Near-field coverage | Routes found | Latency mean / p95 | Dropped frames |
|---|---|---|---|---|---|---|---|
| **Current system** (inside box, conf 0.05, veto on every YOLOE match, sliding-window memory of 8; Nov 27) | **0.821** | **0.962** | 0.849 | 89.6% | 369 of 600 | **132 / 176 ms** | 0% |
| Novelty memory, veto on memory only, 4-connected growth (Nov 27 morning) | 0.809 | 0.951 | 0.844 | 88.6% | 371 of 600 | 172 / 242 ms | 0% |
| Inside box, conf 0.05, no memory (Nov 26) | 0.769 | 0.948 | 0.804 | 85.0% | 339 of 600 | 141 / 198 ms | 0% |
| Bounding box, conf 0.25 (until Nov 26) | 0.773 | 0.888 | 0.857 | 89.4% | **378** of 600 | **106 / 141 ms** | 0% |
| Previous system (SAM 2) | 0.823 | 0.920 | 0.886 | 91.5% | – | 220 ms | 0% |

**Every-frame scores** (`eval_yoloe_multibox.py`, walk A frames 1–600 in order, no frame dropping; the live table above scores the refined focus area with real-time timing, so its numbers differ):

| Nov 27 step | IoU | P | Correct / wrong added (Mpx) | Labelled road added (Mpx) | Routes ok / unsafe / no path |
|---|---|---|---|---|---|
| Novelty bank, veto on memory only, no connectivity filter | 0.841 | 0.936 | 5.56 / 1.97 | 1.17 (box 0.71, memory 0.46) | 373 / 52 / 94 |
| + veto on every YOLOE match | **0.850** | 0.952 | 5.39 / 1.20 | 0.55 (box 0.09, memory 0.46) | 373 / 47 / 99 |
| **+ sliding window of 8 (current)** | 0.846 | **0.960** | 4.83 / **0.81** | **0.30** (box 0.11, memory 0.19) | 369 / **46** / **90** |

How the system was chosen and tested:
- [Focus Model Test Summary.md](Focus%20Model%20Test%20Summary.md): the model choice, Rounds 1–8.
- [YOLOE Embedding Memory Test Summary.md](YOLOE%20Embedding%20Memory%20Test%20Summary.md): the prompt box, the cutoff and the memory, in full.
- [YOLOE Propagation and Memory Rules Test Summary.md](YOLOE%20Propagation%20and%20Memory%20Rules%20Test%20Summary.md): dropping the connectivity filter, the veto audit, multi-box prompts and box size, and the memory rules tested against the veto (none adopted).
- [Speed and Memory Size Test Summary.md](Speed%20and%20Memory%20Size%20Test%20Summary.md): where the time goes per frame, memory size 8 against 5, and what makes the slowest frames slow (Dec 1).

## Pipeline, per frame
`SidewalkNavigator.process` in `sidewalk_system.py`. The YOLOE steps are in `yoloe_expand.py`, the memory in `yoloe_memory.py`.

| # | Step | What happens | Default |
|---|---|---|---|
| 1 | Segmentation | SegFormer-B2 (ADE20K, `nvidia/segformer-b2-finetuned-ade-512-512`), 512×512 input, fp16 on the GPU | – |
| 2 | Confidence gate | A pixel is sidewalk only where the summed softmax of **sidewalk + path** is above 0.8. It is computed at SegFormer's 1/4 output resolution and bilinearly upsampled to the frame. | `MIN_WALK_PROB = 0.8` |
| 3 | Focus area | The largest 4-connected region of that sidewalk mask | – |
| 4 | YOLOE prompt | The **largest rectangle lying entirely inside the focus area**, so it holds only pixels SegFormer is confident are sidewalk, as one visual-prompt box of one class (`inscribed_box`, 4-px cells). No box when the focus area is empty or too thin. Since Dec 5 the search is vectorised (0.9 ms instead of 7.6 ms, same largest area; see [Runtime Optimization Test Summary.md](Runtime%20Optimization%20Test%20Summary.md)) | – |
| 5 | YOLOE + memory | Since Dec 5 YOLOE sees only the frame below the horizon (row 264 of 540; `--yoloe-crop-top`). YOLOE-v8-S (`yoloe-v8s-seg.pt`, 640 px, fp32) turns the image inside the box into a 512-d "what this surface looks like" embedding. The **last 8 stored embeddings** are scored **in the same pass** as extra classes. Every region matching any of them with confidence ≥ 0.05 is kept. | `CONF = 0.05`, `--yoloe-memory` |
| 6 | Veto | **No YOLOE match** (this frame's box or memory) may add pixels SegFormer gives a **non-walkable class > 0.8**, taken from this frame's own SegFormer output. Until Nov 27 the frame's own box was exempt | `--yoloe-veto-prob 0.8` |
| 7 | Expansion | Focus area + **every** kept YOLOE pixel, anywhere below the horizon crop, **connected to the focus area or not** (since Nov 27; SegFormer's focus area is the baseline YOLOE adds to). Frames with no focus area (no box) still get the stored embeddings' matches, after the veto. | – |
| 8 | Memory update | **Sliding window:** this frame's embedding is appended and the oldest dropped once more than 8 are held. Not updated when the frame has **no focus area** (or one too thin for a box), or when the gate fails: box < 1% of the frame, or its own class matched nothing. Until Nov 27: a novelty bank (store only if cosine < 0.9 to every entry, evict the least useful) | `--yoloe-memory-size 8`, `--yoloe-memory-gate` |
| 9 | Checks | Sobel texture and colour difference checks run **once** on the expanded area. They learn their reference only from SegFormer's own sidewalk, so YOLOE pixels are scored but never teach the checks what pavement looks like. | – |
| 10 | Tracking | Feature tracking links flagged blobs across frames; a blob seen in 3 frames in a row becomes a **confirmed obstacle** (guaranteed track) | – |
| 11 | Obstacle cut | YOLOE pixels **inside this frame's confirmed obstacle boxes** (coasting tracks included) are removed. Sidewalk beyond an obstacle is kept (since Nov 27; before, YOLOE pixels reachable only through a box were dropped too). The focus area itself is always kept. | `--yoloe-cut` |
| 12 | Refine | Refined focus = focus minus everything tracking rejected | – |
| 13 | Navigation | Route over the walkable mask (SegFormer sidewalk ∪ expanded focus), around confirmed boxes, towards the chosen side of the street | `--side right` |

**Notes:**
- **Why the inside box at 0.05.** The bounding rectangle used until November 26 also covers road, cars and planting, so YOLOE's embedding partly describes them, and it marked road as walkable (4.8 Mpx of unlabelled pixels over walk A). The inside box gives a sidewalk-only prompt but matches weakly: at 0.25 YOLOE kept nothing on 322 of 600 frames, hence 0.05.
- **Why the memory.** The inside box alone lost recall and routes (378 → 339). The stored embeddings find sidewalk the current prompt matches weakly: IoU 0.769 → 0.809, routes 339 → 371.
  - The memory costs 2 KB per embedding, and no extra backbone pass: the head's `get_vpe` is wrapped per call to append the stored embeddings.
  - It is per session: it starts empty and is never written to disk. `simulate_sidewalk.py` clears it after its warm-up frames.
- **Why the veto.** Every stored embedding is real sidewalk, but one from an earlier scene can match a different surface later. Grey-paver sidewalk embeddings from the crossing matched the grey road after it (frames 501–600: IoU 0.73 → 0.36 without the veto).
  - **Why it covers the frame's own box too (Nov 27).** Exempt, the box added 0.71 Mpx of labelled road over frames 1–600, more than memory; 87% of it was above the veto, mostly on the crossings and plaza (frame 440: 91k px). Vetoed: 0.09 Mpx, at a cost of 0.17 Mpx of correct sidewalk. YOLOE never labels what SegFormer confidently classifies as another class.
  - The cost: sidewalk SegFormer confidently calls road stays unlabelled. The brick lane on frames 25–27 loses 17–34% of its labelled sidewalk to it. Kept as is by decision.
- **Why 8 entries.** Offline (novelty bank), sizes 4 / 8 / 12 / 16 gave IoU 0.825 / 0.836 / 0.837 / 0.839; larger banks made more frames worse. The window keeps the same size.
- **Why a sliding window (Nov 27, user's choice).** Old embeddings from a previous surface caused most memory road errors (87% from a previous surface, 60% 51–150 frames old). The window keeps only recent ones: memory's labelled road 0.46 → 0.19 Mpx, wrong pixels 1.20 → 0.81 Mpx, "no path" 99 → 90. The cost is less sidewalk found (5.39 → 4.83 Mpx correct) and IoU 0.850 → 0.846; the brick lane on frame 41 drops 0.85 → 0.74.
- **Why the checks run before the cut.** Confirmed boxes come from tracking, and tracking needs the checks' flags. So the checks and tracking see the expanded area first, and the cut follows. Flags outside confirmed boxes no longer cut YOLOE's expansion. They are still removed from the refined focus area.
- **Speed.** `yoloe_expand.YoloeVP` reuses ultralytics' set-up predictor and swaps in only the new prompt each frame. Calling `YOLOE.predict` directly copies the model to the GPU again on every call, about 95 ms; the reused pass takes about 25 ms. The output is identical.
- **Weights.** Ultralytics downloads `yoloe-v8s-seg.pt` to `runs/weights/` on first use. The system runs on the system Python 3.9.

**Stage times** (mean / p95 ms, walk A):

| SegFormer (pre + inference + post) | Masks | YOLOE + memory | Sobel | Colour | Tracking | Cut | Navigation | Total |
|---|---|---|---|---|---|---|---|---|
| 49.6 / 58.4* | 3.5 / 5.1 | 57.4 / 92.2 | 4.4 / 7.3 | 2.8 / 4.5 | 3.2 / 3.9 | 0.1 / 0.1 | 10.5 / 24.0 | 131.6 / 176.3 |

Live run `runs/sidewalk_yoloe_window8/` (Nov 27, current logic). The earlier version took 172 / 242 ms (YOLOE 79 ms).

\* Sum of the three SegFormer stages' p95s. Without memory, YOLOE took 49.6 / 76.8 ms and the total was 141.1 / 198.4 ms.

## Options
Shared by `sidewalk_system.py`, `simulate_sidewalk.py` and `navigation.py` (`add_yoloe_args`). `--min-walk-prob` is not in `navigation.py`, which always uses 0.8.

| Option | Default | Other values |
|---|---|---|
| `--min-walk-prob` | 0.8 | Any probability; **0** = the earlier margin method (top class walkable) |
| `--yoloe` / `--no-yoloe` | on | off: SegFormer's focus area only |
| `--yoloe-conf` | 0.05 | Instance confidence cutoff (0.25 until Nov 26) |
| `--yoloe-cut` / `--no-yoloe-cut` | on | off: YOLOE pixels inside confirmed obstacle boxes are kept |
| `--yoloe-memory` / `--no-yoloe-memory` | on | off: the current frame's box only (as on Nov 26) |
| `--yoloe-memory-size` | 8 | Sliding-window length (stored embeddings) |
| `--yoloe-memory-gate` / `--no-yoloe-memory-gate` | on | off: store every prompted frame's embedding |
| `--yoloe-veto-prob` | 0.8 | No YOLOE match may add pixels SegFormer gives a non-walkable class above this |
| `--yoloe-weights`, `--yoloe-imgsz` | `runs/weights/yoloe-v8s-seg.pt`, 640 | – |
| `--yoloe-gate` | off | `retry` / `previous`: run YOLOE only when navigation's route triggers it (no_path, no_destination, unsafe, or a destination in grid row R1). Tested Dec 5, not adopted: faster, but IoU 0.820 → 0.788 / 0.783 and fewer ok routes (`YOLOE Navigation Gate Test Summary.md`) |
| `--yoloe-gate-rule` | route | `sufficient`: the retry gate reruns with YOLOE when SegFormer's route is missing, does not reach grid row R2, has too little corridor room (`--yoloe-gate-min-room`, 0 = off) or jumps sideways (`--yoloe-gate-jump-m`, 0 = off). `--yoloe-gate-hold N`: YOLOE also runs on the next N frames. Tested Dec 5 on walk A: YOLOE still runs on 59–78% of frames, live mean −5 to −11 ms, about 1 point fewer routes (`YOLOE When Needed Test Summary.md`) |
| `--yoloe-crop-top` | 0.4889 (264 / 540, since Dec 5) | YOLOE sees only the rows below this share of the frame (the horizon, row 264; grid rows R3, R4 and the top 10 rows of R2 are cut); the prompt box is clipped and masks pasted back. `0`: the whole frame. Walk A live: 123 / 163 → 118 / 152 ms (mean / p95), routes 69.3 → 68.8%, R2 55.0 → 53.8%, steadier steering, IoU unchanged. Adopted Dec 5 |

The cut needs tracking. With `--no-tracking` nothing is cut. `simulate_sidewalk.py --grid` draws the feature-tracking grid on the overlay video.

**Removed Nov 27** (tested, not adopted; the code now holds only the logic above): `--yoloe-box focus`, `--yoloe-keep-zone`, `--yoloe-cut box-flags / flags`, the 4-connected growth, mask prompts, memory policies `fifo` / `ema`, `--yoloe-memory-use relevant / fallback`, `--yoloe-memory-anchor`, `--yoloe-memory-conf`, `--yoloe-memory-veto road / none`, `--yoloe-memory-ttl`, `--yoloe-memory-max-age`, `--yoloe-memory-close-cos`, `--yoloe-boxes`, `--yoloe-boxes-veto`. The scripts that used them are renamed `*_RETIRED.py` and no longer run; `git show d6d0827` and the test summaries hold that logic and its results.

## Outputs
**`process()` result keys added by YOLOE:**

| Key | Meaning |
|---|---|
| `segformer_focus` | The focus area before YOLOE |
| `focus` | The expanded focus area after the cut |
| `yoloe_mask` | YOLOE's merged mask (after the veto) |
| `yoloe_own_mask` | Pixels this frame's box added (after the veto) |
| `yoloe_memory_mask` | Pixels only memory classes added |
| `yoloe_vetoed` | YOLOE matches outside the focus area that the veto removed (diagnostics) |
| `yoloe_bank` | Each stored embedding: slot, source frame, cosine to this frame's, pixels added |
| `yoloe_embedding` | This frame's 512-d prompt embedding |
| `yoloe_memory_event` | What the memory did with it: `added`, `slid` (added, oldest dropped), `gated`, `no prompt` |
| `yoloe_box` | The prompt box |
| `yoloe_conf`, `yoloe_cls` | The kept instances' confidences and classes (0 = this frame's prompt, k = k-th stored embedding) |
| `yoloe_ran` | False when YOLOE did not run |
| `yoloe_cut` | YOLOE pixels the cut removed |
| `walkable` | SegFormer sidewalk ∪ expanded focus |

The stage timings are `yoloe_ms` and `yoloe_cut_ms`.

**JSON per frame** (`sidewalk_system.py`): `yoloe_added_frac` (share of the frame added by YOLOE), `yoloe_instances`, `yoloe_conf` (first 5), `yoloe_ms`.

**Overlay** (`simulate_sidewalk.py --video`):

| Colour | Meaning |
|---|---|
| Green | Focus area, kept |
| White wash | Added by YOLOE (current prompt or memory) |
| Brown wash (looks rust-red on road) | YOLOE pixels cut off by confirmed obstacle boxes |
| Orange rectangle | YOLOE prompt box |
| Magenta / yellow / red | Rejected on sidewalk by Sobel / colour / both checks |
| Purple / orange / dark red | The same, inside a hole in the focus area |
| Yellow / red boxes | Tentative / confirmed tracked obstacles |
| White line + cyan band | Route and its 1.5× user-width padding; magenta dot: destination |
| White outline | Labelled sidewalk |

**Diagnostic overlay** (`render_yoloe_overlay.py`, 2×2 per frame): A inputs (focus area, prompt box, confirmed obstacles, veto-zone edge); B who added each pixel (box, memory, vetoed, cut); C right / wrong against the labels and the route (on an unlabelled `--source` video: the final area and tracked anomalies); D the numbers and the memory window. Also writes `frames.csv`, `summary.json` and stills by behaviour.

Latest overlays (current logic):
- `runs/sidewalk_yoloe_window8/overlay_walkA.mp4`: the live 2 FPS run (`simulate_sidewalk.py --walks A --video`).
- `runs/yoloe_overlay/`: diagnostic overlay, walk A frames 1–600.
- `runs/yoloe_overlay_aria_0130_0230/`, `runs/yoloe_overlay_aria_0100_0230/`: diagnostic overlay on the unlabelled Aria video.

## What was tested
Full results:
- [Focus Model Test Summary.md](Focus%20Model%20Test%20Summary.md): Rounds 1–8.
- [YOLOE Embedding Memory Test Summary.md](YOLOE%20Embedding%20Memory%20Test%20Summary.md): the memory in detail.

| Test | Result | Kept? |
|---|---|---|
| Confidence gate, walkable P > 0.8 | Focus precision 0.938 → 0.975, recall 0.886 → 0.776; IoU 0.837 → 0.761 | Yes (default) |
| DINOv3-S seed matching, non-walkable negatives | Most accurate offline: IoU 0.876 at 76 ms; blocky 16-px edges | No (not tried in the full system) |
| YOLOE-v8-S, bounding-box prompt | Raw IoU 0.724 at ~25 ms; 0.808 when joined to the focus area | Chosen on overlay review; replaced Nov 26 |
| YOLOE, box inside the focus area, conf 0.25 | Rarely confident: raw IoU 0.17; nothing kept on 322 of 600 frames in the full system | No |
| YOLOE, focus area as a mask prompt | Raw IoU 0.386; nothing marked on 172 of 600 frames | No |
| EfficientSAM3 EV-M (box, points, text) | Best 0.826 joined to the focus area, but ~375 ms per frame | No |
| SAM 2 tiny (reference) | 0.777 joined to the gated focus area, 138 ms | Retired |
| Full system, first YOLOE version (cell limit, every flag cuts) | IoU 0.786, 114 ms, 368 routes | Superseded |
| Full system, any cell + confirmed-box cut | IoU 0.773, 106 ms, 378 routes | Superseded Nov 26 |
| Full system, inside box, conf 0.05 | IoU 0.769, precision 0.888 → 0.948, 141 ms, 339 routes | Superseded Nov 27 (`--no-yoloe-memory`) |
| Embedding memory without a veto (FIFO, EMA, novelty bank) | Helped frames 1–300; matched road after the crossings (frames 501–600: 0.73 → 0.36) | No |
| Full system + embedding memory (novelty 8, τ 0.9, non-walkable veto > 0.8 on memory) | IoU 0.809, precision 0.951, 371 routes, 172 ms; best on blind overlays | Superseded Nov 27 |
| **No 4-connectivity filter; cut only inside confirmed boxes** | Frames 1–100: IoU 0.807 → 0.811, correct added +4%. Frames 1–600 (every frame): IoU 0.841, 5.56 / 1.97 Mpx correct / wrong added | **Yes (current, Nov 27)** |
| **Veto on every YOLOE match (frame's own box no longer exempt)** | Frames 1–600: IoU 0.841 → 0.850, wrong 1.97 → 1.20 Mpx, labelled road from the box 0.71 → 0.09 Mpx; correct 5.56 → 5.39 | **Yes (current, Nov 27)** |
| **Sliding window of the last 8 embeddings, not updated without a focus area** | Frames 1–600: IoU 0.850 → 0.846, precision 0.960, wrong 1.20 → 0.81 Mpx, correct 5.39 → 4.83, no path 99 → 90 | **Yes (current, Nov 27, user's choice)** |
| Memory not vetoed | Recovers the brick lane (frames 38–40: 0.83 → 0.91) but IoU 0.841 → 0.596, wrong 1.97 → 24.2 Mpx | No |
| YOLOE overriding the veto (by confidence or a higher SegFormer threshold) | Each extra sidewalk pixel costs 1–40 road pixels | No |
| Multiple prompt boxes (large, hybrid, mixed, tiles48, grid) | +0–9% correct sidewalk on frames 1–100, more wrong pixels, up to +48 ms | No |
| Forget rules (time-to-live, sliding window) or a cosine veto instead of the SegFormer veto | 3–17× today's wrong pixels, lower IoU | No |
| Fresh-only memory, similarity filter, close-match veto (with the SegFormer veto) | Best: close-match at cos ≥ 0.85, +0.11 Mpx correct / +0.05 wrong; others lose sidewalk | No |
| Memory size 5 instead of 8 (Dec 1, live, walk A) | YOLOE 59.9 → 57.6 ms, total 137.5 → 134.1 ms (−2.5%); routes 369 → 361, IoU 0.821 → 0.816 ([Speed and Memory Size Test Summary.md](Speed%20and%20Memory%20Size%20Test%20Summary.md)) | No |

## Known limitations
- **Level with the SAM 2 system on IoU** (0.821 against 0.823) at higher precision (0.962 against 0.920) and lower latency (132 against 220 ms). Recall is still lower (0.849 against 0.886), mainly because the 0.8 gate and veto drop sidewalk SegFormer calls road.
- **Aria fisheye video (unlabelled; `runs/yoloe_overlay_aria_0130_0230/`, `runs/yoloe_overlay_aria_0100_0230/`):**
  - SegFormer calls the campus walkway **road**: road is its top class on 60–88% of hand-marked walkway pixels, with median non-walkable confidence 0.87–1.00, and 32–80% above 0.99. So the gate drops it and the veto keeps YOLOE off it.
  - Starting at 1:00, the window fills while SegFormer still sees some walkway (1:20–1:30), and memory then recovers most of the walkway at 1:28–1:31 (150–170k px per frame). Much of that is then flagged by the Sobel / colour checks (tracked anomalies), so routes stay "no path".
  - In the parking lot (2:10–2:30), memory marks lot asphalt that is below the 0.8 veto.
  - The likely cause is a camera mismatch: SegFormer was fine-tuned on ADE20K web photos from ordinary lenses; Aria is a head-worn fisheye, squashed 4:3 → 512×512.
- **YOLOE is the largest stage** (57 ms of 132 ms mean). The bounding-box version without memory took 106 ms. There were no dropped frames at 2 FPS.
- **Fewer routes than the bounding-box version** (371 against 378), and **more "unsafe" routes than without memory** (49 against 43). The wider walkable area reaches more flagged places.
- **Sidewalk SegFormer calls road is lost.** The veto keeps YOLOE off it, e.g. the brick lane between parked cars on frames 25–27.
- **False obstacle boxes delete matched sidewalk.** On frame 26, a false 492×163 px confirmed box removed 54k px of matched sidewalk.
- **Memory stores appearance, not location.** Sidewalk found in one frame and missed in the next (4.6% of all labelled sidewalk) was mostly unmatched (53%) or not connected to the focus area (24%; the connectivity filter has since been dropped).
- **Good embeddings match road on later surfaces.** Without the veto, memory adds 24 Mpx of wrong pixels, 87% from embeddings of an earlier surface. No forget or cosine rule fixed this; the veto is the only safeguard.
- **The box cut also removes real sidewalk.** On the first 30 frames, 95% of cut pixels were labelled sidewalk lying beyond a confirmed obstacle. Since Nov 27 only pixels inside the boxes are cut.
- **One labelled walk.** All scores come from dataset_flip walk A; the HoloLens footage is unlabelled.
