"""Every tunable value of the sidewalk model, in one place. Edit this file to change the model.

This file is the source of truth. Each model script (sidewalk_system.py, yoloe_expand.py, yoloe_memory.py,
sobel_texture.py, color_difference.py, feature_tracking.py, navigation.py) reads its values from here and keeps them
under its own names (e.g. sobel_texture.THRESHOLD = SOBEL_THRESHOLD). The evaluation scripts import those names, so
they follow this file too. Values quoted in the module docstrings and Test Results/ record what was tested at the
time; they may be out of date once you change a value here.

Command-line flags (e.g. --sobel-threshold 2.6) still override these defaults for a single run.

Pixel sizes assume the live frame size: frames wider than LIVE_W (960) are shrunk to it, so most tuning is for
960x540. If you change LIVE_W, re-check every value given in pixels (windows, erosions, MIN_*_PX, CELL, ...).

Notation in the comments: "Range" is the useful range. "UP" / "DOWN" say what raising / lowering the value does.
Values under "Fixed" are set by a trained model or by maths. Changing them breaks the model or the statistics.
"""

# =====================================================================================================================
# STAGE SWITCHES (sidewalk_system.py / navigation.py command-line defaults)
# Turn whole stages on or off. Each one is also a CLI flag: --no-sobel, --no-color, --no-yoloe, ...
# =====================================================================================================================
SOBEL_ENABLED = True  # Sobel texture check (potholes, cracks, rims). False: no texture flags; faster, misses grey hazards.
COLOR_ENABLED = True  # Colour difference check (cones, racks). False: no colour flags; misses coloured obstacles.
YOLOE_ENABLED = True  # YOLOE expansion of the focus area. False: SegFormer's focus area only (higher precision,
#                       lower recall; on walk A recall drops toward 0.78), and the ~25 ms YOLOE pass is saved.
YOLOE_CUT_ENABLED = True  # Remove YOLOE-added pixels inside confirmed obstacle boxes. False: YOLOE can re-add the
#                           ground under a confirmed obstacle to the focus area. Needs tracking.
YOLOE_MEMORY_ENABLED = True  # Score the last YOLOE_MEMORY_SIZE prompt embeddings with the current one. False: only
#                              this frame's prompt; less sidewalk recovered when the prompt matches weakly or is missing.
YOLOE_MEMORY_GATE = True  # Store only embeddings whose prompt box is big enough and found a match (see
#                           YOLOE_MEMORY_MIN_BOX). False: sliver / failed prompts enter the memory too (more wrong matches).
YOLOE_GATE = "off"  # Run YOLOE only when navigation needs it (test: Test Results/YOLOE Navigation Gate Test Summary.md).
#   "off": every frame (default). "retry": the frame runs without YOLOE first; if its route triggers (no_path,
#   no_destination, unsafe, or a destination in grid row R1, the bottom 35%), the tracker is rolled back and the frame
#   reruns with YOLOE. "previous": YOLOE runs on this frame if the previous frame's route triggered (no rerun).
#   Measured on walk A (live 2 FPS): off 123 ms mean, IoU 0.820, 372 ok routes; retry 112 ms, IoU 0.788, 362 ok;
#   previous 103 ms, IoU 0.783, 354 ok. Not adopted: the frames it skips lose ~0.05 IoU (YOLOE helps even when a
#   route is found), so keep "off" unless speed matters more than recall.
YOLOE_GATE_RULE = "route"  # What triggers YOLOE under a gate. "route": no_path / no_destination / unsafe / R1 destination
#   (the Dec 5 first test). "sufficient": SegFormer's route is missing, does not reach grid row R2, has too little room
#   (YOLOE_GATE_MIN_ROOM) or jumps sideways (YOLOE_GATE_JUMP_M). See Test Results/YOLOE When Needed Test Summary.md.
#   Walk A live 2 FPS (retry, sufficient, room 0.5): hold 2 112 ms mean / 159 p95, YOLOE on 72% of frames, routes
#   69.3 -> 68.5%, R2 55.0 -> 53.5%; jump 0.3 118 / 173 ms, steadiest steering (21.8 -> 19.6 changes/min); with crop,
#   hold 2 and jump 0.3: 112 / 158 ms, routes 68.5%, R2 53.7%. YOLOE always: 123 / 163 ms. SegFormer alone is
#   insufficient on ~59% of walk A frames, so gating saves little there.
YOLOE_GATE_MIN_ROOM = 0.0  # "sufficient" rule: YOLOE runs when less than this share of the user's forward corridor is
#   walkable in R1 or R2 (0: room is not checked). UP: YOLOE more often, more room to plan. DOWN: faster.
YOLOE_GATE_HOLD = 0  # After YOLOE triggers, it also runs on the next N frames without the first pass (retry gate).
#   UP: steadier masks and routes, YOLOE more often. 0: decided frame by frame.
YOLOE_GATE_JUMP_M = 0.0  # "sufficient" rule: YOLOE runs when SegFormer's route steers more than this (metres, ~1 m
#   ahead) away from the last route shown. 0: off. DOWN: steadier steering, YOLOE more often.
YOLOE_CROP_TOP = 264 / 540  # Default (Dec 5): YOLOE runs only on the rows below this share of the frame height, the
#   horizon (keep equal to TRACK_HORIZON_FRAC; navigation never plans above row 275 of 540). Cuts grid rows R3, R4 and the
#   top 10 rows of R2 from YOLOE; SegFormer's sidewalk there is kept. None / 0 (--yoloe-crop-top 0): the whole frame.
#   Smaller input and masks: faster; no YOLOE pixels above it (far-field tracking relies on SegFormer alone).
#   Walk A live with 0.4889: 123 / 163 -> 118 / 152 ms (mean / p95), routes 69.3 -> 68.8%, R2 55.0 -> 53.8%, steadier
#   steering (21.8 -> 21.0 changes/min), IoU 0.820 -> 0.819. YOLOE pass 34.5 -> 30.2 ms (overhead-bound on MPS).
TRACKING_ENABLED = True  # Feature tracking across frames (confirms / dismisses flagged blobs). False: per-frame flags
#                          only; noisier, and navigation is turned off (it needs confirmed obstacles).
NAVIGATION_ENABLED = True  # Route planning. False: obstacle detection only.
PARALLEL_CHECKS = True  # Run the Sobel and colour checks in two threads when both are on (--no-parallel-checks).
#                         Identical output; walk A: 7.6 -> 4.6 ms. False: one after the other (e.g. on a single core).
NAV_SIDE = "right"  # Side-of-street flag: "right" or "left". The destination half the route prefers when nothing blocks it.
FP16 = None  # SegFormer half precision. None: auto (on for mps / cuda, off on CPU). True: force (faster on GPU, ~same
#              masks; not faster on CPU). False: force fp32 (≈2.5x slower on MPS, identical IoU).


# =====================================================================================================================
# sidewalk_system.py: SEGMENTATION (SegFormer) AND FOCUS AREA
# =====================================================================================================================
# ---- Model ----
SEG_MODEL = "nvidia/segformer-b2-finetuned-ade-512-512"  # SegFormer checkpoint (Hugging Face id). Larger variants
#   (b3-b5) are more accurate and slower; B0_MODEL below is the earlier, weaker sidewalk-only model.
SEG_B0_MODEL = "tobiasc/segformer-b0-finetuned-segments-sidewalk"  # earlier default, kept for comparisons only.
SEG_MODEL_IN = 512  # SegFormer input is SEG_MODEL_IN x SEG_MODEL_IN. Range 384-1024. UP: finer masks and better on thin
#   / far sidewalk but inference time grows ~ with pixel count (912x512 gained 3.5 IoU points at 2x time). DOWN: faster,
#   coarser edges, small/far sidewalk lost.

# ---- Confidence gate ----
SEG_MIN_WALK_PROB = 0.8  # A pixel is sidewalk only if the summed softmax of the walkable classes is above this.
#   Range 0-0.95 (0 = margin method: sidewalk wherever a walkable class is the top class). UP: higher precision, lower
#   recall (fewer, safer focus pixels; YOLOE has to recover more). DOWN: more sidewalk, more road / grass leaking in.
#   Walk A: 0 -> P 0.938 / R 0.886; 0.8 -> P 0.975 / R 0.776.

# ---- Classes counted as walkable / road (names must exist in the checkpoint's labels) ----
SEG_WALKABLE_ADE20K = ("sidewalk", "path")  # walkable classes for ADE20K checkpoints (the default). Adding classes
#   (e.g. "floor", "grass") makes more ground walkable; removing "path" drops park paths.
SEG_WALKABLE_SIDEWALK_SEMANTIC = ("flat-sidewalk", "flat-cyclinglane", "flat-parkingdriveway")  # for sidewalk-semantic
#   checkpoints such as SEG_B0_MODEL.
SEG_ROAD_CLASSES = ("road", "flat-road")  # road classes, for SidewalkNavigator.certain_road (diagnostics / evals).

# ---- Focus area ----
FOCUS_CONNECTIVITY = 4  # Connectivity of the largest-region search (4 or 8). 8: regions touching only at corners join,
#   so the focus area can grab diagonal neighbours (e.g. a sidewalk across a crossing corner). 4: stricter, smaller.

# ---- Live input ----
LIVE_W = 960  # Frames wider than this are shrunk to it (INTER_AREA). UP: more detail for the checks, slower checks
#   and tracking; pixel-sized values below were tuned at 960 and would need scaling. DOWN: faster, coarser.
DIR_SOURCE_FPS = 2.0  # Frame rate written to --debug-video for a directory of jpgs (dataset_flip is ~2 FPS). Display only.
VIDEO_FPS_FALLBACK = 30  # Frame rate of --debug-video when the source video does not report one. Display only.

# ---- Fixed: set by SegFormer's training. Do not change. ----
SEG_MEAN = (0.485, 0.456, 0.406)  # ImageNet RGB mean used to normalise the input
SEG_STD = (0.229, 0.224, 0.225)  # ImageNet RGB std


# =====================================================================================================================
# yoloe_expand.py: YOLOE EXPANSION OF THE FOCUS AREA
# =====================================================================================================================
YOLOE_WEIGHTS = "runs/weights/yoloe-v8s-seg.pt"  # YOLOE checkpoint (downloaded here on first use). -v8m / -v8l /
#   -11 variants are more accurate and slower.
YOLOE_IMGSZ = 640  # YOLOE input size (long side, letterboxed). Range 320-1280, multiple of 32. UP: finer masks, finds
#   smaller / farther sidewalk, slower. DOWN: faster, coarser masks.
YOLOE_CONF = 0.05  # YOLOE instances at or above this confidence are added. Range 0.01-0.5. UP: fewer, surer matches
#   (less wrong sidewalk, less recovered; 0.25 was tested and not adopted). DOWN: more matches, more false sidewalk.
YOLOE_VETO_PROB = 0.8  # YOLOE may not add a pixel where SegFormer's non-walkable classes sum above this. Range 0.5-1.0.
#   DOWN: stricter veto (more pixels protected, e.g. road at crossings; less recovered). UP: weaker veto (1.0 = off;
#   before the veto, YOLOE added 0.71 Mpx of road on walk A frames 1-600).
YOLOE_FP16 = False  # YOLOE half precision. Was slower on MPS; may help on CUDA.
YOLOE_BOX_STEP = 4  # Grid cell (px) of the search for the largest rectangle inside the focus area (the prompt box).
#   Range 1-16. UP: faster search, box up to step-1 px smaller on each side. DOWN: tighter box, slower search.
YOLOE_MASK_THRESHOLD = 0.5  # YOLOE mask values above this count as inside an instance. Range 0.3-0.7. UP: thinner
#   instance masks; DOWN: fatter masks that bleed past edges.


# =====================================================================================================================
# yoloe_memory.py: YOLOE EMBEDDING MEMORY (sliding window)
# =====================================================================================================================
YOLOE_MEMORY_SIZE = 8  # Sliding window: how many past prompt embeddings are scored each frame. Range 1-32. UP: older
#   sidewalk looks are remembered (more recovery after the prompt is lost, but old surfaces can match new ones: walk A's
#   kerb embeddings matched the asphalt after a crossing); slightly slower. DOWN: follows the current surface closely.
YOLOE_MEMORY_MIN_BOX = 0.01  # With the gate on, an embedding is stored only if its prompt box covers at least this
#   share of the frame. Range 0-0.1. UP: only big confident prompts stored. DOWN: sliver prompts stored too.
YOLOE_EMBED_DIM = 512  # Fixed: YOLOE's prompt embedding size. Do not change.


# =====================================================================================================================
# sobel_texture.py: SOBEL TEXTURE CHECK (potholes, cracks, manhole rims)
# =====================================================================================================================
# ---- Main tuning ----
SOBEL_WINDOW = (31, 5)  # Sliding-window width, height in px (odd, >= 3) over which edge strength is averaged. Wide
#   and short because perspective flattens ground features. UP: smoother texture, fewer noise flags, small/thin faults
#   diluted. DOWN: catches small faults, more noise flags. Cracks along the path (vertical) may be diluted (untested).
SOBEL_THRESHOLD = 2.45  # A pixel is flagged when its texture is this many spreads above normal for its row. Range
#   ~1.5-4. UP: fewer flags (misses faint cracks). DOWN: more flags (more false flags on clean pavement).
#   Clean walk A sidewalk flagged: 2.3 -> 3.0%, 2.45 -> 2.4%, 2.6 -> 2.0%.

# ---- Reference (what "normal" texture is, learned per frame from the focus area) ----
SOBEL_MIN_REFERENCE_PX = 500  # Fewer clean reference pixels than this: nothing is flagged this frame. UP: no flags on
#   frames with small focus areas (safer, misses more). DOWN: flags from a less reliable reference.
SOBEL_REFERENCE_ERODE = 15  # The reference sample stays this many px inside the focus area (square erosion). UP:
#   reference avoids kerb / edge texture better but needs a bigger focus area. DOWN: edge texture raises "normal".
SOBEL_BAND_ROWS = 20  # Rows per reference band (one median per band, then a curve through them). UP: steadier bands,
#   less row detail. DOWN: more bands, each noisier.
SOBEL_MIN_BAND_PX = 150  # Bands with fewer sample pixels are skipped. UP: only well-filled bands used. DOWN: sparse bands count.
SOBEL_CURVE_DEGREE = 2  # Polynomial degree of the normal-texture curve over rows. Range 1-3. UP: follows the bands more
#   closely, but one faulty band can bend the curve toward itself (hiding its fault). DOWN: stiffer (1 = straight line).
SOBEL_MIN_SPREAD = 0.05  # Floor on the per-row spread, log texture units. UP: very uniform pavement flags less. DOWN:
#   very uniform pavement becomes hypersensitive.

# ---- Texture computation ----
SOBEL_EDGE_ERODE = 5  # Focus-edge pixels (this deep) are left out of the window average, as the focus edge itself is a
#   strong gradient. UP: fewer edge false flags, thin areas lose texture. DOWN: edge gradients leak into windows.
SOBEL_MIN_WEIGHT = 0.02  # Floor on the share of a window inside the focus area (avoids dividing by ~0). Rarely needs
#   changing. UP: windows mostly outside the focus are damped.
SOBEL_LOG_SCALE = 46  # Scales log brightness back to ~0-255. Only rescales the gradient; the threshold is relative, so
#   this barely matters.
SOBEL_KSIZE = 3  # Sobel kernel size (1, 3, 5, 7). UP: smoother gradients, coarse texture only. DOWN (1): sharper, noisier.


# =====================================================================================================================
# color_difference.py: COLOUR DIFFERENCE CHECK (cones, bike racks, coloured objects)
# Score D = sqrt(((a - med_a)/(sigma_a + EPS))^2 + ((b - med_b)/(sigma_b + EPS))^2) in Lab a, b; flagged when D > THRESHOLD.
# =====================================================================================================================
COLOR_WINDOW = 3  # Box blur (px, odd, >= 1) on a, b before scoring; 1 = raw pixels. UP: suppresses JPEG chroma noise
#   and seams, thin objects diluted. DOWN: noisier. Walk A: 3 beat 1, 5, 7, 9 and 11.
COLOR_THRESHOLD = 3.5  # Flag when D is above this. Range ~2-8. UP: fewer flags (misses faint colours). DOWN: more flags
#   (tinted pavement flagged). Read with COLOR_EPS: cut-off is THRESHOLD * (sigma + EPS) Lab units per channel.
COLOR_EPS = 4.0  # Added to each channel's sigma, Lab units (> 0). UP: cut-off nearer a fixed colour distance; less
#   sensitive on uniform pavement. DOWN: on uniform pavement any slight tint flags. Walk A: EPS 1 / T 6 flagged 0.38% of
#   clean sidewalk for 86.6% hazard catch; EPS 4 / T 3.5 flagged 0.09% for 86.0% (best IoU tried).
COLOR_MIN_REFERENCE_PX = 500  # Fewer reference pixels than this: nothing flagged this frame. UP: safer, misses more on
#   small focus areas. DOWN: flags from a less reliable median.
COLOR_MIN_OBJECT_PX = 50  # Flagged blobs smaller than this are dropped. UP: less speckle, small objects lost. DOWN: more
#   small objects and more noise (25 added objects without catching more; 100 lost part of the cone).
COLOR_BLOB_CONNECTIVITY = 8  # Connectivity of flagged blobs (4 or 8). 4: diagonal pixels split blobs, so more blobs fall
#   below MIN_OBJECT_PX.
COLOR_MAD_TO_SD = 1.4826  # Fixed: MAD of a normal distribution times this is its SD. Do not change.


# =====================================================================================================================
# feature_tracking.py: FEATURE TRACKING (confirms flagged blobs across frames)
# =====================================================================================================================
# ---- Confirmation ----
TRACK_FRAMES = 3  # Consecutive matched frames before a track becomes a guaranteed obstacle (also the streak for a
#   vote of weight 1, and the history for the growth check). Range 1-6. UP: fewer false obstacles, slower confirmation
#   (an obstacle must survive more frames). DOWN: faster confirmation, more false obstacles (1 = every blob confirmed).
TRACK_MIN_OBJECT_PX = 50  # Flagged blobs smaller than this are ignored (given back to the sidewalk). Same role as
#   COLOR_MIN_OBJECT_PX. UP: fewer, larger tracks. DOWN: more small tracks and noise.
TRACK_BLOB_CONNECTIVITY = 8  # Connectivity of flagged blobs (4 or 8).
TRACK_SAFE_FRAC = 0.5  # Share of a box that must be (clean) sidewalk: for a lost tentative track to count as safe, for a
#   coasting track to be dropped, and for a non-growing guaranteed track to be discarded. Range 0.2-0.9. UP: obstacles
#   are dismissed less often (more stay, more false obstacles). DOWN: dismissed more readily.
TRACK_MAX_TRACKS = 200  # Memory guard on live tracks; the oldest coasting tentative ones are dropped first.

# ---- Matching (old track box -> this frame's box) ----
TRACK_MATCH_PAD_PX = 4.0  # Fixed padding (px) of the predicted box. UP: more tolerant matching, more wrong matches.
#   DOWN: stricter; jittery boxes lose their track.
TRACK_MATCH_PAD_FRAC = 0.5  # Extra padding as a share of the expected displacement (prediction uncertainty). Range
#   0-1.5. UP: fast-moving (low, near) boxes match more easily, more wrong matches. DOWN: stricter.
TRACK_MIN_OVERLAP = 0.2  # Least shared area, as a share of the smaller box, for a match candidate. Range 0.05-0.8. UP:
#   stricter (boxes that moved more than predicted are lost). DOWN: looser (neighbouring blobs can steal tracks).
TRACK_MIN_SPLIT_PIECES = 2  # This many smaller boxes in a track's predicted area mean it split: streak reset, no vote.
#   UP: splits detected less often. DOWN (1): any smaller overlapping box counts as a split.

# ---- Outliers and direction ----
TRACK_OUTLIER_K = 3.0  # A match is an outlier when its residual is more than this many spreads. Range 2-5. UP: more
#   matches accepted (moving people may confirm). DOWN: stricter, more tracks lost and restarted.
TRACK_MIN_SPREAD_PX = 4.0  # Floor on the outlier spread, px. UP: more tolerant of small jitter. DOWN: stricter.
TRACK_REL_SPREAD = 0.25  # Floor on the spread as a share of the expected displacement. UP: more tolerant for fast-moving
#   boxes. DOWN: stricter.
TRACK_MAX_ANGLE_DEG = 60.0  # Matches further than this from the expected direction are lost. Range 20-90. UP: more
#   tolerant (turning / sway). DOWN: stricter.
TRACK_MIN_DIR_PX = 3.0  # Direction tests are only applied to moves at least this long (shorter ones are noise). UP:
#   more short moves pass untested. DOWN: noisy short moves get rejected.
TRACK_DOWN_ANGLE_DEG = 60.0  # Straight-walk prior: any match or vote must point within this of its cell's straight-walk
#   direction. Range 30-90. UP: tolerates turning / head sway, more wrong matches. DOWN: stricter, more lost tracks
#   when the wearer turns.

# ---- Motion grid (cells with independent motion) ----
TRACK_REGION_FRACS = (0.35, 0.18, 0.09, 0.38)  # Region heights as shares of the frame, bottom up (R1..R4). Must sum to
#   1. More regions = finer motion model, but fewer voters per cell. Must have as many values as TRACK_DEFAULT_BAND_PX.
TRACK_COLUMN_FRACS = (0.25, 0.5, 0.25)  # Column widths as shares of the frame, left to right. Must sum to 1. The
#   navigation destinations use the centre column (index 1), so keep 3 columns unless navigation is adapted.
TRACK_HORIZON_FRAC = 264 / 540  # Horizon row as a share of frame height (also used by navigation for the user's width).
#   UP (horizon lower in the image): user box narrower, side drift larger. DOWN: the opposite. Match it to the camera's
#   tilt: 264/540 is the median focus top on dataset_flip.
TRACK_MIN_BAND_SCALE = 0.02  # Floor on the in-region scale s(y), so a box at the focus top does not divide by ~0.
TRACK_DEFAULT_BAND_PX = (120.0, 11.0, 2.0, 2.0)  # Initial forward motion of each region (R1..R4, bottom up), px per
#   camera frame at the region's bottom edge, used until each cell's first vote. Tuned for ~2 FPS (one walking step per
#   frame); at a live 30 FPS use ~15x smaller. UP: expects faster motion (walking faster / lower FPS). DOWN: slower.

# ---- Motion voting ----
TRACK_MIN_PAIRS = 1  # Votes needed for a cell to update its motion. UP: steadier motion, fewer updates (more cells run
#   on defaults). DOWN can't go below 1.
TRACK_VOTE_BOUND = 1.5  # A cell's vote is held to [1/VOTE_BOUND, VOTE_BOUND] times its default, per frame. Range
#   1.1-3. UP: follows sudden speed changes faster, one wrong vote moves it more. DOWN: steadier, slower to follow.
#   1.5 gave the closest coasting moves on dataset_flip frames 1-23.
TRACK_EDGE_MARGIN_PX = 8  # A voter whose box ends this close to the bottom edge does not vote (its move is clipped). UP:
#   fewer voters near the bottom. DOWN: clipped moves can drag the vote down.
TRACK_EDGE_PREDICTED = True  # Also exclude voters whose predicted box reaches past the bottom edge.


# =====================================================================================================================
# navigation.py: ROUTE PLANNING
# =====================================================================================================================
# ---- Body and camera ----
NAV_USER_WIDTH_M = 0.508  # Wearer's body width in metres (20 in). UP: wider footprint; narrow gaps become impassable.
#   DOWN: routes squeeze through narrower gaps.
NAV_CAMERA_HEIGHT_M = 1.58  # Camera height above ground, metres (--camera-height). Sets the user's pixel width per row.
#   UP: user drawn narrower (routes take tighter gaps). DOWN: drawn wider. Re-calibrate with navigation.py --calibrate.
NAV_PERSON_HEIGHT_M = 1.7  # Calibration only: assumed height of a labelled person. UP: higher estimated camera height.
NAV_CALIB_MIN_BELOW_PX = 26  # Calibration: people whose feet are closer to the horizon than this are skipped (960 wide).
NAV_CALIB_MIN_HEIGHT_PX = 20  # Calibration: people shorter than this in pixels are skipped.
NAV_CALIB_WIDTH = 960  # Calibration works at this frame width (should match LIVE_W).
NAV_DATASET = "data/dataset_flip"  # Default dataset for calibration.

# ---- Planning grid ----
NAV_CELL = 8  # A* node spacing and footprint height, px. Range 4-16. UP: faster planning, coarser routes (narrow gaps
#   missed). DOWN: finer routes, A* time grows ~ with 1/CELL^2.
NAV_MIN_WIDTH_PX = 3.0  # Rows where the user is narrower than this (near the horizon) are not planned. UP: shorter
#   planning range. DOWN: plans further ahead, where the masks are least reliable.
NAV_PATH_WIDTH_FACTOR = 1.5  # Route footprint width in user widths (body + clearance). 1.5 = a quarter width each side.
#   Range 1.0-2.5. UP: more clearance, narrow passages blocked. DOWN: tighter passes, closer to obstacles.
NAV_DEST_REGIONS = 3  # Regions (from the bottom) the centre-column halves are split into for destinations (R1-R3).
NAV_MAX_DEST_TRIES = 12  # Destination rows tried per half, top down, before giving up. UP: more destinations tried
#   (more often a route, slower). DOWN: faster, more no_path.

# ---- Route costs ----
NAV_UNSAFE_WEIGHT = 1000.0  # Step cost per unit share of unsafe footprint (sidewalk outside the focus area). UP: avoids
#   unsafe ground harder (longer detours). DOWN: shorter routes that cut across unsafe ground.
NAV_SIDE_PENALTY = 50.0  # Step cost per unit share on the less clear side of a confirmed obstacle. UP: always passes on
#   the clearer side. DOWN: picks the shorter side more often. 0 = no side preference.
NAV_SIDEWALK_ONLY = True  # The whole route footprint must stay on walkable pixels (holes and road block it). False:
#   routes may cross non-walkable pixels (costed unsafe instead of forbidden).

# ---- Planner choice and the Point C planners (nav_planners.py) ----
NAV_PLANNER = "dp"  # "dp" (nav_planners.py, the default since Dec 5: Point C anywhere safe, toward the last frame's
#   destination B, route centred between obstacles; 2.6 ms vs 7.3 ms, 420 vs 413 routes on walk A), "astar"
#   (navigation.Planner, destinations in the centre-column cells), or "jps", "greedy", "beam", "medial" (tested, not
#   adopted). See Test Results/Navigation Planner Test Summary.md.
NAV_C_MIN_WIDTH_PX = 0.5  # nav_planners: grid rows reach up to where the user is this wide. 0.5 = just below the
#   horizon (no row limit). UP: plans less far ahead. DOWN: no effect below the horizon (the user width is 0 there).
NAV_CLEAR_CAP_WIDTHS = 4.0  # nav_planners: clearance (route centre to unsafe ground, user widths; ~0.5 m each) beyond
#   this earns nothing more. The feasible minimum is NAV_PATH_WIDTH_FACTOR / 2. UP: centres in wider spaces too.
#   DOWN: routes run straighter in wide spaces.
NAV_CLEAR_WEIGHT = 1.0  # nav_planners: route cost per node is NAV_CLEAR_WEIGHT / clearance (user widths). UP: safer,
#   more centred routes, longer detours. DOWN: shorter routes closer to obstacles.
NAV_B_WEIGHT = 4.0  # nav_planners: Point C cost per frame width of pixel distance from B. UP: C sticks to the last
#   destination. DOWN: C follows the safest frontier point.
NAV_SIDE_WEIGHT = 1.0  # nav_planners: Point C cost when C is not on the preferred half. Keep it below the clearance
#   cost of a tighter route so the side never overrides safety. UP: stronger side preference. 0 = none.
NAV_FRONTIER_ROWS = 3  # nav_planners, detours only: C is chosen on this many furthest reachable grid rows (Dec 6: 3,
#   was 1). 1 = as far forward as possible. UP: C steadier near B, but a little nearer.
NAV_C_RULE = "smooth"  # nav_planners: how Point C and the route are picked (late Dec 6). "smooth": one continuous
#   planner that follows the last route (NAV_DEV_WEIGHT, NAV_REF_KEEP_PER_S), centres only near obstacles
#   (NAV_SMOOTH_CLEAR_CAP_WIDTHS), smooths the line and rate-limits the cue (NAV_MAX_LATERAL_RATE, NAV_STRAIGHT_EXIT_M).
#   "straight": straight ahead while it is safe far enough (NAV_STRAIGHT_*), otherwise "b_first". "b_first": closest to B first (feasible nodes only, so still
#   safe), then route clearance, then side. "weighted": the summed score above. A first frame (no B) that cannot go
#   straight uses "weighted".
NAV_STRAIGHT_CLEAR_WIDTH_PX = 45.0  # nav_planners, NAV_C_RULE "straight": straight ahead (the frame centre column) is
#   kept while the padded footprint is safe up to the row where the user is this wide (960-px frames; 45 px is ~8 m on
#   dataset_flip, assuming a ~70 deg phone lens). UP: a shorter clear stretch is enough, so straight is kept more and
#   detours start later. DOWN: needs more clear ground ahead, so detours start earlier.
NAV_STRAIGHT_KEEP_FACTOR = 1.5  # nav_planners "straight": hysteresis. After a straight frame (B on the centre column),
#   staying straight needs clear ground only up to where the user is NAV_STRAIGHT_CLEAR_WIDTH_PX * this wide (nearer).
#   1 = no hysteresis. UP: fewer switches between straight and detour, but detours start later.
NAV_DEV_WEIGHT = 2.0  # nav_planners "smooth": route cost per node per unit of offset from the reference. The offset is
#   in pixels, i.e. a difference in direction (bearing), the same at every distance; one unit is NAV_DEV_UNIT_FRAC of
#   the frame width (~4 deg on dataset_flip); quadratic up to NAV_DEV_SOFT_UNITS, linear beyond. The reference is the
#   last frame's route (straight ahead on a first frame). UP: the direction changes less between frames, but obstacles
#   are passed closer. DOWN: each frame plans more freely.
NAV_DEV_UNIT_FRAC = 0.05  # nav_planners "smooth": one deviation unit, as a share of the frame width (48 px at 960).
NAV_DEV_SOFT_UNITS = 0.5  # nav_planners "smooth": deviation cost is quadratic up to this many units (gentle near the
#   reference), linear beyond (so a needed detour is not over-penalised).
NAV_SMOOTH_CLEAR_WEIGHT = 10.0  # nav_planners "smooth": margin penalty per node: this at the minimum clearance
#   (NAV_PATH_WIDTH_FACTOR / 2), falling quadratically to 0 at NAV_SMOOTH_CLEAR_CAP_WIDTHS. UP: keeps the full margin
#   at more cost of direction. DOWN: follows the last route more closely, passing obstacles nearer.
NAV_REF_KEEP_PER_S = 0.85  # nav_planners "smooth": share of the reference's offset from straight ahead kept per second
#   (0.85 = ~0.98 per 0.1 s; with NAV_REF_RETURN_PX_PER_S). UP: a detour is held longer. DOWN: routes ease back to straight sooner. 1 = never eases.
NAV_REF_RETURN_PX_PER_S = 40.0  # nav_planners "smooth": the reference's offset from straight ahead also shrinks by this
#   many pixels per second (960-wide frames), so it reaches straight ahead instead of stalling between grid columns
#   (8 px). UP: returns to straight sooner.
NAV_SMOOTH_CLEAR_CAP_WIDTHS = 1.25  # nav_planners "smooth": clearance beyond this (user widths, route centre to unsafe
#   ground) earns nothing more, so centring acts only near obstacles. UP: centres in wider spaces too (more wandering).
NAV_TURN_WEIGHT = 2.0  # nav_planners "smooth": route cost per deviation unit (NAV_DEV_UNIT_FRAC of the width) of
#   sideways travel, the same at every row, so an S-bend (twice the sideways travel) costs more than one bend.
#   UP: fewer, gentler bends near the wearer. 0 = off.
NAV_MAX_LATERAL_RATE = 0.3  # nav_planners "smooth": the cue's lateral offset changes by at most this many metres per
#   second, but is always clamped into the safe ground at the look-ahead row. UP: reacts faster. DOWN: smoother.
NAV_STRAIGHT_EXIT_M = 0.10  # nav_planners "smooth": a left/right cue returns to "straight" only below this offset
#   (it starts at NAV_STRAIGHT_M). Equal to NAV_STRAIGHT_M = no hysteresis.
NAV_CAMERA_FPS = 10.0  # Camera rate assumed for the time-based navigation settings when the caller does not set
#   SidewalkNavigator.camera_fps (dataset_flip is 2 FPS; the live simulations set it).
NAV_SMOOTHER = "chaikin"  # nav_planners "smooth": how the dp route is smoothed. "chaikin": corner cutting with a
#   safety check (default). "qp": prototype corridor QP (Apollo-style piecewise jerk; Dec 6 test: fewer zigzags,
#   but less clearance, a jumpier cue on WalkingTours and +1-2 ms, so not adopted; see Smooth Path Algorithms Review).
NAV_QP_REF_WEIGHT = 0.3  # "qp": pull toward the last frame's route. UP: steadier between frames, less centred.
NAV_QP_BEND_WEIGHT = 30.0  # "qp": curvature cost. UP: smoother, cuts further from the dp route (300 broke centring).
NAV_QP_JERK_WEIGHT = 10.0  # "qp": change-of-curvature cost. UP: gentler bends.
NAV_BEAM_K = 8  # nav_planners "beam": sideways positions kept per row. UP: closer to "dp", slower.

# ---- Steering output ----
NAV_LOOKAHEAD_WIDTHS = 2.0  # Steer toward the route point this many user widths (~1 m) ahead. UP: smoother, earlier
#   steering. DOWN: reacts to the nearest bends.
NAV_STRAIGHT_M = 0.15  # Lateral offsets below this (metres) say "straight". UP: fewer left/right cues. DOWN: more cues.


# =====================================================================================================================
# OVERLAY COLOURS AND DEBUG DISPLAY (BGR; display only, no effect on results)
# =====================================================================================================================
KEPT_COLOR = (0, 200, 0)  # kept sidewalk (green)
REJECTED_COLOR = (255, 0, 255)  # Sobel rejections (magenta)
COLOR_REJECTED_COLOR = (0, 255, 255)  # colour rejections (yellow)
YOLOE_BOX_COLOR = (0, 140, 255)  # YOLOE prompt box (orange)
TENTATIVE_COLOR = (0, 230, 230)  # tentative tracks
GUARANTEED_COLOR = (0, 0, 255)  # guaranteed (confirmed) tracks
ROUTE_COLOR = (255, 255, 0)  # swept route footprint
LINE_COLOR = (255, 255, 255)  # route centre line
DEST_COLOR = (255, 0, 255)  # destination marker
WALL_COLOR = (0, 0, 160)  # side walls
