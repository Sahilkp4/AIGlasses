"""Main pipeline: finds the walkable sidewalk in each camera frame, removes hazards from it and plans a route.

Per frame (SidewalkNavigator.process):
  1. Segmentation: SegFormer-B2 (ADE20K, nvidia/segformer-b2-finetuned-ade-512-512) at 512x512, fp16 on a GPU (the
     resize runs on the CPU, the normalisation on the device). A pixel
     is sidewalk only where the summed softmax of the walkable classes (sidewalk, path) is above MIN_WALK_PROB (the
     confidence gate; --min-walk-prob 0 brings back the margin method, top class walkable). The largest connected
     sidewalk region is the focus area.
  2. YOLOE expansion (yoloe_expand.py): recovers sidewalk SegFormer missed; the focus area grows by every match.
  3. Checks: the Sobel texture check (sobel_texture.py) and the colour difference check (color_difference.py) flag
     hazards in the focus area, the holes it encloses and, with navigation on, the user's forward box. They learn their
     references from SegFormer's own sidewalk only, so YOLOE pixels are scored but never teach them. With both on they
     run in two threads (PARALLEL_CHECKS; identical output).
  4. Feature tracking (feature_tracking.py) confirms flagged blobs across frames; YOLOE pixels inside confirmed
     obstacle boxes are then cut (--yoloe-cut).
  5. Refined masks: the focus and sidewalk masks minus everything rejected. Navigation (navigation.py) routes over
     sidewalk | focus around confirmed obstacles, towards the --side half.

One JSON line per frame on stdout. Every tunable value is in model_config.py; command-line flags override it for a run.
--model, --walkable, --model-in and --no-fp16 bring back an earlier front end.
Test history: Test Results/SegFormer Front End Test Summary.md (model, input size, fp16), Focus Model Test Summary.md
(confidence gate, YOLOE choice) and YOLOE System Summary.md (the current focus-area system).

  python3 "AI Glasses Model/sidewalk_system.py" --source walk.mov        # JSON lines on stdout
  python3 "AI Glasses Model/sidewalk_system.py" --source 0               # webcam
  python3 "AI Glasses Model/sidewalk_system.py" --source walk.mov --show           # show the debug panel
  python3 "AI Glasses Model/sidewalk_system.py" --source walk.mov --debug-video panel.mp4
  python3 "AI Glasses Model/sidewalk_system.py" --source walk.mov --no-yoloe        # SegFormer focus area without the YOLOE expansion
  python3 "AI Glasses Model/sidewalk_system.py" --source walk.mov --no-yoloe --no-sobel --no-color   # segmentation only
  python3 "AI Glasses Model/sidewalk_system.py" --source walk.mov --min-walk-prob 0  # margin method instead of the confidence gate
  python3 "AI Glasses Model/sidewalk_system.py" --source walk.mov --no-tracking     # per-frame checks only
  python3 "AI Glasses Model/sidewalk_system.py" --source walk.mov --side left       # route towards the left half
  python3 "AI Glasses Model/sidewalk_system.py" --source walk.mov --no-navigation   # obstacle detection only
  python3 "AI Glasses Model/sidewalk_system.py" --source walk.mov --model tobiasc/segformer-b0-finetuned-segments-sidewalk --no-fp16   # old B0
"""
import argparse
import copy
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from transformers import SegformerForSemanticSegmentation

import os

import color_difference
import model_config as cfg
import navigation
import yoloe_expand
import yoloe_memory
from color_difference import ColorDifference
from feature_tracking import add_tracking_args, draw_tracks, tracker
from sobel_texture import THRESHOLD, WINDOW, SobelTexture, debug_panel
from yoloe_expand import YoloeExpand, confirmed_box_mask, draw_prompt

# Values come from model_config.py (edit them there)
MODEL = cfg.SEG_MODEL  # default checkpoint (ADE20K)
B0_MODEL = cfg.SEG_B0_MODEL  # the earlier default (sidewalk-semantic), for comparisons
SIDEWALK = cfg.SEG_WALKABLE_SIDEWALK_SEMANTIC  # walkable classes of sidewalk-semantic checkpoints
ADE20K_WALKABLE = cfg.SEG_WALKABLE_ADE20K  # walkable classes of ADE20K checkpoints (the default)
ROAD = cfg.SEG_ROAD_CLASSES  # road classes (ADE20K, sidewalk-semantic), for certain_road
MIN_WALK_PROB = cfg.SEG_MIN_WALK_PROB  # confidence gate: sidewalk only where the walkable classes' summed softmax is above this
FOCUS_CONNECTIVITY = cfg.FOCUS_CONNECTIVITY  # connectivity of the largest-region search
PARALLEL_CHECKS = cfg.PARALLEL_CHECKS  # run the Sobel and colour checks in two threads
DIR_SOURCE_FPS = cfg.DIR_SOURCE_FPS  # debug-video frame rate for a jpg directory
VIDEO_FPS_FALLBACK = cfg.VIDEO_FPS_FALLBACK  # debug-video frame rate when the video reports none


def walkable_classes(id2label):
    """The classes counted as sidewalk: SIDEWALK for sidewalk-semantic checkpoints, ADE20K_WALKABLE for ADE20K ones."""
    names = set(id2label.values())
    for classes in (SIDEWALK, ADE20K_WALKABLE):
        if names.issuperset(classes):
            return classes
    raise ValueError("checkpoint has neither the sidewalk-semantic nor the ADE20K walkable classes; pass walkable=")
MODEL_IN = cfg.SEG_MODEL_IN
MEAN = np.array(cfg.SEG_MEAN, np.float32)
STD = np.array(cfg.SEG_STD, np.float32)


LIVE_W = cfg.LIVE_W  # live frames wider than this are shrunk to it before processing


def camera_frame(frame):
    """A camera frame as the live loop hands it to the navigator: shrunk to LIVE_W wide with INTER_AREA if wider."""
    h, w = frame.shape[:2]
    if w > LIVE_W:
        frame = cv2.resize(frame, (LIVE_W, round(LIVE_W * h / w)), interpolation=cv2.INTER_AREA)
    return frame


def model_in(s):
    """--model-in value: "WxH" (e.g. 512x512, 672x384) or "frame" (SegFormer runs at each frame's own size)."""
    if s == "frame":
        return s
    try:
        w, h = (int(v) for v in s.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WxH or frame, got {s!r}")
    return (w, h)


def add_model_in_arg(ap):
    """--model and --model-in, shared with Evaluation and Overlays/simulate_sidewalk.py."""
    ap.add_argument("--model", default=MODEL, help=f"SegFormer checkpoint (default {MODEL})")
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=cfg.FP16,
                    help="run SegFormer in half precision (weights and input; the margin is computed in fp32); default: on "
                         "on a GPU (mps, cuda), off on the CPU")
    ap.add_argument("--walkable", nargs="+", help="class names counted as sidewalk (default: SIDEWALK for sidewalk-semantic "
                                                 "checkpoints, ADE20K_WALKABLE for ADE20K ones)")
    ap.add_argument("--model-in", type=model_in, default=(MODEL_IN, MODEL_IN),
                    help=f"SegFormer input size, WxH or 'frame' for the frame's own size (default {MODEL_IN}x{MODEL_IN})")
    ap.add_argument("--min-walk-prob", type=float, default=MIN_WALK_PROB,
                    help="confidence gate: a pixel is sidewalk only where the walkable classes' summed softmax is above "
                         f"this (bilinearly upsampled from SegFormer's 1/4 output; default {MIN_WALK_PROB}). 0: the "
                         "margin method instead (top class walkable)")


def add_color_args(ap):
    """Command-line options for the colour check, shared with Evaluation and Overlays/simulate_sidewalk.py."""
    ap.add_argument("--color", action=argparse.BooleanOptionalAction, default=cfg.COLOR_ENABLED,
                    help="run the colour difference check")
    ap.add_argument("--color-window", type=int, default=color_difference.WINDOW, help="colour blur size in pixels, odd")
    ap.add_argument("--color-threshold", type=float, default=color_difference.THRESHOLD,
                    help="colour distance D above which a pixel is rejected")


def color_check(args):
    """The colour difference check set on the command line, or None when it is off."""
    return ColorDifference(args.color_window, args.color_threshold) if args.color else None


def add_yoloe_args(ap):
    """Command-line options for the YOLOE expansion, shared with Evaluation and Overlays/simulate_sidewalk.py and navigation.py."""
    ap.add_argument("--yoloe", action=argparse.BooleanOptionalAction, default=cfg.YOLOE_ENABLED,
                    help="expand the focus area with YOLOE (yoloe_expand.py)")
    ap.add_argument("--yoloe-weights", default=yoloe_expand.WEIGHTS,
                    help=f"YOLOE checkpoint (default {yoloe_expand.WEIGHTS}; downloaded on first use)")
    ap.add_argument("--yoloe-conf", type=float, default=yoloe_expand.CONF,
                    help=f"YOLOE instances kept at or above this confidence (default {yoloe_expand.CONF})")
    ap.add_argument("--yoloe-imgsz", type=int, default=yoloe_expand.IMGSZ,
                    help=f"YOLOE input size (default {yoloe_expand.IMGSZ})")
    ap.add_argument("--yoloe-veto-prob", type=float, default=yoloe_expand.VETO_PROB,
                    help="YOLOE (current box and memory) may not add pixels SegFormer gives a non-walkable class above "
                         f"this (default {yoloe_expand.VETO_PROB})")
    ap.add_argument("--yoloe-cut", action=argparse.BooleanOptionalAction, default=cfg.YOLOE_CUT_ENABLED,
                    help="remove YOLOE pixels inside this frame's confirmed obstacle boxes (needs tracking)")
    ap.add_argument("--yoloe-memory", action=argparse.BooleanOptionalAction, default=cfg.YOLOE_MEMORY_ENABLED,
                    help="keep past prompt embeddings and score them with the current one (yoloe_memory.py)")
    ap.add_argument("--yoloe-memory-size", type=int, default=yoloe_memory.SIZE,
                    help="sliding window: the last N stored embeddings (frames with no focus area do not update it)")
    ap.add_argument("--yoloe-memory-gate", action=argparse.BooleanOptionalAction, default=cfg.YOLOE_MEMORY_GATE,
                    help="store only embeddings whose box covers >= 1%% of the frame and whose own class matched")
    ap.add_argument("--yoloe-gate", choices=("off", "retry", "previous"), default=cfg.YOLOE_GATE,
                    help="run YOLOE only when navigation needs it: retry (same frame, rerun) or previous (decided by "
                         "the last frame's route); off runs it every frame")
    ap.add_argument("--yoloe-gate-rule", choices=("route", "sufficient"), default=cfg.YOLOE_GATE_RULE,
                    help="gate trigger: route (no route / unsafe / R1 destination) or sufficient (no route, not reaching "
                         "R2, too little corridor room, or a sideways jump)")
    ap.add_argument("--yoloe-gate-min-room", type=float, default=cfg.YOLOE_GATE_MIN_ROOM,
                    help="sufficient rule: run YOLOE when the walkable share of the forward corridor in R1 or R2 is below this")
    ap.add_argument("--yoloe-gate-hold", type=int, default=cfg.YOLOE_GATE_HOLD,
                    help="retry gate: after a trigger, run YOLOE on the next N frames directly")
    ap.add_argument("--yoloe-gate-jump-m", type=float, default=cfg.YOLOE_GATE_JUMP_M,
                    help="sufficient rule: run YOLOE when SegFormer's route steers this many metres from the last route shown")
    ap.add_argument("--yoloe-crop-top", type=float, default=cfg.YOLOE_CROP_TOP,
                    help="run YOLOE only below this share of the frame height (default: the horizon, 264/540); 0: the whole frame")


def memory_check(args):
    """The YOLOE embedding memory set on the command line, or None."""
    if not getattr(args, "yoloe_memory", False):
        return None
    return yoloe_memory.EmbeddingMemory(args.yoloe_memory_size, args.yoloe_memory_gate)


def yoloe_check(args, device=None):
    """The YOLOE expansion set on the command line, or None when it is off. Runs in fp32 (fp16 was slower on MPS)."""
    if not args.yoloe:
        return None
    return YoloeExpand(args.yoloe_weights, device or args.device, args.yoloe_conf, args.yoloe_cut, args.yoloe_imgsz,
                       memory=memory_check(args), veto_prob=args.yoloe_veto_prob,
                       gate=getattr(args, "yoloe_gate", cfg.YOLOE_GATE),
                       gate_rule=getattr(args, "yoloe_gate_rule", cfg.YOLOE_GATE_RULE),
                       gate_min_room=getattr(args, "yoloe_gate_min_room", cfg.YOLOE_GATE_MIN_ROOM),
                       gate_hold=getattr(args, "yoloe_gate_hold", cfg.YOLOE_GATE_HOLD),
                       gate_jump_m=getattr(args, "yoloe_gate_jump_m", cfg.YOLOE_GATE_JUMP_M),
                       crop_top=getattr(args, "yoloe_crop_top", cfg.YOLOE_CROP_TOP))


class StageClock:
    """Wall time (perf_counter) and CPU time (process_time: every thread of the process) of each pipeline stage, in ms.
    CPU well below wall means the stage mostly waits (on the GPU, or on threads it started); CPU near or above wall
    means it is CPU work."""

    def __init__(self):
        self.wall, self.cpu = {}, {}

    def start(self):
        self._t, self._c = time.perf_counter(), time.process_time()

    def stop(self, name):
        self.wall[name] = 1000 * (time.perf_counter() - self._t)
        self.cpu[name] = 1000 * (time.process_time() - self._c)


class SidewalkNavigator:
    def __init__(self, device=None, sobel=None, color=None, tracker=None, side=None,
                 camera_height=navigation.CAMERA_HEIGHT_M, model_in=(MODEL_IN, MODEL_IN), model=MODEL,
                 walkable=None, fp16=None, yoloe=None, min_walk_prob=MIN_WALK_PROB, parallel_checks=PARALLEL_CHECKS,
                 nav_planner=None):
        self.sobel = sobel  # optional SobelTexture; None runs segmentation only
        self.color = color  # optional ColorDifference
        # with both checks on, run them in two threads (identical output); None runs them one after the other
        self._pool = ThreadPoolExecutor(2) if parallel_checks and sobel and color else None
        self.tracker = tracker  # optional FeatureTracker; keeps state between frames
        self.yoloe = yoloe  # optional YoloeExpand; None keeps SegFormer's focus area
        self.side = side  # side-of-street flag "left" / "right" runs navigation; None leaves it off
        self.camera_height = camera_height
        self.nav_planner = nav_planner or navigation.PLANNER  # "astar" or a nav_planners.py planner
        self._nav_b = None  # navigation memory between frames: navigation.carry() of the last result (Point B, or the
        # "smooth" rule's last route and cue)
        self._nav_index = None  # camera frame index of that result (for dt)
        self.camera_fps = cfg.NAV_CAMERA_FPS  # callers that know the camera rate set it (time-based navigation settings)
        self.model_in = model_in  # SegFormer input (width, height), or "frame" for each frame's own size
        self.last_input_shape = None  # shape of the last pixel_values tensor given to SegFormer (N, C, H, W)
        self.last_logits_shape = None  # and of the logits it returned
        self.min_walk_prob = min_walk_prob or None  # None / 0: margin method; else sidewalk = walkable softmax > it
        self._corridor = None  # the user's forward bounding box, built for the first frame size
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model_name = model
        self.model = SegformerForSemanticSegmentation.from_pretrained(model).to(self.device).eval()
        if fp16 is None:  # fp16 is the default on a GPU; on the CPU it is not faster
            fp16 = str(self.device).startswith(("mps", "cuda"))
        self.dtype = torch.float16 if fp16 else torch.float32
        if fp16:
            self.model = self.model.half()
        names = {v: int(k) for k, v in self.model.config.id2label.items()}
        self.walkable = tuple(walkable) if walkable else walkable_classes(self.model.config.id2label)
        self.sidewalk_ids = [names[n] for n in self.walkable]
        other_ids = [i for i in range(self.model.config.num_labels) if i not in self.sidewalk_ids]
        self._sidewalk_idx = torch.tensor(self.sidewalk_ids, device=self.device)
        self._other_idx = torch.tensor(other_ids, device=self.device)
        self._road_idx = torch.tensor([names[n] for n in ROAD if n in names], device=self.device)
        # normalisation constants on the device: _preprocess uploads the uint8 image and normalises there
        self._mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

    def reset_navigation(self):
        """Forgets the navigation memory (Point B, or the "smooth" rule's last route and cue): a new session starts
        straight ahead."""
        self._nav_b = self._nav_index = None

    def _sync(self):
        """Waits for queued GPU work, so stage timings are not shifted into whichever stage reads results back."""
        if self.device == "mps":
            torch.mps.synchronize()
        elif str(self.device).startswith("cuda"):
            torch.cuda.synchronize()

    def _preprocess(self, frame, size=(MODEL_IN, MODEL_IN)):
        """BGR frame to a normalised RGB tensor of size (width, height) on the device. Only the resize runs on the CPU:
        the uint8 image is uploaded (4x smaller than float32) and the channel swap and normalisation (fp32, then cast
        to the model's dtype) run on the device. Same values as normalising in numpy (identical masks on walk A)."""
        x = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(x).to(self.device).permute(2, 0, 1)[None].flip(1).float()  # BGR -> RGB
        return ((t / 255 - self._mean) / self._std).to(self.dtype)

    def sidewalk_margin(self, logits, size):
        """Best SIDEWALK logit minus best other logit, bilinearly upsampled to size (height, width). Positive where a
        sidewalk class has the top score."""
        logits = logits.float()  # fp16 runs: compare and upsample in fp32
        margin = logits[:, self._sidewalk_idx].amax(1, keepdim=True) - logits[:, self._other_idx].amax(1, keepdim=True)
        return torch.nn.functional.interpolate(margin, size=size, mode="bilinear", align_corners=False)[0, 0]

    def walk_prob(self, logits, size):
        """Summed softmax of the walkable classes, computed at the logits' resolution in fp32 and bilinearly upsampled
        to size (height, width)."""
        p = torch.softmax(logits.float(), 1)[:, self._sidewalk_idx].sum(1, keepdim=True)
        return torch.nn.functional.interpolate(p, size=size, mode="bilinear", align_corners=False)[0, 0]

    @staticmethod
    def class_probs(logits, size, idx, prob):
        """Pixels whose summed softmax over the class ids idx is above prob, at the logits' resolution, nearest-upsampled
        to size (height, width)."""
        p = torch.softmax(logits.float(), 1)[:, idx].sum(1, keepdim=True)
        return torch.nn.functional.interpolate((p > prob).float(), size=size, mode="nearest")[0, 0] > 0

    def veto_mask(self, prob, size):
        """Pixels of the last segment() call that SegFormer is confident are not sidewalk: the non-walkable classes'
        summed softmax > prob. No YOLOE match may add them (yoloe_expand.YoloeExpand.expand)."""
        with torch.no_grad():
            return self.class_probs(self._logits, size, self._other_idx, prob).cpu().numpy()

    def certain_road(self, logits, size, prob):
        """Pixels whose summed softmax over the ROAD classes is above prob."""
        return self.class_probs(logits, size, self._road_idx, prob)

    def segment(self, frame, timing=None, road_prob=None, walk_prob=None, cpu=None):
        """Boolean sidewalk mask at frame resolution (the margin method). timing, if given, receives preprocess_ms,
        inference_ms and postprocess_ms (wall time); cpu, if given, the same keys as CPU time. With road_prob, returns
        (sidewalk mask, certain-road mask, confident-walkable mask) instead; the last is None unless walk_prob is given
        (walkable classes' summed softmax above it)."""
        t0, c0 = time.perf_counter(), time.process_time()
        h, w = frame.shape[:2]
        x = self._preprocess(frame, (w, h) if self.model_in == "frame" else tuple(self.model_in))
        if timing is not None:
            self._sync()
        t1, c1 = time.perf_counter(), time.process_time()
        with torch.no_grad():
            logits = self.model(pixel_values=x).logits
            self._logits = logits  # kept for veto_mask
            self.last_input_shape, self.last_logits_shape = tuple(x.shape), tuple(logits.shape)
            if timing is not None:
                self._sync()
            t2, c2 = time.perf_counter(), time.process_time()
            if self.min_walk_prob is None:
                mask = self.sidewalk_margin(logits, (h, w)) > 0
            else:  # confidence gate: only confidently walkable pixels are sidewalk
                mask = self.walk_prob(logits, (h, w)) > self.min_walk_prob
            road = self.certain_road(logits, (h, w), road_prob) if road_prob is not None else None
            conf = self.class_probs(logits, (h, w), self._sidewalk_idx, walk_prob) if walk_prob is not None else None
        out = mask.cpu().numpy()
        if road is not None:
            out = (out, road.cpu().numpy(), conf.cpu().numpy() if conf is not None else None)
        if timing is not None:
            t3 = time.perf_counter()
            timing.update({"preprocess_ms": 1000 * (t1 - t0), "inference_ms": 1000 * (t2 - t1),
                           "postprocess_ms": 1000 * (t3 - t2)})
        if cpu is not None:
            c3 = time.process_time()
            cpu.update({"preprocess_ms": 1000 * (c1 - c0), "inference_ms": 1000 * (c2 - c1),
                        "postprocess_ms": 1000 * (c3 - c2)})
        return out

    @staticmethod
    def _largest_region(label):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(label.astype(np.uint8), connectivity=FOCUS_CONNECTIVITY)
        if n <= 1:
            return np.zeros_like(label)
        return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

    def _finish(self, frame, frame_index, sidewalk, focus, extra_area, clk, use_yoloe=True, tick=True):
        """The stages after the focus area: YOLOE (when use_yoloe; otherwise its not-run output), the checks, tracking,
        the obstacle cut, refinement and navigation. Stage times go into clk. Returns the result keys (with sidewalk and
        the final focus area); no state but the tracker's and the YOLOE memory's changes, so a pass can be redone after
        restoring the tracker."""
        timing, cpu = clk.wall, clk.cpu
        out = {"sidewalk": sidewalk, "focus": focus}
        if self.yoloe and not use_yoloe:
            out.update(self.yoloe.skip(focus, tick))
        elif self.yoloe:
            clk.start()
            veto = self.veto_mask(self.yoloe.veto_prob, focus.shape)
            out.update(self.yoloe.expand(frame, focus, veto))  # "focus" becomes the expanded focus area (no cut yet)
            focus = out["focus"]
            clk.stop("yoloe_ms")
        if self.sobel and self.color and self._pool is not None:
            # both checks read the same masks and write nothing shared; OpenCV / numpy release the GIL, so they overlap
            clk.start()
            fs = self._pool.submit(self.sobel.verify, frame, sidewalk, focus, extra_area)
            fc = self._pool.submit(self.color.verify, frame, sidewalk, focus, extra_area)
            out.update(fs.result())
            out.update(fc.result())
            # timing_ms holds stages that add up to the latency, so only the wall time of both checks together goes in;
            # each check's own time is still out["sobel_ms"] / out["color_ms"] (measured inside its thread)
            clk.stop("checks_ms")
        else:
            if self.sobel:
                clk.start()
                out.update(self.sobel.verify(frame, sidewalk, focus, extra_area))
                clk.stop("sobel_ms")
            if self.color:
                clk.start()
                out.update(self.color.verify(frame, sidewalk, focus, extra_area))
                clk.stop("color_ms")
        flagged = np.zeros_like(focus)
        for k in ("anomaly", "color_anomaly"):
            if k in out:
                flagged |= out[k]
        if self.tracker and (self.sobel or self.color):
            clk.start()
            out.update(self.tracker.update(sidewalk, focus, flagged, frame_index))
            clk.stop("tracking_ms")
        if self.yoloe and self.yoloe.cut:
            # Obstacle cut: YOLOE pixels inside this frame's confirmed obstacle boxes (needs tracking) are removed;
            # SegFormer's own focus pixels are never cut
            clk.start()
            barrier = confirmed_box_mask(out["tracks"], focus.shape) if "tracks" in out else None
            if barrier is not None and out["yoloe_ran"] and barrier.any():
                candidate = focus
                focus = out["focus"] = out["segformer_focus"] | (out["yoloe_mask"] & ~barrier)
                out["yoloe_cut"] = candidate & ~focus  # YOLOE pixels inside the boxes
            else:
                out["yoloe_cut"] = np.zeros_like(focus)
            clk.stop("yoloe_cut_ms")  # reported every frame
        out["walkable"] = sidewalk | focus  # navigation may route over YOLOE-added pixels
        if self.tracker and (self.sobel or self.color):
            clk.start()
            rejected = out["tracked_anomaly"]
            out.update({"refined_sidewalk": sidewalk & ~rejected, "refined_focus": focus & ~rejected})
            clk.stop("refine_ms")
        elif self.color:
            clk.start()
            rejected = out["color_anomaly"] | out["anomaly"] if self.sobel else out["color_anomaly"]
            out.update({"refined_sidewalk": sidewalk & ~rejected, "refined_focus": focus & ~rejected})
            clk.stop("refine_ms")
        if self.side:
            clk.start()
            last = getattr(self, "_nav_index", None)
            gap = frame_index - last if frame_index is not None and last is not None and frame_index > last else 1
            dt = gap / getattr(self, "camera_fps", cfg.NAV_CAMERA_FPS)
            out["navigation"] = navigation.navigate(out, self.side, self.camera_height, self._nav_b, self.nav_planner,
                                                    dt)
            out["corridor"] = extra_area
            clk.stop("navigation_ms")
        return out

    def process(self, frame, frame_index=None, extra_area=None, shrink=False):
        """frame: BGR image. Returns the sidewalk label mask, the focus area mask (expanded by YOLOE when it is on;
        SegFormer's is then segformer_focus), the walkable mask (sidewalk | focus) and the latency, plus the
        SobelTexture.verify, ColorDifference.verify and FeatureTracker.update results for the stages that are on. The
        refined masks leave out what any stage rejected; with tracking on, that is the tracker's tracked_anomaly.
        frame_index (camera frame number) lets the tracker scale its motion over dropped frames. latency_ms includes
        every stage; timing_ms splits it by stage (wall time) and cpu_ms gives each stage's CPU time (all threads).
        extra_area (optional boolean mask) is scored by the checks in addition to the focus area and its holes. With
        side set, extra_area defaults to the user's forward bounding box (returned as corridor) and navigation.navigate()
        runs last; its result is returned as navigation. shrink: the frame is a raw camera frame, shrunk with
        camera_frame() inside the timed call (stage camera_ms), as the live loop does; the result is at the shrunk size."""
        t0 = time.perf_counter()
        clk = StageClock()
        timing, cpu = clk.wall, clk.cpu
        if shrink:
            clk.start()
            frame = camera_frame(frame)
            clk.stop("camera_ms")
        if self.side and extra_area is None:
            h, w = frame.shape[:2]
            if self._corridor is None or self._corridor.shape != (h, w):
                self._corridor = navigation.user_corridor(h, w, self.camera_height)
            extra_area = self._corridor
        sidewalk = self.segment(frame, timing, cpu=cpu)
        clk.start()
        focus = self._largest_region(sidewalk)
        out = {"sidewalk": sidewalk, "focus": focus}
        clk.stop("masks_ms")
        gate = self.yoloe.gate if self.yoloe and self.side else "off"  # the gate needs navigation's route
        if gate != "off":
            y, H = self.yoloe, focus.shape[0]

            def trigger(nav):
                cov = navigation.corridor_coverage(nav["safe"], extra_area, H) if y.gate_min_room > 0 else None
                return navigation.gate_trigger(nav, H, y.gate_rule, cov, y.gate_min_room, y.last_lateral, y.gate_jump_m)
        if gate == "retry":
            first = None
            if y.hold_left > 0:  # held on after a recent trigger: YOLOE directly, no first pass
                y.hold_left -= 1
                reason = "hold"
                out.update(self._finish(frame, frame_index, sidewalk, focus, extra_area, clk, use_yoloe=True))
            else:
                # same frame: run without YOLOE; if SegFormer's route is not enough, roll the tracker back and rerun
                snapshot = copy.deepcopy(self.tracker.__dict__) if self.tracker else None
                first_clk = StageClock()
                first = self._finish(frame, frame_index, sidewalk, focus, extra_area, first_clk, use_yoloe=False,
                                     tick=False)
                reason = trigger(first["navigation"])
                if reason is None:  # keep the first pass and its stage times
                    if y.memory is not None:
                        y.memory.tick()  # once per frame, as expand() does
                    out.update(first)
                    timing.update(first_clk.wall)
                    cpu.update(first_clk.cpu)
                else:  # discard it: its time stays in the latency as one stage
                    timing["gate_first_pass_ms"] = sum(first_clk.wall.values())
                    cpu["gate_first_pass_ms"] = sum(first_clk.cpu.values())
                    if snapshot is not None:
                        self.tracker.__dict__.clear()
                        self.tracker.__dict__.update(snapshot)
                    out.update(self._finish(frame, frame_index, sidewalk, focus, extra_area, clk, use_yoloe=True))
                    y.hold_left = y.gate_hold
            out["yoloe_gate"] = {"mode": gate, "ran": reason is not None, "reason": reason,
                                 "first_status": first["navigation"]["status"] if first else None,
                                 "first_dest_row": navigation.dest_row(first["navigation"], H) if first else None}
        else:
            use = bool(self.yoloe) and (gate == "off" or self.yoloe.gate_next)
            out.update(self._finish(frame, frame_index, sidewalk, focus, extra_area, clk, use_yoloe=use))
            if gate == "previous":  # decided by the last frame's route: this frame's route sets the next frame's
                reason = trigger(out["navigation"])
                out["yoloe_gate"] = {"mode": gate, "ran": use, "reason": reason,
                                     "first_status": out["navigation"]["status"],
                                     "first_dest_row": navigation.dest_row(out["navigation"], H)}
                y.gate_next = reason is not None
        if self.side:  # the next frame's memory: this frame's carry() (a discarded gate pass never sets it)
            self._nav_b = navigation.carry(out["navigation"])
            self._nav_index = frame_index
        if gate != "off" and out["navigation"]["destination"] is not None:
            y.last_lateral = out["navigation"].get("lateral_m")  # the last route shown (for the jump trigger)
        out["latency_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        out["timing_ms"] = {k: round(v, 2) for k, v in timing.items()}  # wall time per stage, measured around each call
        out["cpu_ms"] = {k: round(v, 2) for k, v in cpu.items()}  # CPU time per stage (all threads)
        if shrink:
            out["shrunk_frame"] = frame  # the shrunk frame the result belongs to
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file, camera index or directory of jpgs")
    ap.add_argument("--first", type=int, default=1, help="first frame of a jpg directory, 1-based")
    ap.add_argument("--last", type=int, default=0, help="last frame of a jpg directory, inclusive (0: all)")
    ap.add_argument("--device")
    ap.add_argument("--sobel", action=argparse.BooleanOptionalAction, default=cfg.SOBEL_ENABLED, help="run the Sobel texture check")
    ap.add_argument("--sobel-window", type=int, nargs=2, default=WINDOW, metavar=("W", "H"), help="sliding-window width and height in pixels, odd")
    ap.add_argument("--sobel-threshold", type=float, default=THRESHOLD, help="spreads above normal texture before a pixel is rejected")
    ap.add_argument("--parallel-checks", action=argparse.BooleanOptionalAction, default=PARALLEL_CHECKS,
                    help="run the Sobel and colour checks in two threads (identical output)")
    add_model_in_arg(ap)
    add_color_args(ap)
    add_tracking_args(ap)
    add_yoloe_args(ap)
    ap.add_argument("--navigation", action=argparse.BooleanOptionalAction, default=cfg.NAVIGATION_ENABLED,
                    help="plan the route to the destination (needs --sobel or --color and --tracking)")
    ap.add_argument("--side", choices=("left", "right"), default=cfg.NAV_SIDE, help="side-of-street flag for navigation")
    ap.add_argument("--nav-planner", default=navigation.PLANNER, choices=("astar", "dp", "jps", "greedy", "beam", "medial"),
                    help="route planner: astar (centre-column destinations) or a nav_planners.py planner (Point C anywhere safe)")
    ap.add_argument("--camera-height", type=float, default=navigation.CAMERA_HEIGHT_M,
                    help="camera height above ground in metres, for the user's 20 in width")
    ap.add_argument("--show", action="store_true", help="show the debug panel live, q quits (needs --sobel or --color)")
    ap.add_argument("--debug-video", help="write the debug panel to this mp4 (needs --sobel or --color)")
    args = ap.parse_args()
    if (args.show or args.debug_video) and not (args.sobel or args.color):
        ap.error("--show and --debug-video need --sobel or --color")
    track = tracker(args)
    nav = SidewalkNavigator(args.device, SobelTexture(args.sobel_window, args.sobel_threshold) if args.sobel else None,
                            color_check(args), track, side=args.side if args.navigation and track else None,
                            camera_height=args.camera_height, model_in=args.model_in, model=args.model,
                            walkable=args.walkable, fp16=args.fp16, yoloe=yoloe_check(args),
                            min_walk_prob=args.min_walk_prob, parallel_checks=args.parallel_checks,
                            nav_planner=args.nav_planner)
    writer = None
    is_dir = os.path.isdir(args.source)
    fps = DIR_SOURCE_FPS  # dataset_flip frames are about one walking step apart (simulate_sidewalk.FPS)
    if not is_dir:
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
        fps = cap.get(cv2.CAP_PROP_FPS) or VIDEO_FPS_FALLBACK
        cap.release()
    for i, frame in navigation.frames_from(args.source, args.first, args.last):
        frame = camera_frame(frame)
        r = nav.process(frame, i)
        line = {"frame": i + 1 if is_dir else i, "focus_frac": round(float(r["focus"].mean()), 3), "latency_ms": r["latency_ms"]}
        if args.yoloe:
            line.update({"yoloe_added_frac": round(float((r["focus"] & ~r["segformer_focus"]).mean()), 3),
                         "yoloe_instances": len(r["yoloe_conf"]), "yoloe_conf": r["yoloe_conf"][:5],
                         "yoloe_ms": round(r["timing_ms"]["yoloe_ms"], 1)})
        if args.sobel:
            line.update({"anomaly_frac": round(float(r["anomaly"].mean()), 3), "sobel_ms": r["sobel_ms"]})
        if args.color:
            line.update({"color_frac": round(float(r["color_anomaly"].mean()), 3),
                         "color_objects": len(r["color_objects"]), "color_ms": r["color_ms"]})
        if "tracks" in r:
            line.update({"tracks": len(r["tracks"]), "guaranteed": sum(t["state"] == "guaranteed" for t in r["tracks"]),
                         "coasting": sum(t["coasting"] for t in r["tracks"]), "split": len(r["track_split"]),
                         "tracked_frac": round(float(r["tracked_anomaly"].mean()), 3), "tracking_ms": r["tracking_ms"]})
        if "navigation" in r:
            line["navigation"] = navigation.json_fields(r["navigation"])
        print(json.dumps(line, separators=(",", ":")), flush=True)
        if args.show or args.debug_video:
            panel = (color_difference.debug_panel if args.color else debug_panel)(frame, r["sidewalk"], r)
            if "tracks" in r:  # on the bottom-right tile, which is the frame at half size
                h, w = frame.shape[:2]
                draw_tracks(panel, r, (w // 2) / w, (w // 2, h // 2))
            if args.yoloe:
                h, w = frame.shape[:2]
                draw_prompt(panel, r, (w // 2) / w, (w // 2, h // 2))
            if args.debug_video:
                if writer is None:
                    size = (panel.shape[1], panel.shape[0])
                    writer = cv2.VideoWriter(args.debug_video, cv2.VideoWriter_fourcc(*"avc1"),
                                             fps, size)
                writer.write(panel)
            if args.show:
                cv2.imshow("debug", panel)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    if writer is not None:
        writer.release()


if __name__ == "__main__":
    sys.exit(main())
