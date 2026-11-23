"""Sidewalk focus area: segments each frame and marks the largest connected region labelled sidewalk.

Segmentation: nvidia/segformer-b2-finetuned-ade-512-512 (SegFormer-B2 trained on ADE20K by the paper's authors) in
half precision on a GPU, input 512x512. A pixel is walkable only when SegFormer is confident: the summed softmax of the
ADE20K_WALKABLE classes (sidewalk, path), computed in fp32 at the model's 1/4 output resolution and bilinearly
upsampled to the frame, is above MIN_WALK_PROB (0.8; --min-walk-prob). Pixels below it are not sidewalk and never in
the focus area (confidence gate, adopted 2026-11-22, Test Results/Focus Model Test Summary.md: on dataset_flip walk A
it raises focus precision from 0.938 to 0.975 and lowers recall from 0.886 to 0.776; the YOLOE expansion recovers part
of what it drops). --min-walk-prob 0 brings back the margin method: the best walkable logit minus the best other
logit, bilinearly upsampled and kept where positive (the same decision as argmax at each output cell;
eval_segformer_input.py). The focus mask itself never includes non-walkable pixels. The checks also score the holes it
encloses, and learn their references from walkable pixels only; the refined masks are always the focus or sidewalk
mask minus rejections.

Why this front end (HoloLens 2 window 1:30-2:30 and dataset_flip walk A, Nov 2026):
  - ADE20K B2 against the earlier tobiasc/segformer-b0-finetuned-segments-sidewalk (B0_MODEL): dataset_flip focus IoU
    0.83 vs 0.67; on the HoloLens walkway, which B0 labels road, a route in 18-20% of frames vs 4%.
  - 512x512 against 912x512 (aspect kept): 912 gains 3.5 IoU points on dataset_flip but nothing on the blurrier
    HoloLens video, at twice the inference time.
  - fp16 against fp32: identical dataset_flip IoU, 0.03% of mask pixels differ, inference 124 -> 50 ms (MPS); live at
    20 FPS 12 Hz and 24% dropped vs 6.5 Hz and 60%. On a CPU fp16 is not faster, so it is only on by default on a GPU.
  - ADE20K has no cycling-lane class: shared bike lanes are not walkable. The HoloLens results are not scored against
    labels yet. The pixel-tuned checks were tuned on B0 masks.
--model, --walkable, --model-in and --no-fp16 bring back any earlier front end, e.g. --model tobiasc/segformer-b0-finetuned-segments-sidewalk --no-fp16.

YOLOE expansion (yoloe_expand.py, on by default) recovers sidewalk SegFormer missed. YOLOE-v8-S (ultralytics
yoloe-v8s-seg.pt) is given the focus area's bounding box as a visual prompt and segments every region in the frame that
matches it; instances with confidence >= yoloe_expand.CONF are kept, in any grid cell. The focus area grows by the
YOLOE pixels 4-connected to it; the checks and tracking run on that, and the expansion is then rebuilt with this frame's
confirmed obstacle boxes as barriers (YOLOE pixels reachable only through one are dropped). Every later stage runs on
the expanded focus area. The sidewalk mask stays SegFormer's: the
checks learn their references from focus & sidewalk, so YOLOE-added pixels are scored but never feed a reference, while
navigation may route over them (the "walkable" mask, sidewalk | focus). The --yoloe-* options change or switch off each
step (add_yoloe_args). YOLOE replaced the SAM 2 expansion (sam_expand_RETIRED.py) after the focus model tests
(eval_focus_models.py, Test Results/Focus Model Test Summary.md).

The Sobel texture check (sobel_texture.py) and the colour difference check (color_difference.py) are on by default,
followed by feature tracking (feature_tracking.py), which links their flagged blobs across frames, and navigation
(navigation.py), which plans a route for the wearer's body to a destination on their side of the street (--side,
right by default) around confirmed obstacles. With navigation on, the checks also score the user's forward bounding
box (navigation.user_corridor).
The earlier GMM colour check is retired (gmm_color_RETIRED.py) and is not used.

  python3 sidewalk_system.py --source walk.mov        # JSON lines on stdout
  python3 sidewalk_system.py --source 0               # webcam
  python3 sidewalk_system.py --source walk.mov --show           # show the debug panel
  python3 sidewalk_system.py --source walk.mov --debug-video panel.mp4
  python3 sidewalk_system.py --source walk.mov --no-yoloe        # SegFormer focus area without the YOLOE expansion
  python3 sidewalk_system.py --source walk.mov --no-yoloe --no-sobel --no-color   # segmentation only
  python3 sidewalk_system.py --source walk.mov --min-walk-prob 0  # margin method instead of the confidence gate
  python3 sidewalk_system.py --source walk.mov --no-tracking --track-frames 3   # per-frame checks only
  python3 sidewalk_system.py --source walk.mov --side left       # route towards the left half
  python3 sidewalk_system.py --source walk.mov --no-navigation   # obstacle detection only
  python3 sidewalk_system.py --source walk.mov --model tobiasc/segformer-b0-finetuned-segments-sidewalk --no-fp16   # old B0
"""
import argparse
import json
import sys
import time

import cv2
import numpy as np
import torch
from transformers import SegformerForSemanticSegmentation

import os

import color_difference
import navigation
import yoloe_expand
from color_difference import ColorDifference
from feature_tracking import add_tracking_args, draw_tracks, tracker
from sobel_texture import THRESHOLD, WINDOW, SobelTexture, debug_panel
from yoloe_expand import YoloeExpand, confirmed_box_mask, draw_prompt, grow

MODEL = "nvidia/segformer-b2-finetuned-ade-512-512"  # default checkpoint (ADE20K)
B0_MODEL = "tobiasc/segformer-b0-finetuned-segments-sidewalk"  # the earlier default (sidewalk-semantic), for comparisons
SIDEWALK = ("flat-sidewalk", "flat-cyclinglane", "flat-parkingdriveway")  # walkable classes of sidewalk-semantic checkpoints
ADE20K_WALKABLE = ("sidewalk", "path")  # walkable classes of ADE20K checkpoints (the default)
ROAD = ("road", "flat-road")  # road classes (ADE20K, sidewalk-semantic), for certain_road
MIN_WALK_PROB = 0.8  # confidence gate: sidewalk only where the walkable classes' summed softmax is above this


def walkable_classes(id2label):
    """The classes counted as sidewalk: SIDEWALK for sidewalk-semantic checkpoints, ADE20K_WALKABLE for ADE20K ones."""
    names = set(id2label.values())
    for classes in (SIDEWALK, ADE20K_WALKABLE):
        if names.issuperset(classes):
            return classes
    raise ValueError("checkpoint has neither the sidewalk-semantic nor the ADE20K walkable classes; pass walkable=")
MODEL_IN = 512
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


LIVE_W = 960  # live frames wider than this are shrunk to it before processing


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
    """--model and --model-in, shared with simulate_sidewalk.py."""
    ap.add_argument("--model", default=MODEL, help=f"SegFormer checkpoint (default {MODEL})")
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None,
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
    """Command-line options for the colour check, shared with simulate_sidewalk.py."""
    ap.add_argument("--color", action=argparse.BooleanOptionalAction, default=True,
                    help="run the colour difference check")
    ap.add_argument("--color-window", type=int, default=color_difference.WINDOW, help="colour blur size in pixels, odd")
    ap.add_argument("--color-threshold", type=float, default=color_difference.THRESHOLD,
                    help="colour distance D above which a pixel is rejected")


def color_check(args):
    """The colour difference check set on the command line, or None when it is off."""
    return ColorDifference(args.color_window, args.color_threshold) if args.color else None


def add_yoloe_args(ap):
    """Command-line options for the YOLOE expansion, shared with simulate_sidewalk.py and navigation.py."""
    ap.add_argument("--yoloe", action=argparse.BooleanOptionalAction, default=True,
                    help="expand the focus area with YOLOE (yoloe_expand.py)")
    ap.add_argument("--yoloe-weights", default=yoloe_expand.WEIGHTS,
                    help=f"YOLOE checkpoint (default {yoloe_expand.WEIGHTS}; downloaded on first use)")
    ap.add_argument("--yoloe-conf", type=float, default=yoloe_expand.CONF,
                    help=f"YOLOE instances kept at or above this confidence (default {yoloe_expand.CONF})")
    ap.add_argument("--yoloe-box", choices=("focus", "inside"), default=yoloe_expand.BOX,
                    help="visual-prompt box: 'focus' (default) the focus area's bounding rectangle; 'inside' the largest "
                         "rectangle lying entirely inside it (yoloe_expand.inscribed_box)")
    ap.add_argument("--yoloe-keep-zone", choices=("cells", "columns", "none"), default=yoloe_expand.KEEP_ZONE or "none",
                    help="keep YOLOE's mask only in feature-tracking grid cells or columns that already contain focus "
                         "area (yoloe_expand.focus_zone); none (default): any grid cell")
    ap.add_argument("--yoloe-cut", choices=yoloe_expand.CUTS + ("none",), default=yoloe_expand.CUT,
                    help="barrier that cuts YOLOE pixels off the focus area: 'boxes' (default) every pixel in a "
                         "confirmed obstacle box (needs tracking); 'box-flags' the Sobel / colour flags inside those "
                         "boxes; 'flags' every Sobel / colour flag (the earlier logic); none: no cut")
    ap.add_argument("--yoloe-imgsz", type=int, default=yoloe_expand.IMGSZ,
                    help=f"YOLOE input size (default {yoloe_expand.IMGSZ})")


def yoloe_check(args, device=None):
    """The YOLOE expansion set on the command line, or None when it is off. Runs in fp32 (fp16 was slower on MPS)."""
    if not args.yoloe:
        return None
    return YoloeExpand(args.yoloe_weights, device or args.device, args.yoloe_conf, args.yoloe_box,
                       None if args.yoloe_keep_zone == "none" else args.yoloe_keep_zone,
                       None if args.yoloe_cut == "none" else args.yoloe_cut, args.yoloe_imgsz)


class SidewalkNavigator:
    def __init__(self, device=None, sobel=None, color=None, tracker=None, side=None,
                 camera_height=navigation.CAMERA_HEIGHT_M, model_in=(MODEL_IN, MODEL_IN), model=MODEL,
                 walkable=None, fp16=None, yoloe=None, min_walk_prob=MIN_WALK_PROB):
        self.sobel = sobel  # optional SobelTexture; None runs segmentation only
        self.color = color  # optional ColorDifference
        self.tracker = tracker  # optional FeatureTracker; keeps state between frames
        self.yoloe = yoloe  # optional YoloeExpand; None keeps SegFormer's focus area
        self.side = side  # side-of-street flag "left" / "right" runs navigation; None leaves it off
        self.camera_height = camera_height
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

    def _sync(self):
        """Waits for queued GPU work, so stage timings are not shifted into whichever stage reads results back."""
        if self.device == "mps":
            torch.mps.synchronize()
        elif str(self.device).startswith("cuda"):
            torch.cuda.synchronize()

    def _preprocess(self, frame, size=(MODEL_IN, MODEL_IN)):
        """BGR frame to a normalised RGB tensor of size (width, height) on the device."""
        x = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        x = (x.astype(np.float32) / 255 - MEAN) / STD
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)[None])).to(self.device, self.dtype)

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

    def certain_road(self, logits, size, prob):
        """Pixels whose summed softmax over the ROAD classes is above prob."""
        return self.class_probs(logits, size, self._road_idx, prob)

    def segment(self, frame, timing=None, road_prob=None, walk_prob=None):
        """Boolean sidewalk mask at frame resolution (the margin method). timing, if given, receives preprocess_ms,
        inference_ms and postprocess_ms. With road_prob, returns (sidewalk mask, certain-road mask, confident-walkable
        mask) instead; the last is None unless walk_prob is given (walkable classes' summed softmax above it)."""
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        x = self._preprocess(frame, (w, h) if self.model_in == "frame" else tuple(self.model_in))
        if timing is not None:
            self._sync()
        t1 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(pixel_values=x).logits
            self.last_input_shape, self.last_logits_shape = tuple(x.shape), tuple(logits.shape)
            if timing is not None:
                self._sync()
            t2 = time.perf_counter()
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
        return out

    @staticmethod
    def _largest_region(label):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(label.astype(np.uint8), connectivity=4)
        if n <= 1:
            return np.zeros_like(label)
        return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

    def process(self, frame, frame_index=None, extra_area=None):
        """frame: BGR image. Returns the sidewalk label mask, the focus area mask (expanded by YOLOE when it is on;
        SegFormer's is then segformer_focus), the walkable mask (sidewalk | focus) and the latency, plus the
        SobelTexture.verify, ColorDifference.verify and FeatureTracker.update results for the stages that are on. The
        refined masks leave out what any stage rejected; with tracking on, that is the tracker's tracked_anomaly.
        frame_index (camera frame number) lets the tracker scale its motion over dropped frames. latency_ms includes
        every stage; timing_ms splits it by stage. extra_area (optional boolean mask) is scored by the checks in
        addition to the focus area and its holes. With side set, extra_area defaults to the user's forward bounding box
        (returned as corridor) and navigation.navigate() runs last; its result is returned as navigation."""
        t0 = time.perf_counter()
        timing = {}
        if self.side and extra_area is None:
            h, w = frame.shape[:2]
            if self._corridor is None or self._corridor.shape != (h, w):
                self._corridor = navigation.user_corridor(h, w, self.camera_height)
            extra_area = self._corridor
        sidewalk = self.segment(frame, timing)
        t = time.perf_counter()
        focus = self._largest_region(sidewalk)
        out = {"sidewalk": sidewalk, "focus": focus}
        timing["masks_ms"] = 1000 * (time.perf_counter() - t)
        if self.yoloe:
            t = time.perf_counter()
            out.update(self.yoloe.expand(frame, focus))  # "focus" becomes the expanded focus area (no cut yet)
            focus = out["focus"]
            timing["yoloe_ms"] = 1000 * (time.perf_counter() - t)
        if self.sobel:
            t = time.perf_counter()
            out.update(self.sobel.verify(frame, sidewalk, focus, extra_area))
            timing["sobel_ms"] = 1000 * (time.perf_counter() - t)
        if self.color:
            t = time.perf_counter()
            out.update(self.color.verify(frame, sidewalk, focus, extra_area))
            timing["color_ms"] = 1000 * (time.perf_counter() - t)
        flagged = np.zeros_like(focus)
        for k in ("anomaly", "color_anomaly"):
            if k in out:
                flagged |= out[k]
        if self.tracker and (self.sobel or self.color):
            t = time.perf_counter()
            out.update(self.tracker.update(sidewalk, focus, flagged, frame_index))
            timing["tracking_ms"] = 1000 * (time.perf_counter() - t)
        if self.yoloe and self.yoloe.cut:
            # Obstacle cut: the expansion is rebuilt with a barrier, so YOLOE pixels joined to the focus area only
            # through it are dropped. "boxes": every pixel in a confirmed obstacle box of this frame (needs tracking);
            # "box-flags": the Sobel / colour flags inside those boxes; "flags": every flag.
            t = time.perf_counter()
            barrier = None
            if self.yoloe.cut == "flags":
                barrier = flagged
            elif "tracks" in out:
                barrier = confirmed_box_mask(out["tracks"], focus.shape)
                if self.yoloe.cut == "box-flags":
                    barrier &= flagged
            if barrier is not None and out["yoloe_ran"] and barrier.any():
                candidate = focus
                focus = out["focus"] = grow(out["segformer_focus"], out["yoloe_mask"], barrier & candidate)
                out["yoloe_cut"] = candidate & ~focus  # YOLOE pixels the barrier cut off
            else:
                out["yoloe_cut"] = np.zeros_like(focus)
            timing["yoloe_cut_ms"] = 1000 * (time.perf_counter() - t)  # reported every frame
        out["walkable"] = sidewalk | focus  # navigation may route over YOLOE-added pixels
        if self.tracker and (self.sobel or self.color):
            t = time.perf_counter()
            rejected = out["tracked_anomaly"]
            out.update({"refined_sidewalk": sidewalk & ~rejected, "refined_focus": focus & ~rejected})
            timing["refine_ms"] = 1000 * (time.perf_counter() - t)
        elif self.color:
            t = time.perf_counter()
            rejected = out["color_anomaly"] | out["anomaly"] if self.sobel else out["color_anomaly"]
            out.update({"refined_sidewalk": sidewalk & ~rejected, "refined_focus": focus & ~rejected})
            timing["refine_ms"] = 1000 * (time.perf_counter() - t)
        if self.side:
            t = time.perf_counter()
            out["navigation"] = navigation.navigate(out, self.side, self.camera_height)
            out["corridor"] = extra_area
            timing["navigation_ms"] = 1000 * (time.perf_counter() - t)
        out["latency_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        out["timing_ms"] = {k: round(v, 2) for k, v in timing.items()}  # per stage, measured around each call
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file, camera index or directory of jpgs")
    ap.add_argument("--first", type=int, default=1, help="first frame of a jpg directory, 1-based")
    ap.add_argument("--last", type=int, default=0, help="last frame of a jpg directory, inclusive (0: all)")
    ap.add_argument("--device")
    ap.add_argument("--sobel", action=argparse.BooleanOptionalAction, default=True, help="run the Sobel texture check")
    ap.add_argument("--sobel-window", type=int, nargs=2, default=WINDOW, metavar=("W", "H"), help="sliding-window width and height in pixels, odd")
    ap.add_argument("--sobel-threshold", type=float, default=THRESHOLD, help="spreads above normal texture before a pixel is rejected")
    add_model_in_arg(ap)
    add_color_args(ap)
    add_tracking_args(ap)
    add_yoloe_args(ap)
    ap.add_argument("--navigation", action=argparse.BooleanOptionalAction, default=True,
                    help="plan the route to the destination (needs --sobel or --color and --tracking)")
    ap.add_argument("--side", choices=("left", "right"), default="right", help="side-of-street flag for navigation")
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
                            min_walk_prob=args.min_walk_prob)
    writer = None
    is_dir = os.path.isdir(args.source)
    fps = 2.0  # dataset_flip frames are about one walking step apart (simulate_sidewalk.FPS)
    if not is_dir:
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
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
