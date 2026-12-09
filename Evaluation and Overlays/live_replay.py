"""Shared live replay: the camera, the live loop and the performance metrics used by every script that plays frames as a
live camera (simulate_sidewalk.py, compare_front_ends.py, compare_aria.py and the render_* scripts with --live).

The live loop (run_live) behaves like the model running on the glasses:
  - Frames arrive on a wall clock at the camera rate (--fps). The model always takes the newest frame that has arrived;
    frames that arrive while it is busy are dropped. Between frames it sleeps, so the hardware idles as it would live
    (on a Mac this idle slowdown is large: Test Results/Runtime Optimization Test Summary.md).
  - The tracker gets the camera frame number of each processed frame, so motion is scaled over drops and skipped frames.
  - Simulation bookkeeping (packing masks for scoring, drawing overlay panels) runs with the camera clock paused: it
    costs nothing on the glasses, so it is kept out of latency, drops and result age, and reported as sim_overhead_ms.
  - With --camera-res wider than the live size (sidewalk_system.LIVE_W), the shrink to the live size runs inside the
    timed call (stage camera_ms), as the live loop does it. Frames are stored at the camera resolution with the live
    image path (full decode, INTER_AREA).

Camera options (add_camera_args):
  --fps F               camera rate. dataset_flip was captured at about 2 FPS (one walking step apart), so F must
                        divide 2 (2, 1, 0.5, ...): every 2/F-th frame is kept and the tracker's per-frame motion is
                        scaled up to match. Faster cameras need a video source (HoloLens 30 FPS, Aria 10 FPS), where F
                        must divide the video's rate.
  --playback-speed S    releases the same frames S times faster (load test). The walk is then S times faster than a
                        real walk, so the tracker and the frame gaps no longer match real motion: a warning is printed.
  --camera-res WxH      frame size the camera delivers (default: the live size, 960 wide; no shrink cost).
  --capture-latency-ms  fixed sensor + transfer delay before a frame is available (default 0).
  --display-latency-ms  fixed delay from result to display, added to capture-to-display only (default 0).
  --back-to-back        no clock: every frame is processed as soon as the last one ends (no idle, no drops). The
                        compute-bound benchmark; live scores then equal per-frame scores.
  --latency-target-ms   latency budget reported as a pass rate (default 100).

Metrics (performance_summary, hardware_profile): latency distribution, deadline misses, capture-to-result and
capture-to-display, display freshness, throughput and drops, duty cycle, per-stage wall and CPU time (CPU well below
wall = waiting on the GPU), the YOLOE split (box / pass / merge), GFLOPs and parameters per network and the achieved
TFLOP/s, cold start, drift (throttling), CPU load, RSS and GPU memory, and the machine and its power state.
Not modelled: energy (needs root-only power counters), and the real sensor and display pipeline beyond the two fixed
latency offsets.

Scripts that score per-frame quality without timing (eval_sidewalk.py, eval_color_difference.py, eval_segformer_*,
eval_yoloe_*, eval_targets.py) stay offline on purpose: a frame rate does not apply to them.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir, "AI Glasses Model"))
import argparse
import os
import platform
import resource
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

import bench_env
import sidewalk_system
from feature_tracking import DEFAULT_BAND_PX

DATASET_FPS = 2.0  # dataset_flip frames are about one walking step apart: ~1.1 m near frames 20-22, typically ~0.7 m
WARMUP = 10  # frames processed before each walk (then the tracker and YOLOE memory are reset)
RSS_UNIT = 2 ** 20 if sys.platform == "darwin" else 2 ** 10  # ru_maxrss is bytes on macOS, KiB on Linux
DRIFT_SHARE = 0.2  # drift: mean latency of the first and last 20% of processed frames
WAIT_SHARE = 0.5  # a stage whose CPU time is under half its wall time is reported as mostly waiting (GPU / threads)
CPU_SHARE = 0.8   # ... from half to 80%: mixed. A GPU wait can spin on the CPU (MPS synchronise does), so a GPU-bound
                  # stage can show more CPU time than the GPU work it waits for: read the ratio, not only the label


# ---------------------------------------------------------------------------------------------------------------------
# camera options
# ---------------------------------------------------------------------------------------------------------------------
def resolution(s):
    """--camera-res value: WxH."""
    try:
        w, h = (int(v) for v in s.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WxH, got {s!r}")
    return (w, h)


def add_camera_args(ap, fps_help=None):
    ap.add_argument("--fps", type=float, help=fps_help or f"camera rate (dataset_flip: {DATASET_FPS:g} or a divisor of it; "
                                                         "a video: a divisor of its rate)")
    ap.add_argument("--playback-speed", type=float, default=1.0,
                    help="release frames this many times faster than the camera (load test; unrealistic walk speed)")
    ap.add_argument("--camera-res", type=resolution,
                    help="frame size the camera delivers, WxH; wider than the live size is shrunk inside the timed call")
    ap.add_argument("--capture-latency-ms", type=float, default=0.0, help="fixed sensor + transfer delay (default 0)")
    ap.add_argument("--display-latency-ms", type=float, default=0.0, help="fixed result-to-display delay (default 0)")
    ap.add_argument("--back-to-back", action="store_true",
                    help="process every frame as soon as the last ends (no clock, no idle, no drops)")
    ap.add_argument("--latency-target-ms", type=float, default=100.0, help="latency budget reported as a pass rate")
    bench_env.add_bench_args(ap)  # --idle, --allow-unplugged: the fixed machine settings of every timing run


def camera_cli(args):
    """The camera options of parsed args as command-line flags (for scripts that run each variant in a subprocess)."""
    out = []
    if args.fps is not None:
        out += ["--fps", f"{args.fps:g}"]
    if args.playback_speed != 1.0:
        out += ["--playback-speed", f"{args.playback_speed:g}"]
    if args.camera_res:
        out += ["--camera-res", f"{args.camera_res[0]}x{args.camera_res[1]}"]
    if args.capture_latency_ms:
        out += ["--capture-latency-ms", f"{args.capture_latency_ms:g}"]
    if args.display_latency_ms:
        out += ["--display-latency-ms", f"{args.display_latency_ms:g}"]
    if args.back_to_back:
        out += ["--back-to-back"]
    if args.latency_target_ms != 100.0:
        out += ["--latency-target-ms", f"{args.latency_target_ms:g}"]
    return out + bench_env.cli()


def frame_step(fps, source_fps, what):
    """Whole number of source frames per camera frame for a camera at fps; raises SystemExit if fps does not divide
    source_fps."""
    if fps is None:
        return 1
    if fps <= 0:
        raise SystemExit("--fps must be positive")
    step = source_fps / fps
    if step < 1 - 1e-6:
        raise SystemExit(f"--fps {fps:g} is faster than {what} ({source_fps:g} FPS): there are no frames in between. "
                         "Use --playback-speed for a load test, or a faster video source.")
    if abs(step - round(step)) > 1e-6:
        raise SystemExit(f"--fps {fps:g} does not divide {what}'s {source_fps:g} FPS (a whole number of frames per "
                         "camera frame is needed)")
    return int(round(step))


def scaled_forward_px(forward_px, fps):
    """The tracker's per-camera-frame motion defaults (tuned at DATASET_FPS) for a camera at fps; forward_px is returned
    unchanged when it is not the default (set on the command line)."""
    if list(forward_px) != list(DEFAULT_BAND_PX) or abs(fps - DATASET_FPS) < 1e-9:
        return list(forward_px)
    return [v * DATASET_FPS / fps for v in DEFAULT_BAND_PX]


def warn_playback(speed):
    if abs(speed - 1.0) > 1e-9:
        print(f"  WARNING: --playback-speed {speed:g}: frames arrive {speed:g}x faster than the camera recorded them, so "
              "the walk is unrealistically fast (or slow); latency and drops are a load test, not a live walk.")


def load_frames(paths, camera_res=None, fast_decode=False):
    """dataset_flip frames as the camera delivers them. camera_res None: the live size (960x540) via the live image path
    (full decode + sidewalk_system.camera_frame). camera_res (w, h): full decode + INTER_AREA to that size; frames
    wider than the live size are shrunk inside the timed call. fast_decode: the earlier reduced JPEG decode (faster to
    load, slightly different pixels)."""
    frames = []
    if camera_res:
        gb = len(paths) * camera_res[0] * camera_res[1] * 3 / 1e9
        if gb > 4:
            print(f"  warning: preloading about {gb:.1f} GB of frames at {camera_res[0]}x{camera_res[1]}")
    for p in paths:
        if fast_decode:
            if camera_res:
                raise SystemExit("--fast-decode only gives 960x540 frames; drop --camera-res")
            frames.append(cv2.resize(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_4), (960, 540)))
        elif camera_res:
            frames.append(cv2.resize(cv2.imread(p), camera_res, interpolation=cv2.INTER_AREA))
        else:
            frames.append(sidewalk_system.camera_frame(cv2.imread(p)))
    return frames


def needs_shrink(frames):
    return frames[0].shape[1] > sidewalk_system.LIVE_W


def live_size(frame):
    """(w, h) of a camera frame after the live shrink."""
    return sidewalk_system.camera_frame(np.zeros((*frame.shape[:2], 1), np.uint8)).shape[1::-1]


# ---------------------------------------------------------------------------------------------------------------------
# the live loop
# ---------------------------------------------------------------------------------------------------------------------
class Camera:
    """Releases preloaded frames on a wall clock: frame i is available from arrive[i] = slots[i] / (fps * speed) +
    capture latency. pause() / resume() stop the clock (simulation bookkeeping)."""

    def __init__(self, slots, fps, n_slots, speed=1.0, capture_s=0.0):
        rate = fps * speed
        self.arrive = np.asarray(slots, float) / rate + capture_s
        self.duration, self.t0, self._paused = n_slots / rate + capture_s, None, None

    def start(self):
        self.t0 = time.perf_counter()

    def now(self):
        return time.perf_counter() - self.t0

    def pause(self):
        self._paused = time.perf_counter()

    def resume(self):
        self.t0 += time.perf_counter() - self._paused  # the paused time never happened on the camera timeline

    def latest(self):
        return int(np.searchsorted(self.arrive, self.now(), side="right")) - 1  # -1: nothing has arrived yet

    def next_arrival(self, i):
        """When the frame after i arrives (the end of the walk after the last one)."""
        return self.arrive[i + 1] if i + 1 < len(self.arrive) else self.duration

    def done(self):
        return self.now() >= self.duration


def gpu_memory_mb(device):
    d = str(device)
    try:
        if d.startswith("mps"):
            return torch.mps.current_allocated_memory() / 2 ** 20
        if d.startswith("cuda"):
            return torch.cuda.memory_allocated() / 2 ** 20
    except Exception:
        pass
    return None


def run_live(nav, frames, slots, fps, n_slots, post=None, speed=1.0, capture_ms=0.0, back_to_back=False, device=None):
    """Plays frames as a live camera through nav.process and returns {"results", "arrive", "duration"}.

    Single consumer: when free, take the newest frame that has arrived, drop the rest; sleep until the next arrival
    when there is none. Frame i arrives at slots[i] / (fps * speed) + capture latency and is passed to nav.process as
    camera frame slots[i]. post(r), if given, runs after each result with the camera clock paused (bookkeeping that
    does not exist live); its time is r["sim_overhead_ms"]. Each result also gets frame (index into frames), start and
    end (camera-clock seconds), pickup_delay_ms (arrival to start), cpu_process_ms (process CPU time of the call, all
    threads) and gpu_mem_mb. back_to_back: no clock; frame i "arrives" when frame i-1's result is ready, so every frame
    is processed and nothing waits or idles. The fixed machine settings (bench_env.setup) are applied first; between
    frames the clock busy-waits (bench_env idle "busy", the default) or sleeps (--idle sleep)."""
    bench_env.setup()
    shrink = needs_shrink(frames)
    kw = {"shrink": True} if shrink else {}
    results = []
    if back_to_back:
        arrive, t = np.zeros(len(frames)), 0.0
        for i in range(len(frames)):
            arrive[i] = t
            c0, w0 = time.process_time(), time.perf_counter()
            r = nav.process(frames[i], int(slots[i]), **kw)
            wall = time.perf_counter() - w0
            r.setdefault("latency_ms", 1000 * wall)  # pipelines that do not time themselves
            r.setdefault("timing_ms", {})
            r.update({"frame": i, "start": t, "end": t + wall, "pickup_delay_ms": 0.0,
                      "cpu_process_ms": 1000 * (time.process_time() - c0), "gpu_mem_mb": gpu_memory_mb(device)})
            t += wall
            o = time.perf_counter()
            if post:
                post(r)
            r["sim_overhead_ms"] = 1000 * (time.perf_counter() - o)
            results.append(r)
        return {"results": results, "arrive": arrive, "duration": t}

    cam = Camera(slots, fps, n_slots, speed, capture_ms / 1000)
    last = -1
    cam.start()
    while not cam.done():
        idx = cam.latest()
        if idx == last or idx < 0:
            bench_env.idle_wait(cam.next_arrival(idx) - cam.now())
            continue
        start = cam.now()
        c0 = time.process_time()
        r = nav.process(frames[idx], int(slots[idx]), **kw)
        end = cam.now()
        r.setdefault("latency_ms", 1000 * (end - start))  # pipelines that do not time themselves
        r.setdefault("timing_ms", {})
        r.update({"frame": idx, "start": start, "end": end, "pickup_delay_ms": 1000 * (start - cam.arrive[idx]),
                  "cpu_process_ms": 1000 * (time.process_time() - c0), "gpu_mem_mb": gpu_memory_mb(device)})
        cam.pause()
        o = time.perf_counter()
        if post:
            post(r)
        r["sim_overhead_ms"] = 1000 * (time.perf_counter() - o)
        cam.resume()
        results.append(r)
        last = idx
    return {"results": results, "arrive": cam.arrive, "duration": cam.duration}


def warmup(nav, frames, n=WARMUP):
    """Processes the first n frames (each walk then starts from a reset tracker and memory, as a fresh session)."""
    bench_env.setup()
    kw = {"shrink": True} if needs_shrink(frames) else {}
    for img in frames[:n]:
        nav.process(img, **kw)
    if hasattr(nav, "reset_navigation"):
        nav.reset_navigation()
    if getattr(nav, "tracker", None):
        nav.tracker.reset()
    if getattr(nav, "yoloe", None):
        if nav.yoloe.memory:
            nav.yoloe.memory.reset()
        if hasattr(nav.yoloe, "reset_gate"):
            nav.yoloe.reset_gate()


# ---------------------------------------------------------------------------------------------------------------------
# overlay (render_*) scripts
# ---------------------------------------------------------------------------------------------------------------------
STAMP_H = 26  # bar above every --live video frame: live / stale / dropped
LIVE_COLOR, STALE_COLOR, NONE_COLOR = (0, 140, 0), (0, 110, 200), (90, 90, 90)


def add_render_args(ap):
    """Camera options plus --live, for the overlay scripts. Without --live every camera frame is processed in order
    (the review view); --fps still sets the camera rate (which frames exist), the tracker scaling and the video rate."""
    add_camera_args(ap)
    ap.add_argument("--live", action="store_true",
                    help="play the frames as a live camera (run_live): frames that arrive while the model is busy are "
                         "dropped, and the video shows at every camera frame the newest result that had finished, "
                         "stamped LIVE / STALE / dropped; adds a performance block to the outputs")


def check_render_args(args):
    if args.live:
        bench_env.setup(args)  # refuses an uncontrolled timing run before the models load
    if not args.live and (abs(args.playback_speed - 1) > 1e-9 or args.back_to_back or args.capture_latency_ms
                          or args.display_latency_ms):
        raise SystemExit("--playback-speed, --back-to-back and --capture/--display-latency-ms need --live")


def dataset_camera(paths, fps, camera_res=None):
    """dataset_flip paths (consecutive frames, ~2 FPS) as a camera at fps: (frames, kept path indices, camera fps).
    Every step-th frame is kept; frames come through the live image path (load_frames)."""
    step = frame_step(fps, DATASET_FPS, "dataset_flip")
    keep = list(range(0, len(paths), step))
    return load_frames([paths[i] for i in keep], camera_res), keep, DATASET_FPS / step


def process_kw(frames):
    """Keyword arguments for nav.process on these frames (the live shrink when they are wider than the live size)."""
    return {"shrink": True} if needs_shrink(frames) else {}


def shown_frame(r, frames):
    """The live-size frame a result was computed on (shrunk inside process when the camera is wider)."""
    f = r.get("shrunk_frame")
    return f if f is not None else frames[r["frame"]]


class LiveRender:
    """--live for an overlay script. draw(r) -> panel (BGR) or (panel, stats) runs as run_live's post hook, off the
    camera clock, right after each result (so it may read the navigator's state, as the offline loop does). Panels are
    kept as JPEG; full-frame arrays are dropped from the results (keys in keep are bit-packed instead) so a 600-frame
    walk stays small. After run(), panel(i) is what the wearer sees while camera frame i is the newest: the newest
    result that had finished before frame i + 1 arrived, with a bar on top: LIVE (this frame's own result), STALE
    (an older frame's result; this frame dropped or still running) or 'no result yet'."""

    def __init__(self, draw, keep=(), quality=90):
        self.draw, self.keep, self.quality = draw, keep, quality
        self.jpg, self.stats, self.size = {}, {}, None

    def _post(self, r):
        out = self.draw(r)
        img, st = out if isinstance(out, tuple) else (out, None)
        self.size = (img.shape[1], img.shape[0])
        self.jpg[r["frame"]] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1]
        if st is not None:
            self.stats[r["frame"]] = st
        for k in list(r):
            v = r[k]
            if isinstance(v, np.ndarray) and v.size >= 10000:
                r[k] = (v.shape, np.packbits(v)) if k in self.keep and v.dtype == bool else None

    def run(self, nav, frames, slots, fps, n_slots, cam, device=None):
        self.run_ = run_live(nav, frames, slots, fps, n_slots, post=self._post, speed=cam.playback_speed,
                             capture_ms=cam.capture_latency_ms, back_to_back=cam.back_to_back, device=device)
        res = self.run_["results"]
        self.shown = displayed(res, self.run_["arrive"], self.run_["duration"])
        self.processed = {r["frame"] for r in res}
        return self.run_

    def mask(self, r, key):
        shape, bits = r[key]
        return np.unpackbits(bits, count=int(np.prod(shape))).reshape(shape).astype(bool)

    def result(self, i):
        """The result on screen while camera frame i is the newest, or None."""
        k = self.shown[i]
        return None if k is None else self.run_["results"][k]

    def panel(self, i, name=None):
        name = name or f"camera frame {i + 1}"
        r, arrive = self.result(i), self.run_["arrive"]
        w, h = self.size
        bar = np.zeros((STAMP_H, w, 3), np.uint8)
        if r is None:
            img = np.zeros((h, w, 3), np.uint8)
            bar[:], msg = NONE_COLOR, f"{name}: no result yet"
        else:
            img = cv2.imdecode(self.jpg[r["frame"]], cv2.IMREAD_COLOR)
            nxt = arrive[i + 1] if i + 1 < len(arrive) else self.run_["duration"]
            age = 1000 * (nxt - arrive[r["frame"]])
            if r["frame"] == i:
                bar[:], msg = LIVE_COLOR, f"LIVE  {name}: its own result, latency {r['latency_ms']:.0f} ms"
            else:
                why = "dropped (model busy)" if i not in self.processed else "still processing"
                bar[:], msg = STALE_COLOR, (f"STALE  {name} {why}: showing the result of {i - r['frame']} camera "
                                            f"frame(s) earlier, up to {age:.0f} ms old")
        cv2.putText(bar, msg, (8, STAMP_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([bar, img])


def render_performance(lr, n_frames, fps, cam, out_path=None, nav=None, frame=None, device=None):
    """performance_summary of a LiveRender run, printed, and written to out_path (JSON) when given. With nav and frame
    the compute profile (GFLOPs, achieved TFLOP/s) is added."""
    import json
    if frame is not None and frame.shape[1] > sidewalk_system.LIVE_W:
        frame = sidewalk_system.camera_frame(frame)
    profile = compute_profile(nav, frame) if nav is not None and frame is not None else None
    s = performance_summary(lr.run_, n_frames, fps, cam.playback_speed, cam.latency_target_ms, cam.display_latency_ms,
                            profile, cam.back_to_back)
    s["machine"] = machine_info(device)
    if profile:
        s["compute"] = profile
    print_performance(s)
    if out_path:
        json.dump(s, open(out_path, "w"), indent=2, default=str)
    return s


# ---------------------------------------------------------------------------------------------------------------------
# hardware profile
# ---------------------------------------------------------------------------------------------------------------------
def _cmd(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def machine_info(device):
    """The machine, software and power state the run was measured on (the fixed settings are applied first)."""
    bench_env.setup()
    info = {"device": str(device), "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "opencv": cv2.__version__, "logical_cpus": os.cpu_count(),
            "torch_threads": torch.get_num_threads(), "opencv_threads": cv2.getNumThreads(),
            "bench": bench_env.record()}
    for mod in ("ultralytics", "transformers", "numpy"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    if sys.platform == "darwin":
        info["cpu"] = _cmd("sysctl", "-n", "machdep.cpu.brand_string")
        p, e = _cmd("sysctl", "-n", "hw.perflevel0.physicalcpu"), _cmd("sysctl", "-n", "hw.perflevel1.physicalcpu")
        info["performance_cores"], info["efficiency_cores"] = (int(p) if p else None), (int(e) if e else None)
        mem = _cmd("sysctl", "-n", "hw.memsize")
        info["ram_gb"] = round(int(mem) / 2 ** 30, 1) if mem else None
        batt = _cmd("pmset", "-g", "batt")
        info["power_source"] = ("battery" if "Battery Power" in batt else "mains" if "AC Power" in batt else None)
        pct = [w for w in batt.replace(";", " ").split() if w.endswith("%")]
        info["battery_pct"] = pct[0] if pct else None
        low = [l for l in _cmd("pmset", "-g").splitlines() if "lowpowermode" in l]
        info["low_power_mode"] = (low[0].split()[-1] == "1") if low else None
    else:
        try:
            info["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
            kb = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemTotal"))
            info["ram_gb"] = round(kb / 2 ** 20, 1)
        except Exception:
            pass
    if str(device).startswith("cuda") and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name()
    return info


def _flops(fn):
    """(GFLOPs, None) of running fn once, counted by torch's FlopCounterMode, or (None, reason)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            fn()
        return round(fc.get_total_flops() / 1e9, 2), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"[:200]


def compute_profile(nav, frame):
    """GFLOPs and parameters per network for one frame (frame at the live size). SegFormer at its input size; YOLOE for
    one pass with a full memory window (the steady state). FLOPs count multiply-adds as 2 and leave out non-matmul
    work such as mask upsampling, so they are a lower bound on the work."""
    out = {}
    model = getattr(nav, "model", None)
    if model is not None and hasattr(nav, "_preprocess"):
        h, w = frame.shape[:2]
        size = (w, h) if getattr(nav, "model_in", None) == "frame" else tuple(nav.model_in)
        x = nav._preprocess(frame, size)
        g, err = _flops(lambda: model(pixel_values=x))
        out["segformer"] = {"gflops": g, "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                            "input": list(x.shape)}
        if err:
            out["segformer"]["flops_error"] = err
    yoloe = getattr(nav, "yoloe", None)
    if yoloe is not None:
        from yoloe_expand import EMBED_DIM
        h, w = frame.shape[:2]
        box = [w // 4, h // 2, 3 * w // 4, h - 1]
        k = yoloe.memory.size if yoloe.memory else 0
        bank = np.random.default_rng(0).standard_normal((k, EMBED_DIM)).astype(np.float32) if k else None
        if bank is not None:
            bank /= np.linalg.norm(bank, axis=1, keepdims=True)
        yoloe.vp.run(frame, [box], conf=yoloe.conf, extra=bank)  # set up the predictor before counting
        g, err = _flops(lambda: yoloe.vp.run(frame, [box], conf=yoloe.conf, extra=bank))
        net = getattr(yoloe.vp.model, "model", None)
        out["yoloe"] = {"gflops": g, "imgsz": yoloe.vp.imgsz, "classes": 1 + k,
                        "params_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 2) if net is not None else None}
        if err:
            out["yoloe"]["flops_error"] = err
    return out


def rss_peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / RSS_UNIT


def cold_start_ms(nav, frame):
    bench_env.setup()
    """Latency of the very first frame (GPU kernels compiled, YOLOE predictor set up); call before any warm-up."""
    kw = {"shrink": True} if frame.shape[1] > sidewalk_system.LIVE_W else {}
    t = time.perf_counter()
    nav.process(frame, **kw)
    ms = 1000 * (time.perf_counter() - t)
    if hasattr(nav, "reset_navigation"):
        nav.reset_navigation()
    if getattr(nav, "tracker", None):
        nav.tracker.reset()
    if getattr(nav, "yoloe", None):
        if nav.yoloe.memory:
            nav.yoloe.memory.reset()
        if hasattr(nav.yoloe, "reset_gate"):
            nav.yoloe.reset_gate()
    return round(ms, 1)


# ---------------------------------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------------------------------
def _dist(v, keys=("mean", "std", "p50", "p90", "p95", "p99", "max")):
    v = np.asarray(v, float)
    if not v.size:
        return None
    f = {"mean": v.mean(), "std": v.std(), "min": v.min(), "max": v.max(),
         **{f"p{q}": np.percentile(v, q) for q in (50, 90, 95, 99)}}
    return {k: round(float(f[k]), 2) for k in keys}


def displayed(results, arrive, duration):
    """For each camera frame i: index of the newest result that had finished before frame i + 1 arrived (what the
    wearer sees while frame i is the newest), or None."""
    n, out, k = len(arrive), [], -1
    for i in range(n):
        nxt = arrive[i + 1] if i + 1 < n else duration
        while k + 1 < len(results) and results[k + 1]["end"] <= nxt:
            k += 1
        out.append(k if k >= 0 else None)
    return out


def stage_table(results):
    """Per stage: wall mean / p95, CPU mean, share of latency, and whether the stage is mostly CPU work or mostly waits
    (CPU < WAIT_SHARE of wall: the GPU, or threads it started). 'unaccounted' is latency minus the stages."""
    keys = list(dict.fromkeys(k for r in results for k in r["timing_ms"]))
    lat = np.array([r["latency_ms"] for r in results])
    out = {}
    total = np.zeros(len(results))
    for k in keys:
        wall = np.array([r["timing_ms"].get(k, 0.0) for r in results])
        cpu = np.array([r.get("cpu_ms", {}).get(k, np.nan) for r in results], float)
        total += wall
        row = {"mean": round(float(wall.mean()), 2), "p95": round(float(np.percentile(wall, 95)), 2),
               "share_pct": round(100 * float(wall.mean()) / float(lat.mean()), 1)}
        if not np.isnan(cpu).all():
            c = float(np.nanmean(cpu))
            row["cpu_mean"] = round(c, 2)
            ratio = c / row["mean"] if row["mean"] else 0.0
            row["cpu_wall_ratio"] = round(ratio, 2)
            row["kind"] = ("waits (GPU / threads)" if ratio < WAIT_SHARE else "mixed (GPU + CPU)" if ratio < CPU_SHARE
                           else "CPU" if ratio <= 1.2 else "CPU, multi-threaded")
        out[k] = row
    un = lat - total
    out["unaccounted"] = {"mean": round(float(un.mean()), 2), "p95": round(float(np.percentile(un, 95)), 2),
                          "share_pct": round(100 * float(un.mean()) / float(lat.mean()), 1)}
    return out


def performance_summary(run, n_frames, fps, speed=1.0, target_ms=100.0, display_ms=0.0, profile=None,
                        back_to_back=False):
    """Every timing metric of one live run (run_live's return value). n_frames: camera frames in the walk; fps: camera
    rate; profile: compute_profile() for the achieved TFLOP/s."""
    results, arrive = run["results"], run["arrive"]
    duration = max(run["duration"], results[-1]["end"]) if results else run["duration"]  # the walk ends with its last result
    lat = np.array([r["latency_ms"] for r in results])
    ages = np.array([1000 * (r["end"] - arrive[r["frame"]]) for r in results])  # capture -> result available
    # display age: from the first result on, the screen shows the newest finished result; its age at time t is
    # t - (capture time of its frame) + display latency. Time-averaged over the walk, and its maximum.
    ends = [r["end"] for r in results] + [max(duration, results[-1]["end"])]
    area = span = worst = 0.0
    for k, r in enumerate(results):
        a, b, c = r["end"], ends[k + 1], arrive[r["frame"]]
        if b > a:
            area += (b - a) * ((a + b) / 2 - c)
            span += b - a
            worst = max(worst, b - c)
    disp_age = {"mean": round(1000 * area / span + display_ms, 1) if span else None,
                "max": round(1000 * worst + display_ms, 1)}
    processed = np.zeros(n_frames, bool)
    processed[[r["frame"] for r in results]] = True
    run_len, longest = 0, 0
    for p in processed:
        run_len = 0 if p else run_len + 1
        longest = max(longest, run_len)
    budget = 1000 / (fps * speed)
    n = len(results)
    k = max(1, int(round(DRIFT_SHARE * n)))
    s = {
        "mode": "back-to-back (no clock)" if back_to_back else "live",
        "camera_fps": fps, "playback_speed": speed, "frame_budget_ms": round(budget, 1),
        "latency_ms": _dist(lat, ("mean", "std", "p50", "p90", "p95", "p99", "max", "min")),
        "latency_over_budget_pct": round(100 * float((lat > budget).mean()), 1),
        f"latency_over_{target_ms:g}ms_pct": round(100 * float((lat > target_ms).mean()), 1),
        "capture_to_result_ms": _dist(ages, ("mean", "p50", "p95", "max")),
        "capture_to_display_ms": _dist(ages + display_ms, ("mean", "p95", "max")),
        "display_age_ms": disp_age,  # time-averaged age of what the wearer sees (includes display latency)
        "frames": n_frames, "processed": n, "dropped_pct": round(100 * (1 - n / n_frames), 1),
        "longest_drop_run": longest,
        "update_hz": round(n / duration, 2) if duration else None,
        "sustainable_fps": {"at_mean_latency": round(1000 / lat.mean(), 2), "at_p95_latency": round(1000 / np.percentile(lat, 95), 2)},
        "duty_cycle_pct": round(100 * lat.sum() / 1000 / duration, 1) if duration else None,
        "pickup_delay_ms": _dist([r["pickup_delay_ms"] for r in results], ("mean", "p95", "max")),
        "drift_ms": {"first_20pct_mean": round(float(lat[:k].mean()), 1), "last_20pct_mean": round(float(lat[-k:].mean()), 1)},
        "stages_ms": stage_table(results),
        "sim_overhead_ms": _dist([r["sim_overhead_ms"] for r in results], ("mean", "max")),
    }
    parts = [r["yoloe_parts_ms"] for r in results if "yoloe_parts_ms" in r]
    if parts:
        s["yoloe_parts_ms"] = {p: _dist([x[p] for x in parts], ("mean", "p95")) for p in ("box", "pass", "merge")}
    cpu = np.array([r["cpu_process_ms"] for r in results])
    s["cpu"] = {"ms_per_processed_frame": round(float(cpu.mean()), 1),
                "utilisation_pct_of_one_core": round(100 * cpu.sum() / 1000 / duration, 1) if duration else None}
    gm = [r["gpu_mem_mb"] for r in results if r.get("gpu_mem_mb") is not None]
    if gm:
        s["gpu_memory_mb"] = {"mean": round(float(np.mean(gm)), 1), "max": round(float(np.max(gm)), 1)}
    if profile:
        ach = {}
        inf = [r["timing_ms"]["inference_ms"] for r in results if "inference_ms" in r["timing_ms"]]
        if inf and (profile.get("segformer") or {}).get("gflops"):
            ach["segformer_tflops"] = round(profile["segformer"]["gflops"] / np.mean(inf), 3)  # GFLOP / ms = TFLOP/s
        if parts and (profile.get("yoloe") or {}).get("gflops"):
            ach["yoloe_tflops"] = round(profile["yoloe"]["gflops"] / np.mean([x["pass"] for x in parts]), 3)
        if ach:
            s["achieved_tflops"] = ach
    return s


def memory_summary(rss_after_load_mb, frames, rss_peak):
    fb = sum(f.nbytes for f in frames) / 2 ** 20
    return {"rss_after_model_load_mb": round(rss_after_load_mb), "preloaded_frames_mb": round(fb),
            "rss_peak_mb": round(rss_peak), "rss_peak_minus_frames_mb": round(rss_peak - fb)}


def print_performance(s, indent="  "):
    """Console report of performance_summary (and the 'memory' / 'hardware' blocks when present)."""
    L = s["latency_ms"]
    print(f"{indent}mode {s['mode']}, camera {s['camera_fps']:g} FPS x{s['playback_speed']:g} playback "
          f"(budget {s['frame_budget_ms']} ms)")
    print(f"{indent}latency mean {L['mean']} std {L['std']} | p50 {L['p50']} p90 {L['p90']} p95 {L['p95']} "
          f"p99 {L['p99']} max {L['max']} ms")
    tk = next(k for k in s if k.startswith("latency_over_") and k.endswith("ms_pct"))
    print(f"{indent}over budget {s['latency_over_budget_pct']}%   {tk.replace('latency_over_', 'over ').replace('_pct', '')}: "
          f"{s[tk]}%   capture->result mean {s['capture_to_result_ms']['mean']} p95 {s['capture_to_result_ms']['p95']} ms"
          f"   display age mean {s['display_age_ms']['mean']} max {s['display_age_ms']['max']} ms")
    print(f"{indent}processed {s['processed']}/{s['frames']} ({s['dropped_pct']}% dropped, longest drop run "
          f"{s['longest_drop_run']}), {s['update_hz']} Hz, duty cycle {s['duty_cycle_pct']}%, sustainable "
          f"{s['sustainable_fps']['at_mean_latency']} FPS at mean / {s['sustainable_fps']['at_p95_latency']} at p95")
    print(f"{indent}drift: first 20% {s['drift_ms']['first_20pct_mean']} ms, last 20% {s['drift_ms']['last_20pct_mean']} ms"
          f"   pickup delay mean {s['pickup_delay_ms']['mean']} ms   sim overhead (off the clock) mean "
          f"{s['sim_overhead_ms']['mean']} ms")
    print(f"{indent}stage                 wall mean   p95    CPU mean  share   kind")
    for k, v in s["stages_ms"].items():
        print(f"{indent}{k:20s} {v['mean']:9.2f} {v['p95']:7.2f} {v.get('cpu_mean', float('nan')):9.2f} "
              f"{v['share_pct']:6.1f}%   {v.get('kind', '')}")
    if "yoloe_parts_ms" in s:
        y = s["yoloe_parts_ms"]
        print(f"{indent}YOLOE parts mean: box {y['box']['mean']} ms, pass {y['pass']['mean']} ms (p95 {y['pass']['p95']}), "
              f"merge {y['merge']['mean']} ms")
    c = s["cpu"]
    line = f"{indent}CPU {c['ms_per_processed_frame']} ms per frame ({c['utilisation_pct_of_one_core']}% of one core)"
    if "gpu_memory_mb" in s:
        line += f", GPU memory max {s['gpu_memory_mb']['max']} MB"
    if "achieved_tflops" in s:
        line += f", achieved {s['achieved_tflops']} TFLOP/s"
    print(line)
