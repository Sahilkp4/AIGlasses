"""Fixed machine settings for every timing run, so results do not depend on how the Mac happens to be set up.

Every script that reports latency calls setup() (live_replay.run_live does so itself if the script has not):
  1. Power: refuses to run unless the Mac is plugged in, Low Power Mode is off and no thermal or performance warning
     is recorded (pmset). --allow-unplugged runs anyway; the run is then marked "controlled": false.
  2. No sleep: caffeinate keeps the system and disk awake for the life of the process.
  3. Threads: torch TORCH_THREADS, OpenCV CV2_THREADS (the defaults on the Apple M5 the tests were run on, pinned).
  4. Priority: the main thread runs at macOS QoS "user interactive".
  5. Idle between frames (live replay): "busy" (default) busy-waits until the next camera frame instead of sleeping,
     so the CPU and GPU do not slow down in the gap. On the glasses the camera runs at ~30 FPS and the live loop
     always has a new frame waiting, so the processor never idles for the 400 ms that dataset_flip's ~2 FPS leaves;
     sleeping measured the Mac's power management (about +40 ms per frame, varying from run to run), not the model.
     "sleep" (--idle sleep) brings back the old behaviour.
The state is recorded in each summary.json under hardware.machine.bench (live_replay.machine_info) or "bench".
"""
import argparse
import ctypes
import os
import subprocess
import sys
import time

TORCH_THREADS = 4  # = performance cores of the M5 (torch's own default there)
CV2_THREADS = 10  # = logical CPUs of the M5 (OpenCV's own default there)
IDLE_MODES = ("busy", "sleep")
QOS_CLASS_USER_INTERACTIVE = 0x21

STATE = {"set_up": False, "idle": "busy", "allow_unplugged": False}
_caffeinate = None


class _IdleAction(argparse.Action):
    """--idle: also recorded in STATE when parsed, so run_live applies it whichever script parsed the flags."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        STATE["idle"] = values


class _AllowAction(argparse.Action):
    def __init__(self, option_strings, dest, **kw):
        super().__init__(option_strings, dest, nargs=0, default=False, **kw)

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, True)
        STATE["allow_unplugged"] = True


def add_bench_args(ap):
    ap.add_argument("--idle", choices=IDLE_MODES, default="busy", action=_IdleAction,
                    help="live replay, between camera frames: busy-wait (default; no idle slowdown, as on glasses "
                         "with a 30 FPS camera) or sleep (the Mac's idle slowdown stays in the timings)")
    ap.add_argument("--allow-unplugged", action=_AllowAction,
                    help="run timings even when not plugged in, in Low Power Mode or with a thermal warning (the "
                         "run is marked controlled: false)")


def _cmd(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return ""


def power_state():
    """Power source, battery, Low Power Mode and thermal warnings, from pmset (macOS only)."""
    if sys.platform != "darwin":
        return {"platform": sys.platform}
    batt = _cmd("pmset", "-g", "batt")
    source = "mains" if "AC Power" in batt else "battery" if "Battery Power" in batt else None
    pct = [w for w in batt.replace(";", " ").split() if w.endswith("%")]
    low = [l for l in _cmd("pmset", "-g").splitlines() if "lowpowermode" in l]
    therm = _cmd("pmset", "-g", "therm")
    warn = [l.strip() for l in therm.splitlines() if l.strip() and "No " not in l and "Note" not in l]
    return {"power_source": source, "battery_pct": pct[0] if pct else None,
            "low_power_mode": (low[0].split()[-1] == "1") if low else None, "thermal_warnings": warn}


def problems(state):
    out = []
    if sys.platform != "darwin":
        return out
    if state.get("power_source") != "mains":
        out.append(f"not plugged in (power: {state.get('power_source')}, {state.get('battery_pct')})")
    if state.get("low_power_mode"):
        out.append("Low Power Mode is on")
    if state.get("thermal_warnings"):
        out.append(f"thermal / performance warning: {state['thermal_warnings']}")
    return out


def setup(args=None, allow_unplugged=None, idle=None):
    """Applies the fixed settings (once per process) and returns the record. args: parsed args with --idle and
    --allow-unplugged (add_bench_args); allow_unplugged / idle override them."""
    global _caffeinate
    if allow_unplugged is None:
        allow_unplugged = bool(getattr(args, "allow_unplugged", False)) or STATE["allow_unplugged"]
    if idle is None:
        idle = getattr(args, "idle", None) or STATE["idle"]
    if STATE["set_up"]:
        STATE["idle"] = idle
        return record()
    power = power_state()
    bad = problems(power)
    if bad and not allow_unplugged:
        raise SystemExit("Timing run refused, the Mac is not in the fixed test state: " + "; ".join(bad)
                         + ". Plug in the charger, turn off Low Power Mode and let the Mac cool, or pass "
                           "--allow-unplugged (the run is then marked controlled: false).")
    if sys.platform == "darwin" and _caffeinate is None:
        try:  # -i idle sleep, -m disk sleep, -s system sleep (on mains); ends with this process
            _caffeinate = subprocess.Popen(["caffeinate", "-i", "-m", "-s", "-w", str(os.getpid())])
        except Exception:
            _caffeinate = None
    threads = {}
    if "torch" in sys.modules or _importable("torch"):
        import torch
        torch.set_num_threads(TORCH_THREADS)
        threads["torch"] = torch.get_num_threads()
    import cv2
    cv2.setNumThreads(CV2_THREADS)
    threads["opencv"] = cv2.getNumThreads()
    qos = None
    if sys.platform == "darwin":
        try:
            lib = ctypes.CDLL("/usr/lib/libSystem.dylib")
            qos = lib.pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0
        except Exception:
            qos = False
    STATE.update({"set_up": True, "idle": idle, "power": power, "problems": bad, "controlled": not bad,
                  "caffeinate": _caffeinate is not None, "threads": threads, "qos_user_interactive": qos})
    if bad:
        print("WARNING: timing run not in the fixed test state (--allow-unplugged): " + "; ".join(bad), file=sys.stderr)
    return record()


def _importable(name):
    import importlib.util
    return importlib.util.find_spec(name) is not None


def cli():
    """The bench flags in effect, as command-line flags (for scripts that run each variant in a subprocess)."""
    return (["--idle", STATE["idle"]] if STATE["idle"] != "busy" else []) + (["--allow-unplugged"] if STATE["allow_unplugged"] else [])


def record():
    return {k: v for k, v in STATE.items() if k != "set_up"}


def idle_wait(seconds):
    """Waits until the next camera frame: busy-waits (STATE idle "busy") or sleeps."""
    if seconds <= 0:
        return
    if STATE["idle"] == "sleep":
        time.sleep(seconds)
        return
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass
