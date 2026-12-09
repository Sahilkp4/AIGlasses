"""YOLOE expansion of the focus area: YOLOE-v8-S finds more of the sidewalk surface SegFormer missed, and the focus area
grows by every match, except inside confirmed obstacle boxes.

Runs right after segmentation in sidewalk_system.SidewalkNavigator.process; the checks, tracking and navigation all run
on the expanded focus area:
  1. Prompt box (inscribed_box): the largest rectangle lying entirely inside the focus area, so the prompt holds only
     pixels SegFormer is confident are sidewalk. None when the focus area is empty or too thin. Found with a
     vectorised maximal-rectangle search on 4-px cells (~1 ms).
  2. One YOLOE pass (YoloeVP.run): the box is class 0. The stored embeddings (yoloe_memory.py) are appended as classes
     1..K inside the head (get_vpe is wrapped for the call), so the memory costs no extra backbone pass. Instances at or
     above CONF are kept; each location goes to its best-scoring class.
  3. Veto: no match, this frame's box or memory, may add pixels SegFormer gives a non-walkable class above VETO_PROB
     (SidewalkNavigator.veto_mask).
  4. Expansion: focus = SegFormer focus | box matches | memory matches, connected to the focus area or not, also on
     frames with no focus area.
  5. Obstacle cut (SidewalkNavigator.process, after the checks and tracking): YOLOE pixels inside this frame's
     confirmed obstacle boxes (confirmed_box_mask) are removed. SegFormer's own pixels are never cut; without tracking
     nothing is cut.

The SegFormer sidewalk mask is never changed. YoloeVP reuses ultralytics' predictor and swaps in only the prompts, as
YOLOE.predict copies the model to the device again on every call.
Design, results and the options tested: Test Results/YOLOE System Summary.md.
"""
import time

import cv2
import numpy as np
import torch

import model_config as cfg

# Values come from model_config.py (edit them there)
WEIGHTS = cfg.YOLOE_WEIGHTS  # ultralytics downloads it here on first use
IMGSZ = cfg.YOLOE_IMGSZ  # YOLOE input size (long side, letterboxed)
CONF = cfg.YOLOE_CONF  # YOLOE instances at or above this confidence are kept (ultralytics' visual-prompt default)
VETO_PROB = cfg.YOLOE_VETO_PROB  # YOLOE may not add pixels SegFormer gives the non-walkable classes above this
FP16 = cfg.YOLOE_FP16  # YOLOE half precision
BOX_STEP = cfg.YOLOE_BOX_STEP  # cell size (px) of the inscribed prompt-box search
MASK_THRESHOLD = cfg.YOLOE_MASK_THRESHOLD  # YOLOE mask values above this are inside an instance
EMBED_DIM = cfg.YOLOE_EMBED_DIM  # prompt embedding size (fixed by YOLOE)
BOX_COLOR = cfg.YOLOE_BOX_COLOR  # orange: the prompt box in overlays


def _device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def _sync(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


class YoloeVP:
    """YOLOE-v8-S with a visual-prompt box, plus optional stored embeddings as further classes. run() returns every
    matching instance."""

    def __init__(self, device=None, weights=WEIGHTS, imgsz=IMGSZ, fp16=FP16):
        from ultralytics import YOLOE
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

        self.device = device or _device()
        self.model = YOLOE(weights)
        self.predictor_cls = YOLOEVPSegPredictor
        self.imgsz, self.fp16 = imgsz, fp16

    def run(self, frame, boxes=None, conf=CONF, extra=None):
        """frame: BGR; boxes: list of [x1, y1, x2, y2] visual-prompt boxes, all of class 0 (pooled into one embedding).
        extra: optional (K, D) stored prompt embeddings (yoloe_memory.EmbeddingMemory), scored in the same pass as
        classes 1..K; with boxes None only extra is used (classes 0..K-1). Returns {"masks": (N, H, W) boolean instance
        masks, "conf": (N,), "cls": (N,) class of each instance, "embedding": the prompt's (D,) embedding from this pass
        (None without a prompt), "ms"}; instances below conf are dropped."""
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        prompted = boxes is not None
        if not prompted:
            assert extra is not None and len(extra), "run() needs a box or stored embeddings"
            boxes = [[0, 0, w - 1, h - 1]]  # placeholder prompt: its embedding is computed but not used
        prompts = {"bboxes": np.array(boxes, np.float32), "cls": np.zeros(len(boxes), int)}
        pred = self.model.predictor
        if not (isinstance(pred, self.predictor_cls) and pred.model is not None and pred.args.conf == conf):
            self.model.predict(frame, visual_prompts=prompts, predictor=self.predictor_cls, imgsz=self.imgsz, conf=conf,
                               device=self.device, half=self.fp16, retina_masks=True, verbose=False)
            pred = self.model.predictor
        # YOLOE.predict re-runs setup_model (a deep copy of the model moved to the device, ~95 ms on MPS) on every call
        # with visual prompts; the predictor it built is reused with only the prompts swapped (identical output)
        pred.set_prompts(prompts)
        # The head turns the prompt into its embedding (YOLOEDetect.get_vpe, SAVPE) inside this pass; it is wrapped for
        # the call to keep that embedding and to append the stored ones as further classes, so memory costs no extra
        # backbone pass. NMS takes the class count from the predictor's names.
        head = self._head(pred)
        n_extra = 0 if extra is None else len(extra)
        captured = {}

        def get_vpe(x, vpe):
            v = type(head).get_vpe(head, x, vpe)
            captured["embedding"] = v
            if not n_extra:
                return v
            e = torch.as_tensor(np.asarray(extra), dtype=v.dtype, device=v.device)[None].expand(v.shape[0], -1, -1)
            return torch.cat([v, e], 1) if prompted else e

        pred.model.names = {i: f"object{i}" for i in range(int(prompted) + n_extra)}
        head.get_vpe = get_vpe
        try:
            r = list(pred(source=frame, stream=False))[0]
        finally:
            del head.get_vpe
            pred.model.names = {0: "object0"}
        if r.masks is None or len(r.boxes) == 0:
            masks, confs, cls = np.zeros((0, h, w), bool), np.zeros(0), np.zeros(0, int)
        else:
            masks = r.masks.data.cpu().numpy() > MASK_THRESHOLD
            if masks.shape[1:] != (h, w):
                masks = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                                  for m in masks])
            confs = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
        emb = captured["embedding"][0, 0].float().cpu().numpy() if prompted and "embedding" in captured else None
        _sync(self.device)
        return {"masks": masks, "conf": confs, "cls": cls, "embedding": emb, "ms": 1000 * (time.perf_counter() - t0)}

    @staticmethod
    def _head(pred):
        """The YOLOE head (YOLOEDetect / YOLOESegment) of a set-up predictor's model."""
        from ultralytics.nn.modules.head import YOLOEDetect
        if getattr(pred, "_yoloe_head", None) is None:
            net = getattr(pred.model, "model", pred.model)  # AutoBackend keeps the network unregistered, as .model
            pred._yoloe_head = next(m for m in net.modules() if isinstance(m, YOLOEDetect))
        return pred._yoloe_head


class YoloeExpand:
    def __init__(self, weights=WEIGHTS, device=None, conf=CONF, cut=cfg.YOLOE_CUT_ENABLED, imgsz=IMGSZ, fp16=FP16, memory=None,
                 veto_prob=VETO_PROB, gate=cfg.YOLOE_GATE, gate_rule=cfg.YOLOE_GATE_RULE,
                 gate_min_room=cfg.YOLOE_GATE_MIN_ROOM, gate_hold=cfg.YOLOE_GATE_HOLD, gate_jump_m=cfg.YOLOE_GATE_JUMP_M,
                 crop_top=cfg.YOLOE_CROP_TOP):
        self.vp = YoloeVP(device, weights, imgsz, fp16)
        self.device = self.vp.device
        self.weights = weights
        self.conf = conf  # instances kept at or above this confidence
        self.cut = cut  # remove YOLOE pixels inside confirmed obstacle boxes (SidewalkNavigator.process)
        self.memory = memory  # optional yoloe_memory.EmbeddingMemory: past prompt embeddings scored with the current one
        self.veto_prob = veto_prob  # SidewalkNavigator.veto_mask threshold: YOLOE may not add pixels above it
        self.gate = gate  # cfg.YOLOE_GATE: "off" (every frame), "retry" or "previous" (SidewalkNavigator.process)
        self.gate_rule, self.gate_min_room = gate_rule, gate_min_room  # what triggers it (navigation.gate_trigger)
        self.gate_hold, self.gate_jump_m = gate_hold, gate_jump_m
        self.crop_top = crop_top  # run only below this share of the frame height (None: whole frame)
        self.reset_gate()

    def reset_gate(self):
        self.gate_next = True  # "previous" gate: run YOLOE on the next frame (the first frame of a session runs it)
        self.hold_left = 0  # "retry" gate: frames YOLOE still runs directly after a trigger
        self.last_lateral = None  # lateral offset of the last route shown

    def skip(self, focus, tick=True):
        """expand()'s output for a frame the gate left YOLOE off: the focus area unchanged, nothing added. The memory's
        frame counter still advances, so stored embeddings keep their camera-frame ages."""
        if tick and self.memory is not None:
            self.memory.tick()
        z = np.zeros_like(focus)
        return {"focus": focus, "segformer_focus": focus, "yoloe_mask": z, "yoloe_memory_mask": z, "yoloe_own_mask": z,
                "yoloe_vetoed": z, "yoloe_box": None, "yoloe_conf": [], "yoloe_cls": [], "yoloe_ran": False,
                "yoloe_parts_ms": {"box": 0.0, "pass": 0.0, "merge": 0.0}}

    def _run(self, frame, box, bank):
        """YoloeVP.run on the whole frame, or (crop_top) on the rows below crop_top * height: the prompt box is clipped
        to them and the masks are pasted back at full size (empty above)."""
        extra = bank if len(bank) else None
        if not self.crop_top:
            r = self.vp.run(frame, None if box is None else [box], conf=self.conf, extra=extra)
            r["prompted"] = box is not None
            return r
        h = frame.shape[0]
        y0 = int(round(self.crop_top * h))
        if box is not None:
            box = [box[0], max(box[1], y0) - y0, box[2], box[3] - y0]
            if box[3] <= box[1]:
                box = None  # the box lies above the crop
        if box is None and extra is None:
            return {"masks": np.zeros((0, h, frame.shape[1]), bool), "conf": np.zeros(0), "cls": np.zeros(0, int),
                    "embedding": None, "ms": 0.0, "prompted": False}
        r = self.vp.run(np.ascontiguousarray(frame[y0:]), None if box is None else [box], conf=self.conf, extra=extra)
        full = np.zeros((len(r["masks"]), h, frame.shape[1]), bool)
        full[:, y0:] = r["masks"]
        r["masks"] = full
        r["prompted"] = box is not None
        return r

    def expand(self, frame, focus, veto=None):
        """frame: BGR image; focus: the SegFormer focus area; veto: pixels YOLOE may not add
        (SidewalkNavigator.veto_mask), or None. Steps 3-6 of the module docstring. Returns the expanded focus area as
        "focus", the original as "segformer_focus", YOLOE's kept mask ("yoloe_mask"), the pixels this frame's box added
        ("yoloe_own_mask") and those only memory added ("yoloe_memory_mask"), the matches the veto removed outside the
        focus area ("yoloe_vetoed"), the prompt box, the kept instances' confidences and classes, "yoloe_ran" (False when
        YOLOE did not run: no box and an empty memory), and with the memory "yoloe_bank" (each stored embedding: source
        frame, cosine to the current one, pixels added), "yoloe_embedding" and "yoloe_memory_event" (what
        EmbeddingMemory.update did with this frame's embedding). "yoloe_parts_ms" splits the stage's time: box (prompt-box
        search, CPU), pass (the YOLOE network and its mask postprocess, mostly GPU, plus the copy to the CPU) and merge
        (per-class unions, veto and memory update, CPU)."""
        t0 = time.perf_counter()
        box = inscribed_box(focus)
        t_box = time.perf_counter()
        out = {"focus": focus, "segformer_focus": focus, "yoloe_mask": np.zeros_like(focus),
               "yoloe_memory_mask": np.zeros_like(focus), "yoloe_box": box, "yoloe_conf": [], "yoloe_cls": [],
               "yoloe_ran": False, "yoloe_parts_ms": {"box": round(1000 * (t_box - t0), 2), "pass": 0.0, "merge": 0.0}}
        mem = self.memory
        if mem is not None:
            mem.tick()
        bank = mem.matrix() if mem is not None else np.zeros((0, EMBED_DIM), np.float32)
        if box is None and not len(bank):
            return out
        t_pass = time.perf_counter()
        r = self._run(frame, box, bank)
        t_merge = time.perf_counter()
        # instance classes: 0 = this frame's box, k >= 1 = stored embedding k - 1 (no class 0 without a box)
        cls, masks = (r["cls"] if r["prompted"] else r["cls"] + 1), r["masks"]
        own = masks[cls == 0].any(0) if (cls == 0).any() else np.zeros_like(focus)
        slot = {k - 1: masks[cls == k].any(0) for k in np.unique(cls) if k >= 1}
        raw = own.copy()
        for m in slot.values():
            raw |= m
        if veto is not None:  # SegFormer-confident non-sidewalk: no YOLOE match may add it
            own = own & ~veto
            slot = {i: m & ~veto for i, m in slot.items()}
        # diagnostics: matches outside the focus area that the veto removed
        out["yoloe_vetoed"] = raw & veto & ~focus if veto is not None else np.zeros_like(focus)
        mem_mask = np.zeros_like(focus)
        for m in slot.values():
            mem_mask |= m
        union = own | mem_mask
        grown = focus | union  # every kept match, connected to the focus area or not
        out.update({"focus": grown, "yoloe_mask": union, "yoloe_ran": True,
                    "yoloe_memory_mask": grown & mem_mask & ~own & ~focus,
                    "yoloe_own_mask": own & ~focus,  # pixels this frame's box added (after the veto)
                    "yoloe_conf": [round(float(c), 3) for c in r["conf"]], "yoloe_cls": [int(c) for c in cls]})
        if mem is not None:
            cur = r["embedding"]
            slot_px = {i: int((m & ~own & ~focus).sum()) for i, m in slot.items()}
            sims = bank @ cur if cur is not None and len(bank) else [None] * len(bank)
            out["yoloe_bank"] = [{"slot": i, "frame": e.frame,
                                  "cos": None if s is None else round(float(s), 3), "px": slot_px.get(i, 0)}
                                 for i, (e, s) in enumerate(zip(mem.bank, sims))]
            h, w = focus.shape
            box_frac = 0 if box is None else (box[2] - box[0] + 1) * (box[3] - box[1] + 1) / (h * w)
            out["yoloe_embedding"] = cur
            out["yoloe_memory_event"] = mem.update(cur, box_frac, bool((cls == 0).any()))
        out["yoloe_parts_ms"].update({"pass": round(1000 * (t_merge - t_pass), 2),
                                      "merge": round(1000 * (time.perf_counter() - t_merge), 2)})
        return out


def confirmed_box_mask(tracks, shape):
    """Boolean mask of the confirmed obstacle boxes (guaranteed tracks, coasting included) of a FeatureTracker.update
    result's "tracks", clipped to the frame."""
    h, w = shape
    m = np.zeros(shape, bool)
    for t in tracks:
        if t["state"] != "guaranteed":
            continue
        x, y, bw, bh = t["box"]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = True
    return m


def inscribed_box(mask, step=BOX_STEP):
    """[x1, y1, x2, y2] of the largest-area axis-aligned rectangle lying entirely inside a boolean mask (holes
    included as outside), or None when the mask is empty. Searched on step x step cells that are wholly inside the
    mask, so the rectangle is always inside it and at most step - 1 pixels short of the exact one on each side.

    Row-by-row maximal-rectangle method, vectorised over columns (~0.9 ms; the earlier per-column Python stack took
    ~7.6 ms): per column, height = "in" cells stacked upward ending at this row, and left / right = the widest span a
    rectangle of that height through the column can reach, narrowed by the rows above. The largest area is exact;
    when several rectangles share it, the first row (then leftmost column) to reach it wins, which can differ from the
    stack version (13 of 600 walk A frames, same box size)."""
    h, w = mask.shape
    hc, wc = h // step, w // step
    cells = mask[: hc * step, : wc * step].reshape(hc, step, wc, step).all(axis=(1, 3))
    idx = np.arange(wc)
    height, left, right = np.zeros(wc, int), np.zeros(wc, int), np.full(wc, wc)
    best, rect = 0, None
    for r in range(hc):
        row = cells[r]
        if not row.any():
            height[:], left[:], right[:] = 0, 0, wc
            continue
        height = np.where(row, height + 1, 0)
        run_left = np.maximum.accumulate(np.where(row, 0, idx + 1))  # first column of each run of "in" cells
        run_right = np.minimum.accumulate(np.where(row, wc, idx)[::-1])[::-1]  # one past its last column
        left = np.where(row, np.maximum(left, run_left), 0)
        right = np.where(row, np.minimum(right, run_right), wc)
        area = (right - left) * height
        c = int(np.argmax(area))
        if area[c] > best:
            best, rect = int(area[c]), (int(left[c]), r - int(height[c]) + 1, int(right[c]) - 1, r)
    if rect is None:
        return None
    c1, r1, c2, r2 = rect
    return [int(c1 * step), int(r1 * step), int((c2 + 1) * step - 1), int((r2 + 1) * step - 1)]


def draw_prompt(img, result, scale=1.0, offset=(0, 0)):
    """Draws the YOLOE prompt box of a process() result on img, orange."""
    if result.get("yoloe_box") is not None:
        x1, y1, x2, y2 = result["yoloe_box"]
        cv2.rectangle(img, (int(offset[0] + x1 * scale), int(offset[1] + y1 * scale)),
                      (int(offset[0] + x2 * scale), int(offset[1] + y2 * scale)), BOX_COLOR, 2, cv2.LINE_AA)
    return img
