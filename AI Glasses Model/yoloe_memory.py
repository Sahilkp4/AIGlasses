"""Memory of past YOLOE prompt embeddings, fed back to YOLOE as extra classes (yoloe_expand.YoloeExpand).

A sliding window of the last `size` prompt embeddings (512-d, one per frame's prompt box), all scored in the same YOLOE
pass as this frame's prompt. Per session only: the memory starts empty (reset()) and is never written to disk.

Per frame (YoloeExpand.expand):
  tick()    advance the frame counter
  use       every stored embedding is fed to YOLOE, before this frame's own is stored (a frame never matches itself)
  update()  this frame's embedding is appended and, when the window holds more than `size`, the oldest is dropped.
            Not updated:
              no prompt  the frame has no focus area (or one too thin for a prompt box)
              gated      its prompt box covers < min_box of the frame, or the box's own class kept no YOLOE instance;
                         gate=False turns this off

A stored embedding is real sidewalk but can match a different surface later, so the SegFormer veto
(yoloe_expand.VETO_PROB) applies to every memory match.
Tests: Test Results/YOLOE System Summary.md and YOLOE Embedding Memory Test Summary.md.
"""
from dataclasses import dataclass

import numpy as np

import model_config as cfg

# Values come from model_config.py (edit them there)
SIZE = cfg.YOLOE_MEMORY_SIZE  # sliding window: the last SIZE stored embeddings
GATE = cfg.YOLOE_MEMORY_GATE  # store only embeddings whose prompt box is big enough and found a match
MIN_BOX = cfg.YOLOE_MEMORY_MIN_BOX  # gate: least prompt-box share of the frame
EMBED_DIM = cfg.YOLOE_EMBED_DIM  # prompt embedding size (fixed by YOLOE)


@dataclass
class Entry:
    emb: np.ndarray
    frame: int  # frame index the embedding came from


class EmbeddingMemory:
    def __init__(self, size=SIZE, gate=GATE, min_box=MIN_BOX):
        self.size, self.gate, self.min_box = size, gate, min_box
        self.reset()

    def reset(self):
        self.bank = []  # oldest first
        self.t = -1  # current frame index (advanced by tick)

    def describe(self):
        return {"window": self.size, "gate": self.gate, "min_box": self.min_box}

    def tick(self):
        """Start a new frame."""
        self.t += 1

    def matrix(self):
        return np.stack([e.emb for e in self.bank]) if self.bank else np.zeros((0, EMBED_DIM), np.float32)

    def update(self, emb, box_frac, kept_own):
        """Considers this frame's prompt embedding (None: no focus area / prompt box). box_frac: prompt box area / frame
        area; kept_own: whether the prompt's own class kept a YOLOE instance. Returns what happened ("no prompt",
        "gated", "added", "slid": added and the oldest dropped)."""
        if emb is None:
            return "no prompt"
        if self.gate and (box_frac < self.min_box or not kept_own):
            return "gated"
        self.bank.append(Entry(np.asarray(emb, np.float32), self.t))
        if len(self.bank) > self.size:
            self.bank.pop(0)
            return "slid"
        return "added"
