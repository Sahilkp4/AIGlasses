"""Sobel texture check: flags focus-area pixels whose edge strength is above the normal sidewalk texture for their row
(potholes, cracks, manhole rims).

Runs after segmentation, alongside the colour check. The reference is learned per frame from the focus area itself, so
it needs no labels and no state between frames:
  - Sobel gradient of log brightness, so dark ground is not scored lower for being dark.
  - Texture: the gradient averaged over a wide, short window (WINDOW), over focus pixels only, so kerbs and cars do
    not leak into windows at the focus edge.
  - Normal texture: a smooth curve over image rows, fitted to row-band medians from deep inside the sidewalk-labelled
    focus area. It follows the change with distance, but a fault running across the path cannot set its own row's
    normal.
  - A pixel more than THRESHOLD spreads above normal for its row is flagged; smoother than normal is never flagged.

Holes in the focus area (non-sidewalk regions it fully encloses) and the optional extra area are scored too, but only
sidewalk-labelled pixels feed the reference. Input masks are never changed: rejected pixels only leave the separate
refined masks. Tests: Test Results/Sobel Test Summary.md.
"""
import time

import cv2
import numpy as np

import model_config as cfg

# Values come from model_config.py (edit them there)
WINDOW = cfg.SOBEL_WINDOW  # sliding-window width and height in pixels, odd
THRESHOLD = cfg.SOBEL_THRESHOLD  # NOT MATCH when the local log texture is more than this many spreads above normal for its row
MIN_REFERENCE_PX = cfg.SOBEL_MIN_REFERENCE_PX  # with fewer clean sample pixels the reference is not trusted and nothing is flagged
LOG_SCALE = cfg.SOBEL_LOG_SCALE  # brings log brightness back to about the 0-255 range
EDGE_ERODE = cfg.SOBEL_EDGE_ERODE  # focus-edge pixels left out of the window average, as the edge itself is a strong gradient
REFERENCE_ERODE = cfg.SOBEL_REFERENCE_ERODE  # the reference sample stays this deep inside the focus area
BAND_ROWS = cfg.SOBEL_BAND_ROWS  # rows per reference band
MIN_BAND_PX = cfg.SOBEL_MIN_BAND_PX  # bands with fewer sample pixels are skipped
CURVE_DEGREE = cfg.SOBEL_CURVE_DEGREE  # low enough that one band cannot bend the curve towards itself
MIN_SPREAD = cfg.SOBEL_MIN_SPREAD  # floor on the spread, in log texture units
MIN_WEIGHT = cfg.SOBEL_MIN_WEIGHT  # floor on the share of a window inside the focus area
KSIZE = cfg.SOBEL_KSIZE  # Sobel kernel size
MAD_TO_SD = cfg.COLOR_MAD_TO_SD  # MAD of a normal distribution times this is its SD

KEPT_COLOR = cfg.KEPT_COLOR
REJECTED_COLOR = cfg.REJECTED_COLOR


def fill_holes(mask):
    """mask plus every region it fully encloses (4-connected background not reachable from the border)."""
    flood = np.pad(mask.astype(np.uint8), 1)  # the padding joins all border background, so the seed reaches it
    cv2.floodFill(flood, None, (0, 0), 1)
    return (flood[1:-1, 1:-1] == 0) | mask.astype(bool)


def gradient_magnitude(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    log = (np.log1p(gray.astype(np.float32)) * LOG_SCALE).astype(np.float32)
    gx = cv2.Sobel(log, cv2.CV_32F, 1, 0, ksize=KSIZE)
    gy = cv2.Sobel(log, cv2.CV_32F, 0, 1, ksize=KSIZE)
    return cv2.magnitude(gx, gy)


class SobelTexture:
    def __init__(self, window=WINDOW, threshold=THRESHOLD):
        if any(size < 3 or size % 2 == 0 for size in window):
            raise ValueError(f"window sizes must be odd and at least 3, got {window}")
        if threshold <= 0:
            raise ValueError(f"threshold must be positive, got {threshold}")
        self.window, self.threshold = tuple(window), threshold

    def _texture(self, gradient, region):
        """Log of the windowed edge strength, averaged over the pixels of region only."""
        inside = cv2.erode(region.astype(np.uint8), np.ones((EDGE_ERODE, EDGE_ERODE), np.uint8)).astype(np.float32)
        weight = np.maximum(cv2.blur(inside, self.window), MIN_WEIGHT)
        return np.log1p(cv2.blur(gradient * inside, self.window) / weight)

    @staticmethod
    def _reference(texture, focus, top):
        """Normal texture and spread for each row, from bands deep inside the focus area. top is the first row, so
        bands stay on the same grid wherever the focus area sits."""
        core = cv2.erode(focus.astype(np.uint8), np.ones((REFERENCE_ERODE, REFERENCE_ERODE), np.uint8)).astype(bool)
        rows = np.nonzero(core)[0] + top
        sample = texture[core]
        if sample.size < MIN_REFERENCE_PX:
            return None
        centres, medians, spreads = [], [], []
        for start in range(top // BAND_ROWS * BAND_ROWS, top + len(texture), BAND_ROWS):
            band = sample[(rows >= start) & (rows < start + BAND_ROWS)]
            if band.size >= MIN_BAND_PX:
                median = np.median(band)
                centres.append(start + BAND_ROWS / 2)
                medians.append(median)
                spreads.append(MAD_TO_SD * np.median(np.abs(band - median)))  # scaled to match an SD
        if len(centres) < 2:
            return None
        y = np.arange(top, top + len(texture), dtype=np.float32)
        if len(centres) > CURVE_DEGREE + 1:
            y = np.clip(y, centres[0], centres[-1])
            normal = np.polyval(np.polyfit(centres, medians, CURVE_DEGREE), y)
            spread = np.polyval(np.polyfit(centres, spreads, CURVE_DEGREE), y)
        else:
            normal, spread = np.interp(y, centres, medians), np.interp(y, centres, spreads)
        return {"normal": normal, "spread": np.maximum(spread, MIN_SPREAD), "bands": len(centres), "px": int(sample.size)}

    def verify(self, frame, sidewalk, focus, extra=None):
        """frame: BGR image; sidewalk, focus: boolean masks. Returns the anomaly mask and the refined masks.

        The focus area and the holes it encloses are scored, plus extra (an optional boolean mask, such as the user's
        forward bounding box from navigation.py); extra pixels are scored like holes and never feed the reference. Focus pixels, and the reference built from them, use
        texture averaged over sidewalk-labelled focus pixels alone, so nothing in a hole reaches them; only hole pixels
        average over the filled area."""
        t0 = time.perf_counter()
        anomaly, reference = np.zeros_like(focus), None
        scored = focus if extra is None else focus | extra
        x, y, w, h = cv2.boundingRect(scored.astype(np.uint8))
        if w and h and focus.any():
            margin_x, margin_y = (size // 2 + 1 for size in self.window)  # windows at the focus edge see real pixels
            x0, y0 = max(x - margin_x, 0), max(y - margin_y, 0)
            x1, y1 = min(x + w + margin_x, frame.shape[1]), min(y + h + margin_y, frame.shape[0])
            box = (slice(y0, y1), slice(x0, x1))
            labelled = focus[box] & sidewalk[box]
            gradient = gradient_magnitude(frame[box])
            texture = self._texture(gradient, labelled)
            reference = self._reference(texture, labelled, y0)
            if reference is not None:
                area = fill_holes(focus[box])
                if extra is not None:
                    area |= extra[box]
                holes = area & ~labelled
                if holes.any():  # hole pixels average over the filled area; focus pixels keep their focus-only texture
                    texture[holes] = self._texture(gradient, area)[holes]
                score = (texture - reference["normal"][:, None]) / reference["spread"][:, None]
                anomaly[box] = area & (score > self.threshold)
        return {"anomaly": anomaly, "refined_sidewalk": sidewalk & ~anomaly, "refined_focus": focus & ~anomaly,
                "reference": reference, "sobel_ms": round(1000 * (time.perf_counter() - t0), 2)}


def _tile(img, title, size):
    out = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    cv2.putText(out, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def debug_panel(frame, sidewalk, result):
    """2x2 comparison, same size as frame: original mask, anomalies, refined mask, frame with anomalies highlighted."""
    h, w = frame.shape[:2]
    size = (w // 2, h // 2)
    anomaly, refined = result["anomaly"], result["refined_sidewalk"]

    def paint(mask, color):
        out = np.zeros_like(frame)
        out[mask] = color
        return out

    highlight = frame.copy()
    highlight[refined] = KEPT_COLOR
    highlight = cv2.addWeighted(frame, 0.65, highlight, 0.35, 0)
    highlight[anomaly] = REJECTED_COLOR

    ref = result["reference"]
    stats = f"{ref['bands']} reference bands" if ref else "no reference"
    top = np.hstack([_tile(paint(sidewalk, KEPT_COLOR), "original sidewalk", size),
                     _tile(paint(anomaly, REJECTED_COLOR), f"Sobel anomalies ({stats})", size)])
    bottom = np.hstack([_tile(paint(refined, KEPT_COLOR), "refined sidewalk", size),
                        _tile(highlight, "kept green, rejected magenta", size)])
    return np.vstack([top, bottom])
