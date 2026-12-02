"""Drawing helpers shared by the overlay and still scripts (moved from render_focus_models_RETIRED.py)."""
import cv2
import numpy as np

ORANGE, YELLOW, WHITE = (0, 140, 255), (0, 230, 255), (255, 255, 255)


def wash(img, pred, gt):
    """img washed green where pred and gt agree, red where pred is not labelled, blue where a label was missed."""
    v = img.copy()
    for m, c in ((pred & gt, (0, 170, 0)), (pred & ~gt, (0, 0, 200)), (~pred & gt, (200, 80, 0))):
        v[m] = (0.5 * v[m] + 0.5 * np.array(c)).astype(np.uint8)
    return v


def outline(img, mask, colour, thick=2):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, colour, thick, cv2.LINE_AA)


def dashed_rect(img, b, colour, dash=12):
    x1, y1, x2, y2 = b
    for (a, c) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(int(np.hypot(c[0] - a[0], c[1] - a[1]) // dash), 1)
        for k in range(0, n, 2):
            p = (int(a[0] + (c[0] - a[0]) * k / n), int(a[1] + (c[1] - a[1]) * k / n))
            q = (int(a[0] + (c[0] - a[0]) * min(k + 1, n) / n), int(a[1] + (c[1] - a[1]) * min(k + 1, n) / n))
            cv2.line(img, p, q, colour, 2, cv2.LINE_AA)


def draw_box(img, b, dashed=False):
    if b is not None:
        (dashed_rect if dashed else lambda i, b, c: cv2.rectangle(i, tuple(b[:2]), tuple(b[2:]), c, 2, cv2.LINE_AA))(
            img, b, ORANGE)


def header(img, lines):
    y = 28
    for t in lines:
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        y += 28
