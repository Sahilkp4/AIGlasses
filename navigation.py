"""Navigation: plans a route for the wearer's body across safe sidewalk to a destination on their side of the street.

Runs on top of sidewalk_system.SidewalkNavigator (segmentation, Sobel and colour checks, feature tracking):

  1. User bounding box. The wearer is USER_WIDTH_M (20 in) wide. On flat ground a width W at image row y spans
     W * (y - horizon) / camera_height pixels, whatever the focal length, so only the camera height is calibrated:
     calibrate_camera_height() takes it from the labelled people of dataset_flip (assumed PERSON_HEIGHT_M tall),
     median 1.58 m on walk A, so the box is ~89 px wide at the bottom of a 960x540 frame. The horizon is
     feature_tracking.HORIZON_FRAC.
  2. Forward box. That width, centred on the frame and propagated from the bottom row up to the horizon, is the space
     the wearer takes walking straight on (user_corridor). It is passed to the checks as extra_area, so they score the
     union of their usual area (the focus area and its holes) and this box; their references still come from
     sidewalk pixels only. Along the planned route the box is swept again (swept_mask) to check the route.
  3. Grid. The centre column of the feature-tracking grid (column_lefts) is split at the frame centre into a left
     and a right half, each crossed with the close, middle and far regions (R1-R3, region_tops).
  4. Destination. Two grid cells hold destinations: the close (foreground) cell of the centre-column half matching
     the side-of-street flag (--side; R1, rows 351-540 at 960x540; right: x 480-720, left: x 240-480) and the very
     centre cell (R2, rows 254-351, the full centre column x 240-720). Per row and half, a candidate is the middle of
     the widest run of grid nodes whose footprint is wholly safe sidewalk (the focus area minus confirmed obstacle
     boxes; tentative boxes are ignored) and not blocked; the highest candidates come first, so destinations sit as
     far ahead as the sidewalk allows.
  5. Route. A* over grid nodes CELL px apart, from the bottom centre (the wearer) to the destination. A node stands for
     the user's footprint there: the CELL rows above it, PATH_WIDTH_FACTOR (1.5) times width_px wide, so the route
     keeps a quarter user width of clearance on each side of the body. Moves go up, diagonally up or sideways, never
     back. A footprint touching a confirmed (guaranteed, coasting included) track box is forbidden, and so is one
     touching a pixel that is not walkable or is off the frame (SIDEWALK_ONLY; walkable is the sidewalk-labelled
     pixels plus the focus area, which YOLOE may have grown past them): holes and road block it, while sidewalk
     outside the focus area is passable but costed as unsafe. Each step costs
     UNSAFE_WEIGHT * (unsafe share of its footprint) + SIDE_PENALTY * (share on a box's less clear side) + its length
     in user widths: safest first, then the clearer side of each obstacle, then shortest.
     Side of street: with nothing in the way the route goes to the best destination in the flag's half. When a
     confirmed box touches the straight way there, or no route reaches it, the flag is dropped (flag_overridden):
     the best reachable destination of each half (up to MAX_DEST_TRIES rows each) is routed and the route with the
     least unsafe ground, then the furthest destination, then the shortest length wins, so obstacles on either side
     can be passed on either side. Side choice per obstacle: for every confirmed box the straight line to the
     destination runs into, the side with more safe sidewalk pixels in a strip one footprint width wide beside it is
     preferred; passing on the other side costs SIDE_PENALTY instead of being walled off, so routes through several
     obstacles stay possible. Status no_path when no destination is reachable.

Output: one JSON line per frame with the destination, waypoints, side choices, status (ok, unsafe,
no_path, no_destination; unsafe when the route uses sidewalk outside the focus area), flag_overridden and chosen_half, the lateral offset in metres of the route ~1 m ahead and a steer word.

  python3 navigation.py --calibrate
  python3 navigation.py --source data/dataset_flip --first 1 --last 60 --side right   # JSON lines only

The route is drawn (draw_route) on the overlay video of simulate_sidewalk.py --video, the full-system overlay.
"""
import argparse
import glob
import heapq
import json
import os
import sys
import time

import cv2
import numpy as np

from feature_tracking import HORIZON_FRAC, column_lefts, region_tops

# sidewalk_system imports this module (SidewalkNavigator runs navigate()), so it is only imported inside main()

USER_WIDTH_M = 0.508  # 20 inches
PERSON_HEIGHT_M = 1.7  # assumed height of a labelled person, for calibration
CAMERA_HEIGHT_M = 1.58  # median of calibrate_camera_height() on walk A (38 people)
CALIB_MIN_BELOW_PX = 26  # calibration: people whose feet are closer to the horizon than this are skipped (960 wide)
CALIB_MIN_HEIGHT_PX = 20  # and people shorter than this
CELL = 8  # grid node spacing in pixels (960x540); also the footprint height
MIN_WIDTH_PX = 3.0  # rows where the user is narrower than this are too close to the horizon to plan
UNSAFE_WEIGHT = 1000.0  # step cost per unit of unsafe footprint share: safest first, then shortest
MAX_DEST_TRIES = 12  # destination rows tried per half, top down, before giving up
DEST_REGIONS = 3  # centre-column halves are split into regions R1..R3 (close, middle, far)
SIDEWALK_ONLY = True  # the whole route footprint must stay on walkable pixels (sidewalk | focus; holes and road block it);
# sidewalk outside the focus area is passable but costed as unsafe
SIDE_PENALTY = 50.0  # step cost per unit of footprint share on the less clear side of a confirmed box
PATH_WIDTH_FACTOR = 1.5  # the route's footprint is this many user widths wide: the body plus clearance either side
LOOKAHEAD_WIDTHS = 2.0  # steer from the route point about this many user widths (~1 m) along it
STRAIGHT_M = 0.15  # lateral offsets below this steer straight
DATASET = "data/dataset_flip"
CALIB_WIDTH = 960  # calibration works at the live frame width (sidewalk_system.LIVE_W)

ROUTE_COLOR = (255, 255, 0)  # padding band: the footprint swept along the route, PATH_WIDTH_FACTOR user widths wide
LINE_COLOR = (255, 255, 255)  # route line (the user's centre), drawn over a black edge
DEST_COLOR = (255, 0, 255)
WALL_COLOR = (0, 0, 160)


def horizon_row(height):
    return HORIZON_FRAC * height


def width_px(y, height, cam_h=CAMERA_HEIGHT_M):
    """Pixel width of the user (USER_WIDTH_M) standing on flat ground at image row y; 0 at and above the horizon."""
    return np.maximum((np.asarray(y, float) - horizon_row(height)) * USER_WIDTH_M / cam_h, 0.0)


def lateral_m(x, y, height, width, cam_h=CAMERA_HEIGHT_M):
    """Sideways ground offset in metres of image point (x, y) from straight ahead (the frame centre)."""
    return (x - width / 2) * cam_h / max(y - horizon_row(height), 1e-6)


def calibrate_camera_height(dataset=DATASET, first=1, last=600):
    """Camera height in metres from the person labels of dataset_flip (labelme JSON at 3840 wide), each assumed
    PERSON_HEIGHT_M tall: h_cam = PERSON_HEIGHT_M * (feet row - horizon) / person height in pixels. Returns
    (median, per-person estimates)."""
    estimates = []
    for k in range(first, last + 1):
        path = os.path.join(dataset, f"{k:06d}.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            d = json.load(f)
        scale = CALIB_WIDTH / d.get("imageWidth", 3840)
        height = d.get("imageHeight", 2160) * scale
        horizon = horizon_row(height)
        for s in d["shapes"]:
            if not s["label"].startswith("person"):
                continue
            p = np.array(s["points"], float) * scale
            feet, h = p[:, 1].max(), p[:, 1].max() - p[:, 1].min()
            if feet - horizon >= CALIB_MIN_BELOW_PX and h >= CALIB_MIN_HEIGHT_PX:
                estimates.append(PERSON_HEIGHT_M * (feet - horizon) / h)
    if not estimates:
        raise RuntimeError(f"no usable person labels in {dataset} frames {first}-{last}")
    return float(np.median(estimates)), estimates


def user_corridor(height, width, cam_h=CAMERA_HEIGHT_M, centre_x=None):
    """The user's forward bounding box: boolean mask, USER_WIDTH_M wide on the ground, centred on centre_x (default
    the frame centre), from the bottom row up to the horizon."""
    cx = width / 2 if centre_x is None else centre_x
    mask = np.zeros((height, width), bool)
    half = width_px(np.arange(height), height, cam_h) / 2
    for y in np.flatnonzero(half > 0):
        x0, x1 = max(int(round(cx - half[y])), 0), min(int(round(cx + half[y])), width)
        mask[y, x0:x1] = True
    return mask


def centre_halves(height, width):
    """The centre grid column split at the frame centre: {"left": [...], "right": [...]}, each a list of
    (name, x0, y0, x1, y1) for the close, middle and far regions (R1-R3)."""
    lefts = column_lefts(width) + [float(width)]
    c0, c1 = lefts[1], lefts[2]
    tops = region_tops(height)
    names = ("close", "middle", "far")
    out = {"left": [], "right": []}
    for r in range(DEST_REGIONS):
        bottom = height if r == 0 else tops[r - 1]
        out["left"].append((names[r], c0, tops[r], width / 2, bottom))
        out["right"].append((names[r], width / 2, tops[r], c1, bottom))
    return out


def _box_sum(integral, y0, y1, x0, x1):
    """Sums of the integral image over rows [y0, y1) x cols [x0, x1), vectorised."""
    return integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]


class Planner:
    """Footprint costs on a grid of nodes for one frame, and A* over them."""

    def __init__(self, safe, hard, cam_h=CAMERA_HEIGHT_M, allowed=None):
        self.H, self.W = safe.shape
        self.cam_h = cam_h
        self.safe, self.hard = safe, hard
        # grid rows from the bottom up, while the user is wide enough to plan; columns include the frame centre
        ys = np.arange(self.H - 1, horizon_row(self.H), -CELL)
        self.ys = ys[width_px(ys, self.H, cam_h) >= MIN_WIDTH_PX].astype(int)
        self.xs = np.arange(0, self.W, CELL).astype(int)
        self.widths = width_px(self.ys, self.H, cam_h)  # user width per grid row: step lengths are in these units
        self.foot = PATH_WIDTH_FACTOR * self.widths  # footprint width per grid row: the space the route must keep clear
        self.start = (0, int(np.argmin(np.abs(self.xs - self.W / 2))))
        n_i, n_j = len(self.ys), len(self.xs)
        self.unsafe = np.zeros((n_i, n_j))
        self.blocked = np.zeros((n_i, n_j), bool)
        self.penalty = np.zeros((n_i, n_j))
        iu = cv2.integral((~safe).astype(np.uint8))
        ih = cv2.integral(hard.astype(np.uint8))
        # pixels outside allowed (e.g. not sidewalk-labelled) are forbidden like a confirmed box; None allows them
        io = None if allowed is None else cv2.integral((~allowed).astype(np.uint8))
        for i, y0, y1, x0, x1, cx0, cx1, total, off in self._rows():
            self.unsafe[i] = (_box_sum(iu, y0, y1, cx0, cx1) + off) / np.maximum(total, 1)  # off-frame: unsafe
            self.blocked[i] = _box_sum(ih, y0, y1, cx0, cx1) > 0
            if io is not None:  # the whole footprint must lie on allowed pixels and in the frame
                self.blocked[i] |= (_box_sum(io, y0, y1, cx0, cx1) > 0) | (off > 0)

    def _rows(self):
        """Per grid row: (i, y0, y1, x0, x1, clipped x0, clipped x1, footprint px, off-frame px), vectorised over
        columns."""
        for i in range(len(self.ys)):
            y0, y1 = max(self.ys[i] - CELL + 1, 0), self.ys[i] + 1
            half = self.foot[i] / 2
            x0 = np.round(self.xs - half).astype(int)
            x1 = np.round(self.xs + half).astype(int) + 1
            cx0, cx1 = np.clip(x0, 0, self.W), np.clip(x1, 0, self.W)
            total = (x1 - x0) * (y1 - y0)
            yield i, y0, y1, x0, x1, cx0, cx1, total, total - (cx1 - cx0) * (y1 - y0)

    def footprint(self, i, j):
        """(y0, y1, x0, x1) of node (i, j), unclipped (x may run outside the frame)."""
        y = self.ys[i]
        half = self.foot[i] / 2
        return max(y - CELL + 1, 0), y + 1, int(round(self.xs[j] - half)), int(round(self.xs[j] + half)) + 1

    def set_penalty(self, mask):
        """Soft side preference: every node's footprint share inside mask (or none), costed SIDE_PENALTY in A*."""
        self.penalty[:] = 0
        if mask is None or not mask.any():
            return
        ip = cv2.integral(mask.astype(np.uint8))
        for i, y0, y1, x0, x1, cx0, cx1, total, off in self._rows():
            self.penalty[i] = _box_sum(ip, y0, y1, cx0, cx1) / np.maximum(total, 1)

    def destinations(self, zones):
        """Destination candidates, highest row first. zones: (half, x0, y0, x1, y1) cells. Per row and half, the
        middle node of the widest run of nodes inside a zone whose footprint is wholly safe and not blocked. Returns
        {half: [(i, j), ...]}."""
        out = {}
        for i in range(len(self.ys) - 1, -1, -1):  # top (far) first
            y = self.ys[i]
            for half in dict.fromkeys(z[0] for z in zones):
                cols = np.zeros(len(self.xs), bool)
                for h, x0, y0, x1, y1 in zones:
                    if h == half and y0 <= y < y1:
                        cols |= (self.xs >= x0) & (self.xs < x1)
                ok = np.flatnonzero(cols & (self.unsafe[i] == 0) & ~self.blocked[i])
                if not ok.size:
                    continue
                runs = np.split(ok, np.flatnonzero(np.diff(ok) > 1) + 1)
                best = max(runs, key=len)
                out.setdefault(half, []).append((i, int(best[len(best) // 2])))
        return out

    def astar(self, goal):
        """Lowest-cost node path from start to goal, or None. Moves: up, up-left, up-right, left, right. A step costs
        UNSAFE_WEIGHT * unsafe share + SIDE_PENALTY * penalty share + its length in user widths."""
        n_i, n_j = self.unsafe.shape
        w_max = float(self.widths[0])
        gy, gx = self.ys[goal[0]], self.xs[goal[1]]
        h = lambda n: np.hypot(self.xs[n[1]] - gx, self.ys[n[0]] - gy) / w_max
        best = {self.start: 0.0}
        came = {}
        heap = [(h(self.start), 0.0, self.start)]
        while heap:
            _, g, node = heapq.heappop(heap)
            if node == goal:
                path = [node]
                while node in came:
                    node = came[node]
                    path.append(node)
                return path[::-1]
            if g > best.get(node, np.inf):
                continue
            i, j = node
            for di, dj in ((1, 0), (1, -1), (1, 1), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if not (0 <= ni < n_i and 0 <= nj < n_j) or self.blocked[ni, nj]:
                    continue
                ng = (g + UNSAFE_WEIGHT * self.unsafe[ni, nj] + SIDE_PENALTY * self.penalty[ni, nj]
                      + self.step_len(node, (ni, nj)))
                if ng < best.get((ni, nj), np.inf):
                    best[(ni, nj)], came[(ni, nj)] = ng, node
                    heapq.heappush(heap, (ng + h((ni, nj)), ng, (ni, nj)))
        return None

    def step_len(self, a, b):
        """Length of the step a -> b in user widths (about ground distance)."""
        (i0, j0), (i1, j1) = a, b
        return np.hypot(self.xs[j1] - self.xs[j0], self.ys[i1] - self.ys[i0]) / ((self.widths[i0] + self.widths[i1]) / 2)

    def route_score(self, path):
        """(unsafe sum, length in user widths) of a path, the start node excluded."""
        return (float(sum(self.unsafe[n] for n in path[1:])),
                float(sum(self.step_len(a, b) for a, b in zip(path, path[1:]))))

    def straight_line(self, goal):
        """Nodes on the straight line from start to goal, one per grid row."""
        (i0, j0), (i1, j1) = self.start, goal
        if i1 == i0:
            return [self.start, goal]
        return [(i, int(round(j0 + (j1 - j0) * (i - i0) / (i1 - i0)))) for i in range(i0, i1 + 1)]

    def swept(self, nodes):
        """Union of the clipped footprints of nodes."""
        mask = np.zeros((self.H, self.W), bool)
        for i, j in nodes:
            y0, y1, x0, x1 = self.footprint(i, j)
            mask[y0:y1, max(x0, 0):min(x1, self.W)] = True
        return mask


def box_mask(shape, boxes):
    mask = np.zeros(shape, bool)
    H, W = shape
    for x, y, w, h in boxes:
        x0, y0 = max(int(round(x)), 0), max(int(round(y)), 0)
        x1, y1 = min(int(round(x + w)), W), min(int(round(y + h)), H)
        mask[y0:y1, x0:x1] = True
    return mask


def choose_sides(planner, goal, confirmed):
    """For each confirmed track the straight route to goal runs into, the side (left or right) with more safe
    sidewalk pixels in a strip one footprint width (PATH_WIDTH_FACTOR user widths) wide beside its box, over its
    rows. Returns (side choices, penalty mask: the other side's strip, where passing costs SIDE_PENALTY)."""
    H, W = planner.H, planner.W
    straight = planner.swept(planner.straight_line(goal))
    penalty = np.zeros((H, W), bool)
    sides = []
    for t in confirmed:
        x, y, w, h = t["box"]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x1 <= x0 or y1 <= y0 or not straight[y0:y1, x0:x1].any():
            continue
        wb = max(int(round(PATH_WIDTH_FACTOR * float(width_px(y1, H, planner.cam_h)))), 1)  # footprint width
        left = int(planner.safe[y0:y1, max(x0 - wb, 0):x0].sum())
        right = int(planner.safe[y0:y1, x1:min(x1 + wb, W)].sum())
        if left == right:  # tie: the side nearer the straight line at the box's bottom
            line_x = W / 2 + (planner.xs[goal[1]] - W / 2) * (H - y1) / max(H - planner.ys[goal[0]], 1)
            side = "left" if abs(line_x - x0) <= abs(line_x - x1) else "right"
        else:
            side = "left" if left > right else "right"
        if side == "left":
            penalty[y0:y1, x1:min(x1 + wb, W)] = True
        else:
            penalty[y0:y1, max(x0 - wb, 0):x0] = True
        sides.append({"id": t["id"], "side": side, "left_safe_px": left, "right_safe_px": right,
                      "box": [int(x0), int(y0), int(x1), int(y1)]})
    return sides, penalty


def passed_side(planner, path, box):
    """Which side of box (x0, y0, x1, y1) the path passes: the route's mean x over the box's rows against the box
    centre; None when the route does not reach those rows."""
    x0, y0, x1, y1 = box
    xs = [planner.xs[j] for i, j in path if y0 <= planner.ys[i] < y1 + CELL]
    if not xs:
        return None
    return "left" if np.mean(xs) < (x0 + x1) / 2 else "right"


def simplify(points):
    """Keeps the end points and the points where the direction changes."""
    if len(points) <= 2:
        return points
    out = [points[0]]
    for a, b, c in zip(points, points[1:], points[2:]):
        if (b[0] - a[0], b[1] - a[1]) != (c[0] - b[0], c[1] - b[1]):
            out.append(b)
    out.append(points[-1])
    return out


def navigate(result, side="right", cam_h=CAMERA_HEIGHT_M):
    """Plans the route for one SidewalkNavigator.process() result, considering confirmed obstacles only. Returns a
    dict (JSON-ready except "swept", "walls", "hard" and "safe", masks for drawing)."""
    t0 = time.perf_counter()
    focus = result["focus"]
    H, W = focus.shape
    # only confirmed obstacles count: tentative boxes are ignored, so they stay safe sidewalk
    confirmed = [t for t in result.get("tracks", []) if t["state"] == "guaranteed"]
    hard = box_mask((H, W), [t["box"] for t in confirmed])
    safe = focus & ~hard
    planner = Planner(safe, hard, cam_h, result.get("walkable", result["sidewalk"]) if SIDEWALK_ONLY else None)
    halves = centre_halves(H, W)
    other = "left" if side == "right" else "right"
    # destination cells: the flag's close (foreground) cell and the full-width middle centre cell
    zones = [(side,) + tuple(halves[side][0][1:])] + [(h,) + tuple(halves[h][1][1:]) for h in (side, other)]
    out = {"side": side, "destination": None, "path": [], "sides": [], "status": "no_destination",
           "flag_overridden": False, "chosen_half": None,
           "swept": None, "walls": None, "hard": hard, "safe": safe}
    candidates = planner.destinations(zones)
    plans = {}

    def plan_to(goal):
        if goal not in plans:
            sides, penalty = choose_sides(planner, goal, confirmed)
            planner.set_penalty(penalty if sides else None)
            plans[goal] = (sides, planner.astar(goal))
        return plans[goal]

    def best_in(half):
        """Highest candidate of this half that a route reaches, trying up to MAX_DEST_TRIES rows top down."""
        for goal in candidates.get(half, [])[:MAX_DEST_TRIES]:
            sides, path = plan_to(goal)
            if path is not None:
                return goal, sides, path
        return None

    chosen = None
    preferred = candidates.get(side, [])
    if preferred:  # the flag's side, while no confirmed obstacle affects the straight way to its best destination
        sides, path = plan_to(preferred[0])
        if path is not None and not sides:
            chosen = (preferred[0], sides, path, side)
    if chosen is None and candidates:
        # an obstacle affects the route (or the flag's side has no reachable destination): either half may be used;
        # safest route first, then the furthest destination, then the shortest
        out["flag_overridden"] = True
        options = []
        for h in (side, other):
            r = best_in(h)
            if r is not None:
                unsafe, length = planner.route_score(r[2])
                options.append(((round(unsafe, 3), planner.ys[r[0][0]], length, h != side), r + (h,)))
        if options:
            chosen = min(options, key=lambda o: o[0])[1]
    if candidates:
        out["status"] = "no_path"
    if chosen is not None:
        goal, sides, path, half = chosen
        out["chosen_half"] = half
        out["sides"] = [dict(s, passed=passed_side(planner, path, s["box"])) for s in sides]
        points = [(int(planner.xs[j]), int(planner.ys[i])) for i, j in path]
        swept = planner.swept(path)
        swept_px = max(int(swept.sum()), 1)
        unsafe_frac = float((swept & ~safe).sum()) / swept_px
        through_hard = int((planner.swept(path[1:]) & hard).sum())  # the wearer's own start footprint is exempt
        out.update({"destination": list(points[-1]), "path": [list(p) for p in simplify(points)],
                    "path_unsafe_frac": round(unsafe_frac, 3), "path_hard_px": through_hard, "swept": swept})
        out["status"] = "unsafe" if unsafe_frac > 0 else "ok"
        # steer: the route point about LOOKAHEAD_WIDTHS user widths along it
        along, look = 0.0, points[-1]
        for a, b in zip(path, path[1:]):
            along += planner.step_len(a, b)
            if along >= LOOKAHEAD_WIDTHS:
                look = (int(planner.xs[b[1]]), int(planner.ys[b[0]]))
                break
        lat = lateral_m(look[0], look[1], H, W, cam_h)
        out["lateral_m"] = round(float(lat), 2)
        out["steer"] = "straight" if abs(lat) < STRAIGHT_M else ("right" if lat > 0 else "left")
    out["start_blocked"] = bool(planner.blocked[planner.start])
    out["nav_ms"] = round(1000 * (time.perf_counter() - t0), 2)
    return out


def draw_route(img, nav, scale=1.0, offset=(0, 0), text=True):
    """Draws the planned route of nav (a navigate() result) onto img in place, for a frame drawn at scale and offset:
    the swept footprint band, the side walls, the route line, the destination and a status line."""
    ox, oy = offset
    if nav["swept"] is not None or nav["walls"] is not None:
        H, W = nav["hard"].shape
        size = (int(round(W * scale)), int(round(H * scale)))
        tile = img[oy:oy + size[1], ox:ox + size[0]]
        if nav["swept"] is not None:
            swept = cv2.resize(nav["swept"].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
            tint = tile.copy()
            tint[swept] = ROUTE_COLOR
            tile[:] = cv2.addWeighted(tile, 0.55, tint, 0.45, 0)
            contours, _ = cv2.findContours(swept.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(tile, contours, -1, ROUTE_COLOR, 1)  # the padding's edge
        if nav["walls"] is not None:
            walls = cv2.resize(nav["walls"].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(walls, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(tile, contours, -1, WALL_COLOR, 1)
    pt = lambda p: (int(round(ox + p[0] * scale)), int(round(oy + p[1] * scale)))
    if nav["path"]:
        line = [np.array([pt(p) for p in nav["path"]], np.int32)]
        cv2.polylines(img, line, False, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.polylines(img, line, False, LINE_COLOR, 2, cv2.LINE_AA)
    if nav["destination"]:
        cv2.circle(img, pt(nav["destination"]), max(int(6 * scale), 3), DEST_COLOR, 2)
    if text:
        line = f"{nav['status']}  side {nav['side']}"
        if "steer" in nav:
            line += f"  steer {nav['steer']} ({nav['lateral_m']:+.2f} m)"
        for s in nav["sides"]:
            line += f"  #{s['id']}->{s['side']}"
        org = (ox + 8, oy + 40) if offset != (0, 0) else (8, 20)
        cv2.putText(img, line, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def frames_from(source, first, last):
    """(frame index, BGR frame) from a directory of jpgs (1-based first..last), a video file or a camera index."""
    if os.path.isdir(source):
        paths = sorted(glob.glob(os.path.join(source, "*.jpg")))[first - 1:last if last else None]
        for k, p in enumerate(paths):
            yield first - 1 + k, cv2.imread(p)
        return
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield i, frame
        i += 1


def json_fields(nav):
    """The JSON-ready part of a navigate() result."""
    return {k: v for k, v in nav.items() if k not in ("swept", "walls", "hard", "safe")}


def main():
    """Navigation JSON lines alone. The full system with navigation is sidewalk_system.py; its overlay video is
    simulate_sidewalk.py --video."""
    from feature_tracking import add_tracking_args, tracker
    from sidewalk_system import SidewalkNavigator, add_color_args, add_yoloe_args, camera_frame, color_check, yoloe_check
    from sobel_texture import THRESHOLD, WINDOW, SobelTexture

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", help="video file, camera index or directory of jpgs (e.g. data/dataset_flip)")
    ap.add_argument("--first", type=int, default=1, help="first frame of a jpg directory, 1-based")
    ap.add_argument("--last", type=int, default=0, help="last frame of a jpg directory, inclusive (0: all)")
    ap.add_argument("--side", choices=("left", "right"), default="right", help="side-of-street flag")
    ap.add_argument("--camera-height", type=float, default=CAMERA_HEIGHT_M, help="camera height above ground, m")
    ap.add_argument("--calibrate", action="store_true",
                    help="estimate the camera height from the person labels of dataset_flip and exit")
    ap.add_argument("--device")
    ap.add_argument("--sobel", action=argparse.BooleanOptionalAction, default=True, help="run the Sobel texture check")
    ap.add_argument("--sobel-window", type=int, nargs=2, default=WINDOW, metavar=("W", "H"))
    ap.add_argument("--sobel-threshold", type=float, default=THRESHOLD)
    add_color_args(ap)
    add_tracking_args(ap)
    add_yoloe_args(ap)
    args = ap.parse_args()

    if args.calibrate:
        median, est = calibrate_camera_height(args.source if args.source and os.path.isdir(args.source) else DATASET,
                                              args.first, args.last or 600)
        p = np.percentile(est, [10, 25, 50, 75, 90])
        print(json.dumps({"camera_height_m": round(median, 3), "people": len(est),
                          "percentiles_10_25_50_75_90": [round(float(v), 2) for v in p],
                          "user_width_px_at_bottom_960x540": round(float(width_px(540, 540, median)), 1)}))
        return 0
    if not args.source:
        ap.error("--source is required unless --calibrate")

    nav = SidewalkNavigator(args.device, SobelTexture(args.sobel_window, args.sobel_threshold) if args.sobel else None,
                            color_check(args), tracker(args), side=args.side, camera_height=args.camera_height,
                            yoloe=yoloe_check(args))
    status_counts, hard_frames = {}, 0
    for i, frame in frames_from(args.source, args.first, args.last):
        frame = camera_frame(frame)
        r = nav.process(frame, i)
        n = r["navigation"]
        status_counts[n["status"]] = status_counts.get(n["status"], 0) + 1
        hard_frames += bool(n.get("path_hard_px"))
        line = {"frame": i + 1 if os.path.isdir(args.source) else i, **json_fields(n), "latency_ms": r["latency_ms"]}
        print(json.dumps(line, separators=(",", ":")), flush=True)
    print(json.dumps({"summary": status_counts, "frames_through_confirmed": hard_frames}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
