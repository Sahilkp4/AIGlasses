"""Navigation: plans a route for the wearer's body across safe sidewalk to a destination on their side of the street.

Runs last in sidewalk_system.SidewalkNavigator.process, after segmentation, the checks and feature tracking:
  1. User width: USER_WIDTH_M on flat ground spans USER_WIDTH_M * (y - horizon) / camera height pixels at image row y,
     whatever the focal length, so only the camera height is calibrated (calibrate_camera_height(), from the labelled
     people of dataset_flip). The horizon is feature_tracking.HORIZON_FRAC.
  2. Forward box (user_corridor): that width, centred, from the bottom row up to the horizon. The checks score it too.
  3. Destinations: the close cell of the --side half of the centre column, and the middle centre cell. Per row and
     half, the middle of the widest run of grid nodes whose footprint is wholly safe sidewalk (the focus area minus
     confirmed obstacle boxes); the furthest rows first.
  4. Route: A* over grid nodes CELL px apart, from the bottom centre (the wearer). A node is the user's footprint,
     PATH_WIDTH_FACTOR user widths wide. A footprint touching a confirmed obstacle box, or a pixel that is not walkable
     or is off the frame, is forbidden. Step cost: UNSAFE_WEIGHT * unsafe share + SIDE_PENALTY * share on an obstacle's
     less clear side + length in user widths. Destinations no path can reach (Planner.reachable, one sweep up the
     grid) are skipped without running A*; the result is unchanged.
  5. Side of street: with nothing in the way the route goes to the --side half. When a confirmed obstacle is in the
     way or no route reaches it, both halves are routed and the safest, then furthest, then shortest route wins.

Output per frame: the destination, waypoints, side choices, status (ok, unsafe, no_path, no_destination),
flag_overridden, chosen_half, the lateral offset of the route ~1 m ahead and a steer word.
Tests: Test Results/Navigation Test Summary.md.

Planner choice (NAV_PLANNER, --nav-planner): the default is "dp" (since Dec 5). Steps 3-5 above are the "astar"
planner, kept for comparison. "dp" and the other planners are in nav_planners.py. Its default rule ("smooth", since
late Dec 6) follows the last route (carried between frames with carry()), bends only as much as obstacles need with a
margin, eases back to straight, smooths the line and rate-limits the cue; Point C on the furthest reachable rows,
with the whole padded width clear
along the route. Comparison: Test Results/Navigation Planner Test Summary.md.

  python3 "AI Glasses Model/navigation.py" --calibrate
  python3 "AI Glasses Model/navigation.py" --source data/dataset_flip --first 1 --last 60 --side right   # JSON lines only

The route is drawn (draw_route) on the overlay video of Evaluation and Overlays/simulate_sidewalk.py --video.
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

import model_config as cfg
from feature_tracking import HORIZON_FRAC, column_lefts, region_tops

# sidewalk_system imports this module (SidewalkNavigator runs navigate()), so it is only imported inside main()

# Values come from model_config.py (edit them there)
USER_WIDTH_M = cfg.NAV_USER_WIDTH_M  # 20 inches
PERSON_HEIGHT_M = cfg.NAV_PERSON_HEIGHT_M  # assumed height of a labelled person, for calibration
CAMERA_HEIGHT_M = cfg.NAV_CAMERA_HEIGHT_M  # median of calibrate_camera_height() on walk A (38 people)
CALIB_MIN_BELOW_PX = cfg.NAV_CALIB_MIN_BELOW_PX  # calibration: people whose feet are closer to the horizon than this are skipped (960 wide)
CALIB_MIN_HEIGHT_PX = cfg.NAV_CALIB_MIN_HEIGHT_PX  # and people shorter than this
CELL = cfg.NAV_CELL  # grid node spacing in pixels (960x540); also the footprint height
MIN_WIDTH_PX = cfg.NAV_MIN_WIDTH_PX  # rows where the user is narrower than this are too close to the horizon to plan
UNSAFE_WEIGHT = cfg.NAV_UNSAFE_WEIGHT  # step cost per unit of unsafe footprint share: safest first, then shortest
MAX_DEST_TRIES = cfg.NAV_MAX_DEST_TRIES  # destination rows tried per half, top down, before giving up
DEST_REGIONS = cfg.NAV_DEST_REGIONS  # centre-column halves are split into regions R1..R3 (close, middle, far)
SIDEWALK_ONLY = cfg.NAV_SIDEWALK_ONLY  # the whole route footprint must stay on walkable pixels (sidewalk | focus; holes and road block it);
# sidewalk outside the focus area is passable but costed as unsafe
SIDE_PENALTY = cfg.NAV_SIDE_PENALTY  # step cost per unit of footprint share on the less clear side of a confirmed box
PATH_WIDTH_FACTOR = cfg.NAV_PATH_WIDTH_FACTOR  # the route's footprint is this many user widths wide: the body plus clearance either side
LOOKAHEAD_WIDTHS = cfg.NAV_LOOKAHEAD_WIDTHS  # steer from the route point about this many user widths (~1 m) along it
STRAIGHT_M = cfg.NAV_STRAIGHT_M  # lateral offsets below this steer straight
DATASET = cfg.NAV_DATASET
PLANNER = cfg.NAV_PLANNER  # "astar" (below) or a nav_planners.py planner
CALIB_WIDTH = cfg.NAV_CALIB_WIDTH  # calibration works at the live frame width (sidewalk_system.LIVE_W)

ROUTE_COLOR = cfg.ROUTE_COLOR  # padding band: the footprint swept along the route, PATH_WIDTH_FACTOR user widths wide
LINE_COLOR = cfg.LINE_COLOR  # route line (the user's centre), drawn over a black edge
DEST_COLOR = cfg.DEST_COLOR
WALL_COLOR = cfg.WALL_COLOR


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

    def reachable(self):
        """Boolean (rows, columns) grid of the nodes a path from start can reach, whatever the costs. Moves never go
        down, so one sweep up the rows is exact: a row is seeded from the reachable nodes below it (straight and
        diagonal), and each seed spreads along its run of unblocked nodes. The start node counts even when blocked, as
        in astar(), which only checks the nodes it steps to. Computed once per planner (costs do not change it)."""
        if getattr(self, "_reach", None) is not None:
            return self._reach
        n_i, n_j = self.blocked.shape
        free = ~self.blocked
        reach = np.zeros((n_i, n_j), bool)
        s = self.start[1]
        for i in range(n_i):
            if i == 0:  # left / right steps from the start node
                seed = np.zeros(n_j, bool)
                seed[max(s - 1, 0)] = seed[min(s + 1, n_j - 1)] = True
            else:
                below = reach[i - 1]
                seed = below.copy()
                seed[1:] |= below[:-1]
                seed[:-1] |= below[1:]
            seed &= free[i]
            run = np.cumsum(np.r_[True, free[i][1:] != free[i][:-1]])  # one id per run of equal values
            hit = np.zeros(run[-1] + 1, bool)
            hit[run[seed]] = True
            reach[i] = free[i] & hit[run]
            if i == 0:
                reach[0, s] = True
            if not reach[i].any():
                break
        self._reach = reach
        return reach

    def astar(self, goal):
        """Lowest-cost node path from start to goal, or None. Moves: up, up-left, up-right, left, right. A step costs
        UNSAFE_WEIGHT * unsafe share + SIDE_PENALTY * penalty share + its length in user widths. Returns None at once
        for a goal reachable() rules out, instead of exhausting the search (blocked frames tried up to
        2 x MAX_DEST_TRIES such searches)."""
        if not self.reachable()[goal]:
            return None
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


def chaikin(pts, iters=3):
    """Corner cutting: a smooth curve through a polyline (end points kept)."""
    pts = np.asarray(pts, float)
    for _ in range(iters):
        if len(pts) < 3:
            break
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        mid = np.empty((2 * len(q), 2))
        mid[0::2], mid[1::2] = q, r
        pts = np.vstack([pts[:1], mid[1:-1], pts[-1:]])
    return pts


def resample(pts, step):
    """Points every step px along the polyline."""
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] < step:
        return pts
    t = np.arange(0, s[-1], step).tolist() + [s[-1]]
    return np.c_[np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])]


def carry(nav):
    """What the next frame's navigate() gets as prev_dest: the "smooth" rule's state (last route, destination and
    cue), or Point B (this frame's destination) for the other planners; None after a frame with no route."""
    return nav.get("state", nav["destination"]) if nav else None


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


def navigate(result, side="right", cam_h=CAMERA_HEIGHT_M, prev_dest=None, planner=None, dt=None):
    """Plans the route for one SidewalkNavigator.process() result, considering confirmed obstacles only. Returns a
    dict (JSON-ready except "swept", "walls", "hard" and "safe", masks for drawing). planner (default NAV_PLANNER):
    "astar" runs the code below; any other is a nav_planners.py planner, given prev_dest (carry() of the last frame's
    result: Point B in pixels, or the "smooth" rule's state; None on a first frame) and dt (seconds since that frame;
    None = one frame at NAV_CAMERA_FPS); "astar" ignores both."""
    planner = planner or PLANNER
    if planner != "astar":
        import nav_planners  # imports this module
        return nav_planners.navigate(result, side, cam_h, prev_dest, planner, dt)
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
        after_start = planner.swept(path[1:])  # the route without the wearer's own start footprint
        through_hard = int((after_start & hard).sum())  # the start footprint is exempt
        out["path_unsafe_after_start_px"] = int((after_start & ~safe).sum())  # 0 on an unsafe route: only the start was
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


GATE_STATUSES = ("no_path", "no_destination", "unsafe")


def gate_trigger(nav, height, rule="route", coverage=None, min_coverage=0.0, last_lateral=None, jump_m=0.0):
    """Why YOLOE should run for this navigate() result (sidewalk_system's YOLOE gate), or None.
    rule "route" (Dec 5 first test): the status is no_path, no_destination or unsafe, or the destination does not reach
    past grid row R1 (feature_tracking.region_tops: the bottom TRACK_REGION_FRACS[0] of the frame).
    rule "sufficient": SegFormer's result is not enough for a good path: no route (no_path / no_destination), or the
    route does not reach row R2 ("not_r2"), or coverage (corridor_coverage: walkable share of the user's corridor in
    R1, R2) is under min_coverage in either row ("low_room"), or (jump_m > 0) the route's lateral offset differs from
    last_lateral, the last route shown, by more than jump_m ("lateral_jump"). "unsafe" is not a trigger: on walk A
    every unsafe route is unsafe only at the wearer's start footprint."""
    if rule == "route":
        if nav["status"] in GATE_STATUSES:
            return nav["status"]
        if nav["destination"] is not None and nav["destination"][1] >= region_tops(height)[0]:
            return "r1_destination"
        return None
    if nav["destination"] is None:
        return nav["status"]
    if dest_row(nav, height) != 2:
        return "not_r2"
    if coverage is not None and min_coverage > 0 and min(coverage) < min_coverage:
        return "low_room"
    if jump_m > 0 and last_lateral is not None and nav.get("lateral_m") is not None \
            and abs(nav["lateral_m"] - last_lateral) > jump_m:
        return "lateral_jump"
    return None


def corridor_coverage(safe, corridor, height):
    """Walkable share (safe: focus minus confirmed boxes) of the user's forward corridor (user_corridor) in grid rows R1
    and R2, as (r1, r2): the room the planner has to go forward and around obstacles."""
    tops = region_tops(height)
    out = []
    for y0, y1 in ((int(round(tops[0])), height), (int(round(tops[1])), int(round(tops[0])))):
        c = corridor[y0:y1]
        n = int(c.sum())
        out.append(round(float((safe[y0:y1] & c).sum()) / n, 4) if n else 0.0)
    return tuple(out)


def dest_row(nav, height):
    """Grid row (1 = R1 close, bottom up) of the route's destination, or None."""
    if nav["destination"] is None:
        return None
    y = nav["destination"][1]
    return 1 + sum(y < t for t in region_tops(height))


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
    if not nav["path"] and nav.get("recovery"):  # no route: the red sidestep marker (nav_planners.recovery_marker)
        line = [np.array([pt(p) for p in nav["recovery"]["path"]], np.int32)]
        cv2.polylines(img, line, False, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.polylines(img, line, False, (40, 40, 230), 2, cv2.LINE_AA)
    if nav.get("point_b"):  # nav_planners: the last frame's destination (Point B), a small cross
        cv2.drawMarker(img, pt(nav["point_b"]), DEST_COLOR, cv2.MARKER_TILTED_CROSS, max(int(8 * scale), 5), 1)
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
    """The JSON-ready part of a navigate() result (without the masks and the "smooth" rule's state, which repeats the
    route)."""
    return {k: v for k, v in nav.items() if k not in ("swept", "walls", "hard", "safe", "state")}


def main():
    """Navigation JSON lines alone. The full system with navigation is sidewalk_system.py; its overlay video is
    Evaluation and Overlays/simulate_sidewalk.py --video."""
    from feature_tracking import add_tracking_args, tracker
    from sidewalk_system import SidewalkNavigator, add_color_args, add_yoloe_args, camera_frame, color_check, yoloe_check
    from sobel_texture import THRESHOLD, WINDOW, SobelTexture

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", help="video file, camera index or directory of jpgs (e.g. data/dataset_flip)")
    ap.add_argument("--first", type=int, default=1, help="first frame of a jpg directory, 1-based")
    ap.add_argument("--last", type=int, default=0, help="last frame of a jpg directory, inclusive (0: all)")
    ap.add_argument("--side", choices=("left", "right"), default=cfg.NAV_SIDE, help="side-of-street flag")
    ap.add_argument("--camera-height", type=float, default=CAMERA_HEIGHT_M, help="camera height above ground, m")
    ap.add_argument("--nav-planner", default=PLANNER, choices=("astar", "dp", "jps", "greedy", "beam", "medial"),
                    help="route planner (nav_planners.py for all but astar)")
    ap.add_argument("--calibrate", action="store_true",
                    help="estimate the camera height from the person labels of dataset_flip and exit")
    ap.add_argument("--device")
    ap.add_argument("--sobel", action=argparse.BooleanOptionalAction, default=cfg.SOBEL_ENABLED, help="run the Sobel texture check")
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
                            yoloe=yoloe_check(args), nav_planner=args.nav_planner)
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
