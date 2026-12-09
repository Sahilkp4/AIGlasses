"""Fast frame-by-frame destination planning (Point C) for navigation.navigate(): one shared front end, several planners.

Each frame gets A (the wearer, bottom centre), B (the last frame's Point C in raw pixels; None on a session's first
frame or after a frame with no route), the safe mask (focus area minus confirmed obstacle boxes; everything else is
forbidden), the user's width per row and the side flag. It returns Point C and the route to it. Between frames
only B is carried, except with the "smooth" rule (the default since late Dec 6), which also carries the last route
and the last cue (navigation.carry()).

Front end (Grid), shared by every planner:
  1. Nodes CELL px apart, rows from the bottom up to the last row where the user is at least NAV_C_MIN_WIDTH_PX wide
     (just below the horizon). C may be any node: no cell, column or row-count limit (unlike the "astar" planner).
  2. Clearance: per pixel, the sideways distance to the nearest unsafe pixel in its row (the frame's sides count as
     unsafe). A node's clearance is the smallest over its CELL rows, less 1 px, in user widths of its row; a sideways
     edge's is the smallest along it. A feasible node's footprint box (navigation.Planner's) lies wholly on safe
     ground. (A 2-D distance transform was tried first: it also counts the ground ahead, so every node at the edge of
     the sidewalk ahead looked unsafe, and it lost 66 route frames on walk A.)
  3. Feasible: clearance >= PATH_WIDTH_FACTOR / 2 (the padded body fits). The start node (the wearer) is exempt.
  4. Reachable: moves go up, up-left, up-right, or sideways along a row, never down (as in navigation.Planner).
  5. Point C and the route, NAV_C_RULE "smooth" (default since late Dec 6): one continuous planner, no mode
     switch.
     a. Reference: the last frame's route per row (continued along its last heading above its end; straight ahead on
        a first frame, or the line from the wearer to B when only B is given), its offset from straight ahead
        shrunk by NAV_REF_KEEP_PER_S per second and NAV_REF_RETURN_PX_PER_S, so routes ease back to straight.
     b. Node cost: NAV_DEV_WEIGHT * huber(pixel offset from the reference, in NAV_DEV_UNIT_FRAC of the width; a
        pixel offset is a bearing difference, the same near and far) + a margin penalty (NAV_SMOOTH_CLEAR_WEIGHT at
        the minimum clearance, 0 from NAV_SMOOTH_CLEAR_CAP_WIDTHS up). Diagonal and sideways steps also cost
        NAV_TURN_WEIGHT per deviation unit, so S-bends cost more than one bend.
     c. C: on the NAV_FRONTIER_ROWS furthest reachable rows, the lowest route cost + the B term (side flag only on a
        first frame). Route: dp's backtrack.
     d. Output: the route as a smooth line (Chaikin), kept only if every point is as safe as a feasible node
        (otherwise the grid route); the cue read on it ~1 m ahead, changed by at most NAV_MAX_LATERAL_RATE m/s but
        always clamped into the safe run at the look-ahead row; "straight" again only below NAV_STRAIGHT_EXIT_M.
     NAV_C_RULE "straight" (default earlier on Dec 6):
     a. Straight ahead first: if the nodes straight up the wearer's column (the frame centre) are feasible up to the
        row where the user is NAV_STRAIGHT_CLEAR_WIDTH_PX wide, C is the furthest of them and the route is that
        straight line (not centred), so the cue says straight. Hysteresis: when B is on that column (the last frame
        went straight), the row only needs the user to be NAV_STRAIGHT_KEEP_FACTOR times that wide (nearer).
     b. Otherwise a detour, "b_first": among the reachable feasible nodes on the NAV_FRONTIER_ROWS (3) furthest
        reachable rows, the node closest to B (in CELL steps), then the lowest route clearance cost, then the
        preferred half. B keeps the detour on the same side from frame to frame.
     "weighted" (the rule before Dec 6, and a detour on a first frame, with no B): the lowest route clearance cost
     + NAV_B_WEIGHT * |C - B| / frame width + NAV_SIDE_WEIGHT * [C not on the preferred half].
     Every rule picks only feasible nodes, so the padded body fits along the whole route.

Planners (route from A to C):
  dp      exact row-by-row dynamic programme over the moves above. Step cost: length in user widths +
          NAV_CLEAR_WEIGHT / clearance (clearance capped at NAV_CLEAR_CAP_WIDTHS), so it centres between obstacles. It gives the
          cost of every node at once, and C is chosen on each route's clearance cost.
  jps     Jump Point Search (8-connected, uniform cost, no corner cutting) to C; clearance is only the feasibility
          threshold, so no centring.
  greedy  greedy lookahead: row by row, the next node toward C with the most clearance, among nodes that can still
          reach C (a backward reachability sweep, so it never dead-ends).
  beam    beam search: the NAV_BEAM_K cheapest sideways positions per row (dp's costs), toward C.
  medial  medial axis: row by row, the clearance ridge (the corridor's centre, largest clearance) among nodes that
          can still reach C.
For jps, greedy, beam and medial, C's route clearance cost is the one at C alone.
Tests: Test Results/Navigation Planner Test Summary.md; Evaluation and Overlays/eval_nav_planners.py.
"""
import heapq
import time

import cv2
import numpy as np

import model_config as cfg
import navigation as nv

CELL = nv.CELL
C_MIN_WIDTH_PX = cfg.NAV_C_MIN_WIDTH_PX  # grid rows reach up to where the user is this wide (just below the horizon)
CLEAR_MIN = nv.PATH_WIDTH_FACTOR / 2  # feasible: clearance (user widths) from the route centre to unsafe ground
CLEAR_CAP = cfg.NAV_CLEAR_CAP_WIDTHS  # clearance (user widths) beyond this earns nothing more
CLEAR_WEIGHT = cfg.NAV_CLEAR_WEIGHT
B_WEIGHT = cfg.NAV_B_WEIGHT
SIDE_WEIGHT = cfg.NAV_SIDE_WEIGHT
FRONTIER_ROWS = cfg.NAV_FRONTIER_ROWS
C_RULE = cfg.NAV_C_RULE
STRAIGHT_CLEAR_WIDTH_PX = cfg.NAV_STRAIGHT_CLEAR_WIDTH_PX
STRAIGHT_KEEP_FACTOR = cfg.NAV_STRAIGHT_KEEP_FACTOR
DEV_WEIGHT = cfg.NAV_DEV_WEIGHT  # "smooth": cost per node per (user widths off the reference)^2
REF_KEEP_PER_S = cfg.NAV_REF_KEEP_PER_S  # "smooth": share of the reference's offset from straight kept per second
REF_RETURN_PX_PER_S = cfg.NAV_REF_RETURN_PX_PER_S  # "smooth": and a fixed return toward straight, px per second
SMOOTH_CLEAR_CAP = cfg.NAV_SMOOTH_CLEAR_CAP_WIDTHS  # "smooth": clearance cap, so centring acts only near obstacles
SMOOTH_CLEAR_WEIGHT = cfg.NAV_SMOOTH_CLEAR_WEIGHT  # "smooth": clearance cost weight
DEV_UNIT_FRAC = cfg.NAV_DEV_UNIT_FRAC  # "smooth": one deviation unit, share of the frame width (a bearing step)
DEV_SOFT = cfg.NAV_DEV_SOFT_UNITS  # "smooth": deviation cost quadratic up to this, linear beyond
MAX_LATERAL_RATE = cfg.NAV_MAX_LATERAL_RATE  # "smooth": cue change limit, metres per second
STRAIGHT_EXIT_M = cfg.NAV_STRAIGHT_EXIT_M  # "smooth": a left/right cue returns to straight below this
TURN_WEIGHT = cfg.NAV_TURN_WEIGHT  # "smooth": cost per deviation unit of sideways travel (fewer S-bends)
DEFAULT_DT = 1.0 / cfg.NAV_CAMERA_FPS
SMOOTH_STEP_PX = 4.0  # spacing of the smoothed route's points
BEAM_K = cfg.NAV_BEAM_K
PLANNERS = ("dp", "jps", "greedy", "beam", "medial")
_BIG = 1e9  # segment offset for running minima that restart at every segment


def horizontal_distance(safe):
    """Per pixel, the sideways distance in pixels to the nearest unsafe pixel in its row (0 on unsafe pixels); the
    frame's sides count as unsafe."""
    n = safe.shape[1]
    x = np.arange(n, dtype=np.int32)
    left = np.maximum.accumulate(np.where(safe, -1, x), axis=1)
    right = np.minimum.accumulate(np.where(safe, n, x)[:, ::-1], axis=1)[:, ::-1]
    return np.minimum(x - left, right - x).astype(np.float32)


def row_min(img, rows=CELL):
    """Smallest value over each pixel's rows (this row and the rows - 1 above it): a footprint box's rows."""
    return cv2.erode(img, np.ones((rows, 1), np.uint8), anchor=(0, rows - 1), borderType=cv2.BORDER_REPLICATE)


class Grid:
    """Nodes, clearance, feasibility and step lengths for one frame's safe mask."""

    def __init__(self, safe, cam_h=nv.CAMERA_HEIGHT_M, min_width_px=C_MIN_WIDTH_PX, clear_cap=CLEAR_CAP, ref=None,
                 dev_weight=0.0, clear_weight=CLEAR_WEIGHT, turn_weight=0.0, start_col=None):
        """ref: optional function of the grid rows (ys) giving a reference column per row; with dev_weight, every node
        costs dev_weight * huber(its pixel offset from the reference / (DEV_UNIT_FRAC * width)) more (the "smooth"
        rule). A pixel offset is a bearing difference, so it weighs the same near and far. turn_weight: cost per
        deviation unit of sideways travel (diagonal or sideways steps), the same at every row, so S-bends cost more
        than one bend."""
        self.H, self.W = H, W = safe.shape
        self.cam_h, self.safe = cam_h, safe
        ys = np.arange(H - 1, nv.horizon_row(H), -CELL)
        self.ys = ys[nv.width_px(ys, H, cam_h) >= min_width_px].astype(int)
        self.xs = np.arange(0, W, CELL).astype(int)
        self.widths = nv.width_px(self.ys, H, cam_h)
        self.foot = nv.PATH_WIDTH_FACTOR * self.widths
        n_i, n_j = len(self.ys), len(self.xs)
        # the wearer's node: bottom row, frame centre (start_col: another bottom-row column, for recovery_marker)
        self.start = (0, int(np.argmin(np.abs(self.xs - W / 2))) if start_col is None else int(start_col))
        # sideways distance to unsafe ground, smallest over each node's CELL rows (the footprint box's rows)
        self.y0 = y0 = max(int(self.ys.min()) - CELL + 1, 0)
        self.hd = band = row_min(horizontal_distance(safe[y0:]))
        w = self.widths[:, None]
        rows = band[self.ys - y0]
        # clearance in user widths, 1 px kept back: the box's rounded edge may reach half a pixel further
        self.clear = np.maximum(rows[:, self.xs] - 1, 0) / w
        seg = rows[:, :(n_j - 1) * CELL].reshape(n_i, n_j - 1, CELL).min(-1)
        seg = np.minimum(seg, rows[:, self.xs[1:]])
        self.edge_ok = (seg - 1) / w >= CLEAR_MIN  # sideways edge j -> j+1
        self.feas = self.clear >= CLEAR_MIN
        # the wearer's own node is exempt, and so are its two sideways edges (A* only checks the nodes it steps to)
        s = self.start[1]
        self.feas_eff = self.feas.copy()
        self.feas_eff[self.start] = True
        self.edge_eff = self.edge_ok.copy()
        self.edge_eff[0, max(s - 1, 0):s + 1] = True
        brk = np.ones((n_i, n_j), bool)  # a new run of connected feasible nodes starts here
        brk[:, 1:] = ~(self.feas_eff[:, :-1] & self.feas_eff[:, 1:] & self.edge_eff)
        self.brk = brk
        self.seg = np.cumsum(brk, axis=1)  # run id per node, per row
        self.x_ref = None
        if ref is not None and dev_weight > 0:  # "smooth": margin penalty, 0 from the cap up
            short = np.clip(clear_cap - self.clear, 0, clear_cap - CLEAR_MIN) / (clear_cap - CLEAR_MIN)
            self.node_cost = clear_weight * short * short
        else:
            self.node_cost = clear_weight / np.clip(self.clear, CLEAR_MIN, clear_cap)
        if ref is not None and dev_weight > 0:
            self.x_ref = ref(self.ys)
            d = np.abs(self.xs[None, :] - self.x_ref[:, None]) / (DEV_UNIT_FRAC * W)
            self.node_cost += dev_weight * np.where(d < DEV_SOFT, d * d / (2 * DEV_SOFT), d - DEV_SOFT / 2)
        self.node_cost[self.start] = 0.0
        self.lat_len = CELL / self.widths  # sideways step length, user widths
        self.turn = turn_weight * CELL / (DEV_UNIT_FRAC * W)  # added to every diagonal and sideways step
        mid = np.r_[self.widths[0], (self.widths[1:] + self.widths[:-1]) / 2]
        dy = np.r_[0, -np.diff(self.ys)].astype(float)
        self.up_len = dy / mid  # step up from row i-1 to row i
        self.diag_len = np.hypot(dy, CELL) / mid

    def step_len(self, a, b):
        (i0, j0), (i1, j1) = a, b
        return np.hypot(self.xs[j1] - self.xs[j0], self.ys[i1] - self.ys[i0]) / ((self.widths[i0] + self.widths[i1]) / 2)

    def swept(self, nodes):
        mask = np.zeros((self.H, self.W), bool)
        for i, j in nodes:
            y, half = self.ys[i], self.foot[i] / 2
            x0, x1 = int(round(self.xs[j] - half)), int(round(self.xs[j] + half)) + 1
            mask[max(y - CELL + 1, 0):y + 1, max(x0, 0):min(x1, self.W)] = True
        return mask

    def run_cols(self, i, j):
        """Columns of the run of connected feasible nodes in row i that holds column j."""
        s = self.seg[i]
        return np.flatnonzero(s == s[j])


def _sweep_min(base, add, brk):
    """Moving right along each run: per node, min over j' <= j of base[j'] + add[j'+1..j], and that j' (the source)."""
    seg = np.cumsum(brk)
    off = seg * _BIG
    p = np.cumsum(add)
    v = base - p - off
    run = np.minimum.accumulate(v)
    src = np.maximum.accumulate(np.where(v <= run, np.arange(len(v)), 0))
    # exact cost from the source (the offset is only used to find it; adding it back would leave rounding error)
    out = base[src] + (p - p[src])
    out[seg[src] != seg] = np.inf  # carried over from an earlier run: not reachable along this one
    return out, src


def _spread(base, add, brk):
    """Sideways spreading along each run: (cost, direction, source column) with direction 0 = entered here,
    3 = from j-1, 4 = from j+1; the source is the column where the route entered the row."""
    right, rsrc = _sweep_min(base, add, brk)
    rbrk = np.r_[True, brk[1:][::-1]]
    left, lsrc = _sweep_min(base[::-1], add[::-1], rbrk)
    left, lsrc = left[::-1], (len(base) - 1 - lsrc)[::-1]
    idx = np.arange(len(base))
    right[rsrc == idx] = np.inf  # entering here is the base case, not a sideways move
    left[lsrc == idx] = np.inf
    cost = np.minimum(base, np.minimum(right, left))
    d = np.zeros(len(base), np.int8)
    d[right < base] = 3
    d[(left < base) & (left < right)] = 4
    src = np.where(d == 3, rsrc, np.where(d == 4, lsrc, np.arange(len(base))))
    return cost, d, src


def dp_costs(g):
    """Lowest route cost from the start to every node; each node's step direction (for backtrack()): -1 start,
    0 from below, 1 from below-left, 2 from below-right, 3 from the left, 4 from the right; and each node's route
    clearance cost alone (the sum of node_cost along its lowest-cost route, without the length)."""
    n_i, n_j = g.feas.shape
    cost = np.full((n_i, n_j), np.inf)
    pen = np.full((n_i, n_j), np.inf)
    dirs = np.full((n_i, n_j), -1, np.int8)
    idx = np.arange(n_j)
    for i in range(n_i):
        feas = g.feas_eff[i]
        nc = g.node_cost[i]
        if i == 0:
            base = np.full(n_j, np.inf)
            base[g.start[1]] = 0.0
            pbase = np.zeros(n_j)
            entry = np.full(n_j, -1, np.int8)
        else:
            prev, pprev = cost[i - 1], pen[i - 1]
            cand = np.stack([prev + g.up_len[i],
                             np.r_[np.inf, prev[:-1]] + g.diag_len[i] + g.turn,
                             np.r_[prev[1:], np.inf] + g.diag_len[i] + g.turn])
            entry = cand.argmin(0).astype(np.int8)
            base = cand[entry, idx] + nc
            base[~feas] = np.inf
            if not np.isfinite(base).any():
                break
            pfrom = np.stack([pprev, np.r_[np.inf, pprev[:-1]], np.r_[pprev[1:], np.inf]])
            pbase = pfrom[entry, idx] + nc
        add = np.where(feas, nc + g.lat_len[i] + g.turn, 0.0)
        c, d, src = _spread(base, add, g.brk[i])
        c[~feas] = np.inf
        cost[i] = c
        dirs[i] = np.where(d == 0, entry, d)
        # clearance cost: the entry node's, plus the node_cost of the nodes passed sideways after it
        pn = np.r_[0.0, np.cumsum(np.where(feas, nc, 0.0))]
        side = np.where(src <= idx, pn[idx + 1] - pn[src + 1], pn[src] - pn[idx])
        pen[i] = np.where(np.isfinite(c), pbase[src] + side, np.inf)
    return cost, dirs, pen


def backtrack(dirs, goal, start):
    path = [goal]
    i, j = goal
    step = {0: (-1, 0), 1: (-1, -1), 2: (-1, 1), 3: (0, -1), 4: (0, 1)}
    while (i, j) != start:
        di, dj = step[int(dirs[i, j])]
        i, j = i + di, j + dj
        path.append((i, j))
    return path[::-1]


def reach_sweep(g):
    """Nodes a route from the start can reach (one sweep up the rows, as navigation.Planner.reachable)."""
    n_i, n_j = g.feas.shape
    reach = np.zeros((n_i, n_j), bool)
    for i in range(n_i):
        if i == 0:
            seed = np.zeros(n_j, bool)
            seed[g.start[1]] = True
        else:
            below = reach[i - 1]
            seed = below.copy()
            seed[1:] |= below[:-1]
            seed[:-1] |= below[1:]
            seed &= g.feas_eff[i]
        seg = g.seg[i]
        hit = np.zeros(seg[-1] + 1, bool)
        hit[seg[seed]] = True
        reach[i] = g.feas_eff[i] & hit[seg]
        if not reach[i].any():
            break
    return reach


def can_reach(g, reach, goal):
    """Reachable nodes from which a route can still get to goal (one sweep down from goal's row)."""
    n_i, n_j = g.feas.shape
    cr = np.zeros((n_i, n_j), bool)
    ic, jc = goal
    cr[ic] = reach[ic] & (g.seg[ic] == g.seg[ic, jc])
    for i in range(ic - 1, -1, -1):
        above = cr[i + 1]
        seed = above.copy()
        seed[1:] |= above[:-1]
        seed[:-1] |= above[1:]
        seed &= reach[i]
        seg = g.seg[i]
        hit = np.zeros(seg[-1] + 1, bool)
        hit[seg[seed]] = True
        cr[i] = reach[i] & hit[seg]
    return cr


def choose_c(g, reach, pen, b, side, rule=None, frontier_rows=None):
    """Point C: (node, B used) or (None, B) when nothing above the start row is reachable. pen: each node's route
    clearance cost (dp_costs); None scores the clearance cost at C alone. The route length is left out: near the
    horizon one column is many user widths, which would swamp the B and side terms."""
    rows = np.flatnonzero(reach[1:].any(1)) + 1
    if not rows.size:
        return None, b
    rule = rule or C_RULE
    top = int(rows.max())
    lo = max(top - (frontier_rows or FRONTIER_ROWS) + 1, 1)
    ii, jj = np.nonzero(reach[lo:top + 1])
    ii += lo
    first = b is None
    if first and rule == "smooth":  # first frame: straight ahead, on the furthest reachable row
        b = (g.W / 2, float(g.ys[top]))
    elif first:  # first frame: the centre of the preferred half, on the furthest reachable row
        b = (0.75 * g.W if side == "right" else 0.25 * g.W, float(g.ys[top]))
    x, y = g.xs[jj], g.ys[ii]
    route = pen[ii, jj] if pen is not None else g.node_cost[ii, jj]
    off_side = (x < g.W / 2) if side == "right" else (x >= g.W / 2)
    dist = np.hypot(x - b[0], y - b[1])
    if rule == "smooth":
        # the route cost already holds the distance from the last route; B breaks near-ties; side only on a first frame
        k = int(np.argmin(route + B_WEIGHT * dist / g.W + (SIDE_WEIGHT * off_side if first else 0.0)))
    elif rule == "b_first" and not first:
        # closest to B first (every candidate is already feasible, i.e. safe); route clearance, then side, break ties
        k = int(np.lexsort((off_side, route, np.round(dist / CELL)))[0])
    else:
        k = int(np.argmin(route + B_WEIGHT * dist / g.W + SIDE_WEIGHT * off_side))
    return (int(ii[k]), int(jj[k])), b


def reference(prev_route, W, keep, back_px=0.0):
    """The "smooth" rule's reference: a function of image rows giving the last route's column per row (straight ahead
    when there is none). Above the last route's end it continues along the route's last heading. Its offset from
    straight ahead is scaled by keep and shortened by back_px, so routes ease back to straight over time."""
    if prev_route is None or len(prev_route) < 2:
        return lambda ys: np.full(len(ys), W / 2.0)
    p = np.asarray(prev_route, float)
    yu, inv = np.unique(p[:, 1], return_inverse=True)  # rows ascending (top first); sideways runs averaged
    xu = np.bincount(inv, p[:, 0]) / np.bincount(inv)
    top = yu[0]
    below = yu[yu >= top + 3 * CELL]  # the heading over the route's last ~3 grid rows
    slope = (xu[0] - np.interp(below[0], yu, xu)) / (top - below[0]) if below.size else 0.0

    def ref(ys):
        ys = np.asarray(ys, float)
        x = np.interp(ys, yu, xu)
        up = ys < top
        x[up] = xu[0] + slope * (ys[up] - top)
        off = np.clip(x, 0, W - 1) - W / 2.0
        return W / 2.0 + np.sign(off) * np.maximum(keep * np.abs(off) - back_px, 0.0)
    return ref


def smooth_route(g, path):
    """The grid route as a smooth line (Chaikin corner cutting, a point every SMOOTH_STEP_PX), if every point of it
    is as safe as a feasible node (padded footprint clear, the wearer's own first row exempt). Returns (points,
    smoothed); the grid route's points when the smooth line would cut too close to unsafe ground."""
    pts = np.array([(g.xs[j], g.ys[i]) for i, j in path], float)
    if len(pts) < 3:
        return pts, False

    def safe_line(line):
        sm = nv.resample(nv.chaikin(line, 3), SMOOTH_STEP_PX)
        yi = np.clip(np.round(sm[:, 1]).astype(int) - g.y0, 0, g.hd.shape[0] - 1)
        xi = np.clip(np.round(sm[:, 0]).astype(int), 0, g.W - 1)
        w = np.maximum(nv.width_px(sm[:, 1], g.H, g.cam_h), 1e-6)
        ok = ((g.hd[yi, xi] - 1) / w >= CLEAR_MIN) | (sm[:, 1] > g.ys[min(1, len(g.ys) - 1)])
        return sm if ok.all() else None

    sm = safe_line(pts)
    return (sm, True) if sm is not None else (pts, False)


QP_TARGET_WEIGHT = 1.0  # qp_route: pull toward the dp route (per row, pixels squared)
QP_REF_WEIGHT = cfg.NAV_QP_REF_WEIGHT  # qp_route: pull toward the reference (last frame's route)
QP_BEND_WEIGHT = cfg.NAV_QP_BEND_WEIGHT  # qp_route: cost of curvature (second difference, px^2)
QP_JERK_WEIGHT = cfg.NAV_QP_JERK_WEIGHT  # qp_route: cost of change in curvature (third difference)
SMOOTHER = cfg.NAV_SMOOTHER  # "chaikin" (smooth_route) or "qp" (qp_route): prototype


def qp_route(g, path):
    """Prototype (piecewise-jerk corridor QP, as in Baidu Apollo's path optimiser): one x per grid row of the route,
    minimising QP_TARGET_WEIGHT (x - dp route)^2 + QP_REF_WEIGHT (x - reference)^2 + QP_BEND_WEIGHT (2nd difference)^2
    + QP_JERK_WEIGHT (3rd difference)^2, with x kept inside the run of feasible nodes the dp route uses on that row
    (the corridor: it keeps the dp route's passing side) and the wearer's row fixed. Solved by a small active-set loop
    on a dense ~35 x 35 system. Returns (points, smoothed) like smooth_route; falls back to it when the line between
    rows would cut too close to unsafe ground."""
    rows = {}
    for i, j in path:
        rows.setdefault(i, []).append(j)
    ids = sorted(rows)
    n = len(ids)
    if n < 4 or ids != list(range(ids[0], ids[0] + n)):
        return smooth_route(g, path)
    t = np.array([g.xs[rows[i]].mean() for i in ids], float)
    lo = np.empty(n)
    hi = np.empty(n)
    for k, i in enumerate(ids):
        run = g.run_cols(i, rows[i][-1])
        lo[k], hi[k] = g.xs[run[0]], g.xs[run[-1]]
        lo[k], hi[k] = min(lo[k], t[k]), max(hi[k], t[k])
    ref = g.x_ref[ids] if g.x_ref is not None else t
    w_r = QP_REF_WEIGHT if g.x_ref is not None else 0.0
    d2 = np.diff(np.eye(n), 2, axis=0)
    d3 = np.diff(np.eye(n), 3, axis=0)
    A = (QP_TARGET_WEIGHT + w_r) * np.eye(n) + QP_BEND_WEIGHT * d2.T @ d2 + QP_JERK_WEIGHT * d3.T @ d3
    rhs = QP_TARGET_WEIGHT * t + w_r * ref
    fixed = np.zeros(n, bool)
    fixed[0] = True  # the wearer
    val = np.where(fixed, t, 0.0)
    for _ in range(12):
        free = ~fixed
        x = val.copy()
        x[free] = np.linalg.solve(A[np.ix_(free, free)], rhs[free] - A[np.ix_(free, fixed)] @ val[fixed])
        below, above = free & (x < lo), free & (x > hi)
        if not (below.any() or above.any()):
            break
        fixed |= below | above
        val = np.where(below, lo, np.where(above, hi, val))
    x = np.clip(x, lo, hi)
    line = nv.resample(np.c_[x, g.ys[ids].astype(float)], SMOOTH_STEP_PX)
    yi = np.clip(np.round(line[:, 1]).astype(int) - g.y0, 0, g.hd.shape[0] - 1)
    xi = np.clip(np.round(line[:, 0]).astype(int), 0, g.W - 1)
    w = np.maximum(nv.width_px(line[:, 1], g.H, g.cam_h), 1e-6)
    ok = ((g.hd[yi, xi] - 1) / w >= CLEAR_MIN) | (line[:, 1] > g.ys[min(1, len(g.ys) - 1)])
    return (line, True) if ok.all() else smooth_route(g, path)


def look_point(g, pts, widths=None):
    """The point LOOKAHEAD_WIDTHS user widths along a polyline (its end if shorter), interpolated."""
    widths = nv.LOOKAHEAD_WIDTHS if widths is None else widths
    seg = np.hypot(*np.diff(pts, axis=0).T)
    mid_w = np.maximum(nv.width_px((pts[1:, 1] + pts[:-1, 1]) / 2, g.H, g.cam_h), 1e-6)
    s = np.r_[0.0, np.cumsum(seg / mid_w)]
    if s[-1] < widths:
        return pts[-1]
    return np.array([np.interp(widths, s, pts[:, 0]), np.interp(widths, s, pts[:, 1])])


def safe_lateral(g, look, cam_h):
    """Lateral range (metres) of the run of feasible nodes holding the look-ahead point's nearest node, or None."""
    i = int(np.argmin(np.abs(g.ys - look[1])))
    j = int(np.argmin(np.abs(g.xs - look[0])))
    if not g.feas_eff[i, j]:
        return None
    run = g.run_cols(i, j)
    y = float(g.ys[i])
    return (nv.lateral_m(g.xs[run[0]], y, g.H, g.W, cam_h), nv.lateral_m(g.xs[run[-1]], y, g.H, g.W, cam_h))


def straight_run(g):
    """Highest row index reached straight up the wearer's column (the frame centre, straight ahead) through feasible
    nodes only, from the wearer's node; 0 when the node just above the wearer is not feasible."""
    col = g.feas[1:, g.start[1]]
    return int(np.argmin(col)) if not col.all() else len(col)


def _lateral(i, j, k):
    step = 1 if k >= j else -1
    return [(i, c) for c in range(j + step, k + step, step)]


def _walk(g, goal, cr, pick):
    """Row-by-row route to goal through nodes that can reach it: pick(i, j, cols) chooses the next row's column."""
    i, j = g.start
    path = [(i, j)]
    ic, jc = goal
    while i < ic:
        run = g.run_cols(i, j)
        lo, hi = run[0], run[-1]
        nxt = np.flatnonzero(cr[i + 1])
        nxt = nxt[(nxt >= lo - 1) & (nxt <= hi + 1)]
        c = int(pick(i + 1, j, nxt, goal))
        k = int(np.clip(c, lo, hi))
        path += _lateral(i, j, k)
        i, j = i + 1, c
        path.append((i, j))
    path += _lateral(i, j, jc)
    return path


def greedy_route(g, goal, cr):
    def pick(i, j, cols, goal):
        ic, jc = goal
        # straight line from the current node to C, at row i
        x_t = g.xs[j] + (g.xs[jc] - g.xs[j]) / max(ic - i + 1, 1)
        score = -g.node_cost[i, cols] - np.abs(g.xs[cols] - x_t) / g.widths[i]
        return cols[np.argmax(score)]
    return _walk(g, goal, cr, pick)


def medial_route(g, goal, cr):
    def pick(i, j, cols, goal):
        e = g.clear[i, cols]
        best = np.flatnonzero(e >= e.max() - 1e-6)
        return cols[best[np.argmin(np.abs(cols[best] - j))]]  # ties: the nearest
    return _walk(g, goal, cr, pick)


def beam_route(g, goal, cr, k=BEAM_K):
    """Beam search toward goal: per row, the k cheapest columns (dp's step costs plus the sideways distance to C)."""
    ic, jc = goal
    states = {g.start[1]: 0.0}
    parents = []
    for i in range(ic):
        pre = np.r_[0.0, np.cumsum(g.node_cost[i] + g.lat_len[i])]  # prefix sums for sideways moves
        best = np.full(g.feas.shape[1], np.inf)
        par = np.full((g.feas.shape[1], 2), -1)
        for j, c in states.items():
            run = g.run_cols(i, j)
            lo, hi = run[0], run[-1]
            cols = np.flatnonzero(cr[i + 1])
            cols = cols[(cols >= lo - 1) & (cols <= hi + 1)]
            if not cols.size:
                continue
            kk = np.clip(cols, lo, hi)
            lat = np.abs(pre[kk + 1] - pre[j + 1])  # nodes entered between j and kk
            step = np.where(kk == cols, g.up_len[i + 1], g.diag_len[i + 1])
            nc = c + lat + step + g.node_cost[i + 1, cols]
            better = nc < best[cols]
            best[cols[better]] = nc[better]
            par[cols[better]] = np.c_[np.full(better.sum(), j), kk[better]]
        parents.append(par)
        live = np.flatnonzero(np.isfinite(best))
        h = best[live] + np.abs(g.xs[live] - g.xs[jc]) / g.widths[i + 1]
        keep = live[np.argsort(h)[:k]]
        states = {int(j): float(best[j]) for j in keep}
    j_end = min(states, key=lambda j: states[j] + abs(j - jc) * g.lat_len[ic])
    # rebuild: from (ic, j_end) back down through each row's parent (prev column, sideways end column)
    cols, j = [j_end], j_end
    lats = []
    for i in range(ic - 1, -1, -1):
        pj, kk = parents[i][j]
        lats.append((int(pj), int(kk)))
        j = int(pj)
    lats = lats[::-1]
    path = [g.start]
    for i, (pj, kk) in enumerate(lats):
        path += _lateral(i, pj, kk)
        nxt = lats[i + 1][0] if i + 1 < len(lats) else j_end
        path.append((i + 1, nxt))
    path += _lateral(ic, j_end, jc)
    return path


def jps_route(g, goal):
    """Jump Point Search on the feasible nodes (start included), 8-connected, octile cost, no corner cutting."""
    P = g.feas_eff
    n_i, n_j = P.shape

    def ok(i, j):
        return 0 <= i < n_i and 0 <= j < n_j and P[i, j]

    def jump(i, j, di, dj):
        while True:
            pi, pj = i, j
            i, j = i + di, j + dj
            if not ok(i, j):
                return None
            if di and dj and not (ok(pi + di, pj) and ok(pi, pj + dj)):
                return None  # no corner cutting
            if (i, j) == goal:
                return (i, j)
            if di and dj:
                if jump(i, j, di, 0) or jump(i, j, 0, dj):
                    return (i, j)
            elif di == 0:
                for e in (1, -1):
                    if ok(i + e, j) and not ok(i + e, j - dj):
                        return (i, j)
            else:
                for e in (1, -1):
                    if ok(i, j + e) and not ok(i - di, j + e):
                        return (i, j)

    def h(n):
        a, b = abs(n[0] - goal[0]), abs(n[1] - goal[1])
        return max(a, b) + (2 ** 0.5 - 1) * min(a, b)

    start = g.start
    best = {start: 0.0}
    came = {}
    heap = [(h(start), 0.0, start)]
    dirs = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
    while heap:
        _, gc, node = heapq.heappop(heap)
        if node == goal:
            break
        if gc > best.get(node, np.inf):
            continue
        for di, dj in dirs:
            jp = jump(node[0], node[1], di, dj)
            if jp is None:
                continue
            a, b = abs(jp[0] - node[0]), abs(jp[1] - node[1])
            ng = gc + max(a, b) + (2 ** 0.5 - 1) * min(a, b)
            if ng < best.get(jp, np.inf):
                best[jp], came[jp] = ng, node
                heapq.heappush(heap, (ng + h(jp), ng, jp))
    if goal not in best:
        return None
    pts = [goal]
    while pts[-1] in came:
        pts.append(came[pts[-1]])
    pts = pts[::-1]
    path = [pts[0]]
    for (i0, j0), (i1, j1) in zip(pts, pts[1:]):  # fill in the nodes between jump points
        n = max(abs(i1 - i0), abs(j1 - j0))
        di, dj = np.sign(i1 - i0), np.sign(j1 - j0)
        path += [(i0 + di * t, j0 + dj * t) for t in range(1, n + 1)]
    return path


def navigate(result, side="right", cam_h=nv.CAMERA_HEIGHT_M, prev_dest=None, planner="dp", dt=None):
    """Point C and the route to it for one SidewalkNavigator.process() result. prev_dest: navigation.carry() of the
    last frame's result (Point B in pixels, or the "smooth" rule's state dict) or None. dt: seconds since that frame
    (None: one frame at NAV_CAMERA_FPS). Returns the same fields as navigation.navigate(), plus planner, point_b,
    min_clearance_widths and, with the "smooth" rule, state (for carry()), lateral_raw_m and smoothed."""
    t0 = time.perf_counter()
    focus = result["focus"]
    H, W = focus.shape
    confirmed = [t for t in result.get("tracks", []) if t["state"] == "guaranteed"]
    hard = nv.box_mask((H, W), [t["box"] for t in confirmed])
    safe = focus & ~hard
    smooth = C_RULE == "smooth"
    prev = prev_dest if isinstance(prev_dest, dict) else None
    dt = DEFAULT_DT if dt is None else float(dt)
    if smooth:
        keep = REF_KEEP_PER_S ** dt
        prev_route = prev.get("route") if prev else None
        if prev is None and prev_dest is not None:  # a bare Point B: the reference is the line from the wearer to B
            prev_route = [[W / 2.0, H - 1.0], [float(prev_dest[0]), float(prev_dest[1])]]
        g = Grid(safe, cam_h, clear_cap=SMOOTH_CLEAR_CAP, ref=reference(prev_route, W, keep,
                                                                         REF_RETURN_PX_PER_S * dt * W / 960.0),
                 dev_weight=DEV_WEIGHT, clear_weight=SMOOTH_CLEAR_WEIGHT, turn_weight=TURN_WEIGHT)
    else:
        g = Grid(safe, cam_h)
    t_grid = time.perf_counter()
    out = {"side": side, "planner": planner, "point_b": None, "destination": None, "path": [], "sides": [],
           "status": "no_destination", "flag_overridden": False, "chosen_half": None,
           "swept": None, "walls": None, "hard": hard, "safe": safe}
    if planner == "dp":
        cost, dirs, pen = dp_costs(g)
        reach = np.isfinite(cost)
    else:
        pen, reach = None, reach_sweep(g)
    t_search = time.perf_counter()
    if prev is not None:
        b_in = tuple(prev["dest"]) if prev.get("dest") is not None else None
    else:
        b_in = tuple(prev_dest) if prev_dest is not None else None
    path, out["mode"] = None, None
    top = straight_run(g) if C_RULE == "straight" else 0
    # hysteresis: B on the wearer's column means the last frame went straight; staying straight needs less clear ground
    was_straight = b_in is not None and abs(b_in[0] - g.xs[g.start[1]]) < 1
    need = STRAIGHT_CLEAR_WIDTH_PX * (STRAIGHT_KEEP_FACTOR if was_straight else 1.0)
    if top and g.widths[top] <= need:
        # straight ahead is safe far enough: keep walking straight, as far as it stays safe
        goal, b = (top, g.start[1]), b_in
        path = [(i, g.start[1]) for i in range(top + 1)]
        out["mode"] = "straight"
    else:
        goal, b = choose_c(g, reach, pen, b_in, side, rule="b_first" if C_RULE == "straight" else None)
        out["mode"] = "detour" if C_RULE == "straight" else ("smooth" if smooth else None)
    out["point_b"] = [round(float(v), 1) for v in b] if b is not None else None
    t_c = time.perf_counter()
    if goal is not None and path is None:
        if planner == "dp":
            path = backtrack(dirs, goal, g.start)
        elif planner == "jps":
            path = jps_route(g, goal)
        else:
            cr = can_reach(g, reach, goal)
            path = {"greedy": greedy_route, "medial": medial_route, "beam": beam_route}[planner](g, goal, cr)
    t_route = time.perf_counter()
    if g.feas[1:].any():
        out["status"] = "no_path"
    if path is not None:
        points = [(int(g.xs[j]), int(g.ys[i])) for i, j in path]
        swept = g.swept(path)
        unsafe_frac = float((swept & ~safe).sum()) / max(int(swept.sum()), 1)
        after_start = g.swept(path[1:])
        out["path_unsafe_after_start_px"] = int((after_start & ~safe).sum())
        half = "left" if points[-1][0] < W / 2 else "right"
        out.update({"destination": list(points[-1]), "path": [list(p) for p in nv.simplify(points)],
                    "path_unsafe_frac": round(unsafe_frac, 3), "path_hard_px": int((after_start & hard).sum()),
                    "swept": swept, "chosen_half": half, "flag_overridden": half != side,
                    "min_clearance_widths": round(float(min(g.clear[n] for n in path[1:])), 3)})
        out["status"] = "unsafe" if out["path_unsafe_after_start_px"] else "ok"
        out["sides"] = [{"id": t["id"], "side": s, "passed": s, "box": [int(v) for v in t["box"]]}
                        for t in confirmed if (s := nv.passed_side(g, path, _corners(t["box"]))) is not None]
        if smooth:
            _smooth_output(out, g, path, prev, dt, cam_h)
        else:
            along, look = 0.0, points[-1]
            for a, c in zip(path, path[1:]):
                along += g.step_len(a, c)
                if along >= nv.LOOKAHEAD_WIDTHS:
                    look = (int(g.xs[c[1]]), int(g.ys[c[0]]))
                    break
            lat = nv.lateral_m(look[0], look[1], H, W, cam_h)
            out["lateral_m"] = round(float(lat), 2)
            out["steer"] = "straight" if abs(lat) < nv.STRAIGHT_M else ("right" if lat > 0 else "left")
    if smooth:
        out["state"] = ({"dest": out["destination"], "route": out["path"], "lateral_m": out["lateral_m"],
                         "steer": out["steer"]} if out["destination"] is not None else None)
    out["start_blocked"] = not bool(g.feas[g.start])
    t_end = time.perf_counter()
    out["nav_ms"] = round(1000 * (t_end - t0), 2)
    # where the time goes: grid (safe mask, clearance, feasibility, costs), search (dp / reachability), choose C,
    # route (backtrack or the planner's own route), output (checks, simplify / smoothing, cue)
    out["nav_stages_ms"] = {k: round(1000 * (b_ - a_), 3) for k, a_, b_ in
                            (("grid", t0, t_grid), ("search", t_grid, t_search), ("choose_c", t_search, t_c),
                             ("route", t_c, t_route), ("output", t_route, t_end))}
    return out


def _smooth_output(out, g, path, prev, dt, cam_h):
    """The "smooth" rule's outputs: the route as a smooth safe line, and the cue's lateral offset read on it,
    rate-limited against the last frame's cue but always inside the safe ground at the look-ahead row, with
    hysteresis on the steer word."""
    pts, smoothed = (qp_route if SMOOTHER == "qp" else smooth_route)(g, path)
    out["path"] = [[round(float(x), 1), round(float(y), 1)] for x, y in pts]
    out["smoothed"] = smoothed
    look = look_point(g, pts)
    raw = float(nv.lateral_m(look[0], look[1], g.H, g.W, cam_h))
    lat = raw
    last = prev.get("lateral_m") if prev else None
    if last is not None:
        step = MAX_LATERAL_RATE * dt
        lat = last + float(np.clip(raw - last, -step, step))
    rng = safe_lateral(g, look, cam_h)
    if rng is not None:  # never point outside the safe ground the route uses at the look-ahead row
        lat = float(np.clip(lat, rng[0], rng[1]))
    last_steer = prev.get("steer") if prev else None
    held = (last_steer == "right" and lat >= STRAIGHT_EXIT_M) or (last_steer == "left" and lat <= -STRAIGHT_EXIT_M)
    out["lateral_raw_m"] = round(raw, 3)
    out["lateral_m"] = round(lat, 3)
    word = "straight" if abs(lat) < nv.STRAIGHT_M else ("right" if lat > 0 else "left")
    out["steer"] = last_steer if held else word


RECOVERY_KINDS = ("sidestep", "island", "narrow")
RECOVERY_ROW_PX = 12  # the marker's sideways step runs this far above the frame's bottom edge (so its band shows)


def recovery_marker(safe, cam_h=nv.CAMERA_HEIGHT_M):
    """An overlay-only marker for a frame with no route (no effect on the planner; call it off the clock): a step
    sideways along the bottom of the frame, then into the closest available safe space. Returns {"path": [[x, y],
    ...] (navigator pixels), "kind"} or None when nothing in view is safe.
      sidestep: after stepping sideways (to the bottom-row column nearest the wearer that leads up into feasible
                nodes), a real route into safe space: dp from that column (straight ahead preferred) to the furthest
                reachable rows.
      island:   feasible space exists but no route reaches it, even after a sidestep: up to the feasible node
                nearest the wearer.
      narrow:   nowhere is wide enough for the padded body: up to the nearest node where the body fits without
                its padding (clearance >= half a user width), else the nearest safe pixel."""
    if not safe.any():
        return None
    H, W = safe.shape
    g = Grid(safe, cam_h)
    x0, y_step = W / 2.0, float(H - 1 - RECOVERY_ROW_PX)
    n_i, n_j = g.feas.shape
    reach = np.zeros((n_i, n_j), bool)
    reach[0] = True  # every bottom-row column can be stepped to
    for i in range(1, n_i):
        below = reach[i - 1]
        seed = below.copy()
        seed[1:] |= below[:-1]
        seed[:-1] |= below[1:]
        seed &= g.feas[i]
        hit = np.zeros(g.seg[i][-1] + 1, bool)
        hit[g.seg[i][seed]] = True
        reach[i] = g.feas[i] & hit[g.seg[i]]
        if not reach[i].any():
            break
    if n_i > 1 and reach[1].any():
        cols = np.flatnonzero(reach[1])
        j = int(cols[np.argmin(np.abs(g.xs[cols] - x0))])
        xe = float(g.xs[j])
        g2 = Grid(safe, cam_h, clear_cap=SMOOTH_CLEAR_CAP, ref=lambda ys: np.full(len(ys), xe), dev_weight=DEV_WEIGHT,
                  clear_weight=SMOOTH_CLEAR_WEIGHT, turn_weight=TURN_WEIGHT, start_col=j)
        cost, dirs, pen = dp_costs(g2)
        goal, _ = choose_c(g2, np.isfinite(cost), pen, (xe, float(g2.ys[-1])), "right", rule="smooth")
        route = backtrack(dirs, goal, g2.start) if goal is not None else [g2.start]
        pts = [[x0, y_step], [xe, y_step]] + [[float(g2.xs[c]), float(g2.ys[r])] for r, c in route[1:]]
        return {"path": pts, "kind": "sidestep"}
    if g.feas.any():
        cand, kind = g.feas, "island"
    elif (g.clear >= 0.5).any():
        cand, kind = g.clear >= 0.5, "narrow"
    else:
        cand, kind = None, "narrow"
    if cand is not None:
        ii, jj = np.nonzero(cand)
        xt, yt = g.xs[jj].astype(float), g.ys[ii].astype(float)
    else:  # the nearest safe pixel
        yt, xt = (v.astype(float) for v in np.nonzero(safe))
    k = int(np.argmin(np.hypot(xt - x0, yt - (H - 1))))
    xt, yt = float(xt[k]), min(float(yt[k]), y_step - 1)
    return {"path": [[x0, y_step], [xt, y_step], [xt, yt]], "kind": kind}


def _corners(box):
    x, y, w, h = box
    return x, y, x + w, y + h
