"""Plan an erase path that balances travel distance and direction changes.

Input : dirty[j][i]  0/1 grid. j = row (y, row 0 = top), i = column (x, column 0 = left).
Output: list of (i, j) cells, i.e. (x, y), in the order the eraser should visit them.
Lengths are in cell units (multiply by gridSize to get a real distance).
"""
import math
import time

EXACT_LIMIT = 12   # small paths get an exact-distance seed, then turn-aware local improvement
DEFAULT_TURN_PENALTY = 1.0  # equivalent cell-distance cost per normalized turn unit
EPS = 1e-9


def dirty_cells(dirty):
    """All (i, j) cells that must be erased."""
    return [(i, j) for j, row in enumerate(dirty) for i, v in enumerate(row) if v]


def dist_matrix(pts):
    """Euclidean distance between every pair of points (the arm can move diagonally)."""
    return [[math.hypot(a[0] - b[0], a[1] - b[1]) for b in pts] for a in pts]


def order_length(order, D):
    """Total length of visiting the points in the given order (open path, no return)."""
    return sum(D[order[k]][order[k + 1]] for k in range(len(order) - 1))


def _turn_cost(a, b, c, points):
    """Penalize every bend, with additional cost for larger changes in direction."""
    incoming = (points[b][0] - points[a][0], points[b][1] - points[a][1])
    outgoing = (points[c][0] - points[b][0], points[c][1] - points[b][1])
    incoming_length = math.hypot(*incoming)
    outgoing_length = math.hypot(*outgoing)
    if incoming_length == 0.0 or outgoing_length == 0.0:
        return 0.0
    cosine = (incoming[0] * outgoing[0] + incoming[1] * outgoing[1]) / (
        incoming_length * outgoing_length
    )
    cosine = max(-1.0, min(1.0, cosine))
    bend_cost = 1.0 if cosine < 1.0 - 1e-9 else 0.0
    return bend_cost + 1.0 - cosine


def order_turn_cost(order, points):
    """Sum bend-count and angle costs for all internal path points."""
    return sum(
        _turn_cost(order[i - 1], order[i], order[i + 1], points)
        for i in range(1, len(order) - 1)
    )


def order_score(order, distance, points, turn_penalty):
    """Combined objective; turn_penalty is measured in equivalent cell-distance."""
    return order_length(order, distance) + turn_penalty * order_turn_cost(order, points)


def _reversed_index(index, start, end):
    return start + end - index if start <= index <= end else index


def _two_opt_turn_delta(order, start, end, points):
    """Turn-cost change from reversing a segment; internal turns are unchanged."""
    n = len(order)
    centers = {start - 1, start, end, end + 1}
    delta = 0.0
    for center in centers:
        if not 0 < center < n - 1:
            continue
        old = _turn_cost(order[center - 1], order[center], order[center + 1], points)
        new = _turn_cost(
            order[_reversed_index(center - 1, start, end)],
            order[_reversed_index(center, start, end)],
            order[_reversed_index(center + 1, start, end)],
            points,
        )
        delta += new - old
    return delta


# ---------------------------------------------------------------- step 1: greedy
def greedy(D, first, points=None, turn_penalty=0.0):
    """Build a nearest-neighbour path, preferring smooth continuations on ties/trades."""
    left = set(range(len(D)))
    left.remove(first)
    order, cur = [first], first
    while left:
        prev = order[-2] if len(order) > 1 else None
        if points is None or prev is None or turn_penalty <= 0:
            nxt = min(left, key=lambda k: (D[cur][k], k))
        else:
            nxt = min(
                left,
                key=lambda k: (
                    D[cur][k] + turn_penalty * _turn_cost(prev, cur, k, points),
                    D[cur][k],
                    k,
                ),
            )
        order.append(nxt)
        left.remove(nxt)
        cur = nxt
    return order


# ---------------------------------------------------------------- step 2: 2-opt
def two_opt(order, D, lock_first=False, deadline=None, points=None, turn_penalty=0.0):
    """Reverse a segment whenever it improves the distance-and-turn objective."""
    n, lo = len(order), (1 if lock_first else 0)
    changed = False
    improved = True
    while improved:
        improved = False
        for i in range(lo, n - 1):
            if deadline is not None and (i & 7) == 0 and time.perf_counter() > deadline:
                return changed
            for j in range(i + 1, n):
                a = order[i - 1] if i > 0 else None       # point before the reversed part
                b, c = order[i], order[j]                  # first / last point of the part
                d = order[j + 1] if j < n - 1 else None    # point after the reversed part
                old = (D[a][b] if a is not None else 0.0) + (D[c][d] if d is not None else 0.0)
                new = (D[a][c] if a is not None else 0.0) + (D[b][d] if d is not None else 0.0)
                delta = new - old
                if points is not None and turn_penalty > 0:
                    delta += turn_penalty * _two_opt_turn_delta(order, i, j, points)
                if delta < -EPS:
                    order[i:j + 1] = order[i:j + 1][::-1]
                    improved = changed = True
    return changed


# ---------------------------------------------------------------- step 3: Or-opt
def _or_opt_turn_delta(order, positions, rest, rest_positions, segment, position, affected, points):
    """Compute turn-cost change only near the removed and inserted segment boundaries."""
    old_cost = 0.0
    new_cost = 0.0
    segment_positions = {point: index for index, point in enumerate(segment)}

    def old_neighbors(point):
        index = positions[point]
        return (
            order[index - 1] if index > 0 else None,
            order[index + 1] if index + 1 < len(order) else None,
        )

    def new_neighbors(point):
        if point in segment_positions:
            index = segment_positions[point]
            prev = segment[index - 1] if index > 0 else (
                rest[position - 1] if position > 0 else None
            )
            nxt = segment[index + 1] if index + 1 < len(segment) else (
                rest[position] if position < len(rest) else None
            )
            return prev, nxt

        index = rest_positions[point]
        if index < position:
            prev = rest[index - 1] if index > 0 else None
            nxt = segment[0] if index == position - 1 else rest[index + 1]
        else:
            prev = segment[-1] if index == position else rest[index - 1]
            nxt = rest[index + 1] if index + 1 < len(rest) else None
        return prev, nxt

    for point in affected:
        prev, nxt = old_neighbors(point)
        if prev is not None and nxt is not None:
            old_cost += _turn_cost(prev, point, nxt, points)

        prev, nxt = new_neighbors(point)
        if prev is not None and nxt is not None:
            new_cost += _turn_cost(prev, point, nxt, points)
    return new_cost - old_cost


def or_opt(order, D, lock_first=False, max_seg=3, deadline=None, points=None, turn_penalty=0.0):
    """Move a piece of 1..max_seg points to a better place (maybe reversed)."""
    n, lo = len(order), (1 if lock_first else 0)
    changed = False
    improved = True
    while improved:
        improved = False
        for L in range(1, min(max_seg, n - lo) + 1):
            a = lo
            while a + L <= n:
                if deadline is not None and (a & 7) == 0 and time.perf_counter() > deadline:
                    return changed
                b = a + L - 1
                seg = order[a:b + 1]
                left = order[a - 1] if a > 0 else None
                right = order[b + 1] if b < n - 1 else None

                # change in length caused by cutting the piece out
                delta_remove = -(
                    (D[left][seg[0]] if left is not None else 0.0)
                    + (D[seg[-1]][right] if right is not None else 0.0)
                )
                if left is not None and right is not None:
                    delta_remove += D[left][right]

                rest = order[:a] + order[b + 1:]
                rest_positions = {point: index for index, point in enumerate(rest)}
                positions = {point: index for index, point in enumerate(order)}
                best = (-EPS, None, None)                  # (total change, position, piece)
                for k in range(lo, len(rest) + 1):         # try to insert before rest[k]
                    if deadline is not None and time.perf_counter() > deadline:
                        return changed
                    prev = rest[k - 1] if k > 0 else None
                    nxt = rest[k] if k < len(rest) else None
                    for s in (seg, seg[::-1]):
                        if k == a and s == seg:
                            continue
                        delta_add = (
                            (D[prev][s[0]] if prev is not None else 0.0)
                            + (D[s[-1]][nxt] if nxt is not None else 0.0)
                        )
                        if prev is not None and nxt is not None:
                            delta_add -= D[prev][nxt]
                        delta = delta_remove + delta_add
                        if points is not None and turn_penalty > 0:
                            affected = set(seg)
                            affected.update(point for point in (left, right, prev, nxt) if point is not None)
                            delta += turn_penalty * _or_opt_turn_delta(
                                order, positions, rest, rest_positions, s, k, affected, points
                            )
                        if delta < best[0]:
                            best = (delta, k, s)

                if best[1] is not None:
                    _, k, s = best
                    order[:] = rest[:k] + s + rest[k:]
                    improved = changed = True
                else:
                    a += 1
    return changed


def improve(order, distance, lock_first=False, deadline=None, points=None, turn_penalty=0.0):
    """Run 2-opt and Or-opt local search until the combined objective converges."""
    for _ in range(20):
        if deadline is not None and time.perf_counter() > deadline:
            break
        c1 = two_opt(order, distance, lock_first, deadline, points, turn_penalty)
        c2 = or_opt(order, distance, lock_first, deadline=deadline, points=points,
                    turn_penalty=turn_penalty)
        if not (c1 or c2):
            break
    return order


def sweep_orders(points, lock_first=False):
    """Yield row/column serpentine orders as smooth candidates for dense grids."""
    first_target = 1 if lock_first else 0
    for primary_axis in (1, 0):
        secondary_axis = 1 - primary_axis
        groups = {}
        for index in range(first_target, len(points)):
            primary = points[index][primary_axis]
            groups.setdefault(primary, []).append(index)

        for reverse_groups in (False, True):
            primary_values = sorted(groups, reverse=reverse_groups)
            for reverse_first_line in (False, True):
                order = [0] if lock_first else []
                for line_number, primary in enumerate(primary_values):
                    line = sorted(groups[primary], key=lambda index: points[index][secondary_axis])
                    if bool(line_number % 2) != reverse_first_line:
                        line.reverse()
                    order.extend(line)
                yield order


# ---------------------------------------------------------------- step 4: exact DP
def exact_order(D, first=None):
    """Held-Karp dynamic programming: the truly shortest open path (small n only).
    first: index that must be the start point, or None if any start is allowed."""
    n = len(D)
    INF = float("inf")
    dp = [[INF] * n for _ in range(1 << n)]       # dp[visited set][last point] = shortest length
    parent = [[-1] * n for _ in range(1 << n)]
    for s in ([first] if first is not None else range(n)):
        dp[1 << s][s] = 0.0
    for mask in range(1, 1 << n):
        for last in range(n):
            cur = dp[mask][last]
            if cur == INF:
                continue
            for nxt in range(n):
                if mask >> nxt & 1:
                    continue
                m2 = mask | 1 << nxt
                if cur + D[last][nxt] < dp[m2][nxt]:
                    dp[m2][nxt] = cur + D[last][nxt]
                    parent[m2][nxt] = last
    full = (1 << n) - 1
    end = min(range(n), key=lambda k: dp[full][k])
    order, mask = [], full
    while end != -1:                               # walk back to rebuild the path
        order.append(end)
        prev = parent[mask][end]
        mask ^= 1 << end
        end = prev
    return order[::-1]


# ---------------------------------------------------------------- main entry
def plan_erase_path(
    dirty,
    start=None,
    exact_limit=EXACT_LIMIT,
    time_budget=0.25,
    turn_penalty=DEFAULT_TURN_PENALTY,
):
    """Return cells in visiting order, balancing distance against direction changes.

    start: optional (i, j) where the eraser is at the beginning; then path[0] == start.
    time_budget: max planning time in seconds for heuristic search on large grids.
    turn_penalty: distance-equivalent weight for bends (0 restores distance-only planning).
    """
    if turn_penalty < 0:
        raise ValueError("turn_penalty must be non-negative")

    cells = dirty_cells(dirty)
    if not cells:
        return []

    if start is not None:
        start = tuple(start)
        pts = [start] + [c for c in cells if c != start]
        lock = True                                # the start point must stay first
    else:
        pts, lock = cells, False
    if len(pts) <= 1:
        return pts

    D = dist_matrix(pts)
    n = len(pts)
    if n <= exact_limit:
        seed_orders = [exact_order(D, 0 if lock else None)]
        if turn_penalty > 0:
            seed_orders.extend(sweep_orders(pts, lock))
        best_order = None
        best_score = float("inf")
        for cand in seed_orders:
            improve(cand, D, lock, points=pts, turn_penalty=turn_penalty)
            score = order_score(cand, D, pts, turn_penalty)
            if score < best_score - EPS:
                best_score = score
                best_order = cand
        return [pts[k] for k in best_order]

    deadline = time.perf_counter() + time_budget
    if lock:
        firsts = [0]
    elif n <= 50:
        firsts = list(range(n))                    # try every point as the start
    else:
        firsts = list(range(0, n, max(1, n // 20)))  # sample about 20 starts

    # Keep smooth serpentine routes as candidates, especially for dense grids.
    candidates = [
        (order_score(order, D, pts, turn_penalty), order)
        for order in sweep_orders(pts, lock)
    ]

    # Stage 1: fast screening across candidate starts using greedy + 2-opt
    for f in firsts:
        o = greedy(D, f, pts, turn_penalty)
        two_opt(o, D, lock, deadline, pts, turn_penalty)
        candidates.append((order_score(o, D, pts, turn_penalty), o))
        if candidates and time.perf_counter() > deadline:
            break

    candidates.sort(key=lambda x: x[0])

    # Stage 2: polish only the top candidates with full 2-opt + Or-opt
    best = candidates[0]
    for _, o in candidates[:3]:
        if time.perf_counter() > deadline:
            break
        improve(o, D, lock, deadline, pts, turn_penalty)
        score = order_score(o, D, pts, turn_penalty)
        if score < best[0]:
            best = (score, o)

    return [pts[k] for k in best[1]]