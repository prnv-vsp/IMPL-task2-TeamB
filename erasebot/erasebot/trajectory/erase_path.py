"""Erase-path planner: shortest path through all dirty grid cells.

Input : dirty[j][i]  0/1 grid. j = row (y, row 0 = top), i = column (x, column 0 = left).
Output: list of (i, j) cells, i.e. (x, y), in the order the eraser should visit them.
Lengths are in cell units (multiply by gridSize to get a real distance).
"""
import math
import time

EXACT_LIMIT = 12   # up to this many points: exact DP; above: greedy + 2-opt + Or-opt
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


# ---------------------------------------------------------------- step 1: greedy
def greedy(D, first):
    """Nearest neighbour: always go to the closest point not visited yet."""
    left = set(range(len(D)))
    left.remove(first)
    order, cur = [first], first
    while left:
        nxt = min(left, key=lambda k: (D[cur][k], k))
        order.append(nxt)
        left.remove(nxt)
        cur = nxt
    return order


# ---------------------------------------------------------------- step 2: 2-opt
def two_opt(order, D, lock_first=False, deadline=None):
    """Reverse a part of the path whenever that makes it shorter. Edits order in place."""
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
                if new < old - EPS:
                    order[i:j + 1] = order[i:j + 1][::-1]
                    improved = changed = True
    return changed


# ---------------------------------------------------------------- step 3: Or-opt
def or_opt(order, D, lock_first=False, max_seg=3, deadline=None):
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
                best = (-EPS, None, None)                  # (total change, position, piece)
                for k in range(lo, len(rest) + 1):         # try to insert before rest[k]
                    prev = rest[k - 1] if k > 0 else None
                    nxt = rest[k] if k < len(rest) else None
                    for s in (seg, seg[::-1]):
                        delta_add = (
                            (D[prev][s[0]] if prev is not None else 0.0)
                            + (D[s[-1]][nxt] if nxt is not None else 0.0)
                        )
                        if prev is not None and nxt is not None:
                            delta_add -= D[prev][nxt]
                        if delta_remove + delta_add < best[0]:
                            best = (delta_remove + delta_add, k, s)

                if best[1] is not None:
                    _, k, s = best
                    order[:] = rest[:k] + s + rest[k:]
                    improved = changed = True
                else:
                    a += 1
    return changed


def improve(order, distance, lock_first=False, deadline=None):
    """Run 2-opt and Or-opt local search until convergence."""
    for _ in range(20):
        if deadline is not None and time.perf_counter() > deadline:
            break
        c1 = two_opt(order, distance, lock_first, deadline)
        c2 = or_opt(order, distance, lock_first, deadline=deadline)
        if not (c1 or c2):
            break
    return order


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
def plan_erase_path(dirty, start=None, exact_limit=EXACT_LIMIT, time_budget=0.25):
    """Return the (i, j) cells in visiting order within a bounded time budget.

    start: optional (i, j) where the eraser is at the beginning; then path[0] == start.
    time_budget: max planning time in seconds for heuristic search on large grids.
    """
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
        order = exact_order(D, 0 if lock else None)
        return [pts[k] for k in order]

    deadline = time.perf_counter() + time_budget
    if lock:
        firsts = [0]
    elif n <= 50:
        firsts = list(range(n))                    # try every point as the start
    else:
        firsts = list(range(0, n, max(1, n // 20)))  # sample about 20 starts

    # Stage 1: fast screening across candidate starts using greedy + 2-opt
    candidates = []
    for f in firsts:
        o = greedy(D, f)
        two_opt(o, D, lock, deadline)
        candidates.append((order_length(o, D), o))
        if candidates and time.perf_counter() > deadline:
            break

    candidates.sort(key=lambda x: x[0])

    # Stage 2: polish only the top candidates with full 2-opt + Or-opt
    best = candidates[0]
    for _, o in candidates[:3]:
        if time.perf_counter() > deadline:
            break
        improve(o, D, lock, deadline)
        length = order_length(o, D)
        if length < best[0]:
            best = (length, o)

    return [pts[k] for k in best[1]]