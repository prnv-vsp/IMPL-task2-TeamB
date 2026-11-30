#!/usr/bin/env python3
"""Erase trajectory: the fastest strokes that wipe every ink cell of an occupancy map (occ_map.py).

    python3 trajectory.py --map occ_map.yaml            # prints the plan, saves erase_plan.yaml / .png

erase.py calls grid_strokes() itself; this script shows the plan before anything moves.
Strokes are pad-centre paths in the board frame (u, v, metres; T_base_drawing of the map's board);
the pad is lifted between strokes.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

def _seg_time(length, speed, min_t=0.5):
    """Duration of one straight min-jerk segment (it stops at both ends)."""
    return max(1.875 * length / speed, min_t) if length > 0 else 0.0


def _line_plan(occ, wipe_speed, air_speed, lift_time, cell, ext=0.0):
    """Sweeps along axis 1 (each row is one line), points as (row, col) grid coordinates.
    ext: how far (in cells) each run is wiped past its end cell centres.
    Returns (cost, [stroke, ...]) with stroke = [(row, col), ...] wiped in contact."""
    def cost_contact(d):
        return _seg_time(d * cell, wipe_speed)

    def cost_lift(d):
        return lift_time + d * cell / air_speed

    lines = []                                       # (row, [(first col, last col), ...])
    for i, row in enumerate(occ):
        cols = np.flatnonzero(row)
        if cols.size == 0:
            continue
        runs = [[cols[0], cols[0]]]
        for c in cols[1:]:
            gap = c - runs[-1][1]
            if gap == 1 or cost_contact(gap) <= cost_lift(gap):   # wipe through short gaps
                runs[-1][1] = c
            else:
                runs.append([c, c])
        lines.append((i, runs))

    def walk(i, runs, rev):
        """Points of one line in one direction; a one-cell run is wiped across its cell."""
        order = runs[::-1] if rev else runs
        out = []
        for a, b in order:
            e = max(ext, 0.5) if a == b else ext
            a, b = a - e, b + e
            out.append([(i, b), (i, a)] if rev else [(i, a), (i, b)])
        return out                                   # list of runs, lift between runs

    def runs_cost(rs):
        c = sum(cost_contact(abs(r[1][1] - r[0][1])) for r in rs)
        return c + sum(cost_lift(np.hypot(*np.subtract(b[0], a[-1]))) for a, b in zip(rs[:-1], rs[1:]))

    # DP over the lines in order, state = direction of the current line
    INF = float("inf")
    best = [[INF, INF] for _ in lines]
    back = [[None, None] for _ in lines]
    walks = [[walk(i, r, False), walk(i, r, True)] for i, r in lines]
    for k in range(len(lines)):
        for d in (0, 1):
            own = runs_cost(walks[k][d])
            if k == 0:
                best[k][d], back[k][d] = lift_time + own, (None, None)
                continue
            for pd in (0, 1):
                dist = np.hypot(*np.subtract(walks[k][d][0][0], walks[k - 1][pd][-1][-1]))
                contact, lift = cost_contact(dist), cost_lift(dist)
                c = best[k - 1][pd] + min(contact, lift) + own
                if c < best[k][d]:
                    best[k][d], back[k][d] = c, (pd, contact <= lift)
    if not lines:
        return 0.0, []
    d = int(np.argmin(best[-1]))
    cost, chosen = best[-1][d], []
    for k in range(len(lines) - 1, -1, -1):
        chosen.append((walks[k][d], back[k][d][1]))
        d = back[k][d][0] if back[k][d][0] is not None else d
    chosen.reverse()

    strokes = []
    for k, (runs, joined_to_prev) in enumerate(chosen):
        for r, pts in enumerate(runs):
            if k > 0 and r == 0 and joined_to_prev:
                strokes[-1] += pts                   # stay in contact from the previous line
            else:
                strokes.append(list(pts))
    return cost, strokes


def grid_strokes(occ, cell, top_left_uv, track=None, wipe_speed=0.05, air_speed=0.10, lift_time=10.0):
    """Fastest wipe of the occupied cells of an occupancy map (calibration/occ_map.py).

    occ: rows x cols; 1 = ink, -1 = unknown (wiped too, to be safe), 0 = clean.
    Layout as occ_map: row 0 = largest v, col 0 = smallest u, cell centre
    (u_left + (j + 0.5) cell, v_top - (i + 0.5) cell), cell and top_left_uv in metres.
    track: width the round pad wipes (m, default cell). Each run is wiped past its end cell
    centres by cell/2 - sqrt((track/2)^2 - (cell/2)^2), so the round pad also covers the end
    cells' far corners (4.2 mm for 25 mm cells and a 30 mm track).

    Touchdowns are the expensive part (lift, travel, gentle descent, press: `lift_time`), then
    stops at corners (every straight segment is min-jerk), then distance. So:
      * sweeps run along rows or along columns, whichever is cheaper;
      * in each line, runs of ink cells are joined when wiping across the gap is cheaper
        than lifting over it;
      * the direction of every line, and contact-or-lift between consecutive lines, are
        chosen by dynamic programming over the lines (exact for lines taken in order).
    Returns (strokes, seconds, axis): strokes = [N x 2 array of pad-centre (u, v), ...],
    each wiped in contact (lift between strokes); seconds = estimated time; axis 'rows'|'cols'.
    """
    occ = np.asarray(occ) != 0
    (ul, vt) = top_left_uv
    r, h = (track or cell) / 2, cell / 2
    if r <= h:
        raise ValueError(f"pad track {2 * r * 1e3:.0f} mm must be wider than the cells ({cell * 1e3:.0f} mm)")
    ext = (h - np.sqrt(max(r * r - h * h, 0.0))) / cell if r < h * np.sqrt(2) else 0.0
    c_rows, s_rows = _line_plan(occ, wipe_speed, air_speed, lift_time, cell, ext)
    c_cols, s_cols = _line_plan(occ.T, wipe_speed, air_speed, lift_time, cell, ext)
    if c_cols < c_rows:
        cost, strokes, axis = c_cols, [[(j, i) for i, j in s] for s in s_cols], "cols"
    else:
        cost, strokes, axis = c_rows, s_rows, "rows"
    to_uv = lambda i, j: (ul + (j + 0.5) * cell, vt - (i + 0.5) * cell)   # noqa: E731
    out = []
    for s in strokes:
        pts = [to_uv(i, j) for i, j in s]
        keep = [pts[0]] + [p for a, p in zip(pts[:-1], pts[1:]) if np.hypot(p[0] - a[0], p[1] - a[1]) > 1e-9]
        out.append(np.array(keep))
    return out, float(cost), axis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    ap.add_argument('--map', default=str(here / 'occ_map.yaml'), help='occ_map.py output')
    ap.add_argument('--wipe-speed', type=float, default=0.05, help='pad speed while wiping [m/s]')
    ap.add_argument('--lift-time', type=float, default=10.0, help='cost of one lift + touchdown [s]')
    ap.add_argument('--out', default=str(here / 'erase_plan'), help='output path without extension')
    a = ap.parse_args()
    import cv2
    import yaml
    m = yaml.safe_load(Path(a.map).read_text())
    occ, cell = np.array(m['occupancy']), m['cell_mm'] / 1000
    strokes, sec, axis = grid_strokes(occ, cell, m['grid_top_left_uv'], track=m['track_mm'] / 1000,
                                      wipe_speed=a.wipe_speed, lift_time=a.lift_time)
    n = int((occ != 0).sum())
    print(f'{n} cells to wipe ({int((occ == -1).sum())} unknown): {len(strokes)} stroke(s) along the {axis}, '
          f'about {sec:.0f} s')
    for k, s in enumerate(strokes):
        print(f'  stroke {k + 1}: {len(s)} points, {np.sum(np.linalg.norm(np.diff(s, axis=0), axis=1)) * 1e3:.0f} mm')
    T = np.array(yaml.safe_load(Path(m['board_file']).read_text())['T_base_drawing'])
    out = {'map': str(a.map), 'axis': axis, 'seconds': sec, 'frame': 'board (u, v) in m; base = T_base_drawing',
           'strokes_uv': [s.tolist() for s in strokes],
           'strokes_base': [(s @ T[:3, :2].T + T[:3, 3]).tolist() for s in strokes]}
    Path(a.out + '.yaml').write_text(yaml.safe_dump(out, sort_keys=False))
    px = 4.0                                                 # picture: 4 px per mm
    (ul, vt), (R, Cn) = m['grid_top_left_uv'], occ.shape
    img = np.full((round(R * cell * 1000 * px), round(Cn * cell * 1000 * px), 3), 255, np.uint8)
    to_px = lambda u, v: (int(round((u - ul) * 1000 * px)), int(round((vt - v) * 1000 * px)))   # noqa: E731
    for i, j in zip(*np.nonzero(occ)):
        p0 = to_px(ul + j * cell, vt - i * cell)
        p1 = to_px(ul + (j + 1) * cell, vt - (i + 1) * cell)
        cv2.rectangle(img, p0, p1, (150, 220, 150) if occ[i, j] == 1 else (180, 180, 180), -1)
    for i in range(R + 1):
        cv2.line(img, (0, round(i * cell * 1000 * px)), (img.shape[1], round(i * cell * 1000 * px)), (220, 220, 220), 1)
    for j in range(Cn + 1):
        cv2.line(img, (round(j * cell * 1000 * px), 0), (round(j * cell * 1000 * px), img.shape[0]), (220, 220, 220), 1)
    for k, s in enumerate(strokes):
        pts = np.array([to_px(u, v) for u, v in s], np.int32)
        cv2.polylines(img, [pts], False, (200, 60, 30), 3)
        cv2.circle(img, tuple(int(v) for v in pts[0]), 8, (30, 30, 200), -1)          # stroke start
    cv2.imwrite(a.out + '.png', img)
    print(f'Saved {a.out}.yaml and {a.out}.png (red dot = stroke start)')


if __name__ == '__main__':
    sys.exit(main())
