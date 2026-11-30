#!/usr/bin/env python3
"""Draw an SVG on the board with the pen.

  strokes  drawing/ = Timo's pipeline from erasebot (ported from DrawBot): parse the SVG, sample the
           curves, simplify (0.2 mm), order the strokes (nearest neighbour), --fill hatches filled areas.
           Board coordinates in mm: origin at marker 3 (top-left), x to marker 2, y down to marker 0.
  place    --width mm wide (height from the SVG's aspect), centred on the board, or top-left at --x --y
  board    tcp_calibration.yaml: the 4 corners on the plane the pen tip touched, for the NOMINAL pen
           length; drawing with that same nominal length on that plane is right (see README)
  motion   the FR3's own controllers, as erase.py:
             air   joint position moves to --hover above the first stroke
             draw  ONE Cartesian impedance motion for all strokes (erase.wipe): down until --force,
                   follow the stroke while an outer loop holds the force (3 N), pen up UP_HEIGHT (10 mm),
                   travel to the next stroke, down again ...
             then  pen up, back to where the arm started
  force    a live window shows the 6 axes (Fx Fy Fz Tx Ty Tz) of the pen tip on the board, from the
           FR3's O_F_ext_hat_K (force_display.py); --force-log saves them, --no-force-display hides it

Real robot (pen grasped: pick_place.py pick pen; Desk: Franka Hand; hand on the stop; asks first):
  python3 draw.py --ip 172.16.0.2 --tcp tcp_calibration.yaml --svg ../erasebot/svg/impl.svg --width 200
MuJoCo (the pen leaves ink where it presses > 0.5 N):
  PYTHONPATH=$PWD/tests/mujoco_fake:$PYTHONPATH FAKE_FRANKA_TOOL=pen FAKE_FRANKA_VIEW=1 \\
      python3 draw.py --ip fake --yes --tcp tcp_calibration.yaml --svg ../erasebot/svg/impl.svg
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
EB = HERE.parent / 'erasebot'                              # Timo's drawing pipeline and sample SVGs (erasebot.drawing)
sys.path.append(str(HERE.parent / 'impedance_sim'))
import erase as er                                        # noqa: E402
import occ_map as om                                      # noqa: E402


def board_frame(tcp_file):
    """(origin = corner 3, unit x -> corner 2, unit y -> corner 0, width m, height m, n, d, pen length)."""
    c = yaml.safe_load(Path(tcp_file).read_text())
    k = c['board']['corners']
    P = {int(i): np.array(v, float) for i, v in k.items()}
    n, d = np.array(c['touched_plane']['n'], float), float(c['touched_plane']['d'])
    ex = P[2] - P[3]
    w = np.linalg.norm(ex)
    ex /= w
    ey = (P[0] - P[3]) - ((P[0] - P[3]) @ ex) * ex
    h = np.linalg.norm(ey)
    return P[3], ex, ey / h, w, h, n, d, float(c['pen_length_nominal'])


def svg_strokes(a, w_mm, h_mm):
    sys.path.insert(0, str(EB))
    from erasebot.drawing import FillSettings, Placement, load_svg, svg_to_strokes
    drawing = load_svg(Path(a.svg).read_bytes())
    width = a.width
    height = width * drawing.aspect
    x = (w_mm - width) / 2 if a.x is None else a.x
    y = (h_mm - height) / 2 if a.y is None else a.y
    if x < 0 or y < 0 or x + width > w_mm or y + height > h_mm:
        sys.exit(f'The drawing ({width:.0f} x {height:.0f} mm at {x:.0f}, {y:.0f}) does not fit on the board '
                 f'({w_mm:.0f} x {h_mm:.0f} mm between the marker centres)')
    fill = FillSettings() if a.fill else None
    return svg_to_strokes(drawing, Placement(x, y, width, height), a.spacing, True, fill), (x, y, width, height)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--svg', default=str(EB / 'svg' / 'impl.svg'))
    ap.add_argument('--tcp', default=str(HERE / 'tcp_calibration.yaml'), help='tcp_calibration.py output')
    ap.add_argument('--width', type=float, default=200.0, help='drawing width [mm]')
    ap.add_argument('--x', type=float, help='drawing top-left from marker 3, along the top edge [mm] (default: centred)')
    ap.add_argument('--y', type=float, help='drawing top-left from marker 3, down [mm] (default: centred)')
    ap.add_argument('--spacing', type=float, default=2.0, help='curve sampling [mm]')
    ap.add_argument('--fill', action='store_true', help='hatch filled areas too (Timo\'s hatching)')
    ap.add_argument('--force', type=float, default=3.0, help='pen force on the board [N] (2 N: the sim pen hopped)')
    ap.add_argument('--speed', type=float, default=0.03, help='drawing speed [m/s]')
    ap.add_argument('--travel-speed', type=float, default=0.08, help='pen-up travel between strokes [m/s]')
    ap.add_argument('--stiffness', type=float, default=1000.0, help='Cartesian impedance into the board [N/m]')
    ap.add_argument('--lat-stiffness', type=float, default=3000.0, help='Cartesian impedance along the board [N/m]')
    ap.add_argument('--rot-stiffness', type=float, default=150.0)
    ap.add_argument('--touch-speed', type=float, default=0.003, help='last 3 mm of each touchdown [m/s]')
    ap.add_argument('--force-gain', type=float, default=0.002, help='outer loop: depth rate per N of force error [m/s/N]')
    ap.add_argument('--depth-rate', type=float, default=0.01)
    ap.add_argument('--max-depth', type=float, default=0.02, help='reference never deeper than this below the plane [m]')
    ap.add_argument('--max-force', type=float, default=10.0, help='stop above this force [N]')
    ap.add_argument('--max-sink', type=float, default=0.008, help='stop if the tip is this far below the plane [m]')
    ap.add_argument('--hover', type=float, default=0.02, help='pen tip above the board for the air moves [m]')
    ap.add_argument('--clear', type=float, default=0.15, help='detour height if a straight air move would touch [m]')
    ap.add_argument('--joint-speed', type=float, default=0.2)
    ap.add_argument('--camera-side', type=int, choices=(1, -1), default=1)
    ap.add_argument('--no-force-display', action='store_true', help='no live 6-axis force window')
    ap.add_argument('--force-log', help='write the pen tip force (6 axes, 100 Hz) to this CSV file')
    ap.add_argument('--yes', action='store_true', help='MuJoCo fake only: do not ask before moving')
    ap.add_argument('--ip', default='172.16.0.2')
    a = ap.parse_args()
    if a.yes and a.ip != 'fake':
        sys.exit('--yes is only for the MuJoCo fake (--ip fake)')
    if not 0 < a.force < a.max_force <= 30:
        sys.exit('need 0 < --force < --max-force <= 30 N')
    a.wipe_speed, a.reflex_force, a.lift = a.speed, a.max_force + 5.0, a.clear

    o, ex, ey, w, h, n, d, pen = board_frame(a.tcp)
    strokes, (x, y, sw, sh) = svg_strokes(a, w * 1000, h * 1000)
    if not strokes:
        sys.exit('The SVG gave no strokes')
    paths = []
    for s in strokes:
        p = o + np.outer(np.array(s.points)[:, 0] / 1000, ex) + np.outer(np.array(s.points)[:, 1] / 1000, ey)
        paths.append(p - np.outer(p @ n + d, n))                  # exactly on the touched plane
    length = sum(s.length() for s in strokes)
    print(f'{Path(a.svg).name}: {len(strokes)} strokes, {length:.0f} mm, {sw:.0f} x {sh:.0f} mm at ({x:.0f}, {y:.0f}) mm '
          f'from marker 3. Pen {pen * 1e3:.1f} mm below the hand TCP (nominal), {a.force:.1f} N, {a.speed * 1e3:.0f} mm/s.')

    import tcp_calibration as tc
    model = tc.Model(pen, a.camera_side)
    arm = tc.FrankaArm(a, model)
    arm.robot.set_cartesian_impedance([a.lat_stiffness] * 2 + [a.stiffness] + [a.rot_stiffness] * 3)
    q_home = arm.q()
    if not a.yes and input('Pen held, area clear, hand on the stop. Start? The arm will move. [y/N] ').strip().lower() != 'y':
        sys.exit('aborted, the arm did not move')

    disp = None
    if not a.no_force_display:                            # live 6-axis force of the pen tip on the board
        from force_display import ForceDisplay
        disp = ForceDisplay(pen, normal=n, title=f'Pen tip on the board ({Path(a.svg).name})', log=a.force_log)
        arm.monitors.append(disp)
    elif a.force_log:
        sys.exit('--force-log needs the force display (leave out --no-force-display)')
    t0 = time.time()
    er.air_to(arm, model, paths[0][0] + n * a.hover, n, a)
    r = er.wipe(arm, paths, n, d, pen, a)
    f = r['force']
    print(f'Drew {r["strokes_done"]} of {len(paths)} strokes' +
          (f': force {f[0]:.2f} N (90 % of the time {f[3]:.2f}..{f[4]:.2f})' if f else '') +
          (f'  STOPPED: {r["why"]}' if r['why'] else ''))
    arm.move_joints(model.ik(model.tip_pose(arm.q()).translation + n * a.hover, -n, arm.q()), a.joint_speed)
    a.yes = True
    om.go_home(arm, model, q_home, n, a)
    print(f'Drawing took {time.time() - t0:.0f} s (wall clock).')
    if disp is not None:
        arm.monitors.remove(disp)
        disp.close(keep_open=True)                        # stays on screen until this program ends
        if not a.yes:
            input('Press Enter to close the force window. ')
    if r['why']:
        sys.exit(1)


if __name__ == '__main__':
    main()
