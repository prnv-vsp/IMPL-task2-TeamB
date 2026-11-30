#!/usr/bin/env python3
"""The whole job, step by step, each step being the script you would run by hand:

   1 board    calibration_real.py          board plane from the 4 ArUco markers (arm at the master view)
   2 pick     pick_place.py pick pen       pen out of its stand (cap marker)
   3 pen      tcp_calibration.py           pen tip touches the board at 5 points -> touched plane
   4 draw     draw.py                      the SVG, with Timo's drawing pipeline
   5 place    pick_place.py place pen      pen back into the stand (stand marker)
   6 map      occ_map.py                   home pose, grey image, occupancy map of the ink
   7 plan     trajectory.py                erase strokes for the map (printed + erase_plan.png)
   8 pick     pick_place.py pick duster    duster (handle marker)
   9 duster   tcp_calibration_duster.py    pad touches the board at 5 points -> touched plane
  10 erase    erase.py --rescan            wipes the ink cells, new map afterwards; again on that map
                                          while ink is left (--erase-passes)
  11 place    pick_place.py place duster   duster back

The steps run one after the other in ONE process, so on MuJoCo the world (tools, ink) carries over.
It stops at the first step that fails. --from N starts at step N (reusing the files of earlier steps).

MuJoCo (arm starting at the master view, empty hand, pen + duster beside the base):
  PYTHONPATH=$PWD/tests/mujoco_fake:$PYTHONPATH FAKE_FRANKA_TOOL=station \\
  FAKE_FRANKA_Q=-0.3769,-0.2338,-0.2943,-1.6116,-0.0687,1.3876,1.68 [FAKE_FRANKA_VIEW=1] \\
      python3 run_all.py --ip fake --yes
Real robot: python3 run_all.py --ip 172.16.0.2 --from 2   (step 1 by hand: it needs the arm jogged to the
  master view and a click; every moving step asks before it moves)
"""
import argparse
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def steps(a, out):
    ip = ['--ip', a.ip] + (['--yes'] if a.yes else [])
    board, tcp, duster = out / 'board_calibration.yaml', out / 'tcp_calibration.yaml', out / 'duster_calibration.yaml'
    occ, after = out / 'occ_map', out / 'occ_map_after'
    return [
        ('board', 'calibration_real.py', ['--ip', a.ip, '--marker-size', str(a.marker_size), '--out', board]),
        ('pick pen', 'pick_place.py', [*ip, 'pick', 'pen']),
        ('pen TCP', 'tcp_calibration.py', [*ip, '--pen-length', str(a.pen_length), '--board', board, '--out', tcp]),
        ('draw', 'draw.py', [*ip, '--tcp', tcp, '--svg', a.svg, '--width', str(a.width),
                             *([] if a.x is None else ['--x', str(a.x), '--y', str(a.y)]),
                             *(['--no-force-display'] if a.no_force_display else ['--force-log', out / 'draw_force.csv'])]),
        ('place pen', 'pick_place.py', [*ip, 'place', 'pen']),
        ('map', 'occ_map.py', [*ip, '--board', board, '--tool', 'none', '--out', occ]),
        ('plan', 'trajectory.py', ['--map', f'{occ}.yaml', '--out', out / 'erase_plan']),
        ('pick duster', 'pick_place.py', [*ip, 'pick', 'duster']),
        ('duster TCP', 'tcp_calibration_duster.py', [*ip, '--pad-offset', str(a.pad_offset), '--board', board,
                                                      '--out', duster]),
        ('erase', 'erase.py', [*ip, '--duster', duster, '--map', f'{occ}.yaml', '--rescan', '--rescan-out', after]),
        ('place duster', 'pick_place.py', [*ip, 'place', 'duster']),
    ]


def ink_cells(path):
    """Ink cells in a rescan map (path without extension), 0 if there is none."""
    import numpy as np
    import yaml
    f = Path(f'{path}.yaml')
    return int((np.array(yaml.safe_load(f.read_text())['occupancy']) == 1).sum()) if f.exists() else 0


def label(ip, text):
    """The step's name in the MuJoCo video (FAKE_FRANKA_RECORD)."""
    if ip == 'fake':
        import pylibfranka
        pylibfranka._base._get_world().label = text


def ink_px(ip):
    if ip != 'fake':
        return None
    import pylibfranka
    w = pylibfranka._base._get_world()
    return None if w.ink is None else int(w.ink.ink.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from', dest='start', type=int, default=1, help='first step (1..11)')
    ap.add_argument('--to', dest='stop', type=int, default=11, help='last step')
    ap.add_argument('--out', default=str(HERE), help='folder for the YAML / PNG files')
    ap.add_argument('--svg', default=str(HERE.parent / 'erasebot' / 'svg' / 'impl.svg'))
    ap.add_argument('--width', type=float, default=200.0, help='drawing width [mm]')
    ap.add_argument('--x', type=float, help='drawing top-left from marker 3 [mm] (default: centred)')
    ap.add_argument('--y', type=float, help='drawing top-left from marker 3, down [mm]')
    ap.add_argument('--erase-passes', type=int, default=4, help='erase again while the rescan sees ink, up to this')
    ap.add_argument('--marker-size', type=float, default=0.050)
    ap.add_argument('--pen-length', type=float, default=0.150, help='nominal TCP -> pen tip [m]')
    ap.add_argument('--pad-offset', type=float, default=0.031, help='nominal TCP -> duster pad [m]')
    ap.add_argument('--no-force-display', action='store_true', help='no live force window while drawing')
    ap.add_argument('--yes', action='store_true', help='MuJoCo fake only: no questions')
    ap.add_argument('--ip', default='172.16.0.2')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE))
    t_all = time.time()

    def run(k, name, script, args):
        print(f'\n{"=" * 20} step {k}: {name}  ({script} {" ".join(map(str, args))})', flush=True)
        label(a.ip, f'step {k}: {name}   ({script})')
        t0 = time.time()
        sys.argv = [script, *map(str, args)]
        try:
            runpy.run_path(str(HERE / script), run_name='__main__')
            code = 0
        except SystemExit as e:
            code = e.code
        px = ink_px(a.ip)
        print(f'-- step {k} ({name}): {"ok" if code in (0, None) else f"FAILED ({code})"}, {time.time() - t0:.0f} s'
              + (f', ink on the board: {px} px' if px is not None else ''), flush=True)
        if code not in (0, None):
            sys.exit(f'Stopped at step {k} ({name}). Fix it, then: run_all.py --from {k}')

    for k, (name, script, args) in enumerate(steps(a, out), 1):
        if not a.start <= k <= a.stop:
            continue
        run(k, name, script, args)
        if name == 'erase':                     # the rescan still sees ink: wipe what is left, on its own map
            prev = out / 'occ_map_after'
            for p in range(2, a.erase_passes + 1):
                left = ink_cells(prev)
                if left == 0:
                    break
                print(f'\n{left} cells still have ink: erase pass {p}', flush=True)
                nxt = out / f'occ_map_after{p}'
                run(k, f'erase pass {p}', script, [*args[:args.index('--map') + 1], f'{prev}.yaml', '--rescan',
                                                   '--rescan-out', nxt])
                prev = nxt
            left = ink_cells(prev)
            print(f'\nAfter erasing: {"the board is clean" if left == 0 else f"{left} cells still have ink"} '
                  f'(rescan {prev.name}.yaml)', flush=True)
    print(f'\nAll steps done in {time.time() - t_all:.0f} s.')


if __name__ == '__main__':
    main()
