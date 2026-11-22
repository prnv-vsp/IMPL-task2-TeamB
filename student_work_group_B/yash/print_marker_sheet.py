#!/usr/bin/env python3
"""One A4 sheet with every ArUco marker we stick on things, drawn as vectors at exact size.

    python3 print_marker_sheet.py                 # -> markers/marker_sheet_A4.pdf

  IDs 0-3  50 mm   board corners (calibration_*.py, --marker-size 0.050)
  ID  4    11 mm   top face of the pen cap (24 mm flat; the gripper lip presses from r = 8.2 mm)
  ID  5    16 mm   end face of the duster handle (25 mm flat)

Dictionary DICT_4X4_50. Marker size = the outer edge of the black square. Every marker has a
ruler drawn against it: print at 100 % ("Actual size", no "Fit to page"), then check the
ruler with a real one and measure the black square before you trust the size.
"""
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

HERE = os.path.dirname(os.path.realpath(__file__))
OUT = os.path.join(HERE, 'markers', 'marker_sheet_A4.pdf')
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
W, H = 210.0, 297.0                       # A4, mm
GREY = '0.55'


def marker(ax, mid, x, y, size):
    """Marker with its lower-left corner at (x, y) mm, size = black square edge."""
    bits = cv2.aruco.generateImageMarker(DICT, mid, 6)        # 6x6 cells incl. black border
    cell = size / 6
    for r in range(6):
        for c in range(6):
            if bits[r, c] == 0:
                ax.add_patch(Rectangle((x + c * cell, y + (5 - r) * cell), cell, cell,
                                       fc='black', ec='black', lw=0.05))


def ruler(ax, x, y, length_mm, vertical=False):
    """mm ruler starting at (x, y); ticks grow at 5 and 10 mm, cm numbers."""
    for i in range(int(length_mm) + 1):
        t = 3.0 if i % 10 == 0 else 2.0 if i % 5 == 0 else 1.2
        if vertical:
            ax.plot([x, x - t], [y + i, y + i], 'k', lw=0.25)
        else:
            ax.plot([x + i, x + i], [y, y - t], 'k', lw=0.25)
        if i % 10 == 0:
            if vertical:
                ax.text(x - 3.6, y + i, f'{i // 10}', ha='right', va='center', fontsize=5)
            else:
                ax.text(x + i, y - 3.6, f'{i // 10}', ha='center', va='top', fontsize=5)
    if vertical:
        ax.plot([x, x], [y, y + length_mm], 'k', lw=0.3)
    else:
        ax.plot([x, x + length_mm], [y, y], 'k', lw=0.3)
        ax.text(x + length_mm + 1.5, y - 3.6, 'cm', ha='left', va='top', fontsize=5)


def cut_square(ax, x, y, s):
    ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=GREY, lw=0.4, ls=(0, (2, 2))))


def board_marker(ax, mid, cx, top, corner):
    size, quiet = 50.0, 8.0
    x, y = cx - size / 2, top - quiet - size
    cut_square(ax, x - quiet, y - quiet, size + 2 * quiet)
    marker(ax, mid, x, y, size)
    ruler(ax, x, y - quiet - 1.5, 50)                      # under it, from its left edge
    ruler(ax, x - quiet - 1.5, y, 50, vertical=True)       # beside it, from its bottom edge
    ax.text(cx, y - quiet - 9, f'ID {mid}  -  board corner {corner}', ha='center', va='top',
            fontsize=9, weight='bold')
    ax.text(cx, y - quiet - 13.5, 'black square = 50 mm  (DICT_4X4_50)', ha='center', va='top', fontsize=6.5)


def tool_marker(ax, mid, cx, cy, size, disc, title, note):
    x, y = cx - size / 2, cy - size / 2
    ax.add_patch(Circle((cx, cy), disc / 2, fill=False, ec=GREY, lw=0.4, ls=(0, (2, 2))))
    marker(ax, mid, x, y, size)
    ruler(ax, cx - disc / 2, cy - disc / 2 - 3, 20)
    ax.text(cx, cy - disc / 2 - 10, f'ID {mid}  -  {title}', ha='center', va='top', fontsize=9, weight='bold')
    ax.text(cx, cy - disc / 2 - 14.5, f'black square = {size:g} mm, cut on the {disc:g} mm circle',
            ha='center', va='top', fontsize=6.5)
    ax.text(cx, cy - disc / 2 - 18, note, ha='center', va='top', fontsize=6.5)


def main():
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect('equal')
    ax.axis('off')

    ax.text(W / 2, H - 9, 'FR3 draw & erase - ArUco markers (DICT_4X4_50)', ha='center', va='top',
            fontsize=12, weight='bold')
    ax.text(W / 2, H - 15, 'Print at 100 % / "Actual size" (no "Fit to page"). Check the 10 cm bar with a real '
            'ruler, then measure each black square.', ha='center', va='top', fontsize=7)
    ruler(ax, W / 2 - 50, H - 21, 100)
    ax.text(W / 2, H - 27.5, '10 cm check bar', ha='center', va='top', fontsize=6, color=GREY)

    # board corners, laid out as seen from above:   3 ---- 2
    #                                                0 ---- 1
    for mid, cx, top, corner in ((3, 60, 262, 'top-left'), (2, 155, 262, 'top-right'),
                                 (0, 60, 175, 'bottom-left'), (1, 155, 175, 'bottom-right')):
        board_marker(ax, mid, cx, top, corner)

    tool_marker(ax, 4, 60, 55, 11, 22, 'pen cap (top face)',
                'centre it on the cap; the lip stays outside r = 8.2 mm')
    tool_marker(ax, 5, 155, 55, 16, 23, 'duster handle (end face)', 'centre it on the 25 mm handle end')

    ax.text(W / 2, 12, 'Board layout seen from above: 3 top-left, 2 top-right, 0 bottom-left, 1 bottom-right. '
            'Calibration: --marker-size 0.050 (or the size you measured).', ha='center', va='bottom', fontsize=6.5)
    ax.text(W / 2, 7, 'Keep the white border around each marker when cutting (dashed line).',
            ha='center', va='bottom', fontsize=6.5, color=GREY)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT)
    print(OUT)


if __name__ == '__main__':
    main()
