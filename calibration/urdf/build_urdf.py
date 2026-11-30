#!/usr/bin/env python3
"""xacro + one fix-up: with tools:=true the Franka Hand's black finger pads are taken off
(the gripper attachments go round the bare metal fingers), so the finger visual is
swapped for a copy of Franka's finger.dae without the pad.

    urdf/build_urdf.py hand:=true pen_case:=none ...      # same arguments as xacro, URDF on stdout

franka_description has no option for this and an included link can't be edited from
xacro, hence the string swap. The pad-free mesh is made from Franka's file on first use
(meshes/tools/finger_no_pad.dae). Collision boxes are Franka's, unchanged.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
XACRO = os.path.join(HERE, 'fr3_pen_camera.urdf.xacro')
NO_PAD = os.path.realpath(os.path.join(HERE, '..', 'meshes', 'tools', 'finger_no_pad.dae'))
FINGER = 'package://franka_description/meshes/robot_ee/franka_hand_white/visual/finger.dae'
PAD_NODE = re.compile(r'\s*<node id="node0".*?</node>', re.S)   # node0 = Part__Feature_007 = dark pad


def no_pad_mesh():
    if not os.path.exists(NO_PAD):
        from ament_index_python.packages import get_package_share_directory
        src = os.path.join(get_package_share_directory('franka_description'),
                           'meshes', 'robot_ee', 'franka_hand_white', 'visual', 'finger.dae')
        dae = open(src).read()
        assert '#Part__Feature_007-mesh' in PAD_NODE.search(dae).group(0), 'finger.dae layout changed'
        with open(NO_PAD, 'w') as f:
            f.write(PAD_NODE.sub('', dae, count=1))
    return 'file://' + NO_PAD


def main(args):
    urdf = subprocess.run(['xacro', XACRO, *args], check=True, capture_output=True, text=True).stdout
    if 'tools:=false' not in args:
        assert FINGER in urdf, 'finger mesh not found in the URDF'
        urdf = urdf.replace(FINGER, no_pad_mesh())
    return urdf


if __name__ == '__main__':
    try:
        sys.stdout.write(main(sys.argv[1:]))
    except subprocess.CalledProcessError as e:
        sys.exit(e.stderr)
