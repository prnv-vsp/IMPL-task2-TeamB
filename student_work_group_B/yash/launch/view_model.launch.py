"""Show the FR3 + hand + D435 mount + D435 + pen in RViz, with joint sliders.

    ros2 launch launch/view_model.launch.py               # empty hand, pen + duster on the board
    ros2 launch launch/view_model.launch.py pen_case:=B   # pen case B
    ... camera_side:=-1   to put the camera on the hand's other screw hole
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

PROJECT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
CALIB = os.path.join(PROJECT, '..', '..', 'calibration')                  # the URDF lives in calibration/urdf now
XACRO = os.path.realpath(os.path.join(CALIB, 'urdf', 'fr3_pen_camera.urdf.xacro'))  # absolute path -> absolute mesh path
BUILD = os.path.realpath(os.path.join(CALIB, 'urdf', 'build_urdf.py'))   # xacro + bare fingers when tools:=true
RVIZ = os.path.join(PROJECT, 'launch', 'view_model.rviz')

PEN_RADIUS = 0.008  # keep equal to the xacro default; the fingers close onto it

# Franka's "ready" pose, so the arm starts inside its joint limits
READY = {'fr3_joint1': 0.0, 'fr3_joint2': -0.785, 'fr3_joint3': 0.0, 'fr3_joint4': -2.356,
         'fr3_joint5': 0.0, 'fr3_joint6': 1.571, 'fr3_joint7': 0.785,
         'fr3_finger_joint1': PEN_RADIUS}


def generate_launch_description():
    pen_case = LaunchConfiguration('pen_case')
    camera_side = LaunchConfiguration('camera_side')

    robot_description = ParameterValue(
        Command([BUILD, ' hand:=true',
                 ' pen_case:=', pen_case, ' tools:=', LaunchConfiguration('tools'), ' camera_side:=', camera_side,
                 ' pen_radius:=', str(PEN_RADIUS)]),
        value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument('pen_case', default_value='none',
                              description='none: empty hand (pen stands on the board), A: pen along TCP z, B: along TCP x'),
        DeclareLaunchArgument('tools', default_value='true', description='gripper attachments, pen and duster from cad/'),
        DeclareLaunchArgument('camera_side', default_value='1', description='1 or -1: which hand screw hole'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description}]),
        Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui',
             parameters=[{'zeros.' + k: v for k, v in READY.items()}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', RVIZ]),
    ])
