"""Simulation: FR3 + hand + D435 mount + D435 + pen + board, with an arm that moves.

    ros2 launch sim/sim.launch.py              # empty hand, pen + duster on the board
    ros2 launch sim/sim.launch.py pen_case:=B rviz:=false

Then, in a second terminal:   python3 calibration_sim.py --yes

What runs (simulation only, nothing here is for the real robot):
  ros2_control_node   mock hardware from the xacro's sim:=true block; follows position commands
  fr3_arm_controller  position JointTrajectoryController, same action name as on the real FR3
  joint_state_broadcaster -> /joint_states -> robot_state_publisher -> TF
  fake_camera.py      renders the 4 ArUco markers seen by the wrist camera
  rviz2               robot, markers and camera image
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, LogInfo
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

SIM = os.path.dirname(os.path.realpath(__file__))
PROJECT = os.path.dirname(SIM)
XACRO = os.path.join(PROJECT, 'urdf', 'fr3_pen_camera.urdf.xacro')
BUILD = os.path.join(PROJECT, 'urdf', 'build_urdf.py')   # xacro + bare fingers when tools:=true


def generate_launch_description():
    robot_description = {'robot_description': ParameterValue(
        Command([BUILD, ' hand:=true sim:=true',
                 ' pen_case:=', LaunchConfiguration('pen_case'), ' tools:=', LaunchConfiguration('tools'),
                 ' camera_side:=', LaunchConfiguration('camera_side'),
                 ' pen_length:=', LaunchConfiguration('pen_length')]),
        value_type=str)}

    spawn_jsb = Node(package='controller_manager', executable='spawner',
                     arguments=['joint_state_broadcaster', '--controller-manager', '/controller_manager'])
    spawn_arm = Node(package='controller_manager', executable='spawner',
                     arguments=['fr3_arm_controller', '--controller-manager', '/controller_manager'])

    return LaunchDescription([
        DeclareLaunchArgument('pen_case', default_value='none',
                              description='none: empty hand (pen stands on the board), A: pen along TCP z, B: along TCP x'),
        DeclareLaunchArgument('tools', default_value='true', description='gripper attachments, pen and duster from cad/'),
        DeclareLaunchArgument('camera_side', default_value='1', description='1 or -1: which hand screw hole'),
        DeclareLaunchArgument('pen_length', default_value='0.150', description='pen length [m] (pen_case A/B)'),
        DeclareLaunchArgument('rviz', default_value='true'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[robot_description]),
        Node(package='controller_manager', executable='ros2_control_node',
             parameters=[robot_description, os.path.join(SIM, 'controllers.yaml')], output='screen'),
        spawn_jsb,
        RegisterEventHandler(OnProcessExit(target_action=spawn_jsb, on_exit=[spawn_arm])),
        RegisterEventHandler(OnProcessExit(target_action=spawn_arm, on_exit=[LogInfo(msg='SIM READY')])),
        Node(executable=os.path.join(SIM, 'fake_camera.py'), name='fake_d435', output='screen'),
        Node(package='rviz2', executable='rviz2', arguments=['-d', os.path.join(SIM, 'sim.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
