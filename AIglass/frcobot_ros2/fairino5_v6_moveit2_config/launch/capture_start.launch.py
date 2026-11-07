"""Capture the current dispenser TCP while demo_gripper is running."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", "119"),
        DeclareLaunchArgument(
            "output_file", default_value=str(Path.cwd() / "captures" / "start_pose.yaml"),
            description="Latest pose YAML; dated copies are kept in the sibling history directory"),
        DeclareLaunchArgument("timeout_sec", default_value="10.0",
                              description="Maximum wall-clock time to wait for fresh TF"),
        DeclareLaunchArgument("max_age_sec", default_value="0.5",
                              description="Maximum permitted TF age in ROS time"),
        DeclareLaunchArgument("use_sim_time", default_value="false", choices=["true", "false"]),
        Node(
            package="fairino5_v6_moveit2_config", executable="capture_start.py",
            output="screen",
            parameters=[{
                "output_file": ParameterValue(LaunchConfiguration("output_file"), value_type=str),
                "timeout_sec": ParameterValue(LaunchConfiguration("timeout_sec"), value_type=float),
                "max_age_sec": ParameterValue(LaunchConfiguration("max_age_sec"), value_type=float),
                "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
            }]),
    ])
