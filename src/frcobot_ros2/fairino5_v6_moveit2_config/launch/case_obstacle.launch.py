"""Apply or remove the case from MoveIt's Planning Scene; sends no robot motion."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = Path(get_package_share_directory("fairino5_v6_moveit2_config")) / "config/case_obstacle.yaml"
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", "119"),
        DeclareLaunchArgument("params_file", default_value=str(config)),
        DeclareLaunchArgument("operation", default_value="add", choices=["add", "remove"]),
        Node(
            package="fairino5_v6_moveit2_config",
            executable="case_obstacle.py",
            name="case_obstacle",
            output="screen",
            parameters=[LaunchConfiguration("params_file"), {"operation": LaunchConfiguration("operation")}],
        ),
    ])
