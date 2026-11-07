"""Display the complete bonding-cell URDF without connecting to the robot."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    package_dir = Path(get_package_share_directory("fairino5_v6_moveit2_config"))
    urdf_path = package_dir / "urdf" / "fr5_bonding_cell.urdf"
    robot_description = urdf_path.read_text(encoding="utf-8")
    rviz_config = str(package_dir / "config" / "bonding_cell.rviz")

    return LaunchDescription([
        DeclareLaunchArgument(
            "domain_id",
            default_value="118",
            description="Separate ROS domain so this model cannot mix with the live robot TF",
        ),
        DeclareLaunchArgument(
            "use_rviz", default_value="true", choices=["true", "false"]
        ),
        DeclareLaunchArgument(
            "use_joint_gui", default_value="true", choices=["true", "false"]
        ),
        SetEnvironmentVariable("ROS_DOMAIN_ID", LaunchConfiguration("domain_id")),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="bonding_cell_state_publisher",
            parameters=[{"robot_description": robot_description}],
            output="screen",
        ),
        Node(
            package="joint_state_publisher_gui",
            executable="joint_state_publisher_gui",
            name="bonding_cell_joint_gui",
            arguments=[str(urdf_path)],
            condition=IfCondition(LaunchConfiguration("use_joint_gui")),
            output="screen",
        ),
        Node(
            package="joint_state_publisher",
            executable="joint_state_publisher",
            name="bonding_cell_joint_publisher",
            arguments=[str(urdf_path)],
            condition=UnlessCondition(LaunchConfiguration("use_joint_gui")),
            output="screen",
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="bonding_cell_rviz",
            arguments=["-d", rviz_config],
            condition=IfCondition(LaunchConfiguration("use_rviz")),
            output="screen",
        ),
    ])
