from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", "119"),
        DeclareLaunchArgument(
            "config",
            default_value="",
            description="Optional path to a TF YAML; defaults to config/tf_config.yaml",
        ),
        Node(
            package="fairino5_v6_moveit2_config",
            executable="tf_connect.py",
            name="tf_connect",
            arguments=["--config", LaunchConfiguration("config")],
            output="screen",
        ),
    ])
