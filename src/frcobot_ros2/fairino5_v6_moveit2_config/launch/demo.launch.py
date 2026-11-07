from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    share = Path(get_package_share_directory("fairino5_v6_moveit2_config"))
    return LaunchDescription([
        DeclareLaunchArgument("use_rviz", default_value="true", choices=["true", "false"]),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(share / "launch/bringup.launch.py")),
            launch_arguments={"mode": "mock", "use_rviz": LaunchConfiguration("use_rviz")}.items(),
        ),
    ])
