import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_config = os.path.join(get_package_share_directory('fairino_dispense'), 'config', 'dispense.yaml')

    return LaunchDescription([
        # 시험 등으로 다른 설정을 쓸 때: params_file:=/path/to/other.yaml
        DeclareLaunchArgument('params_file', default_value=default_config,
                              description='dispense_node 파라미터 YAML'),
        Node(
            package='fairino_dispense',
            executable='dispense_node',
            name='dispense_node',
            parameters=[LaunchConfiguration('params_file')],
            output='screen',
            # 노드가 죽으면 다시 띄운다. 새로 뜨면서 OFF부터 보낸다.
            respawn=True,
            respawn_delay=2.0,
        ),
    ])
