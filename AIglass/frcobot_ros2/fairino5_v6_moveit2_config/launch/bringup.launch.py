import signal

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, LogInfo, OpaqueFunction,
                            RegisterEventHandler)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit, OnProcessStart
from launch.events.process import SignalProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def launch_nodes(context):
    mode = LaunchConfiguration("mode").perform(context)
    real = mode == "real"
    config = (
        MoveItConfigsBuilder("fairino5_v6_robot", package_name="fairino5_v6_moveit2_config")
        .robot_description(file_path="config/fairino5_v6_robot.urdf.xacro", mappings={
            "use_mock_hardware": "true" if mode == "mock" else "false",
            "read_only": "false" if mode == "real" else "true",
            "controller_ip": LaunchConfiguration("controller_ip").perform(context),
        })
        .planning_pipelines(pipelines=["ompl"])
        .to_moveit_configs()
    )
    control = Node(package="controller_manager", executable="ros2_control_node",
                   parameters=[config.robot_description,
                               str(config.package_path / "config/ros2_controllers.yaml")],
                   respawn=real, respawn_delay=10.0, output="screen")
    move_group = Node(package="moveit_ros_move_group", executable="move_group",
                      parameters=[config.to_dict(), {
                          "allow_trajectory_execution": mode != "read_only",
                          "publish_robot_description_semantic": True,
                      }], respawn=real, respawn_delay=10.0, output="screen")
    nodes = [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[config.robot_description], output="screen"),
        control,
        move_group,
        Node(package="rviz2", executable="rviz2", name="rviz2",
             arguments=["-d", str(config.package_path / "config/moveit.rviz")],
             parameters=[config.robot_description, config.robot_description_semantic,
                         config.robot_description_kinematics, config.planning_pipelines,
                         config.joint_limits],
             condition=IfCondition(LaunchConfiguration("use_rviz")), output="screen"),
    ]
    if real:
        spawners = []

        def spawn_controllers(_event, _context):
            spawners[:] = [
                Node(package="controller_manager", executable="spawner",
                     arguments=[name, "--controller-manager-timeout", "30"],
                     output="screen")
                for name in ("joint_state_broadcaster", "fairino5_controller")
            ]
            return list(spawners)

        def stop_old_spawners(_event, _context):
            old = tuple(spawners)
            spawners.clear()
            if _context.is_shutdown:
                return []
            actions = [LogInfo(msg="FR5 control stopped. Previous trajectory will not resume; "
                                   "waiting for safety reset before a fresh SDK session.")]
            actions.append(EmitEvent(event=SignalProcess(
                signal_number=signal.SIGKILL,
                process_matcher=lambda process: process is move_group)))
            if old:
                actions.append(EmitEvent(event=SignalProcess(
                    signal_number=signal.SIGINT,
                    process_matcher=lambda process: process in old)))
            return actions

        nodes.insert(0, RegisterEventHandler(OnProcessStart(
            target_action=control, on_start=spawn_controllers)))
        nodes.insert(1, RegisterEventHandler(OnProcessExit(
            target_action=control, on_exit=stop_old_spawners)))
    else:
        nodes.append(Node(package="controller_manager", executable="spawner",
                          arguments=["joint_state_broadcaster", "--controller-manager-timeout", "30"],
                          output="screen"))
        if mode == "mock":
            nodes.append(Node(package="controller_manager", executable="spawner",
                              arguments=["fairino5_controller", "--controller-manager-timeout", "30"],
                              output="screen"))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="mock",
                              choices=["mock", "read_only", "real"]),
        DeclareLaunchArgument("controller_ip", default_value="192.168.58.2"),
        DeclareLaunchArgument("use_rviz", default_value="true", choices=["true", "false"]),
        OpaqueFunction(function=launch_nodes),
    ])
