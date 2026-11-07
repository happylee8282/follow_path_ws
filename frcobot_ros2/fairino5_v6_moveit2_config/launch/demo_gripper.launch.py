"""FR5 + bonding-cell dispenser for read-only, real, or mock hardware on domain 119.

With load_case:=true (default) the fr5_case obstacle is added to the Planning Scene as
soon as move_group is up, so a restarted launch never plans without it.
"""
import math
import signal
from pathlib import Path
import xml.etree.ElementTree as ET

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, LogInfo, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit, OnProcessIO, OnProcessStart
from launch.events.process import ShutdownProcess, SignalProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def rebase_description(config, yaw_rad):
    """Rotate the coordinate axes, preserving the arm's pose in world.

    world -> base_link is +yaw; base_link -> fr5_base_native is -yaw.
    The old base geometry and joint origins stay in fr5_base_native.
    """
    model = ET.fromstring(config.robot_description["robot_description"])
    native = "fr5_base_native"
    base = model.find("link[@name='base_link']")
    if base is None or model.find(f"link[@name='{native}']") is not None:
        raise ValueError("Expected the original FR5 base_link before rebasing")
    base.set("name", native)
    for parent in model.findall("joint/parent[@link='base_link']"):
        parent.set("link", native)
    ET.SubElement(model, "link", name="base_link")
    joint = ET.SubElement(model, "joint", name="base_coordinates", type="fixed")
    ET.SubElement(joint, "parent", link="base_link")
    ET.SubElement(joint, "child", link=native)
    ET.SubElement(joint, "origin", xyz="0 0 0", rpy=f"0 0 {-yaw_rad:.17g}")
    config.robot_description["robot_description"] = ET.tostring(model, encoding="unicode")
    semantic = ET.fromstring(config.robot_description_semantic["robot_description_semantic"])
    # The chain still starts at base_link; collision exclusions follow the mesh.
    for pair in semantic.findall("disable_collisions"):
        for key in ("link1", "link2"):
            if pair.get(key) == "base_link":
                pair.set(key, native)
    config.robot_description_semantic["robot_description_semantic"] = ET.tostring(
        semantic, encoding="unicode")


def launch_nodes(context):
    mode = LaunchConfiguration("mode").perform(context)
    yaw_deg = float(LaunchConfiguration("base_yaw_deg").perform(context))
    if not math.isfinite(yaw_deg):
        raise ValueError("base_yaw_deg must be finite")
    yaw_rad = math.radians(yaw_deg)
    config = (
        MoveItConfigsBuilder("fairino5_v6_robot", package_name="fairino5_v6_moveit2_config")
        .robot_description(
            file_path="config/fairino5_v6_with_dispenser.urdf.xacro",
            mappings={
                "use_mock_hardware": "true" if mode == "mock" else "false",
                "read_only": "false" if mode == "real" else "true",
                "fallback_to_initial_positions": "true" if mode == "read_only" else "false",
                "controller_ip": LaunchConfiguration("controller_ip").perform(context),
                "initial_positions_file": LaunchConfiguration(
                    "initial_positions_file"
                ).perform(context),
            },
        )
        .robot_description_semantic(file_path="config/fairino5_v6_with_dispenser.srdf")
        .planning_pipelines(pipelines=["ompl"])
        .to_moveit_configs()
    )
    rebase_description(config, yaw_rad)
    real = mode == "real"
    case_enabled = LaunchConfiguration("load_case", default="true").perform(context).lower() == "true"
    nodes = [
        Node(package="tf2_ros", executable="static_transform_publisher",
             name="world_to_fr5_base",
             arguments=["--x", "0", "--y", "0", "--z", "0",
                        "--roll", "0", "--pitch", "0", "--yaw", str(yaw_rad),
                        "--frame-id", "world", "--child-frame-id", "base_link"],
             output="screen"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[config.robot_description], output="screen"),
        Node(package="rviz2", executable="rviz2", name="rviz2",
             arguments=["-d", str(config.package_path / "config/dispenser_world.rviz")],
             parameters=[config.robot_description, config.robot_description_semantic,
                         config.robot_description_kinematics, config.planning_pipelines,
                         config.joint_limits],
             condition=IfCondition(LaunchConfiguration("use_rviz")), output="screen"),
    ]
    if real:
        # SDK 2.3.7/2.3.8 cannot safely keep the command server and ros2_control RPC
        # sessions open at the same time. Monitor only while control is stopped.
        auto_recovery = LaunchConfiguration("estop_auto_recovery").perform(context) == "true"
        operator = Node(package="fairino5_v6_moveit2_config",
                        executable="fr5_recovery_operator.py", output="screen", emulate_tty=True,
                        parameters=[{"auto_recover_estop": auto_recovery}])
        session_active = [False]
        command_server_ref = [None]
        pending_restart = [False]
        pending_monitor_retry = [False]

        def new_case_loader():
            return Node(package="fairino5_v6_moveit2_config", executable="case_obstacle.py",
                        name="case_obstacle", output="screen",
                        parameters=[str(Path(config.package_path) / "config/case_obstacle.yaml"),
                                    {"operation": "add", "service_timeout_sec": 60.0}])

        def new_session():
            session_active[0] = True
            control = Node(package="controller_manager", executable="ros2_control_node",
                           parameters=[config.robot_description,
                                       str(config.package_path / "config/ros2_controllers.yaml")],
                           output="screen")
            move_group = Node(package="moveit_ros_move_group", executable="move_group",
                              parameters=[config.to_dict(), {
                                  "allow_trajectory_execution": True,
                                  "publish_robot_description_semantic": True,
                              }], output="screen")
            spawners = []
            session_ready = [False]
            control_alive = [True]
            control_output = [b""]

            def on_control_output(event):
                # The driver logs "E-stop=1" before it stops ros2_control. Tell the operator,
                # whose monitor feedback starts too late to see a quick release.
                control_output[0] = (control_output[0] + event.text)[-512:]
                if b"E-stop=1" not in control_output[0]:
                    return []
                control_output[0] = b""
                return [EmitEvent(event=SignalProcess(
                    signal_number=signal.SIGUSR1,
                    process_matcher=lambda process: process is operator))]

            def spawn_controllers(_event, _context):
                spawners[:] = [
                    Node(package="controller_manager", executable="spawner",
                         arguments=[name, "--controller-manager-timeout", "30"], output="screen")
                    for name in ("joint_state_broadcaster", "fairino5_controller")
                ]

                def controller_started(event, _context):
                    if event.returncode == 0:
                        session_ready[0] = True
                    return []

                return [RegisterEventHandler(OnProcessExit(
                    target_action=spawners[1], on_exit=controller_started)), *spawners]

            def activation_timeout(_context):
                # control_alive belongs to this session; a later session may be running.
                if not control_alive[0] or session_ready[0] or _context.is_shutdown:
                    return []
                return [LogInfo(msg="FR5 control activation timed out; stopping this attempt. "
                                    "Check controller status, then press Enter to retry."),
                        # SIGINT first (then SIGTERM, SIGKILL) so the driver can end its
                        # servo session before the recovery monitor connects.
                        EmitEvent(event=ShutdownProcess(
                            process_matcher=lambda process: process is control))]

            def stop_session(_event, _context):
                control_alive[0] = False
                session_active[0] = False
                old = tuple(spawners)
                spawners.clear()
                if _context.is_shutdown:
                    return []
                how = ("After an E-stop, recovery starts automatically once it is released; "
                       "otherwise press Enter" if auto_recovery else
                       "Release E-stop, then press Enter")
                actions = [LogInfo(msg=f"FR5 control stopped. {how} for one recovery attempt. "
                                       "Previous trajectory is cancelled."),
                           EmitEvent(event=SignalProcess(
                               signal_number=signal.SIGKILL,
                               process_matcher=lambda process: process is move_group))]
                if old:
                    actions.append(EmitEvent(event=SignalProcess(
                        signal_number=signal.SIGINT,
                        process_matcher=lambda process: process in old)))
                actions.extend(start_monitor())
                return actions

            actions = [
                RegisterEventHandler(OnProcessStart(
                    target_action=control, on_start=spawn_controllers)),
                RegisterEventHandler(OnProcessExit(
                    target_action=control, on_exit=stop_session)),
                RegisterEventHandler(OnProcessIO(
                    target_action=control, on_stdout=on_control_output,
                    on_stderr=on_control_output)),
                TimerAction(period=20.0, actions=[OpaqueFunction(function=activation_timeout)]),
            ]
            if case_enabled:
                case_loaders = []

                def load_case_on_start(_event, _context):
                    case_loaders[:] = [new_case_loader()]
                    return list(case_loaders)

                def stop_case_loader(_event, _context):
                    old = tuple(case_loaders)
                    case_loaders.clear()
                    if _context.is_shutdown or not old:
                        return []
                    return [EmitEvent(event=SignalProcess(
                        signal_number=signal.SIGINT,
                        process_matcher=lambda process: process in old))]

                actions.extend([
                    RegisterEventHandler(OnProcessStart(
                        target_action=move_group, on_start=load_case_on_start)),
                    RegisterEventHandler(OnProcessExit(
                        target_action=move_group, on_exit=stop_case_loader)),
                ])
            actions.extend([control, move_group])
            return actions

        def start_monitor():
            command_server = Node(
                package="fairino_hardware_v3_9_7", executable="ros2_cmd_server",
                parameters=[{"controller_ip": LaunchConfiguration("controller_ip"),
                             "read_only": False, "recovery_only": True}], output="screen")
            command_server_ref[0] = command_server

            def monitor_exited(_event, _context):
                command_server_ref[0] = None
                # Clear both requests; a stale retry flag would drop later retries.
                restart, retry = pending_restart[0], pending_monitor_retry[0]
                pending_restart[0] = pending_monitor_retry[0] = False
                if _context.is_shutdown:
                    return []
                if restart:
                    return new_session()
                if retry:
                    return start_monitor()
                return []

            return [RegisterEventHandler(OnProcessExit(
                target_action=command_server, on_exit=monitor_exited)), command_server]

        output_buffer = [b""]

        def on_operator_output(event):
            output_buffer[0] = (output_buffer[0] + event.text)[-512:]
            retry_monitor = b"FR5_RECOVERY_MONITOR_RETRY" in output_buffer[0]
            ready = b"FR5_RECOVERY_READY" in output_buffer[0]
            if not retry_monitor and not ready:
                return []
            output_buffer[0] = b""
            if session_active[0]:
                return [LogInfo(msg="FR5 control is already running; recovery request ignored.")]
            command_server = command_server_ref[0]
            if retry_monitor:
                if command_server is None:
                    return start_monitor()
                if pending_monitor_retry[0] or pending_restart[0]:
                    return []
                pending_monitor_retry[0] = True
                return [LogInfo(msg="Restarting the recovery monitor; press Enter again "
                                    "after controller feedback returns."),
                        EmitEvent(event=SignalProcess(
                            signal_number=signal.SIGINT,
                            process_matcher=lambda process: process is command_server))]
            if command_server is None or pending_restart[0]:
                return [LogInfo(msg="FR5 recovery monitor is unavailable or stopping.")]
            pending_restart[0] = True
            return [LogInfo(msg="Controller ready. Closing the recovery SDK session "
                                "before starting ros2_control and MoveIt."),
                    EmitEvent(event=SignalProcess(
                        signal_number=signal.SIGINT,
                        process_matcher=lambda process: process is command_server))]

        nodes.extend([
            RegisterEventHandler(OnProcessIO(
                target_action=operator, on_stdout=on_operator_output)),
            operator,
        ])
        nodes.extend(new_session())
    else:
        control = Node(package="controller_manager", executable="ros2_control_node",
                       parameters=[config.robot_description,
                                   str(config.package_path / "config/ros2_controllers.yaml")],
                       output="screen")
        move_group = Node(package="moveit_ros_move_group", executable="move_group",
                          parameters=[config.to_dict(), {
                              "allow_trajectory_execution": mode == "mock",
                              "publish_robot_description_semantic": True,
                          }], output="screen")
        nodes.extend([control, move_group])
        nodes.append(Node(package="controller_manager", executable="spawner",
                          arguments=["joint_state_broadcaster", "--controller-manager-timeout", "30"],
                          output="screen"))
        if mode == "mock":
            nodes.append(Node(package="controller_manager", executable="spawner",
                              arguments=["fairino5_controller", "--controller-manager-timeout", "30"],
                              output="screen"))
    if case_enabled and not real:
        # Same node as case_obstacle.launch.py; it waits for move_group's
        # /apply_planning_scene, adds the case and verifies it, then exits.
        def new_case_loader():
            return Node(package="fairino5_v6_moveit2_config", executable="case_obstacle.py",
                        name="case_obstacle", output="screen",
                        parameters=[str(Path(config.package_path) / "config/case_obstacle.yaml"),
                                    {"operation": "add", "service_timeout_sec": 60.0}])

        nodes.append(new_case_loader())
    return nodes


def generate_launch_description():
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", "119"),
        DeclareLaunchArgument(
            "mode", default_value="read_only", choices=["read_only", "real", "mock"],
            description=("read_only: real joint feedback with initial-pose fallback; "
                         "real: activate the real trajectory controller; "
                         "mock: no robot connection, simulated controller from initial_positions_file"),
        ),
        DeclareLaunchArgument("controller_ip", default_value="192.168.58.2"),
        DeclareLaunchArgument("use_rviz", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument(
            "estop_auto_recovery", default_value="true", choices=["true", "false"],
            description=("real: after an E-stop stops ros2_control, reset errors, enable and "
                         "restart control once automatically when the button is released "
                         "(false: press Enter or call /fr5/recovery/trigger)")),
        DeclareLaunchArgument(
            "base_yaw_deg", default_value="0.0",
            description=("0: native FR5 base axes (base_link +X=back, +Y=right). "
                         "Positive values rotate base_link CCW from those axes."),
        ),
        DeclareLaunchArgument(
            "initial_positions_file",
            default_value="initial_positions_dispenser.yaml",
            description=("Joint state used automatically when read_only cannot connect; "
                         "real feedback is authoritative when connected"),
        ),
        DeclareLaunchArgument(
            "load_case", default_value="true", choices=["true", "false"],
            description="true: add the fr5_case obstacle to the Planning Scene once move_group is up"),
        OpaqueFunction(function=launch_nodes),
    ])
