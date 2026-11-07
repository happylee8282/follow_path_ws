"""Check that real-mode launch waits for the operator after a stopped session."""

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("ROS_LOG_DIR", "/tmp/fr5_recovery_launch_test")

from launch import LaunchContext
from launch.events.process import ProcessExited, ProcessStarted, ProcessStdout


LAUNCH_FILE = Path(__file__).parents[1] / "launch" / "demo_gripper.launch.py"
SPEC = importlib.util.spec_from_file_location("demo_gripper", LAUNCH_FILE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def process_args(action):
    return dict(action=action, name="test", cmd=[], cwd=None, env={}, pid=1)


def real_mode_actions(context):
    context.launch_configurations.update({
        "mode": "real", "base_yaw_deg": "0.0", "controller_ip": "192.168.58.2",
        "initial_positions_file": "initial_positions_dispenser.yaml",
        "load_case": "false", "use_rviz": "false",
    })
    return MODULE.launch_nodes(context)


def handle(actions, event, context):
    handler = next(action.event_handler for action in actions
                   if type(action).__name__ == "RegisterEventHandler"
                   and action.event_handler.matches(event))
    return handler.handle(event, context)


def node_count(actions):
    return sum(type(action).__name__ == "Node" for action in actions)


def test_real_mode_restarts_only_after_operator_ready_marker():
    context = LaunchContext()
    context.launch_configurations.update({
        "mode": "real", "base_yaw_deg": "0.0", "controller_ip": "192.168.58.2",
        "initial_positions_file": "initial_positions_dispenser.yaml",
        "load_case": "true", "use_rviz": "false",
    })
    actions = MODULE.launch_nodes(context)
    operator = actions[4]
    control = actions[-2]
    stdout_handler = actions[3].event_handler
    exit_event = ProcessExited(returncode=1, **process_args(control))
    exit_handler = next(action.event_handler for action in actions
                        if type(action).__name__ == "RegisterEventHandler"
                        and action.event_handler.matches(exit_event))

    # An Enter marker during normal operation must not create another session.
    active = stdout_handler.handle(ProcessStdout(
        text=b"FR5_RECOVERY_READY\n", **process_args(operator)), context)
    assert not any(type(action).__name__ == "Node" for action in active)

    # Once control stops, only the recovery monitor starts. The operator
    # marker closes that SDK session; its exit then creates fresh control.
    stopped = exit_handler.handle(exit_event, context)
    monitor = next(action for action in stopped if type(action).__name__ == "Node")
    assert sum(type(action).__name__ == "Node" for action in stopped) == 1
    retrying = stdout_handler.handle(ProcessStdout(
        text=b"FR5_RECOVERY_MONITOR_RETRY\n", **process_args(operator)), context)
    assert not any(type(action).__name__ == "Node" for action in retrying)
    monitor_exit = ProcessExited(returncode=0, **process_args(monitor))
    monitor_handler = next(action.event_handler for action in stopped
                           if type(action).__name__ == "RegisterEventHandler"
                           and action.event_handler.matches(monitor_exit))
    restarted_monitor = monitor_handler.handle(monitor_exit, context)
    monitor = next(action for action in restarted_monitor if type(action).__name__ == "Node")

    closing = stdout_handler.handle(ProcessStdout(
        text=b"FR5_RECOVERY_READY\n", **process_args(operator)), context)
    assert not any(type(action).__name__ == "Node" for action in closing)
    monitor_exit = ProcessExited(returncode=0, **process_args(monitor))
    monitor_handler = next(action.event_handler for action in restarted_monitor
                           if type(action).__name__ == "RegisterEventHandler"
                           and action.event_handler.matches(monitor_exit))
    restarted = monitor_handler.handle(monitor_exit, context)
    assert sum(type(action).__name__ == "Node" for action in restarted) == 2
    assert sum(type(action).__name__ == "RegisterEventHandler" for action in restarted) == 4


def test_activation_watchdog_ignores_an_active_controller():
    context = LaunchContext()
    context.launch_configurations.update({
        "mode": "real", "base_yaw_deg": "0.0", "controller_ip": "192.168.58.2",
        "initial_positions_file": "initial_positions_dispenser.yaml",
        "load_case": "false", "use_rviz": "false",
    })
    actions = MODULE.launch_nodes(context)
    control = actions[-2]
    started = ProcessStarted(**process_args(control))
    start_handler = next(action.event_handler for action in actions
                         if type(action).__name__ == "RegisterEventHandler"
                         and action.event_handler.matches(started))
    spawned = start_handler.handle(started, context)
    controller = spawned[-1]
    watchdog = next(action for action in actions if type(action).__name__ == "TimerAction")
    timed_out = watchdog.actions[0].execute(context)
    assert [type(action).__name__ for action in timed_out] == ["LogInfo", "EmitEvent"]
    # SIGINT escalation lets the driver close its servo session; SIGKILL would skip it.
    assert type(timed_out[1].event).__name__ == "ShutdownProcess"
    assert timed_out[1].event.process_matcher(control)
    controller_exit = ProcessExited(returncode=0, **process_args(controller))
    ready_handler = spawned[0].event_handler
    ready_handler.handle(controller_exit, context)
    assert watchdog.actions[0].execute(context) == []


def test_old_activation_watchdog_ignores_a_later_session():
    context = LaunchContext()
    actions = real_mode_actions(context)
    operator, stdout_handler, control = actions[4], actions[3].event_handler, actions[-2]
    old_watchdog = next(action for action in actions if type(action).__name__ == "TimerAction")
    stopped = handle(actions, ProcessExited(returncode=1, **process_args(control)), context)
    monitor = next(action for action in stopped if type(action).__name__ == "Node")
    stdout_handler.handle(ProcessStdout(
        text=b"FR5_RECOVERY_READY\n", **process_args(operator)), context)
    restarted = handle(stopped, ProcessExited(returncode=0, **process_args(monitor)), context)
    assert node_count(restarted) == 2
    # The first session's 20 s timer fires while the second session is starting.
    assert old_watchdog.actions[0].execute(context) == []
    new_watchdog = next(action for action in restarted if type(action).__name__ == "TimerAction")
    assert [type(action).__name__ for action in new_watchdog.actions[0].execute(context)] == [
        "LogInfo", "EmitEvent"]


def test_monitor_retry_still_works_after_a_restart_that_followed_a_retry():
    context = LaunchContext()
    actions = real_mode_actions(context)
    operator, stdout_handler, control = actions[4], actions[3].event_handler, actions[-2]
    stopped = handle(actions, ProcessExited(returncode=1, **process_args(control)), context)
    monitor = next(action for action in stopped if type(action).__name__ == "Node")
    # MONITOR_RETRY, then READY from a second Enter before the monitor has exited.
    for marker in (b"FR5_RECOVERY_MONITOR_RETRY\n", b"FR5_RECOVERY_READY\n"):
        stdout_handler.handle(ProcessStdout(text=marker, **process_args(operator)), context)
    restarted = handle(stopped, ProcessExited(returncode=0, **process_args(monitor)), context)
    assert node_count(restarted) == 2
    # The new session stops; its monitor must still restart on MONITOR_RETRY.
    stopped = handle(restarted, ProcessExited(returncode=1, **process_args(restarted[-2])),
                     context)
    assert node_count(stopped) == 1
    retrying = stdout_handler.handle(ProcessStdout(
        text=b"FR5_RECOVERY_MONITOR_RETRY\n", **process_args(operator)), context)
    assert [type(action).__name__ for action in retrying] == ["LogInfo", "EmitEvent"]
