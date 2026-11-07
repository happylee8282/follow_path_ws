"""Recovery policy tests without ROS transport or a robot connection."""

import importlib.util
import json
import queue
import time
from pathlib import Path
from types import SimpleNamespace

from std_msgs.msg import Bool
from std_srvs.srv import Trigger


SCRIPT = Path(__file__).parents[1] / "scripts" / "fr5_recovery_operator.py"
SPEC = importlib.util.spec_from_file_location("fr5_recovery_operator", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Logger:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(message)

    def error(self, message):
        self.messages.append(message)


class Publisher:
    def __init__(self):
        self.values = []

    def publish(self, message):
        self.values.append(message.data)


class Client:
    def __init__(self):
        self.commands = []

    def service_is_ready(self):
        return True

    def call_async(self, request):
        self.commands.append(request.cmd_str)
        return SimpleNamespace(done=lambda: True,
                               result=lambda: SimpleNamespace(cmd_res="0"))


def make_operator(*, estop=0, enabled=False, fault=(0, 0), mode=0, enabled_publishers=(),
                  safety_clear=None):
    node = MODULE.RecoveryOperator.__new__(MODULE.RecoveryOperator)
    node.feedback = SimpleNamespace(emg=estop, alarm_reboot_robot=0,
                                    main_error_code=fault[0], sub_error_code=fault[1],
                                    robot_mode=mode)
    node.feedback_at = time.monotonic()
    node.enabled = enabled
    node.enabled_at = time.monotonic()
    # None: the recovery server does not publish /fr5/safety_stop_clear.
    node.safety_clear = bool(safety_clear)
    node.safety_clear_at = 0.0 if safety_clear is None else time.monotonic()
    node.phase = "idle"
    node.future = None
    node.deadline = 0.0
    node.last_result = "none"
    node.last_message = ""
    node.tty_requests = queue.Queue()
    node.request_pub = Publisher()
    node.ready_pub = Publisher()
    node.status_pub = Publisher()
    node.client = Client()
    logger = Logger()
    node.get_logger = lambda: logger
    node.get_publishers_info_by_topic = lambda _topic: [
        SimpleNamespace(node_name=name) for name in enabled_publishers]
    return node


def refresh(node):
    node.feedback_at = time.monotonic()
    node.enabled_at = time.monotonic()


def trigger(node):
    return node.on_trigger(Trigger.Request(), Trigger.Response())


def last_status(node):
    return json.loads(node.status_pub.values[-1])


def test_enter_while_estop_pressed_never_calls_sdk(capsys):
    node = make_operator(estop=1)
    node.on_request(Bool(data=True))
    node.tick()
    assert node.phase == "idle"
    assert node.client.commands == []
    assert MODULE.READY_MARKER not in capsys.readouterr().out


def test_nonresettable_fault_never_calls_sdk(capsys):
    node = make_operator(fault=(6, 2))
    node.on_request(Bool(data=True))
    node.tick()
    assert node.phase == "idle"
    assert node.client.commands == []
    assert MODULE.READY_MARKER not in capsys.readouterr().out


def test_stale_feedback_requests_monitor_retry(capsys):
    node = make_operator()
    node.feedback_at = 0.0
    node.on_request(Bool(data=True))
    assert MODULE.MONITOR_RETRY_MARKER in capsys.readouterr().out
    assert node.client.commands == []


def finish_recovery(node):
    node.tick()  # ResetAllError
    node.tick()  # RPC response, then wait for new feedback
    assert node.client.commands == ["ResetAllError()"]
    node.feedback.main_error_code = node.feedback.sub_error_code = 0
    refresh(node)
    node.tick()  # New fault-free feedback
    node.tick()  # Mode(0)
    node.tick()  # RPC response
    node.feedback.robot_mode = 0
    refresh(node)
    node.tick()
    node.tick()  # RobotEnable(1)
    node.tick()  # RPC response
    node.enabled = True
    refresh(node)
    node.tick()
    node.tick()  # Ready marker


def test_enter_completes_one_ordered_recovery_then_starts_new_session(capsys):
    node = make_operator(fault=(1, 1), mode=1)
    node.on_request(Bool(data=True))
    finish_recovery(node)
    assert node.client.commands == ["ResetAllError()", "Mode(0)", "RobotEnable(1)"]
    assert node.phase == "idle"
    assert MODULE.READY_MARKER in capsys.readouterr().out


def test_failed_attempt_waits_for_another_enter(capsys):
    node = make_operator(fault=(1, 1))
    node.client.call_async = lambda request: (
        node.client.commands.append(request.cmd_str) or
        SimpleNamespace(done=lambda: True,
                        result=lambda: SimpleNamespace(cmd_res="14")))
    node.on_request(Bool(data=True))
    node.tick()
    node.tick()
    node.tick()
    assert node.client.commands == ["ResetAllError()"]
    assert node.phase == "idle"
    node.on_request(Bool(data=True))
    node.tick()
    assert node.client.commands == ["ResetAllError()", "ResetAllError()"]
    assert MODULE.READY_MARKER not in capsys.readouterr().out


def test_condition_that_returns_ends_the_attempt_instead_of_repeating(capsys):
    node = make_operator(fault=(1, 1))
    node.on_request(Bool(data=True))
    node.tick()  # ResetAllError
    node.tick()  # RPC response
    node.feedback.main_error_code = node.feedback.sub_error_code = 0
    refresh(node)
    node.tick()  # New fault-free feedback
    node.tick()  # RobotEnable(1)
    node.tick()  # RPC response
    node.enabled = True
    refresh(node)
    node.tick()
    node.feedback.main_error_code, node.feedback.sub_error_code = 1, 1  # The fault returns.
    node.tick()
    assert node.client.commands == ["ResetAllError()", "RobotEnable(1)"]
    assert node.phase == "idle"
    assert last_status(node)["last_result"] == "failed"
    assert MODULE.READY_MARKER not in capsys.readouterr().out


def test_active_safety_stop_input_fails_the_attempt_instead_of_ready(capsys):
    node = make_operator(enabled=True, safety_clear=False)
    node.on_request(Bool(data=True))
    node.tick()
    status = last_status(node)
    assert node.client.commands == []
    assert status["last_result"] == "failed" and "SI0/SI1" in status["message"]
    assert not status["ready"] and node.ready_pub.values[-1] is False
    assert MODULE.READY_MARKER not in capsys.readouterr().out
    node.on_safety_stop_clear(Bool(data=True))
    node.on_request(Bool(data=True))
    node.tick()
    assert MODULE.READY_MARKER in capsys.readouterr().out


def test_tty_is_read_only_while_the_launch_is_in_the_foreground(monkeypatch):
    node = make_operator()
    process_groups = iter([200, 100, 100, 100])  # Background once, then foreground.
    seen = []
    reads = iter([OSError(5, "EIO"), "\n", ""])

    def tcgetpgrp(_fd):
        seen.append(next(process_groups))
        return seen[-1]

    class Tty:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def fileno(self):
            return 7

        def readline(self):
            assert seen and seen[-1] == 100, "read while the launch was in the background"
            item = next(reads)
            if isinstance(item, OSError):
                raise item
            return item

    monkeypatch.setattr(MODULE, "open", lambda *_args, **_kwargs: Tty(), raising=False)
    monkeypatch.setattr(MODULE.os, "getpgrp", lambda: 100)
    monkeypatch.setattr(MODULE.os, "tcgetpgrp", tcgetpgrp)
    monkeypatch.setattr(MODULE.time, "sleep", lambda _seconds: None)
    node.read_tty()
    assert seen == [200, 100, 100, 100]
    assert node.tty_requests.qsize() == 1


def test_trigger_while_estop_pressed_is_rejected_without_sdk(capsys):
    node = make_operator(estop=1)
    response = trigger(node)
    node.tick()
    assert not response.success
    assert "E-stop=1" in response.message
    assert node.client.commands == []
    assert last_status(node)["last_result"] == "rejected"
    assert last_status(node)["estop"] == 1
    assert MODULE.READY_MARKER not in capsys.readouterr().out


def test_trigger_runs_the_same_ordered_recovery(capsys):
    node = make_operator(fault=(1, 1), mode=1)
    response = trigger(node)
    assert response.success
    assert node.phase == "check"
    finish_recovery(node)
    assert node.client.commands == ["ResetAllError()", "Mode(0)", "RobotEnable(1)"]
    status = last_status(node)
    assert status["last_result"] == "ready"
    assert status["ready"] and not status["busy"]
    assert MODULE.READY_MARKER in capsys.readouterr().out


def test_trigger_during_an_attempt_is_rejected():
    node = make_operator(fault=(1, 1))
    node.on_request(Bool(data=True))
    response = trigger(node)
    assert not response.success
    assert "already running" in response.message
    node.tick()
    assert node.client.commands == ["ResetAllError()"]


def test_trigger_while_control_runs_is_rejected_without_monitor_retry(capsys):
    node = make_operator(enabled=True, enabled_publishers=(MODULE.HARDWARE_STATUS_NODE,))
    node.feedback_at = 0.0  # The recovery server is closed while control runs.
    response = trigger(node)
    node.tick()
    assert not response.success
    assert response.message == "FR5 control is already running"
    assert node.phase == "idle"
    assert node.client.commands == []
    assert last_status(node)["control_running"]
    assert MODULE.MONITOR_RETRY_MARKER not in capsys.readouterr().out


def test_status_reports_controller_fields_and_hides_stale_values():
    node = make_operator(estop=1, fault=(6, 2), mode=1)
    node.tick()
    status = last_status(node)
    assert status["feedback_fresh"] and not status["control_running"]
    assert (status["estop"], status["enabled"], status["robot_mode"]) == (1, False, 1)
    assert (status["main_error_code"], status["sub_error_code"]) == (6, 2)
    node.feedback_at = node.enabled_at = 0.0
    node.tick()
    status = last_status(node)
    assert not status["feedback_fresh"] and not status["ready"]
    assert status["estop"] is None and status["enabled"] is None


def test_reconnect_packet_is_not_fresh_feedback():
    node = make_operator()
    node.feedback_at = 0.0
    node.on_feedback(SimpleNamespace(reconnect_flag=1, emg=0, alarm_reboot_robot=0,
                                     main_error_code=0, sub_error_code=0, robot_mode=0))
    assert not node.feedback_fresh()
