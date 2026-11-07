#!/usr/bin/env python3
"""One FR5 recovery attempt per Enter, Bool or Trigger request, and one automatic
attempt after each E-stop once the button is released (auto_recover_estop)."""

import json
import os
import queue
import signal
import threading
import time

import rclpy
from rclpy.node import Node
from fairino_msgs.msg import RobotNonrtState
from fairino_msgs.srv import RemoteCmdInterface
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger


READY_MARKER = "FR5_RECOVERY_READY"
MONITOR_RETRY_MARKER = "FR5_RECOVERY_MONITOR_RETRY"
# Node that publishes /fr5/robot_enabled from inside ros2_control_node.
HARDWARE_STATUS_NODE = "fr5_hardware_status"
# demo_gripper.launch.py sends SIGUSR1 when ros2_control logs "E-stop=1"
# (its FR5 logger is not a node logger, so it never reaches /rosout).
ESTOP_SIGNAL = [False]
STALE_SECONDS = 2.0
STEP_TIMEOUT = 4.0
# The E-stop must read released this long before the automatic attempt starts.
AUTO_SETTLE_SECONDS = 1.5


class RecoveryOperator(Node):
    def __init__(self):
        super().__init__("fr5_recovery_operator")
        self.feedback = None
        self.feedback_at = 0.0
        self.enabled = False
        self.enabled_at = 0.0
        self.safety_clear = False
        self.safety_clear_at = 0.0
        self.phase = "idle"
        self.steps_done = set()
        self.future = None
        self.deadline = 0.0
        self.last_result = "none"
        self.last_message = ""
        self.tty_requests = queue.Queue()
        self.auto_recover = bool(self.declare_parameter("auto_recover_estop", True).value)
        # Set by an E-stop, cleared by the next attempt: one automatic attempt per E-stop.
        self.estop_seen = False
        self.released_since = None
        self.request_pub = self.create_publisher(Bool, "/fr5/recovery/request", 10)
        self.ready_pub = self.create_publisher(Bool, "/fr5/recovery/ready", 10)
        self.status_pub = self.create_publisher(String, "/fr5/recovery/status", 10)
        self.create_subscription(RobotNonrtState, "/nonrt_state_data", self.on_feedback, 10)
        self.create_subscription(Bool, "/fr5/robot_enabled", self.on_enabled, 10)
        self.create_subscription(Bool, "/fr5/safety_stop_clear", self.on_safety_stop_clear, 10)
        self.create_subscription(Bool, "/fr5/recovery/request", self.on_request, 10)
        self.create_service(Trigger, "/fr5/recovery/trigger", self.on_trigger)
        self.client = self.create_client(RemoteCmdInterface, "/fairino_remote_command_service")
        self.create_timer(0.1, self.tick)
        threading.Thread(target=self.read_tty, daemon=True).start()
        if self.auto_recover:
            self.get_logger().info("E-stop recovery: starts automatically once the button is released; "
                                   "otherwise press Enter in this launch terminal")
        else:
            self.get_logger().info("E-stop recovery: release the button, then press Enter in this launch terminal")

    def read_tty(self):
        try:
            with open("/dev/tty", "r", encoding="utf-8") as tty:
                while True:
                    # A read from a background job stops the whole launch process
                    # group (SIGTTIN), including ros2_control_node.
                    if os.tcgetpgrp(tty.fileno()) != os.getpgrp():
                        time.sleep(0.5)
                        continue
                    try:
                        line = tty.readline()
                    except OSError:  # EIO after the job was moved to the background
                        time.sleep(0.5)
                        continue
                    if line == "":
                        break
                    self.tty_requests.put(True)
        except OSError:
            self.get_logger().warn("No terminal; call /fr5/recovery/trigger or publish Bool true "
                                   "to /fr5/recovery/request")

    def on_feedback(self, msg):
        # The command server publishes this only after a successful state read, so a
        # lost link shows up as stale feedback.
        if msg.reconnect_flag:
            return
        self.feedback = msg
        self.feedback_at = time.monotonic()
        if msg.emg != 0:
            self.note_estop()

    def note_estop(self):
        self.released_since = None
        if self.auto_recover and not self.estop_seen:
            self.get_logger().info("E-stop seen; recovery will start automatically once it is released")
        self.estop_seen = True

    def auto_step(self):
        # The recovery monitor starts a few seconds after ros2_control stops, so a quick
        # release would be missed by /nonrt_state_data alone.
        if ESTOP_SIGNAL[0]:
            ESTOP_SIGNAL[0] = False
            self.note_estop()
        if not (self.auto_recover and self.estop_seen) or self.phase != "idle":
            return
        # Fresh /nonrt_state_data comes only from the recovery monitor, i.e. control is down.
        if not self.feedback_fresh() or self.feedback.emg != 0:
            self.released_since = None
            return
        now = time.monotonic()
        if self.released_since is None:
            self.released_since = now
        elif now - self.released_since >= AUTO_SETTLE_SECONDS:
            # Cleared even if rejected, so a lasting fault is not retried every tick.
            self.estop_seen = False
            self.get_logger().info("E-stop released; starting the automatic recovery attempt")
            self.start_attempt()

    def on_enabled(self, msg):
        self.enabled = bool(msg.data)
        self.enabled_at = time.monotonic()

    def on_safety_stop_clear(self, msg):
        self.safety_clear = bool(msg.data)
        self.safety_clear_at = time.monotonic()

    def safety_stop_active(self):
        # ServoMoveStart returns 99 while SI0/SI1 is active. Only a fresh false blocks
        # readiness, so a recovery server that does not publish this topic still works.
        return not self.safety_clear and time.monotonic() - self.safety_clear_at < STALE_SECONDS

    def feedback_fresh(self):
        return self.feedback is not None and time.monotonic() - self.feedback_at < STALE_SECONDS

    def enabled_fresh(self):
        return time.monotonic() - self.enabled_at < STALE_SECONDS

    def fresh(self):
        return self.feedback_fresh() and self.enabled_fresh()

    def control_running(self):
        # ros2_control publishes /fr5/robot_enabled; the recovery server also
        # publishes /nonrt_state_data, so only the former means control is up.
        if self.feedback_fresh() or not self.enabled_fresh():
            return False
        return any(info.node_name == HARDWARE_STATUS_NODE
                   for info in self.get_publishers_info_by_topic("/fr5/robot_enabled"))

    def safe_to_recover(self):
        return (self.fresh() and self.feedback.emg == 0
                and self.feedback.alarm_reboot_robot == 0)

    def ready(self):
        return (self.safe_to_recover() and self.enabled
                and not self.safety_stop_active()
                and self.feedback.robot_mode == 0
                and self.feedback.main_error_code == 0
                and self.feedback.sub_error_code == 0)

    def set_result(self, result, message):
        self.last_result = result
        self.last_message = message

    def fail(self, reason, result="failed"):
        self.get_logger().error(f"Recovery stopped: {reason}. Resolve it and press Enter "
                                "or call /fr5/recovery/trigger again.")
        self.set_result(result, reason)
        self.phase = "idle"
        self.future = None

    def start_attempt(self):
        """Start one recovery attempt and return (accepted, message)."""
        if self.phase != "idle":
            return False, f"a recovery attempt is already running ({self.phase})"
        if self.control_running():
            message = "FR5 control is already running"
            self.get_logger().info(f"Recovery request ignored: {message}")
            return False, message
        if not self.fresh():
            self.fail("controller feedback is missing or stale", "rejected")
            print(MONITOR_RETRY_MARKER, flush=True)
        elif self.feedback.emg != 0:
            self.fail("controller still reports E-stop=1", "rejected")
        elif self.feedback.alarm_reboot_robot != 0:
            self.fail("controller requests a reboot", "rejected")
        elif (self.feedback.main_error_code, self.feedback.sub_error_code) == (6, 2):
            self.fail("fault 6/2 is not resettable by ResetAllError", "rejected")
        else:
            self.estop_seen = False
            self.steps_done = set()
            self.phase = "check"
            self.deadline = time.monotonic() + STEP_TIMEOUT
            self.set_result("accepted", "checking reset, automatic mode and enable")
            self.get_logger().info("Recovery request received; checking reset, automatic mode and enable")
            return True, self.last_message
        return False, self.last_message

    def on_request(self, msg):
        if msg.data:
            self.start_attempt()

    def on_trigger(self, _request, response):
        # Only acceptance is returned here; follow /fr5/recovery/status for the outcome.
        response.success, response.message = self.start_attempt()
        return response

    def status(self):
        feedback = self.feedback if self.feedback_fresh() else None

        def field(name):
            return None if feedback is None else int(getattr(feedback, name))

        return {
            "phase": self.phase,
            "busy": self.phase != "idle",
            "ready": self.ready(),
            "control_running": self.control_running(),
            "feedback_fresh": self.fresh(),
            "estop": field("emg"),
            "reboot_alarm": field("alarm_reboot_robot"),
            "enabled": self.enabled if self.enabled_fresh() else None,
            "robot_mode": field("robot_mode"),
            "main_error_code": field("main_error_code"),
            "sub_error_code": field("sub_error_code"),
            "last_result": self.last_result,
            "message": self.last_message,
            "auto_recovery": self.auto_recover,
            "auto_pending": self.auto_recover and self.estop_seen,
        }

    def call(self, command, result_phase):
        # Each command is sent at most once per operator request.
        if result_phase in self.steps_done:
            self.fail(f"{command} was already sent in this attempt and the condition returned")
            return
        self.steps_done.add(result_phase)
        if not self.client.service_is_ready():
            self.fail("FAIRINO command service is unavailable")
            print(MONITOR_RETRY_MARKER, flush=True)
            return
        request = RemoteCmdInterface.Request()
        request.cmd_str = command
        self.future = self.client.call_async(request)
        self.phase = "calling_" + result_phase
        self.deadline = time.monotonic() + STEP_TIMEOUT
        self.get_logger().info(f"Requested {command}")

    def tick(self):
        while not self.tty_requests.empty():
            self.tty_requests.get_nowait()
            self.request_pub.publish(Bool(data=True))
        self.ready_pub.publish(Bool(data=self.ready()))
        self.auto_step()
        self.step()
        self.status_pub.publish(String(data=json.dumps(self.status(), separators=(",", ":"))))

    def step(self):
        if self.phase == "idle":
            return
        if time.monotonic() > self.deadline:
            self.fail(f"timed out while {self.phase}")
            return
        if self.future is not None:
            if not self.future.done():
                return
            try:
                response = self.future.result().cmd_res
            except Exception as error:
                self.fail(f"SDK service failed: {error}")
                return
            if response.split(",", 1)[0] != "0":
                self.fail(f"SDK rejected command: {response}")
                return
            self.future = None
            self.phase = self.phase.replace("calling_", "await_", 1)
            # Wait for the next fresh feedback packet after the command.
            self.feedback_at = 0.0
            self.enabled_at = 0.0
            self.deadline = time.monotonic() + STEP_TIMEOUT
            return
        if self.phase.startswith("await_"):
            if not self.fresh():
                return
            if not self.safe_to_recover():
                self.fail("E-stop or reboot alarm returned")
                return
            done = {
                "await_reset": self.feedback.main_error_code == 0 and self.feedback.sub_error_code == 0,
                "await_mode": self.feedback.robot_mode == 0,
                "await_enable": self.enabled,
            }[self.phase]
            if done:
                self.phase = "check"
            return
        if not self.safe_to_recover():
            self.fail("E-stop, reboot alarm, or feedback loss")
            return
        if self.phase != "check":
            return
        if (self.feedback.main_error_code, self.feedback.sub_error_code) == (6, 2):
            self.fail("fault 6/2 is not resettable")
        elif self.feedback.main_error_code or self.feedback.sub_error_code:
            self.call("ResetAllError()", "reset")
        elif self.feedback.robot_mode != 0:
            self.call("Mode(0)", "mode")
        elif not self.enabled:
            self.call("RobotEnable(1)", "enable")
        elif self.safety_stop_active():
            self.fail("safety stop input SI0/SI1 is active")
        elif self.ready():
            self.phase = "idle"
            self.set_result("ready", "controller ready; starting a fresh MoveIt session")
            self.get_logger().info("Controller ready; starting a fresh MoveIt session")
            print(READY_MARKER, flush=True)


def main():
    # Before read_tty() starts: a background read then fails with EIO instead.
    signal.signal(signal.SIGTTIN, signal.SIG_IGN)
    signal.signal(signal.SIGUSR1, lambda *_: ESTOP_SIGNAL.__setitem__(0, True))
    rclpy.init()
    node = RecoveryOperator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
