"""FR5 제어박스 DO(기본 DO1)로 ML-6000X 디스펜서를 ON/OFF 하는 노드.

기존 USB 릴레이 노드(dispense)와 같은 인터페이스다. 릴레이 대신 제어박스 XML-RPC(포트 20003)의
SetDO를 호출한다. 제어박스 DO는 NPN(싱크) 출력이라 ON이면 DO 단자가 E-0V로 연결된다.

true가 계속 들어오는 동안만 ON을 유지한다. 마지막 true 이후 cmd_timeout 동안
다시 true가 오지 않으면 OFF. false를 받으면 바로 OFF.

토픽   dispense/cmd   (std_msgs/Bool)    true=ON 유지, false=OFF
서비스 dispense/set   (std_srvs/SetBool) 같은 명령. 성공 여부와 사유를 돌려받아야 할 때
토픽   dispense/state (std_msgs/Bool)    제어박스에 마지막으로 정상 전송된 상태 (latched)
토픽   dispense/interlock (std_msgs/String, latched)  E-stop 차단 상태 JSON {estop, reason, since, driver_alive}

안전장치
- 시작할 때, 제어박스 재연결 직후, 노드 종료 시 OFF
- 제어박스 연결 끊김 감지 후 재연결 (주기적으로 읽기 전용 RPC로 확인)
- RPC 호출마다 rpc_timeout을 걸어 제어박스가 응답하지 않아도 노드가 멈춰 있지 않게 한다
- E-stop 차단 (2026-11-01): /fr5/estop_released=false (ros2_control 하드웨어) 또는 /fr5/recovery/status 의 estop=1
  (E-stop 뒤 제어가 내려간 동안의 복구 감시) 이면 바로 OFF 를 보내고, E-stop 이 풀렸다는 신호가 올 때까지 ON 을 거절한다.
  E-stop 이면 하드웨어가 ros2_control 을 통째로 내리므로, 실행기가 그걸 알아채기 전까지 true 를 계속 보내도 여기서 막는다.
- 로봇 드라이버 끊김: ON 이 될 때 /fr5/estop_released 가 오고 있었는데 ON 동안 driver_stale_sec 넘게 끊기면 OFF
  (E-stop·오류로 제어가 내려감). 드라이버 없이 켠 ON (수동 퍼지 등)은 보지 않는다.
- 제어박스가 E-stop 뒤 XML-RPC 포트를 닫으면(2026-11-01 17:59 관찰) OFF 도 못 보낸다 — 제어박스의 «정지 시 DO 복귀» 설정이나
  E-stop 회로로 디스펜서 신호를 끊는 배선이 따로 필요하다 (README «E-stop»).
"""

import http.client
import json
import socket
import time
import xmlrpc.client

from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool

RPC_PORT = 20003
TIMEOUT_CHECK_PERIOD = 0.02  # [s]
# 연결 끊김으로 보는 예외. xmlrpc.client.Fault는 서버가 살아 있다는 뜻이므로 여기 넣지 않는다.
TRANSPORT_ERRORS = (OSError, socket.timeout, http.client.HTTPException,
                    xmlrpc.client.ProtocolError, xmlrpc.client.ResponseError)


class _TimeoutTransport(xmlrpc.client.Transport):
    def __init__(self, timeout):
        super().__init__()
        self._timeout = timeout

    def make_connection(self, host):
        connection = super().make_connection(host)
        connection.timeout = self._timeout
        return connection


class FairinoDO:
    """제어박스 XML-RPC 클라이언트. SDK와 같은 호출 SetDO(id, status, smooth, block)."""

    def __init__(self, ip, timeout, block=1):
        self._block = int(block)
        self._transport = _TimeoutTransport(timeout)
        self._proxy = xmlrpc.client.ServerProxy(f'http://{ip}:{RPC_PORT}', transport=self._transport)

    def set_do(self, do_id, on):
        """SDK 오류 코드를 돌려준다 (0=성공). 전송 실패는 예외."""
        # smooth=0(평활 없음). block 0=블로킹, 1=논블로킹(Fairino 공식 DO_block 기본값).
        # 블로킹은 로봇이 ServoJ 실기 모드일 때 응답하지 않아 rpc_timeout에 걸렸다 (2026-10-20).
        return int(self._proxy.SetDO(int(do_id), 1 if on else 0, 0, self._block))

    def ping(self):
        """읽기 전용 RPC로 연결 확인. 서버가 응답하면 Fault라도 연결된 것으로 본다."""
        try:
            self._proxy.GetControllerIP()
        except xmlrpc.client.Fault:
            pass

    def close(self):
        self._transport.close()


class DispenseNode(Node):
    # 기본 executor(단일 스레드)에서 돌리므로 콜백끼리 동시에 실행되지 않는다.

    def __init__(self):
        super().__init__('dispense_node')

        self.robot_ip = self.declare_parameter('robot_ip', '192.168.58.2').value
        self.do_id = self.declare_parameter('do_id', 1).value
        self.cmd_timeout = self._float_param('cmd_timeout', 0.5)
        reconnect_interval = self._float_param('reconnect_interval', 1.0)
        self.rpc_timeout = self._float_param('rpc_timeout', 1.0)
        self.do_block = self.declare_parameter('do_block', 1).value
        estop_topic = self.declare_parameter('estop_topic', '/fr5/estop_released').value
        recovery_topic = self.declare_parameter('recovery_status_topic', '/fr5/recovery/status').value
        self.driver_stale_sec = self._float_param('driver_stale_sec', 0.5)
        if self.cmd_timeout <= 0:
            raise ValueError(f'cmd_timeout은 0보다 커야 함 (현재 {self.cmd_timeout})')
        if self.rpc_timeout <= 0:
            raise ValueError(f'rpc_timeout은 0보다 커야 함 (현재 {self.rpc_timeout})')
        if not 0 <= self.do_id <= 15:
            raise ValueError(f'do_id는 0~15 (현재 {self.do_id})')
        if self.do_block not in (0, 1):
            raise ValueError(f'do_block은 0(블로킹) 또는 1(논블로킹) (현재 {self.do_block})')

        self.robot = None
        self.is_on = False
        self.last_on_cmd = 0.0
        self.estop = None                # E-stop 차단 사유 (None = 차단 없음)
        self.estop_since = 0.0
        self.driver_seen = None          # /fr5/estop_released 를 마지막으로 받은 시각 (monotonic)
        self.watch_driver = False        # 이번 ON 이 드라이버가 떠 있을 때 켜졌나 (그러면 끊길 때 OFF)

        self.state_pub = self.create_publisher(
            Bool, 'dispense/state',
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # OFF 명령이 유실되지 않도록 reliable
        self.create_subscription(
            Bool, 'dispense/cmd', self.on_cmd,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        self.create_service(SetBool, 'dispense/set', self.on_set)
        self.interlock_pub = self.create_publisher(
            String, 'dispense/interlock',
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # 하드웨어는 depth 1 기본 QoS(reliable, volatile)로 100 ms 마다 보낸다. E-stop 직전 false 한 번을 놓치지 않게 reliable
        self.create_subscription(Bool, estop_topic, self.on_estop_released, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(String, recovery_topic, self.on_recovery_status, 10)
        self.publish_interlock()

        self.create_timer(TIMEOUT_CHECK_PERIOD, self.check_timeout)
        self.create_timer(reconnect_interval, self.check_connection)

        self.get_logger().info(
            f'robot_ip={self.robot_ip} do_id={self.do_id} (DO{self.do_id}) '
            f'cmd_timeout={self.cmd_timeout:g}s rpc_timeout={self.rpc_timeout:g}s '
            f'do_block={self.do_block} ({"논블로킹" if self.do_block else "블로킹"})')
        self.check_connection()

    def _float_param(self, name, default):
        # yaml에 1 처럼 정수로 적어도 받아들이도록 타입 고정을 풀어 둔다.
        descriptor = ParameterDescriptor(dynamic_typing=True)
        return float(self.declare_parameter(name, default, descriptor).value)

    # ---- 명령 ----

    def on_cmd(self, msg):
        ok, message = self.command(msg.data)
        if not ok:
            self.get_logger().warn(f'명령 실패: {message}', throttle_duration_sec=1.0)

    def on_set(self, request, response):
        response.success, response.message = self.command(request.data)
        return response

    # ---- E-stop 차단 ----

    def driver_alive(self):
        return self.driver_seen is not None and time.monotonic() - self.driver_seen <= self.driver_stale_sec

    def on_estop_released(self, msg):
        self.driver_seen = time.monotonic()
        if not msg.data:
            self.trip('E-stop (/fr5/estop_released=false)')
        elif self.estop is not None:
            self.release('/fr5/estop_released=true')

    def on_recovery_status(self, msg):
        try:
            estop = json.loads(msg.data).get('estop')
        except (ValueError, AttributeError):
            return
        if estop == 1:
            self.trip('E-stop (복구 감시 emg=1)')
        elif estop == 0 and self.estop is not None:
            self.release('복구 감시 emg=0')

    def trip(self, reason):
        """E-stop: 바로 OFF 를 보내고 풀릴 때까지 ON 을 거절한다. 이미 차단 중이어도 켜져 있으면 다시 끈다."""
        if self.estop is None:
            self.estop, self.estop_since = reason, time.time()
            self.get_logger().error(f'{reason} — 토출 OFF, E-stop 이 풀릴 때까지 ON 거절')
            self.publish_interlock()
            self.set_do(False)          # is_on 이 False 여도 보낸다 (다른 곳에서 켠 DO 일 수 있다)
        elif self.is_on:
            self.set_do(False)

    def release(self, why):
        self.get_logger().warn(f'E-stop 풀림 ({why}) — 토출 명령 다시 받음')
        self.estop = None
        self.publish_interlock()

    def publish_interlock(self):
        self.interlock_pub.publish(String(data=json.dumps(
            dict(estop=self.estop is not None, reason=self.estop or '', since=self.estop_since if self.estop else None,
                 driver_alive=self.driver_alive()), ensure_ascii=False)))

    def command(self, on):
        if on and self.estop is not None:
            return False, f'E-stop 차단 중 ({self.estop}) — 토출 ON 거절'
        if on:
            self.last_on_cmd = time.monotonic()
            if self.is_on and self.robot is not None:
                return True, '이미 ON'
        ok, reason = self.set_do(on)
        if not ok:
            return False, reason
        return True, 'ON' if on else 'OFF'

    def check_timeout(self):
        # 끊긴 동안에는 할 수 있는 게 없다. 재연결되면 OFF부터 보낸다.
        if not self.is_on or self.robot is None:
            return
        if self.watch_driver and not self.driver_alive():
            self.get_logger().error(f'토출 중 로봇 드라이버 상태가 {self.driver_stale_sec:g}s 넘게 끊김 (E-stop·오류로 제어가 내려감) — OFF')
            self.set_do(False)
            return
        if time.monotonic() - self.last_on_cmd >= self.cmd_timeout:
            self.get_logger().info(f'true가 {self.cmd_timeout:g}s 동안 들어오지 않아 OFF')
            self.set_do(False)

    # ---- 제어박스 연결 ----

    def check_connection(self):
        if self.robot is not None:
            try:
                self.robot.ping()
            except TRANSPORT_ERRORS as e:
                self.disconnected(str(e))
            return
        robot = FairinoDO(self.robot_ip, self.rpc_timeout, self.do_block)
        try:
            robot.ping()
        except TRANSPORT_ERRORS as e:
            robot.close()
            self.get_logger().error(f'제어박스 연결 실패 ({self.robot_ip}:{RPC_PORT}): {e}',
                                    throttle_duration_sec=10.0)
            return
        self.robot = robot
        self.get_logger().info(f'제어박스 연결됨: {self.robot_ip}')
        # 연결 직후에는 DO 상태를 알 수 없으니 OFF로 맞춘다.
        self.set_do(False)

    def disconnected(self, reason):
        if self.robot is not None:
            self.robot.close()
        self.robot = None
        self.get_logger().error(f'제어박스 연결 끊김: {reason}')

    def write_do(self, on):
        """(성공 여부, 실패 사유)"""
        if self.robot is None:
            return False, '제어박스 연결 없음'
        try:
            code = self.robot.set_do(self.do_id, on)
        except TRANSPORT_ERRORS as e:
            self.disconnected(str(e))
            return False, f'제어박스 연결 없음 ({e})'
        except xmlrpc.client.Fault as e:
            return False, f'SetDO RPC 오류: {e.faultString}'
        if code != 0:
            return False, f'SetDO 오류 코드 {code}'
        return True, ''

    def set_do(self, on):
        ok, reason = self.write_do(on)
        if not ok:
            return False, reason
        if on != self.is_on:
            self.get_logger().info('ON' if on else 'OFF')
            if on:
                self.watch_driver = self.driver_alive()
        self.is_on = on
        self.state_pub.publish(Bool(data=on))
        return True, ''

    def shutdown(self):
        # rclpy가 이미 내려간 뒤에도 동작하도록 퍼블리시 없이 RPC만 보낸다.
        ok, _ = self.write_do(False)
        if ok:
            self.get_logger().info('종료: OFF')
        if self.robot is not None:
            self.robot.close()


def main(args=None):
    rclpy.init(args=args)
    node = DispenseNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
