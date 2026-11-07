# -*- coding: utf-8 -*-
"""대시보드 «FR5» 화면용 ROS 2 다리 — 관절값·E-stop·활성화·복구·토출 상태를 받아 넘기고, 정지·활성화 요청을 ROS 로 보낸다 (2026-11-01).

대시보드(dashboard.py)가 --serve 로 띄워 두고 줄로 주고받는다 (camera_capture.py 와 같은 방식). /opt/ros/humble 만 source 하면 된다
(표준 메시지만 씀 — fairino_msgs 없이 복구 감시의 /fr5/recovery/status JSON 을 읽는다).

  source /opt/ros/humble/setup.bash && ROS_DOMAIN_ID=119 python3 error_compensator/fr5_bridge.py --serve

받는 것 (ROS_DOMAIN_ID 119)
  /joint_states             sensor_msgs/JointState   관절값 (rad) — ros2_control 이 떠 있을 때만
  /fr5/estop_released       std_msgs/Bool            ros2_control 하드웨어가 100 ms 마다 (false = E-stop). E-stop 이면 한 번 false 를 보내고 ros2_control 이 내려간다
  /fr5/robot_enabled        std_msgs/Bool            같은 곳, 활성화(서보 ON) 여부
  /fr5/recovery/status      std_msgs/String (JSON)   fr5_recovery_operator — 제어가 내려간 동안 복구 감시의 estop(emg)·오류 코드·준비 여부
  /dispense/state           std_msgs/Bool (latched)  디스펜서 DO 마지막 상태
  /dispense/interlock       std_msgs/String (latched) 디스펜서 E-stop 차단 (fairino_dispense 2026-11-01)

내보내는 줄
  state <JSON>   30 Hz (화면 3D 가 로봇을 따라가게, 2026-11-02 — 처음 10 Hz) — {t, joints{names, position, velocity, age}, estop_released{v, age}, enabled{v, age}, recovery{…, age}, dispense{v, age}, interlock{…},
                 joint_publishers, dispense_publishers} — 값은 끊겨도 마지막 것을 age 와 함께 계속 낸다 (화면이 «모름» 대신 마지막 값·시각을 보이게)
  reply <JSON>   요청마다 — {id, cmd, ok, message, …}

요청 (줄마다 JSON)
  {"id": n, "cmd": "stop"}    로봇 동작 목표를 모두 취소 (/fairino5_controller/follow_joint_trajectory, MoveIt /execute_trajectory, /move_action —
                              CancelGoal 에 빈 goal_info = 그 액션의 모든 목표) + 토출 OFF (/dispense/cmd false + /dispense/set false).
                              실행기·홈 프로세스 정지(SIGINT)는 대시보드가 따로 한다. E-stop 을 대신하지 않는다.
  {"id": n, "cmd": "enable"}  /fr5/recovery/trigger (std_srvs/Trigger) — E-stop 을 푼 뒤 복구 한 번 (오류 초기화 → 활성화 → 제어 다시 띄움).
                              제어가 이미 떠 있으면 복구 감시가 거절한다 («FR5 control is already running»).
"""
import os, sys, json, math, time, select, argparse, threading, collections

ap = argparse.ArgumentParser(description='대시보드 FR5 화면용 ROS 2 다리')
ap.add_argument('--serve', action='store_true', help='떠 있으면서 표준 입력 줄마다 요청을 받고 상태 줄을 낸다')
ap.add_argument('--rate', type=float, default=30.0, help='상태 줄 빈도 (Hz)')
ap.add_argument('--controller', default='fairino5_controller', help='관절 궤적 컨트롤러 이름 (moveit_controllers.yaml)')
args = ap.parse_args()
if not args.serve: ap.error('--serve 로만 쓴다 (대시보드가 띄움)')

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool, String
    from std_srvs.srv import Trigger, SetBool
    from action_msgs.srv import CancelGoal
except ImportError as e:
    print('reply ' + json.dumps(dict(id=None, cmd='start', ok=False, message='ROS 2 를 못 불러왔다 — /opt/ros/humble/setup.bash 를 source 할 것 (%s)' % e)), flush=True)
    sys.exit(1)

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Bridge(Node):
    def __init__(self):
        super().__init__('aiglass_fr5_bridge')
        self.lock = threading.Lock()
        self.v = {}                                         # 이름 → (값, 받은 monotonic)
        self.jhist = collections.deque(maxlen=64)           # 최근 /joint_states (stamp 초, 이름, 위치) — 속도 추정용 (125 Hz 로 약 0.5초)
        def sub(typ, topic, key, conv, qos=10):
            def cb(m):
                try: self.put(key, conv(m))
                except (ValueError, TypeError): pass       # 깨진 JSON 하나로 다리가 죽지 않게
            self.create_subscription(typ, topic, cb, qos)
        sub(JointState, '/joint_states', 'joints', self.joints, qos_profile_sensor_data)
        sub(Bool, '/fr5/estop_released', 'estop_released', lambda m: bool(m.data), QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        sub(Bool, '/fr5/robot_enabled', 'enabled', lambda m: bool(m.data))
        sub(String, '/fr5/recovery/status', 'recovery', lambda m: json.loads(m.data))
        sub(Bool, '/dispense/state', 'dispense', lambda m: bool(m.data), LATCHED)
        sub(String, '/dispense/interlock', 'interlock', lambda m: json.loads(m.data), LATCHED)
        self.dispense_cmd = self.create_publisher(Bool, '/dispense/cmd', QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        self.dispense_set = self.create_client(SetBool, '/dispense/set')
        self.trigger = self.create_client(Trigger, '/fr5/recovery/trigger')
        self.cancels = {a: self.create_client(CancelGoal, a + '/_action/cancel_goal')
                        for a in ('/%s/follow_joint_trajectory' % args.controller, '/execute_trajectory', '/move_action')}

    def joints(self, m):
        """/joint_states → {names, position, velocity} — 유한하지 않은 값은 None (2026-11-02: FR5 드라이버가 속도를 NaN 으로 내고
        그게 JSON 에 NaN 으로 실려 브라우저가 /api/fr5 응답 전체를 버렸다 — 화면 3D·관절 표가 홈 자세 회색에서 안 움직임).
        속도가 없으면 약 0.1초 전 위치와의 차로 (stamp 기준)."""
        fin = lambda xs: [float(x) if math.isfinite(x) else None for x in xs]
        names, pos, vel = list(m.name), fin(m.position), fin(m.velocity)
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec or time.monotonic()
        self.jhist.append((t, names, pos))
        if len(vel) != len(pos) or None in vel:
            old = next((h for h in self.jhist if t - h[0] <= 0.12), None)
            dt = t - old[0] if old else 0.0
            vel = [(p - q) / dt if dt >= 0.03 and old[1] == names and p is not None and q is not None else None
                   for p, q in zip(pos, old[2] if old else pos)]
        return dict(names=names, position=pos, velocity=vel)

    def put(self, key, val):
        with self.lock: self.v[key] = (val, time.monotonic())

    def snapshot(self):
        now = time.monotonic()
        with self.lock: v = dict(self.v)
        out = dict(t=time.time())
        for k, (val, at) in v.items():
            out[k] = dict(val, age=now - at) if isinstance(val, dict) else dict(v=val, age=now - at)
        out['joint_publishers'] = self.count_publishers('/joint_states')
        out['dispense_publishers'] = self.count_publishers('/dispense/state')   # 0 = 디스펜서 노드 꺼짐 (latched 마지막 값만 남음)
        return out


def wait(fut, sec):
    t_end = time.monotonic() + sec
    while not fut.done() and time.monotonic() < t_end: time.sleep(0.01)
    return fut.result() if fut.done() else None


def do_stop(node):
    """동작 목표 모두 취소 + 토출 OFF → (ok, message, detail)."""
    detail, msgs = {}, []
    node.dispense_cmd.publish(Bool(data=False))
    if node.dispense_set.wait_for_service(timeout_sec=0.5):
        r = wait(node.dispense_set.call_async(SetBool.Request(data=False)), 1.5)
        detail['dispense_off'] = None if r is None else dict(success=r.success, message=r.message)
        msgs.append('토출 OFF %s' % ('확인' if r is not None and r.success else '응답 없음' if r is None else '실패 (%s)' % r.message))
    else:
        detail['dispense_off'] = None
        msgs.append('토출 OFF 토픽만 (dispense 서비스 없음)')
    for name, cli in node.cancels.items():
        if not cli.wait_for_service(timeout_sec=0.3):
            detail[name] = 'no_server'
            continue
        r = wait(cli.call_async(CancelGoal.Request()), 2.0)          # 빈 goal_info = 그 액션의 모든 목표
        detail[name] = None if r is None else dict(code=r.return_code, canceling=len(r.goals_canceling))
        if r is not None and r.goals_canceling: msgs.append('%s 목표 %d개 취소' % (name, len(r.goals_canceling)))
    if not any(isinstance(d, dict) and d.get('canceling') for k, d in detail.items() if k != 'dispense_off'):
        msgs.append('취소할 동작 목표 없음')
    return True, ' · '.join(msgs), detail


def do_enable(node):
    if not node.trigger.wait_for_service(timeout_sec=1.0):
        return False, '복구 감시(/fr5/recovery/trigger)가 없다 — 로봇 드라이버(demo_gripper mode:=real)를 띄울 것', {}
    r = wait(node.trigger.call_async(Trigger.Request()), 5.0)
    if r is None: return False, '복구 감시가 5초 안에 답하지 않았다', {}
    return bool(r.success), r.message, {}


def main():
    rclpy.init(args=['--ros-args', '--disable-rosout-logs'])
    node = Bridge()
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    def spin():
        try: ex.spin()
        except Exception: pass                             # 끝날 때 rclpy.try_shutdown → ExternalShutdownException
    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    out = threading.Lock()

    def emit(kind, d):
        with out: print('%s %s' % (kind, json.dumps(d, ensure_ascii=False)), flush=True)

    def handle(req):
        cmd = req.get('cmd')
        try:
            ok, msg, detail = {'stop': do_stop, 'enable': do_enable}[cmd](node)
        except KeyError:
            ok, msg, detail = False, '없는 요청: %r' % cmd, {}
        except Exception as e:
            ok, msg, detail = False, '%s: %s' % (type(e).__name__, e), {}
        emit('reply', dict(id=req.get('id'), cmd=cmd, ok=ok, message=msg, detail=detail))

    fd, buf, next_t = sys.stdin.fileno(), b'', 0.0
    try:
        while rclpy.ok():
            now = time.monotonic()
            if now >= next_t:
                emit('state', node.snapshot())
                next_t = now + 1.0 / args.rate
            if not select.select([fd], [], [], max(0.0, next_t - time.monotonic()))[0]: continue
            chunk = os.read(fd, 65536)
            if not chunk: break                                # 대시보드가 끝남
            buf += chunk
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                if not line.strip(): continue
                try: req = json.loads(line)
                except ValueError: emit('reply', dict(id=None, ok=False, message='JSON 이 아니다')); continue
                threading.Thread(target=handle, args=(req,), daemon=True).start()   # 정지가 활성화 대기에 막히지 않게
    finally:
        rclpy.try_shutdown()                               # 실행기 대기를 깨운다 — 먼저 실행기를 없애면 C++ terminate 로 죽는다
        spinner.join(timeout=2.0)
        ex.shutdown(timeout_sec=1.0)
        node.destroy_node()


if __name__ == '__main__':
    main()
