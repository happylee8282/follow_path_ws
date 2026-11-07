# -*- coding: utf-8 -*-
"""Zivid 1장 촬영 — zivid_ws 의 1회 촬영 노드(CapturePCD, «③ 3_capture» 와 같은 것)를 고치지 않고 불러다 쓴다.

2026-10-30 (zivid_ws 기본 촬영 변경): 남길 장은 2장 연달아 찍어 합친다 — 1등(3d_glasses_E1m_C4) + 기존 원본(3d_glasses_E1fix3),
장마다 높이 재기준 -> 주 우선·빈 곳만 채움·이웃 검사, 그림자 띠는 비워 둠 (zivid_capture/two_shot.py). 약 30초. --fill-settings "" 이면 예전처럼 1장.

  source /opt/ros/humble/setup.bash && source ~/zivid_ws/install/setup.bash
  ROS_DOMAIN_ID=119 python3 error_compensator/camera_capture.py error_compensator/scans/zivid_20261029_183000.pcd   # 1장
  ROS_DOMAIN_ID=119 python3 error_compensator/camera_capture.py --serve      # 대시보드용: 줄마다 {"out": 경로} 를 받아 찍는다
  ROS_DOMAIN_ID=119 python3 error_compensator/camera_capture.py --shots 2 --chain 3d_glasses_E1m_C4_capture_setting.yml,3d_glasses_E1fix3_capture_setting.yml,3d_glasses_E1_capture_setting.yml out.pcd
                                                                              # 남길 장을 3장 찍어 합침 (대시보드 «촬영 장수» 3, 2026-11-01)

CapturePCD 는 드라이버(/capture, /points/xyz)에 촬영 설정을 지정해 1장 찍고 jig ROI 로 자르고 jig 윗면 띠로 높이를 다시 잡아
카메라 좌표(zivid_optical_frame, mm) PCD 로 쓴다 — 대기 노드 트리거 촬영과 같은 처리. 드라이버는 대기 노드 launch(1_camera_warmup)가
띄운 것을 쓰고, 대기 노드는 /points/xyz 구독자가 늘면 예열 유지 촬영을 잠시 멈추므로 서로 겹치지 않는다 (찍고 나면 노드를 없애 바로 재개).

걸리는 시간 (2026-10-29 jet): 트리거(/zivid_capture/trigger)는 대기 노드가 다음 예열 유지 촬영 차례(30초 간격)까지 기다렸다 찍어 15~30초.
capture_pcd 를 매번 실행하면 환경 불러오기 0.9 + 노드 준비 1.8 + 촬영 3.5 + 전송·저장 3.0 ≈ 9.6초. --serve 는 ROS 를 한 번만 띄워 두고
노드만 새로 만들어 약 7초. 요청 직후 대기 노드가 우리 구독을 알아채기 전에 예열 유지 촬영을 시작하면, 설정이 같을 때 그 점군을 쓴다
(요청 뒤에 시작한 촬영이라 장면 기준은 같다). 요청 «전에» 이미 진행 중이던 예열 유지 촬영(30초마다 약 5초)과 겹치면 그것이 끝날 때까지 더 걸린다.
1장 모드: 성공하면 마지막 줄 'saved: <경로>', 종료 코드 0. --serve: 요청마다 [camera] 줄들 뒤에 'done <0|1> <경로>'.
--serve 요청 (줄마다 JSON):
  {"out": 경로[, "shots": n][, "chain": [설정.yml, …]]}
                              n장 연속으로 찍고 마지막 장만 남긴다 (기본 --shots). 앞 장은 투사광·예열 유지 상태의 카메라를 촬영 상태로
                              되돌리는 용도 — 대시보드는 1장 (2026-11-05 전 2장). 찍는 동안 투사광을 끄고, 끝나면 대기 모드대로 되돌린다. 답 'done <0|1> <경로>'.
                              chain = 남길 장의 촬영 설정 목록 (2026-11-01, 대시보드 «촬영 장수» 1~3): 1개면 그 설정 1장, 2개 넘으면 차례로 찍어
                              two_shot.fuse 로 앞 장부터 합친다 (앞 장 우선, 다음 장은 아직 빈 픽셀만 채움 — 2장이면 --fill-settings 와 같음).
                              예열용 앞 장은 chain 첫 설정 1장. 없으면 --settings (+ --fill-settings).
                              "image2d": png 경로 + "settings2d": 2D 설정 .yml (2026-11-04 사용자 «작업 전 3D 촬영 때 2D 도 한 장 같이 기록»)
                              = 3D 가 저장된 바로 뒤(투사광이 꺼진 채, 대기 모드로 돌아가기 전) 드라이버 /capture_2d 로 컬러 1장 → PNG (capture_2d).
                              2D 가 실패해도 3D 촬영은 성공 — '[camera] 2D …' 줄로만 알린다.
  {"mode": "warm"|"proj"|"off"} 쉬는 동안의 대기 모드 (시작 값 --mode). warm = 예열 유지 (대기 노드가 30초마다 촬영),
                              proj = 투사광 (/points/xyz 를 구독해 대기 노드의 촬영을 멈추고 /projection/start 흰 화면을 켜 둔다 —
                              대기 노드가 예열(launch 직후 연속 촬영) 중이면 예열이 끝난 뒤에, 예열 단계는 노드 기록 파일로 안다),
                              off = 쉼 (촬영도 투사광도 없음). 답 'mode <0|1> <모드>'.
  {"hold": true|false}         대시보드 로봇 실행 동안 true — 모드와 상관없이 투사광 (대기 노드 촬영 멈춤). 답 'hold <0|1> <on|off>'.
                              /joint_states 가 움직여도(관절 0.001 rad 넘게) 같은 투사광이고, 멈춘 뒤 --robot-idle 초 지나면 모드로 돌아간다
                              (다른 곳에서 띄운 실행·수동 이동도). 다른 프로그램의 촬영이 투사광을 끄면 끝난 뒤 다시 켠다.
                              도우미가 끝날 때 투사광을 끈다 (대기 노드는 예열 유지로). 죽어서 남은 투사광은 다음에 뜰 때 정리한다
                              (우리가 켠 표시 파일이 있을 때만 — 다른 프로그램(zivid_ws 실험 등)이 켠 투사광은 모드가 원하지 않으면 그대로 둔다).
  {"only2d": png, "settings2d": .yml}  2D 컬러 1장만 (2026-11-05 — 개발자 모드 2D 시험 촬영: 노출·조리개·밝기·게인을 바꿔 가며). 투사광은 그동안 끔.
                              답 'done <0|1> <png>'.
  {"health": true}             카메라 자체 점검 (드라이버 /camera_health — ~/aiglass_ws/src/zivid_camera overlay 드라이버에만 있다). 답 'health <0|1>'.
  SIGUSR1 (신호)                지금 하는 촬영 취소 (2026-11-05, 대시보드 [작업 중단]) — 남은 장·2D 를 찍지 않고 답 'done 1 <경로>'.
쉬는 동안 10초마다 'state <JSON>' 한 줄 — 대시보드 «카메라» 화면용 (드라이버·예열 노드가 떠 있는지, 대기 모드, 투사광, 로봇 움직임, 마지막 드라이버 촬영,
카메라 모델·일련번호·현장 보정, overlay 드라이버면 /camera_state 의 온도·연결 속도·마지막 촬영 정보·자체 점검 결과).
"""
import os, sys, re, time, json, argparse, threading, select, signal
import camera_status as camst                              # 대기 노드 예열 단계 (노드 기록 파일)

ZWS = os.path.expanduser('~/zivid_ws')
ap = argparse.ArgumentParser(description='zivid_ws 의 CapturePCD 로 1장 찍어 PCD 로 저장')
ap.add_argument('out', nargs='?', help='저장할 .pcd 경로 (--serve 면 없음)')
ap.add_argument('--serve', action='store_true', help='떠 있으면서 표준 입력 줄마다 {"out": 경로} 를 받아 찍는다')
ap.add_argument('--zivid-ws', default=ZWS, help='zivid_ws 경로 (src/config 의 촬영 설정·jig ROI)')
ap.add_argument('--settings', help='촬영 설정 .yml — 1장째 (기본 <zivid-ws>/src/config/3d_glasses_E1m_C4_capture_setting.yml = 1등, 대기 노드 트리거와 같은 것)')
ap.add_argument('--fill-settings', help='2장째(채움) 촬영 설정 .yml (기본 <zivid-ws>/src/config/3d_glasses_E1fix3_capture_setting.yml = 기존 원본). '
                '"" 이면 1장만. 2026-10-30 zivid_ws 기본: 2장 연달아 찍고 합침 (그림자 띠는 비워 둠, zivid_capture/two_shot.py)')
ap.add_argument('--chain', default='', help='남길 장을 이 촬영 설정들로 차례로 찍어 합친다 (쉼표로, <zivid-ws>/src/config 안의 이름 또는 경로 — '
                '예 3d_glasses_E1m_C4_capture_setting.yml,3d_glasses_E1fix3_capture_setting.yml,3d_glasses_E1_capture_setting.yml). '
                '주면 --settings·--fill-settings 대신 (1장 모드; --serve 는 요청의 "chain")')
ap.add_argument('--roi', help='jig ROI .yaml (기본 <zivid-ws>/src/config/jig_roi.yaml)')
ap.add_argument('--timeout', type=float, default=60.0, help='한 장(2장 촬영 + 합치기, 약 30초)을 이 시간 안에 못 찍으면 실패 (초)')
ap.add_argument('--shots', type=int, default=1, help='연속으로 이만큼 찍고 마지막 장만 남긴다 (앞 장 = 촬영 예열; 대시보드는 2)')
ap.add_argument('--verbose', action='store_true', help='노드 기록을 거르지 않고 다 (시각 포함)')
ap.add_argument('--state-every', type=float, default=10.0, help='--serve: 쉬는 동안 이 간격(초)으로 \'state <JSON>\' 한 줄')
ap.add_argument('--mode', choices=('warm', 'proj', 'off'), default='warm', help='--serve: 시작 대기 모드 (warm 예열 유지 · proj 투사광 · off 쉼, 요청 {"mode"} 로 바꿈)')
ap.add_argument('--robot-idle', type=float, default=30.0, help='--serve: 로봇 관절이 멈춘 뒤 이만큼(초) 지나면 투사광에서 대기 모드로 돌아간다')
ap.add_argument('--no-robot-watch', action='store_true', help='--serve: /joint_states 를 보지 않는다 (로봇 실행 hold 요청만)')
args = ap.parse_args()
if not args.serve and not args.out: ap.error('저장할 .pcd 경로를 주거나 --serve')
zws = os.path.expanduser(args.zivid_ws)
settings = args.settings or os.path.join(zws, 'src', 'config', '3d_glasses_E1m_C4_capture_setting.yml')
fill = os.path.join(zws, 'src', 'config', '3d_glasses_E1fix3_capture_setting.yml') if args.fill_settings is None else args.fill_settings
roi = args.roi or os.path.join(zws, 'src', 'config', 'jig_roi.yaml')
cfg = lambda f: os.path.expanduser(f) if os.sep in f else os.path.join(zws, 'src', 'config', f)
chain_arg = [cfg(f.strip()) for f in args.chain.split(',') if f.strip()]
# 이 도우미가 투사광을 켰다는 표시 — 도우미가 죽어 남은 투사광만 다음에 뜰 때 정리한다 (다른 프로그램이 켠 것은 두고)
HOLD_MARK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', '.camera_hold_on')
MOVE_RAD = 1e-3                                            # 관절이 이만큼 넘게 바뀌면 «움직임» (멈춰 있을 때 흔들림 약 1e-5 rad, 2026-10-30)


def log(s):
    print('[camera] %s' % s, flush=True)


# CapturePCD 의 노드 기록(rcutils 가 fd 2 에 바로 쓴다)을 걸러 [camera] 줄로 옮긴다. ROS 기록 꼴이 아닌 줄(파이썬 오류 등)은 그대로
ROSLOG = re.compile(r'^\[(\w+)\]\s*\[[\d.]+\]\s*\[[^\]]*\]:\s*(.*)$')
KEEP = re.compile(r'Waiting for|re-reference|Points|Saved PCD|Shot \d|Two-shot|Chain fusion|rejected|failed|No PointCloud2|No valid|error|keep-warm capture that', re.I)
CUR = dict(t0=time.monotonic(), seen=set())
# 촬영 취소 (2026-11-05 사용자 «촬영 중 [작업 중단]을 누르면 카메라 촬영도 멈추게»): 대시보드가 SIGUSR1 을 보내면 지금 장을 기다리지 않고
# 남은 장(예열용 앞 장 · 합칠 장 · 2D)도 찍지 않는다 → 답 'done 1'. 드라이버가 이미 시작한 노출은 드라이버 쪽에서 끝나지만 결과는 버린다.
# 깃발은 촬영 요청 줄을 읽을 때 내린다 (요청 전에 온 신호는 대시보드가 0.5초마다 다시 보낸다)
CANCEL = {'on': False}
signal.signal(signal.SIGUSR1, lambda *_: CANCEL.update(on=True))


def pipe_stderr():
    r, w = os.pipe()
    os.dup2(w, 2)
    os.close(w)
    sys.stderr = os.fdopen(os.dup(2), 'w', buffering=1)

    def reader():
        with os.fdopen(r, 'r', errors='replace') as f:
            for line in f:
                m = ROSLOG.match(line.strip())
                if not m:
                    if line.strip(): log(line.rstrip())
                    continue
                msg = m.group(2)
                if args.verbose:
                    log('%.2f %s' % (time.monotonic() - CUR['t0'], msg))
                    continue
                if m.group(1) in ('WARN', 'ERROR', 'FATAL') or KEEP.search(msg):
                    if msg.startswith('Waiting for'):      # 시작 직후 잠깐은 늘 나온다. 3초 넘게 기다릴 때만, 같은 줄은 한 번
                        if msg in CUR['seen'] or time.monotonic() - CUR['t0'] < 3: continue
                        CUR['seen'].add(msg)
                    if CUR.get('chain', 0) > 2:            # CapturePCD.add_shot 은 «Shot k/2» 로 적는다 — 3장 합치기면 /3
                        msg = re.sub(r'^Shot (\d+)/2 ', r'Shot \1/%d ' % CUR['chain'], msg)
                    log(msg)

    threading.Thread(target=reader, daemon=True).start()


for f, what in ((settings, '촬영 설정'), (fill or roi, '채움 촬영 설정'), (roi, 'jig ROI')) + tuple((f, '합칠 촬영 설정') for f in chain_arg):
    if not os.path.isfile(f):
        log('%s 이 없다: %s' % (what, f))
        sys.exit(1)
pipe_stderr()
try:
    import rclpy
    from rclpy.time import Time
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
    from rcl_interfaces.msg import Log, Parameter, ParameterValue, ParameterType
    from rcl_interfaces.srv import GetParameters, SetParameters
    from sensor_msgs.msg import PointCloud2, JointState, Image
    from std_srvs.srv import Trigger
    from zivid_interfaces.srv import (ProjectionStart, ProjectionStatus, ProjectionResolution, CameraInfoModelName, CameraInfoSerialNumber,
                                      InfieldCorrectionRead)
    from zivid_capture.capture_pcd import CapturePCD
    from zivid_capture import two_shot
    import numpy as np
except ImportError as e:
    log('ROS 2 / zivid_ws 를 못 불러왔다 — /opt/ros/<배포판>/setup.bash 와 %s/install/setup.bash 를 source 한 셸에서 실행할 것 (%s)' % (zws, e))
    sys.exit(1)

# 모든 노드에 같은 촬영 설정·ROI (CapturePCD 의 파라미터 기본값 대신)
rclpy.init(args=['--ros-args', '-p', 'settings_file:=' + settings, '-p', 'roi_file:=' + roi] + (['-p', 'fill_settings_file:=' + fill] if fill else []))
EXE = SingleThreadedExecutor()


class Listener:
    """드라이버(zivid_camera)가 /rosout 에 남기는 «captureServiceHandler» = 촬영 시작 시각들, 대기 노드 예열 유지 촬영 설정이 우리 것과 같은지."""

    def __init__(self):
        self.node = rclpy.create_node('scan_correct_camera_listener')
        self.starts = []
        self.node.create_subscription(Log, '/rosout', self.on_log, QoSProfile(
            depth=200, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST))
        EXE.add_node(self.node)
        self.share = False
        self.warm = ''                                     # 대기 노드가 마지막으로 알린 상태: 'paused' / 'resumed'
        self.hold_sub, self.projecting = None, False      # 대기 노드를 멈추게 하는 우리 구독, 우리가 켠 투사광
        self.clients, self.polls, self.live = {}, {}, {}   # 상태 화면용: 서비스 클라이언트(한 번 만들어 둠), 기다리는 답, 마지막으로 받은 값
        self.mode, self.robot_job = args.mode, False       # 대기 모드, 대시보드 로봇 실행 중 (hold 요청)
        self.proj_t, self.retry_t, self.was_robot = 0.0, 0.0, False   # 투사광을 켠 시각(time.time), 다시 켜 볼 수 있는 때, 지난번 로봇 상태
        self.next_check, self.proj_change = 0.0, 0.0      # maintain 은 0.5초마다, 투사광을 마지막으로 켜거나 끈 시각 (time.time)
        self.logs, self.warming, self.next_logs = camst.CameraLogs(), False, 0.0   # 대기 노드가 예열 중인가 (5초마다 기록 파일)
        self.js_t, self.js_ref, self.moved_t = None, None, None        # /joint_states 마지막 수신·기준 자세·마지막 움직임 (monotonic)
        if args.serve and not args.no_robot_watch:
            self.node.create_subscription(JointState, '/joint_states', self.on_joints, QoSProfile(
                depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST))

    def on_joints(self, m):
        """관절이 기준 자세에서 MOVE_RAD 넘게 바뀌면 움직임 (기준을 지금 자세로)."""
        now, p = time.monotonic(), list(m.position)
        self.js_t = now
        if self.js_ref is None or len(p) != len(self.js_ref):
            self.js_ref = p
        elif max(abs(a - b) for a, b in zip(p, self.js_ref)) > MOVE_RAD:
            self.js_ref, self.moved_t = p, now

    def robot(self):
        """로봇이 움직이는 중 = 대시보드 실행 중이거나, 관절이 움직인 지 --robot-idle 초 안."""
        return self.robot_job or (self.moved_t is not None and time.monotonic() - self.moved_t < args.robot_idle)

    def want(self):
        """지금 원하는 상태 → (대기 노드 촬영 멈춤, 투사광). 로봇이 움직이면 모드와 상관없이 투사광, 투사광 모드도 예열이 끝난 뒤에."""
        if self.robot() or (self.mode == 'proj' and not self.warming): return True, True
        return self.mode == 'off', False

    def update_warming(self):
        """대기 노드가 예열(launch 직후 연속 촬영) 중인지 — 5초마다 노드 기록 파일에서."""
        if time.monotonic() < self.next_logs: return self.warming
        self.next_logs = time.monotonic() + 5.0
        try:
            self.logs.update()
            w = self.logs.warm
            self.warming = bool(w and not w.get('gone') and w.get('phase') == 'warmup')
        except Exception as e:
            log('대기 노드 기록을 못 읽었다: %s: %s' % (type(e).__name__, e))
        return self.warming

    def on_log(self, m):
        if m.name == 'zivid_camera' and m.msg.startswith('captureServiceHandler'):
            self.starts = self.starts[-19:] + [Time.from_msg(m.stamp)]
        elif m.name == 'zivid_camera_warmup' and 'capturing paused' in m.msg:
            self.warm = 'paused'
        elif m.name == 'zivid_camera_warmup' and 'capturing resumed' in m.msg:
            self.warm = 'resumed'

    def check_share(self, sec=3.0):
        """대기 노드의 예열 유지 촬영 설정 파일 = 우리 촬영 설정이면 True (그 점군을 써도 같은 품질)."""
        cli = self.node.create_client(GetParameters, '/zivid_camera_warmup/get_parameters')
        try:
            if not cli.wait_for_service(timeout_sec=sec): return False
            f = cli.call_async(GetParameters.Request(names=['settings_file']))
            t_end = time.monotonic() + sec
            while not f.done() and time.monotonic() < t_end: EXE.spin_once(timeout_sec=0.05)
            v = f.result().values if f.done() and f.result() else []
            self.share = bool(v) and os.path.realpath(os.path.expanduser(v[0].string_value)) == os.path.realpath(settings)
            return self.share
        finally:
            self.node.destroy_client(cli)

    def call(self, srv, name, req, sec=5.0):
        """서비스 한 번 → 응답 (sec 안에 못 받으면 None)."""
        cli = self.node.create_client(srv, name)
        try:
            if not cli.wait_for_service(timeout_sec=sec): return None
            f = cli.call_async(req)
            t_end = time.monotonic() + sec
            while not f.done() and time.monotonic() < t_end: EXE.spin_once(timeout_sec=0.05)
            return f.result() if f.done() else None
        finally:
            self.node.destroy_client(cli)

    def client(self, srv, name):
        if name not in self.clients: self.clients[name] = self.node.create_client(srv, name)
        return self.clients[name]

    def poll(self, key, srv, name, req, every, sec=10.0):
        """상태 화면용 서비스 호출을 기다리지 않고 보내 둔다 (드라이버가 촬영 중이면 답이 늦다). every 초마다 한 번, 답은 poll_done 에서 live[key]"""
        now = time.monotonic()
        p = self.polls.get(key)
        if p and p['f'] is not None:
            if p['f'].done(): self.live[key] = (p['f'].result(), time.time())
            if p['f'].done() or now - p['t'] > sec: p['f'] = None          # 늦으면(드라이버가 촬영 중) 지난 값을 그대로
            return
        if p and now - p['t'] < every: return
        cli = self.client(srv, name)
        ready = cli.service_is_ready()
        self.polls[key] = dict(t=now if ready else now - every + 5, f=cli.call_async(req) if ready else None)   # 서비스가 아직 안 보이면 5초 뒤 다시
        if not ready: self.live[key] = (None, time.time())

    def status(self):
        """'state' 줄 내용 — 쉬는 동안 부른다 (서비스 답은 다음 차례에 나올 수 있다)"""
        self.poll('proj', ProjectionStatus, '/projection/status', ProjectionStatus.Request(), 60)   # 드라이버가 부를 때마다 3줄 기록 — 켬·끔은 기록 파일로도 안다
        self.poll('model', CameraInfoModelName, '/camera_info/model_name', CameraInfoModelName.Request(), 600)
        self.poll('serial', CameraInfoSerialNumber, '/camera_info/serial_number', CameraInfoSerialNumber.Request(), 600)
        self.poll('corr', InfieldCorrectionRead, '/infield_correction/read', InfieldCorrectionRead.Request(), 600)
        self.poll('cam', Trigger, '/camera_state', Trigger.Request(), 5)
        g = lambda k: (self.live.get(k) or (None, 0))
        proj, model, serial, corr, cam = g('proj')[0], g('model')[0], g('serial')[0], g('corr')[0], g('cam')
        if g('proj')[1] < self.proj_change: proj = None     # 우리가 켜거나 끈 뒤 아직 안 물어봤다 → 우리 값(proj_on)
        try: nodes = self.node.get_node_names()
        except Exception: nodes = []
        cs = None
        if cam[0] is not None and cam[0].success:
            try: cs = parse_zivid(cam[0].message)
            except Exception as e: cs = {'parse_error': '%s: %s' % (type(e).__name__, e)}
        return dict(t=time.time(), driver=self.node.count_publishers('/points/xyz') > 0, subs=self.node.count_subscribers('/points/xyz'),
                    warm_node='zivid_camera_warmup' in nodes, warm=self.warm, share=self.share, settings=os.path.basename(settings),
                    mode=self.mode, hold=self.robot(), robot_job=self.robot_job, paused=self.hold_sub is not None, warming=self.warming,
                    moved_age=None if self.moved_t is None else round(time.monotonic() - self.moved_t, 1),
                    joints=self.js_t is not None and time.monotonic() - self.js_t < 5.0,
                    proj_on=self.projecting, proj_t=self.proj_t if self.projecting else None,
                    projecting=bool(proj.projecting) if proj is not None else self.projecting if self.proj_change else None,
                    last_capture_age=None if not self.starts else round(self.last_capture_age(), 1),
                    model=model.model_name if model else None, serial=serial.serial_number if serial else None,
                    correction=None if corr is None or not corr.success else dict(
                        has=bool(corr.has_camera_correction), t=corr.camera_correction_timestamp.sec or None),
                    overlay=cam[0] is not None, cam=cs, cam_t=cam[1] if cs else None,
                    cam_error=cam[0].message if cam[0] is not None and not cam[0].success else None)

    def health(self):
        """카메라 자체 점검 (overlay 드라이버의 /camera_health) → 성공 여부. 결과는 다음 /camera_state 답에 붙어 나온다"""
        r = self.call(Trigger, '/camera_health', Trigger.Request(), sec=30.0)
        if r is None:
            log('자체 점검 서비스가 없다 — ~/aiglass_ws 의 zivid_camera overlay 드라이버로 카메라 launch 를 띄워야 한다 (~/aiglass_ws/src/zivid_camera/OVERLAY_README.md)')
            return False
        log('자체 점검 %s' % ('끝' if r.success else '실패: %s' % r.message))
        if 'cam' in self.polls: self.polls['cam']['t'] = 0           # 다음 상태 줄에 바로 반영
        return bool(r.success)

    def last_capture_age(self):
        """드라이버의 마지막 촬영 시작으로부터 지난 초 (없으면 아주 큼)."""
        return (self.node.get_clock().now() - self.starts[-1]).nanoseconds / 1e9 if self.starts else 1e9

    def projection(self, on):
        """투사광(프로젝터 흰 화면) 켜기/끄기 → (성공, 메시지). 드라이버 서비스 /projection/start·stop (zivid-ros)."""
        if on:
            r = self.call(ProjectionResolution, '/projection/resolution', ProjectionResolution.Request(), sec=15.0)
            if not (r and r.success):
                return False, '프로젝터 해상도를 못 읽었다 (%s)' % (r.message if r else '응답 없음')
            px = bytes((255, 255, 255, 255)) * int(r.width * r.height)        # BGRA 흰 화면 = 프로젝터 LED 최대
            st = self.call(ProjectionStart, '/projection/start', ProjectionStart.Request(data=px), sec=10.0)
            self.projecting, self.proj_change = bool(st and st.success), time.time()
            if self.projecting: self.proj_t = self.proj_change
            mark_hold(self.projecting)
            return self.projecting, ('투사광 켬 (%dx%d 흰 화면)' % (r.width, r.height) if self.projecting
                                     else '투사광을 못 켰다 (%s)' % (st.message if st else '응답 없음'))
        st = self.call(Trigger, '/projection/stop', Trigger.Request())
        self.projecting, self.proj_change = False, time.time()
        if st and st.success: mark_hold(False)
        return bool(st and st.success), '투사광 끔' if st and st.success else '투사광 끄기 실패 (%s)' % (st.message if st else '응답 없음')

    def pause(self, on):
        """on: /points/xyz 를 구독해 대기 노드의 예열 유지 촬영을 멈춘다 (대기 노드는 구독자가 늘면 쉰다). off: 구독 해제 → 재개."""
        if on and self.hold_sub is None:
            self.warm = ''
            self.hold_sub = self.node.create_subscription(PointCloud2, '/points/xyz', lambda m: None, QoSProfile(
                depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST))
            # 구독이 생기면 대기 노드는 다음 차례부터 찍지 않는다 (알림 «paused» 는 다음 차례가 됐을 때에야 — 최대 30초 뒤 — 남긴다).
            # 진행 중이던 예열 유지 촬영만 끝나길 기다린 뒤 투사광을 켠다 — 그동안 드라이버가 투사광 요청에 답하지 못한다
            # (2026-10-30: 시작부터 점군까지 약 11초, 열 제한 대기 포함. 10초째에 켜려다 응답 시간 초과로 실패한 적 있음)
            t_end = time.monotonic() + 15.0
            while time.monotonic() < t_end and self.last_capture_age() < 13.0:
                EXE.spin_once(timeout_sec=0.1)
            for _ in range(10): EXE.spin_once(timeout_sec=0.05)      # 구독이 알려질 틈
        elif not on and self.hold_sub is not None:
            self.node.destroy_subscription(self.hold_sub)
            self.hold_sub = None

    def apply(self, why):
        """원하는 상태(want)로 맞춘다 — 바뀐 것만 기록에 남긴다. → 성공 여부"""
        pause, proj = self.want()
        what = '로봇 움직임' if self.robot() else '예열 중 (끝나면 투사광)' if self.mode == 'proj' and self.warming else \
            {'warm': '예열 유지', 'proj': '투사광 대기', 'off': '쉼'}[self.mode]
        changed = (self.hold_sub is not None) != pause or self.projecting != proj
        self.pause(pause)
        ok, msg = True, ''
        if proj and not self.projecting:
            ok, msg = self.projection(True)
        elif not proj and self.projecting:
            ok, msg = self.projection(False)
        if not ok: self.retry_t = time.monotonic() + 20.0
        if changed or not ok:
            log('%s: %s%s' % (why, what, ' — ' + msg if msg else '') + ('' if pause else ' (예열 유지 촬영 재개)' if changed else ''))
        return ok

    def maintain(self):
        """쉬는 동안 0.5초마다 — 로봇 움직임이 바뀌었거나, 다른 프로그램의 촬영·드라이버 재시작으로 투사광이 꺼졌으면 다시 맞춘다."""
        now = time.monotonic()
        if now < self.next_check: return
        self.next_check = now + 0.5
        robot, warming = self.robot(), self.warming
        if self.update_warming() != warming:
            self.apply('예열 %s' % ('중' if self.warming else '끝'))
            return
        if robot != self.was_robot:
            self.was_robot = robot
            self.apply('로봇 %s' % ('움직임' if robot else '멈춤 %.0f초' % args.robot_idle))
            return
        pause, proj = self.want()
        if (self.hold_sub is not None) != pause: self.apply('다시 맞춤')
        if not proj or now < self.retry_t: return
        if self.projecting:
            st = self.live.get('proj')
            other = self.starts and self.starts[-1].nanoseconds / 1e9 > self.proj_t      # 켠 뒤 누가 찍었다 (촬영이 투사광을 끈다)
            off = st and st[0] is not None and not st[0].projecting and st[1] > self.proj_t + 2
            if (other and self.last_capture_age() > 12.0) or off:
                self.projecting = False
                self.apply('투사광이 꺼져 있어 다시 켬' + (' (다른 촬영 뒤)' if other else ''))
        elif self.node.count_publishers('/points/xyz') > 0:
            self.apply('투사광 다시 켜 봄')

    def set_mode(self, mode):
        if mode not in ('warm', 'proj', 'off'): raise ValueError('모드는 warm·proj·off: %r' % mode)
        self.mode = mode
        return self.apply('대기 모드')

    def hold(self, on):
        """대시보드 로봇 실행 동안 on — 모드와 상관없이 투사광 (작업 중 찍는 모습이 보이지 않게, 온도는 유지). off: 대기 모드로. → 성공 여부"""
        self.robot_job = bool(on)
        self.was_robot = self.robot()
        return self.apply('로봇 실행 %s' % ('시작' if on else '끝'))


def mark_hold(on):
    try:
        if on: open(HOLD_MARK, 'w').write('%d\n' % os.getpid())
        elif os.path.exists(HOLD_MARK): os.remove(HOLD_MARK)
    except OSError as e:
        log('hold 표시 파일을 못 %s: %s' % ('만들었다' if on else '지웠다', e))


ZLINE = re.compile(r'^( *)(- )?([^:]+):(?: (.*))?$')


def parse_zivid(text):
    """Zivid toString (들여 쓴 'Key: value' 꼴, 목록은 '- Key:') → 중첩 dict, 값은 글 그대로 (목록 항목은 'Key#번호')"""
    root, stack = {}, [(-1, None)]
    stack[0] = (-1, root)
    for line in text.splitlines():
        m = ZLINE.match(line.rstrip())
        if not m: continue
        ind = len(m.group(1)) + (2 if m.group(2) else 0)
        key, val = m.group(3).strip(), m.group(4)
        while stack[-1][0] >= ind: stack.pop()
        cur = stack[-1][1]
        if m.group(2):
            n = sum(1 for k in cur if k.split('#')[0] == key)
            key = '%s#%d' % (key, n)
        if val is None or val == '':
            cur[key] = {}
            stack.append((ind, cur[key]))
        else:
            cur[key] = val.strip().strip('"')
    return root


L = Listener()


class FastCapture(CapturePCD):
    """CapturePCD 그대로 + 요청 «뒤에» 시작된 드라이버 촬영(대기 노드가 우리 구독을 알아채기 전에 시작한 예열 유지 촬영)이 있으면,
    설정이 같을 때 그 점군을 쓴다 — 끝나길 기다렸다 또 찍으면(밝기 제한으로 느려져) 약 7초 더 걸린다 (2026-10-29: 6.9 → 13.7초)."""

    def __init__(self, chain=None):
        super().__init__()
        self.req_time = self.get_clock().now()
        # 남길 장 촬영 설정 목록: 1개면 그 설정 1장, 2개 넘으면 차례로 찍어 two_shot.fuse 로 앞 장부터 합친다 (handle_points)
        self.chain = list(chain or [])
        if self.chain:
            self.settings_file = self.main_settings_file = self.chain[0]
            self.fill_settings_file = ''

    def handle_points(self, points_mm, frame_id):
        if len(self.chain) < 2:
            return super().handle_points(points_mm, frame_id)
        n = self.add_shot(frame_id)                        # 장마다 jig 띠로 높이 재기준한 픽셀 배열 (CapturePCD 그대로)
        if n < len(self.chain):                            # 다음 설정으로 바꿔 바로 다시 찍는다 (CapturePCD 의 2장째와 같은 방식)
            self.settings_file = self.chain[n]
            self.settings_state = None
            self.capture_started = False
            return None
        shots, self.two_shots = self.two_shots, []
        t = time.monotonic()
        fused = shots[0]
        for i, grid in enumerate(shots[1:], 2):             # 앞 장 우선, 다음 장은 아직 빈 픽셀만 (그림자 띠는 비워 둠)
            fused, st = two_shot.fuse(fused, grid)
            self.get_logger().info(
                f"Chain fusion {i}/{len(shots)} ({os.path.basename(self.chain[i - 1])}): {st['main']:,} kept, "
                f"{st['fill']:,} filled, shadow band {st['band_px']:,} px, {st['dropped']:,} dropped by neighbour check")
        self.last_raw_mm = fused.reshape(-1, 3)
        pts = self.last_raw_mm[np.isfinite(self.last_raw_mm).all(1)]
        self.save_jig_pcd(pts.astype(np.float64), frame_id, self.make_output_path(), rereference=False)
        self.get_logger().info(f"Two-shot total: {time.monotonic() - self.two_shot_t0:.1f} s "
                               f"({len(shots)} captures + fusion {time.monotonic() - t:.1f} s)")
        self.settings_file = self.main_settings_file
        return 0

    def started_after_request(self):
        return [t for t in L.starts if t >= self.req_time] if L.share else []

    def check_and_capture(self):
        st = self.started_after_request()
        # 그 촬영의 점군을 기다린다 (/capture 를 또 부르지 않음). 8초 넘게 안 오면 (구독이 늦게 맞물렸으면) 직접 찍는다
        if not self.capture_started and st and (self.get_clock().now() - st[0]).nanoseconds < 8e9:
            return
        super().check_and_capture()

    def pointcloud_callback(self, msg):
        st = self.started_after_request()
        if not self.capture_started and not self.saved and st and Time.from_msg(msg.header.stamp) > st[0]:
            self.capture_started, self.capture_time = True, st[0]
            self.get_logger().info('Using the keep-warm capture that started after the request (same settings)')
        super().pointcloud_callback(msg)


def capture_one(out, tag='', two=True, chain=None):
    """1장 찍어 out 에 쓴다 → 성공 여부. 노드는 찍을 때만 만든다 (떠 있는 동안 /points/xyz 를 구독해 대기 노드의 예열 유지 촬영을 멈추므로).
    chain = 이 장의 촬영 설정 목록 (FastCapture — 2개 넘으면 차례로 찍어 합침), 없으면 --settings (+ two 이고 --fill-settings 면 2장 합침)."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out): os.remove(out)
    CUR.update(t0=time.monotonic(), seen=set(), chain=len(chain or []))
    desc = (' + '.join(os.path.basename(f) for f in chain) + (' %d장 합침' % len(chain) if len(chain) > 1 else '')) if chain else \
        os.path.basename(settings) + (' + ' + os.path.basename(fill) + ' 2장 합침' if two and fill else '')
    log('촬영%s (ROS_DOMAIN_ID=%s, 설정 %s)' % (tag, os.environ.get('ROS_DOMAIN_ID', '0'), desc))
    node = FastCapture(chain)                              # 만들자마자 0.2초마다 드라이버를 확인하고 준비되면 찍는다
    if not chain and (not two or not fill): node.fill_settings_file = ''   # 1장만 (예열용 앞 장, 또는 --fill-settings "")
    node.filename = out
    EXE.add_node(node)
    t_end = CUR['t0'] + args.timeout + 30.0 * max(0, len(chain or []) - 2)   # 3장 합치기는 한 장(약 10~15초) 더
    try:
        while rclpy.ok() and not node.done and time.monotonic() < t_end and not CANCEL['on']:
            EXE.spin_once(timeout_sec=0.05)
    finally:
        done, rc = node.done, node.exit_code
        EXE.remove_node(node)
        node.destroy_node()
    time.sleep(0.05)                                       # 노드 기록이 [camera] 줄로 다 옮겨질 틈
    if not done and CANCEL['on']:
        log('촬영 취소 — 작업 중단 (%.1f초)' % (time.monotonic() - CUR['t0']))
        if os.path.exists(out): os.remove(out)
        return False, out
    if not done:
        log('%.0f초 안에 못 찍었다 — 카메라 드라이버(zivid_ws «1_camera_warmup» launch)가 떠 있고 ROS_DOMAIN_ID 가 같은지 확인할 것' % args.timeout)
        return False, out
    if rc != 0 or not os.path.isfile(out):
        log('촬영 실패 (CapturePCD 종료 코드 %s) — 위 기록 확인' % rc)
        return False, out
    log('저장 %.1f MB (%.1f초)' % (os.path.getsize(out) / 1e6, time.monotonic() - CUR['t0']))
    return True, out


def capture_2d(out, settings2d):
    """작업 전 2D 컬러 1장 → out (.png) 성공 여부. 3D 를 찍은 바로 뒤(투사광이 꺼진 채) capture 가 부른다.
    드라이버 /capture_2d 는 파라미터 settings_2d_file_path 의 2D 설정으로 찍어 /color/image_color(RGBA8) 에 낸다 — 구독자가 있을 때만 내므로
    구독한 뒤 부르고, 부른 뒤 시각이 찍힌 이미지만 받는다 (latched 면 예전 이미지가 먼저 온다). 대기 노드의 예열 유지 촬영(3D — 색 이미지도
    같은 토픽에 낸다)이 끼어들지 않게 그동안 /points/xyz 도 구독한다 (L.pause 는 직전 촬영 뒤 13초를 기다려서 쓰지 않음)."""
    t0 = time.monotonic()
    out = os.path.abspath(os.path.expanduser(out))
    if not os.path.isfile(settings2d or ''):
        log('2D 촬영 설정이 없다: %s' % settings2d)
        return False
    pv = ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=settings2d)
    r = L.call(SetParameters, '/zivid_camera/set_parameters', SetParameters.Request(parameters=[Parameter(name='settings_2d_file_path', value=pv)]))
    if not (r and r.results and r.results[0].successful):
        log('2D 촬영 설정을 드라이버에 못 넣었다 (%s)' % (r.results[0].reason if r and r.results else '응답 없음'))
        return False
    got = []
    qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST)
    sub = L.node.create_subscription(Image, '/color/image_color', got.append, qos)
    hold = None if L.hold_sub is not None else L.node.create_subscription(PointCloud2, '/points/xyz', lambda m: None, qos)
    img = None
    try:
        for attempt in (1, 2):
            t_end = time.monotonic() + 0.3 * attempt
            while time.monotonic() < t_end: EXE.spin_once(timeout_sec=0.02)   # 드라이버가 구독을 알아챌 틈 (모르면 이미지를 내지 않는다)
            t_req = L.node.get_clock().now()
            r = L.call(Trigger, '/capture_2d', Trigger.Request(), sec=20.0)
            if not (r and r.success):
                log('2D 촬영 실패 (%s)' % (r.message if r else '응답 없음'))
                return False
            t_end = time.monotonic() + 5.0
            while img is None and time.monotonic() < t_end:
                EXE.spin_once(timeout_sec=0.05)
                img = next((m for m in got if Time.from_msg(m.header.stamp) >= t_req), None)
            if img is not None: break
            log('2D 이미지가 오지 않았다 — 한 번 더 찍는다')
    finally:
        L.node.destroy_subscription(sub)
        if hold is not None: L.node.destroy_subscription(hold)
    if img is None:
        log('2D 촬영은 됐지만 이미지를 받지 못했다')
        return False
    enc = img.encoding.lower()
    if enc not in ('rgba8', 'bgra8', 'rgb8', 'bgr8'):
        log('2D 이미지 형식을 모른다: %s' % img.encoding)
        return False
    ch = 4 if enc.endswith('a8') else 3
    a = np.frombuffer(img.data, np.uint8).reshape(img.height, img.step)[:, :img.width * ch].reshape(img.height, img.width, ch)[:, :, :3]
    if enc.startswith('bgr'): a = a[:, :, ::-1]
    from PIL import Image as PILImage                     # sensor_msgs 의 Image 와 이름이 겹친다
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + '.tmp'
    PILImage.fromarray(np.ascontiguousarray(a), 'RGB').save(tmp, format='PNG', compress_level=3)   # 2448x2048 약 0.7초
    os.replace(tmp, out)
    log('2D 저장 %.1f MB %dx%d (%.1f초) %s' % (os.path.getsize(out) / 1e6, img.width, img.height, time.monotonic() - t0, os.path.basename(out)))
    return True


def capture2d_only(out, settings2d):
    """2D 컬러 1장만 → (성공, out) (2026-11-05 사용자 «2D 노출 등을 조절하며 찍어 시험» — 대시보드 개발자 모드 2D 시험 촬영).
    투사광이 켜져 있으면 찍는 동안 끄고, 끝나면 대기 모드대로 (capture 와 같음). 3D 는 찍지 않는다."""
    out = os.path.abspath(os.path.expanduser(out))
    if L.projecting: log(L.projection(False)[1] + ' (2D 촬영 동안)')
    ok = False
    try:
        ok = capture_2d(out, settings2d)
    except Exception as e:
        log('2D 촬영 오류: %s: %s' % (type(e).__name__, e))
    finally:
        if args.serve: L.apply('2D 촬영 끝')
    return ok, out


def capture(out, shots=1, chain=None, image2d=None, settings2d=None):
    """shots 장을 연속으로 찍고 마지막 장만 out 에 남긴다 → (성공, out). 앞 장들은 투사광·예열 유지 상태의 카메라를 촬영(부스트 밝기)
    상태로 되돌리는 용도라 지운다 (두 번째 장부터는 밝기 제한(duty cycle 50%)으로 한 장에 약 7초 더). 투사광이 켜져 있으면 찍는 동안 끄고,
    끝나면 대기 모드대로 (투사광 모드·로봇 움직임이면 다시 켠다). chain = 남길 장 촬영 설정 목록 (예열용 앞 장은 그 첫 설정 1장).
    image2d = 3D 를 저장했으면 바로 뒤에 2D 컬러 1장을 이 PNG 로 (settings2d 설정, capture_2d — 실패해도 3D 결과는 그대로)."""
    out = os.path.abspath(os.path.expanduser(out))
    if not out.lower().endswith('.pcd'): out += '.pcd'
    shots = max(1, int(shots or 1))
    if L.projecting: log(L.projection(False)[1] + ' (촬영 동안)')
    ok = False
    try:
        for i in range(shots):
            if CANCEL['on']:                               # 촬영 취소: 남은 장은 찍지 않는다 (예열용 앞 장이 성공했어도 남길 장이 없으니 실패)
                ok = False
                break
            last = i == shots - 1
            fn = out if last else out[:-4] + '_warm%d.pcd' % (i + 1)
            ok, _ = capture_one(fn, ' %d/%d' % (i + 1, shots) if shots > 1 else '', two=last,   # 예열용 앞 장은 1장만, 남길 장만 합침
                                chain=(chain if last else chain[:1]) if chain else None)
            if not last:
                if os.path.exists(fn): os.remove(fn)
                if not ok and not CANCEL['on']: log('예열용 %d번째 장은 실패 — 그래도 다음 장을 찍는다' % (i + 1))
        if ok and image2d and not CANCEL['on']:
            try:
                capture_2d(image2d, settings2d)
            except Exception as e:                         # 2D 는 기록용 — 3D 촬영 결과는 그대로
                log('2D 촬영 오류: %s: %s' % (type(e).__name__, e))
    finally:
        if args.serve: L.apply('촬영 끝')
    return ok, out


try:
    # 드라이버를 미리 찾아 둔다 (첫 장의 DDS 발견 약 4초를 아낌). /points/xyz 를 구독하지 않으니 예열 유지 촬영은 그대로
    t_end = time.monotonic() + 15
    while time.monotonic() < t_end and not (L.node.count_publishers('/points/xyz') and L.node.count_subscribers('/points/xyz')):
        EXE.spin_once(timeout_sec=0.1)
    found = L.node.count_publishers('/points/xyz') > 0
    L.check_share()
    if args.serve: L.update_warming()
    st = L.call(ProjectionStatus, '/projection/status', ProjectionStatus.Request(), sec=3.0)
    if st and st.projecting and args.serve and L.want()[1]:  # 투사광 모드면 켜진 것을 그대로 이어 쓴다 (껐다 켜지 않게)
        L.projecting, L.proj_t = True, time.time()
        mark_hold(True)
        log('투사광이 켜져 있다 — 대기 모드가 투사광이라 그대로 쓴다')
    elif st and st.projecting and os.path.exists(HOLD_MARK):  # 지난번 도우미가 죽으며 남긴 투사광
        log('투사광이 켜진 채였다 (지난번 도우미가 남긴 것) — %s' % L.projection(False)[1])
    elif st and st.projecting:
        log('투사광이 켜져 있다 — 우리가 켠 것이 아니라 그대로 둔다 (다른 프로그램의 실험 등)')
    elif os.path.exists(HOLD_MARK): mark_hold(False)
    if not args.serve:
        ok, out = capture(args.out, args.shots, chain_arg or None)
        if ok: print('saved: %s' % out, flush=True)
        sys.exit(0 if ok else 1)
    if found: L.apply('시작')
    log('카메라 드라이버 %s%s · 대기 (줄마다 {"out": 경로})' % ('찾음' if found else '아직 없음', ' · 예열 유지 촬영 설정 같음' if L.share else ''))
    fd, buf, next_state = sys.stdin.fileno(), b'', 0.0
    while rclpy.ok():
        # 요청 줄을 기다리는 동안 /rosout 을 받고, args.state_every 마다 상태 한 줄
        if not select.select([fd], [], [], 0)[0]:
            EXE.spin_once(timeout_sec=0.1)
            try: L.maintain()
            except Exception as e: log('대기 모드 맞추기 오류: %s: %s' % (type(e).__name__, e)); L.retry_t = time.monotonic() + 20.0
            if time.monotonic() >= next_state:
                try: print('state ' + json.dumps(L.status(), ensure_ascii=False), flush=True)
                except Exception as e: log('상태 읽기 오류: %s: %s' % (type(e).__name__, e))
                next_state = time.monotonic() + args.state_every
            continue
        chunk = os.read(fd, 65536)
        if not chunk: break                                # 대시보드가 끝남
        buf += chunk
        while b'\n' in buf:
            line, buf = buf.split(b'\n', 1)
            line = line.decode('utf-8', 'replace')
            if not line.strip(): continue
            kind, ok, out = 'done', False, ''
            try:
                req = json.loads(line)
                if 'hold' in req:
                    kind, out = 'hold', 'on' if req['hold'] else 'off'
                    ok = L.hold(bool(req['hold']))
                elif 'mode' in req:
                    kind, out = 'mode', str(req['mode'])
                    ok = L.set_mode(req['mode'])
                elif 'health' in req:
                    kind = 'health'
                    ok = L.health()
                elif 'only2d' in req:                      # 2D 한 장만 (설정 파일 settings2d) — 답 'done <0|1> <png>'
                    CANCEL['on'] = False
                    ok, out = capture2d_only(req['only2d'], req.get('settings2d'))
                else:
                    ch = [cfg(str(f)) for f in (req.get('chain') or [])]
                    miss = [f for f in ch if not os.path.isfile(f)]
                    if miss: raise FileNotFoundError('촬영 설정이 없다: %s' % ', '.join(miss))
                    CANCEL['on'] = False                   # 새 촬영 요청 — 지난 요청 뒤에 늦게 온 취소 신호는 버린다
                    ok, out = capture(req['out'], req.get('shots', args.shots), ch or chain_arg or None,
                                      image2d=req.get('image2d'), settings2d=req.get('settings2d'))
            except Exception as e:                         # 요청 하나가 잘못돼도 계속 떠 있는다
                log('%s 오류: %s: %s' % ({'hold': 'hold', 'health': '자체 점검', 'mode': '대기 모드'}.get(kind, '촬영'), type(e).__name__, e))
            print('%s %d %s' % (kind, 0 if ok else 1, out), flush=True)
            next_state = time.monotonic() + 1.0            # 요청 뒤 상태를 곧 다시
finally:
    if rclpy.ok():
        if L.projecting:                                   # 끝날 때 투사광을 남기지 않는다 (관리할 도우미가 없으니 대기 노드의 예열 유지로)
            try: L.projection(False)
            except Exception: pass
        rclpy.shutdown()
