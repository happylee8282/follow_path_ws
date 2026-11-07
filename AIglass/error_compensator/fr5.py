# -*- coding: utf-8 -*-
"""대시보드 «FR5» 화면 — 다리 도우미(fr5_bridge.py) 관리, URDF → 화면용 모델, 상태 판정 (2026-11-01).

상태 판정 (status) — 위에서부터 처음 맞는 것:
  bridge      다리 도우미가 2초 넘게 상태를 안 보냄 (ROS 환경·도우미 문제)
  nodriver    로봇 드라이버(demo_gripper) 프로세스가 없다
  estop       /fr5/estop_released = false (제어가 떠 있을 때 하드웨어가 보냄) 또는 복구 감시 estop(emg) = 1
  ok          estop_released = true · robot_enabled = true (제어 떠 있음, 활성화)
  disabled    제어는 떠 있는데 robot_enabled = false
  recover     제어가 내려갔고 복구 감시가 «복구 가능» (E-stop 풀림·오류 없음) — «활성화» 로 복구
  down        제어가 내려갔고 복구 감시가 제어박스 상태를 읽음 (reboot 알람·오류 코드는 detail)
  unreachable 제어가 내려갔고 제어박스 XML-RPC 포트(20003)가 닫혀 있다 (드라이버 유무보다 먼저) — 웹(80)이 응답하면 «로봇 서비스 꺼짐», 아니면 «전원·네트워크».
              2026-11-01 17:59 E-stop 시험 뒤 1시간 넘게 웹만 열리고 20003·20004 가 닫혀 로봇 드라이버·복구 감시·토출 노드가 모두 연결 못 함
  unknown     그 밖
ok·disabled 는 제어가 떠 있을 때만 — 복구 감시(ros2_cmd_server recovery_only)도 /fr5/estop_released·robot_enabled 를 보내므로 그 동안(복구 감시 feedback_fresh)은 제어가 내려간 것으로 본다.

칩 값 (seen, 2026-11-01): 지금 못 읽는 E-stop·활성화·디스펜서·토출 차단은 «모름» 대신 마지막으로 받은 값 + 그 시각 + 지금 못 읽는 이유
(상태 도우미 멈춤 → 제어박스 로봇 서비스 꺼짐/전원·네트워크 → 드라이버 꺼짐 → 복구 감시 신호 없음; 디스펜서는 노드 꺼짐 먼저).
토출 차단(dispense_node, E-stop 때만 걸림·latched)의 시각도 E-stop 마지막 값으로 쓴다 — 대시보드를 다시 띄운 뒤에도 남는다.
"""
import os, json, time, socket, threading, subprocess, collections
import math
import xml.etree.ElementTree as ET

CONTROLLER_IP = '192.168.58.2'
RPC_PORT = 20003
JOINTS = ('j1', 'j2', 'j3', 'j4', 'j5', 'j6')
HERE = os.path.dirname(os.path.abspath(__file__))


class Bridge:
    """fr5_bridge.py --serve 를 ROS 환경(bash 로 setup.bash source)에서 띄우고 상태 줄·답 줄을 받는다."""

    def __init__(self, ros_setup, domain='119'):
        self.ros_setup, self.domain = ros_setup, str(domain)
        self.proc, self.lock, self.state, self.state_at = None, threading.Lock(), None, 0.0
        self.waiting, self.seq, self.log = {}, 0, collections.deque(maxlen=200)

    def start(self):
        if self.proc and self.proc.poll() is None: return
        sh = ('source "$1" >/dev/null 2>&1 || { echo "reply {\\"ok\\": false, \\"message\\": \\"ROS 2 setup 을 못 읽었다: $1\\"}"; exit 1; }; '
              'shift; exec python3 -u "$@"')
        env = dict(os.environ, ROS_DOMAIN_ID=self.domain, PYTHONUNBUFFERED='1')
        self.proc = subprocess.Popen(['bash', '-c', sh, 'fr5_bridge', self.ros_setup, os.path.join(HERE, 'fr5_bridge.py'), '--serve'],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        threading.Thread(target=self.reader, args=(self.proc,), daemon=True).start()

    def reader(self, proc):
        for line in proc.stdout:
            line = line.rstrip('\n')
            if line.startswith('state '):
                try: d = json.loads(line[6:])
                except ValueError: continue
                with self.lock: self.state, self.state_at = d, time.monotonic()
            elif line.startswith('reply '):
                try: d = json.loads(line[6:])
                except ValueError: continue
                w = self.waiting.get(d.get('id'))
                if w: w[1].update(d); w[0].set()
                self.log.append('%s %s' % (time.strftime('%H:%M:%S'), line[6:]))
            elif line.strip():
                self.log.append('%s %s' % (time.strftime('%H:%M:%S'), line))
        for ev, _ in list(self.waiting.values()): ev.set()   # 도우미가 죽었다 → 기다리던 요청은 실패

    def latest(self):
        """(상태, 받은 지 몇 초) — 아직 없으면 (None, inf). 도우미가 죽었으면 다시 띄운다."""
        self.start()
        with self.lock:
            return self.state, (time.monotonic() - self.state_at) if self.state else math.inf

    def request(self, cmd, timeout=8.0):
        self.start()
        with self.lock:
            self.seq += 1
            rid = self.seq
        ev, res = threading.Event(), {}
        self.waiting[rid] = (ev, res)
        try:
            self.proc.stdin.write(json.dumps(dict(id=rid, cmd=cmd)) + '\n')
            self.proc.stdin.flush()
            if not ev.wait(timeout): return dict(ok=False, message='다리 도우미가 %.0f초 안에 답하지 않았다' % timeout)
            return res or dict(ok=False, message='다리 도우미가 끝났다')
        except (OSError, ValueError) as e:
            return dict(ok=False, message='다리 도우미에 못 보냈다: %s' % e)
        finally:
            self.waiting.pop(rid, None)


_REACH = {}


def controller_reachable(ip=CONTROLLER_IP, port=RPC_PORT, every=15.0):
    """제어박스 그 포트에 TCP 연결이 되나 (포트마다 15초 캐시, 연결만 하고 바로 닫음 — 요청은 보내지 않는다).
    status() 는 드라이버·복구 감시가 제어박스를 읽고 있을 때는 부르지 않는다: 2026-11-01 제어박스 명령 서비스(20003)가 ServoJ 중 -4 로 죽었을 때
    (17:59·19:28) PC → 20003 짧은 연결이 초당 약 12개(드라이버 SDK·토출 노드)였고 제어박스가 닫지 않아 반쯤 닫힌 연결이 ~120개 쌓여 있었다.
    처음 판은 2초마다 여기서도 빈 연결을 열었다 — 원인은 확정 못 했지만 더 보태지 않는다."""
    t, ok = _REACH.get(port, (0.0, None))
    if time.monotonic() - t < every: return ok
    try:
        with socket.create_connection((ip, port), timeout=0.4): ok = True
    except OSError:
        ok = False
    _REACH[port] = (time.monotonic(), ok)
    return ok


def _seen(now, last, why):
    """화면 칩 한 칸 — 지금 읽은 값이 있으면 그것, 없으면 «모름» 대신 마지막으로 받은 값·몇 초 전·지금 못 읽는 이유 (2026-11-01).
    now = 지금 값 (None = 못 읽음), last = [(값, 몇 초 전), …] 중 가장 최근 것."""
    if now is not None: return dict(v=now, live=True)
    last = min((x for x in last if x[0] is not None), key=lambda x: x[1], default=None)
    return dict(v=last[0], live=False, ago=last[1], why=why) if last else dict(v=None, live=False, why=why)


def status(st, age, procs):
    """다리 상태 + 로봇 프로세스(robot_exec.processes) → {level, text, hint, flags…, seen}. 판정 순서는 머리말.
    seen = 칩에 보일 E-stop·활성화·디스펜서·토출 차단 값 (_seen) + control (제어가 내려간 이유)."""
    stale = age > 2.0                       # 다리 도우미가 멈췄으면 그 마지막 상태 줄의 값도 지금 값이 아니다
    late = age if math.isfinite(age) else 0.0
    g = lambda k: (st or {}).get(k) or {}
    er, en, rec, il, js, dp = g('estop_released'), g('enabled'), g('recovery'), g('interlock'), g('joints'), g('dispense')
    er_ok, en_ok, rec_ok = not stale and er.get('age', 9) < 1.0, not stale and en.get('age', 9) < 1.0, not stale and rec.get('age', 9) < 2.5
    # 복구 감시(ros2_cmd_server recovery_only)가 제어박스를 읽는 동안은 /fr5/estop_released·robot_enabled 를 복구 감시가 보낸다 — 제어(ros2_control)는 내려가 있다
    monitor = bool(rec_ok and rec.get('feedback_fresh'))
    ctl = er_ok and not monitor
    reach = True if er_ok or monitor else controller_reachable()   # 드라이버·복구 감시가 제어박스를 읽고 있으면 따로 접속하지 않는다
    web = None if reach else controller_reachable(port=80)
    out = dict(controller_reachable=reach, controller_web=web, joints_fresh=not stale and js.get('age', 9) < 0.5, control_running=ctl,
               estop_released=er.get('v') if er_ok else None, enabled=en.get('v') if en_ok else None,
               recovery=rec if rec_ok else None, interlock=il or None, dispense=dp.get('v'), drivers=len((procs or {}).get('stack', [])))
    why = ('상태 도우미 응답 없음' if stale else ('제어박스 로봇 서비스 꺼짐' if web else '제어박스 전원·네트워크 끊김') if not reach else
           '로봇 드라이버 꺼짐' if not out['drivers'] else '복구 감시 신호 없음')
    pubs = (st or {}).get('dispense_publishers')                    # 디스펜서 노드가 떠 있나 (None = 예전 다리, 떠 있다고 본다)
    dwhy = '디스펜서 노드 꺼짐 (dispense.service)' if pubs == 0 and not stale else why
    node_ok = pubs != 0 and not stale
    trip = [(False, time.time() - il['since'])] if il.get('estop') and il.get('since') else []   # 토출 차단은 E-stop 때만 걸린다 — 그때 눌려 있었다
    last = lambda d: [(d.get('v'), d.get('age', 0) + late)]
    out['seen'] = dict(
        estop_released=_seen(er.get('v') if er_ok else (rec['estop'] == 0) if rec_ok and rec.get('estop') is not None else None, last(er) + trip, why),
        enabled=_seen(en.get('v') if en_ok else None, last(en), why),
        dispense=_seen(dp.get('v') if node_ok and reach else None, last(dp), dwhy),        # 제어박스에 마지막으로 보낸 값 — 제어박스가 안 받으면 지금 값은 모른다
        interlock=_seen(il.get('estop') if node_ok and il else None, [(il.get('estop'), il.get('age', 0) + late)], dwhy),
        control=None if ctl else '복구 감시가 제어박스를 읽는 중' if monitor else why)
    if stale:
        return dict(out, level='bridge', text='상태 도우미 응답 없음', hint='대시보드 기록(dashboard.log)의 fr5_bridge 줄 확인')
    if not reach and not er_ok:            # 제어박스 로봇 서비스가 안 떠 있으면 드라이버가 있든 없든 그것부터 (2026-11-01 17:59~ 이랬다)
        return dict(out, level='unreachable', text='제어박스 응답 없음' + (' (로봇 서비스 꺼짐)' if web else ' (전원·네트워크)'),
                    hint=('제어박스는 켜져 있는데(웹 80 응답) 로봇 제어 서비스(XML-RPC 20003·상태 20004)가 안 떠 있다 — E-stop·안전 입력 해제 확인, '
                          '제어박스 화면(http://%s/index.html·티치 펜던트)의 알람 확인, 안 되면 제어박스 전원을 껐다 켠다. 그 뒤 로봇 드라이버를 다시 띄울 것' % CONTROLLER_IP)
                    if web else '제어박스(%s)가 ping·웹에도 응답하지 않는다 — 전원·랜선 확인' % CONTROLLER_IP)
    if not out['drivers']:
        return dict(out, level='nodriver', text='로봇 드라이버 꺼짐', hint='demo_gripper.launch.py mode:=real 을 띄울 것')
    if (er_ok and er.get('v') is False) or (rec_ok and rec.get('estop') == 1):
        auto = rec_ok and rec.get('auto_recovery')     # demo_gripper estop_auto_recovery (11-03~ 기본 켬)
        return dict(out, level='estop', text='E-stop 눌림',
                    hint='주변을 확인하고 E-stop 을 풀면 자동으로 복구 (오류 초기화 → 활성화 → 제어 다시 시작), 안 되면 «활성화»' if auto
                    else '주변을 확인하고 E-stop 을 푼 뒤 «활성화» (복구 한 번)')
    if ctl and er.get('v') and en_ok and en.get('v'):
        return dict(out, level='ok', text='정상 · 활성화', hint='')
    if ctl and er.get('v') and en_ok and en.get('v') is False:
        return dict(out, level='disabled', text='활성화 꺼짐', hint='제어박스 화면에서 활성화하거나 드라이버를 다시 띄울 것')
    if rec_ok and rec.get('ready'):
        return dict(out, level='recover', text='E-stop 풀림 · 복구 대기', hint='«활성화» 를 누르면 오류 초기화 → 활성화 → 제어 다시 시작')
    if rec_ok and rec.get('feedback_fresh'):
        why = ('제어박스가 재부팅을 요구' if rec.get('reboot_alarm') else
               '오류 %s/%s' % (rec.get('main_error_code'), rec.get('sub_error_code')) if rec.get('main_error_code') or rec.get('sub_error_code') else
               '자동 모드 아님 (mode %s)' % rec.get('robot_mode') if rec.get('robot_mode') else '활성화 꺼짐' if rec.get('enabled') is False else '')
        return dict(out, level='down', text='제어 내려감' + (' · ' + why if why else ''), hint=rec.get('message') or '«활성화» 로 복구 시도')
    return dict(out, level='unknown', text='제어 내려감 · 상태 모름', hint='로봇 드라이버 터미널의 복구 안내 확인')


def _xyz(s):
    return [float(v) for v in (s or '0 0 0').split()]


def _visuals(link, mats):
    """URDF <link> 의 <visual> 들 → [{type: mesh|box|cylinder|sphere, mesh|size|radius·length, xyz, rpy, color(rgb 0~1 또는 None), name}]."""
    out = []
    for vis in link.findall('visual'):
        geo, o, m = vis.find('geometry'), vis.find('origin'), vis.find('material')
        if geo is None or not len(geo): continue
        g = geo[0]
        col = None
        if m is not None:
            c = m.find('color')
            col = _xyz(c.get('rgba'))[:3] if c is not None else mats.get(m.get('name'))
        d = dict(type=g.tag, name=vis.get('name'), xyz=_xyz(o.get('xyz')) if o is not None else [0, 0, 0],
                 rpy=_xyz(o.get('rpy')) if o is not None else [0, 0, 0], color=col)
        if g.tag == 'mesh': d['mesh'] = os.path.basename(g.get('filename'))
        elif g.tag == 'box': d['size'] = _xyz(g.get('size'))
        elif g.tag == 'cylinder': d.update(radius=float(g.get('radius')), length=float(g.get('length')))
        elif g.tag == 'sphere': d['radius'] = float(g.get('radius'))
        else: continue
        out.append(d)
    return out


def model(desc_dir, init_set_file=None, tool_urdf=None):
    """팔 fairino_description/urdf/fairino5_v6.urdf + 디스펜서 tool_urdf (fairino5_v6_moveit2_config/urdf/fr5_dispenser_tool.urdf — 실제 로봇 설명
    fairino5_v6_with_dispenser.urdf.xacro 와 같은 조합, wrist3_link 에 고정) → {links:[{name, visuals}], joints:[{name, type, parent, child, xyz, rpy, axis, lower, upper}],
    home, tcp, nozzle}. 메시는 /fr5/mesh/<파일> (STL, 미터). 좌표 = 로봇 base_link (demo_gripper base_yaw_deg 0 일 때 FR5 원래 베이스와 같음)."""
    links, joints = [], []
    for fn in [os.path.join(desc_dir, 'urdf', 'fairino5_v6.urdf')] + ([tool_urdf] if tool_urdf and os.path.isfile(tool_urdf) else []):
        root = ET.parse(fn).getroot()
        mats = {mm.get('name'): _xyz(mm.find('color').get('rgba'))[:3] for mm in root.findall('material') if mm.find('color') is not None}
        for ln in root.findall('link'):
            links.append(dict(name=ln.get('name'), visuals=_visuals(ln, mats)))
        for j in root.findall('joint'):
            o, ax, lim = j.find('origin'), j.find('axis'), j.find('limit')
            joints.append(dict(name=j.get('name'), type=j.get('type'), parent=j.find('parent').get('link'), child=j.find('child').get('link'),
                               xyz=_xyz(o.get('xyz')) if o is not None else [0, 0, 0], rpy=_xyz(o.get('rpy')) if o is not None else [0, 0, 0],
                               axis=_xyz(ax.get('xyz')) if ax is not None else [0, 0, 1],
                               lower=float(lim.get('lower')) if lim is not None and lim.get('lower') else -math.pi,
                               upper=float(lim.get('upper')) if lim is not None and lim.get('upper') else math.pi))
    names = {l['name'] for l in links}
    home = None
    try:
        import yaml
        with open(init_set_file, encoding='utf-8') as f: d = yaml.safe_load(f) or {}
        rad = d.get('joint_positions_rad') or {}
        if all(k in rad for k in JOINTS): home = [float(rad[k]) for k in JOINTS]
    except Exception:
        pass
    return dict(links=links, joints=joints, home=home, home_file=init_set_file, tool_urdf=tool_urdf if tool_urdf and os.path.isfile(tool_urdf) else None,
                tcp='dispenser_tcp' if 'dispenser_tcp' in names else None, nozzle='nozzle_mount' if 'nozzle_mount' in names else None)


def meshes(m):
    """모델이 쓰는 STL 파일 이름들 (/fr5/mesh/ 허용 목록)."""
    return {v['mesh'] for l in m['links'] for v in l['visuals'] if v.get('mesh')}
