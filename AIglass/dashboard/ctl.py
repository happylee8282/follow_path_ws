"""ctl.py — 화면에서 오는 장비 조작 (serve.py 의 POST /api/ctl/*). 모두 오래 걸리는 일은 스레드로 돌리고 진행은 state() 로 알린다.
장비 쪽 일(촬영·정합·승인·검증·로봇 실행·FR5·카메라)은 같은 프로세스의 engine.py 를 직접 부른다 (2026-11-05 — 예전에는 8770 서버를 HTTP 로).

  POST /api/ctl/restart        {"dev": "camera" | "robot"}
      tmux 세션 aiglass 의 그 창에서 도는 드라이버 launch 를 끄고 (SIGINT → 30초 뒤 SIGTERM → 10초 뒤 SIGKILL, launch 의 자식까지)
      ~/aiglass_ws/autostart.sh camera|robot 으로 다시 띄운 뒤, 엔진(FR5 다리·카메라 상태)에서 드라이버가 다시 보일 때까지 기다린다.
      작업(연속 작업·로봇 작업·토출 테스트)이 돌고 있으면 하지 않는다. 로봇은 움직이거나 토출 중이어도 하지 않는다.
  POST /api/ctl/robot-mode     {"mode": "auto" | "manual"}   (2026-11-06 사용자 «장비 상태에서 로봇팔 수동 조작 · 자동 조작, 기본 자동, 수동이면 드라이버 종료»)
      manual = 로봇 드라이버 launch 를 끈다 (다시 시작의 끄기 단계와 같음 — 티치 펜던트·FR5 화면으로 움직이려고). 다시 띄우지 않는다.
      auto   = 드라이버를 다시 띄운다 (다시 시작과 같음). 모드는 SSD robot_mode.json 에 — PC 를 다시 켜면 autostart 가 드라이버를 띄우므로 자동.
      수동 조작 중에는 작업 · 토출 테스트 · 홈 복귀 · 활성화 · 드라이버 다시 시작을 받지 않는다. 본딩 토출(퍼지)은 따로 막지 않지만
      드라이버가 꺼질 때 /fr5/estop_released=false 를 내서 디스펜서 토출 차단(interlock)이 걸린 채라 사실상 안 된다 (11-06 실장비 — 자동으로 돌아오면 풀림).
  POST /api/ctl/dispense-test  {}
      engine.fr5_post('/api/fr5/test') = path_div/dispense_test_path.csv (알루미늄 판 위 직선 120 mm) 를
      MoveIt 계획 → 실행 전 검사 → 토출하며 실행. 막는 조건(로봇 상태·다른 작업)은 엔진이 검사한다.
      속도 = 작업 설정 test_speed (mm/s, POST /api/ctl/settings 로 바꿈) → 엔진이 속도만 바꾼 label 사본으로 실행 (engine.test_label_copy).
  POST /api/ctl/stop           {}
      engine.fr5_post('/api/fr5/stop') (로봇 작업 프로세스 그룹 정지 · 토출 OFF · 동작 목표 취소). 조건 없이 늘 보낸다. 본딩 토출도 멈춘다.
  POST /api/ctl/purge          {"seconds": 1~600}
      본딩 토출 (퍼지, 로봇은 안 움직임): tools/purge.py 를 ROS 환경으로 띄워 /dispense/set 로 켜고 /dispense/cmd true 를 10 Hz 로 보낸 뒤 끈다.
      디스펜서 노드는 true 가 0.5초 끊기면 스스로 끄고, E-stop 이면 켜기를 거절한다.
      로봇 작업(연속 작업·실행기·토출 테스트)이 돌고 있거나, 이미 토출 중이거나, E-stop 차단이면 하지 않는다.
  POST /api/ctl/purge-stop     {}   본딩 토출 멈춤 (도우미에 SIGINT → 끔, 4초 안에 안 끝나면 SIGKILL — 노드가 0.5초 안에 끔)

serve.py 가 받는 POST 는 같은 검사(Host · Origin · 전용 머리 · 같은 네트워크)를 거친 것만 여기로 온다 (serve.py post_ok).
"""
import hashlib
import hmac
import json
import os
import re
import signal
import subprocess
import threading
import time

import engine as E
from logbook import LOG_DIR, log

AUTOSTART = '/home/jet/aiglass_ws/autostart.sh'
SESSION = 'aiglass'
HOME = os.path.expanduser('~')
ROS_SETUP = '/opt/ros/humble/setup.bash'
FASTDDS_XML = '/home/jet/aiglass_ws/fastdds_discovery.xml'
ROS_DOMAIN_ID = os.environ.get('AIGLASS_ROS_DOMAIN_ID', '119')
PURGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tools', 'purge.py')
DEV = {
    'robot': dict(window='robot', index=0, pattern='demo_gripper.launch.py', name='로봇 드라이버', up_timeout=150),
    'camera': dict(window='camera', index=1, pattern='1_camera_warmup_fast.launch.py', name='카메라 드라이버', up_timeout=120),
}


class CtlError(Exception):
    """화면에 그대로 보여 줄 거절 이유 (409)."""


def call(fn, *a):
    """엔진 함수 → JSON 사본 (예전 8770 응답과 같은 모양). 엔진이 거절하면(ValueError · RuntimeError 등) 그 이유로 CtlError."""
    try:
        return E.jcopy(fn(*a))
    except CtlError:
        raise
    except (ValueError, RuntimeError) as e:
        raise CtlError(str(e))
    except Exception as e:
        raise CtlError('%s: %s' % (type(e).__name__, e))


# ------------------------------------------------------------------ 프로세스 (/proc)
def procs():
    out = {}
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            with open('/proc/%s/cmdline' % pid, 'rb') as f:
                cmd = f.read().replace(b'\0', b' ').decode('utf-8', 'replace').strip()
            with open('/proc/%s/stat' % pid) as f:
                rest = f.read().rsplit(')', 1)[1].split()
            out[int(pid)] = (int(rest[1]), rest[0], cmd)          # ppid, 상태, 명령
        except (OSError, ValueError, IndexError):
            continue
    return out


def tree_of(roots, P):
    kids = {}
    for pid, (pp, _, _) in P.items():
        kids.setdefault(pp, []).append(pid)
    out, todo = set(), list(roots)
    while todo:
        p = todo.pop()
        if p in out:
            continue
        out.add(p)
        todo.extend(kids.get(p, []))
    return out


def alive(pids):
    P = procs()
    return [p for p in pids if p in P and P[p][1] != 'Z']


def signal_all(pids, sig):
    for p in pids:
        try:
            os.kill(p, sig)
        except (ProcessLookupError, PermissionError):
            pass


def wait_gone(pids, timeout):
    end = time.time() + timeout
    while time.time() < end:
        if not alive(pids):
            return True
        time.sleep(0.5)
    return not alive(pids)


def tmux(*a):
    return subprocess.run(['tmux'] + list(a), capture_output=True, text=True, timeout=10)


def launch_pids(d, P=None):
    """그 드라이버의 «ros2 launch …» 프로세스 (이 사용자 것만)."""
    P = procs() if P is None else P
    uid = os.getuid()
    out = []
    for pid, (_, st, cmd) in P.items():
        if d['pattern'] in cmd and ' launch ' in ' %s ' % cmd and st != 'Z':
            try:
                if os.stat('/proc/%d' % pid).st_uid == uid:
                    out.append(pid)
            except OSError:
                pass
    return out


class Control:
    def __init__(self):
        self.lock = threading.Lock()
        self.restarts = {}          # dev → {phase, started, ended, msg, ok}
        self.test = None            # 마지막 토출 테스트 {id, started, state, rc, status, ended, msg, tail}
        self.purge_st = None        # 마지막 본딩 토출 {state: starting|on|done|stopped|failed, seconds, started, on_at, ended, el, msg}
        self._purge_proc = None
        self.job = None             # 본딩 순서 작업 {id, parts, idx, state: running|paused|failed|stopped|done|canceled, autos[], cur_auto, …}
        self.home = None            # 마지막 홈 복귀 {id, started, state: running|done|failed, ended, status, reset, job} (2026-11-05)
        self.settings = self.load_settings()
        self.nz = self.load_nz()        # 오늘 노즐·압력 바꾼 기록 (작업 화면 «노즐·압력 기록» 표 · SSD logs/nozzle_pressure.jsonl)
        self.camchk = None          # 마지막 «현재 상태 촬영» (3D + 2D) {id, state: running|done|failed, started, ended, pcd, img, msg, tail}
        self.cam2d = None           # 마지막 2D 시험 촬영 {id, state, started, ended, img, vals, msg, tail}
        self.pin_tries = 0          # 개발자 비밀번호 연속 오류 수 (5번이면 30초 잠금 — 화면과 같은 규칙, 서버가 센다)
        self.pin_until = 0.0        # 이 시각까지 비밀번호 확인 안 받음
        self.rmode = load_rmode()   # 로봇팔 조작 모드 {mode: auto|manual, since, who} (2026-11-06)
        self._rmode_chk = 0.0       # 수동인데 드라이버가 떠 있나 마지막으로 본 때 (state 에서 5초마다)

    def state(self):
        self.rmode_sync()
        with self.lock:
            job = None
            if self.job:
                job = {k: v for k, v in self.job.items() if k not in ('stop', 'resume_next')}
                job['autos'] = [dict(a) for a in self.job['autos']]
                job['stopping'] = bool(self.job.get('stop'))
            return dict(restart={k: dict(v) for k, v in self.restarts.items()}, test=dict(self.test) if self.test else None,
                        home=dict(self.home) if self.home else None,
                        purge=dict(self.purge_st) if self.purge_st else None, settings=dict(self.settings), job=job,
                        nz=[dict(r) for r in self.nz if r.get('ts', 0) >= _day0()],
                        cam=dict(check=dict(self.camchk) if self.camchk else None, test2d=dict(self.cam2d) if self.cam2d else None, s2d=self.s2d_saved()),
                        pin=pin_info(), robot_mode=self.rmode_info())

    # -------------------------------------------------------------- 개발자 모드 비밀번호 (2026-11-06 사용자 «비밀번호 바꾸는 곳이 필요»)
    #   전에는 화면 파일(dc/Debug.dc.html)에 1234 가 박혀 브라우저 안에서만 확인했다. 이제 서버가 확인하고 SSD 에 해시(PBKDF2)로 둔다
    #   (저장한 적이 없으면 처음 비밀번호 1234). 화면 잠금일 뿐 — 조작 API 자체에는 인증이 없다 (README «조작»).
    def dev_pin(self, pin, who):
        """비밀번호 확인 → {ok, tries, locked, wait}. 5번 틀리면 30초 동안 확인 안 받음."""
        now = time.time()
        with self.lock:
            if self.pin_until > now:
                return dict(ok=False, locked=True, wait=int(self.pin_until - now) + 1, tries=0)
        ok = pin_ok(str(pin or ''))
        with self.lock:
            if ok:
                self.pin_tries = 0
                out = dict(ok=True)
            else:
                self.pin_tries += 1
                if self.pin_tries >= 5:
                    self.pin_tries, self.pin_until = 0, time.time() + 30
                    out = dict(ok=False, locked=True, wait=30, tries=5)
                else:
                    out = dict(ok=False, locked=False, tries=self.pin_tries)
        log('[ctl] %s 개발자 비밀번호 %s' % (who, '맞음' if ok else '30초 잠금 (5번 틀림)' if out.get('locked') else '틀림 (%d/5)' % out['tries']))
        return out

    def dev_pin_set(self, old, new, who):
        """비밀번호 바꾸기 — 지금 비밀번호가 맞아야 (틀리면 확인과 같이 오류 수에 넣음). 새 것은 숫자 4~8자리 (잠금 화면 입력 칸이 숫자 8자리까지)."""
        new = str(new or '')
        if not re.fullmatch(r'\d{4,8}', new):
            raise CtlError('새 비밀번호는 숫자 4~8자리로 해 주세요')
        r = self.dev_pin(old, who)
        if not r.get('ok'):
            raise CtlError('입력이 잠겼어요 · %d초 뒤에 다시 해 주세요' % r['wait'] if r.get('locked') else '지금 비밀번호가 맞지 않아요 (%d/5)' % r['tries'])
        if new == str(old):
            raise CtlError('지금과 같은 비밀번호예요')
        save_pin(new)
        log('[ctl] %s 개발자 비밀번호를 바꿈' % who)
        return pin_info()

    # -------------------------------------------------------------- 로봇팔 조작 모드 (2026-11-06 사용자 «수동 조작이면 드라이버 종료, 기본 자동»)
    def rmode_info(self):
        return dict(self.rmode)

    def manual(self):
        return self.rmode.get('mode') == 'manual'

    def manual_block(self):
        """수동 조작이면 로봇을 쓰는 조작을 막는다 (화면에 보일 이유)."""
        if self.manual():
            raise CtlError('로봇팔이 수동 조작 모드예요 — 장비 상태 화면 로봇팔 카드에서 «자동 조작»으로 바꾼 뒤에 해 주세요')

    def rmode_sync(self):
        """수동인데 드라이버가 떠 있으면 (tmux 창에서 손으로 띄웠거나 끄기가 실패한 뒤) 자동으로 본다 — 5초마다 /proc 확인."""
        if not self.manual() or time.time() - self._rmode_chk < 5:
            return
        self._rmode_chk = time.time()
        r = self.restarts.get('robot') or {}
        if r.get('phase') in ('stopping', 'starting', 'waiting'):
            return
        pids = launch_pids(DEV['robot'])
        if pids:
            self._rmode_set('auto', 'sync')
            log('[ctl] 수동 조작인데 로봇 드라이버가 떠 있어 (pid %s) 자동 조작으로 봄' % ','.join(map(str, pids)))

    def _rmode_set(self, mode, who):
        with self.lock:
            self.rmode = dict(mode=mode, since=time.time(), who=who)
        try:
            save_rmode(self.rmode)
        except OSError as e:
            log('[ctl] 조작 모드를 파일에 못 씀: %s' % e)

    def robot_mode(self, mode, who):
        if mode not in ('auto', 'manual'):
            raise CtlError('auto 또는 manual 만')
        if mode == self.rmode.get('mode') and (mode == 'auto' or not launch_pids(DEV['robot'])):
            return self.rmode_info()                      # 이미 그 모드 (수동인데 드라이버가 남아 있으면 다시 끈다)
        why = self.busy_reasons('robot')
        if why:
            raise CtlError(' · '.join(why))
        with self.lock:
            self.restarts['robot'] = dict(phase='stopping', started=time.time(), ended=None, ok=None, kind=mode,
                                          msg='수동 조작으로 바꾸는 중 · 드라이버를 끄는 중' if mode == 'manual' else '자동 조작으로 바꾸는 중 · 드라이버를 다시 띄워요')
        self._rmode_set(mode, who)
        log('[ctl] %s 가 로봇팔 %s 조작으로 바꿈 → 드라이버 %s' % (who, '수동' if mode == 'manual' else '자동', '끔' if mode == 'manual' else '다시 띄움'))
        threading.Thread(target=self._restart, args=('robot', mode == 'auto'), name='ctl-rmode', daemon=True).start()
        return self.rmode_info()

    def purge_running(self):
        return bool(self.purge_st and self.purge_st.get('state') in ('starting', 'on'))

    # -------------------------------------------------------------- 드라이버 다시 띄우기
    def busy_reasons(self, dev):
        """지금 드라이버를 끄면 안 되는 이유들 (비면 됨) — 엔진에서 새로 읽는다."""
        why = []
        try:
            a = call(E.auto_state)
            f = call(E.fr5_api)
        except Exception as e:
            raise CtlError('장비 상태를 못 읽었어요 — 안전을 위해 하지 않아요 (%s)' % e)
        auto = a.get('auto') or {}
        if auto.get('state') == 'running':
            why.append('작업이 진행 중이에요 (%s)' % auto.get('name'))
        if a.get('busy'):
            why.append('장비 작업 중이에요 (%s)' % a['busy'].get('name'))
        if f.get('job'):
            why.append('로봇 작업 중이에요 (%s)' % f['job'].get('name'))
        if dev == 'robot':
            others = (a.get('others') or []) + [b.get('what') if isinstance(b, dict) else str(b) for b in (f.get('busy') or []) + (f.get('runner') or [])]
            if others:
                why.append('다른 로봇 작업이 돌고 있어요 (%s)' % ', '.join(sorted(set(map(str, others)))))
            st = f.get('status') or {}
            if st.get('dispense'):
                why.append('토출 중이에요')
            vel = ((f.get('joints') or {}).get('velocity')) or []
            if vel and max(abs(v) for v in vel) > 0.005:
                why.append('로봇이 움직이고 있어요')
        else:
            try:
                cb = call(E.camera_brief)
                if cb.get('busy'):
                    why.append('카메라가 촬영 중이에요')
            except Exception:
                pass
        with self.lock:
            r = self.restarts.get(dev)
            if r and r.get('phase') in ('stopping', 'starting', 'waiting'):
                why.append('이미 다시 시작하는 중이에요')
            if dev == 'robot' and self.purge_running():
                why.append('본딩 토출 중이에요')
            if self.job_running():
                why.append('본딩 작업 중이에요 (%s)' % self.job['id'])
        return why

    def restart(self, dev):
        if dev not in DEV:
            raise CtlError('camera 또는 robot 만 다시 시작할 수 있어요')
        if dev == 'robot' and self.manual():
            raise CtlError('수동 조작 중이라 로봇 드라이버를 꺼 두었어요 — «자동 조작»으로 바꾸면 다시 떠요')
        why = self.busy_reasons(dev)
        if why:
            raise CtlError(' · '.join(why))
        with self.lock:
            self.restarts[dev] = dict(phase='stopping', started=time.time(), ended=None, msg='드라이버를 끄는 중', ok=None, kind='restart')
        threading.Thread(target=self._restart, args=(dev,), name='ctl-restart-' + dev, daemon=True).start()
        log('[ctl] %s 다시 시작 요청' % DEV[dev]['name'])
        return self.state()['restart'][dev]

    def _set(self, dev, **kw):
        with self.lock:
            self.restarts[dev].update(kw)
        if kw.get('msg'):
            log('[ctl] %s: %s' % (DEV[dev]['name'], kw['msg']))

    def _restart(self, dev, start=True):
        """드라이버 launch 끄기 → (start 면) tmux 창에서 다시 띄우고 보일 때까지. start=False = 수동 조작 (끄기만)."""
        d = DEV[dev]
        try:
            P = procs()
            launches = launch_pids(d, P)
            tree = tree_of(launches, P)
            if launches:
                self._set(dev, msg='launch 끄는 중 (SIGINT · pid %s)' % ','.join(map(str, launches)))
                signal_all(launches, signal.SIGINT)
                if not wait_gone(tree, 30):
                    self._set(dev, msg='30초 안에 안 꺼져 SIGTERM')
                    signal_all(alive(tree), signal.SIGTERM)
                    if not wait_gone(tree, 10):
                        self._set(dev, msg='10초 더 안 꺼져 SIGKILL')
                        signal_all(alive(tree), signal.SIGKILL)
                        wait_gone(tree, 5)
            else:
                self._set(dev, msg='떠 있는 launch 가 없어 바로 띄워요')
            left = alive(tree)
            if left:
                raise CtlError('끄지 못한 프로세스가 남았어요: %s' % ','.join(map(str, left)))
            if not start:
                return self._set(dev, phase='done', ok=True, ended=time.time(),
                                 msg='드라이버를 껐어요 · 수동 조작 (티치 펜던트 · FR5 화면으로 움직여요)' if launches else '드라이버가 이미 꺼져 있어요 · 수동 조작')
            self._set(dev, phase='starting', msg='tmux %s:%s 에서 autostart.sh %s 로 다시 띄우는 중' % (SESSION, d['window'], dev))
            cmd = "exec '%s' %s" % (AUTOSTART, dev)
            if tmux('has-session', '-t', SESSION).returncode != 0:
                r = tmux('new-session', '-d', '-s', SESSION, '-n', d['window'], '-c', HOME, cmd)
            elif d['window'] in tmux('list-windows', '-t', SESSION, '-F', '#W').stdout.split():
                r = tmux('respawn-window', '-k', '-t', '%s:%s' % (SESSION, d['window']), cmd)
            else:
                r = tmux('new-window', '-d', '-t', SESSION, '-n', d['window'], '-c', HOME, cmd)
            if r.returncode != 0:
                raise CtlError('tmux 로 못 띄웠어요: %s' % (r.stderr.strip() or r.returncode))
            self._set(dev, phase='waiting', msg='드라이버가 다시 보일 때까지 기다리는 중')
            end = time.time() + d['up_timeout']
            last = ''
            stuck = None                    # 드라이버는 떴는데 제어가 멈춘 상태(E-stop · 수동 모드 등)가 이어진 첫 시각
            while time.time() < end:
                time.sleep(2)
                try:
                    if dev == 'robot':
                        st = call(E.fr5_api).get('status') or {}
                        last = st.get('text') or ''
                        if st.get('drivers') == 1 and st.get('joints_fresh'):
                            return self._set(dev, phase='done', ok=True, ended=time.time(), msg='다시 떴어요 · ' + last)
                        # 제어박스가 E-stop · 수동 모드(티치 펜던트) · 오류면 제어(ros2_control)가 안 올라온다 — 150초를 다 기다리지 않고 알린다
                        if st.get('drivers') == 1 and st.get('level') in ('estop', 'recover', 'disabled', 'down'):
                            stuck = stuck or time.time()
                            if time.time() - stuck > 30:
                                return self._set(dev, phase='done', ok=False, ended=time.time(),
                                                 msg='드라이버는 떴지만 제어가 안 올라왔어요 · %s — %s' % (last, st.get('hint') or '«활성화 (복구)»를 눌러 주세요'))
                        else:
                            stuck = None
                    else:
                        m = (call(E.camera_brief).get('mode') or {})
                        last = m.get('label') or ''
                        if m.get('key') not in (None, 'off', 'nowarm'):
                            return self._set(dev, phase='done', ok=True, ended=time.time(), msg='다시 떴어요 · ' + last)
                except Exception as e:
                    last = str(e)
            raise CtlError('%d초 안에 드라이버가 안 보여요 (마지막: %s) — tmux attach -t %s 의 %s 창 확인' % (d['up_timeout'], last or '—', SESSION, d['window']))
        except Exception as e:
            self._set(dev, phase='failed', ok=False, ended=time.time(), msg=str(e))

    # -------------------------------------------------------------- 토출 테스트 · 정지
    def dispense_test(self):
        self.manual_block()
        with self.lock:
            if self.test and self.test.get('state') == 'running':
                raise CtlError('토출 테스트가 이미 돌고 있어요')
            if self.job_running():
                raise CtlError('본딩 작업 중이에요')
            if self.purge_running():
                raise CtlError('본딩 토출 중이에요')
            if any(r.get('phase') in ('stopping', 'starting', 'waiting') for r in self.restarts.values()):
                raise CtlError('드라이버를 다시 시작하는 중이에요')
        sp = self.settings.get('test_speed') or DEFAULT_SETTINGS['test_speed']
        r = call(E.fr5_post, '/api/fr5/test', {'speed_mm_s': sp})
        jid = r.get('job')
        with self.lock:
            self.test = dict(id=jid, started=time.time(), state='running', rc=None, status='', ended=None, msg='', tail=[], speed=sp)
        threading.Thread(target=self._watch_test, args=(jid,), name='ctl-test', daemon=True).start()
        log('[ctl] 토출 테스트 시작 (작업 %s, %g mm/s)' % (jid, sp))
        return dict(self.test)

    def _watch_test(self, jid):
        while True:
            time.sleep(1.0)
            j = E.jcopy(E.job_info(jid) or {'state': 'unknown'})
            tail = [l for l in (j.get('log') or [])[-6:]]
            with self.lock:
                if not self.test or self.test.get('id') != jid:
                    return
                self.test.update(tail=tail, stopping=j.get('stopping'))
            if j.get('state') != 'running':
                break
        time.sleep(0.5)                              # 엔진이 state 다음에 status 를 채운다
        j = E.jcopy(E.job_info(jid) or j)
        status, ended = j.get('status') or '', j.get('ended') or time.time()     # 결과 한 줄 (SUCCEEDED · 경로 오차 …)
        with self.lock:
            if self.test and self.test.get('id') == jid:
                self.test.update(state=j.get('state'), rc=j.get('rc'), status=status, ended=ended)
        log('[ctl] 토출 테스트 끝: %s %s' % (j.get('state'), status))

    def stop(self):
        if self.purge_running():
            self.purge_stop()
        r = call(E.fr5_post, '/api/fr5/stop', {})
        log('[ctl] 정지 요청 → %s' % (r.get('note') or r.get('groups') or 'ok'))
        return r

    # -------------------------------------------------------------- 본딩 토출 (퍼지)
    def purge_reasons(self):
        why = []
        try:
            a = call(E.auto_state)
            f = call(E.fr5_api)
        except Exception as e:
            raise CtlError('장비 상태를 못 읽었어요 — 안전을 위해 하지 않아요 (%s)' % e)
        auto = a.get('auto') or {}
        if auto.get('state') == 'running':
            why.append('작업이 진행 중이에요 (%s)' % auto.get('name'))
        if a.get('busy'):
            why.append('장비 작업 중이에요 (%s)' % a['busy'].get('name'))
        if f.get('job'):
            why.append('로봇 작업 중이에요 (%s)' % f['job'].get('name'))
        others = (a.get('others') or []) + [b.get('what') if isinstance(b, dict) else str(b) for b in (f.get('busy') or []) + (f.get('runner') or [])]
        if others:
            why.append('다른 로봇 작업이 돌고 있어요 (%s) — 실행기가 디스펜서를 쓰는 중일 수 있어요' % ', '.join(sorted(set(map(str, others)))))
        st = f.get('status') or {}
        if st.get('dispense'):
            why.append('이미 토출 중이에요')
        if (st.get('interlock') or {}).get('estop') or st.get('estop_released') is False:
            why.append('E-stop 차단 중이에요 — 비상정지를 풀어 주세요')
        with self.lock:
            if self.job_running():
                why.append('본딩 작업 중이에요 (%s)' % self.job['id'])
            if self.purge_running():
                why.append('이미 본딩 토출 중이에요')
            if self.test and self.test.get('state') == 'running':
                why.append('토출 테스트 중이에요')
            if any(r.get('phase') in ('stopping', 'starting', 'waiting') for r in self.restarts.values()):
                why.append('드라이버를 다시 시작하는 중이에요')
        return why

    def purge(self, seconds):
        try:
            sec = int(round(float(seconds)))
        except (TypeError, ValueError):
            raise CtlError('토출 시간은 1~600초 사이 숫자로 주세요')
        if not 1 <= sec <= 600:
            raise CtlError('토출 시간은 1~600초 사이로 주세요')
        why = self.purge_reasons()
        if why:
            raise CtlError(' · '.join(why))
        env = dict(HOME=HOME, USER=os.environ.get('USER', 'jet'), PATH='/usr/bin:/bin', LANG='C.UTF-8',
                   ROS_DOMAIN_ID=ROS_DOMAIN_ID, PYTHONDONTWRITEBYTECODE='1')
        if os.path.isfile(FASTDDS_XML):
            env['FASTRTPS_DEFAULT_PROFILES_FILE'] = FASTDDS_XML
        sh = 'source "$1" >/dev/null 2>&1 || { echo "PURGE FAIL ROS 2 환경을 못 읽었어요 ($1)"; exit 1; }; shift; exec python3 -u "$@"'
        proc = subprocess.Popen(['bash', '--noprofile', '--norc', '-c', sh, 'purge', ROS_SETUP, PURGE, '--seconds', str(sec)],
                                cwd=HOME, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        with self.lock:
            self._purge_proc = proc
            self.purge_st = dict(state='starting', seconds=sec, started=time.time(), on_at=None, ended=None, el=None,
                                 msg='디스펜서에 연결하는 중', stopping=False)
        threading.Thread(target=self._watch_purge, args=(proc,), name='ctl-purge', daemon=True).start()
        log('[ctl] 본딩 토출 시작 요청 · %d초 (pid %d)' % (sec, proc.pid))
        return self.state()['purge']

    def _watch_purge(self, proc):
        extra = []
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            with self.lock:
                p = self.purge_st
                if line.startswith('PURGE ON'):
                    p.update(state='on', on_at=time.time(), msg='토출 중')
                elif line.startswith(('PURGE DONE', 'PURGE STOPPED')):
                    try:
                        el = float(line.split()[-1])
                    except ValueError:
                        el = None
                    p.update(state='done' if line.startswith('PURGE DONE') else 'stopped', el=el,
                             msg=('%.1f초 토출' % el if el is not None else '끝') + (' · 멈춤' if 'STOPPED' in line else ''))
                elif line.startswith('PURGE FAIL'):
                    p.update(state='failed', msg=line[len('PURGE FAIL'):].strip())
                else:
                    extra.append(line)                      # rclpy 경고 등 — 실패했을 때만 남긴다
            if line.startswith('PURGE'):
                log('[ctl] 본딩 토출: %s' % line)
        rc = proc.wait()
        with self.lock:
            p = self.purge_st
            if p.get('state') in ('starting', 'on'):
                p.update(state='failed', msg='도우미가 끝났어요 (종료 코드 %s) %s' % (rc, ' / '.join(extra[-2:])))
            if p.get('state') == 'on' or (p.get('el') is None and p.get('on_at')):
                p['el'] = round(time.time() - p['on_at'], 1)
            p['ended'] = time.time()
            self._purge_proc = None
        if rc not in (0, None) and extra:
            log('[ctl] 본딩 토출 도우미 출력: %s' % ' / '.join(extra[-3:]))

    def purge_stop(self):
        with self.lock:
            proc = self._purge_proc
            if self.purge_st:
                self.purge_st['stopping'] = True
        if not proc or proc.poll() is not None:
            return self.state()['purge']
        log('[ctl] 본딩 토출 멈춤 요청 (pid %d)' % proc.pid)
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        end = time.time() + 4
        while proc.poll() is None and time.time() < end:
            time.sleep(0.1)
        if proc.poll() is None:                          # 디스펜서 노드가 true 가 끊긴 지 0.5초 안에 끈다
            log('[ctl] 본딩 토출 도우미가 4초 안에 안 끝나 SIGKILL (노드가 0.5초 안에 끔)')
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return self.state()['purge']

    # -------------------------------------------------------------- 작업 설정 (작업 시작 때 엔진 연속 작업에 넘기는 값)
    def load_settings(self):
        s = dict(DEFAULT_SETTINGS)
        for fn in (SETTINGS_FILE, SETTINGS_FALLBACK):
            try:
                with open(fn, encoding='utf-8') as f:
                    s.update({k: v for k, v in json.load(f).items() if k in DEFAULT_SETTINGS})
                break
            except (OSError, ValueError):
                continue
        return s

    def save_settings(self):
        fn = SETTINGS_FILE if os.path.isdir(os.path.dirname(SETTINGS_FILE)) else SETTINGS_FALLBACK
        tmp = fn + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(dict(self.settings, saved=time.time()), f, ensure_ascii=False, indent=1)
        os.replace(tmp, fn)

    # 노즐·압력 기록: 바꿀 때마다 한 줄 (설정 변경), 값은 그대로 두고 메모만 남기면 «값 확인» — 작업 화면 «노즐·압력 기록» 표와 같은 뜻
    def load_nz(self):
        out = []
        try:
            with open(NZ_LOG, encoding='utf-8') as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get('ts', 0) >= _day0() - 86400:
                        out.append(r)
        except OSError:
            pass
        return out[-300:]

    def record_nz(self, kind, prev, note, who):
        r = dict(ts=time.time(), kind=kind, nozzle=self.settings.get('nozzle'), pressure=self.settings.get('pressure'), unit='kPa',
                 prev_nozzle=prev.get('nozzle'), prev_pressure=prev.get('pressure'), note=note or '', who=who or '')
        with self.lock:
            self.nz = (self.nz + [r])[-300:]
        if os.path.isdir(os.path.dirname(NZ_LOG)):
            try:
                with open(NZ_LOG, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            except OSError as e:
                log('[ctl] 노즐·압력 기록을 못 남겼어요: %s' % e)
        log('[ctl] 노즐·압력 %s: %s %s kPa%s%s' % ('설정 변경' if kind == 'set' else '값 확인', r['nozzle'], r['pressure'],
            ' (전 %s %s kPa)' % (r['prev_nozzle'], r['prev_pressure']) if kind == 'set' else '', ' · ' + note if note else ''))

    def set_settings(self, p, who=None):
        if self.job_running():
            raise CtlError('작업 중에는 설정을 바꿀 수 없어요 — 끝나거나 멈춘 뒤에')
        p = dict(p or {})
        note = str(p.pop('_note', '') or '').strip()[:60]       # 노즐·압력 창의 메모 (기록에만)
        prev = dict(self.settings)
        new = dict(self.settings)
        for k, v in p.items():
            if k not in DEFAULT_SETTINGS:
                raise CtlError('모르는 설정: %s' % k)
            new[k] = check_setting(k, v)
        changed = {k: new[k] for k in new if new[k] != self.settings.get(k)}
        with self.lock:
            self.settings = new
        self.save_settings()
        if changed:
            log('[ctl] 작업 설정 바꿈: %s' % ', '.join('%s=%s' % kv for kv in changed.items()))
        if 'nozzle' in changed or 'pressure' in changed:
            self.record_nz('set', prev, note, who)
        elif note and ('nozzle' in p or 'pressure' in p):
            self.record_nz('check', prev, note, who)
        return self.settings

    # -------------------------------------------------------------- 본딩 순서 (부품 여러 개를 차례로 — 부품마다 엔진 연속 작업 하나)
    def job_running(self):
        return bool(self.job and self.job.get('state') == 'running')

    def part_paths(self):
        """part 번호 → 경로 CSV (엔진 경로 목록에서 로봇 part 로 알아본 것)."""
        return {int(k): v for k, v in call(E.part_paths).items()}

    def job_body(self, part, paths):
        s = self.settings
        algo = s['algo']
        if algo == 'c8' and part not in C8_PARTS:          # 2번(C11) 정합은 path1·4·5 만 — 스피커는 1번으로
            algo = 'ag'
        body = dict(path=paths[part], algo=algo, fuse=s['fuse'], dispense=s['dispense'], tcp_z_mm=s['tcp_z_mm'], label_set=s['label_set'],
                    radius=s['radius'], tol=s['tol'], limit=s['limit'], no_scale=s['no_scale'], stability=s['stability'])
        if s['dispense'] or s['nozzle']:
            body.update(pressure=s['pressure'], pressure_unit='kPa', nozzle=s['nozzle'])
        return body

    def job_start(self, parts):
        try:
            parts = [int(x) for x in parts or []]
        except (TypeError, ValueError):
            raise CtlError('부품 번호가 이상해요')
        if not parts or len(parts) != len(set(parts)) or any(p not in PART_NAMES for p in parts):
            raise CtlError('부품(path1~5)을 하나 이상, 겹치지 않게 골라 주세요')
        with self.lock:
            if self.job_running():
                raise CtlError('이미 작업 중이에요')
            if self.purge_running() or (self.test and self.test.get('state') == 'running'):
                raise CtlError('본딩 토출·토출 테스트 중이에요')
            if any(r.get('phase') in ('stopping', 'starting', 'waiting') for r in self.restarts.values()):
                raise CtlError('드라이버를 다시 시작하는 중이에요')
            if self.cam_running():
                raise CtlError('개발자 모드에서 카메라 확인 촬영 중이에요 — 끝난 뒤에 시작해 주세요')
        self.manual_block()
        s = self.settings
        if s['dispense'] and (not s['nozzle'] or not s['pressure']):
            raise CtlError('디스펜서를 쓰면 노즐과 압력을 넣어야 해요 ([노즐 · 압력])')
        a = call(E.auto_state)
        if not a.get('enabled'):
            raise CtlError('로봇 실행이 꺼져 있어요 (작업 공간 ~/aiglass_ws 없음)')
        if (a.get('auto') or {}).get('state') == 'running' or a.get('busy'):
            raise CtlError('다른 장비 작업이 돌고 있어요 (%s)' % ((a.get('busy') or {}).get('name') or (a.get('auto') or {}).get('name')))
        if a.get('block'):
            raise CtlError(' · '.join(a['block']))
        paths = self.part_paths()
        miss = [p for p in parts if p not in paths]
        if miss:
            raise CtlError('경로 목록에 없는 부품: %s' % ', '.join('path%d' % p for p in miss))
        jid = 'job-%s' % time.strftime('%H%M%S')
        with self.lock:
            self.job = dict(id=jid, parts=parts, idx=0, state='running', started=time.time(), ended=None, msg='', stop=False,
                            settings=dict(s), autos=[dict(part=p, auto=None, state='wait', msg='', started=None, ended=None) for p in parts],
                            cur_auto=None, resume_next=False)
        log('[ctl] 작업 시작 %s: %s · 정합 %s · 촬영 %d장 · %s · %s' % (
            jid, ' → '.join('path%d %s' % (p, PART_NAMES[p]) for p in parts), MODE_NAMES.get(s['algo'], s['algo']), s['fuse'],
            'TCP %g mm' % s['tcp_z_mm'] if s['label_set'] == 'default' else 'TCP 내 설정',
            '토출 %s %g kPa' % (s['nozzle'], s['pressure']) if s['dispense'] else '토출 끔'))
        threading.Thread(target=self._run_job, args=(paths,), name='ctl-job', daemon=True).start()
        return self.state()['job']

    def _job_set(self, **kw):
        with self.lock:
            self.job.update(kw)

    def _run_job(self, paths):
        J = self.job
        try:
            while J['idx'] < len(J['parts']):
                if J['stop']:
                    self._job_set(state='stopped', ended=time.time(), msg='다음 부품 전에 멈춤')
                    return self._job_times(J)
                i = J['idx']
                part = J['parts'][i]
                rec = J['autos'][i]
                if J['resume_next']:
                    self._job_set(resume_next=False)
                    a = call(E.auto_state).get('auto') or {}
                    if a.get('id') == J['cur_auto'] and a.get('resume'):
                        s = J['settings']
                        r = call(E.auto_restart, dict(pressure=s['pressure'], pressure_unit='kPa', nozzle=s['nozzle']) if s['dispense'] else {})
                    else:                                    # 이어 할 단계가 없으면 그 부품을 처음부터
                        r = call(E.auto_start, self.job_body(part, paths))
                else:
                    r = call(E.auto_start, self.job_body(part, paths))
                aid = (r.get('auto') or {}).get('id')
                with self.lock:
                    J['cur_auto'] = aid
                    rec.update(auto=aid, state='running', started=rec.get('started') or time.time(), msg='')
                log('[ctl] %s: path%d %s 시작 (연속 작업 %s, %d/%d)' % (J['id'], part, PART_NAMES[part], aid, i + 1, len(J['parts'])))
                while True:
                    time.sleep(1.0)
                    try:
                        a = call(E.auto_state).get('auto') or {}
                    except Exception:
                        continue                             # 상태 읽기가 잠깐 깨짐 — 다시
                    if a.get('id') != aid:
                        raise CtlError('연속 작업이 바뀌었어요 (옛 상세 화면 /ec/ 등 다른 곳에서 시작) — 이어 갈 수 없어요')
                    if a.get('state') != 'running':
                        break
                st, msg = a.get('state'), a.get('msg') or ''
                with self.lock:
                    rec.update(state=st, msg=msg, ended=time.time(), p95=((a.get('run') or {}).get('error_mm') or {}).get('p95_abs'),
                               step_sec=dict(a.get('step_sec') or {}))          # 이 부품의 단계별 걸린 시간 (엔진 auto_step)
                log('[ctl] %s: path%d %s → %s %s' % (J['id'], part, PART_NAMES[part], st, msg))
                if st != 'done':
                    self._job_set(state='paused' if st == 'paused' else 'failed' if st == 'failed' else 'stopped', msg=msg, ended=time.time())
                    return self._job_times(J)
                self._job_set(idx=i + 1)
            self._job_set(state='done', ended=time.time(), msg='부품 %d개 완료' % len(J['parts']))
            log('[ctl] %s 끝: 부품 %d개 완료' % (J['id'], len(J['parts'])))
            self._job_times(J)
        except Exception as e:
            with self.lock:
                if J['idx'] < len(J['autos']) and J['autos'][J['idx']]['state'] in ('wait', 'running'):
                    J['autos'][J['idx']].update(state='failed', msg=str(e), ended=time.time())
            self._job_set(state='failed', msg=str(e), ended=time.time())
            log('[ctl] %s 실패: %s' % (J['id'], e))
            self._job_times(J)

    def _job_times(self, J):
        """본딩 순서 작업이 끝나거나 멈출 때: 부품별 단계 시간 · 총 작업 시간 한 줄 (서버 기록 → 개발자 «로그» 모듈 «작업»)
        + SSD logs/bonding_jobs.jsonl 한 줄 (2026-11-05 사용자 «작업 로그에 단계별 작업 시간과 최종 작업 시간»).
        작업 시간 = 단계들이 실제로 돈 시간의 합 (확인 대기로 기다린 시간은 빠짐) · 시작부터 = 작업 시작 ~ 지금 (기다린 시간 포함)."""
        try:
            with self.lock:
                recs = [dict(r) for r in J['autos']]
                state, started, ended = J.get('state'), J.get('started') or time.time(), J.get('ended') or time.time()
                st = dict(J.get('settings') or {})
            per, parts = [], []
            for r in recs:
                sec = {k: v for k, v in (r.get('step_sec') or {}).items() if isinstance(v, (int, float))}
                work = round(sum(sec.values()), 1)
                per.append(dict(part=r['part'], name=PART_NAMES.get(r['part']), auto=r.get('auto'), state=r.get('state'), msg=r.get('msg'),
                                started=r.get('started'), ended=r.get('ended'), step_sec=sec, work_sec=work, p95=r.get('p95')))
                if r.get('started'):
                    steps = ' · '.join('%s %s' % (E.AUTO_NAME[k], E.fsec(sec[k])) for k in E.AUTO_STEPS if k in sec)
                    parts.append('path%d %s %s (%s)' % (r['part'], JOB_STATE.get(r.get('state'), r.get('state')), E.fsec(work), steps or '단계 시간 없음'))
            work = round(sum(x['work_sec'] for x in per), 1)
            log('[ctl] %s 작업 시간 (%s): %s · 총 작업 시간 %s · 시작부터 %s' % (
                J['id'], JOB_STATE.get(state, state), ' / '.join(parts) or '시작한 부품 없음', E.fsec(work), E.fsec(ended - started)))
            row = dict(id=J['id'], state=state, msg=J.get('msg'), started=started, ended=ended, elapsed_sec=round(ended - started, 1), work_sec=work,
                       parts=J['parts'], per_part=per, algo=st.get('algo'), mode=MODE_NAMES.get(st.get('algo')), fuse=st.get('fuse'),
                       dispense=st.get('dispense'), nozzle=st.get('nozzle'), pressure=st.get('pressure'))
            if os.path.isdir(LOG_DIR):
                with open(JOBS_LOG, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
        except Exception as e:                       # 시간 기록 실패로 작업 처리가 멈추지 않게
            log('[ctl] %s 작업 시간 기록 오류: %s: %s' % (J.get('id'), type(e).__name__, e))

    def job_stop(self):
        with self.lock:
            if self.job and self.job.get('state') == 'running':
                self.job['stop'] = True
        r = call(E.auto_stop)                                  # 지금 도는 단계(촬영·보정·검증·실행)도 멈춘다
        log('[ctl] 작업 정지 요청 → %s' % ('작업 %s' % r.get('job') if r.get('job') else r.get('groups') or 'ok'))
        return self.state()['job']

    def job_resume(self):
        with self.lock:
            J = self.job
            if not J or J.get('state') not in ('paused', 'failed', 'stopped'):
                raise CtlError('이어 할 작업이 없어요')
        self.manual_block()
        with self.lock:
            if self.purge_running() or (self.test and self.test.get('state') == 'running'):
                raise CtlError('본딩 토출·토출 테스트 중이에요')
        a = call(E.auto_state)
        if (a.get('auto') or {}).get('state') == 'running' or a.get('busy'):
            raise CtlError('다른 장비 작업이 돌고 있어요 (%s)' % ((a.get('busy') or {}).get('name') or (a.get('auto') or {}).get('name')))
        paths = self.part_paths()
        with self.lock:
            J.update(state='running', stop=False, msg='', ended=None, resume_next=True)
        log('[ctl] %s 이어 하기: path%d 부터' % (J['id'], J['parts'][J['idx']]))
        threading.Thread(target=self._run_job, args=(paths,), name='ctl-job', daemon=True).start()
        return self.state()['job']

    def job_cancel(self):
        with self.lock:
            if self.job_running():
                raise CtlError('작업 중이에요 — 먼저 멈춰 주세요')
            if self.job:
                self.job['state'] = 'canceled'
                self.job['ended'] = self.job.get('ended') or time.time()
        log('[ctl] 작업 취소 (화면 정리 · 장비에는 보내지 않음)')
        return self.state()['job']

    # -------------------------------------------------------------- FR5 · 카메라 (엔진에 그대로)
    def fr5(self, action, reset=False):
        """reset (작업자 화면에서 작업을 멈춘 뒤의 [홈 복귀], 2026-11-05 사용자 «정지 → 홈 복귀 → 작업 처음 화면»):
        홈 복귀가 성공하면 멈춘 본딩 순서 작업을 정리(canceled)해 모든 화면이 처음 화면으로 돌아간다. 실패하면 작업은 그대로 (다시 [홈 복귀])."""
        if action not in ('enable', 'home'):
            raise CtlError('enable 또는 home 만')
        self.manual_block()
        if action == 'home' and (self.job_running() or self.purge_running()):
            raise CtlError('작업·토출 중에는 홈 복귀를 할 수 없어요')
        if action == 'home' and self.home and self.home.get('state') == 'running':
            raise CtlError('이미 홈 복귀 중이에요')
        r = call(E.fr5_post, '/api/fr5/' + action, {})
        log('[ctl] FR5 %s → %s' % ('활성화(복구)' if action == 'enable' else '홈 복귀' + (' (끝나면 작업 화면 처음으로)' if reset else ''),
                                   r.get('message') or r.get('job') or 'ok'))
        if action == 'home' and r.get('job'):
            with self.lock:
                self.home = dict(id=r['job'], started=time.time(), state='running', ended=None, status='', reset=bool(reset),
                                 job=self.job['id'] if self.job else None)
            threading.Thread(target=self._watch_home, args=(r['job'],), name='ctl-home', daemon=True).start()
        return r

    def _watch_home(self, jid):
        while True:
            time.sleep(1.0)
            j = E.jcopy(E.job_info(jid) or {'state': 'unknown'})
            if j.get('state') != 'running':
                break
        ok = j.get('state') == 'done'
        with self.lock:
            H = self.home
            if not H or H.get('id') != jid:
                return
            H.update(state='done' if ok else 'failed', ended=j.get('ended') or time.time(), status=j.get('status') or j.get('state') or '')
            J = self.job
            clear = ok and H.get('reset') and J and J.get('id') == H.get('job') and J.get('state') in ('stopped', 'paused', 'failed')
            if clear:
                J['state'] = 'canceled'
                J['ended'] = J.get('ended') or time.time()
        log('[ctl] 홈 복귀 %s: %s%s' % ('끝' if ok else '실패', H['status'], ' → 작업 %s 정리 (작업 화면 처음으로)' % H['job'] if clear else ''))

    def camera_mode(self, mode):
        if mode not in ('proj', 'warm', 'off'):
            raise CtlError('proj · warm · off 중 하나')
        lines = []
        r = dict(ok=call(E.CAM.set_mode, mode, lines), mode=E.CAM.mode, log=lines)
        log('[ctl] 카메라 대기 모드 → %s (%s)' % (mode, 'ok' if r.get('ok') else '실패'))
        if not r.get('ok'):
            raise CtlError('카메라 대기 모드를 못 바꿨어요: %s' % ' / '.join(map(str, (r.get('log') or [])[-2:])))
        return r


    # -------------------------------------------------------------- 카메라 현재 상태 촬영 · 2D 시험 촬영 (2026-11-05 개발자 모드 «카메라» 탭)
    # 찍은 파일은 스캔 폴더의 check/ 에 (작업 스캔·기록과 섞이지 않게) — 최근 CHECK_KEEP 벌만 남긴다.
    def cam_running(self):
        return any(x and x.get('state') == 'running' for x in (self.camchk, self.cam2d))

    def cam_reasons(self):
        """지금 확인 촬영을 하면 안 되는 이유들 (비면 됨)."""
        why = []
        try:
            a = call(E.auto_state)
            f = call(E.fr5_api)
        except CtlError as e:
            raise CtlError('장비 상태를 못 읽었어요 (%s)' % e)
        auto = a.get('auto') or {}
        if auto.get('state') == 'running':
            why.append('작업이 진행 중이에요 (%s)' % auto.get('name'))
        if a.get('busy'):
            why.append('장비 작업 중이에요 (%s)' % a['busy'].get('name'))
        if f.get('job'):
            why.append('로봇 작업 중이에요 (%s)' % f['job'].get('name'))
        b = E.CAM.busy
        if b:
            why.append('카메라가 다른 요청을 하는 중이에요 (%s)' % b.get('kind'))
        with self.lock:
            r = self.restarts.get('camera')
            if r and r.get('phase') in ('stopping', 'starting', 'waiting'):
                why.append('카메라 드라이버를 다시 시작하는 중이에요')
            if self.job_running():
                why.append('본딩 작업 중이에요 (%s)' % self.job['id'])
            if self.cam_running():
                why.append('이미 촬영 중이에요')
        return why

    def s2d_saved(self):
        """저장된 2D 설정(작업 촬영이 쓰는 파일)의 값 → {exposure, aperture, brightness, gain, file} (못 읽으면 error)."""
        fn = E.args.image_2d_settings
        try:
            with open(fn, encoding='utf-8') as f:
                txt = f.read()
        except (OSError, TypeError) as e:
            return dict(file=fn, error=str(e))
        out = dict(file=fn, mtime=os.path.getmtime(fn))
        for k, yk, lo, hi, ty in S2D_KEYS:
            m = re.search(r'^\s*%s:\s*([-+\d.eE]+)\s*$' % yk, txt, re.M)
            out[k] = ty(float(m.group(1))) if m else None
        return out

    def s2d_vals(self, p):
        """화면에서 온 값 검사 → {exposure, aperture, brightness, gain}."""
        vals = {}
        for k, yk, lo, hi, ty in S2D_KEYS:
            try:
                v = ty(float((p or {}).get(k)))
            except (TypeError, ValueError):
                raise CtlError('%s 값이 이상해요' % S2D_NAMES[k])
            if not lo <= v <= hi:
                raise CtlError('%s 는 %g ~ %g 사이로 넣어 주세요' % (S2D_NAMES[k], lo, hi))
            vals[k] = v
        return vals

    def s2d_text(self, vals):
        """저장된 2D 설정 파일에서 Acquisition 값만 바꾼 글 (나머지 — 색 균형·감마 등 — 는 그대로)."""
        with open(E.args.image_2d_settings, encoding='utf-8') as f:
            txt = f.read()
        for k, yk, lo, hi, ty in S2D_KEYS:
            v = vals[k]
            txt, n = re.subn(r'^(\s*%s:\s*)[-+\d.eE]+(\s*)$' % yk, lambda m, v=v: m.group(1) + ('%d' % v if ty is int else '%g' % v) + m.group(2),
                             txt, count=1, flags=re.M)
            if n != 1:
                raise CtlError('2D 설정 파일에서 %s 를 못 찾았어요' % yk)
        return txt

    def check_dir(self):
        d = os.path.join(E.args.scan_dir, 'check')
        os.makedirs(d, exist_ok=True)
        return d

    def prune_check(self):
        """check/ 에 확인 촬영(check_*) · 2D 시험(test2d_*) 을 각각 최근 CHECK_KEEP 벌만 남긴다."""
        d = self.check_dir()
        for pre in ('check_', 'test2d_'):
            stems = sorted({re.match(r'(%s\d{8}_\d{6})' % pre, f).group(1) for f in os.listdir(d) if re.match(r'%s\d{8}_\d{6}' % pre, f)})
            for stem in stems[:-CHECK_KEEP]:
                for f in os.listdir(d):
                    if f.startswith(stem):
                        try:
                            os.remove(os.path.join(d, f))
                        except OSError:
                            pass

    def cam_check(self):
        """현재 상태 촬영: 작업과 같은 촬영(3D --shots 장 → 마지막 장 + 바로 뒤 2D 컬러 1장, 저장된 2D 설정)을 check/ 에. 로봇은 안 움직인다."""
        why = self.cam_reasons()
        if why:
            raise CtlError(' · '.join(why))
        ts = time.strftime('%Y%m%d_%H%M%S')
        pcd = os.path.join(self.check_dir(), 'check_%s.pcd' % ts)
        with self.lock:
            self.camchk = dict(id=ts, state='running', started=time.time(), ended=None, pcd=pcd, img=None, msg='촬영 중', tail=[])
        log('[ctl] 카메라 현재 상태 촬영 (3D + 2D) → %s' % pcd)
        threading.Thread(target=self._cam_check, args=(pcd,), name='ctl-camcheck', daemon=True).start()
        return self.state()['cam']

    def _cam_check(self, pcd):
        lines = self.camchk['tail']
        try:
            rc = E.CAM.capture(pcd, lines, fuse=1)
            img = E.image2d_of(pcd)
            img = img if os.path.isfile(img) else None
            ok = rc == 0 and os.path.isfile(pcd)
            msg = ('저장 · %.0f MB' % (os.path.getsize(pcd) / 1e6) + ('' if img else ' · 2D 이미지 없음')) if ok else '촬영 실패'
        except Exception as e:
            ok, img, msg = False, None, '%s: %s' % (type(e).__name__, e)
        with self.lock:
            self.camchk.update(state='done' if ok else 'failed', ended=time.time(), img=img, msg=msg, tail=lines[-12:])
        log('[ctl] 현재 상태 촬영 %s (%.0f초)%s' % (msg, self.camchk['ended'] - self.camchk['started'], '' if ok else ' · ' + ' / '.join(lines[-2:])))
        try:
            self.prune_check()
        except OSError:
            pass

    def cam_2d(self, p):
        """2D 시험 촬영: 화면 값으로 만든 임시 설정(check/test2d_<시각>.yml)으로 2D 한 장 → check/test2d_<시각>_2d.png. 저장된 설정은 안 바꾼다."""
        vals = self.s2d_vals(p)
        why = self.cam_reasons()
        if why:
            raise CtlError(' · '.join(why))
        txt = self.s2d_text(vals)
        ts = time.strftime('%Y%m%d_%H%M%S')
        d = self.check_dir()
        yml, png = os.path.join(d, 'test2d_%s.yml' % ts), os.path.join(d, 'test2d_%s_2d.png' % ts)
        with open(yml, 'w', encoding='utf-8') as f:
            f.write(txt)
        with self.lock:
            self.cam2d = dict(id=ts, state='running', started=time.time(), ended=None, img=None, vals=vals, msg='2D 촬영 중', tail=[])
        log('[ctl] 2D 시험 촬영 %s' % s2d_desc(vals))
        threading.Thread(target=self._cam_2d, args=(png, yml), name='ctl-cam2d', daemon=True).start()
        return self.state()['cam']

    def _cam_2d(self, png, yml):
        lines = self.cam2d['tail']
        try:
            rc = E.CAM.capture2d(png, yml, lines)
            ok = rc == 0 and os.path.isfile(png)
            msg = '저장' if ok else '촬영 실패'
        except Exception as e:
            ok, msg = False, '%s: %s' % (type(e).__name__, e)
        with self.lock:
            self.cam2d.update(state='done' if ok else 'failed', ended=time.time(), img=png if ok else None, msg=msg, tail=lines[-12:])
        log('[ctl] 2D 시험 촬영 %s (%.1f초)%s' % (msg, self.cam2d['ended'] - self.cam2d['started'], '' if ok else ' · ' + ' / '.join(lines[-2:])))
        try:
            self.prune_check()
        except OSError:
            pass

    def cam_2d_save(self, p):
        """화면 값을 저장된 2D 설정 파일(작업 촬영의 2D)에 — 바꾸기 전 파일은 같은 폴더 backup_2d/ 에 시각 붙여 남긴다."""
        vals = self.s2d_vals(p)
        with self.lock:
            if self.cam_running() or self.job_running():
                raise CtlError('촬영·작업 중에는 저장하지 않아요 — 끝난 뒤에 저장해 주세요')
        prev = self.s2d_saved()
        txt = self.s2d_text(vals)
        fn = E.args.image_2d_settings
        bdir = os.path.join(os.path.dirname(fn), 'backup_2d')
        os.makedirs(bdir, exist_ok=True)
        bak = os.path.join(bdir, '%s.%s' % (os.path.basename(fn), time.strftime('%Y%m%d_%H%M%S')))
        with open(fn, encoding='utf-8') as f, open(bak, 'w', encoding='utf-8') as g:
            g.write(f.read())
        tmp = fn + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            f.write(txt)
        os.replace(tmp, fn)
        log('[ctl] 2D 촬영 설정 저장: %s → %s (예전 파일 %s)' % (s2d_desc(prev), s2d_desc(vals), bak))
        return self.state()['cam']


# 부품 이름 = 지그 STEP(BONDING_FIXING_JIG_1028_1.step) 어셈블리 이름 (2026-11-05)
# 정합 모드 이름 (2026-11-05 사용자 지정 — 설정 파일·엔진에는 none · ag · c8 그대로)
MODE_NAMES = {'none': 'Origin (정합 없음)', 'ag': 'Swift (빠른 정합)', 'c8': 'Precise (정밀 정합)'}
# 부품 이름 = 화면과 같은 짧은 이름 (2026-11-06 — js/live.js STP · export.py NAMES 와 같게; 서버 기록 줄 · 작업 요약에 쓰인다).
# 지그 STEP 원래 이름: AG_COVER_REAR · AG_SPEAKER_MODULE_LEFT_ASM · AG_SPEAKER_MODULE_RIGHT_ASM · AG_TEMPLE_LOWER_LEFT · AG_TEMPLE_LOWER_RIGHT
PART_NAMES = {1: 'Cover_Rear', 2: 'Speaker_Left', 3: 'Speaker_Right', 4: 'Temple_Left', 5: 'Temple_Right'}
# 2D 촬영 설정 (Zivid Settings2D Acquisition) — (화면 키, yml 키, 최소, 최대, 형) · 범위는 Zivid 2+ 2D 허용 범위 안
S2D_KEYS = (('exposure', 'ExposureTime', 900, 100000, int), ('aperture', 'Aperture', 1.4, 32.0, float),
            ('brightness', 'Brightness', 0.0, 2.5, float), ('gain', 'Gain', 1.0, 16.0, float))
S2D_NAMES = dict(exposure='노출 시간(µs)', aperture='조리개(f)', brightness='밝기', gain='게인')
CHECK_KEEP = 20


def s2d_desc(v):
    if not v or v.get('error'):
        return '(못 읽음)'
    return '노출 %s µs · f/%s · 밝기 %s · 게인 %s' % tuple('%g' % v[k] if v.get(k) is not None else '?' for k in ('exposure', 'aperture', 'brightness', 'gain'))
C8_PARTS = (1, 4, 5)
NZ_LOG = os.path.join(LOG_DIR, 'nozzle_pressure.jsonl')       # 노즐·압력 바꾼 기록 (SSD)
JOBS_LOG = os.path.join(LOG_DIR, 'bonding_jobs.jsonl')     # 본딩 순서 작업마다 한 줄: 부품별 단계 시간 · 총 작업 시간 (_job_times)
JOB_STATE = {'done': '완료', 'failed': '실패', 'stopped': '정지', 'paused': '확인 대기', 'canceled': '취소', 'running': '진행 중', 'wait': '대기'}


def _day0():
    t = time.localtime()
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))


SETTINGS_FILE = '/media/jet/data/AIglass_dashboard/bonding_settings.json'
SETTINGS_FALLBACK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'settings.json')
# 개발자 모드 비밀번호: SSD 에 해시만 (SSD 가 없으면 ~/dashboard). 파일을 지우면 처음 비밀번호 1234 로 돌아간다 (잊었을 때).
PIN_FILE = '/media/jet/data/AIglass_dashboard/dev_pin.json'
PIN_FALLBACK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dev_pin.json')
PIN_DEFAULT = '1234'
PIN_ROUNDS = 100000


def pin_record():
    for fn in (PIN_FILE, PIN_FALLBACK):
        try:
            with open(fn, encoding='utf-8') as f:
                d = json.load(f)
            if d.get('hash') and d.get('salt'):
                return d
        except (OSError, ValueError, AttributeError):
            continue
    return None


def pin_hash(pin, salt_hex, rounds=PIN_ROUNDS):
    return hashlib.pbkdf2_hmac('sha256', pin.encode('utf-8'), bytes.fromhex(salt_hex), rounds).hex()


def pin_ok(pin):
    d = pin_record()
    if not d:
        return hmac.compare_digest(pin, PIN_DEFAULT)
    try:
        return hmac.compare_digest(pin_hash(pin, d['salt'], int(d.get('rounds') or PIN_ROUNDS)), d['hash'])
    except (ValueError, TypeError):
        return False


def save_pin(pin):
    salt = os.urandom(16).hex()
    d = dict(salt=salt, rounds=PIN_ROUNDS, hash=pin_hash(pin, salt), changed=time.time())
    fn = PIN_FILE if os.path.isdir(os.path.dirname(PIN_FILE)) else PIN_FALLBACK
    tmp = fn + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(d, f)
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass                                             # NTFS SSD 는 권한 비트가 없다
    os.replace(tmp, fn)


def pin_info():
    """화면에 줄 것: 처음 비밀번호 그대로인지 · 마지막으로 바꾼 때 (해시는 안 줌)."""
    d = pin_record()
    return dict(default=not d, changed=(d or {}).get('changed'))


# 로봇팔 조작 모드 (2026-11-06): SSD 에 (없으면 ~/dashboard). 부팅 번호(boot_id)가 다르면 = PC 를 다시 켰다 → autostart 가 드라이버를 띄우니 자동.
RMODE_FILE = '/media/jet/data/AIglass_dashboard/robot_mode.json'
RMODE_FALLBACK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'robot_mode.json')


def boot_id():
    try:
        with open('/proc/sys/kernel/random/boot_id') as f:
            return f.read().strip()
    except OSError:
        return ''


def load_rmode():
    for fn in (RMODE_FILE, RMODE_FALLBACK):
        try:
            with open(fn, encoding='utf-8') as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        if d.get('mode') in ('auto', 'manual') and d.get('boot') == boot_id():
            return dict(mode=d['mode'], since=d.get('since'), who=d.get('who'))
        break
    return dict(mode='auto', since=None, who=None)


def save_rmode(m):
    fn = RMODE_FILE if os.path.isdir(os.path.dirname(RMODE_FILE)) else RMODE_FALLBACK
    with open(fn + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(dict(m, boot=boot_id()), f)
    os.replace(fn + '.tmp', fn)
DEFAULT_SETTINGS = dict(algo='c8', fuse=1, tcp_z_mm=6.5, label_set='default', dispense=True, nozzle='22G', pressure=180.0,
                        radius=1.0, tol=0.1, limit=1.0, no_scale=False, stability=False,
                        test_speed=2.0)                  # 토출 테스트 속도 mm/s (2026-11-05, 원본 label YAML 값 2 mm/s 에서 시작)


def check_setting(k, v):
    def num(lo, hi):
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise CtlError('%s 는 숫자여야 해요' % k)
        if not lo <= x <= hi:
            raise CtlError('%s 는 %g ~ %g 사이여야 해요' % (k, lo, hi))
        return round(x, 3)
    if k == 'algo':
        if v not in ('ag', 'c8', 'none'):
            raise CtlError('정합 방식은 ag · c8 · none 중 하나')
        return v
    if k == 'fuse':
        if int(v) not in (1, 2, 3):
            raise CtlError('촬영 장수는 1 · 2 · 3')
        return int(v)
    if k == 'label_set':
        if v not in ('default', 'user'):
            raise CtlError('TCP·속도는 default · user')
        return v
    if k in ('dispense', 'no_scale', 'stability'):
        if not isinstance(v, bool):
            raise CtlError('%s 는 true / false' % k)
        return v
    if k == 'nozzle':
        v = str(v or '').strip()
        if len(v) > 24 or not re.fullmatch(r'[\w .+\-/#()]*', v):
            raise CtlError('노즐 이름은 24자 안, 글자·숫자·.+-/#() 만')
        return v
    if k == 'pressure':
        return num(1, 1000)
    if k == 'tcp_z_mm':
        return num(3.5, 9.5)
    if k == 'radius':
        return num(0.3, 10)
    if k == 'tol':
        return num(0, 5)
    if k == 'limit':
        return num(0.1, 10)
    if k == 'test_speed':                                # 실행기 한계 work_speed_m_s ≤ 0.02 m/s (label_path_config.py)
        return num(0.5, 20)
    raise CtlError('모르는 설정: %s' % k)
