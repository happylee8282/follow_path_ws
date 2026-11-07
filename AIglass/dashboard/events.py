"""events.py — 장비 이벤트 기록 (2026-11-05 사용자 «로그 데이터에 로봇팔 동작 상태와 시스템 오류 로그도 로깅해야 돼»).

개발자 모드 «로그»(시연 로그 대신)와 탭 아래 «… 로그» 칸이 읽는 실제 기록. 한 줄 = {seq, ts, lv: INFO|WARN|ERROR, mod, msg, kv, src}
(mod = 화면의 모듈: robot 로봇 · job 작업 · camera 카메라 · align 정합 · post 검증 · system 시스템).

모으는 곳
  fr5     로봇팔 상태 — 1초마다 엔진 FR5 상태(live.py 가 1초 안에 읽은 값이 있으면 그것, 없으면 engine.fr5_api)를 앞 값과 비교해
          바뀐 것만: 종합 상태 · 컨트롤러 연결 · 비상정지 · 활성화 · 제어(ros2_control) · 관절값 수신 · 토출 차단 · 디스펜서 토출 ·
          움직임 시작/멈춤(멈출 때 관절각) · 로봇 작업 시작/끝 · 자동 복구.
  driver  드라이버 ERROR · WARN · FATAL 줄 — tmux aiglass 의 robot · camera 창 (3초마다 capture-pane). 같은 줄(숫자 뺀 모양)은 60초에 한 번.
  server  서버 기록(logbook — [engine] · [ctl] · [serve] · [export] …) 한 줄마다 (접속 기록 [http] 와 이 모듈이 쓴 [event] 줄은 빼고).
          수준 · 모듈은 글자로 가른다 (실패·오류 → ERROR, 거절·정지·중지·취소 → WARN).
  pc      30초마다 시스템 디스크 · 기록 SSD · 온도 · 메모리 — 기준을 넘거나 돌아올 때만.
파일: 기록 SSD logs/events_<일자>.jsonl (SSD 가 없으면 메모리만). 시작할 때 오늘 · 어제 것을 다시 읽는다 (최대 KEEP 줄).
상태 변화 · 드라이버 · PC 줄은 서버 기록(bonding_dashboard.log)에도 «[event] 수준 모듈 내용»으로 남긴다.
"""
import collections
import json
import math
import os
import re
import subprocess
import threading
import time

import engine as E
import logbook
from logbook import LOG_DIR

KEEP = 4000
SSD = os.path.dirname(LOG_DIR)
TMUX_WINDOWS = (('robot', 'robot'), ('camera', 'camera'))          # (tmux 창, 모듈)
LV_OF = {'ok': 'INFO', 'warn': 'WARN', 'recover': 'WARN'}


def ev_file(t):
    return os.path.join(LOG_DIR, 'events_%s.jsonl' % time.strftime('%Y%m%d', time.localtime(t)))


def deg(r):
    return '%.2f' % math.degrees(r) if isinstance(r, (int, float)) else '?'


class Events:
    def __init__(self):
        self.lock = threading.Lock()
        self.items = collections.deque(maxlen=KEEP)
        self.seq = 0
        self.rate = {}            # 줄 모양 → [마지막 시각, 그동안 건너뛴 수]
        self.live = None
        self.started = False
        self.load()

    # ------------------------------------------------------------------ 기록 · 읽기
    def load(self):
        rows = []
        for day in (time.time() - 86400, time.time()):
            try:
                with open(ev_file(day), encoding='utf-8') as f:
                    for line in f:
                        try:
                            rows.append(json.loads(line))
                        except ValueError:
                            pass
            except OSError:
                pass
        rows.sort(key=lambda r: r.get('ts', 0))
        for r in rows[-KEEP:]:
            self.items.append(r)
        self.seq = max([r.get('seq', 0) for r in rows] + [0])

    def add(self, lv, mod, msg, kv='', src='', ts=None, every=0, key=None, echo=True):
        """이벤트 한 줄. every 초 안에 같은 key(없으면 모듈+숫자 뺀 내용)가 또 오면 세기만 하고 다음에 «같은 줄 N번 더»로 붙인다."""
        ts = ts or time.time()
        with self.lock:
            if every:
                k = key or (mod + ':' + re.sub(r'[\d.]+', '#', msg)[:160])
                r = self.rate.get(k)
                if r and ts - r[0] < every:
                    r[1] += 1
                    return None
                if r and r[1]:
                    kv = (kv + ' · ' if kv else '') + '앞 %d초 동안 같은 줄 %d번 더' % (every, r[1])
                self.rate[k] = [ts, 0]
                if len(self.rate) > 2000:
                    self.rate = {a: b for a, b in self.rate.items() if ts - b[0] < every}
            self.seq += 1
            ev = dict(seq=self.seq, ts=round(ts, 3), lv=lv, mod=mod, msg=msg[:400], kv=str(kv or '')[:600], src=src)
            self.items.append(ev)
            if os.path.isdir(LOG_DIR):
                try:
                    with open(ev_file(ts), 'a', encoding='utf-8') as f:
                        f.write(json.dumps(ev, ensure_ascii=False) + '\n')
                except OSError:
                    pass
        if echo:
            logbook.log('[event] %s %s %s%s' % (lv, mod, msg, ' · ' + kv if kv else ''))
        return ev

    def head(self):
        with self.lock:
            return dict(seq=self.seq, n=len(self.items))

    def since(self, after=0, limit=KEEP):
        with self.lock:
            out = [e for e in self.items if e['seq'] > after]
        return dict(seq=self.seq, events=out[-limit:])

    # ------------------------------------------------------------------ 서버 기록 줄 → 이벤트 (logbook 이 부름)
    SKIP = re.compile(r'^\[(event|http)\]')
    ERR = re.compile(r'실패|오류|ERROR|FATAL|Traceback|died|죽었|UNKNOWN|비상정지|E-stop=1|못 (했|읽|썼|띄|넣|받|바꿨|남겼|불러)|끊겼')
    WRN = re.compile(r'거절|경고|WARN|정지|중지|멈춤|멈췄|취소|확인 필요|INTERRUPTED|다시 시작|다시 띄|끊|없다|없어요')

    def from_log(self, t, msg):
        if self.SKIP.match(msg):
            return
        m = re.match(r'\[([\w-]+)\]\s*(.*)$', msg, re.S)
        tag, rest = (m.group(1), m.group(2)) if m else ('', msg)
        lv = 'ERROR' if self.ERR.search(rest) else 'WARN' if self.WRN.search(rest) else 'INFO'
        if re.search(r'작업 (auto|job)-\d+|^job-\d+|작업 시작 job-|본딩 순서', rest):
            mod = 'job'
        elif re.search(r'검증', rest):
            mod = 'post'
        elif re.search(r'보정|정합|C11|Precise|Swift', rest):
            mod = 'align'
        elif tag == 'camera' or re.search(r'\[camera\]|카메라|촬영|투사광|예열', rest):
            mod = 'camera'
        elif re.search(r'로봇|FR5|토출|홈 복귀|디스펜서|활성화|E-stop|비상정지|init_set|bond_runner', rest):
            mod = 'robot'
        elif re.search(r'작업', rest):
            mod = 'job'
        else:
            mod = 'system'
        self.add(lv, mod, rest.strip(), kv='서버 기록 [%s]' % tag if tag else '서버 기록', src='server', ts=t, echo=False)

    # ------------------------------------------------------------------ 로봇팔 상태
    def fr5_now(self):
        L = self.live
        if L is not None:
            with L.lock:
                s = L.src['fr5']
                d, t = s.data, s.t
            if d and time.time() - t < 1.5:
                return d
        return E.jcopy(E.fr5_api())

    def watch_fr5(self):
        import live as LV
        prev, moved_at, disp_at = None, None, None
        t0 = time.time()
        while True:
            try:
                raw = self.fr5_now()
                f = LV.Live.fr5(raw) or {}
                cur = dict(level=f.get('level'), text=f.get('text'), reach=f.get('reachable'), estop=f.get('estop_released'),
                           enabled=f.get('enabled'), ctrl=f.get('control_running'), joints=f.get('joints_fresh'),
                           inter=f.get('interlock'), disp=f.get('dispense'), moving=f.get('moving'), home=f.get('at_home'),
                           rec=f.get('recovery'), job=(f.get('job') or {}).get('id'), jobname=(f.get('job') or {}).get('name'),
                           jobstage=(f.get('job') or {}).get('stage'), ireason=f.get('interlock_reason'), hint=f.get('hint'),
                           recmsg=f.get('recovery_msg'))
                now = time.time()
                if prev is None and (cur['level'] in ('bridge', 'unknown', None) or cur['reach'] is None) and now - t0 < 30:
                    time.sleep(1.0)                    # 대시보드를 막 띄워 FR5 상태 도우미가 아직 — 준비된 뒤를 기준으로 (30초 넘으면 그 상태 그대로)
                    continue
                if prev is None:
                    self.add('INFO' if cur['level'] == 'ok' else 'WARN', 'robot', '로봇팔 상태 (대시보드 시작): %s' % (cur['text'] or cur['level']),
                             kv=self.pose_kv(raw, cur), src='fr5')
                else:
                    self.fr5_diff(prev, cur, raw, now, moved_at, disp_at)
                    if cur['moving'] and not prev['moving']: moved_at = now
                    if cur['disp'] and not prev['disp']: disp_at = now
                prev = cur
            except Exception as e:
                self.add('ERROR', 'system', '로봇 상태 감시 오류: %s: %s' % (type(e).__name__, e), src='fr5', every=300)
            time.sleep(1.0)

    @staticmethod
    def pose_kv(raw, cur):
        js = (raw or {}).get('joints') or {}
        names, pos = js.get('names') or [], js.get('position') or []
        q = dict(zip(names, pos))
        ang = ' '.join('j%d=%s°' % (k, deg(q.get('j%d' % k))) for k in range(1, 7)) if q else '관절값 없음'
        return ang + (' · 홈 자세' if cur.get('home') else '')

    def fr5_diff(self, a, b, raw, now, moved_at, disp_at):
        add = lambda lv, msg, kv='': self.add(lv, 'robot', msg, kv=kv, src='fr5', ts=now)
        if b['level'] != a['level']:
            add(LV_OF.get(b['level'], 'ERROR'), '로봇팔 상태 → %s' % (b['text'] or b['level']), b['hint'] or '')
        flips = (('reach', '컨트롤러 연결', '연결됨', '끊김', 'ERROR'), ('estop', '비상정지', '풀림', '눌림', 'ERROR'),
                 ('enabled', '활성화', '켜짐', '꺼짐', 'WARN'), ('ctrl', '제어(ros2_control)', '도는 중', '멈춤', 'ERROR'),
                 ('joints', '관절값', '다시 받음', '끊김', 'WARN'))
        for k, name, on, off, bad in flips:                 # 모름(None) → 값 은 남기지 않음 (상태 도우미가 막 붙었을 때)
            if a[k] != b[k] and a[k] is not None and b[k] is not None:
                add('INFO' if b[k] else bad, '%s %s' % (name, on if b[k] else off))
        if b['inter'] != a['inter'] and a['inter'] is not None and b['inter'] is not None:
            add('WARN' if b['inter'] else 'INFO', '토출 차단 (interlock) %s' % ('걸림' if b['inter'] else '풀림'), b['ireason'] or '')
        if b['disp'] != a['disp'] and a['disp'] is not None and b['disp'] is not None:
            add('INFO', '디스펜서 토출 %s' % ('켜짐' if b['disp'] else '꺼짐'),
                '%.1f초 동안' % (now - disp_at) if not b['disp'] and disp_at else (b['jobname'] or ''))
        if b['moving'] != a['moving'] and a['moving'] is not None and b['moving'] is not None:
            if b['moving']:
                add('INFO', '로봇팔 움직이기 시작', b['jobname'] or ('작업 없음 — 대시보드 밖에서 움직임?' if not b['job'] else ''))
            else:
                add('INFO', '로봇팔 멈춤' + (' (%.1f초 움직임)' % (now - moved_at) if moved_at else ''), self.pose_kv(raw, b))
        if b['job'] != a['job']:
            if a['job']:
                add('INFO', '로봇 작업 끝: %s' % (a['jobname'] or a['job']), '단계=%s' % a['jobstage'])
            if b['job']:
                add('INFO', '로봇 작업 시작: %s' % (b['jobname'] or b['job']), '단계=%s' % b['jobstage'])
        if b['rec'] != a['rec'] and a['rec'] is not None and b['rec'] is not None:
            idle = b['rec'] in ('idle', '', None)
            add('INFO' if idle else 'WARN', '자동 복구 %s' % ('끝 (대기)' if idle else '· ' + str(b['rec'])), b['recmsg'] or '')

    # ------------------------------------------------------------------ 드라이버 ERROR · WARN 줄 (tmux)
    ROS = re.compile(r'^\[(?P<proc>[^\]]+)\] \[(?P<lv>ERROR|WARN|FATAL)\] \[(?P<ts>\d+\.\d+)\] \[(?P<node>[^\]]+)\]: (?P<msg>.*)$')
    LAUNCH = re.compile(r'^\[(?P<lv>ERROR|WARN|FATAL)\] \[(?P<proc>[^\]]+)\]: (?P<msg>.*)$')
    # 드라이버를 켤 때마다 나오는 알려진 줄 (동작과 무관) — 빼기
    NOISE = re.compile(r'Deprecated|deprecated|Octomap|octomap|3D sensor plugin|FIFO RT scheduling|robot_description')

    def watch_drivers(self):
        last = {}                 # 창 → 마지막 ROS 시각
        seen = {}                 # 창 → 시각 없는 줄(launch) 최근 모음
        first = True
        while True:
            for win, mod in TMUX_WINDOWS:
                try:
                    r = subprocess.run(['tmux', 'capture-pane', '-p', '-J', '-t', 'aiglass:' + win, '-S', '-400'],
                                       capture_output=True, text=True, timeout=5)
                    lines = [x.rstrip() for x in r.stdout.splitlines()] if r.returncode == 0 else []
                except (OSError, subprocess.SubprocessError):
                    lines = []
                lt = last.get(win, 0.0)
                sn = seen.setdefault(win, collections.OrderedDict())
                top = lt
                for x in lines:
                    m = self.ROS.match(x)
                    if m:
                        ts = float(m.group('ts'))
                        top = max(top, ts)
                        if ts <= lt or first or self.NOISE.search(m.group('msg')):
                            continue
                        lv = 'ERROR' if m.group('lv') in ('ERROR', 'FATAL') else 'WARN'
                        self.add(lv, mod, '[%s] %s' % (m.group('node'), m.group('msg').strip()), kv='드라이버 tmux=aiglass:%s · %s' % (win, m.group('proc')),
                                 src='driver', ts=ts, every=60)
                        continue
                    m = self.LAUNCH.match(x)
                    if m:
                        if x in sn:
                            continue
                        sn[x] = 1
                        while len(sn) > 500:
                            sn.popitem(last=False)
                        if first or self.NOISE.search(m.group('msg')):
                            continue
                        lv = 'ERROR' if m.group('lv') in ('ERROR', 'FATAL') else 'WARN'
                        self.add(lv, mod, '[%s] %s' % (m.group('proc'), m.group('msg').strip()), kv='드라이버 launch tmux=aiglass:%s' % win,
                                 src='driver', every=60)
                last[win] = top
            first = False
            time.sleep(3.0)

    # ------------------------------------------------------------------ PC
    @staticmethod
    def read(p):
        try:
            with open(p) as f:
                return f.read()
        except OSError:
            return None

    def pc_state(self):
        out = {}
        for name, path in (('시스템 디스크', '/'), ('기록 SSD', SSD)):
            try:
                s = os.statvfs(path)
            except OSError:
                out[name] = ('ERROR', '%s 안 보임 (%s)' % (name, path))
                continue
            if name == '기록 SSD' and os.stat(path).st_dev == os.stat('/').st_dev:
                out[name] = ('ERROR', '기록 SSD 가 붙어 있지 않아요 (%s 가 시스템 디스크)' % path)
                continue
            total, free = s.f_blocks * s.f_frsize, s.f_bavail * s.f_frsize
            pct = 100.0 * (total - free) / total if total else 0
            lv = 'ERROR' if free < 2e9 or pct >= 97 else 'WARN' if free < 5e9 or pct >= 90 else 'INFO'
            out[name] = (lv, '%s 남은 공간 %.1f GB (%.0f%% 사용)' % (name, free / 1e9, pct))
        temps = {}
        base = '/sys/class/thermal'
        for z in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            ty, tv = self.read(os.path.join(base, z, 'type')), self.read(os.path.join(base, z, 'temp'))
            if ty and tv and tv.strip().lstrip('-').isdigit():
                temps[ty.strip()] = int(tv) / 1000.0
        if temps:
            k = max(temps, key=temps.get)
            v = temps[k]
            out['온도'] = ('ERROR' if v >= 90 else 'WARN' if v >= 80 else 'INFO', 'PC 온도 최고 %.1f °C (%s)' % (v, k))
        mem = {}
        for line in (self.read('/proc/meminfo') or '').splitlines():
            k, _, v = line.partition(':')
            mem[k] = int(v.split()[0]) * 1024 if v.split() else 0
        if mem.get('MemTotal'):
            pct = 100.0 * (mem['MemTotal'] - mem.get('MemAvailable', 0)) / mem['MemTotal']
            out['메모리'] = ('ERROR' if pct >= 95 else 'WARN' if pct >= 90 else 'INFO', '메모리 %.0f%% 사용' % pct)
        return out

    def watch_pc(self):
        prev = {}
        while True:
            try:
                cur = self.pc_state()
                for k, (lv, msg) in cur.items():
                    p = prev.get(k)
                    if p is None:
                        if lv != 'INFO':
                            self.add(lv, 'system', msg, kv='대시보드 시작 때', src='pc')
                    elif p[0] != lv:
                        self.add(lv, 'system', msg + (' — 정상으로' if lv == 'INFO' else ''), kv='앞: ' + p[1], src='pc')
                prev = cur
            except Exception as e:
                self.add('ERROR', 'system', 'PC 상태 감시 오류: %s: %s' % (type(e).__name__, e), src='pc', every=600)
            time.sleep(30.0)

    # ------------------------------------------------------------------
    def hook(self):
        """서버 기록 줄을 받기 시작 (엔진을 띄우기 전에 — 엔진 시작 줄도 남게)."""
        if self.from_log not in logbook.listeners:
            logbook.listeners.append(self.from_log)

    def start(self, live=None, robot=True):
        """감시 스레드 (로봇팔 상태 · 드라이버 줄 · PC). 시험 모드(--passive)에서는 부르지 않는다 — 같은 파일에 두 번 쓰지 않게."""
        if self.started:
            return
        self.started, self.live = True, live
        self.hook()
        for name, fn in (('fr5', self.watch_fr5), ('drivers', self.watch_drivers), ('pc', self.watch_pc)):
            if name != 'pc' and not robot:
                continue
            threading.Thread(target=fn, name='events-' + name, daemon=True).start()


EV = Events()
