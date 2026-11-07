# -*- coding: utf-8 -*-
"""대시보드 «카메라» 화면: 카메라 대기 launch(zivid_ws 1_camera_warmup)의 노드 기록 파일을 읽어 예열·대기·촬영 이력을 모은다.

ROS 노드는 기록을 ~/.ros/log/<실행 파일 이름>_<pid>_<시각>.log 에도 남긴다 (드라이버 zivid_camera_<pid>_…, 예열 노드 python3_<pid>_…).
그래서 대시보드나 촬영 도우미가 늦게 떠도 드라이버를 띄운 뒤의 것을 다 읽을 수 있다 — ROS 없이, 파일을 이어 읽기만 한다.
  드라이버: 시작(SDK·카메라 일련번호·펌웨어), 연결 상태 바뀜, 촬영마다 captureServiceHandler → Capturing → publishFrame (걸린 시간),
           투사광 켬·끔 (Starting projection·Stopped projection), 경고·오류.
           ~/aiglass_ws 의 zivid_camera overlay 드라이버면 촬영마다 'Frame state: DMD … C; capture … ms, … throttling … ms' (촬영 순간 온도·열 제한 시간).
  예열 노드: 예열 시작, 예열 중 중앙 깊이(drift from start), 예열 결과(드리프트·추세·유효 점), 대기 중 중앙 깊이(drift from warm-up end,
           60초마다), 다른 촬영 노드 때문에 멈춤·재개, 촬영 설정 파일.
"""
import os, re, csv, glob, json, time, shutil, threading, collections

LOG_DIR = os.path.expanduser('~/.ros/log')
ROSLOG = re.compile(r'^\[(\w+)\] \[(\d+\.\d+)\] \[([^\]]+)\]: (.*)$')
FRAME = re.compile(r'Frame state: DMD ([-\d.]+) General ([-\d.]+) LED ([-\d.]+) Lens ([-\d.]+) PCB ([-\d.]+) C; capture ([-\d.]+) ms, '
                   r'acquisition ([-\d.]+) ms, throttling ([-\d.]+) ms; packet loss (\w+)')
CAMLINE = re.compile(r'Serial Number: (\S+), Status: \w+, Model: \w+, Model Name: ([^,]+), IP Address: ([\d.]+), Firmware Version: ([^, }]+)')
WARM = re.compile(r'\[\s*([\d.]+) / ([\d.]+) min\] capture (\d+), center z ([-\d.]+) mm \(drift from start ([-+\d.]+) mm\)')
KEEP = re.compile(r'keep-warm capture (\d+), center z ([-\d.]+) mm \(drift from warm-up end ([-+\d.]+) mm\)')
REPORT = re.compile(r'Center z drift\s*: ([-+\d.]+) mm total, trend ([\d.na]+) mm over last (\d+) s')
TEMP_KEYS = ('DMD', 'General', 'LED', 'Lens', 'PCB')    # 카메라 온도 다섯 곳 (Zivid CameraState Temperature)
STABLE_TOL = 0.05                          # 예열 노드의 판정: 마지막 120초 추세가 이보다 크면 «아직 드리프트» (camera_warmup.py STABLE_TOL)
OUTLIER_MM = 3.0                           # 중앙 깊이가 이보다 크게 튀면 가림(손·로봇이 앞을 지남)으로 보고 그래프에서 뺀다


def boot_time():
    with open('/proc/stat') as f:
        return next(int(l.split()[1]) for l in f if l.startswith('btime'))


def procs():
    """떠 있는 드라이버·예열 노드·launch → {'driver': {pid, start, exe}, 'warm': …, 'launch': …} (없으면 키가 없다)."""
    out, bt, hz = {}, boot_time(), os.sysconf('SC_CLK_TCK')
    for d in os.listdir('/proc'):
        if not d.isdigit(): continue
        try:
            with open('/proc/%s/cmdline' % d, 'rb') as f: cmd = [a.decode('utf-8', 'replace') for a in f.read().split(b'\0') if a]
            with open('/proc/%s/stat' % d) as f: start = bt + int(f.read().rsplit(')', 1)[1].split()[19]) / hz
        except (OSError, IndexError, ValueError):
            continue
        if not cmd: continue
        if cmd[0].endswith('/lib/zivid_camera/zivid_camera'): key = 'driver'
        elif any(a.endswith('/lib/zivid_capture/camera_warmup') for a in cmd[:2]): key = 'warm'
        elif 'launch' in cmd[:4] and any('1_camera_warmup' in a for a in cmd): key = 'launch'
        else: continue
        exe = cmd[0] if key == 'driver' else next((a for a in cmd if 'camera_warmup' in a), cmd[0])
        if key not in out or start > out[key]['start']:           # 여럿이면 새것
            out[key] = dict(pid=int(d), start=start, exe=exe)
    return out


def node_log(name, pid):
    fs = glob.glob(os.path.join(LOG_DIR, '%s_%d_*.log' % (name, pid)))
    return max(fs, key=os.path.getmtime) if fs else None


class Tail:
    """기록 파일 하나를 이어 읽는다 → 새 줄 (level, t, node, msg)."""

    def __init__(self, path):
        self.path, self.off, self.part = path, 0, ''

    def read(self):
        try:
            with open(self.path, 'r', encoding='utf-8', errors='replace') as f:
                f.seek(self.off)
                s = f.read()
                self.off = f.tell()
        except OSError:
            return []
        s, out = self.part + s, []
        lines = s.split('\n')
        self.part = lines.pop()
        for l in lines:
            m = ROSLOG.match(l)
            if m: out.append((m.group(1), float(m.group(2)), m.group(3), m.group(4)))
        return out


def new_driver(p):
    return dict(pid=p['pid'], start=p['start'], exe=p['exe'], overlay='zivid_overlay' in p['exe'], log=None, sdk=None, cam={},
                status=[], caps=collections.deque(maxlen=6000), frames=collections.deque(maxlen=6000), proj=[], issues=collections.deque(maxlen=40),
                cur=None, events=collections.deque(maxlen=2000))


def new_warm(p):
    return dict(pid=p['pid'], start=p['start'], log=None, plan=None, settings=None, ready=None, done=None, minutes=None, interval=None,
                samples=[], report={}, kw=collections.deque(maxlen=3000), pauses=collections.deque(maxlen=400), triggers=collections.deque(maxlen=200),
                issues=collections.deque(maxlen=40), phase='warmup', events=collections.deque(maxlen=2000))


# 사건 기록(events_<일자>.csv)에 남길 노드 줄 — 그 밖의 줄은 촬영·깊이 기록으로 가거나 버린다
DRV_EVENT = re.compile(r'^(Running Zivid Core version|Connected to camera|Camera status changed|Starting projection|Stopped projection|'
                       r'Zivid camera driver is now ready|.*Serial Number:)')
WARM_EVENT = re.compile(r'^(Camera warm-up: capturing|Capture settings:|Camera ready|Captures\s*:|Center z drift|Valid points|Depth is still drifting|'
                        r'Drift not evaluated|Camera warm-up completed|Standby: keep-warm capturing|Another capture node|.*capturing resumed|Trigger capture)')


class CameraLogs:
    def __init__(self):
        self.drv, self.warm, self.launch, self.tails, self.prev = None, None, None, {}, []
        self.lock = threading.RLock()                      # 화면 요청 스레드들과 기록 스레드가 같이 쓴다

    def update(self):
        with self.lock:
            ps = procs()
            self.launch = ps.get('launch')
            for key, mk, name in (('driver', new_driver, 'zivid_camera'), ('warm', new_warm, 'python3')):
                cur = self.drv if key == 'driver' else self.warm
                p = ps.get(key)
                if p and (not cur or cur['pid'] != p['pid']):
                    if cur and key in self.tails:              # 다시 떴다 — 지난 것의 남은 줄까지 읽어 기록 쪽에 넘긴다 (Recorder.tick 이 비운다)
                        (read_driver if key == 'driver' else read_warm)(cur, self.tails[key].read())
                        cur['gone'] = True
                        self.prev.append((key, cur))
                    cur = mk(p)
                    self.tails.pop(key, None)
                    cur['events'].append((p['start'], 'INFO', '%s 시작 (pid %d%s)' % ('드라이버' if key == 'driver' else '예열 노드', p['pid'],
                                                                                ', overlay' if key == 'driver' and cur['overlay'] else '')))
                elif not p and cur:
                    if not cur.get('gone'): cur['events'].append((time.time(), 'WARN', '%s 꺼짐' % ('드라이버' if key == 'driver' else '예열 노드')))
                    cur['gone'] = True
                if cur and p:
                    cur['gone'] = False
                    if key not in self.tails:
                        fn = node_log(name, p['pid'])
                        if fn: self.tails[key], cur['log'] = Tail(fn), fn
                if key == 'driver': self.drv = cur
                else: self.warm = cur
            if 'driver' in self.tails: read_driver(self.drv, self.tails['driver'].read())
            if 'warm' in self.tails: read_warm(self.warm, self.tails['warm'].read())

    def src_of(self, t, dash, w=None, now=None):
        """드라이버 촬영 시각 → 출처: dash(대시보드 촬영 구간) · warmup(예열 10분) · other(예열 노드가 멈춘 동안) · keepwarm"""
        w = self.warm if w is None else w
        if any(a - 1 <= t <= (b or now or time.time()) + 1 for a, b in dash): return 'dash'
        if w and w['ready'] and t >= w['ready'] - 1 and (not w['done'] or t <= w['done'] + 1): return 'warmup'
        paused = False
        for pt, on in (w['pauses'] if w else ()):
            if pt > t: break
            paused = on
        return 'other' if paused else 'keepwarm'

    def summary(self, since=None, dash=()):
        with self.lock:
            return summarize(self, since, dash)


def read_driver(d, lines):
    """드라이버 기록 줄들 → d (new_driver) 에 촬영·온도·투사광·상태·사건"""
    for lv, t, node, msg in lines:
        if msg in ('captureServiceHandler', 'captureAndSaveServiceHandler'):
            d['cur'] = dict(t=t, kind='3d' if msg == 'captureServiceHandler' else 'save')
            d['caps'].append(d['cur'])
        elif msg.startswith('Capturing with') and d['cur'] is not None:
            d['cur']['tc'] = t
            m = re.search(r'(\d+) acquisition', msg)
            if m: d['cur']['acq'] = int(m.group(1))
        elif msg == 'publishFrame' and d['cur'] is not None:
            d['cur']['dur'] = round(t - d['cur'].get('tc', d['cur']['t']), 2)
            d['cur'] = None
        elif msg.startswith('Frame state:'):
            m = FRAME.match(msg)
            if m:
                v = [float(x) for x in m.groups()[:8]]
                f = dict(t=t, temp=v[:5], capture_ms=v[5], acq_ms=v[6], throttle_ms=v[7], packet_loss=m.group(9) == 'yes')
                d['frames'].append(f)
                if d['caps']: d['caps'][-1]['frame'] = f
        elif msg in ('Starting projection', 'Stopped projection'):
            d['proj'].append((t, msg == 'Starting projection'))
        elif msg.startswith('Running Zivid Core version'):
            d['sdk'] = msg.rsplit(' ', 1)[-1]
        elif 'Serial Number:' in msg:
            m = CAMLINE.search(msg)
            if m: d['cam'] = dict(serial=m.group(1), model=m.group(2).strip(), ip=m.group(3), firmware=m.group(4))
        elif msg.startswith('Camera status changed to'):
            d['status'].append((t, msg))
        if lv in ('WARN', 'ERROR', 'FATAL'): d['issues'].append((t, lv, msg))
        if lv in ('WARN', 'ERROR', 'FATAL') or DRV_EVENT.match(msg): d['events'].append((t, lv, msg))


def read_warm(w, lines):
    """예열 노드 기록 줄들 → w (new_warm) 에 예열·대기 깊이·멈춤·사건"""
    for lv, t, node, msg in lines:
        m = WARM.search(msg)
        if m:
            w['samples'].append((t, float(m.group(4)), float(m.group(5))))
            w['minutes'] = float(m.group(2))
            continue
        m = KEEP.search(msg)
        if m:
            w['kw'].append((t, float(m.group(2)), float(m.group(3))))
            continue
        if msg.startswith('Camera warm-up: capturing'): w['plan'] = msg.split(': ', 1)[1]
        elif msg.startswith('Capture settings:'): w['settings'] = msg.split(': ', 1)[1].strip()
        elif msg.startswith('Camera ready. Warm-up started'): w['ready'] = t
        elif msg.startswith('Captures') and ':' in msg: w['report']['captures'] = msg.split(':', 1)[1].strip()
        elif msg.startswith('Center z drift'):
            m = REPORT.search(msg)
            if m: w['report'].update(drift=float(m.group(1)), trend=float(m.group(2)) if m.group(2) != 'nan' else None, window=int(m.group(3)))
        elif msg.startswith('Valid points'): w['report']['valid'] = msg.split(':', 1)[1].strip()
        elif msg.startswith('Depth is still drifting'): w['report']['warn'] = msg
        elif msg.startswith('Camera warm-up completed'):
            w['done'], w['phase'] = t, 'standby'
        elif msg.startswith('Standby: keep-warm capturing'):
            w['phase'] = 'standby'
            m = re.search(r'every ([\d.]+) s', msg)
            w['interval'] = float(m.group(1)) if m else 0.0
        elif 'capturing paused' in msg: w['pauses'].append((t, True))
        elif 'capturing resumed' in msg: w['pauses'].append((t, False))
        elif msg.startswith('Trigger capture'): w['triggers'].append(t)
        if lv in ('WARN', 'ERROR', 'FATAL'): w['issues'].append((t, lv, msg))
        if lv in ('WARN', 'ERROR', 'FATAL') or WARM_EVENT.match(msg): w['events'].append((t, lv, msg))


def summarize(logs, since=None, dash=()):
    """화면용 묶음. since: 이 시각 뒤의 이력만 (그래프 창). dash: 대시보드 촬영 구간 [(시작, 끝)] — 드라이버 촬영의 출처를 가르는 데."""
    logs.update()
    d, w, now = logs.drv, logs.warm, time.time()
    since = since or 0
    out = dict(now=now, launch=logs.launch, driver=None, warm=None)
    if d:
        caps = [c for c in d['caps'] if c['t'] >= since]
        rows = [dict(t=c['t'], dur=c.get('dur'), acq=c.get('acq'), kind=c['kind'], src=logs.src_of(c['t'], dash, now=now), frame=c.get('frame')) for c in caps]
        out['driver'] = dict(pid=d['pid'], start=d['start'], exe=d['exe'], overlay=d['overlay'], gone=d.get('gone'), log=d['log'], sdk=d['sdk'],
                             cam=d['cam'], status=d['status'][-5:], issues=list(d['issues'])[-15:], captures=rows[-400:],
                             n_caps=len(d['caps']), proj=[p for p in d['proj'] if p[0] >= since - 3600][-60:],
                             last_cap=d['caps'][-1]['t'] if d['caps'] else None,
                             frames=[[f['t']] + f['temp'] + [f['throttle_ms'], f['capture_ms']] for f in d['frames'] if f['t'] >= since])
    if w:
        ref = w['samples'][-1][1] if w['samples'] else None        # 예열 끝 중앙 깊이 = 그래프 기준 0
        z = [(t, round(v - ref, 4)) for t, v, _ in w['samples']] + [(t, round(v - ref, 4)) for t, v, _ in w['kw']] if ref is not None else []
        z = [p for p in z if p[0] >= since]
        el = (now - w['ready']) / 60 if w['ready'] else None
        out['warm'] = dict(pid=w['pid'], start=w['start'], gone=w.get('gone'), log=w['log'], plan=w['plan'], settings=w['settings'],
                           ready=w['ready'], done=w['done'], minutes=w['minutes'], interval=w['interval'], phase=w['phase'],
                           elapsed_min=round(el, 1) if el is not None else None, report=w['report'],
                           stable=None if w['report'].get('trend') is None else w['report']['trend'] <= STABLE_TOL,
                           last_kw=list(w['kw'][-1]) if w['kw'] else None,
                           depth=[p for p in z if abs(p[1]) <= OUTLIER_MM], depth_out=sum(1 for p in z if abs(p[1]) > OUTLIER_MM),
                           pauses=[p for p in w['pauses'] if p[0] >= since - 3600][-80:], triggers=[t for t in w['triggers'] if t >= since][-50:],
                           issues=list(w['issues'])[-15:])
    return out


def settings_info(fn):
    """촬영 설정 .yml → {file, engine, acq: [{aperture, brightness, exposure_us, gain}], pixel, filters…} (못 읽으면 error)."""
    try:
        import yaml
        with open(fn, encoding='utf-8') as f: s = yaml.safe_load(f)['Settings']
    except Exception as e:
        return dict(file=os.path.basename(fn), error='%s: %s' % (type(e).__name__, e))
    acq = [a.get('Acquisition', {}) for a in s.get('Acquisitions') or []]
    flt = (s.get('Processing') or {}).get('Filters') or {}
    on = lambda *k: _get(flt, *k, 'Enabled') is True
    return dict(file=os.path.basename(fn), path=fn, engine=s.get('Engine'), pixel=_get(s, 'Sampling', 'Pixel'),
                acq=[dict(aperture=a.get('Aperture'), brightness=a.get('Brightness'), exposure_us=a.get('ExposureTime'), gain=a.get('Gain')) for a in acq],
                filters=[n for n, k in (('잡음 제거', ('Noise', 'Removal')), ('이상점 제거', ('Outlier', 'Removal')), ('반사 제거', ('Reflection', 'Removal')),
                                        ('군집 제거', ('Cluster', 'Removal')), ('평활', ('Smoothing', 'Gaussian'))) if on(*k)])


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict): return None
        d = d.get(k)
    return d


class Recorder:
    """카메라 기록을 기록 폴더(SSD)의 camera/ 에 남긴다 — 대시보드가 10초마다 tick. 하루 파일 (시각은 이 PC 시각, epoch 도 같이):
      status_<일자>.csv     10초마다 상태 (상태·예열·hold·투사광·마지막 드라이버 촬영·/points/xyz 구독·온도 다섯 곳)
      captures_<일자>.csv   드라이버 촬영마다 (출처·걸린 시간·획득 수, overlay 드라이버면 촬영 순간 온도·촬영·획득·열 제한 ms·패킷 손실)
      depth_<일자>.csv      예열 노드가 잰 이미지 중앙 깊이 (예열 중 + 대기 중 60초마다, 변화 = 예열 시작/예열 끝 대비)
      events_<일자>.csv     드라이버·예열 노드·대시보드 사건 (시작·꺼짐·연결·투사광·예열 결과·멈춤/재개·경고·hold·촬영 결과·자체 점검)
      dash_captures.csv     대시보드 «촬영» 마다 장별 jig 보정값·띠 점 수·걸린 시간
      ros_logs/             드라이버·예열 노드 원본 기록 사본 (~/.ros/log 는 기본 디스크라 — 예열 노드 것은 warmup_<pid>_….log)
    .state.json = 흐름마다 마지막으로 쓴 시각 — 다시 띄워도 겹치지 않고, 대시보드가 꺼져 있던 동안의 촬영·깊이·사건은 노드 기록 파일에서 채운다
    (10초 상태만 빈다)."""

    HEAD = dict(status=['시각', 'epoch', '상태', '설명', '드라이버 pid', 'overlay', '예열', 'hold', '투사광', '마지막 드라이버 촬영 (초 전)',
                        '/points/xyz 구독', '예열 유지와 같은 설정', 'DMD', 'General', 'LED', 'Lens', 'PCB', '온도 시각'],
                captures=['시각', 'epoch', '출처', '드라이버 pid', '획득', '걸린 시간 s', 'DMD', 'General', 'LED', 'Lens', 'PCB',
                          '촬영 ms', '획득 ms', '열 제한 ms', '패킷 손실'],
                depth=['시각', 'epoch', '단계', '예열 노드 pid', '중앙 깊이 mm', '변화 mm'],
                events=['시각', 'epoch', '출처', '수준', '내용'],
                dash_captures=['시각', 'epoch', '결과', '장', 'jig 보정 mm (장마다)', '띠 점 (마지막 장)', 'MB (마지막 장)', '걸린 시간 s', '스캔'])
    SRC = dict(dash='대시보드', warmup='예열', keepwarm='예열 유지', other='다른 노드')

    def __init__(self, root):
        self.root, self.lock, self.copied = root, threading.RLock(), {}
        os.makedirs(os.path.join(root, 'ros_logs'), exist_ok=True)
        try:
            with open(os.path.join(root, '.state.json')) as f: self.st = json.load(f)
        except (OSError, ValueError):
            self.st = {}

    def save(self):
        fn = os.path.join(self.root, '.state.json')
        with open(fn + '.tmp', 'w') as f: json.dump(self.st, f)
        os.replace(fn + '.tmp', fn)

    def row(self, kind, t, vals):
        fn = os.path.join(self.root, '%s.csv' % kind if kind == 'dash_captures' else '%s_%s.csv' % (kind, time.strftime('%Y%m%d', time.localtime(t))))
        with self.lock:
            new = not os.path.isfile(fn)
            with open(fn, 'a', encoding='utf-8', newline='') as f:
                w = csv.writer(f)
                if new: w.writerow(self.HEAD[kind])
                w.writerow([time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t)), '%.2f' % t] + [_cell(v) for v in vals])

    def event(self, src, lv, msg, t=None):
        self.row('events', t or time.time(), [src, lv, msg])

    def flush(self, logs, key, x, dash=(), w=None):
        """드라이버(key='driver')·예열 노드(key='warm') 하나의 아직 안 쓴 촬영·깊이·사건을 쓴다."""
        now = time.time()
        if key == 'driver':
            last = self.st.get('cap', 0)
            for c in list(x['caps']):
                if c['t'] <= last: continue
                if c.get('dur') is None and now - c['t'] < 120 and not x.get('gone'): break      # 아직 찍는 중 — 다음에
                f = c.get('frame') or {}
                self.row('captures', c['t'], [self.SRC.get(logs.src_of(c['t'], dash, w=w, now=now)), x['pid'], c.get('acq'), c.get('dur')]
                         + list(f.get('temp') or [None] * 5) + [f.get('capture_ms'), f.get('acq_ms'), f.get('throttle_ms'),
                                                                ('yes' if f.get('packet_loss') else 'no') if f else None])
                last = c['t']
            self.st['cap'], evk, src = last, 'ev_drv', '드라이버'
        else:
            last = self.st.get('depth', 0)
            for t, ph, z, dz in sorted([(t, '예열', z, dz) for t, z, dz in x['samples']] + [(t, '예열 유지', z, dz) for t, z, dz in x['kw']]):
                if t <= last: continue
                self.row('depth', t, [ph, x['pid'], z, dz])
                last = t
            self.st['depth'], evk, src = last, 'ev_warm', '예열 노드'
        last = self.st.get(evk, 0)
        for t, lv, msg in sorted(x['events'], key=lambda e: e[0]):
            if t <= last: continue
            self.event(src, lv, msg, t)
            last = t
        self.st[evk] = last
        if x.get('log'): self.copy_log(x['log'], force=bool(x.get('gone')))

    def copy_log(self, fn, force=False):
        """원본 노드 기록을 ros_logs/ 로 (바뀌었으면, 1분에 한 번 — 끝난 것은 바로)."""
        try:
            size = os.path.getsize(fn)
        except OSError:
            return
        b = os.path.basename(fn)
        dst = os.path.join(self.root, 'ros_logs', 'warmup_' + b[len('python3_'):] if b.startswith('python3_') else b)
        sz, tc = self.copied.get(fn, (None, 0))
        if sz == size or (not force and time.time() - tc < 60): return
        try:
            shutil.copyfile(fn, dst)
            self.copied[fn] = (size, time.time())
        except OSError:
            pass

    def tick(self, logs, dash=(), status=None):
        with logs.lock:
            logs.update()
            prev, logs.prev = logs.prev, []
            for key, x in prev: self.flush(logs, key, x, dash)
            if logs.drv: self.flush(logs, 'driver', logs.drv, dash)
            if logs.warm: self.flush(logs, 'warm', logs.warm, dash)
        if status: self.row('status', status[0], status[1:])
        self.save()

    def backfill(self, logs, dash=(), days=7):
        """지금 떠 있지 않은 드라이버·예열 노드의 기록 파일(최근 days 일, 지난번 뒤로 바뀐 것) → 안 쓴 촬영·깊이·사건 + 원본 사본."""
        since = max(time.time() - days * 86400, self.st.get('backfill', 0) - 600)
        with logs.lock:
            logs.update()
            cur = {x['log'] for x in (logs.drv, logs.warm) if x and x.get('log')}
        runs = []
        for fn in glob.glob(os.path.join(LOG_DIR, 'zivid_camera_*_*.log')) + glob.glob(os.path.join(LOG_DIR, 'python3_*_*.log')):
            if fn in cur or os.path.getmtime(fn) < since: continue
            warm = os.path.basename(fn).startswith('python3_')
            if warm:
                try:
                    with open(fn, encoding='utf-8', errors='replace') as f: head = f.read(4096)
                except OSError:
                    continue
                if '[zivid_camera_warmup]' not in head: continue
            lines = Tail(fn).read()
            if not lines: continue
            pid = int(os.path.basename(fn).split('_')[-2])
            x = (new_warm if warm else new_driver)(dict(pid=pid, start=lines[0][1], exe=''))
            (read_warm if warm else read_driver)(x, lines)
            x.update(log=fn, gone=True)
            if not warm: x['overlay'] = bool(x['frames'])
            x['events'].appendleft((lines[0][1], 'INFO', '%s 시작 (pid %d%s, 기록 파일에서)' % ('예열 노드' if warm else '드라이버', pid, ', overlay' if not warm and x['overlay'] else '')))
            runs.append(('warm' if warm else 'driver', x))
        runs.sort(key=lambda r: r[1]['start'])
        warms = [x for k, x in runs if k == 'warm']
        for k, x in runs:
            w = None
            if k == 'driver':                                  # 같은 launch 의 예열 노드 (시작이 2분 안)
                w = min((v for v in warms if abs(v['start'] - x['start']) < 120), key=lambda v: abs(v['start'] - x['start']), default=None)
            self.flush(logs, k, x, dash, w=w or dict(ready=None, done=None, pauses=[]))
        self.st['backfill'] = time.time()
        self.save()
        return len(runs)


def _cell(v):
    if v is None: return ''
    if isinstance(v, bool): return int(v)
    if isinstance(v, float): return ('%.3f' % v).rstrip('0').rstrip('.') if abs(v) < 1000 else '%.1f' % v
    return v
