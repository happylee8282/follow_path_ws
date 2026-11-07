"""live.py — 실장비 값을 모아 serve.py 의 GET /api/live 한 곳으로 돌려준다 (읽기 전용).

출처
  - 같은 프로세스의 engine.py (예전 오차보정 대시보드 8770 의 읽기 API 와 같은 값 — 2026-11-05 부터 HTTP 없이 직접)
      fr5_api · auto_state (1초) · camera_brief (2초) · camera_api (10초) · runs (30초) · history (5분)
  - 이 PC: /proc · /sys (CPU · GPU · 메모리 · 디스크 · 온도) (2초)
로봇·카메라·디스펜서에는 아무것도 보내지 않는다 (읽기만).
화면이 60초 동안 /api/live 를 부르지 않으면 가져오기를 쉬고, 다시 부르면 곧바로 이어 간다.
Python 표준 라이브러리만 쓴다.
"""
import csv
import json
import math
import os
import re
import statistics
import threading
import time

import engine as E
from logbook import log

# path N ↔ 화면 부품 id (StageView 의 부품 위치와 경로 CSV 좌표로 확인, 2026-11-05)
PARTS = {1: 'frame', 2: 'speakerL', 3: 'speakerR', 4: 'templeL', 5: 'templeR'}
# 화면 단계 4칸 ← 엔진 연속 작업 단계
GROUPS = (('capture',), ('correct', 'approve'), ('verify',), ('run',))
FINISHED = ('done', 'skip', 'failed', 'stopped', 'paused')
KPA = {'kPa': 1.0, 'MPa': 1000.0, 'bar': 100.0, 'psi': 6.894757}
GPU_LOAD = ('/sys/devices/platform/bus@0/17000000.gpu/load', '/sys/devices/platform/gpu.0/load', '/sys/devices/gpu.0/load')
SSD_DEFAULT = '/media/jet/data/AIglass_dashboard'
IDLE_AFTER = 60.0


def kpa(p, unit):
    try:
        return round(float(p) * KPA.get(unit or 'kPa', 1.0), 1)
    except (TypeError, ValueError):
        return None


def median(xs):
    xs = [x for x in xs if x is not None and x > 0]
    return round(statistics.median(xs), 1) if xs else None


def day0(now=None):
    t = time.localtime(now or time.time())
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))


def read(path):
    try:
        with open(path, encoding='utf-8') as f:
            return f.read()
    except OSError:
        return None


# ------------------------------------------------------------------ 원본 값 → 화면이 쓰는 모양 (줄인다)
def slim_runs(raw):
    """토출 기록 (engine.runs) → 오늘 실행 목록 + 부품별 걸린 시간 (최근 성공 6번)."""
    rows = sorted((raw or {}).get('runs') or [], key=lambda r: r.get('started') or 0)
    t0 = day0()
    dur = {}
    today = []
    for r in rows:
        st, en, part = r.get('started'), r.get('ended'), r.get('part')
        if r.get('state') == 'done' and st and en and part:
            dur.setdefault(part, []).append(en - st)
        if st and st >= t0:
            err = r.get('error_mm') or {}
            today.append(dict(rid=r.get('rid'), auto=r.get('auto'), part=part, part_id=PARTS.get(part), started=st, ended=en,
                              state=r.get('state'), status=r.get('status'), detail=r.get('detail'), dispense=r.get('dispense'),
                              pressure_kpa=kpa(r.get('pressure'), r.get('pressure_unit')), pressure=r.get('pressure'),
                              pressure_unit=r.get('pressure_unit'), nozzle=r.get('nozzle'),
                              speed=(r.get('speed') or {}).get('text'), p95=err.get('p95_abs'), max=err.get('max_abs'),
                              img=bool(r.get('has_image2d')), pcd=bool(r.get('has_scan'))))
    return dict(today=today, run_est={str(k): median(v[-6:]) for k, v in dur.items()})


def slim_history(raw):
    """작업 기록 (engine.history) → 단계별 걸린 시간 (최근 성공 8번) + 기록 폴더."""
    jobs = (raw or {}).get('jobs') or []

    def last(kind):
        return [j['ended'] - j['started'] for j in jobs if j.get('kind') == kind and j.get('state') == 'done' and j.get('ended') and j.get('started')][-8:]
    return dict(capture_job=median(last('capture')), verify=median(last('verify')), test=median(last('test')), records=(raw or {}).get('records'))


EST_DAYS = 30


def _jsonl_since(fn, since):
    out = []
    try:
        with open(fn, encoding='utf-8') as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if (r.get('started') or 0) >= since and r.get('ended'):
                    out.append(r)
    except OSError:
        pass
    return out


def est30():
    """부품별 예상 시간 (2026-11-05 사용자 «로그 파일에서 최근 30일 평균, 소수점은 올림») — 성공한 것만, 초 단위 올림.
    촬영 = 카메라 기록 dash_captures.csv 의 «저장» (부품과 무관 — 지그 전체를 찍는다)
    정합 = jobs.jsonl 촬영→보정 작업 시간 − 그 스캔의 촬영 시간, 부품 × 정합 모드(Precise · Swift)
    검증 = jobs.jsonl verify, 부품별 · 본딩 = runs.jsonl 로봇 실행, 부품별."""
    since = time.time() - EST_DAYS * 86400
    up = lambda xs: int(math.ceil(sum(xs) / len(xs))) if xs else None
    caps, cap_all = {}, []
    try:
        with open(os.path.join(E.CAM_DIR, 'dash_captures.csv'), encoding='utf-8', newline='') as f:
            for r in csv.DictReader(f):
                try:
                    t, s = float(r.get('epoch') or 0), float(r.get('걸린 시간 s') or 0)
                except ValueError:
                    continue
                if t >= since and r.get('결과') == '저장' and s > 0:
                    caps[r.get('스캔') or ''] = s
                    cap_all.append(s)
    except OSError:
        pass
    cap_mean = sum(cap_all) / len(cap_all) if cap_all else 0.0
    run, ver, ver_all, al, al_all, al_mode = {}, {}, [], {}, [], {}
    for r in _jsonl_since(E.RUNS_FILE, since):
        if r.get('state') == 'done' and r.get('part'):
            run.setdefault(r['part'], []).append(r['ended'] - r['started'])
    for j in _jsonl_since(E.JOBS_FILE, since):
        if j.get('state') != 'done':
            continue
        d = j['ended'] - j['started']
        if j.get('kind') == 'verify' and j.get('part'):
            ver.setdefault(j['part'], []).append(d)
            ver_all.append(d)
        elif j.get('kind') == 'capture':
            m = re.search(r'path(\d)\.csv$', j.get('path') or '')
            mode = (E.align_label(j.get('mode'), j.get('name')) or '').split(' ')[0]
            if not m or mode not in ('Precise', 'Swift'):
                continue
            a = d - caps.get(os.path.basename(j.get('scan') or ''), cap_mean)
            if a > 0:
                al.setdefault(int(m.group(1)), {}).setdefault(mode, []).append(a)
                al_mode.setdefault(mode, []).append(a)
                al_all.append(a)
    # n = 평균에 쓴 기록 수 — 화면이 «예상보다 늦어지면 지금 걸린 시간을 평균에 실시간으로 넣는» 무게 (2026-11-06 사용자)
    n = dict(capture=len(cap_all), align=len(al_all), verify=len(ver_all), align_mode={k: len(v) for k, v in al_mode.items()},
             run={str(p): len(v) for p, v in run.items()}, verify_by={str(p): len(v) for p, v in ver.items()},
             align_by={str(p): {k: len(v) for k, v in m.items()} for p, m in al.items()})
    return dict(days=EST_DAYS, capture=up(cap_all), align=up(al_all), verify=up(ver_all), n=n,
                align_mode={k: up(v) for k, v in al_mode.items()},          # 그 부품 기록이 없을 때: 모드 전체 평균
                run={str(p): up(v) for p, v in run.items()}, verify_by={str(p): up(v) for p, v in ver.items()},
                align_by={str(p): {k: up(v) for k, v in m.items()} for p, m in al.items()})


def slim_camera(raw):
    raw = raw or {}
    w, lv, c = raw.get('warm') or {}, raw.get('live') or {}, raw.get('cam') or {}
    caps = [x.get('t1', 0) - x.get('t0', 0) for x in (raw.get('dash_caps') or [])[-8:] if x.get('ok')]
    return dict(phase=w.get('phase'), minutes=w.get('minutes'), elapsed_min=w.get('elapsed_min'), stable=w.get('stable'),
                settings=(raw.get('settings') or {}).get('file') or lv.get('settings'),
                model=c.get('model') or lv.get('model'), serial=c.get('serial') or lv.get('serial'), status=c.get('status'),
                link=c.get('link'), ip=c.get('ip'), firmware=c.get('firmware'),
                last_capture=(raw.get('driver') or {}).get('last_cap'), cap_est=median(caps))


class Source:
    """엔진 읽기 하나 — 따로 도는 스레드가 every 초마다 부른다 (fn() → JSON 사본 → slim)."""

    def __init__(self, live, name, fn, every, slim=None):
        self.live, self.name, self.fn, self.every, self.slim = live, name, fn, every, slim
        self.data = None
        self.t = 0.0
        self.err = ''
        self.err_t = 0.0

    def fetch(self):
        try:
            d = E.jcopy(self.fn())
            d = self.slim(d) if self.slim else d
            with self.live.lock:
                self.data, self.t, self.err = d, time.time(), ''
        except Exception as e:                       # 읽기 오류 — 마지막 값은 그대로 두고 오류만 남긴다
            with self.live.lock:
                self.err, self.err_t = '%s: %s' % (type(e).__name__, e), time.time()

    def loop(self):
        while True:
            if self.live.idle():
                self.live.wake.wait(1.0)
                continue
            self.fetch()
            time.sleep(self.every)


class PC:
    """이 PC 의 CPU · GPU · 메모리 · 디스크 · 온도 (/proc · /sys)."""

    def __init__(self, live):
        self.live = live
        self.prev = None
        self.data = None
        self.t = 0.0

    @staticmethod
    def cpu_times():
        out = []
        for line in (read('/proc/stat') or '').splitlines():
            if not line.startswith('cpu'):
                break
            v = [int(x) for x in line.split()[1:]]
            idle = v[3] + (v[4] if len(v) > 4 else 0)
            out.append((sum(v), idle))
        return out

    @staticmethod
    def disk(path):
        try:
            s = os.statvfs(path)
        except OSError:
            return None
        total = s.f_blocks * s.f_frsize
        free = s.f_bavail * s.f_frsize
        return dict(path=path, used_gb=round((total - free) / 1e9, 1), total_gb=round(total / 1e9, 1),
                    pct=round(100.0 * (total - free) / total, 1) if total else None)

    def sample(self):
        cur = self.cpu_times()
        use = []
        if self.prev and len(self.prev) == len(cur):
            for (t1, i1), (t0, i0) in zip(cur, self.prev):
                dt = t1 - t0
                use.append(round(100.0 * (1 - (i1 - i0) / dt), 1) if dt > 0 else 0.0)
        self.prev = cur
        mem = {}
        for line in (read('/proc/meminfo') or '').splitlines():
            k, _, v = line.partition(':')
            mem[k] = int(v.split()[0]) * 1024 if v.split() else 0
        temps = {}
        base = '/sys/class/thermal'
        for z in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            if not z.startswith('thermal_zone'):
                continue
            ty, tv = read(os.path.join(base, z, 'type')), read(os.path.join(base, z, 'temp'))
            if ty and tv and tv.strip().lstrip('-').isdigit():
                temps[ty.strip()] = round(int(tv) / 1000.0, 1)
        gpu = None
        for p in GPU_LOAD:
            v = read(p)
            if v and v.strip().isdigit():
                gpu = round(int(v) / 10.0, 1)
                break
        up = read('/proc/uptime')
        records = None
        with self.live.lock:
            h = self.live.src['history'].data
        records = (h or {}).get('records') or SSD_DEFAULT
        disks = [d for d in (self.disk('/'), self.disk(records) if os.path.isdir(records) else None) if d]
        if len(disks) == 2 and os.stat('/').st_dev == os.stat(records).st_dev:
            disks = disks[:1]
        total, avail = mem.get('MemTotal', 0), mem.get('MemAvailable', 0)
        d = dict(cpu=use[0] if use else None, cores=use[1:], gpu=gpu, cores_n=len(cur) - 1,
                 mem_used_gb=round((total - avail) / 1e9, 1), mem_total_gb=round(total / 1e9, 1),
                 mem_pct=round(100.0 * (total - avail) / total, 1) if total else None,
                 swap_used_gb=round((mem.get('SwapTotal', 0) - mem.get('SwapFree', 0)) / 1e9, 1),
                 disks=disks, cpu_temp=temps.get('cpu-thermal'), gpu_temp=temps.get('gpu-thermal'), tj_temp=temps.get('tj-thermal'),
                 uptime_s=float(up.split()[0]) if up else None, load1=os.getloadavg()[0])
        with self.live.lock:
            self.data, self.t = d, time.time()

    def loop(self):
        while True:
            if self.live.idle():
                self.live.wake.wait(1.0)
                continue
            try:
                self.sample()
            except Exception as e:                   # /proc 읽기 실패는 다음 차례에 다시
                log('[live] PC 값 읽기 실패: %s' % e)
            time.sleep(2.0)


class Live:
    def __init__(self):
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.last_req = 0.0
        self.started = False
        self.src = {s.name: s for s in (
            Source(self, 'fr5', E.fr5_api, 1.0),
            Source(self, 'auto', E.auto_state, 1.0),
            Source(self, 'cam_brief', E.camera_brief, 2.0),
            Source(self, 'camera', lambda: E.camera_api({}), 10.0, slim_camera),
            Source(self, 'runs', lambda: dict(runs=E.runs()), 30.0, slim_runs),
            Source(self, 'history', E.history, 300.0, slim_history),
            Source(self, 'est30', est30, 30.0),                   # 부품별 예상 시간 (최근 30일 평균 — 끝난 작업이 30초 안에 평균에 들어가게)
        )}
        self.pc = PC(self)

    def idle(self):
        return time.time() - self.last_req > IDLE_AFTER

    def start(self):
        if self.started:
            return
        self.started = True
        for s in self.src.values():
            threading.Thread(target=s.loop, name='live-' + s.name, daemon=True).start()
        threading.Thread(target=self.pc.loop, name='live-pc', daemon=True).start()

    # ------------------------------------------------------------------ 화면에 주는 한 덩어리
    def snapshot(self):
        was_idle = self.idle()
        self.last_req = time.time()
        if was_idle:
            self.wake.set()                          # 쉬던 스레드를 바로 깨운다
            self.wake.clear()
        now = time.time()
        with self.lock:
            raw = {k: s.data for k, s in self.src.items()}
            src = {k: dict(age=round(now - s.t, 1) if s.t else None, err=s.err if s.err_t >= s.t else '') for k, s in self.src.items()}
            pc = self.pc.data
            src['pc'] = dict(age=round(now - self.pc.t, 1) if self.pc.t else None, err='')
        fresh = lambda k, lim: src[k]['age'] is not None and src[k]['age'] < lim and not src[k]['err']
        out = dict(v=1, t=now, src=src, ok=fresh('fr5', 6) and fresh('auto', 6),
                   waiting=raw['fr5'] is None and raw['auto'] is None and not (src['fr5']['err'] or src['auto']['err']),
                   fr5=self.fr5(raw['fr5']), camera=self.camera(raw['cam_brief'], raw['camera']),
                   job=self.job(raw['auto'], now), runs=(raw['runs'] or {}).get('today') or [], pc=pc)
        h, r, c = raw['history'] or {}, raw['runs'] or {}, raw['camera'] or {}
        cap = c.get('cap_est')
        cj = h.get('capture_job')
        out['est'] = dict(capture=cap, align=round(cj - cap, 1) if cj and cap and cj > cap else None, verify=h.get('verify'),
                          run=r.get('run_est') or {}, test=h.get('test'), warm_total=round((c.get('minutes') or 10) * 60))
        # 최근 30일 평균(올림)이 있으면 그것으로 — 부품별(align_by · verify_by · run). 없는 값만 위의 «최근 몇 번 중앙값»
        e30 = raw.get('est30') or {}
        for k in ('capture', 'align', 'verify'):
            if e30.get(k):
                out['est'][k] = e30[k]
        out['est']['run'] = dict(out['est']['run'], **(e30.get('run') or {}))
        out['est'].update(align_by=e30.get('align_by') or {}, align_mode=e30.get('align_mode') or {}, verify_by=e30.get('verify_by') or {}, days=e30.get('days'),
                          n=e30.get('n') or {})
        return out

    @staticmethod
    def fr5(raw):
        if not raw:
            return None
        st = raw.get('status') or {}
        j = raw.get('joints') or {}
        home = raw.get('home') or []
        at_home = moving = None
        names, pos, vel = j.get('names') or [], j.get('position') or [], j.get('velocity') or []
        if len(names) == len(pos) == 6 and len(home) == 6:
            idx = {n: i for i, n in enumerate(names)}
            if all(('j%d' % k) in idx for k in range(1, 7)):
                cur = [pos[idx['j%d' % k]] for k in range(1, 7)]
                at_home = max(abs(a - b) for a, b in zip(cur, home)) < 0.02
        if vel:
            moving = max(abs(v) for v in vel) > 0.005
        rec = st.get('recovery') or {}
        il = st.get('interlock') or {}
        hint = st.get('hint') or ''
        if st.get('level') == 'bridge':                  # fr5.py 의 안내는 예전 8770 기록(dashboard.log) 기준 — 다리 기록은 SSD logs/bonding_dashboard.log 의 [engine] 줄
            hint = '본딩 대시보드 기록(SSD logs/bonding_dashboard.log)의 fr5_bridge 줄 확인 · 본딩 대시보드(tmux aiglass 의 bonding 창)를 다시 띄우면 다리도 다시 떠요'
        return dict(level=st.get('level'), text=st.get('text'), hint=hint, reachable=st.get('controller_reachable'),
                    joints_fresh=st.get('joints_fresh'), control_running=st.get('control_running'),
                    estop_released=st.get('estop_released'), enabled=st.get('enabled'), interlock=bool(il.get('estop')),
                    interlock_reason=il.get('reason') or '', dispense=st.get('dispense'), drivers=st.get('drivers'),
                    recovery=rec.get('phase'), recovery_msg=rec.get('message') or '', auto_recovery=rec.get('auto_recovery'),
                    at_home=at_home, moving=moving, joints_age=j.get('age'),
                    busy=[b.get('what') if isinstance(b, dict) else b for b in (raw.get('busy') or []) + (raw.get('runner') or [])],
                    block=raw.get('block_home') or [],      # 홈 복귀·토출 테스트를 막는 이유 (엔진이 검사)
                    job=raw.get('job'))                     # 지금 도는 로봇 작업 {id, stage, name, started, stopping, tail}

    @staticmethod
    def camera(brief, cam):
        if not brief and not cam:
            return None
        brief, cam = brief or {}, cam or {}
        mode = brief.get('mode') or {}
        key = mode.get('key')
        minutes = cam.get('minutes') or 10
        warm = 1.0
        if key == 'warmup':
            warm = max(0.0, min(0.99, (cam.get('elapsed_min') or 0) / minutes))
        state = 'off' if key == 'off' else 'warming' if key == 'warmup' else 'busy' if key == 'capture' else 'ready'
        temp = brief.get('temp') or {}
        return dict(state=state, key=key, label=mode.get('label'), detail=mode.get('detail'), warm=round(warm, 3),
                    warm_total=round(minutes * 60), warm_left=round((1 - warm) * minutes * 60) if key == 'warmup' else 0,
                    temp={k: round(v, 1) for k, v in temp.items() if k != 't' and isinstance(v, (int, float))} or None,
                    temp_t=temp.get('t'), overlay=brief.get('overlay'), standby=brief.get('standby'), busy=brief.get('busy'),
                    **{k: cam.get(k) for k in ('model', 'serial', 'status', 'link', 'ip', 'firmware', 'settings', 'last_capture', 'stable')})

    @staticmethod
    def job(raw, now):
        """연속 작업 (engine.auto_state) → 화면 4단계: 촬영 · 정합(보정+승인) · 검증 · 본딩(로봇 실행)."""
        if not raw:
            return None
        out = dict(enabled=bool(raw.get('enabled')), block=raw.get('block') or [], others=raw.get('others') or [],
                   busy=raw.get('busy'), disp_last=raw.get('disp_last'))
        dl = raw.get('disp_last') or {}
        if dl:
            out['disp_last'] = dict(nozzle=dl.get('nozzle'), pressure_kpa=kpa(dl.get('pressure'), dl.get('pressure_unit')),
                                    pressure=dl.get('pressure'), pressure_unit=dl.get('pressure_unit'), t=dl.get('t'))
        a = raw.get('auto')
        if not a:
            return out
        tnow = raw.get('t') or now
        steps = a.get('steps') or {}
        seg = a.get('seg_started') or a.get('started') or tnow
        prev_end = a.get('started') or seg
        groups = []
        for keys in GROUPS:
            ss = [steps.get(k) or {} for k in keys]
            states = [s.get('state') or 'pending' for s in ss]
            ts = [s.get('t') for s in ss if s.get('t')]
            t_last = max(ts) if ts else None
            start = prev_end
            if t_last and t_last >= seg and (start or 0) < seg:
                start = seg
            if all(s == 'skip' for s in states):
                status, el = 'skip', 0.0
            elif any(s == 'running' for s in states):
                status, el = 'run', max(0.0, tnow - (start or tnow))
            elif any(s == 'failed' for s in states):
                status, el = 'fail', max(0.0, (t_last or tnow) - (start or t_last or tnow))
            elif any(s in ('stopped', 'paused') for s in states):
                status, el = 'stop', max(0.0, (t_last or tnow) - (start or t_last or tnow))
            elif all(s in ('done', 'skip') for s in states):
                status, el = 'done', max(0.0, (t_last or 0) - (start or t_last or 0))
                prev_end = t_last or prev_end
            else:
                status, el = 'wait', 0.0
            groups.append(dict(status=status, el=round(el, 1), msg=next((s.get('msg') for s in reversed(ss) if s.get('msg')), '')))
        step_key = a.get('step')
        idx = next((i for i, ks in enumerate(GROUPS) if step_key in ks), 0)
        if a.get('state') == 'done':
            idx = 3
        nw = a.get('now') or {}
        run = a.get('run') or {}
        err = run.get('error_mm') or {}
        part = a.get('part')
        out['auto'] = dict(id=a.get('id'), name=a.get('name'), state=a.get('state'), step_key=step_key, step=idx, groups=groups,
                           cyc=round(sum(g['el'] for g in groups), 1), msg=a.get('msg') or '', resume=a.get('resume'),
                           part=part, part_id=PARTS.get(part), path=a.get('path'), mode=a.get('mode'), dispense=a.get('dispense'), result=a.get('result'),
                           started=a.get('started'), seg_started=a.get('seg_started'), ended=a.get('ended'),
                           today=(a.get('started') or 0) >= day0(tnow), stopping=a.get('stopping'),
                           nozzle=a.get('nozzle'), pressure_kpa=kpa(a.get('pressure'), a.get('pressure_unit')),
                           pressure=a.get('pressure'), pressure_unit=a.get('pressure_unit'), move_max=a.get('move_max'),
                           run_status=run.get('status'), p95=err.get('p95_abs'), max=err.get('max_abs'),
                           now=dict(stage=nw.get('stage'), check=nw.get('check'), run=nw.get('run'), progress=nw.get('progress')) if nw else None)
        return out
