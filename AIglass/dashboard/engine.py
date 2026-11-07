# -*- coding: utf-8 -*-
"""engine.py — 본딩 대시보드의 장비 서버 (2026-11-05: 오차보정 대시보드 error_compensator/dashboard.py(:8770) 의 서버 쪽을 옮겨 옴).

serve.py 한 프로세스 안에서 돈다 — 8770 서버를 따로 띄우지 않는다. 같이 띄우면 안 된다 (촬영 도우미·FR5 다리·로봇 작업 이어받기가 둘이 됨):
start() 가 error_compensator/dashboard.py 가 떠 있으면 거절한다.

하는 일 (예전 8770 과 같은 코드·같은 기록 파일)
  촬영 → 보정      camera_capture.py --serve (촬영 도우미, 띄워 둠) → scan_correct.py(Swift) · c8_correct.py(Precise — sg_fast C11)
  정합 모드 이름    Origin(정합 없음, algo none) · Swift(빠른 정합, ag) · Precise(정밀 정합, c8) — 기록·결과 폴더에 이 이름 (align_name)
  로봇 실행        robot_exec (승인 → 검증 → 실행, 기록은 SSD robot_runs/), 다시 띄우면 살아 있던 로봇 작업 이어받기
  작업 시작(연속)  촬영 → 보정 → 승인 → 검증 → 로봇 실행 (auto_*) — ctl.py 의 본딩 순서가 부품마다 하나씩 부른다
  카메라           대기 모드(투사광·예열 유지·쉼), 로봇 실행 중 투사광(hold), 상태·온도, 카메라 기록(SSD camera/)
  FR5              fr5_bridge.py 다리 (관절·E-stop·활성화), 활성화(복구) · 홈 복귀 · 토출 테스트 · 정지
  기록             SSD logs/jobs.jsonl · runs.jsonl(토출 기록) · scans/index.csv, 고른 실행 → ZIP
  상세 화면 읽기   개발자 모드 «상세 화면» 카드(js/detail.js)가 읽는 /api/inputs · runs · result · scan_points · image2d · export · fr5/model · fr5/joints ·
                   cad_mesh · /out/* · /fr5/mesh/* 만 여기 Routes 가 답한다 (11-05 옛 상세 화면 /ec/ 과 예전 서버 error_compensator/dashboard.py 는 지움)

계산·장비 도구(scanreg · robot_exec · camera_status · fr5 · camera_capture.py · scan_correct.py · c8_correct.py …)는 예전처럼
~/aiglass_ws/src/AIglass/error_compensator 의 것을 그대로 쓴다. 이 파일은 그것들을 부르는 서버 쪽만.
기록 폴더 기본 SSD /media/jet/data/AIglass_dashboard (import 때 정한다 — SSD 를 붙인 뒤 띄울 것, autostart.sh bonding 이 기다림).
python3 -s 로 띄운다 (사용자 site 의 numpy 와 시스템 scipy 충돌 회피 — 보정 도구에도 그대로 넘긴다).
"""
import os, sys, re, csv, glob, json, math, time, signal, struct, shutil, argparse, threading, subprocess, collections, urllib.parse
import numpy as np

from logbook import log, recent as log_recent


def say(s):
    log('[engine] %s' % s)


DASH = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.expanduser('~/aiglass_ws/src/AIglass/error_compensator')   # 계산·장비 도구 (scanreg·robot_exec·camera_capture.py …)
ROOT = os.path.dirname(HERE)
WORK = os.path.join(ROOT, 'path_generator', 'work')
OUT = os.path.join(HERE, 'out')
RECORDS = '/media/jet/data/AIglass_dashboard'      # 기록 폴더 (jet 의 NVMe SSD, 2026-10-30 — 기본 디스크가 차서 촬영 PCD·보정 결과를 여기로)
sys.path.append(HERE)
import scanreg as sr
import robot_exec
import camera_status as camst
import fr5

# 예전 8770 의 명령줄 기본값 그대로 (설명은 error_compensator/dashboard.py 머리의 argparse).
# 바꿀 일이 있으면 여기서 — 촬영 장수 1(11-05) · E1 설정 · 2D 같이 · 홈 복귀/로봇 작업 공간 ~/aiglass_ws.
args = argparse.Namespace(
    records=RECORDS,
    scan_dir=None,                                   # 기본 <기록 폴더>/scans
    path_dir=os.path.join(HERE, 'uploads'),          # 옛 화면에서 올린 경로 CSV
    out_dir=None,                                    # 기본 <기록 폴더>/out
    ros_domain=os.environ.get('ROS_DOMAIN_ID') or '119',
    ros_setup='/opt/ros/%s/setup.bash' % (os.environ.get('ROS_DISTRO') or 'humble'),
    zivid_ws='~/zivid_ws',
    shots=1,                                         # 2026-11-05 2 → 1 (앞 장을 버리지 않음 — 촬영 26 → 13초)
    capture_settings='3d_glasses_E1_capture_setting.yml',
    fill_settings='',
    fuse_settings='3d_glasses_E1m_C4_capture_setting.yml,3d_glasses_E1fix3_capture_setting.yml,3d_glasses_E1_capture_setting.yml',
    image_2d_settings=os.path.join(HERE, 'zivid_2d_settings.yml'),
    home_ws='~/aiglass_ws',
    no_run_hold=False,
    robot_pkg=None,
    robot_ws='~/aiglass_ws' if os.path.isfile(os.path.expanduser('~/aiglass_ws/install/setup.bash')) else '',
)
REC = os.path.abspath(os.path.expanduser(args.records)) if args.records else ''
REC_OK = bool(REC) and os.path.isdir(REC)
args.scan_dir = os.path.abspath(os.path.expanduser(args.scan_dir)) if args.scan_dir else os.path.join(REC, 'scans') if REC_OK else os.path.join(HERE, 'scans')
args.out_dir = args.out_dir or (os.path.join(REC, 'out') if REC_OK else OUT)
OUT = os.path.abspath(os.path.expanduser(args.out_dir))
LOG_DIR = os.path.join(REC, 'logs') if REC_OK else os.path.join(OUT, 'logs')    # 작업 기록 (jobs.jsonl + 촬영·보정 작업 출력)
JOBS_FILE = os.path.join(LOG_DIR, 'jobs.jsonl')
for d in (args.scan_dir, OUT, LOG_DIR): os.makedirs(d, exist_ok=True)
CAM_DIR = os.path.join(REC if REC_OK else OUT, 'camera')    # 카메라 기록 (camera_status.Recorder — 상태·촬영·깊이·사건·원본 노드 기록)
CAMREC = camst.Recorder(CAM_DIR)
SCAN_DIRS = [args.scan_dir] + [d for d in (os.path.join(HERE, 'scans'), '~/Downloads/pcd')
                               if os.path.realpath(os.path.expanduser(d)) != os.path.realpath(args.scan_dir)]
# 로봇 패키지: jet 에서는 이 저장소(src/AIglass) 옆의 작업 공간 src/frcobot_ros2 가 로봇이 실제로 쓰는 것 (저장소의 frcobot_ros2 는 올릴 때의 사본)
# 로봇 승인·검증·실행 기록(로그 포함)은 SSD 기록 폴더 robot_runs/ 에 (2026-11-01 — eMMC 쓰기 막힘이 로봇 실행을 끊어서). SSD 가 없으면 작업 공간 path_div/corrected/
ROBOT = robot_exec.Robot(args.robot_ws, args.ros_setup, root=os.path.join(REC, 'robot_runs') if REC_OK else None) if args.robot_ws else None
ROBOT_PKG = os.path.abspath(os.path.expanduser(args.robot_pkg)) if args.robot_pkg else ROBOT.pkg if ROBOT and ROBOT.ok else next(
    (d for d in (os.path.join(os.path.dirname(ROOT), 'frcobot_ros2', 'fairino5_v6_moveit2_config'),
                 os.path.join(ROOT, 'frcobot_ros2', 'fairino5_v6_moveit2_config')) if os.path.isdir(d)), '')
PATH_DIRS = ['~/Downloads', os.path.join(ROOT, 'path_generator', 'path'), args.path_dir, os.path.join(ROBOT_PKG, 'path_div')]
PATH_MIN_DATE = 1103     # 2026-11-04 사용자: 경로 목록에서 bonding_pathMMDD 가 이보다 이른 폴더(1019·1029·1030)는 숨김 — 파일은 그대로


def path_listed(p):
    m = re.search(r'bonding_path(\d{4})', p)
    return not m or int(m.group(1)) >= PATH_MIN_DATE
RAISED_MM, RAISED_FRAC = 40.0, 0.005     # 촬영 점검: 지그 판(깊이 중앙값)보다 카메라 쪽으로 40mm 넘게 솟은 점이 0.5% 넘으면 경고 (안경 부품은 약 25mm 안)
JOBS, LOCK = {}, threading.RLock()                 # RLock: 승인 → 검증을 한 잠금 안에서
MESH_CACHE = {}
CTYPE = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.json': 'application/json; charset=utf-8',
         '.csv': 'text/csv; charset=utf-8', '.md': 'text/plain; charset=utf-8', '.png': 'image/png', '.txt': 'text/plain; charset=utf-8'}


def rel(p):
    """화면에 보일 짧은 경로 (프로젝트 기준, 아니면 ~)."""
    p = os.path.abspath(os.path.expanduser(p))
    if p.startswith(ROOT + os.sep): return os.path.relpath(p, ROOT)
    home = os.path.expanduser('~')
    return '~' + p[len(home):] if p.startswith(home) else p


def results():
    out = []
    if os.path.isdir(OUT):
        for n in os.listdir(OUT):
            v = os.path.join(OUT, n, 'viewer.json')
            if os.path.isfile(v):
                try:
                    d = json.load(open(v, encoding='utf-8'))
                except (OSError, ValueError):
                    continue
                out.append(dict(name=n, mtime=os.path.getmtime(v), scan=rel(d['inputs']['scan']), path=rel(d['inputs']['path']),
                                classes=d['summary']['classes'], local=d['options']['local'], failed=bool(d.get('failed'))))
    return sorted(out, key=lambda r: -r['mtime'])


def running_job():
    with LOCK:
        return next((j for j in list(JOBS.values()) if j['state'] == 'running'), None)


JOB_KEYS = ('id', 'kind', 'name', 'state', 'status', 'rc', 'started', 'ended', 'scan', 'path', 'mode', 'fuse', 'aid', 'part', 'dispense', 'logfile', 'auto',
            'image2d', 'pressure', 'pressure_unit', 'nozzle')    # 2026-11-04: 촬영 2D · 토출 압력·노즐 (로봇 실행 한 줄은 runs.jsonl 에 속도까지)
JOBS_LOCK = threading.Lock()


def record_job(job):
    """끝난 작업 한 줄을 jobs.jsonl 에 (대시보드를 다시 띄워도 «기록» 페이지에 남게). 촬영·보정 작업은 출력도 logs/ 에 파일로."""
    try:
        if not job.get('logfile'):
            fn = os.path.join(LOG_DIR, '%s_%s.log' % (time.strftime('%Y%m%d_%H%M%S', time.localtime(job['started'])), job.get('kind') or job['stage']))
            with open(fn, 'w', encoding='utf-8') as f: f.write('\n'.join(job['log']) + '\n')
            job['logfile'] = fn
        row = {k: job.get(k) for k in JOB_KEYS}
        row['kind'] = row['kind'] or job.get('stage')
        with JOBS_LOCK, open(JOBS_FILE, 'a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    except (OSError, TypeError, ValueError) as e:
        say('작업 기록을 못 남겼다: %s' % e)


def captures(n=None):
    """스캔 폴더 index.csv 의 촬영 목록 (새것부터) — [{job, time, file, orig, path, mode}]."""
    try:
        with open(os.path.join(args.scan_dir, 'index.csv'), encoding='utf-8') as f:
            rows = [l.rstrip('\n').split(',') for l in f][1:]
    except OSError:
        return []
    return [dict(zip(('job', 'time', 'file', 'orig', 'path', 'mode'), r)) for r in reversed(rows[-n:] if n else rows)]


def add_scan_job(approvals, caps=None):
    """승인 기록의 스캔 이름(2026-10-29 것은 옮기기 전 zivid_… 이름)에 작업번호를 붙인다 → a['scan_job']."""
    caps = captures() if caps is None else caps
    jobs_of = {c['orig']: c['job'] for c in caps if c.get('orig') and c.get('job')}
    file_of = {c['orig']: c['file'] for c in caps if c.get('orig') and c.get('file')}
    for a in approvals:
        b = os.path.basename(a.get('scan') or '')
        a['scan_job'] = jobs_of.get(b) or None
        now = os.path.join(args.scan_dir, file_of[b]) if b in file_of else a.get('scan')       # 스캔 파일의 지금 위치 («기록» 페이지 3D 보기)
        a['scan_now'] = now if now and os.path.isfile(now) else None
    return approvals


def history(n=300):
    """«기록» 페이지: 작업(지금 도는 것 + jobs.jsonl 새것부터), 로봇 승인(part 마다 10개), 촬영 목록(index.csv), 서버 기록, 상태."""
    jobs = []
    try:
        with open(JOBS_FILE, encoding='utf-8') as f:
            for l in collections.deque(f, maxlen=n):
                try: jobs.append(json.loads(l))
                except ValueError: pass
    except OSError:
        pass
    jobs.reverse()
    j = running_job()
    if j: jobs.insert(0, dict({k: j.get(k) for k in JOB_KEYS}, kind=j.get('kind') or j['stage'], stage=j['stage']))
    for jb in jobs:                                         # 모드 칸은 Origin · Swift · Precise 로 (예전 C11 · bend · none 기록도)
        if jb.get('mode'): jb['mode'] = align_label(jb['mode'], jb.get('name') if jb.get('kind') in ('capture', 'correct') else None)
    caps = captures(n)
    for c in caps:
        if c.get('mode'): c['mode'] = align_label(c['mode'])
    for c in caps:                                          # 촬영 때 같이 찍은 2D 컬러 (2026-11-04 부터)
        img = image2d_of(os.path.join(args.scan_dir, c.get('file') or ''))
        c['image2d'] = img if c.get('file') and os.path.isfile(img) else None
    disk = {}
    for k, d in (('records', REC if REC_OK else OUT), ('system', '/')):
        try:
            u = shutil.disk_usage(d); disk[k] = dict(path=d, free_gb=round(u.free / 1e9, 1), total_gb=round(u.total / 1e9, 1))
        except OSError:
            pass
    srv = log_recent()
    rb = None
    if ROBOT and ROBOT.ok:
        pr = ROBOT.processes()
        rb = dict(approvals=ROBOT.approvals(None, 10), procs=pr, drift=ROBOT.drift(HOME_WS), tcp=ROBOT.tcp_range(),
                  block_start=ROBOT.preflight(pr, start=True), block_verify=ROBOT.preflight(pr, start=False))
        for a in add_scan_job(rb['approvals'], captures()):
            a['logs'] = sorted((f for f in os.listdir(a['dir']) if f.endswith('.log')), reverse=True) if os.path.isdir(a['dir']) else []
    return dict(jobs=jobs, captures=caps, robot=rb, server=[dict(t=t, l=l) for t, l in srv[-400:]], disk=disk,
                records=REC if REC_OK else None, scan_dir=args.scan_dir, out_dir=OUT, log_dir=LOG_DIR)


SCAN_PTS = {}                                      # 마지막으로 보낸 스캔 점 (경로, 수정 시각) → 바이너리


def scan_points(p, n=400_000):
    """«기록» 페이지 3D 보기: 스캔 폴더 안의 PCD 점(카메라 좌표 mm)을 n 개 안으로 골고루 줄여
    [uint32 원래 점 수][uint32 보낸 점 수][float32 x,y,z …] 로. 스캔 폴더(SCAN_DIRS) 밖은 거절."""
    rp = os.path.realpath(p or '')
    roots = [os.path.realpath(os.path.expanduser(d)) for d in SCAN_DIRS]
    if not rp.lower().endswith('.pcd') or not any(rp.startswith(r + os.sep) for r in roots) or not os.path.isfile(rp):
        raise ValueError('열 수 없는 스캔: %s' % p)
    key = (rp, os.path.getmtime(rp))
    if key not in SCAN_PTS:
        P = sr.cols(sr.read_pcd(rp)[2], 'xyz')
        P = P[np.isfinite(P).all(1)]
        m = len(P)
        if m > n: P = P[np.random.default_rng(0).choice(m, n, replace=False)]
        SCAN_PTS.clear()
        SCAN_PTS[key] = struct.pack('<II', m, len(P)) + P.astype('<f4').tobytes()
    return SCAN_PTS[key]


def robot_csv():
    """로봇이 지금 쓰는 경로 CSV — config/path_preview.yaml 의 csv_file (작업 공간 기준 상대 경로) 의 절대 경로, 없으면 None."""
    try:
        txt = open(os.path.join(ROBOT_PKG, 'config', 'path_preview.yaml'), encoding='utf-8').read()
    except OSError:
        return None
    m = re.search(r'^\s*csv_file:\s*([^\s#]+)', txt, re.M)
    if not m: return None
    ws = os.path.dirname(os.path.dirname(os.path.dirname(ROBOT_PKG)))         # …/<작업 공간>/src/frcobot_ros2/<패키지>
    p = m.group(1) if os.path.isabs(m.group(1)) else os.path.join(ws, m.group(1))
    return os.path.realpath(p) if os.path.isfile(p) else None


def inputs():
    scans = [dict(path=r['path'], show=rel(r['path']), name=os.path.basename(r['path']), time=r['time'], named=r['named'],
                  points=r['points'], frame=r['frame'], mb=os.path.getsize(r['path']) / 1e6) for r in sr.list_scans(SCAN_DIRS)]
    rc = robot_csv()
    keys = ROBOT.part_keys() if ROBOT and ROBOT.ok else {}            # 로봇 part 경로(또는 내용이 같은 파일)면 목록에 part 표시 — 승인할 수 있는 것
    paths = [dict(path=r['path'], show=rel(r['path']), name=os.path.basename(r['path']), time=r['mtime'], note=r['note'],
                  robot=bool(rc) and os.path.realpath(r['path']) == rc, part=ROBOT.part_of(r['path'], keys) if keys else None)
             for r in sr.list_path_csvs(PATH_DIRS) if path_listed(r['path'])]
    j = running_job()
    return dict(scans=scans, paths=paths, results=results(), scan_dir=rel(args.scan_dir), path_dir=rel(args.path_dir),
                running=dict(id=j['id'], name=j['name'], stage=j['stage'], auto=j.get('auto')) if j else None, ros_domain=str(args.ros_domain),
                defaults=dict(radius=sr.LOC_R_MM, tol=sr.TOL_MM, limit=sr.LIMIT_MM, field_radius=sr.FIELD_R_MM))


# ---------------------------------------------------------------- CAD 메시 (보기용, 정합 단위별)
def cad_mesh(mesh, exclude):
    """path_generator/work/<mesh>(brep_mesh_*.npz) + 같은 태그의 brep_meta → 정합 단위(scanreg.zone_name)별 정점·삼각형, exclude 부품 제외.
    바이너리: uint32 머리 길이 | 머리 JSON(4바이트 배수로 채움) | 단위마다 float32 정점(nv×3) · uint32 삼각형(nt×3)."""
    key = (mesh, tuple(sorted(exclude)))
    if key in MESH_CACHE: return MESH_CACHE[key]
    if not re.fullmatch(r'brep_mesh_[\w.\-]+\.npz', mesh or ''):
        raise ValueError('메시 이름이 이상하다: %r' % mesh)
    fn = os.path.join(WORK, mesh)
    meta_fn = os.path.join(WORK, mesh.replace('brep_mesh_', 'brep_meta_').replace('.npz', '.json'))
    z = np.load(fn)
    VP, VF, TRI = z['VP'].astype('<f4'), z['VF'], z['TRI']
    m = json.load(open(meta_fn, encoding='utf-8'))
    zof = np.array([sr.zone_name(m[str(i)]['part'], m[str(i)]['center'][0]) if m[str(i)]['part'] not in exclude else ''
                    for i in range(len(m))], object)
    tz = zof[VF[TRI[:, 0]]]
    names = sorted(set(zof) - {''}, key=lambda n: (n != sr.JIG, n))
    hdr, chunks, off = [], [], 0
    for nm in names:
        t = TRI[tz == nm]
        if not len(t): continue
        u, inv = np.unique(t.ravel(), return_inverse=True)
        pos, idx = VP[u].tobytes(), inv.reshape(-1, 3).astype('<u4').tobytes()
        hdr.append(dict(name=nm, nv=int(len(u)), nt=int(len(t)), pos_off=off, idx_off=off + len(pos)))
        chunks += [pos, idx]
        off += len(pos) + len(idx)
    h = json.dumps(dict(mesh=mesh, exclude=sorted(exclude), zones=hdr)).encode('utf-8')
    h += b' ' * (-len(h) % 4)
    blob = struct.pack('<I', len(h)) + h + b''.join(chunks)
    MESH_CACHE[key] = blob
    return blob


# ---------------------------------------------------------------- 보정 실행 (scan_correct.py 그대로, 한 번에 하나)
def correct_cmd(scan, path, p):
    """scan_correct.py 명령과 결과 폴더 이름. 이 서버를 python3 -s 로 띄웠으면(사용자 site 의 numpy 와 시스템 scipy 충돌 회피) 그대로 넘긴다."""
    # 대시보드 모드는 휨 모델 둘만 (2026-10-29 비교 뒤 경로 주변·면 보간·강체만은 뺌 — scan_correct.py 에는 남아 selftest·bend_eval 이 쓴다)
    mode = str(p.get('mode') or 'bend_local')
    if mode not in ('bend', 'bend_local'): raise ValueError('mode 는 bend_local(휨 모델 + 경로 실측) 또는 bend(휨 모델) — 받은 값 %r' % mode)
    # Swift «실측 휨 맞춤» = scan_correct.py (예전 정합 1번, 화면은 bend 만) / Precise «CAD 휨 정합·지그 비관통» = c8_correct.py (Swift 결과 폴더에 C11 보정 경로)
    # 결과 폴더 꼬리: Swift __swift (bend_local 은 __swift_local), Precise __precise — 2026-11-05 모드 이름 통일 전 폴더는 __bend · __c8 (align_name 이 둘 다 읽음)
    algo = str(p.get('algo') or 'ag')
    if algo == 'none': raise ValueError('Origin(정합 없음) 은 촬영·보정을 하지 않는다 — «작업 시작» 으로 원본 경로를 바로 실행')
    if algo not in ('ag', 'c8'): raise ValueError('algo 는 ag(Swift) 또는 c8(Precise) — 받은 값 %r' % algo)
    name = sr.out_name(path, scan, True, 'path') + ('__precise' if algo == 'c8' else '__swift' if mode == 'bend' else '__swift_local')
    cmd = [sys.executable] + (['-s'] if sys.flags.no_user_site else []) + [
        '-u', os.path.join(HERE, 'c8_correct.py' if algo == 'c8' else 'scan_correct.py'), '--scan', scan, '--path', path, '--out', os.path.join(OUT, name)]
    if ROBOT_PKG: cmd += ['--robot-pkg', ROBOT_PKG]                # 로봇 로더 검사도 로봇이 실제로 쓰는 패키지로
    cmd += ['--local-mode', 'bend'] + (['--bend-detail'] if mode == 'bend_local' else [])   # bend_local = 휨 모델 + 경로 자리 실측
    if p.get('no_scale'): cmd.append('--no-scale')
    if p.get('stability'): cmd.append('--stability')       # 자세 불확실도 진단 (약 14초, 보정값과 무관)
    for k, a in (('radius', '--radius'), ('tol', '--tol'), ('limit', '--limit'), ('field_radius', '--field-radius')):
        if p.get(k) not in (None, ''):
            cmd += [a, '%g' % float(p[k])]
    return name, cmd


def c11_server_start():
    """Precise 정합(sg_fast C11)의 상주 서버를 미리 띄운다 (2026-11-03 사용자 «대시보드 킬때 자동으로 올려두면»): c8_correct.py --ensure-server
    — 이미 떠 있으면 그대로, 준비는 뒤에서 약 1분. 대시보드를 꺼도 서버는 남는다 (끄기: c8_correct.py --stop-server). AIGLASS_C11_SERVER=0 이면 안 띄움."""
    if os.environ.get('AIGLASS_C11_SERVER') == '0': return
    try:
        subprocess.Popen([sys.executable] + (['-s'] if sys.flags.no_user_site else []) + ['-u', os.path.join(HERE, 'c8_correct.py'), '--ensure-server'],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        say('Precise 정합(C11) 상주 서버 확인·기동 (뒤에서 약 1분)')
    except OSError as e:
        say('Precise 정합(C11) 상주 서버를 못 띄움: %s' % e)


CAM_MODES = {'warm': '예열 유지', 'proj': '투사광', 'off': '쉼'}
CAM_MODE_FILE = os.path.join(HERE, 'out', 'camera_mode.json')   # 고른 대기 모드 (대시보드를 다시 띄워도 그대로)


def load_cam_mode():
    try:
        with open(CAM_MODE_FILE, encoding='utf-8') as f: m = json.load(f).get('mode')
    except (OSError, ValueError, AttributeError):
        m = None
    return m if m in CAM_MODES else 'proj'              # 기본 투사광 대기 (2026-10-30 사용자 방침 — camera_capture.py 머리말)


def cam_cfg(name):
    """촬영 설정 이름 → 경로 (이름만이면 <zivid-ws>/src/config 안)."""
    p = os.path.expanduser(name)
    return p if os.sep in p else os.path.join(os.path.expanduser(args.zivid_ws), 'src', 'config', p)


def capture_cmd(mode='warm'):
    """camera_capture.py --serve 를 ROS 2 + zivid_ws 환경(ROS setup.bash + zivid_ws local_setup.bash 를 source 한 bash)에서 — 이 서버는 ROS 없이 띄워도 된다.
    zivid_ws 는 local_setup 만: setup.bash 는 빌드 때 깔려 있던 ~/unicon/install·lite6_ws 까지 끌고 온다 (2026-11-04 aiglass_ws 통합).
    -s 없이: zivid_ws 노드들과 같은 파이썬 환경(사용자 site 의 numpy 2)."""
    zws = os.path.expanduser(args.zivid_ws)
    sh = ('source "$1" >/dev/null 2>&1 || { echo "[camera] ROS 2 setup 을 못 읽었다: $1 (--ros-setup)"; exit 1; }; '
          'source "$2/install/local_setup.bash" >/dev/null 2>&1 || { echo "[camera] zivid_ws 를 못 읽었다: $2 (--zivid-ws)"; exit 1; }; '
          'shift 2; exec python3 -u "$@"')
    cmd = ['bash', '-c', sh, 'camera_capture', args.ros_setup, zws, os.path.join(HERE, 'camera_capture.py'), '--zivid-ws', zws, '--serve', '--mode', mode,
           '--settings', cam_cfg(args.capture_settings), '--fill-settings', cam_cfg(args.fill_settings) if args.fill_settings else '']   # 빈 채움 = 한 장
    return cmd, dict(os.environ, ROS_DOMAIN_ID=str(args.ros_domain), PYTHONUNBUFFERED='1')


class Camera:
    """camera_capture.py --serve 를 띄워 두고 요청마다 찍는다 — ROS 환경·노드 준비(약 2.7초)를 매번 하지 않는다. 죽어 있으면 다음 요청에 다시 띄운다.
    «촬영» 은 --shots 장 연속(마지막 장만). 쉬는 동안은 고른 대기 모드(mode — 예열 유지·투사광·쉼, CAM_MODE_FILE 에 남김)이고,
    로봇이 움직이면(대시보드 실행 hold + 도우미가 보는 /joint_states) 모드와 상관없이 투사광 (camera_capture.py 머리말).
    «카메라» 화면용으로 도우미가 쉬는 동안 보내는 'state' 줄(live), 지금 하는 요청(busy), 이번에 띄운 뒤의 촬영(hist)·로봇 움직임 구간(holds),
    overlay 드라이버가 알려 주는 온도(temps — 파일로는 camera_logger 가 기록 폴더 camera/status_<일자>.csv 에)를 갖고 있는다."""

    SHOT = re.compile(r'\[camera\] 촬영 (\d+)/(\d+)|\[camera\] 촬영 \(')
    REREF = re.compile(r'Jig re-reference: ([-+\d.]+) mm \(jig edge band, ([\d,]+) points\)')
    SAVED = re.compile(r'저장 ([\d.]+) MB \(([\d.]+)초\)')

    def __init__(self):
        self.proc, self.lock, self.sink, self.res, self.ev = None, threading.Lock(), None, [], None
        self.live, self.busy = None, None
        self.hist, self.holds, self.temps = collections.deque(maxlen=50), collections.deque(maxlen=200), collections.deque(maxlen=30000)
        self.mode = load_cam_mode()
        self.load_temps()

    def start(self):
        if self.proc and self.proc.poll() is None: return
        cmd, env = capture_cmd(self.mode)
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, env=env)
        threading.Thread(target=self.reader, args=(self.proc,), daemon=True).start()

    def reader(self, proc):
        for line in proc.stdout:
            line = line.rstrip('\n')
            if line.startswith('state '):
                self.on_state(line[6:])
                continue
            m = re.match(r'(done|hold|health|mode) (\d)', line)
            if m:
                self.res.append(int(m.group(2)))
                if self.ev: self.ev.set()
                continue
            if self.busy is not None and self.busy['kind'] == 'capture': parse_shot(self.busy['shots'], line)
            if self.sink is not None and '· 대기 (줄마다' not in line: self.sink.append(line)
            else: say('%s' % line)      # 요청 사이·준비 줄 (시작할 때 등)
        if self.ev: self.ev.set()                                  # 도우미가 죽었다 → 기다리던 요청은 실패

    def on_state(self, txt):
        try:
            d = json.loads(txt)
        except ValueError:
            return
        self.live = d
        robot, open_ = bool(d.get('hold')), bool(self.holds) and self.holds[-1][1] is None   # 로봇 움직임 구간 (도우미가 hold = 실행·관절 움직임)
        if robot and not open_: self.holds.append([d.get('t') or time.time(), None])
        elif not robot and open_: self.holds[-1][1] = d.get('t') or time.time()
        t = dig(d.get('cam'), 'State', 'CameraState', 'Temperature')
        row = [round(d.get('cam_t') or 0, 1)] + [fnum(t.get(k)) for k in camst.TEMP_KEYS] if isinstance(t, dict) else None
        if row and row[0] and all(v is not None for v in row[1:]) and any(row[1:]) and (not self.temps or row[0] > self.temps[-1][0]):
            self.temps.append(row)                                    # 파일로는 기록 스레드가 status_<일자>.csv 에 (camera_logger)

    def load_temps(self):
        """오늘·어제 온도 기록 — 카메라 기록의 status_<일자>.csv (온도 시각·다섯 곳), 처음 며칠 것은 temp_<일자>.csv (대시보드를 다시 띄워도 그래프가 이어지게)."""
        rows = {}
        for day in (time.time() - 86400, time.time()):
            d = time.strftime('%Y%m%d', time.localtime(day))
            for fn, tk, cols in (('temp_%s.csv' % d, 'epoch', ('DMD', 'General', 'LED', 'Lens', 'PCB')), ('status_%s.csv' % d, '온도 시각', ('DMD', 'General', 'LED', 'Lens', 'PCB'))):
                try:
                    with open(os.path.join(CAM_DIR, fn), encoding='utf-8', newline='') as f:
                        for r in csv.DictReader(f):
                            try: rows[round(float(r[tk]), 1)] = [float(r[c]) for c in cols]
                            except (KeyError, TypeError, ValueError): pass
                except OSError:
                    pass
        self.temps.extend([t] + v for t, v in sorted(rows.items()))

    def cancel(self):
        """지금 하는 촬영 취소 (2026-11-05 사용자 «촬영 중 [작업 중단]이면 카메라 촬영도 멈추게») → 보냈나.
        도우미에 SIGUSR1 — 지금 장을 기다리지 않고 남은 장·2D 를 건너뛰어 'done 1' 로 답한다 (camera_capture.py CANCEL).
        도우미가 요청 줄을 읽기 전에 닿으면 그 요청에서 깃발을 내리므로, 이 촬영이 끝날 때까지 0.5초마다 다시 보낸다 (길어야 20초)."""
        b, p = self.busy, self.proc
        if not (b and b['kind'] == 'capture' and p and p.poll() is None): return False
        if b.get('cancel'): return True
        b['cancel'] = True

        def nag():
            t_end = time.time() + 20
            while self.busy is b and p.poll() is None and time.time() < t_end:
                try: os.kill(p.pid, signal.SIGUSR1)            # bash -c '… exec python3' 라 p.pid 가 도우미 파이썬
                except OSError: return
                time.sleep(0.5)
        threading.Thread(target=nag, daemon=True).start()
        return True

    def request(self, req, log, timeout, kind):
        """도우미에 요청 한 줄 → 답 숫자 목록 (진행 줄은 log 에)."""
        with self.lock:
            self.sink, self.res, self.ev = log, [], threading.Event()
            self.busy = dict(kind=kind, t0=time.time(), shots=[], **({'n': args.shots} if kind == 'capture' else {}))
            try:
                self.start()
                self.proc.stdin.write(json.dumps(req) + '\n')
                self.proc.stdin.flush()
                if not self.ev.wait(timeout): log.append('[camera] %s %d초 안에 답이 없다' % ({'capture': '촬영', 'capture2d': '2D 촬영', 'hold': 'hold', 'health': '자체 점검', 'mode': '대기 모드'}[kind], timeout))
            except (OSError, ValueError) as e:
                log.append('[camera] 촬영 도우미를 못 띄웠다: %s' % e)
            res, b = self.res[:1], self.busy
            if kind == 'capture':
                c = dict(t0=b['t0'], t1=time.time(), ok=res == [0], out=req.get('out'), shots=b['shots'], n=b.get('n'))
                self.hist.append(c)
                if not res and self.proc and self.proc.poll() is None: self.proc.kill()
            self.sink, self.busy = None, None
        try:                                                          # 카메라 기록 (camera/)
            if kind == 'capture':
                dz = ' → '.join('%+.3f' % x['dz'] for x in c['shots'] if x.get('dz') is not None)
                last = c['shots'][-1] if c['shots'] else {}
                CAMREC.row('dash_captures', c['t0'], ['저장' if c['ok'] else '실패', len(c['shots']), dz, last.get('n'), last.get('mb'),
                                                      round(c['t1'] - c['t0'], 1), os.path.basename(c['out'] or '')])
                CAMREC.event('대시보드', 'INFO' if c['ok'] else 'WARN', '촬영 %s (%d장, jig 보정 %s mm, %.0f초) %s'
                             % ('저장' if c['ok'] else '실패', len(c['shots']), dz or '–', c['t1'] - c['t0'], os.path.basename(c['out'] or '')), c['t0'])
            elif kind == 'hold':
                CAMREC.event('대시보드', 'INFO' if res == [0] else 'WARN', '로봇 실행 %s %s' % ('시작 → 투사광' if req['hold'] else '끝 → 대기 모드 %s' % CAM_MODES[self.mode],
                                                                                         '' if res == [0] else '실패'))
            elif kind == 'mode':
                CAMREC.event('대시보드', 'INFO' if res == [0] else 'WARN', '대기 모드 %s %s' % (CAM_MODES[req['mode']], '' if res == [0] else '실패'))
            elif kind == 'capture2d':
                CAMREC.event('대시보드', 'INFO' if res == [0] else 'WARN', '2D 시험 촬영 %s %s' % ('저장' if res == [0] else '실패', os.path.basename(req.get('only2d') or '')))
            elif kind == 'health':
                CAMREC.event('대시보드', 'INFO' if res == [0] else 'WARN', '자체 점검 %s' % ('요청 — 결과는 status·«카메라» 페이지' if res == [0] else '실패'))
        except OSError as e:
            say('카메라 기록을 못 남겼다: %s' % e)
        return res

    def capture(self, out, log, timeout=None, fuse=1):
        """out 에 --shots 장 연속으로 찍어 마지막 장만 → 0 성공 / 1 실패. 진행 줄은 log 에.
        fuse = 남길 장을 몇 장 찍어 합칠지 (1 = --capture-settings 한 장, 2·3 = --fuse-settings 앞 2·3개를 차례로 찍어 합침 — fuse_chain)."""
        chain = fuse_chain(fuse)
        log.append('[camera] 남길 장: %s' % (' + '.join(os.path.basename(f).replace('_capture_setting.yml', '') for f in chain)
                                              + (' %d장 합침' % len(chain) if len(chain) > 1 else ' 한 장')))
        img = image2d_of(out) if args.image_2d_settings else None      # 3D 바로 뒤 2D 컬러 1장 (실패해도 3D 는 그대로 — 도우미가 '[camera] 2D …' 줄로)
        timeout = timeout or 45 * max(1, args.shots) + 15 + 35 * (len(chain) - 1) + (20 if img else 0)   # 한 장 최대 40초 + 여유, 합칠 장마다 약 25초, 2D 약 3초
        res = self.request(dict({'out': out, 'shots': args.shots, 'chain': chain},
                                **({'image2d': img, 'settings2d': os.path.abspath(os.path.expanduser(args.image_2d_settings))} if img else {})), log, timeout, 'capture')
        if not res: log.append('[camera] 촬영 도우미를 다시 띄운다')
        return 0 if res == [0] else 1

    def capture2d(self, out, settings2d, log, timeout=45):
        """2D 컬러 1장만 out(.png) 에 (settings2d 설정 파일) → 0 성공 / 1 실패 (2026-11-05 개발자 모드 2D 시험 촬영).
        투사광은 도우미가 찍는 동안 끄고 대기 모드로 되돌린다 (camera_capture.py capture2d_only)."""
        res = self.request({'only2d': out, 'settings2d': os.path.abspath(os.path.expanduser(settings2d))}, log, timeout, 'capture2d')
        if not res: log.append('[camera] 촬영 도우미를 다시 띄운다')
        return 0 if res == [0] else 1

    def hold(self, on, log):
        """대시보드 로봇 실행 동안 on: 모드와 상관없이 투사광 (대기 노드 촬영 멈춤 — 작업 중 찍는 모습이 안 보이게, 온도는 유지).
        off: 대기 모드로 (관절이 아직 움직이면 도우미가 멈출 때까지 투사광). 진행 줄은 log 에. → 성공 여부"""
        return self.request({'hold': bool(on)}, log, 30, 'hold') == [0]

    def set_mode(self, mode, log):
        """대기 모드를 바꾸고 파일에 남긴다 → 성공 여부 (도우미가 촬영 중이면 끝난 뒤에 바뀐다)."""
        if mode not in CAM_MODES: raise ValueError('없는 대기 모드: %r' % mode)
        self.mode = mode
        try:
            os.makedirs(os.path.dirname(CAM_MODE_FILE), exist_ok=True)
            with open(CAM_MODE_FILE, 'w', encoding='utf-8') as f: json.dump(dict(mode=mode, t=time.time()), f)
        except OSError as e:
            log.append('[camera] 대기 모드를 파일에 못 남겼다: %s' % e)
        return self.request({'mode': mode}, log, 90, 'mode') == [0]

    def health(self, log):
        """카메라 자체 점검 (overlay 드라이버 /camera_health) → 성공 여부."""
        return self.request({'health': True}, log, 40, 'health') == [0]


def image2d_of(scan):
    """스캔 PCD 와 같이 찍은 2D 컬러 이미지 경로 (scans/20261104_009.pcd → scans/20261104_009_2d.png)."""
    return os.path.splitext(scan)[0] + '_2d.png'


def fuse_chain(fuse):
    """«촬영 장수» → 남길 장 촬영 설정 경로 목록 (1 = --capture-settings 한 장, 2·3 = --fuse-settings 앞 2·3개)."""
    fuse = int(fuse or 1)
    if fuse not in (1, 2, 3): raise ValueError('촬영 장수는 1~3 — 받은 값 %r' % fuse)
    if fuse == 1: return [cam_cfg(args.capture_settings)]
    names = [f.strip() for f in args.fuse_settings.split(',') if f.strip()]
    if len(names) < fuse: raise ValueError('--fuse-settings 에 설정이 %d 개뿐이라 %d장 합치기를 못 한다' % (len(names), fuse))
    return [cam_cfg(f) for f in names[:fuse]]


def parse_shot(shots, line):
    """촬영 도우미 줄 → shots 에 장마다 {dz: jig 띠 재기준 값 mm, n: 띠 점 수, mb, sec}."""
    m = Camera.SHOT.search(line)
    if m: shots.append(dict(i=int(m.group(1) or 1), dz=None, n=None, mb=None, sec=None))
    elif shots:
        m = Camera.REREF.search(line)
        # 2·3장 합치기(chain, --fill-settings)는 남길 장에서 재기준 줄이 장마다 하나(주 → 채움 …) — 주 촬영 값을 남긴다
        if m and shots[-1]['dz'] is None: shots[-1].update(dz=float(m.group(1)), n=int(m.group(2).replace(',', '')))
        m = Camera.SAVED.search(line)
        if m: shots[-1].update(mb=float(m.group(1)), sec=float(m.group(2)))


def dig(d, *keys):
    for k in keys:
        if not isinstance(d, dict): return None
        d = d.get(k)
    return d


def fnum(v, scale=1.0):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x < 0 and scale != 1.0 else x * scale


CAM = Camera()
CAMLOG = camst.CameraLogs()
CAM_SETTINGS = cam_cfg(args.capture_settings)   # «촬영» 남길 장(주 촬영) 설정 — 도우미에 --settings 로 넘김


def cam_settings(live):
    """촬영 설정 — 도우미가 알려 준 주 촬영 설정 파일 (state 줄의 settings), 없으면 camera_capture.py 기본."""
    f = (live or {}).get('settings')
    return camst.settings_info(os.path.join(os.path.dirname(CAM_SETTINGS), os.path.basename(f)) if f else CAM_SETTINGS)


def dash_captures(n=30):
    """대시보드 촬영 (새것부터) — 이번에 띄운 뒤의 것(CAM.hist) + 지난 실행의 촬영 작업 기록 파일(logs/<시각>_capture.log)."""
    out = [dict(c, live=True) for c in CAM.hist]
    if CAM.busy and CAM.busy['kind'] == 'capture':
        out.append(dict(t0=CAM.busy['t0'], t1=None, ok=None, shots=CAM.busy['shots'], n=CAM.busy.get('n'), running=True))
    seen = [c['t0'] for c in out]
    for fn in sorted(glob.glob(os.path.join(LOG_DIR, '*_capture.log')))[-n:]:
        try:
            t0 = time.mktime(time.strptime(os.path.basename(fn)[:15], '%Y%m%d_%H%M%S'))
        except ValueError:
            continue
        if any(abs(t0 - t) < 10 for t in seen): continue
        shots, saved = [], None
        try:
            with open(fn, encoding='utf-8', errors='replace') as f:
                for l in f:
                    parse_shot(shots, l)
                    if l.startswith('[camera]') and ('스캔 점검' in l or 'saved' in l): saved = True
        except OSError:
            continue
        if not shots: continue
        last = shots[-1]
        out.append(dict(t0=t0, t1=t0 + sum(x['sec'] or 0 for x in shots) + 3, ok=last['sec'] is not None, shots=shots, n=len(shots), file=fn))
    return sorted(out, key=lambda c: -c['t0'])[:n]


def cam_condense(cs):
    """overlay 드라이버 /camera_state 답(parse_zivid 한 것) → 화면에 쓰는 것만."""
    if not isinstance(cs, dict) or 'State' not in cs: return None
    st, info = dig(cs, 'State', 'CameraState') or {}, dig(cs, 'Info', 'CameraInfo') or {}
    lf, ls, hh = dig(cs, 'LastFrameInfo', 'FrameInfo'), dig(cs, 'LastFrameState', 'CameraState'), dig(cs, 'Health', 'CameraHealth')
    temp = lambda d: {k: fnum(dig(d, 'Temperature', k)) for k in camst.TEMP_KEYS}
    frame = None
    if lf:
        try: ft = calendar_utc(lf.get('TimeStamp'))
        except ValueError: ft = None
        m = lf.get('Metrics') or {}
        frame = dict(t=ft, capture_ms=fnum(m.get('CaptureTime'), 1e-3), acq_ms=fnum(m.get('AcquisitionTime'), 1e-3),
                     throttle_ms=fnum(m.get('ThrottlingTime'), 1e-3), packet_loss=dig(lf, 'Diagnostics', 'PacketLoss') == 'yes',
                     temp=temp(ls) if ls else None)
    health = None
    if hh:
        val = lambda v: None if v in (None, '', '__not_set__') else v
        items = [('온도 DMD', dig(hh, 'Temperature', 'DMD')), ('온도 LED', dig(hh, 'Temperature', 'LED')), ('온도 렌즈', dig(hh, 'Temperature', 'Lens')),
                 ('팬', hh.get('Fan')), ('메모리', hh.get('Memory')), ('전송 속도 (Mbps)', hh.get('MaxTransferSpeed')),
                 ('현장 검증 (infield verification)', hh.get('InfieldVerification'))]
        health = dict(t=fnum(cs.get('HealthTime')), overall=hh.get('Overall'),
                      items=[dict(name=n, status=(d or {}).get('Status'), value=val((d or {}).get('Value'))) for n, d in items if isinstance(d, dict)])
    corr = cs.get('CameraCorrection') or {}
    return dict(status=st.get('Status'), driver_status=cs.get('DriverStatus'), temp=temp(st), link=dig(st, 'Network', 'Ethernet', 'LinkSpeed'),
                ip=dig(st, 'Network', 'IPV4', 'Address'), firmware=info.get('FirmwareVersion'), hw=info.get('HardwareRevision'),
                model=info.get('ModelName'), serial=info.get('SerialNumber'), sdk=cs.get('SDK'),
                correction=dict(has=corr.get('Has') == 'yes', t=fnum(corr.get('Time'))) if corr else None, frame=frame, health=health)


def calendar_utc(s):
    """Zivid TimeStamp 'YYYY-MM-DD HH:MM:SS' (UTC) → epoch."""
    import calendar
    return calendar.timegm(time.strptime((s or '')[:19], '%Y-%m-%d %H:%M:%S'))


def camera_api(q):
    """«카메라» 화면 한 번에: 노드 기록 파일에서 읽은 이력 + 촬영 도우미의 지금 상태 + 대시보드 촬영 + 점검 목록."""
    now = time.time()
    try: h = float(q.get('h') or 3)
    except ValueError: h = 3.0
    since = now - h * 3600 if h > 0 else 0
    caps = dash_captures()
    s = CAMLOG.summary(since, dash=[(c['t0'], c.get('t1')) for c in caps])
    live = dict(CAM.live) if CAM.live else None
    cam = cam_condense(live.pop('cam', None)) if live else None
    if live: live['age'] = round(now - live['t'], 1)
    s.update(live=live, cam=cam, busy=CAM.busy, holds=[x for x in CAM.holds if (x[1] or now) >= since], dash_caps=caps,
             temps=[r for r in CAM.temps if r[0] >= since], settings=cam_settings(live), window_h=h, rec_dir=CAM_DIR,
             helper=bool(CAM.proc and CAM.proc.poll() is None), standby=CAM.mode, standby_modes=CAM_MODES)
    s['mode'], s['checks'] = camera_mode(s), camera_checks(s)
    return s


def ago(t, now=None):
    d = (now or time.time()) - t
    return '%.0f초 전' % d if d < 120 else '%.0f분 전' % (d / 60) if d < 7200 else '%.1f시간 전' % (d / 3600)


def camera_mode(s):
    """지금 카메라가 하는 일 → {key, label, detail}."""
    d, w, live, now = s['driver'], s['warm'], s['live'], s['now']
    if not d or d.get('gone'):
        return dict(key='off', label='카메라 드라이버 꺼짐', detail='카메라 대기 launch 필요')
    if s['busy'] and s['busy']['kind'] == 'capture2d':
        return dict(key='capture', label='2D 촬영 중', detail='%.0f초째' % (now - s['busy']['t0']))
    if s['busy'] and s['busy']['kind'] == 'capture':
        b = s['busy']
        return dict(key='capture', label='촬영 중 %d/%d' % (len(b['shots']) or 1, b.get('n') or 1), detail='%.0f초째' % (now - b['t0']))
    if live and live.get('hold'):
        h0 = next((x[0] for x in reversed(s['holds']) if x[1] is None), None)
        return dict(key='hold', label='로봇 동작 중 · 투사광', detail='%.0f분째' % ((now - h0) / 60) if h0 else '')
    m = (live or {}).get('mode')
    if m == 'proj' and not live.get('warming'):
        tr = temp_trend(s)
        return dict(key='proj' if live.get('proj_on') else 'projoff', label='투사광 대기' if live.get('proj_on') else '투사광 대기 · 꺼짐',
                    detail='흰 화면 · %s' % tr['label'] if live.get('proj_on') and tr else '흰 화면' if live.get('proj_on') else '다시 켜는 중')
    if m == 'off':
        return dict(key='idle', label='쉼', detail='촬영·투사광 없음')
    if not w or w.get('gone'):
        return dict(key='nowarm', label='예열 노드 없음', detail='예열 유지 촬영 안 돎')
    if w['phase'] == 'warmup':
        return dict(key='warmup', label='예열 중', detail='%.1f / %.0f분%s' % (w.get('elapsed_min') or 0, w.get('minutes') or 10, ' · 끝나면 투사광' if m == 'proj' else ''))
    if w['pauses'] and w['pauses'][-1][1]:
        return dict(key='other', label='다른 노드가 사용 중', detail='예열 유지 멈춤 · %s부터' % ago(w['pauses'][-1][0], now))
    last = d.get('last_cap')
    return dict(key='standby', label='예열 유지', detail='%s초마다%s' % ('%.0f' % w['interval'] if w.get('interval') else '?', ' · 마지막 ' + ago(last, now) if last else ''))


def temp_trend(s, win=300):
    """온도 변화 (지난 win 초) → {dmd, lens, label} — 렌즈 0.2 · DMD 0.5 °C 안이면 안정. 온도 기록이 짧으면 None."""
    rows = [r for r in CAM.temps if r[0] >= s['now'] - win - 60]
    if len(rows) < 2 or rows[-1][0] - rows[0][0] < win * 0.8 or s['now'] - rows[-1][0] > 60: return None
    a = next((r for r in rows if r[0] >= rows[-1][0] - win), rows[0])
    k = camst.TEMP_KEYS
    dd, dl = rows[-1][1 + k.index('DMD')] - a[1 + k.index('DMD')], rows[-1][1 + k.index('Lens')] - a[1 + k.index('Lens')]
    stable = abs(dl) <= 0.2 and abs(dd) <= 0.5
    return dict(dmd=dd, lens=dl, stable=stable, label='온도 안정' if stable else '데우는 중' if dd + dl > 0 else '식는 중')


def camera_temp(s):
    """지금 온도 {DMD…PCB, t} — overlay 드라이버 /camera_state, 없으면 마지막 촬영 순간 (드라이버 기록). 둘 다 없으면 None."""
    cam, d = s.get('cam'), s.get('driver') or {}
    if cam and cam.get('temp') and cam['temp'].get('DMD'):
        return dict(cam['temp'], t=(s.get('live') or {}).get('cam_t') or s['now'])
    f = (d.get('frames') or [None])[-1]
    return dict(zip(camst.TEMP_KEYS, f[1:6]), t=f[0]) if f else None


def camera_checks(s):
    """정밀도에 걸리는 것들 → [{label, state: ok|warn|bad|info, value, note}] — 짧게."""
    d, w, live, cam, now, out = s['driver'], s['warm'], s['live'] or {}, s['cam'], s['now'], []
    add = lambda label, state, value, note='': out.append(dict(label=label, state=state, value=value, note=note))
    if not d or d.get('gone'):
        add('카메라 드라이버', 'bad', '꺼짐')
        return out
    connected = d['status'][-1][1].startswith('Camera status changed to Connected') if d['status'] else False
    if cam and cam.get('status'): connected = cam['status'] == 'connected'
    add('연결', 'ok' if connected else 'bad', '연결됨' if connected else '끊김')
    if w:
        r = w['report']
        if w['phase'] == 'warmup':
            add('예열', 'warn', '%.1f / %.0f분' % (w.get('elapsed_min') or 0, w.get('minutes') or 10))
        else:
            tr = r.get('trend')
            add('예열', 'ok' if w.get('stable') is not False else 'warn', '끝 %s' % time.strftime('%H:%M', time.localtime(w['done'])) if w.get('done') else '끝',
                '드리프트 %+.3f · 추세 %s mm' % (r.get('drift') or 0, '%.3f' % tr if tr is not None else '?'))
        last = d.get('last_cap')
        if live.get('hold'):
            h0 = next((x[0] for x in reversed(s['holds']) if x[1] is None), None)
            add('대기', 'info', '투사광 (로봇 동작)', '%.0f분째' % ((now - h0) / 60) if h0 else '')
        elif live.get('mode') == 'proj' and live.get('warming'):
            add('대기', 'info', '예열 중', '끝나면 투사광')
        elif live.get('mode') == 'proj':
            add('대기', 'ok' if live.get('proj_on') else 'warn', '투사광' if live.get('proj_on') else '투사광 꺼짐', '' if live.get('proj_on') else '다시 켜는 중')
        elif live.get('mode') == 'off':
            add('대기', 'warn', '쉼', '촬영·투사광 없음')
        elif w['pauses'] and w['pauses'][-1][1]:
            add('대기', 'warn', '멈춤 (다른 노드)', ago(w['pauses'][-1][0], now) + '부터')
        elif w['phase'] == 'standby':
            late = last is not None and now - last > (w.get('interval') or 30) * 2 + 20
            add('대기', 'warn' if late else 'ok', '예열 유지 %.0f초마다' % (w.get('interval') or 30), '마지막 ' + ago(last, now) if last else '')
        kw = w.get('last_kw')
        if kw and live.get('mode', 'warm') == 'warm' and not live.get('hold'):
            dep = [p[1] for p in w['depth'] if p[0] >= now - 1800]
            add('대기 중 깊이', 'info', '%+.3f mm' % kw[2], '30분 %+.2f ~ %+.2f' % (min(dep), max(dep)) if dep else '')
    st, share = s['settings'], live.get('share')
    if share is None and w and w.get('settings'): share = w['settings'] == st.get('file')
    add('촬영 설정', 'ok' if share else 'warn' if share is False else 'info', '%s · %s' % (st.get('file', '').replace('_capture_setting.yml', ''), st.get('engine') or '?'),
        '예열 유지와 다름' if share is False else '')
    caps = [c for c in s['dash_caps'] if c.get('shots') and not c.get('running')]
    if caps:
        dz = [x['dz'] for x in caps[0]['shots'] if x.get('dz') is not None]
        add('최근 촬영 jig 보정', 'info', '%+.3f mm' % dz[-1] if dz else '–', ' → '.join('%+.3f' % v for v in dz) if len(dz) > 1 else '')
    t = camera_temp(s)
    if cam:
        hot = (t or {}).get('DMD') and t['DMD'] >= 50
        add('온도 DMD', 'warn' if hot else 'ok', '%.1f °C' % t['DMD'] if t else '–', '50 °C 넘음' if hot else '')
        tr = temp_trend(s)
        if tr: add('온도 변화', 'ok' if tr['stable'] else 'warn', tr['label'], 'DMD %+.1f · 렌즈 %+.1f °C / 5분' % (tr['dmd'], tr['lens']))
        f = cam.get('frame')
        if f and f.get('throttle_ms') is not None:
            add('열 제한', 'warn' if f.get('packet_loss') else 'info', '%.0f ms' % f['throttle_ms'], '패킷 손실' if f.get('packet_loss') else '')
        link = cam.get('link')
        add('연결 속도', 'ok' if link in ('link1Gbps', 'link2500Mbps', 'link5Gbps', 'link10Gbps') else 'warn', (link or '?').replace('link', ''))
        hh = cam.get('health')
        ov = ((hh or {}).get('overall') or '').lower()
        add('자체 점검', 'ok' if ov == 'ok' else 'bad' if ov == 'error' else 'warn' if ov == 'suboptimal' else 'info', hh.get('overall') if hh else '안 함')
    else:
        add('온도', 'info', '–', 'overlay 드라이버 필요')
    corr = (cam or {}).get('correction') or live.get('correction')
    if corr:
        add('현장 보정', 'ok' if corr.get('has') else 'info', time.strftime('%Y-%m-%d', time.localtime(corr['t'])) if corr.get('has') and corr.get('t') else '있음' if corr.get('has') else '없음')
    return out


def camera_logger():
    """카메라 기록 스레드 — 시작할 때 지난 실행분(노드 기록 파일)을 채우고, 10초마다 상태 한 줄 + 새 촬영·깊이·사건 (camera_status.Recorder)."""
    def dash():
        return [(c['t0'], c.get('t1')) for c in dash_captures()]
    try:
        n = CAMREC.backfill(CAMLOG, dash())
        if n: say('카메라 기록: 지난 실행 %d개 기록 파일에서 채움 → %s' % (n, rel(CAM_DIR)))
    except Exception as e:
        say('카메라 기록 채우기 오류: %s: %s' % (type(e).__name__, e))
    err = 0
    while True:
        try:
            b, live = camera_brief(), CAM.live or {}
            t = b['temp'] or {}
            d = CAMLOG.drv or {}
            w = CAMLOG.warm or {}
            row = [b['now'], b['mode']['key'], '%s · %s' % (b['mode']['label'], b['mode']['detail']), d.get('pid'), b['overlay'],
                   w.get('phase') if w and not w.get('gone') else None, live.get('hold'), live.get('projecting'),
                   round(b['now'] - d['caps'][-1]['t'], 1) if d.get('caps') else None, live.get('subs'), live.get('share')] \
                + [t.get(k) for k in camst.TEMP_KEYS] + [round(t['t'], 1) if t.get('t') else None]
            CAMREC.tick(CAMLOG, dash(), row)
            err = 0
        except Exception as e:
            err += 1
            if err in (1, 10, 100): say('카메라 기록 오류 (%d번째): %s: %s' % (err, type(e).__name__, e))
        time.sleep(10)


# ---------------------------------------------------------------- FR5 화면 (fr5.py · fr5_bridge.py, 2026-11-01)
FR5B = fr5.Bridge(args.ros_setup, args.ros_domain)
FR5_DESC = next((d for d in (os.path.join(ROBOT.ws, 'src', 'frcobot_ros2', 'fairino_description') if ROBOT else '',
                             os.path.join(os.path.dirname(ROOT), 'frcobot_ros2', 'fairino_description')) if d and os.path.isdir(d)), '')
FR5_MODEL = {}
HOME_WS = os.path.abspath(os.path.expanduser(args.home_ws))      # «홈 복귀» = bond_runner 의 h 와 같은 작업 공간·명령


def fr5_jig():
    """FR5 화면의 지그 — 경로 생성 대시보드·보정 화면과 같은 지그 CAD 메시(지그 CAD PCD 머리의 brep_mesh_*.npz, 자석 등 제외 부품 그대로 — /api/cad_mesh)를
    로봇이 쓰는 경로 CSV 첫 줄의 «로봇 = R·CAD + t» (mm) 로 놓는다."""
    head = sr.pcd_header(os.path.join(ROOT, 'path_generator', 'pcd', 'BONDING_FIXING_JIG_1015_mesh_0.1mm_no_magnet.pcd'))
    msh, ex = re.search(r'\((brep_mesh_\S+?\.npz)\)', head), re.search(r'excluded parts: (\S+)', head)
    csv = robot_csv() or (ROBOT.part_csv(1) if ROBOT and ROBOT.ok else None)
    if not msh or not csv: return None
    p = sr.read_path_csv(csv)
    if p['frame'] != 'robot_base': return None
    return dict(mesh=msh.group(1), exclude=ex.group(1).split(',') if ex else [], R=p['R'].tolist(), t=p['t'].tolist(), source=rel(csv))


def fr5_model():
    if not FR5_MODEL:
        if not FR5_DESC: raise ValueError('fairino_description 을 못 찾았다')
        FR5_MODEL.update(fr5.model(FR5_DESC, os.path.join(HOME_WS, 'src', 'frcobot_ros2', 'fairino5_v6_moveit2_config', 'config', 'init_set.yaml'),
                                   os.path.join(ROBOT_PKG, 'urdf', 'fr5_dispenser_tool.urdf')))
        try: FR5_MODEL['jig'] = fr5_jig()
        except (OSError, ValueError, SystemExit) as e:          # 지그는 없어도 로봇은 그린다
            FR5_MODEL['jig'] = None
            say('FR5 화면 지그를 못 놓았다: %s' % e)
    return FR5_MODEL


def fr5_home_block(pr, s):
    """홈 복귀를 막을 이유 (비면 됨) — 로봇 실행 시작과 같은 검사 + 로봇 상태 정상 + 제어가 떠서 관절값이 오는 중 + 다른 작업 없음.
    2026-11-01 20:27: E-stop 을 푼 직후 복구 감시가 «E-stop 풀림·활성화» 를 보내는 동안 «정상» 으로 보여 홈이 눌렸고, 제어(ros2_control)가 아직 안 떠
    init_set_home 이 «Fresh six-joint /joint_states feedback is unavailable» 로 두 번 거절 — 제어가 다시 뜬 뒤(20:29) 에는 HOME OK."""
    why = ROBOT.preflight(pr, start=True) if ROBOT and ROBOT.ok else ['로봇 실행이 꺼져 있다 (--robot-ws)']
    if s['level'] != 'ok': why.append('로봇 상태: %s' % s['text'])
    elif not (s.get('control_running') and s.get('joints_fresh')):
        why.append('로봇 제어가 아직 다시 뜨는 중 (관절값 없음) — E-stop 뒤에는 «활성화 (복구)» 로 제어가 뜬 다음에')
    j = running_job()
    if j: why.append('다른 작업 중 (%s %s)' % (STAGE_NAME.get(j['stage'], j['stage']), j['name']))
    return why


def fr5_api(brief=False):
    st, age = FR5B.latest()
    pr = ROBOT.processes() if ROBOT and ROBOT.ok else dict(stack=[], busy=[], runner=[])
    s = fr5.status(st, age, pr)
    if brief: return dict(level=s['level'], text=s['text'], interlock=bool((s.get('interlock') or {}).get('estop')), dispense=s.get('dispense'))
    j = running_job()
    return dict(status=s, joints=(st or {}).get('joints'), busy=pr['busy'], runner=pr['runner'], stack=pr['stack'],
                block_home=fr5_home_block(pr, s), log=list(FR5B.log)[-15:], home=FR5_MODEL.get('home') or fr5_model().get('home'),
                job=dict(id=j['id'], stage=j['stage'], name=j['name'], started=j['started'], stopping=j.get('stopping', False),
                         tail=j['log'][-6:] if j['stage'] in ('home', 'test') else []) if j else None)


def fr5_joints():
    """FR5 화면 3D·관절 표의 빠른 길 (화면이 약 30 Hz 로 부름, 2026-11-02) — 다리의 마지막 /joint_states 만, 프로세스 검사 없이.
    fresh = status 의 joints_fresh 와 같은 뜻 (관절값이 0.5초 안)."""
    st, age = FR5B.latest()
    js = (st or {}).get('joints')
    return dict(joints=js, fresh=bool(js) and age + js.get('age', 9) < 0.5)


def json_finite(x):
    """JSON 에 못 쓰는 NaN·inf 를 None 으로 (dict·list 안까지)."""
    if isinstance(x, float): return x if math.isfinite(x) else None
    if isinstance(x, dict): return {k: json_finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [json_finite(v) for v in x]
    return x


def fr5_job(kind, name, sh, args_, verdict):
    """FR5 화면의 로봇 작업 (홈 복귀·토출 테스트) — HOME_WS(기본 ~/aiglass_ws, bond_runner 와 같은 작업 공간)에서 sh 를 대시보드 작업 하나로 (진행·기록·정지).
    환경은 로봇 작업과 같이 깨끗하게 (/opt/ros + 그 작업 공간만). sh 는 $1 = ROS setup, $2 = 작업 공간 setup, 그 뒤 = args_.
    verdict(job) → (성공?, 결과 한 줄)."""
    with LOCK:
        auto_guard()
        pr = ROBOT.processes()
        why = fr5_home_block(pr, fr5.status(*FR5B.latest(), pr))
        if why: raise RuntimeError(' · '.join(why))
        jid = '%s-%d' % (time.strftime('%H%M%S'), len(JOBS))
        logf = os.path.join(LOG_DIR, '%s_%s.log' % (time.strftime('%Y%m%d_%H%M%S'), kind))
        setup = os.path.join(HOME_WS, 'install', 'setup.bash')
        if not os.path.isfile(setup): raise RuntimeError('작업 공간이 없다: %s (--home-ws)' % setup)
        sh = ('source "$1" >/dev/null 2>&1 && source "$2" >/dev/null 2>&1 || { echo "[robot] ROS 2 / 작업 공간을 못 읽었다: $1 $2"; exit 1; }; shift 2; ' + sh)
        with open(logf, 'w', encoding='utf-8') as f:
            proc = subprocess.Popen(['bash', '--noprofile', '--norc', '-c', sh, kind, ROBOT.ros_setup, setup] + list(args_), cwd=HOME_WS, env=ROBOT.env(),
                                    stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        job = JOBS[jid] = dict(id=jid, name=name, state='running', stage=kind, kind=kind, log=[], rc=None, started=time.time(),
                               proc=proc, pgid=proc.pid, logfile=logf, stopping=False, scan=None, path=None, mode=None)
    hold = not args.no_run_hold                             # 로봇이 움직이는 동안 카메라 투사광

    def worker():
        pos = 0
        try:
            while True:
                running = proc.poll() is None
                try:
                    with open(logf, encoding='utf-8', errors='replace') as f:
                        f.seek(pos); chunk = f.read(); pos = f.tell()
                except OSError:
                    chunk = ''
                if chunk:
                    job['log'].extend(chunk.rstrip('\n').split('\n'))
                    if len(job['log']) > 800: del job['log'][:len(job['log']) - 600]      # ros2 launch 기록이 길다 — 뒤쪽만
                if not running: break
                time.sleep(0.3)
            while robot_exec.group_alive(proc.pid): time.sleep(0.3)
        finally:
            if hold: CAM.hold(False, job['log'])
            job['rc'] = proc.returncode
            try:
                ok, res = verdict(job)
            except Exception as e:                          # 결과 읽기가 깨져도 작업은 끝난 것으로
                ok, res = False, '결과를 못 읽음: %s' % e
            job['state'], job['ended'], job['status'] = ('done' if ok else 'failed'), time.time(), res.split(':')[0] or 'rc %s' % proc.returncode
            record_job(job)
            say('%s %s: %s (%.0f초)' % (STAGE_NAME[kind], '끝' if ok else '실패', res or 'rc %s' % proc.returncode, job['ended'] - job['started']))

    if hold: threading.Thread(target=CAM.hold, args=(True, job['log']), daemon=True).start()
    threading.Thread(target=worker, daemon=True).start()
    say('%s 시작 · pgid %d · 기록 %s' % (STAGE_NAME[kind], proc.pid, rel(logf)))
    return job


def fr5_home_job():
    """bond_runner 의 «h» 와 같다: `ros2 run fairino5_v6_moveit2_config init_set_home --once` (MoveIt 으로 저장된 init_set 자세까지, 충돌 검사).
    2026-11-01 20:27: E-stop 직후 제어가 아직 안 떠 «Fresh six-joint /joint_states feedback is unavailable» 로 거절 → fr5_home_block 이 막는다."""
    def verdict(job):
        res = next((l for l in reversed(job['log']) if l.startswith('HOME ')), '')
        return job['rc'] == 0 and res.startswith('HOME OK'), res
    return fr5_job('home', 'FR5 홈 복귀 (init_set)',
                   'echo "[robot] $(pwd): ros2 run fairino5_v6_moveit2_config init_set_home --once (bond_runner 의 h 와 같음)"; '
                   'exec ros2 run fairino5_v6_moveit2_config init_set_home --once', [], verdict)


# 토출 테스트 기록 (계획·번들·실행 결과) — SSD 기록 폴더 (eMMC 쓰기가 로봇 실행을 끊어서, 2026-11-01). SSD 가 없으면 launch 기본(작업 공간 captures·fin_json)
TEST_DIR = os.path.join(REC, 'robot_runs', 'dispense_test') if REC_OK else ''
TEST_SPEED_MAX = 20.0                                   # mm/s — label_path_config.py MAX_SPEED_M_S work_speed_m_s 0.02 m/s 와 같게


def test_label_copy(speed_mm_s):
    """토출 테스트 속도 (2026-11-05 사용자 «토출 테스트는 속도를 내가 설정할 수 있게»): 원본 label YAML
    (path_div/dispense_test_path/yaml_file) 은 그대로 두고 SSD robot_runs/dispense_test/labels_speed/<mm/s>/yaml_file/ 에
    work_speed_m_s 만 바꾼 사본을 만들어 그 폴더를 돌려준다 → preview_execute label_path_dir:= (실행기는 CSV 의 speed_mm_s 칸이 아니라 이 값을 쓴다).
    속도마다 폴더가 하나라 같은 속도로 다시 하면 미리보기 묶음을 그대로 쓴다. 원본 YAML 이 바뀌면 다음 테스트 때 사본도 따라 바뀐다."""
    v = float(speed_mm_s)
    if not 0 < v <= TEST_SPEED_MAX: raise ValueError('토출 테스트 속도는 0 ~ %g mm/s — 받은 값 %r' % (TEST_SPEED_MAX, speed_mm_s))
    if not TEST_DIR: raise ValueError('기록 폴더(SSD)가 없어 속도를 바꾼 label 사본을 만들 곳이 없다')
    src = os.path.join(HOME_WS, 'src', 'frcobot_ros2', 'fairino5_v6_moveit2_config', 'path_div', 'dispense_test_path', 'yaml_file')
    d = os.path.join(TEST_DIR, 'labels_speed', '%g' % v)
    os.makedirs(os.path.join(d, 'yaml_file'), exist_ok=True)
    n = 0
    for fn in sorted(os.listdir(src)):
        if not fn.endswith('.yaml'): continue
        with open(os.path.join(src, fn), encoding='utf-8') as f: y = f.read()
        y, k = re.subn(r'(?m)^(work_speed_m_s:\s*)[0-9.eE+-]+', lambda m: m.group(1) + '%g' % (v / 1000.0), y)
        if not k: raise ValueError('%s 에 work_speed_m_s 가 없다' % os.path.join(src, fn))
        y = '# 대시보드 토출 테스트 속도 %g mm/s 사본 — 원본 %s (work_speed_m_s 만 바꿈)\n' % (v, os.path.join(src, fn)) + y
        out = os.path.join(d, 'yaml_file', fn)
        try:
            with open(out, encoding='utf-8') as f: same = f.read() == y
        except OSError:
            same = False
        if not same:
            with open(out + '.tmp', 'w', encoding='utf-8') as f: f.write(y)
            os.replace(out + '.tmp', out)
        n += 1
    if not n: raise ValueError('토출 테스트 label YAML 이 없다: %s' % src)
    return d


def fr5_test_job(speed_mm_s=None):
    """bond_runner 의 «test» 와 같다 (2026-11-03 사용자 «로봇팔 페이지에 토출 테스트 버튼»): HOME_WS 에서
    `ros2 launch fairino5_v6_moveit2_config preview_execute.launch.py part:=test service_timeout_sec:=300.0 check_only:=false`
    = path_div/dispense_test_path.csv (알루미늄 판 위 직선) 을 MoveIt 계획 → 실행 전 검사 → 토출하며 실행. Enter 대기 없이 (대시보드라 입력이 없다)."""
    a = ['part:=test', 'service_timeout_sec:=300.0', 'check_only:=false', 'dispense_enabled:=true',
         'wait_for_enter_at_path_start:=false', 'wait_for_enter_each_label:=false']
    run_dir = os.path.join(TEST_DIR, 'run') if TEST_DIR else os.path.join(HOME_WS, 'src', 'frcobot_ros2', 'fairino5_v6_moveit2_config', 'path_div', 'fin_json', 'execution_runs')
    if TEST_DIR:
        a += ['output_dir:=' + os.path.join(TEST_DIR, 'preview'), 'reference_dir:=' + os.path.join(TEST_DIR, 'bundle'), 'execute_output_dir:=' + run_dir]
    if speed_mm_s:                                       # 사용자가 고른 속도 → 속도만 바꾼 label 사본 (없으면 원본 YAML 그대로)
        a.append('label_path_dir:=' + test_label_copy(speed_mm_s))

    def verdict(job):
        r = robot_exec.latest_result(run_dir, since=job['started'] - 1) or {}
        st, e = r.get('status'), ((r.get('path_error_overall_mm') or {}).get('error') or {})
        res = '%s%s' % (st or '실행 결과 없음 (실행 전 중단)', ': 경로 오차 평균 %.3f · p95 %.3f · 최대 %.3f mm' % (e['mean'], e['p95_abs'], e['max_abs']) if e.get('n') else
                        ': ' + str(r['detail'])[:160] if r.get('detail') else '')
        return job['rc'] == 0 and st == 'SUCCEEDED', res
    return fr5_job('test', '토출 테스트 (dispense_test_path%s)' % (', %g mm/s' % float(speed_mm_s) if speed_mm_s else ''),
                   'echo "[robot] $(pwd): ros2 launch fairino5_v6_moveit2_config preview_execute.launch.py $* (bond_runner 의 test 와 같음)"; '
                   'exec ros2 launch --noninteractive fairino5_v6_moveit2_config preview_execute.launch.py "$@"', a, verdict)


def fr5_post(path, p):
    if path == '/api/fr5/stop':
        # 정지 = (1) 이 대시보드의 로봇 작업·다른 곳에서 띄운 로봇 작업 프로세스 그룹에 SIGINT (실행기가 토출 OFF → 취소) + (2) 다리로 동작 목표 전부 취소·토출 OFF
        out = {}
        if ROBOT and ROBOT.ok:
            try: out.update(robot_post('/api/robot/stop', {}))
            except ValueError as e: out['note'] = str(e)
        out['bridge'] = FR5B.request('stop', 10)
        say('FR5 정지: %s · %s' % (out.get('note') or '작업 그룹 %s' % out.get('groups'), out['bridge'].get('message')))
        return out
    if path == '/api/fr5/enable':
        r = FR5B.request('enable', 10)
        say('FR5 활성화(복구) 요청: %s — %s' % ('받음' if r.get('ok') else '거절', r.get('message')))
        if not r.get('ok'): raise RuntimeError(r.get('message') or '복구 요청 실패')
        return r
    if path in ('/api/fr5/home', '/api/fr5/test'):
        if not ROBOT or not ROBOT.ok: raise ValueError('로봇 실행이 꺼져 있다 (--robot-ws)')
        return dict(job=(fr5_home_job() if path == '/api/fr5/home' else fr5_test_job((p or {}).get('speed_mm_s')))['id'])
    raise ValueError('없는 주소: %s' % path)


def fr5_mesh(name):
    name = os.path.basename(name or '')
    if name not in fr5.meshes(fr5_model()): raise ValueError('없는 메시: %s' % name)
    return os.path.join(FR5_DESC, 'meshes', 'fairino5_v6', name)


def camera_brief():
    """작업 화면 머리 줄용: 카메라 상태 한 줄 + 지금 온도."""
    now = time.time()
    s = CAMLOG.summary(now - 60)
    live = dict(CAM.live) if CAM.live else None
    s.update(live=live, cam=cam_condense((live or {}).get('cam')), busy=CAM.busy, holds=list(CAM.holds))
    return dict(mode=camera_mode(s), temp=camera_temp(s), overlay=bool(s['cam']), now=now, standby=CAM.mode, busy=bool(CAM.busy))


def next_scan():
    """촬영 PCD 이름 = <일자>_<그날 작업번호 3자리>.pcd (20261030_001) — 스캔 폴더에 있는 그날 번호의 다음.
    촬영·보정은 한 번에 하나라 번호가 겹치지 않는다 (못 찍으면 파일이 없어 다음 촬영이 그 번호를 다시 쓴다)."""
    day = time.strftime('%Y%m%d')
    nums = [int(m.group(1)) for m in (re.match(r'%s_(\d{3,})\.pcd$' % day, f) for f in os.listdir(args.scan_dir)) if m]
    return os.path.join(args.scan_dir, '%s_%03d.pcd' % (day, max(nums, default=0) + 1))


def index_row(scan, path, mode):
    """스캔 폴더의 index.csv 에 한 줄 — 작업번호 이름에는 시각이 없어서 (작업, 촬영 시각, 파일, 원래 이름, 경로, 모드)."""
    fn = os.path.join(args.scan_dir, 'index.csv')
    try:
        new = not os.path.isfile(fn)
        with open(fn, 'a', encoding='utf-8') as f:
            if new: f.write('작업,촬영 시각,파일,원래 이름,경로,모드\n')
            f.write('%s,%s,%s,,%s,%s\n' % (os.path.splitext(os.path.basename(scan))[0], time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(scan))),
                                         os.path.basename(scan), rel(path), mode))
    except OSError as e:
        say('index.csv 에 못 적었다: %s' % e)


# 정합 2번(Precise) 의 sg_fast 조합 이름 — c8_correct.py 의 COMBO (선택값 algo=c8·스크립트 이름은 11-02 C8 때 이름 그대로)
ALGO2 = 'C11'

# 정합 모드 이름 (2026-11-05 사용자 «c11 로 했는데 c8 로 들어감 — 모드 이름을 바꿨으니 통일»): 선택값 algo none·ag·c8 = Origin·Swift·Precise.
# jobs.jsonl·scans/index.csv 의 «모드» 칸, runs.jsonl 의 align 칸, 리포트·작업 로그, 새 결과 폴더 꼬리(__swift · __precise)에 이 이름을 쓴다.
# 그 전 기록의 none·raw / bend·bend_local·__bend / C11·c8·__c8 은 읽을 때 이 이름으로 (기록 파일은 그대로).
ALIGN_NAMES = {'none': 'Origin', 'ag': 'Swift', 'c8': 'Precise'}


def align_name(mode=None, result=None, algo=None):
    """정합 모드 이름 (Origin · Swift · Precise) — 선택값 algo, 기록의 mode 칸, 결과 폴더 이름 어느 것으로든. 모르면 None."""
    if algo in ALIGN_NAMES: return ALIGN_NAMES[algo]
    m, res = str(mode or '').split(' ')[0], str(result or '')
    if m in ('Origin', 'Swift', 'Precise'): return m
    if m in ('none', 'raw'): return 'Origin'
    if res.endswith(('__c8', '__precise')): return 'Precise'
    if re.search(r'__(bend|swift)', res): return 'Swift'
    if m in ('C11', 'c8', 'C8'): return 'Precise'
    if m in ('bend', 'bend_local', 'ag'): return 'Swift'
    return None


def align_label(s, result=None):
    """기록의 «모드» 칸 글 ('C11 · 2장 합침', 'bend_local', 11-02 'bend · 정합 2번(C8)') → 이름으로 ('Precise · 2장 합침', 'Swift', 'Precise').
    result = 그 작업의 결과 폴더 이름 (꼬리 __c8 이면 Precise). 모르는 것(예전 SG 등)은 그대로."""
    s = str(s or '')
    head, sep, rest = s.partition(' ')
    if '정합 2번' in rest or 'C8' in rest:                  # 11-02 «정합 2번(C8)» = 지금 Precise
        n, sep, rest = 'Precise', '', ''
    else:
        n = align_name(head, result)
    return n + sep + rest if n else s


def start_job(p, capture=False, auto=None):
    """capture=False: 고른 스캔으로 보정. True: 먼저 카메라로 찍어(scans/<일자>_<작업번호>.pcd) 그 스캔으로 보정.
    auto = 연속 작업 번호 (작업 시작이 부를 때 — 손으로 부르면 연속 작업이 도는 동안 막는다). 정지는 cancel_job."""
    path = os.path.expanduser(str(p.get('path', '')))
    if not (path.lower().endswith('.csv') and os.path.isfile(path)): raise ValueError('경로 CSV 가 없다: %s' % path)
    fuse = int(p.get('fuse') or 1) if capture else 1
    if capture: fuse_chain(fuse)                                 # 촬영 장수·설정 파일을 촬영 전에 확인
    if capture:
        scan = next_scan()
    else:
        scan = os.path.expanduser(str(p.get('scan', '')))
        if not (scan.lower().endswith('.pcd') and os.path.isfile(scan)): raise ValueError('스캔 PCD 가 없다: %s' % scan)
    name, cmd = correct_cmd(scan, path, p)
    mode_s = align_name(algo=str(p.get('algo') or 'ag')) + (' · 경로 실측' if str(p.get('algo') or 'ag') == 'ag' and str(p.get('mode') or 'bend_local') == 'bend_local' else '')   # 기록의 «모드» 칸
    with LOCK:
        if not auto: auto_guard()
        j = running_job()
        if j: raise RuntimeError('이미 %s 중이다 (%s) — 끝난 뒤 다시' % (STAGE_NAME.get(j['stage'], j['stage']), j['name']))
        jid = '%s-%d' % (time.strftime('%H%M%S'), len(JOBS))
        job = JOBS[jid] = dict(id=jid, name=name, state='running', stage='capture' if capture else 'correct', kind='capture' if capture else 'correct',
                               scan=scan, path=path, mode=mode_s, log=[], rc=None, started=time.time(), cmd=cmd, auto=auto, cancel=False, stopping=False,
                               **({'fuse': fuse} if capture else {}))

    def stage(c, env):
        proc = job['cproc'] = subprocess.Popen(c, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        if job['cancel']: proc.terminate()                  # 정지가 시작 직전에 왔으면
        for line in proc.stdout:
            job['log'].append(line.rstrip('\n'))
        return proc.wait()

    def end(state):
        job['state'], job['ended'] = state, time.time()
        record_job(job)
        say('%s %s: %s (%.0f초)' % ('촬영 → 보정' if capture else '보정',
                                              {'done': '끝', 'failed': '정합 실패', 'stopped': '정지'}.get(state, '오류'), name, job['ended'] - job['started']))

    def worker():
        if capture:
            if job['cancel']: return end('stopped')             # 찍기 전에 정지가 왔다
            job['rc'] = CAM.capture(scan, job['log'], fuse=fuse)
            if job['cancel'] and job['rc'] != 0:                # 정지로 촬영을 끊었다 (cancel_job → CAM.cancel) — 남은 조각은 지우고 기록 줄도 안 남긴다
                for f in [scan, image2d_of(scan)] + glob.glob(os.path.splitext(scan)[0] + '_warm*.pcd'):
                    try:
                        if os.path.isfile(f): os.remove(f)
                    except OSError:
                        pass
                job['log'].append('[camera] 작업 중단으로 촬영을 멈췄다')
                return end('stopped')
            if job['rc'] == 0:
                try:
                    job['log'].append('[camera] %s' % check_scan(scan))
                    warn = job['cam_warn'] = raised_note(scan)
                    if warn: job['log'].append('[camera] %s' % warn)
                except ValueError as e:
                    job['log'].append('[camera] 찍은 스캔을 쓸 수 없다: %s' % e)
                    job['rc'] = 1
            if os.path.isfile(scan): index_row(scan, path, mode_s + (' · %d장 합침' % fuse if fuse > 1 else ''))
            if job['rc'] == 0 and os.path.isfile(image2d_of(scan)): job['image2d'] = image2d_of(scan)
            if job['rc'] != 0:
                return end('error')
            say('촬영: %s' % rel(scan))
            if job['cancel']: return end('stopped')             # 정지가 촬영이 다 끝난 뒤에 닿았다 — 스캔은 남기고 보정을 안 함
            job['stage'] = 'correct'
        if job['cancel']: return end('stopped')
        job['rc'] = stage(cmd, dict(os.environ, PYTHONUNBUFFERED='1', MPLBACKEND='Agg'))
        has = os.path.isfile(os.path.join(OUT, name, 'viewer.json'))
        # 0 = 끝, 2 = 정합 실패 (보정 CSV 없이 진단 결과만 — 화면으로 원인을 보게 불러온다), 그 밖 = 오류
        end('stopped' if job['cancel'] else 'done' if job['rc'] == 0 and has else 'failed' if job['rc'] == 2 and has else 'error')

    threading.Thread(target=worker, daemon=True).start()
    say('%s 시작: %s' % ('촬영 → 보정' if capture else '보정', ' '.join(cmd[cmd.index('-u') + 2:])))
    return job


def cancel_job(j):
    """촬영·보정 작업 정지 — 보정은 프로세스를 끝내고, 촬영은 카메라 도우미에 취소를 보낸다 (CAM.cancel — 지금 장을 기다리지 않고
    남은 장도 안 찍는다. 드라이버가 이미 시작한 노출만 드라이버 쪽에서 끝남). 촬영이 이미 끝났으면 보정을 안 한다."""
    j['cancel'] = j['stopping'] = True
    pr = j.get('cproc')
    if pr and pr.poll() is None: pr.terminate()
    if j['stage'] == 'capture' and j['state'] == 'running' and not CAM.cancel():
        def retry():                                       # 촬영 요청을 도우미에 보내기 직전이었으면 바빠질 때까지 잠깐 다시
            t_end = time.time() + 3
            while j['state'] == 'running' and j['stage'] == 'capture' and time.time() < t_end:
                if CAM.cancel(): return
                time.sleep(0.2)
        threading.Thread(target=retry, daemon=True).start()
    say('정지 요청: %s (%s)' % (j['name'], STAGE_NAME.get(j['stage'], j['stage'])))


# ---------------------------------------------------------------- 로봇 실행 (robot_exec — 보정 경로 path1~5 승인 → 검증 → 시작 → 정지, part 는 보정 결과의 원본 CSV 로)
STAGE_NAME = {'capture': '촬영', 'correct': '보정', 'verify': '검증', 'run': '로봇 실행', 'home': '홈 복귀', 'test': '토출 테스트'}


# ---------------------------------------------------------------- 토출 기록 (2026-11-04 사용자 «압력·노즐·속도도 같이 로깅 — 압력·노즐은 작업자가 대시보드에서 넣고,
# 나중에 고른 데이터를 한 번에 뽑게»). 로봇 실행(작업 시작·수동 시작) 하나 = runs.jsonl 한 줄: 압력·노즐(화면 입력) · 속도(승인 사본 label YAML 의
# work_speed_m_s·speed_zones = 실행기가 쓰는 값) · 결과·경로 오차 · 승인·스캔·2D. «기록» 페이지에서 골라 ZIP(표 CSV + 실행마다 파일)으로 내려받는다.
RUNS_FILE = os.path.join(LOG_DIR, 'runs.jsonl')
DISP_LAST = os.path.join(LOG_DIR, 'dispense_last.json')      # 마지막으로 넣은 압력·노즐 (화면이 처음 열릴 때 채워 둠 — 어느 PC 에서 열든)
P_UNITS = ('kPa', 'MPa', 'bar', 'psi')
EXPORT_DIR = os.path.join(REC if REC_OK else OUT, 'exports')  # 내려받을 ZIP 을 잠깐 만드는 곳 (보낸 뒤 지움)


def disp_params(p, need):
    """화면의 압력·노즐 → {pressure, pressure_unit, nozzle}. need(디스펜서 사용)면 둘 다 있어야 한다 — 토출 기록이 빠지지 않게.
    넣은 값은 DISP_LAST 에 남긴다."""
    raw, unit, noz = p.get('pressure'), str(p.get('pressure_unit') or 'kPa'), str(p.get('nozzle') or '').strip()
    if unit not in P_UNITS: raise ValueError('압력 단위는 %s 중 하나: %r' % (', '.join(P_UNITS), unit))
    pres = None
    if raw not in (None, ''):
        try:
            pres = float(raw)
        except (TypeError, ValueError):
            raise ValueError('압력이 숫자가 아니다: %r' % (raw,))
        if not math.isfinite(pres) or pres <= 0: raise ValueError('압력이 이상하다: %r' % (raw,))
    if len(noz) > 24 or not re.fullmatch(r'[\w .+\-/#()]*', noz): raise ValueError('노즐 이름이 이상하다 (24자 안, 글자·숫자·.+-/#()): %r' % noz)
    if need and (pres is None or not noz): raise ValueError('디스펜서를 쓰면 압력과 노즐을 넣어야 한다 (토출 기록)')
    d = dict(pressure=pres, pressure_unit=unit if pres is not None else None, nozzle=noz or None)
    if pres is not None or noz:
        try:
            robot_exec.write_json(DISP_LAST, dict(d, pressure_unit=unit, t=time.time()))
        except OSError as e:
            say('마지막 압력·노즐을 못 남겼다: %s' % e)
    return d


def disp_last():
    return robot_exec.read_json(DISP_LAST) or {}


def disp_text(d):
    """'압력 250 kPa · 노즐 22G' (없는 것은 뺌)."""
    d = d or {}
    return ' · '.join(([('압력 %g %s' % (d['pressure'], d.get('pressure_unit') or ''))] if d.get('pressure') is not None else []) +
                      (['노즐 %s' % d['nozzle']] if d.get('nozzle') else [])) or '압력·노즐 없음'


def speed_of(a):
    """승인 사본의 label YAML(실행기가 쓰는 work_speed_m_s · speed_zones) → {labels: {label: {work: mm/s, zones: [[s 시작, s 끝, mm/s], …]}},
    work: [쓰인 기본 속도들], text: '3 mm/s (label 4·6·…) · 2 mm/s (label 5·7·8) · 감속 …'}."""
    import yaml
    d = os.path.join(a.get('label_path_dir') or os.path.join(a['dir'], 'labels'), 'yaml_file')
    labs = {}
    for k in a.get('labels') or []:
        try:
            with open(os.path.join(d, 'label_%d.yaml' % k), encoding='utf-8') as f: y = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError):
            continue
        w = y.get('work_speed_m_s')
        labs[str(k)] = dict(work=round(float(w) * 1000, 3) if w is not None else None,
                            zones=[[z.get('s_from_mm'), z.get('s_to_mm'), round(float(z['speed_m_s']) * 1000, 3)]
                                   for z in (y.get('speed_zones') or []) if isinstance(z, dict) and z.get('speed_m_s') is not None])
    by = collections.defaultdict(list)
    for k, v in labs.items(): by[v['work']].append(k)
    ws = sorted((w for w in by if w is not None), key=lambda w: -len(by[w]))
    txt = ' · '.join('%g mm/s' % w + (' (label %s)' % '·'.join(by[w]) if len(ws) > 1 else '') for w in ws)
    zt = ['label %s s %g~%g %g mm/s' % (k, z[0], z[1], z[2]) for k, v in labs.items() for z in v['zones']]
    return dict(labels=labs, work=sorted(ws), text=txt + (' · 감속 ' + ', '.join(zt) if zt else ''))


def run_meta_file(logf):
    """로봇 실행 기록 파일 옆의 토출 정보 (run_<시각>.log → run_<시각>.json) — 대시보드를 다시 띄워 실행을 이어받아도 압력·노즐이 남게."""
    return os.path.splitext(logf)[0] + '.json'


def record_run(job, a, meta):
    """끝난 로봇 실행 한 줄 → runs.jsonl (토출 기록 — «기록» 페이지에서 골라 내려받기)."""
    try:
        s = ROBOT.status(a, since=job['started'] - 1)
        rn = s['run'] or {}
        lt = robot_exec.read_json(os.path.join(a['dir'], 'run', 'latest.json')) or {}
        scan = a.get('scan')
        img = image2d_of(scan) if scan else None
        row = dict(rid='path%d/%s/%s' % (a['part'], a['id'], os.path.splitext(os.path.basename(job['logfile']))[0]),
                   id=job['id'], auto=meta.get('auto'), started=job['started'], ended=job.get('ended'), part=a['part'], aid=a['id'], dir=a['dir'],
                   csv=a.get('csv'), source=a.get('source'), mode=a.get('mode'), align=align_name(a.get('mode'), a.get('result')),
                   label_set=a.get('label_set') or 'default', tcp_z_mm=a.get('tcp_z_mm'),
                   result=a.get('result'), move_max_mm=a.get('move_max_mm'), scan=scan, image2d=img if img and os.path.isfile(img) else None,
                   dispense=job.get('dispense'), pressure=meta.get('pressure'), pressure_unit=meta.get('pressure_unit'), nozzle=meta.get('nozzle'),
                   speed=meta.get('speed') or speed_of(a), state=job['state'], status=rn.get('status'), detail=rn.get('detail'),
                   error_mm=rn.get('error_mm'), result_file=lt.get('result_file') if rn else None, logfile=job.get('logfile'), origin='dashboard')
        with JOBS_LOCK, open(RUNS_FILE, 'a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    except Exception as e:                                  # 기록이 깨져도 실행·작업은 그대로
        say('토출 기록을 못 남겼다: %s: %s' % (type(e).__name__, e))


def runs(n=5000):
    """runs.jsonl 의 로봇 실행 (새것부터) + 스캔·2D 파일이 지금 있는지."""
    out = []
    try:
        with open(RUNS_FILE, encoding='utf-8') as f:
            for l in collections.deque(f, maxlen=n):
                try: out.append(json.loads(l))
                except ValueError: pass
    except OSError:
        pass
    out.sort(key=lambda r: -(r.get('started') or 0))       # 시작 시각 순 (나중에 넣은 11월 기록도 제자리에)
    for r in out:
        if not r.get('align'):                              # 11-05 전 기록: 정합 모드 이름을 mode·결과 폴더에서 (터미널 bond_runner = 보정 없이 = Origin)
            r['align'] = 'Origin' if r.get('origin') == 'terminal' else align_name(r.get('mode'), r.get('result'))
        r['has_scan'] = bool(r.get('scan')) and os.path.isfile(r['scan'])
        r['has_image2d'] = bool(r.get('image2d')) and os.path.isfile(r['image2d'])
    return out


def r4(v):
    return '' if v is None else round(v, 4) if isinstance(v, float) else v


RUN_COLS = (('시작', lambda r: time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(r['started']))),
            ('걸린 초', lambda r: round(r['ended'] - r['started']) if r.get('ended') else ''),
            ('path', lambda r: r.get('part')), ('승인', lambda r: r.get('aid')),
            ('실행', lambda r: '터미널 (bond_runner)' if r.get('origin') == 'terminal' else '대시보드'),
            ('정합', lambda r: r.get('align') or ''),
            ('TCP·속도 설정', lambda r: '라벨 YAML (bond_runner)' if r.get('origin') == 'terminal' else '내 설정' if r.get('label_set') == 'user'
                              else '라벨 YAML' if r.get('mode') == 'raw' else '통일'),
            ('TCP mm', lambda r: r.get('tcp_z_mm') if r.get('tcp_z_mm') is not None else '라벨 값'),
            ('토출', lambda r: '사용' if r.get('dispense') else '끔'),
            ('압력', lambda r: r.get('pressure') if r.get('pressure') is not None else ''), ('압력 단위', lambda r: r.get('pressure_unit') or ''),
            ('노즐', lambda r: r.get('nozzle') or ''),
            ('압력·노즐 입력', lambda r: '나중에 넣음' if r.get('backfill') else '작업 화면' if r.get('pressure') is not None or r.get('nozzle') else ''),
            ('속도 mm/s', lambda r: ' / '.join('%g' % w for w in (r.get('speed') or {}).get('work') or [])),
            ('속도 (label 별 · 감속 구간)', lambda r: (r.get('speed') or {}).get('text') or ''),
            ('결과', lambda r: r.get('status') or r.get('state') or ''),
            ('경로 오차 평균 mm', lambda r: r4((r.get('error_mm') or {}).get('mean'))), ('경로 오차 p95 mm', lambda r: r4((r.get('error_mm') or {}).get('p95_abs'))),
            ('경로 오차 최대 mm', lambda r: r4((r.get('error_mm') or {}).get('max_abs'))),
            ('보정 최대 이동 mm', lambda r: r.get('move_max_mm') if r.get('move_max_mm') is not None else ''),
            ('스캔', lambda r: os.path.basename(r.get('scan') or '')), ('2D 이미지', lambda r: os.path.basename(r.get('image2d') or '')),
            ('보정 결과', lambda r: r.get('result') or ''), ('작업 시작 번호', lambda r: r.get('auto') or ''), ('기록 ID', lambda r: r['rid']))


def runs_csv(rows, folder=None):
    """고른 실행들의 표 (엑셀이 한글을 읽게 UTF-8 BOM). folder: ZIP 안에서 실행마다 파일을 둔 폴더 이름 열을 더한다."""
    import io
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow([c for c, _ in RUN_COLS] + (['폴더'] if folder else []))
    for r in rows: w.writerow([fn(r) for _, fn in RUN_COLS] + ([folder(r)] if folder else []))
    return '﻿' + f.getvalue()


def export_runs(rids, pcd=False):
    """고른 실행들 → ZIP 파일 경로 (EXPORT_DIR, 보낸 뒤 지움). runs.csv·runs.json + 실행마다 폴더:
    run.json · approval.json · 승인본 CSV · labels/ (label YAML = 속도·TCP) · result.json (실행 결과) · run.log · 2D PNG · (pcd 면) 스캔 PCD."""
    import zipfile
    want = set(rids)
    rows = [r for r in runs() if r['rid'] in want]
    if not rows: raise ValueError('고른 실행 기록이 없다')
    rows.sort(key=lambda r: r['started'])
    folder = lambda r: '%s_path%s' % (time.strftime('%Y%m%d_%H%M%S', time.localtime(r['started'])), r['part'])
    os.makedirs(EXPORT_DIR, exist_ok=True)
    name = 'dispense_runs_%s_%d.zip' % (time.strftime('%Y%m%d_%H%M%S'), len(rows))
    fn = os.path.join(EXPORT_DIR, name)
    top = name[:-4] + '/'
    with zipfile.ZipFile(fn + '.tmp', 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        z.writestr(top + 'runs.csv', runs_csv(rows, folder))
        z.writestr(top + 'runs.json', json.dumps(rows, ensure_ascii=False, indent=1))
        for r in rows:
            d = top + folder(r) + '/'
            z.writestr(d + 'run.json', json.dumps(r, ensure_ascii=False, indent=1))
            files = [(os.path.join(r['dir'], 'approval.json'), 'approval.json'), (r.get('csv'), os.path.basename(r.get('csv') or '')),
                     (r.get('result_file'), 'result.json'), (r.get('logfile'), 'run.log'),
                     (r.get('image2d'), os.path.basename(r.get('image2d') or ''))] + ([(r.get('scan'), os.path.basename(r.get('scan') or ''))] if pcd else []) + \
                    [tuple(x) for x in r.get('extra_files') or []]                # 터미널 실행 (나중에 넣은 11월 기록): 경로 오차 요약·추적 지표·계획 경로 등
            ld = os.path.join(r['dir'], 'labels', 'yaml_file')
            used = set((r.get('speed') or {}).get('labels') or {})            # 이 경로가 쓰는 label 만 (승인 사본에는 part 의 label 이 다 있다)
            if os.path.isdir(ld): files += [(os.path.join(ld, f), 'labels/' + f) for f in sorted(os.listdir(ld))
                                            if f.endswith('.yaml') and (not used or f[6:-5] in used)]
            for src, arc in files:
                if src and arc and os.path.isfile(src):
                    z.write(src, d + arc, compress_type=zipfile.ZIP_STORED if arc.endswith(('.png', '.pcd')) else zipfile.ZIP_DEFLATED)
    os.replace(fn + '.tmp', fn)
    return fn


def robot_job(kind, a, cmd=None, adopt=None, dispense=None, meta=None):
    """kind = verify (MoveIt 계획·실행 전 검사만, 로봇 안 움직임·디스펜서 안 건드림) | run (로봇이 움직이고 토출). 보정·촬영과 함께 한 번에 하나.
    출력은 승인 폴더의 기록 파일로 가고(대시보드가 죽어도 실행은 그대로) 여기서는 그 파일을 따라 읽는다.
    adopt = job.json (대시보드를 다시 띄웠을 때 살아 있던 작업을 이어받기 — 프로세스 그룹으로만 기다리고 멈춘다)."""
    with LOCK:
        j = running_job()
        if j: raise RuntimeError('이미 %s 중이다 (%s) — 끝난 뒤 다시' % (STAGE_NAME.get(j['stage'], j['stage']), j['name']))
        jid = '%s-%d' % (time.strftime('%H%M%S'), len(JOBS))
        if adopt:
            proc, logf, pgid, started = None, adopt['log'], adopt['pgid'], adopt['started']
        else:
            proc, logf = ROBOT.spawn(cmd, a, kind)
            pgid, started = proc.pid, time.time()
        job = JOBS[jid] = dict(id=jid, name='path%d 승인 %s' % (a['part'], a['id']), state='running', stage=kind, kind=kind, scan=a['scan'],
                               aid=a['id'], part=a['part'], log=[], rc=None, started=started, proc=proc, pgid=pgid, logfile=logf, stopping=False,
                               dispense=dispense if kind == 'run' else None)
    if kind == 'run':                                       # 토출 기록: 압력·노즐(화면) · 속도(승인 사본 label YAML) — 실행 기록 파일 옆 run_<시각>.json
        mf = run_meta_file(logf)
        if adopt:
            meta = robot_exec.read_json(mf) or {}
        else:
            meta = dict(meta or {}, dispense=dispense, started=started)
            try:
                meta['speed'] = speed_of(a)
                robot_exec.write_json(mf, meta)
            except (OSError, TypeError, ValueError) as e:
                job['log'].append('[robot] 토출 정보를 못 남겼다: %s: %s' % (type(e).__name__, e))
        job.update(pressure=meta.get('pressure'), pressure_unit=meta.get('pressure_unit'), nozzle=meta.get('nozzle'))

    hold = kind == 'run' and not args.no_run_hold          # 로봇이 움직이는 동안: 예열 유지 촬영 멈춤 + 투사광으로 카메라 온도 유지

    def alive():
        return proc.poll() is None if proc else robot_exec.group_alive(pgid)

    def worker():
        pos, res, ok = 0, {}, False
        try:
            while True:
                running = alive()
                try:
                    with open(logf, encoding='utf-8', errors='replace') as f:
                        f.seek(pos)
                        chunk = f.read()
                        pos = f.tell()
                except OSError:
                    chunk = ''
                if chunk:
                    job['log'].extend(chunk.rstrip('\n').split('\n'))
                    if len(job['log']) > 800: del job['log'][:len(job['log']) - 600]      # ros2 launch 기록이 길다 — 뒤쪽만
                if not running: break
                time.sleep(0.4)
            job['rc'] = proc.returncode if proc else None
            # 그룹이 다 끝날 때까지 (launch 가 먼저 끝나도 실행기가 남아 있을 수 있다)
            while robot_exec.group_alive(pgid): time.sleep(0.5)
            s = ROBOT.status(a, since=started - 1)          # 이번 작업이 쓴 결과만 — 예전 latest.json 을 이번 결과로 보지 않게
            ok = s['startable'] if kind == 'verify' else bool(s['run']) and s['run']['status'] == 'SUCCEEDED'
            res = ((s['check'] or s['preview'] or {}) if kind == 'verify' else (s['run'] or {}))
        except Exception as e:                              # 상태 읽기가 깨져도 작업은 끝난 것으로
            job['log'].append('[robot] 상태를 읽지 못했다: %s: %s' % (type(e).__name__, e))
        finally:
            if hold: CAM.hold(False, job['log'])            # 투사광 끄고 예열 유지 촬영 재개
            if not robot_exec.group_alive(pgid): ROBOT.end_job(a, pgid)      # job.json 지움 (남은 번호를 나중에 남의 것으로 이어받지 않게)
            job['state'], job['ended'], job['status'] = ('done' if ok else 'failed'), time.time(), res.get('status')
            record_job(job)
            if kind == 'run': record_run(job, a, meta)
            say('%s %s: %s · %s (%.0f초)' % (STAGE_NAME[kind], a['id'], '끝' if ok else '실패', res.get('status') or '이번 결과 없음',
                                                       job['ended'] - job['started']))

    if hold: threading.Thread(target=CAM.hold, args=(True, job['log']), daemon=True).start()
    threading.Thread(target=worker, daemon=True).start()
    say('%s %s: path%d 승인 %s · pgid %d · 기록 %s%s' % (STAGE_NAME[kind], '이어받음' if adopt else '시작', a['part'], a['id'], pgid, rel(logf),
                                                               ' · ' + disp_text(meta) if kind == 'run' else ''))
    return job


def robot_adopt():
    """대시보드를 다시 띄웠을 때: job.json 의 프로세스 그룹이 살아 있으면 이어받는다 (진행 보기·정지)."""
    for jj in ROBOT.live_jobs() if ROBOT and ROBOT.ok else []:      # 모든 part
        try:
            robot_job(jj['kind'], ROBOT.approval(jj['aid'], jj.get('part')), adopt=jj, dispense=jj.get('dispense'))
        except (ValueError, RuntimeError) as e:
            say('살아 있는 로봇 작업을 이어받지 못했다 (pgid %s): %s' % (jj.get('pgid'), e))


def robot_viewer(name):
    name = os.path.basename(name or '')
    v = robot_exec.read_json(os.path.join(OUT, name, 'viewer.json'))
    if not v: raise ValueError('없는 결과: %s' % name)
    return v, os.path.join(OUT, name)


def robot_post(path, p):
    if not ROBOT or not ROBOT.ok: raise ValueError('로봇 실행이 꺼져 있다 (--robot-ws)')
    if path == '/api/robot/stop':
        # 이 대시보드의 작업 + 이 대시보드가 띄우지 않은 로봇 작업(bond_runner 실행 등) 모두 — 그 프로세스 그룹에 같은 방법으로.
        # 연속 작업(작업 시작)도 다음 단계로 가지 않게 멈춘다 (FR5 화면 정지도 여기를 거친다)
        halted = auto_halt()
        j = running_job()
        own = j['pgid'] if j and j['stage'] in ('verify', 'run', 'home', 'test') else None
        if own and not j['stopping']:
            j['stopping'] = True
            threading.Thread(target=robot_exec.stop_group, args=(own, j['log']), daemon=True).start()
            say('정지 요청: %s (pgid %d)' % (j['name'], own))
        groups = sorted({b['pgid'] for b in ROBOT.processes()['busy']} - {own})
        for g in groups:
            threading.Thread(target=robot_exec.stop_group, args=(g, []), daemon=True).start()
        if groups: say('정지 요청: 다른 로봇 작업 pgid %s' % groups)
        if not own and not groups and not halted: raise ValueError('멈출 로봇 작업이 없다')
        return dict(job=j['id'] if own else None, groups=groups)
    with LOCK:                                              # 승인·검증·시작은 작업 하나와 함께 한 잠금 안에서 (경쟁 없이)
        auto_guard()
        if running_job(): raise RuntimeError('다른 작업이 끝난 뒤 다시')
        if path == '/api/robot/approve':
            why = ROBOT.preflight(start=False)
            if why: raise RuntimeError(' · '.join(why))
            v, rd = robot_viewer(p.get('result'))
            st, why = ROBOT.check_approvable(v, rd)
            if why: raise ValueError(why)
            if p.get('sha256') != st['sha256']: raise ValueError('확인 창의 보정 CSV 와 지금 파일이 다르다 — 다시 볼 것')
            lset = p.get('label_set') or 'default'           # «내 설정» (2026-11-04): partN_path/yaml_file_user 의 label 별 TCP·구간 TCP·속도 그대로
            if lset not in ('default', 'user'): raise ValueError('label_set 은 default 또는 user')
            if lset == 'user':
                a = ROBOT.approve(v, rd, label_set='user')
            else:
                tcp = ROBOT.check_tcp(p.get('tcp_z_mm', robot_exec.TCP_Z_MM))     # 화면에서 고른 노즐 TCP 높이 (기본 6.5 mm, URDF ±3 mm 안)
                a = ROBOT.approve(v, rd, zones='drop', tcp_z_mm=tcp)         # part 는 보정 결과의 원본 CSV 로. 손 높이 보정 구간 뺌 + 모든 라벨 TCP = tcp
            say('승인: path%d %s ← %s (최대 이동 %.2f mm, 높이 보정 구간 %s, TCP %s mm)' % (a['part'], a['id'], a['result'], a['move_max_mm'], a['zones'], a.get('tcp_z_mm')))
            return dict(approval=a, job=robot_job('verify', a, ROBOT.verify_cmd(a))['id'])
        a = ROBOT.approval(p.get('id'), p.get('part'))
        if path == '/api/robot/verify':
            s = ROBOT.status(a)
            if not (s['csv_ok'] and s['source_ok']): raise ValueError('승인본 또는 원본 path%d 이 승인 뒤에 바뀌었다 — 다시 촬영·보정·승인할 것' % a['part'])
            why = ROBOT.preflight(start=False)
            if why: raise RuntimeError(' · '.join(why))
            return dict(job=robot_job('verify', a, ROBOT.verify_cmd(a))['id'])
        if path == '/api/robot/start':
            s = ROBOT.status(a)
            if not s['startable']:
                raise ValueError('시작할 수 없는 승인이다 — %s' % (
                    '승인본 CSV 가 바뀜' if not s['csv_ok'] else '원본 path%d 이 승인 뒤 바뀜' % a['part'] if not s['source_ok']
                    else '직전 실행이 %s 로 끝남 — 로봇을 확인하고 다시 검증할 것' % (s['run'] or {}).get('status') if s['run_unsettled']
                    else '검증 통과한 번들이 없다 (검사 %s)' % (s['check'] or {}).get('status')))
            if p.get('sha256') != a['sha256']: raise ValueError('화면의 승인과 서버의 승인이 다르다 — 새로고침할 것')
            dispense = p.get('dispense', True)                      # 화면의 «디스펜서 사용» (없으면 예전처럼 토출)
            if not isinstance(dispense, bool): raise ValueError('dispense 는 true 또는 false')
            dp = disp_params(p, dispense)                          # 토출 기록: 디스펜서를 쓰면 압력·노즐 필수
            why = ROBOT.preflight(start=True)
            if why: raise RuntimeError(' · '.join(why))
            say('시작 요청: path%d 승인 %s · 디스펜서 %s · %s' % (a['part'], a['id'], '사용' if dispense else '안 씀 (토출 없이 경로만)', disp_text(dp)))
            return dict(job=robot_job('run', a, ROBOT.run_cmd(a, s, dispense=dispense), dispense=dispense, meta=dp)['id'])
    raise ValueError('없는 주소: %s' % path)


# ---------------------------------------------------------------- 작업 시작 (연속: 촬영 → 보정 → 승인 → 검증 → 로봇 실행)
# 2026-11-03 사용자 «정합 모드·촬영 모드를 고르고 작업 시작을 누르면 경로 실행까지 연속으로, 옆에 정지·재시작 — 세부 기록은 «기록» 에서».
# 단계마다 위의 작업(start_job·robot_job)을 그대로 쓰고 그 기록도 그대로 남는다 (촬영·보정 → logs/, 검증·실행 → robot_runs/).
# 여기 기록은 단계 요약만 (logs/<시각>_auto.log + jobs.jsonl 의 kind=auto 줄 — 시작·재시작마다 한 줄).
# 멈추는 곳: 정지 · 단계 실패 · 확인할 것(최대 이동이 robot_exec.WARN_MAX_MM 2 mm 넘음 = 손 승인 확인 창의 경고, 촬영에 지그 위로 솟은 것)
#   → 3D 로 보고 «재시작» = 받아들이고 승인부터.
# 재시작 = 멈춘 단계부터: 정합 실패·승인 불가는 스캔이 문제라 촬영부터, 촬영만 끝나고 정지했으면 그 스캔으로 보정부터,
#   로봇 실행이 멈춤·실패면 검증부터 (로봇 자세가 바뀌었으니 다시 계획 — 경로는 처음부터 다시 돈다).
AUTO_STEPS = ('capture', 'correct', 'approve', 'verify', 'run')
AUTO_NAME = {'capture': '촬영', 'correct': '보정', 'approve': '승인', 'verify': '검증', 'run': '로봇 실행'}
AUTO_END = {'done': '끝', 'stopped': '정지', 'paused': '확인 대기', 'failed': '실패'}
AUTO_P = ('path', 'algo', 'mode', 'fuse', 'stability', 'radius', 'tol', 'limit', 'field_radius', 'no_scale')   # 보정에 넘길 값
RUN_ST = {'INCOMPLETE': '계획 불완전', 'FAILED': '실패', 'INTERRUPTED': '중단됨', 'UNKNOWN': '상태 모름 — 로봇 확인', 'SUCCEEDED': '완료', 'CHECKED': '검사 통과'}
AUTO = {}                                          # 지금(또는 마지막) 연속 작업 하나 — 새 작업 시작은 새 dict (끝나 가는 앞 작업의 기록과 섞이지 않게)


def auto_busy():
    return AUTO.get('state') == 'running'


def auto_guard():
    """손으로 하는 촬영·보정·승인·검증·시작·홈 복귀는 연속 작업이 도는 동안 막는다 (단계 사이 빈틈에 끼어들지 않게)."""
    if auto_busy(): raise RuntimeError('작업 시작(연속)이 돌고 있다 — 끝나거나 «정지» 한 뒤')


def auto_halt():
    """연속 작업을 다음 단계로 가지 않게 (로봇 정지·FR5 정지). → 돌고 있었나."""
    with LOCK:
        if not auto_busy(): return False
        if not AUTO['stop']:
            AUTO['stop'] = True
            auto_log(AUTO, '정지 요청')
        return True


def auto_log(A, s):
    A['log'].append('%s %s' % (time.strftime('%H:%M:%S'), s))
    say('작업 %s: %s' % (A['id'], s))


def fsec(x):
    """걸린 시간 글자: 59.9초 · 4분 10초 · 1시간 2분."""
    x = float(x or 0)
    if x < 60: return '%.1f초' % x
    if x < 3600: return '%d분 %02d초' % (x // 60, round(x % 60))
    return '%d시간 %d분' % (x // 3600, round(x % 3600 / 60))


def auto_step(A, k, state, msg=''):
    """단계 상태. running 이면 시작 시각(t0), 그 단계가 끝나면(끝 · 실패 · 정지 · 확인 대기) 걸린 시간(sec)을 남기고
    A['step_sec'][단계] 에 더한다 (멈췄다 이어 하면 합침 — 확인 대기로 기다린 시간은 빠짐). 작업 기록에 «단계 시간» 한 줄 (2026-11-05 사용자)."""
    now = time.time()
    old = A['steps'].get(k) or {}
    st = dict(state=state, msg=msg, t=now)
    if state == 'running':
        st['t0'] = now
    elif old.get('state') == 'running' and old.get('t0'):
        st['t0'], st['sec'] = old['t0'], round(now - old['t0'], 1)
        sec = A.setdefault('step_sec', {})
        sec[k] = round(sec.get(k, 0) + st['sec'], 1)
    A['steps'][k] = st
    if state == 'running': A['step'] = k
    if 'sec' in st:
        auto_log(A, '단계 시간 · %s %s · %s' % (AUTO_NAME[k], AUTO_END.get(state, state), fsec(st['sec'])))


def step_times(A):
    """«촬영 12.3초 · 보정 1분 04초 · … · 단계 합계 4분 08초» (지금까지 끝난 단계)."""
    sec = A.get('step_sec') or {}
    done = [s_ for s_ in AUTO_STEPS if s_ in sec]
    return ' · '.join('%s %s' % (AUTO_NAME[s_], fsec(sec[s_])) for s_ in done) + (' · 단계 합계 %s' % fsec(sum(sec[s_] for s_ in done)) if done else '단계 시간 없음')


def auto_wait(A, j):
    while j['state'] == 'running': time.sleep(0.3)
    A['job'] = None
    return j


def auto_capture(A, capture):
    """촬영 → 보정 한 작업 (capture=False: 앞서 찍은 A['scan'] 으로 보정만)."""
    p = dict(A['p'])
    if not capture: p['scan'] = A['scan']
    with LOCK:
        if A['stop']: return 'stopped', '%s 전에 멈춤' % ('촬영' if capture else '보정'), 'capture' if capture else 'correct'
        j = start_job(p, capture=capture, auto=A['id'])
        A.update(job=j['id'], scan=j['scan'], result=j['name'])
    auto_log(A, '%s (작업 %s)' % ('촬영 → 보정 시작' if capture else '보정 시작: %s' % rel(j['scan']), j['id']))
    while j['state'] == 'running':
        if capture and j['stage'] == 'correct' and A['steps']['capture']['state'] == 'running':
            auto_step(A, 'capture', 'done', os.path.basename(j['scan']))
            auto_step(A, 'correct', 'running')
            auto_log(A, '촬영 끝: %s' % rel(j['scan']))
        time.sleep(0.3)
    A['job'] = None
    shot = os.path.isfile(j['scan'])
    if capture and j['stage'] == 'capture':                 # 촬영에서 끝남
        if j['state'] == 'stopped' and shot:
            auto_step(A, 'capture', 'done', os.path.basename(j['scan']))
            A['step'] = 'correct'
            return 'stopped', '촬영은 끝나고 보정 전에 멈춤', 'correct'
        if j['state'] == 'stopped': return 'stopped', '촬영 중 멈춤', 'capture'
        why = next((l[9:] for l in reversed(j['log']) if l.startswith('[camera]')), '')
        return 'failed', '촬영 실패' + (' — ' + why[:120] if why else ''), 'capture'
    if capture and A['steps']['capture']['state'] == 'running':
        auto_step(A, 'capture', 'done', os.path.basename(j['scan']))
    A['cam_warn'] = j.get('cam_warn') if capture else A.get('cam_warn')
    if j['state'] == 'stopped': return 'stopped', '보정 중 멈춤', 'correct'
    if j['state'] == 'failed': return 'failed', '정합 실패 — 보정 경로 없음 (3D 로 원인 확인)', 'capture'
    if j['state'] != 'done': return 'failed', '보정 오류 (rc %s)' % j['rc'], 'correct'
    auto_step(A, 'correct', 'done', j['name'])
    auto_log(A, '보정 끝: %s' % j['name'])
    return None


def auto_approve(A):
    if A['mode'] == 'none':                                 # 정합 안 함: 로봇 pathN.csv·라벨 YAML 을 그대로 승인 (TCP·손 높이 보정 구간도 YAML 그대로)
        with LOCK:
            if A['stop']: return 'stopped', '승인 전에 멈춤', 'approve'
            if running_job(): return 'failed', '다른 작업이 돌고 있다', 'approve'
            why = ROBOT.preflight(start=False)
            if why: return 'failed', ' · '.join(why), 'approve'
            a = ROBOT.approve_raw(A['part'], label_set=A.get('label_set', 'default'))
        A.update(aid=a['id'], part=a['part'], move_max=0.0)
        msg = 'path%d 승인 %s · 원본 그대로' % (a['part'], a['id'])
        auto_step(A, 'approve', 'done', msg)
        auto_log(A, '승인 (정합 안 함): %s — %s, 라벨 YAML 의 TCP·손 높이 보정 구간 그대로' % (msg, rel(a['source'])))
        return None
    v, rd = robot_viewer(A['result'])
    st, why = ROBOT.check_approvable(v, rd)
    if why: return 'failed', '승인 불가 — %s' % why, 'capture'
    A['move_max'] = round(st['move_max_mm'], 3)
    chk = (['최대 이동 %.2f mm (%.1f mm 넘음)' % (st['move_max_mm'], robot_exec.WARN_MAX_MM)] if st['warn'] else []) + \
          (['촬영: %s' % A['cam_warn']] if A.get('cam_warn') else [])
    if chk and not A['accept_warn']:
        return 'paused', '확인할 것 — %s. 3D 로 보고 괜찮으면 «재시작»' % ' · '.join(chk), 'approve'
    with LOCK:
        if A['stop']: return 'stopped', '승인 전에 멈춤', 'approve'
        if running_job(): return 'failed', '다른 작업이 돌고 있다', 'approve'
        why = ROBOT.preflight(start=False)
        if why: return 'failed', ' · '.join(why), 'approve'
        if A.get('label_set') == 'user':                     # «내 설정»: label 별 TCP·구간 TCP·속도 그대로
            a = ROBOT.approve(v, rd, label_set='user')
        else:
            a = ROBOT.approve(v, rd, zones='drop', tcp_z_mm=A['tcp'])     # 손 승인과 같게: 손 높이 보정 구간 뺌 + 모든 라벨 TCP 통일
    A.update(aid=a['id'], part=a['part'])
    msg = 'path%d 승인 %s · 최대 이동 %.2f mm' % (a['part'], a['id'], a['move_max_mm'])
    auto_step(A, 'approve', 'done', msg)
    auto_log(A, '승인: %s (%s)' % (msg, 'TCP·속도 내 설정 — label 별 TCP·구간 TCP·속도 그대로' if a.get('label_set') == 'user'
                                   else 'TCP %s mm, 손 높이 보정 구간 뺌' % a.get('tcp_z_mm')))
    return None


def auto_verify(A):
    a = ROBOT.approval(A['aid'], A['part'])
    s = ROBOT.status(a)
    if not (s['csv_ok'] and s['source_ok']): return 'failed', '승인본 또는 원본 path%d 이 승인 뒤에 바뀌었다 — 다시 촬영부터' % a['part'], 'capture'
    with LOCK:
        if A['stop']: return 'stopped', '검증 전에 멈춤', 'verify'
        why = ROBOT.preflight(start=False)
        if why: return 'failed', ' · '.join(why), 'verify'
        j = robot_job('verify', a, ROBOT.verify_cmd(a))
        j['auto'], A['job'] = A['id'], j['id']
    auto_log(A, '검증 시작 (작업 %s, 기록 %s)' % (j['id'], rel(j['logfile'])))
    auto_wait(A, j)
    if j['stopping'] or A['stop']: return 'stopped', '검증 중 멈춤', 'verify'
    if j['state'] != 'done': return 'failed', '검증 실패 — %s' % RUN_ST.get(j.get('status'), j.get('status') or '결과 없음'), 'verify'
    auto_step(A, 'verify', 'done', '계획 · 실행 전 검사 통과')
    auto_log(A, '검증 통과')
    return None


def auto_run(A):
    a = ROBOT.approval(A['aid'], A['part'])
    s = ROBOT.status(a)
    if not s['startable']: return 'failed', '시작할 수 없는 승인 — 검증부터 다시', 'verify'
    with LOCK:
        if A['stop']: return 'stopped', '로봇이 움직이기 전에 멈춤', 'run'
        why = ROBOT.preflight(start=True)
        if why: return 'failed', ' · '.join(why), 'run'
        dp = {k: A.get(k) for k in ('pressure', 'pressure_unit', 'nozzle')}
        j = robot_job('run', a, ROBOT.run_cmd(a, s, dispense=A['dispense']), dispense=A['dispense'], meta=dict(dp, auto=A['id']))
        j['auto'], A['job'] = A['id'], j['id']
    auto_log(A, '로봇 실행 시작: path%d 승인 %s · 디스펜서 %s · %s (작업 %s, 기록 %s)' % (a['part'], a['id'], '사용' if A['dispense'] else '안 씀', disp_text(dp),
                                                                       j['id'], rel(j['logfile'])))
    auto_wait(A, j)
    rn = ROBOT.status(a, since=j['started'] - 1)['run'] or {}
    e = rn.get('error_mm') or {}
    A['run'] = dict(status=rn.get('status'), error_mm=e or None)
    if j['stopping'] or A['stop']: return 'stopped', '로봇 실행 중 멈춤 — 재시작하면 경로를 처음부터 다시 돈다', 'verify'
    if j['state'] != 'done':
        return 'failed', '로봇 실행 %s%s' % (RUN_ST.get(rn.get('status'), rn.get('status') or '결과 없음'), ': ' + str(rn['detail'])[:120] if rn.get('detail') else ''), 'verify'
    msg = '완료' + (' · 경로 오차 p95 %.2f · 최대 %.2f mm' % (e['p95_abs'], e['max_abs']) if e.get('n') else '')
    auto_step(A, 'run', 'done', msg)
    auto_log(A, '로봇 실행 %s' % msg)
    return None


AUTO_DO = {'capture': lambda A: auto_capture(A, True), 'correct': lambda A: auto_capture(A, False),
           'approve': auto_approve, 'verify': auto_verify, 'run': auto_run}


def auto_worker(A, frm):
    k = frm
    try:
        for k in AUTO_STEPS[AUTO_STEPS.index(frm):]:
            if k == 'correct' and frm == 'capture': continue        # 촬영 작업이 보정까지 한다
            if A['stop']: return auto_end(A, 'stopped', k, '%s 전에 멈춤' % AUTO_NAME[k], k)
            auto_step(A, k, 'running')
            r = AUTO_DO[k](A)
            if r: return auto_end(A, r[0], A['step'], r[1], r[2])
        auto_end(A, 'done', None, A['steps']['run']['msg'])
    except Exception as e:                                  # 단계 안의 예외 (승인·로봇 작업을 못 띄움 등) — 그 단계에서 멈춘다
        k = A.get('step') or k
        auto_end(A, 'failed', k, '%s: %s' % (type(e).__name__, e), k)


def auto_end(A, state, k, msg, resume=None):
    with LOCK:
        if k and state != 'done': auto_step(A, k, state if state in ('stopped', 'paused') else 'failed', msg)
        A.update(state=state, msg=msg, resume=resume if state != 'done' else None, ended=time.time(), job=None, stop=False)
    auto_log(A, '%s — %s%s (%.0f초)' % (AUTO_END[state], msg, ' · 재시작하면 %s부터' % AUTO_NAME[resume] if resume and state != 'done' else '', A['ended'] - A['seg_started']))
    auto_log(A, '작업 시간 (%s) — %s · 시작부터 %s' % (AUTO_END[state], step_times(A), fsec(A['ended'] - A['started'])))
    try:                                                    # 요약 기록 (SSD logs/) — 세부는 단계 작업의 기록 파일
        with open(A['logfile'], 'w', encoding='utf-8') as f: f.write('\n'.join(A['log']) + '\n')
        row = dict({k_: A.get(k_) for k_ in JOB_KEYS}, kind='auto', status=None, rc=None, started=A['seg_started'], path=A['p']['path'],
                   step_sec=dict(A.get('step_sec') or {}), work_sec=round(sum((A.get('step_sec') or {}).values()), 1),
                   elapsed_sec=round(A['ended'] - A['started'], 1),
                   mode=align_name(A['mode']), fuse=A['p']['fuse'], auto=A['id'], result=A.get('result'), msg=msg,
                   name=A['name'] + (' · 재시작' if A['seg_started'] > A['started'] + 1 else ''))
        with JOBS_LOCK, open(JOBS_FILE, 'a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    except (OSError, TypeError, ValueError) as e:
        say('작업 기록을 못 남겼다: %s' % e)


def auto_start(p):
    global AUTO
    if not ROBOT or not ROBOT.ok: raise ValueError('로봇 실행이 꺼져 있다 (--robot-ws) — 작업 시작은 로봇 실행까지 한다')
    path = os.path.expanduser(str(p.get('path', '')))
    if not (path.lower().endswith('.csv') and os.path.isfile(path)): raise ValueError('경로 CSV 가 없다: %s' % path)
    part = ROBOT.part_of(path)
    if part is None: raise ValueError('로봇 경로(path%s 또는 내용이 같은 파일)가 아니다 — 승인·실행할 수 없다: %s' % (','.join(map(str, ROBOT.parts())), rel(path)))
    raw = p.get('algo') == 'none'                           # 정합 안 함 (2026-11-04): 촬영·보정 없이 고른 로봇 경로 CSV 를 그대로 승인 → 검증 → 실행
    q = {k: p.get(k) for k in AUTO_P if p.get(k) not in (None, '')}
    q.update(path=path, mode='bend', fuse=0 if raw else int(p.get('fuse') or 1))
    if not raw:
        fuse_chain(q['fuse'])                               # 촬영 장수·설정 파일
        correct_cmd(path, path, q)                          # 정합 방식·값 검사 (촬영 전에)
    tcp = None if raw else ROBOT.check_tcp(p['tcp_z_mm'] if p.get('tcp_z_mm') not in (None, '') else ROBOT.tcp_range()['default'])
    label_set = p.get('label_set') or 'default'             # «내 설정» (2026-11-04): partN_path/yaml_file_user 의 label 별 TCP·구간 TCP·속도 그대로 승인
    if label_set not in ('default', 'user'): raise ValueError('label_set 은 default 또는 user')
    if label_set == 'user':
        if part not in ROBOT.user_label_parts(): raise ValueError('path%d 에 «내 설정» label 묶음 (part%d_path/%s) 이 없다' % (part, part, robot_exec.USER_LABELS))
        tcp = None
    dispense = p.get('dispense', True)
    if not isinstance(dispense, bool): raise ValueError('dispense 는 true 또는 false')
    dp = disp_params(p, dispense)                           # 토출 기록: 디스펜서를 쓰면 압력·노즐 필수 (촬영 전에 막는다)
    with LOCK:
        auto_guard()
        j = running_job()
        if j: raise RuntimeError('이미 %s 중이다 (%s) — 끝난 뒤 다시' % (STAGE_NAME.get(j['stage'], j['stage']), j['name']))
        why = ROBOT.preflight(start=True)
        if why: raise RuntimeError(' · '.join(why))
        now = time.time()
        A = AUTO = dict(id='auto-%s' % time.strftime('%H%M%S', time.localtime(now)), name='path%d 작업 시작%s' % (part, ' (Origin · 정합 없음)' if raw else ''),
                        part=part, p=q, tcp=tcp, label_set=label_set, dispense=dispense, mode='none' if raw else ALGO2 if q.get('algo') == 'c8' else 'bend', state='running', step=None,
                        steps={k: dict(state='skip' if raw and k in ('capture', 'correct') else 'pending', msg='', t=None) for k in AUTO_STEPS},
                        log=[], started=now, seg_started=now, ended=None, stop=False, resume=None, msg='', job=None, scan=None, result=None, aid=None,
                        accept_warn=False, cam_warn=None, move_max=None, run=None, **dp,
                        logfile=os.path.join(LOG_DIR, '%s_auto.log' % time.strftime('%Y%m%d_%H%M%S', time.localtime(now))))
    auto_log(A, '작업 시작: %s (path%d) · %s · 디스펜서 %s · %s' % (
        rel(path), part, 'Origin (정합 없음 · 원본 CSV·라벨 YAML 그대로)' if raw else '정합 %s · 촬영 %d장 · %s' % (align_name(A['mode']), q['fuse'], 'TCP %g mm' % tcp if tcp is not None else 'TCP·속도 내 설정 (label YAML)'),
        '사용' if dispense else '안 씀 (토출 없이 경로만)', disp_text(dp)))
    threading.Thread(target=auto_worker, args=(A, 'approve' if raw else 'capture'), daemon=True).start()
    return auto_state()


def auto_restart(p=None):
    """p: 화면의 지금 압력·노즐 (멈춘 사이에 바꿨을 수 있다 — 주면 이 작업의 토출 기록 값을 바꾼다)."""
    with LOCK:
        A = AUTO
        if not A: raise ValueError('이어 할 작업이 없다 — «작업 시작»')
        if A['state'] == 'running': raise RuntimeError('작업이 아직 돌고 있다')
        k = A.get('resume')
        if A['state'] == 'done' or not k: raise ValueError('이어 할 단계가 없다 — «작업 시작» 으로 새로')
        dp = disp_params(p, A['dispense']) if p and any(x in p for x in ('pressure', 'nozzle')) else None
        j = running_job()
        if j: raise RuntimeError('이미 %s 중이다 (%s) — 끝난 뒤 다시' % (STAGE_NAME.get(j['stage'], j['stage']), j['name']))
        why = ROBOT.preflight(start=True)
        if why: raise RuntimeError(' · '.join(why))
        if k == 'correct' and not (A.get('scan') and os.path.isfile(A['scan'])): k = 'capture'
        if A['mode'] == 'none' and k in ('capture', 'correct'): k = 'approve'      # 정합 안 함: 원본이 바뀌었으면 다시 승인부터
        if k in ('verify', 'run') and not A.get('aid'): k = 'approve'
        A['accept_warn'] = k == 'approve' and A['steps']['approve']['state'] == 'paused' or (A['accept_warn'] and k != 'capture')
        for s_ in AUTO_STEPS[AUTO_STEPS.index(k):]: A['steps'][s_] = dict(state='pending', msg='', t=None)
        if dp: A.update(dp)
        A.update(state='running', stop=False, resume=None, msg='', seg_started=time.time(), ended=None)
    auto_log(A, '재시작: %s부터%s · %s' % (AUTO_NAME[k], ' (확인할 것을 받아들임)' if k == 'approve' and A['accept_warn'] else '',
                                       disp_text({k_: A.get(k_) for k_ in ('pressure', 'pressure_unit', 'nozzle')})))
    threading.Thread(target=auto_worker, args=(A, k), daemon=True).start()
    return auto_state()


def auto_stop():
    """정지 — 연속 작업을 다음 단계로 가지 않게 하고 지금 도는 작업도 멈춘다: 촬영·보정은 cancel_job, 검증·실행·홈 복귀와
    이 대시보드가 띄우지 않은 로봇 작업(bond_runner 실행 등)은 로봇 정지와 같게 (프로세스 그룹 SIGINT → 토출 OFF·동작 취소)."""
    out = dict(auto=auto_halt(), job=None, groups=[])
    j = running_job()
    if j and j['stage'] in ('capture', 'correct') and not j['cancel']:
        cancel_job(j)
        out['job'] = j['id']
    if ROBOT and ROBOT.ok:
        try:
            r = robot_post('/api/robot/stop', {})
            out.update(job=r['job'] or out['job'], groups=r['groups'])
        except ValueError:
            pass
    if not (out['auto'] or out['job'] or out['groups']): raise ValueError('멈출 작업이 없다')
    return out


def auto_state():
    """작업 화면의 연속 작업 칸 — 단계·지금 도는 작업의 진행 + 시작을 막는 것(로봇 드라이버·bond_runner 등)."""
    if not ROBOT or not ROBOT.ok: return dict(enabled=False)
    pr, j, A = ROBOT.processes(), running_job(), AUTO
    own = j.get('pgid') if j else None
    out = dict(enabled=True, block=ROBOT.preflight(pr, start=True), others=[b['what'] for b in pr['busy'] if b['pgid'] != own],
               busy=dict(id=j['id'], stage=j['stage'], name=j['name'], auto=j.get('auto'), started=j['started'], stopping=j.get('stopping')) if j else None,
               tcp=ROBOT.tcp_range(), t=time.time(),          # t: 서버 시각 (화면이 다른 PC 여도 걸린 시간을 맞게)
               disp_last=disp_last(), p_units=P_UNITS)        # 마지막으로 넣은 압력·노즐 (화면을 처음 열 때 채움)
    if A:
        out['auto'] = {k: A.get(k) for k in ('id', 'name', 'state', 'step', 'steps', 'step_sec', 'msg', 'resume', 'scan', 'result', 'aid', 'part', 'move_max',
                                             'dispense', 'tcp', 'started', 'seg_started', 'ended', 'run', 'mode', 'logfile', 'pressure', 'pressure_unit', 'nozzle')}
        out['auto'].update(fuse=A['p']['fuse'], path=rel(A['p']['path']), stopping=A['stop'], mode=align_name(A['mode']))   # mode = Origin · Swift · Precise
        jj = JOBS.get(A.get('job') or '')
        if jj and jj['state'] == 'running':
            now = dict(stage=jj['stage'], started=jj['started'])
            if jj.get('aid'):                                # 검증·실행 진행 (이번 작업이 쓴 결과 파일에서)
                s = ROBOT.status(ROBOT.approval(jj['aid'], jj.get('part')), since=jj['started'] - 1)
                now.update(check=(s['check'] or s['preview'] or {}).get('status'), run=(s['run'] or {}).get('status'), progress=(s['run'] or {}).get('progress'))
            out['auto']['now'] = now
    return out


# ---------------------------------------------------------------- 올리기
def check_scan(fn):
    """실측 스캔 PCD 인지 검사하고 '점 N · frame' 설명을 돌려준다 (아니면 ValueError)."""
    head = sr.pcd_header(fn)
    if not sr.is_scan_pcd(head):
        raise ValueError('실측 PCD 가 아니다 (FIELDS 에 x y z 가 없거나 CAD 합성 PCD)')
    try:
        sr.read_pcd(fn)                                     # 머리·크기 검사 (POINTS 만큼 데이터가 있나)
    except (ValueError, KeyError, IndexError) as e:
        raise ValueError('PCD 를 읽지 못했다 — 머리가 깨졌거나 POINTS 수만큼 데이터가 없다 (%s)' % e)
    pts = re.search(r'^POINTS (\d+)', head, re.M)
    fr = re.search(r'frame_id:\s*(\S+)', head)
    return '점 %s · %s' % (format(int(pts.group(1)), ','), fr.group(1) if fr else '좌표 주석 없음')


def raised_note(fn):
    """카메라 좌표 스캔에서 지그 위로 높이 솟은 점(로봇 팔·니들·손)이 많으면 경고 한 줄, 아니면 None.
    2026-10-29: 로봇이 지그 위에 있을 때 찍은 스캔은 11% (정합 실패), 정상 스캔 3장은 0%."""
    z = np.asarray(sr.read_pcd(fn)[2]['z'], float)
    z = z[np.isfinite(z)]
    if not len(z): return None
    frac = np.count_nonzero(z < np.median(z) - RAISED_MM) / len(z)
    if frac <= RAISED_FRAC: return None
    return ('경고: 지그 판보다 %.0fmm 넘게 카메라 쪽으로 솟은 점이 %.1f%% — 로봇 팔·니들·손이 지그 위를 가렸을 수 있다. '
            '정합이 실패하면 로봇을 지그 밖으로 비키고 다시 찍을 것' % (RAISED_MM, 100 * frac))


# ---------------------------------------------------------------- serve.py · ctl.py · live.py 가 부르는 것
def jcopy(x):
    """JSON 으로 한 번 오간 사본 — 예전 8770 HTTP 응답과 같은 모양 (튜플 → 목록, NaN·inf → None),
    작업 스레드가 고치는 dict 를 화면 쪽이 그대로 들고 있지 않게."""
    try:
        return json.loads(json.dumps(x, ensure_ascii=False, allow_nan=False))
    except ValueError:
        return json.loads(json.dumps(json_finite(x), ensure_ascii=False))


def part_paths():
    """로봇 part 번호 → 경로 CSV (inputs() 의 경로 목록과 같은 규칙 — 로봇이 지금 쓰는 CSV 가 있으면 그것). 스캔·결과 목록은 읽지 않는다."""
    if not ROBOT or not ROBOT.ok: return {}
    rc = robot_csv()
    keys = ROBOT.part_keys()
    out = {}
    for r in sr.list_path_csvs(PATH_DIRS):
        if not path_listed(r['path']): continue
        part = ROBOT.part_of(r['path'], keys) if keys else None
        robot = bool(rc) and os.path.realpath(r['path']) == rc
        if part and (part not in out or robot): out[part] = r['path']
    return out


def job_info(jid):
    """작업 하나 (예전 GET /api/job/<id> 와 같음, 검증·실행 진행은 빼고) — 없으면 None."""
    j = JOBS.get(jid)
    if not j: return None
    return {k: j.get(k) for k in ('id', 'name', 'state', 'stage', 'scan', 'log', 'rc', 'aid', 'part', 'stopping', 'status', 'ended')}


def export_check(rids, pcd=False):
    """내려받기 전 확인 창: 개수 · 대략 크기 (MB) · 2D · 스캔 수."""
    want = set(rids)
    rows = [r for r in runs() if r['rid'] in want]
    size = sum(os.path.getsize(f) for r in rows for f in (r.get('image2d'), r.get('logfile'), r.get('csv'), r.get('result_file'))
               + ((r.get('scan'),) if pcd else ()) if f and os.path.isfile(f))
    return dict(n=len(rows), mb=round(size / 1e6, 1), image2d=sum(1 for r in rows if r['has_image2d']), scan=sum(1 for r in rows if r['has_scan']))


def old_server():
    """떠 있는 예전 오차보정 대시보드 서버(error_compensator/dashboard.py) pid 들."""
    out = []
    for pid in os.listdir('/proc'):
        if not pid.isdigit() or int(pid) == os.getpid(): continue
        try:
            with open('/proc/%s/cmdline' % pid, 'rb') as f: cmd = f.read().split(b'\0')
        except OSError:
            continue
        if any(a.endswith(b'error_compensator/dashboard.py') for a in cmd[:4]): out.append(int(pid))
    return out


STARTED = dict(passive=None)


def start(passive=False):
    """serve.py 가 뜰 때 한 번 — 촬영 도우미 · FR5 다리 · 카메라 기록 · 살아 있던 로봇 작업 이어받기 · C11 상주 서버.
    passive = 장비에 닿는 것 없이 읽기만 (시험용 — 도우미·다리를 띄우지 않고 카메라 기록도 쓰지 않는다. 조작은 serve.py 가 막는다)."""
    if STARTED['passive'] is not None: return
    STARTED['passive'] = passive
    if not REC_OK and REC: say('기록 폴더가 없다 (SSD 가 안 붙음?): %s — error_compensator/scans·out 에 저장' % REC)
    say('스캔: %s · 보정 결과: %s · 작업 기록: %s' % (rel(args.scan_dir), rel(OUT), rel(LOG_DIR)))
    if ROBOT and ROBOT.ok: say('로봇 승인·실행 기록: %s' % rel(ROBOT.root))
    else: say('로봇 실행이 꺼져 있다 — 작업 공간이 없다: %s' % args.robot_ws)
    if passive:
        CAM.start = FR5B.start = lambda: None             # 읽기만: 도우미를 띄우지 않는다 (FR5 상태는 «다리 없음» 으로 보임)
        say('시험 모드 (--passive): 촬영 도우미 · FR5 다리 · 카메라 기록 · 로봇 작업 이어받기 · C11 서버를 띄우지 않음')
        return
    old = old_server()
    if old:
        raise SystemExit('예전 오차보정 대시보드(error_compensator/dashboard.py, pid %s)가 떠 있어요 — 둘이 같이 돌면 촬영 도우미·FR5 다리·로봇 작업이 겹쳐요. '
                         '그 창(tmux aiglass:dashboard)을 Ctrl+C 로 끈 뒤 다시 띄워 주세요.' % ','.join(map(str, old)))
    CAM.start()                                                # 촬영 도우미를 미리 (첫 촬영부터 빠르게)
    FR5B.start()                                               # FR5 다리 (관절값·E-stop·활성화 상태)
    threading.Thread(target=camera_logger, name='engine-camlog', daemon=True).start()   # 카메라 기록 → 기록 폴더 camera/
    robot_adopt()                                              # 다시 띄우기 전부터 돌던 로봇 작업 이어받기
    c11_server_start()                                         # Precise 정합(C11) 상주 서버를 미리 (이미 떠 있으면 그대로)


# ---------------------------------------------------------------- 개발자 모드 «상세 화면» 카드(js/detail.js)가 읽는 API — serve.py Handler 가 섞어 쓴다
ROUTES = ('/api/inputs', '/api/runs', '/api/result', '/api/scan_points', '/api/image2d', '/api/export', '/api/fr5/model', '/api/fr5/joints', '/api/cad_mesh')


def owns(path):
    """이 주소를 Routes 가 답하나 (serve.py 의 /api/live · /api/ctl/* · /api/report 는 serve.py 가 먼저 가져간다). 읽기(GET)만."""
    return path in ROUTES or path.startswith(('/out/', '/fr5/mesh/'))


class Routes:
    """상세 카드의 읽기 API (예전 8770 HTTP 처리에서 쓰는 것만 남김) — serve.py 의 Handler 가 이것을 섞는다. Host·같은 네트워크 검사는 serve.py 가 먼저 한다."""

    def send(self, code, body, ctype='application/json; charset=utf-8', extra=None):
        if isinstance(body, (dict, list)):
            try: body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
            except ValueError:                              # NaN·inf → null (브라우저 JSON.parse 는 NaN 을 못 읽어 응답 전체를 버린다, 2026-11-02 FR5 관절 속도)
                body = json.dumps(json_finite(body), ensure_ascii=False).encode('utf-8')
        elif isinstance(body, str): body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        for k, v in (extra or {}).items(): self.send_header(k, v)
        self.end_headers()                                  # Cache-Control: no-store 는 serve.py Handler.end_headers 가
        self.wfile.write(body)

    def send_file(self, fn, download=False):
        if not os.path.isfile(fn): return self.send(404, {'error': '없는 파일'})
        with open(fn, 'rb') as f: data = f.read()
        extra = {'Content-Disposition': "attachment; filename*=UTF-8''%s" % urllib.parse.quote(os.path.basename(fn))} if download else None
        self.send(200, data, CTYPE.get(os.path.splitext(fn)[1].lower(), 'application/octet-stream'), extra)

    def send_stream(self, fn, name, ctype):
        """큰 파일(내려받을 ZIP)을 메모리에 다 올리지 않고 1 MB 씩 보낸다."""
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(os.path.getsize(fn)))
        self.send_header('Content-Disposition', "attachment; filename*=UTF-8''%s" % urllib.parse.quote(name))
        self.end_headers()
        with open(fn, 'rb') as f: shutil.copyfileobj(f, self.wfile, 1 << 20)

    def fail(self, e, code=400):
        say('%s %s → %s: %s' % (self.command, self.path, type(e).__name__, e))
        self.send(code, {'error': str(e)})

    def eng_get(self):
        u = urllib.parse.urlparse(self.path)
        q = {k: v[-1] for k, v in urllib.parse.parse_qs(u.query).items()}
        try:
            if u.path == '/api/inputs':                     # 정합 결과 · 스캔 목록
                return self.send(200, inputs())
            if u.path == '/api/runs':                       # 토출 기록 (로봇 실행마다 압력·노즐·속도·결과·정합 모드)
                return self.send(200, dict(runs=runs(), file=RUNS_FILE))
            if u.path == '/api/export':                     # 고른 토출 기록 → ZIP (only=csv 면 표만, check=1 이면 개수·크기만). ids = 기록 ID(rid) 쉼표로
                rids = [s_ for s_ in q.get('ids', '').split(',') if s_]
                if not rids: raise ValueError('고른 기록이 없다')
                if q.get('check') == '1':
                    return self.send(200, export_check(rids, pcd=q.get('pcd') == '1'))
                if q.get('only') == 'csv':
                    rows = sorted((r for r in runs() if r['rid'] in set(rids)), key=lambda r: r['started'])
                    if not rows: raise ValueError('고른 실행 기록이 없다')
                    return self.send(200, runs_csv(rows).encode('utf-8'), 'text/csv; charset=utf-8',
                                     {'Content-Disposition': "attachment; filename*=UTF-8''%s" % urllib.parse.quote('dispense_runs_%s_%d.csv' % (time.strftime('%Y%m%d_%H%M%S'), len(rows)))})
                fn = export_runs(rids, pcd=q.get('pcd') == '1')
                try:
                    say('토출 기록 내려받기: %d개%s → %s (%.1f MB)' % (len(rids), ' · 스캔 PCD 포함' if q.get('pcd') == '1' else '', os.path.basename(fn),
                                                                os.path.getsize(fn) / 1e6))
                    return self.send_stream(fn, os.path.basename(fn), 'application/zip')
                finally:
                    try: os.remove(fn)
                    except OSError: pass
            if u.path == '/api/image2d':                    # 촬영 때 같이 찍은 2D 컬러 (스캔 폴더 안의 *_2d.png 만)
                rp = os.path.realpath(q.get('f') or '')
                roots = [os.path.realpath(os.path.expanduser(d)) for d in SCAN_DIRS]
                if not rp.endswith('_2d.png') or not any(rp.startswith(r + os.sep) for r in roots): raise ValueError('열 수 없는 2D 이미지: %s' % q.get('f'))
                return self.send_file(rp)
            if u.path == '/api/scan_points':                # 스캔 PCD 점 (카메라 좌표)
                return self.send(200, scan_points(q.get('f')), 'application/octet-stream')
            if u.path == '/api/result':                     # 결과 폴더의 viewer.json
                name = os.path.basename(q.get('name', ''))
                return self.send_file(os.path.join(OUT, name, 'viewer.json'))
            if u.path.startswith('/out/'):                  # 결과 폴더의 파일 (viewer_scan.bin 등)
                parts = [urllib.parse.unquote(s_) for s_ in u.path.split('/')[2:]]
                fn = os.path.realpath(os.path.join(OUT, *parts))
                if not fn.startswith(os.path.realpath(OUT) + os.sep) or len(parts) != 2:
                    return self.send(403, {'error': '결과 폴더 밖'})
                return self.send_file(fn, download=q.get('dl') == '1')
            if u.path == '/api/fr5/model':                  # FR5 관절 3D: URDF · 홈 자세 · 지그 위치
                return self.send(200, fr5_model())
            if u.path == '/api/fr5/joints':                 # FR5 관절 3D: 다리의 마지막 /joint_states (0.1초마다)
                return self.send(200, fr5_joints())
            if u.path.startswith('/fr5/mesh/'):             # FR5 관절 3D: 링크 STL
                return self.send_file(fr5_mesh(u.path.rsplit('/', 1)[1]))
            if u.path == '/api/cad_mesh':                   # FR5 관절 3D: 지그 CAD 메시
                ex = [s_ for s_ in q.get('exclude', '').split(',') if s_]
                return self.send(200, cad_mesh(q.get('mesh'), ex), 'application/octet-stream')
            return self.send(404, {'error': '없는 주소'})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ValueError as e:
            self.fail(e, 400)
        except Exception as e:
            self.fail(e, 500)
