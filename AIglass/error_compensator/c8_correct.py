# -*- coding: utf-8 -*-
"""정합 2번 «CAD 휨 정합·지그 비관통» (C11, 2026-11-02 처음엔 C8) — scan_correct.py 와 같은 인자로 부르면, 1번(대시보드 AG) 결과 폴더를 만든 뒤 보정 경로만 2번(C11) 으로 바꾼다 (2026-11-02 사용자: «대시보드의 현재
알고리즘을 정합 1번, 새로운 알고리즘(C8)을 2번으로 해서 선택할 수 있게», 이름은 알고리즘 요약 — 1번 «실측 휨 맞춤», 2번 «CAD 휨 정합·지그 비관통»).

2026-11-03 사용자 «대시보드에 C8로 된건 C11로 변경»: 정합은 C11 (파일 이름·algo 키 'c8'·결과 폴더 꼬리 __c8 은 예전 그대로).
C11 = sg_fast 조합 (앞단: AG 초기 정렬 + 결정적 지그 ICP + smartglass R12 시작점 19개 전부를 GPU 로 / smartglass R15 휨 + 지그 비관통,
GPU 지그·데이터항, 결과가 비트 단위로 같은 R15 가속 csph·nnb·mslast) — `python -m sgfast.run --combo C11` (~/aiglass_ws/sg_fast).
C8 과 다른 점은 R12 (간이판 lite3 → smartglass 와 같은 19개 시작점): d20261102_006 path5 1.63 → 0.11 mm (phase2/jetson_c8.md 25·26절).
보정 경로는 그 정합 결과로 smartglass 의 path_from_registration.py 가 만든다.
정합은 상주 C11 서버(sgfast.server --queue, 대시보드를 켤 때 `c8_correct.py --ensure-server` 로 띄움; 꺼져 있으면 여기서 띄운다)에 맡긴다 —
프로세스·GPU·커널을 미리 올려 두어 스캔마다 콜드 실행(약 105초)보다 빠르다. 서버가 안 되면 예전처럼 콜드 실행(sgfast.run).
`--stop-server` 로 끈다. AIGLASS_C11_SERVER=0 이면 서버를 쓰지 않는다.

  1) scan_correct.py (1번) 를 그대로 돌린다 → viewer.json·실측 3D·그림·로봇 승인에 쓰는 정보 (약 10초)
  2) 같은 스캔의 C11 정합 (스캔마다 한 번, 서버 루트 <기록 폴더>/c11_server/ (src 는 ~/aiglass_ws/sg_fast/c11_src 링크) 또는
     콜드면 ~/aiglass_ws/sg_fast/c8_cache/<스캔>_<해시>_C11/ 에 남겨 (2026-11-06~, 기록 폴더 = 데이터만)
     같은 스캔의 다른 경로는 바로 씀)
  3) 고른 경로 CSV(path1·4·5 = 안경테·왼 다리·오른 다리)를 C11 결과로 보정 (smartglass path_from_registration.py, 검사·니들 여유 포함)
  4) 결과 폴더의 보정 CSV·viewer.json 경로(P·robot·N)·로봇 로더 검사·판정을 C11 것으로 바꾼다. 1번 CSV 는 <이름>_AG.csv 로 남긴다.
     3D 의 실측·부품 표시와 점별 분류(h·cls…)는 1번 정합 기준 그대로 — viewer.json 경고에 적는다.
종료 코드는 scan_correct 와 같다: 0 = 끝, 2 = 정합 실패(보정 CSV 없음), 그 밖 = 오류.
"""
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SGF = os.environ.get('AIGLASS_SGFAST', os.path.expanduser('~/aiglass_ws/sg_fast'))   # sg_fast (C11) 실행 코드 (2026-11-05 SSD → aiglass_ws)
SGF_PY = os.path.join(SGF, 'venv', 'bin', 'python')
COMBO = 'C11'                                                                      # sg_fast 조합 (2026-11-02 C8 → 2026-11-03 C11)
C8_FLAGS = 'gjig,gdata,qpcg,lpcg,ctie,csph,nnb,mslast'                            # Jetson C11 R15 플래그 (phase2/jetson_c8.md 25절)
PATH_BODY = {1: 1, 4: 2, 5: 3}                                                    # 경로 번호 → smartglass body (안경테·왼 다리·오른 다리)
SRV = os.environ.get('AIGLASS_C11_SERVER_DIR', '/media/jet/data/AIglass_dashboard/c11_server')   # 상주 서버 루트 (SG 루트 형식)
SRV_Q = os.path.join(SRV, 'queue')                                                 # 요청 <시리즈>.req.json → 답 <시리즈>.res.json
SRV_SRC = os.path.join(SGF, 'work_jetson', 'dscan_root', 'src')                   # smartglass src + 대시보드 스캔 시리즈(d2026…) 설정 패치
SG_DATA = os.path.expanduser('~/aiglass_ws/smartglass/data')                      # smartglass CAD·경로 (읽기만, 2026-11-05 SSD → aiglass_ws)
DASH_OFF_CAD = 0.10     # 현장 조정으로 CAD 면 밖(0.03 mm 초과)에 옮긴 비드 점의 '정합 형상 위 거리' 검사 허용 mm (SG 는 모든 점 0.001; 사용자 결정 2026-11-03 0.05)
#   2026-11-06 0.05 → 0.10 (사용자 «0.1mm로»): path4(점 1010 개가 CAD 면 밖) 가 부품 휨(lift)이 ±0.6~0.74 mm 로 크게 잡힌 스캔 023·024 에서 0.0531·0.0515 mm 로 걸림 (평소 0.002~0.034).
#   사용자 «4번파츠 정합이 실패했는데 수정해줘» — 백업 ~/aiglass_ws/backup/c8_offcad008_20261106/. 상주 서버를 다시 띄워야 반영 (SGFAST_DASH_OFF_CAD 는 서버 띄울 때 넘김)
T0 = time.time()


def log(msg):
    print('[%5.1fs] [정합 2번] %s' % (time.time() - T0, msg), flush=True)


def arg(name):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else None


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def run(cmd, cwd=None, env=None, prefix=''):
    """자식 출력을 그대로 흘려 대시보드 작업 로그에 남긴다."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(prefix + line.rstrip('\n'), flush=True)
    return p.wait()


def read_rows(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(l for l in f if not l.startswith('#')))


def patch_common(src_dir, series, pcd_rel, pcd_sha):
    """C11 루트의 smartglass common.py 에 이 스캔 시리즈를 v7 설정(CAD 1028_1, 자석, 센서 반경 0.53, f001_v4 공유)으로 넣는다."""
    p = os.path.join(src_dir, 'common.py')
    s = open(p, encoding='utf-8').read()
    if '"%s"' % series in s:
        return
    subs = [(r'^_SHARED = \{', '_SHARED = {"%s": {"f001": "v4"}, ' % series),
            (r'^MAGNET_BODIES = SERIES in \(', 'MAGNET_BODIES = SERIES in ("%s", ' % series),
            (r'^_INPUTS = \{', '_INPUTS = {"%s": (_CAD_1028_1, (ROOT / "%s", "%s")), ' % (series, pcd_rel, pcd_sha)),
            (r'^SENSOR_RADIUS_MM = \{', 'SENSOR_RADIUS_MM = {"%s": 0.53, ' % series)]
    for pat, rep in subs:
        s, n = re.subn(pat, rep, s, count=1, flags=re.M)
        if n != 1:
            raise RuntimeError('common.py 에서 %r 를 못 찾음 — smartglass common.py 형식이 바뀌었나' % pat)
    open(p, 'w', encoding='utf-8').write(s)


def c8_registration(scan, cache_base):
    """스캔 하나의 C11 정합 (있으면 다시 쓰고, 없으면 계산) → (루트, 시리즈). 캐시 폴더에 조합 이름을 붙여 예전 C8 정합과 섞이지 않게."""
    sh = sha256(scan)
    series = 'g' + sh[:12]
    root = os.path.join(cache_base, '%s_%s_%s' % (os.path.splitext(os.path.basename(scan))[0], sh[:8], COMBO))
    done = os.path.join(root, 'pipeline_%s_%s.json' % (series, COMBO))
    exps = ['R15%s_lift_CR_h15_lb1' % COMBO + ('' if b == 1 else '_b%d' % b) for b in (1, 2, 3)]
    recs = [os.path.join(root, 'results', 'experiments_' + series, e, 'record.json') for e in exps]
    if os.path.isfile(done) and all(os.path.isfile(r) for r in recs):
        log('같은 스캔의 %s 정합을 다시 씀: %s' % (COMBO, root))
        return root, series
    os.makedirs(os.path.join(root, 'scan'), exist_ok=True)
    # OPENBLAS_THREAD_TIMEOUT=4: 쉬는 OpenBLAS 도우미 스레드가 코어를 돌며 기다리지 않게 (결과 같음, sgfast.server 기본과 같음)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', NUMBA_NUM_THREADS='2', OPENBLAS_THREAD_TIMEOUT='4',
               PYTHONPATH=SGF, MPLBACKEND='Agg')
    env.pop('PYTHONNOUSERSITE', None)
    rc = subprocess.run([SGF_PY, '-c', 'import sys; sys.path.insert(0, %r); from sgfast.pipeline import make_root; make_root(%r)' % (SGF, root)],
                        cwd=SGF, env=env, stdout=subprocess.DEVNULL).returncode
    if rc:
        raise RuntimeError('%s 작업 폴더를 못 만듦 (make_root rc %d)' % (COMBO, rc))
    link = os.path.join(root, 'scan', os.path.basename(scan))                    # smartglass 는 입력을 루트 안 경로로 적는다 (relative_to)
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(scan), link)
    patch_common(os.path.join(root, 'src'), series, 'scan/' + os.path.basename(scan), sh)
    log('%s 정합 시작 (시리즈 %s, %s)' % (COMBO, series, root))
    rc = run([SGF_PY, '-m', 'sgfast.run', '--pcd', link, '--series', series, '--combo', COMBO, '--out', root, '--r15-flags', C8_FLAGS],
             cwd=SGF, env=env, prefix='  ')
    if not all(os.path.isfile(r) for r in recs):
        raise RuntimeError('%s 정합 실패 (rc %s) — 로그 %s/pipeline_logs/' % (COMBO, rc, root))
    if rc:                    # 정합(R15)은 끝났고 sg_fast 자체 경로 단계만 실패 — 경로는 아래에서 고른 CSV 로 따로 만든다
        log('sgfast.run rc %s (정합 결과는 있음 — 경로는 따로 만든다)' % rc)
    return root, series


def server_info():
    """상주 C11 서버의 server.json (state idle·busy), 띄우는 중이면 starting.json (state starting), 없거나 죽었으면 None."""
    for name in ('server.json', 'starting.json'):
        try:
            info = json.load(open(os.path.join(SRV_Q, name), encoding='utf-8'))
            with open('/proc/%d/cmdline' % int(info['pid']), 'rb') as f:
                if b'sgfast.server' in f.read():
                    return info if name == 'server.json' else dict(info, state='starting')
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return None


def setup_server_root():
    """서버 루트 (SG 루트 형식): src = smartglass src 사본(대시보드 스캔 시리즈 d2026… 패치), data/{CAD,bonding_path,temp} → smartglass,
    data/PCD = 스캔 링크, results/f001_v4 = CAD 캐시 공유."""
    for d in (os.path.join(SRV, 'data', 'PCD'), os.path.join(SRV, 'results'), SRV_Q):
        os.makedirs(d, exist_ok=True)
    if not os.path.isfile(os.path.join(SRV, 'src', 'common.py')):
        shutil.copytree(SRV_SRC, os.path.join(SRV, 'src'), ignore=shutil.ignore_patterns('__pycache__'))
    links = [(os.path.join(SRV, 'data', d), os.path.join(SG_DATA, d)) for d in ('CAD', 'bonding_path', 'temp')]
    links.append((os.path.join(SRV, 'results', 'f001_v4'), os.path.join(SGF, 'ref_scans', 'results', 'f001_v4')))
    for l, t in links:
        if not os.path.lexists(l):
            os.symlink(t, l)


def ensure_server(wait_s=0.0):
    """상주 C11 서버가 없으면 띄운다 (따로 세션 — 대시보드가 작업을 멈춰도 같이 죽지 않음). wait_s 초까지 준비를 기다린다."""
    import fcntl
    if os.environ.get('AIGLASS_C11_SERVER') == '0':
        return None
    info = server_info()
    if not info:
        if not (os.path.isdir(os.path.dirname(SRV)) and os.path.isfile(SGF_PY)):    # SSD 기록 폴더·sg_fast 가 없으면 (eMMC 에 만들지 않게)
            return None
        setup_server_root()
        with open(os.path.join(SRV, 'start.lock'), 'w') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)                       # 대시보드 기동과 작업이 동시에 띄우지 않게
            info = server_info()
            if not info:
                for f in ('server.json', 'starting.json'):
                    if os.path.exists(os.path.join(SRV_Q, f)):
                        os.unlink(os.path.join(SRV_Q, f))
                env = dict(os.environ, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', NUMBA_NUM_THREADS='2', PYTHONPATH=SGF, MPLBACKEND='Agg',
                           SGFAST_DASH_OFF_CAD=str(DASH_OFF_CAD))
                env.pop('PYTHONNOUSERSITE', None)
                with open(os.path.join(SRV, 'server.log'), 'a') as lf:
                    p = subprocess.Popen([SGF_PY, '-u', '-m', 'sgfast.server', '--combo', COMBO, '--root', SRV, '--workers', '9', '--abandon',
                                          '--pipeline', '1', '--r15-flags', C8_FLAGS, '--queue', SRV_Q],
                                         cwd=SGF, env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                json.dump(dict(pid=p.pid, t=time.time()), open(os.path.join(SRV_Q, 'starting.json'), 'w'))
                info = dict(pid=p.pid, state='starting')
                log('C11 상주 서버를 띄움 (pid %d, 준비 약 40초, 기록 %s)' % (p.pid, os.path.join(SRV, 'server.log')))
    t = time.time()
    while info and info.get('state') == 'starting' and time.time() - t < wait_s:
        time.sleep(1.0)
        info = server_info()
    return info


def stop_server():
    import signal
    info = server_info()
    if info:
        os.killpg(os.getpgid(int(info['pid'])), signal.SIGTERM)       # 서버와 R15 워커 (같은 프로세스 그룹)
    return info


def tail_server_log(path, pos):
    """서버 기록에서 새 줄 중 진행·오류 줄만 대시보드 작업 기록으로 옮긴다."""
    try:
        with open(path, 'rb') as f:
            f.seek(pos)
            data = f.read()
    except OSError:
        return pos
    nl = data.rfind(b'\n')
    if nl < 0:
        return pos
    for line in data[:nl].decode('utf-8', 'replace').splitlines():
        if '[sgfast.server]' in line or 'Traceback' in line or 'Error' in line:
            print('  ' + line, flush=True)
    return pos + nl + 1


def c11_series(scan, sh):
    """서버 루트의 시리즈 이름 d<스캔이름>_<해시8> (이름이 2026… 이 아니면 d2026_<해시12>): 서버 루트 src 의 패치가 d2026… 시리즈를
    대시보드 스캔 설정(CAD 1028_1, 자석, 센서 반경 0.53)으로 data/PCD/<시리즈[1:]>.pcd 에서 읽는다."""
    stem = os.path.splitext(os.path.basename(scan))[0]
    return 'd%s_%s' % (stem, sh[:8]) if re.fullmatch(r'2026\w*', stem) else 'd2026_%s' % sh[:12]


def c11_submit(scan, sh, n, path):
    """C11 정합 + 고른 경로 보정을 상주 서버에 맡긴다 (기다리지 않음 — 1번과 함께 돈다). 같은 스캔이 서버 루트에 이미 정합돼 있으면
    경로 보정만. → 작업 정보 (서버를 쓸 수 없으면 None)."""
    if os.environ.get('AIGLASS_C11_SERVER') == '0':
        return None
    series = c11_series(scan, sh)
    exps = ['R15%s_lift_CR_h15_lb1' % COMBO + ('' if b == 1 else '_b%d' % b) for b in (1, 2, 3)]
    reuse = all(os.path.isfile(os.path.join(SRV, 'results', 'experiments_' + series, e, 'record.json')) for e in exps)
    info = ensure_server(wait_s=0)
    if not info:
        return None
    pcd = None
    if not reuse:
        pcd = os.path.join(SRV, 'data', 'PCD', series[1:] + '.pcd')
        if os.path.lexists(pcd):
            os.unlink(pcd)
        os.symlink(os.path.abspath(scan), pcd)
    for ext in ('.res.json', '.cancel'):
        if os.path.exists(os.path.join(SRV_Q, series + ext)):
            os.unlink(os.path.join(SRV_Q, series + ext))
    slog = os.path.join(SRV, 'server.log')
    h = dict(series=series, reuse=reuse, res=os.path.join(SRV_Q, series + '.res.json'), slog=slog,
             pos=os.path.getsize(slog) if os.path.isfile(slog) else 0, t=time.time())
    tmp = os.path.join(SRV_Q, series + '.req.tmp')
    json.dump(dict(series=series, pcd=pcd, scan=os.path.abspath(scan), paths={str(n): os.path.abspath(path)}, paths_only=reuse,
                   client_pid=os.getpid(), t=time.time()), open(tmp, 'w'))
    os.replace(tmp, os.path.join(SRV_Q, series + '.req.json'))
    log('%s: 상주 서버에 %s 맡김 (시리즈 %s, 서버 %s) — 1번과 함께 돈다' % (
        COMBO, '경로 보정만 (같은 스캔의 정합을 다시 씀)' if reuse else '정합·경로 보정을', series, info.get('state')))
    return h


def c11_cancel(h):
    """1번이 스캔을 거절함 → 서버의 이 작업을 멈춘다 (대기 중이면 건너뜀, 도는 중이면 R15 를 세움)."""
    with open(os.path.join(SRV_Q, h['series'] + '.cancel'), 'w') as f:
        f.write('1번 정합 실패')


def c11_wait(h, timeout=900):
    """서버의 답 (서버 진행 줄은 대시보드 작업 기록으로 옮김)."""
    while not os.path.isfile(h['res']):
        h['pos'] = tail_server_log(h['slog'], h['pos'])
        if not server_info():
            raise RuntimeError('C11 상주 서버가 작업 중에 끝남 (%s)' % h['slog'])
        if time.time() - h['t'] > timeout:
            raise RuntimeError('C11 상주 서버가 %d분 안에 답하지 않음 (%s)' % (timeout // 60, h['slog']))
        time.sleep(0.3)
    h['pos'] = tail_server_log(h['slog'], h['pos'])
    res = json.load(open(h['res'], encoding='utf-8'))
    os.unlink(h['res'])
    if not res.get('ok'):
        raise RuntimeError('C11 서버 실패: %s' % res.get('error'))
    return res


def robot_loader_check(csv_path, robot_pkg):
    """scan_correct.py 의 로봇 로더 검사와 같음: 로봇이 실제로 쓰는 path_preview_data.load_path 로 읽힌다."""
    try:
        import warnings
        import yaml
        sys.path.insert(0, os.path.join(robot_pkg, 'scripts'))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            import path_preview_data as ppd
            from path_preview_orientation import DEFAULTS
        cfg = yaml.safe_load(open(os.path.join(robot_pkg, 'config', 'path_preview.yaml'), encoding='utf-8'))['preview_path']['ros__parameters']
        st = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
        d = ppd.load_path(csv_path, '', cfg['csv_x_axis'], cfg['csv_z_axis'], st, cfg['csv_coordinate_mode'], None, None, cfg.get('csv_to_base_yaw_deg', 0.0))
        return dict(ok=True, points=len(d['positions']), labels=len(d['available_labels']))
    except Exception as e:
        return dict(ok=False, error='%s: %s' % (type(e).__name__, e))


def main():
    if '--ensure-server' in sys.argv[1:]:                 # 대시보드 기동 때: 상주 C11 서버를 미리 띄운다
        print(json.dumps(ensure_server(wait_s=float(arg('--wait') or 0)), ensure_ascii=False), flush=True)
        return
    if '--stop-server' in sys.argv[1:]:
        print(json.dumps(stop_server(), ensure_ascii=False), flush=True)
        return
    scan, path, out = arg('--scan'), arg('--path'), arg('--out')
    if not (scan and path and out):
        sys.exit('사용: c8_correct.py --scan S --path P --out O [scan_correct.py 의 다른 인자]')
    m = re.fullmatch(r'path(\d+)\.csv', os.path.basename(path))
    n = int(m.group(1)) if m else None
    if n not in PATH_BODY:
        sys.exit('정합 2번(CAD 휨 정합·지그 비관통)은 path1·path4·path5 (안경테·왼 다리·오른 다리) 만 — 받은 경로 %s' % os.path.basename(path))
    b = PATH_BODY[n]

    # 0) C11 은 1번 결과를 쓰지 않는다 (원본 스캔에서 따로 정합) → 상주 서버에 먼저 맡기고 1번과 함께 돌린다
    h = None
    try:
        h = c11_submit(scan, sha256(scan), n, path)
    except Exception as e:
        log('상주 서버에 못 맡김 (%s: %s) — 1번 뒤 콜드 실행으로' % (type(e).__name__, e))

    # 1) 1번 정합 (대시보드 AG) 그대로 — viewer.json·실측 3D·그림, 그리고 불량 스캔 거르기
    log('1번(실측 휨 맞춤)으로 결과 폴더를 만든다 (3D·그림·승인 정보)')
    cmd = [sys.executable] + (['-s'] if sys.flags.no_user_site else []) + ['-u', os.path.join(HERE, 'scan_correct.py')] + sys.argv[1:]
    rc = run(cmd)
    vf = os.path.join(out, 'viewer.json')
    if rc != 0 or not os.path.isfile(vf):
        if h:
            c11_cancel(h)
            log('1번이 스캔을 거절해 서버의 C11 작업을 멈춤')
        log('1번 정합이 끝나지 않아(rc %s) 2번을 하지 않는다' % rc)
        sys.exit(rc or 1)

    try:
        c8_steps(scan, path, out, n, b, vf, h)
    except Exception as e:                    # 1번 CSV 가 2번 결과로 승인되지 않게 실패로 표시 (check_approvable 이 막음)
        import traceback
        traceback.print_exc()
        v = json.load(open(vf, encoding='utf-8'))
        v['algorithm'], v['failed'] = COMBO, True
        v['options'] = dict(v.get('options') or {}, algorithm=COMBO)
        v['warnings'] = ['정합 2번(CAD 휨 정합·지그 비관통) 실패: %s: %s — 이 결과는 승인할 수 없다 (보정 CSV 는 1번 것)' % (type(e).__name__, e)] + list(v.get('warnings') or [])
        json.dump(v, open(vf, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
        log('2번 실패 — 결과를 정합 실패로 표시했다')
        sys.exit(2)


def c8_steps(scan, path, out, n, b, vf, h=None):
    # 2)+3) 상주 서버의 답: C11 정합 + 고른 경로 보정 (서버 안의 sgfast.front.paths = smartglass path_from_registration.py 와 같은 CSV,
    #        니들 여유 포함). 서버가 안 되면 예전 콜드 실행: sgfast.run 정합 + path_from_registration.py
    # 콜드 정합 루트(SG src 사본 + 결과)는 sg_fast 옆에 — 기록 폴더(SSD)는 데이터만 (2026-11-06 사용자 «SSD 는 데이터 로깅 DB»).
    # 그 전에는 <기록 폴더>/c8_cache (11-02~03 것은 코드만 ~/aiglass_ws/archive/ssd_code_20261106 로 옮김)
    cache_base = os.environ.get('AIGLASS_C8_CACHE') or os.path.join(SGF, 'c8_cache')
    exp = 'R15%s_lift_CR_h15_lb1' % COMBO + ('' if b == 1 else '_b%d' % b)
    t = time.time()
    res = None
    if h:
        try:
            res = c11_wait(h)
        except Exception as e:                # 서버가 안 되면 예전 콜드 실행 (같은 C11, 느릴 뿐)
            log('상주 서버로 못 함 (%s: %s) — 콜드 실행으로' % (type(e).__name__, e))
    via_server = res is not None
    if via_server:
        d = res['dash'][str(n)]
        root, series, c8_csv, pout = SRV, h['series'], d['csv'], os.path.dirname(d['report'])
        t_reg, t_path = time.time() - h['t'], 0.0
        log('%s 끝 (상주 서버, %s): 맡긴 뒤 %.1f s (1번 뒤 기다림 %.1f s), 서버 안 스캔 → 경로 %.1f s, 고른 시작점 %s' % (
            COMBO, '경로만' if h['reuse'] else '정합·경로', t_reg, time.time() - t, float(res.get('critical_wall_s') or -1), res.get('selected')))
        rep = json.load(open(d['report'], encoding='utf-8'))
        frep = rep['files']['path%d.csv' % n]
        if not c8_csv or not os.path.isfile(c8_csv):
            raise RuntimeError('%s 경로 보정 검사 실패로 보정 CSV 를 안 만들었다 — %s (보고 %s)' % (COMBO, check_failures(frep), d['report']))
    else:
        root, series = c8_registration(scan, cache_base)
        t_reg = time.time() - t
        c8_csv, pout, rep, frep, t_path = cold_path(root, series, exp, path, out, n)
    write_result(out, n, vf, c8_csv, pout, rep, frep, root, series, exp, t_reg, t_path, via_server)


def cold_path(root, series, exp, path, out, n):
    """콜드 실행: 고른 경로를 C11 정합으로 보정 (smartglass path_from_registration.py, 그 루트의 src 그대로)."""
    work = os.path.join(out, 'c8')
    src_dir, pout = os.path.join(work, 'src_path'), os.path.join(work, 'path')
    os.makedirs(src_dir, exist_ok=True)
    shutil.copyfile(path, os.path.join(src_dir, 'path%d.csv' % n))
    env = dict(os.environ, SG_SERIES=series, MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONNOUSERSITE', None)
    t = time.time()
    rc = run([SGF_PY, 'path_from_registration.py', '--exp', exp, '--paths', str(n), '--src', src_dir, '--out', pout],
             cwd=os.path.join(root, 'src'), env=env, prefix='  ')
    t_path = time.time() - t
    rep = json.load(open(os.path.join(pout, 'report.json'), encoding='utf-8'))
    frep = rep['files']['path%d.csv' % n]
    c8_csv = os.path.join(pout, 'path%d.csv' % n)
    bad = [k for k, v in (frep.get('checks') or {}).items() if v is False]
    if not os.path.isfile(c8_csv) and bad == ['on_registered_surface']:
        # 현장 조정으로 CAD 면 밖에 옮긴 점만 걸림: 상주 서버와 같은 완화 검사(sgfast.front.paths, 같은 보정 계산)로 다시
        log('경로 검사 on_registered_surface 만 실패 — CAD 면 밖 점 완화 검사(%s mm)로 다시 보정' % DASH_OFF_CAD)
        exps = ','.join('R15%s_lift_CR_h15_lb1' % COMBO + ('' if k == 1 else '_b%d' % k) for k in (1, 2, 3))
        po = os.path.join(work, 'path_offcad')
        rc = run([SGF_PY, '-m', 'sgfast.front.paths', '--results', root, '--series', series, '--paths', str(n), '--exps', exps,
                  '--src', src_dir, '--out', po, '--needle', '--off-cad', str(DASH_OFF_CAD)], cwd=SGF, env=env, prefix='  ')
        t_path = time.time() - t
        pout = os.path.join(po, 'results', 'path_from_reg', '%s_%s' % (series, exp), 'src_path')
        rep = json.load(open(os.path.join(pout, 'report.json'), encoding='utf-8'))
        frep = rep['files']['path%d.csv' % n]
        c8_csv = os.path.join(pout, 'path%d.csv' % n)
    if not os.path.isfile(c8_csv):
        raise RuntimeError('%s 경로 보정 검사 실패로 보정 CSV 를 안 만들었다 — %s (path_from_registration rc %s)' % (COMBO, check_failures(frep), rc))
    return c8_csv, pout, rep, frep, t_path


def check_failures(frep):
    """path_from_registration report 의 실패한 검사 (사람이 읽는 한 줄)."""
    c = frep.get('checks') or {}
    bad = [k for k, v in c.items() if v is False]
    if 'on_registered_surface' in bad and 'off_cad_points' in c:
        bad[bad.index('on_registered_surface')] = ('on_registered_surface (CAD 면 위 점 오차 최대 %.4f mm, 허용 0.001 / CAD 면 밖 점 %d 개 오차 최대 %.4f mm, 허용 %s)'
                                                   % (c['on_registered_surface_on_cad_max_mm'], c['off_cad_points'], c['off_cad_surface_max_mm'], c['off_cad_tol_mm']))
    elif 'on_registered_surface' in bad:
        bad[bad.index('on_registered_surface')] = ('on_registered_surface (정합 형상 위 거리 오차 최대 %.4f mm > 0.001 mm; 명목 경로가 CAD 면에서 최대 %.2f mm 떨어짐'
                                                   ' — 현장 조정으로 CAD 면 밖으로 옮긴 점)' % (c.get('on_registered_surface_max_mm', -1),
                                                                               (frep.get('nominal_to_cad_mm') or {}).get('max', -1)))
    return ', '.join(bad) or '검사 값 없음'


def write_result(out, n, vf, c8_csv, pout, rep, frep, root, series, exp, t_reg, t_path, via_server):
    # 4) 결과 폴더를 C11 경로로 바꾼다
    v = json.load(open(vf, encoding='utf-8'))
    robot_pkg = arg('--robot-pkg') or os.path.expanduser('~/aiglass_ws/src/frcobot_ros2/fairino5_v6_moveit2_config')
    csv_name = (v.get('files') or {}).get('csv') or 'path%d_corrected.csv' % n
    dst = os.path.join(out, csv_name)
    if os.path.isfile(dst):
        shutil.copyfile(dst, os.path.join(out, os.path.splitext(csv_name)[0] + '_AG.csv'))
    shutil.copyfile(c8_csv, dst)
    rc_chk = robot_loader_check(dst, robot_pkg)
    rows = read_rows(dst)
    X = np.array([[float(r[k]) for k in 'xyz'] for r in rows])
    Nr = np.array([[float(r[k]) for k in ('nx', 'ny', 'nz')] for r in rows])
    fr = json.load(open(os.path.join(out, 'report.json'), encoding='utf-8'))['frame']
    R, tt = np.array(fr['R'], float), np.array(fr['t'], float)
    pth = v['path']
    if len(rows) != len(pth['P0']):
        raise RuntimeError('%s CSV 행 수(%d)가 1번 결과(%d)와 다르다' % (COMBO, len(rows), len(pth['P0'])))
    P = (X - tt) @ R                                                               # 로봇 = P·Rᵀ + t (scan_correct report frame)
    disp = np.array(pth['disp'], bool)
    move = np.linalg.norm(P - np.array(pth['P0'], float), axis=1)
    pth.update(P=np.round(P, 5).tolist(), robot=np.round(X, 5).tolist(), N=np.round(Nr @ R, 6).tolist())
    ok = bool(frep.get('ok')) and bool(rep['checks'].get('all_ok')) and rc_chk.get('ok')
    nd = (frep.get('needle') or {}).get('corrected') or {}
    v['algorithm'] = COMBO
    v['options'] = dict(v.get('options') or {}, algorithm=COMBO)
    v['robot_check'] = rc_chk
    v['failed'] = not ok
    v['summary'] = dict(v.get('summary') or {}, move_max_mm=float(move[disp].max()) if disp.any() else 0.0, algorithm=COMBO)
    v['c8'] = dict(series=series, root=root, exp=exp, combo=COMBO, server=via_server, body=frep.get('body'), registration_s=round(t_reg, 1), path_s=round(t_path, 1),
                   path_ok=bool(frep.get('ok')), checks=frep.get('checks'), needle_jig_min_mm=nd.get('jig_min'),
                   move_bead_mm=frep.get('move_bead_mm'), lift_mm=frep.get('lift_mm'),
                   report=os.path.relpath(os.path.join(pout, 'report.md'), out) if os.path.isfile(os.path.join(pout, 'report.md')) else None)
    v['warnings'] = ['정합 2번(CAD 휨 정합·지그 비관통, %s): 보정 경로·로봇 로더 검사·판정은 2번. 3D 의 실측·부품 위치와 점별 분류(h·cls)·그림 overview/path_h 는 1번(실측 휨 맞춤) 기준 '
                     '(1번 보정 CSV 는 %s)' % (COMBO, os.path.splitext(csv_name)[0] + '_AG.csv')] + list(v.get('warnings') or [])
    v['c8']['flags'] = frep.get('flags') or []
    v['warnings'] += ['정합 2번 경로: %s' % fl for fl in v['c8']['flags']]
    if os.path.isfile(os.path.join(pout, 'overview.png')):
        shutil.copyfile(os.path.join(pout, 'overview.png'), os.path.join(out, 'overview_c8.png'))
        v['files'] = dict(v.get('files') or {}, overview_c8='overview_c8.png')
    json.dump(v, open(vf, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
    with open(os.path.join(out, 'report.md'), 'a', encoding='utf-8') as f:
        f.write('\n\n## 정합 2번 — CAD 휨 정합·지그 비관통 (%s)\n\n보정 CSV `%s` 는 2번 정합(%s, 시리즈 %s, %s)으로 만든 것이다. 1번(실측 휨 맞춤) 보정은 `%s`.\n'
                '2번 정합 %.0f s (같은 스캔이면 다시 씀), 경로 보정 %.0f s, 검사 %s, 니들–지그 최소 %s mm, 로봇 로더 %s.\n'
                % (COMBO, csv_name, COMBO, series, root, os.path.splitext(csv_name)[0] + '_AG.csv', t_reg, t_path, '통과' if frep.get('ok') else '실패',
                   '%.3f' % nd['jig_min'] if nd.get('jig_min') is not None else '-', '통과' if rc_chk.get('ok') else rc_chk.get('error')))
    log('2번 보정 경로: %s (검사 %s, 니들–지그 최소 %s mm, 비드 점 이동 %s, 로봇 로더 %s) — 정합 %.0f s + 경로 %.0f s'
        % (dst, '통과' if frep.get('ok') else '실패', '%.3f' % nd['jig_min'] if nd.get('jig_min') is not None else '-',
           frep.get('move_bead_mm'), '통과' if rc_chk.get('ok') else rc_chk.get('error'), t_reg, t_path))
    sys.exit(0 if ok else 2)


if __name__ == '__main__':
    main()
