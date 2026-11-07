# -*- coding: utf-8 -*-
"""보정 경로 승인 → 검증 → 시작 → 정지 (dashboard.py «로봇 실행» 이 쓴다). path1~5 (경로 세트에 pathN.csv 와 partN_path 가 있는 part).

로봇 작업 공간(기본 ~/aiglass_ws — 2026-11-04 부터 로봇·카메라·디스펜서·대시보드를 모두 이 작업 공간에 통합)의 preview_execute / execute_path 를 고치지 않고 부른다.
  승인  보정 결과의 <경로>_corrected.csv 가 이 작업 공간의 part:=N 기본 CSV(path_div/bonding_path1029/pathN.csv)로 만든 것이고
        — 그 파일이거나, 다른 폴더라도 내용(sha256)이 꼭 같은 파일 (예: bonding_path1026/path5.csv = bonding_path1029/path5.csv) — 보정 결과의
        원본 CSV 로 part N 을 정한다. (보정할 때 잰 sha256 이 지금 원본과 같고) seq·label·type·speed_mm_s·dispense 가 원본과 행마다 같은지
        (= 기존 라벨 그대로) 검사한 뒤 <승인 폴더>/pathN/<승인 ID>/pathN.csv 로 복사한다 (읽기 전용, 다시 쓰지 않음 — 실행기가 CSV 를 해시로 잠근다).
        승인 폴더(root): 대시보드가 SSD 기록 폴더의 robot_runs/ 를 준다 (2026-11-01 — 검증·실행 로그와 실행 기록이 eMMC 를 쓰지 않게).
        안 주면 이 작업 공간의 path_div/corrected/. 예전 승인(path_div/corrected/)도 목록에 그대로 나오고 그 자리에서 쓴다 (승인 파일에 절대 경로가 있어 옮기지 않음).
        SSD 는 NTFS 라 읽기 전용 표시(chmod)가 먹지 않는다 — 바뀐 CSV 는 실행기의 해시 검사가 거절한다.
        라벨 YAML 은 승인 폴더에 복사해 쓴다 — zones='drop'(기본) 이면 tcp_z_zones(손으로 넣은 높이 보정 구간)를 비우고, tcp_z_mm 은 모든 라벨을 TCP_Z_MM(6.5 mm, 11-03 전 6 mm)
        으로 통일한다 (unicon 2026-10-29: «이 오차보정에서는 손 높이 보정 구간을 다 빼고 tcp 를 6 mm 로 통일»). 속도·건너뛰기는 그대로. zones='keep' 은 구간을 둔다.
        — 스캔 보정이 그 높이를 이미 재서 반영하므로 두 번 보정되지 않게 (2026-10-29 검토: label 6·10·14 의 +1.3mm 들기가 보정량 +0.8~1.25mm 위에 또 얹힘).
  검증  preview_execute.launch.py part:=N csv_file:=<승인본> id_real:=<승인본 라벨> check_only:=true dispense_enabled:=false
        → MoveIt 계획(PLANNED) + 실행 전 검사(CHECKED). 로봇은 움직이지 않고 디스펜서에도 아무것도 보내지 않는다 (다른 실행의 비드를 끊지 않게).
  시작  execute_path.launch.py preview_result:=<검증한 번들> check_only:=false — 검증한 그 번들만 실행한다 (다시 계획하지 않음).
        실행기가 파일 해시·로봇 모델·충돌 장면·현재 자세·디스펜서를 다시 확인하고 init_set → 경로 시작 → 토출 → init_set 순으로 움직인다.
  정지  프로세스 그룹 전체에 SIGINT — execute_path 가 토출을 먼저 끄고 동작 목표를 취소한다.
        (launch PID 하나에만 SIGTERM/SIGKILL 을 보내면 실행기가 남거나 정리 없이 죽는다 — 2026-10-29 코드 확인)
실행 기록은 승인 폴더의 파일로 쓰고(대시보드가 죽어도 실행은 영향 없음), 작업 정보(job.json: 프로세스 그룹)를 남겨 대시보드를 다시 띄워도 이어받아 멈출 수 있다.
로봇 드라이버(demo_gripper)와 디스펜서(dispense.service)는 이것이 띄우지 않는다 — ROS_DOMAIN_ID 119 에 떠 있는 것을 쓴다 (로봇 연결은 하나뿐).
"""
import os, re, csv, json, math, time, shutil, signal, hashlib, tempfile, subprocess

KEEP = ('seq', 'label', 'type', 'speed_mm_s', 'dispense')   # 보정이 바꾸면 안 되는 열 (라벨·토출 구조)
HARD_MAX_MM = 5.0              # 승인 거절: 원본 대비 경로점 이동이 이보다 크면 (scanreg 부품 이동 한도와 같음)
WARN_MAX_MM = 2.0              # 승인 확인 창에 경고
TCP_Z_MM = 6.5                 # 보정 경로의 노즐 TCP 높이 기본값 (mm) — 승인 사본의 모든 라벨을 이 값으로 통일. 2026-11-03 사용자: 대시보드 기본값 6.5 로 고정 (그 전 6.0 — unicon 10-29 «tcp 를 6 mm 로 통일»)
USER_LABELS = 'yaml_file_user'  # partN_path/ 안의 «내 설정» label 묶음 — label 별 TCP·구간 TCP(tcp_z_zones)·속도 구간을 그대로 쓰는 승인용
                               # (2026-11-04 사용자: «TCP 높이 조절과 속도 조절 … 대시보드에서도 내가 선택해서»). 기본 yaml_file 과 기본 승인은 그대로
TCP_Z_SHIFT_MAX_MM = 3.0       # URDF TCP 에서 이만큼 넘게 다른 tcp_z_mm 은 승인 거절 (미리보기 path_preview_data.MAX_TCP_Z_SHIFT_MM 과 같은 한도 — 단위 실수 막기)
STOP_ESCALATE = ((40, signal.SIGINT), (60, signal.SIGTERM), (75, signal.SIGKILL))   # 정지 뒤 (초, 신호) — 실행기 정리(토출 OFF·취소·저장)가 최대 약 25초
TERMINAL = {'SUCCEEDED', 'CHECKED', 'FAILED', 'INTERRUPTED', 'PLANNED', 'INCOMPLETE'}
# 로봇을 움직이거나 같은 move_group·디스펜서를 쓰는 것 — 떠 있으면 검증·시작을 막는다 (실행한 프로그램 이름으로 가린다, 명령줄 아무 데나가 아니라)
MOVERS = {'execute_path', 'preview_path', 'init_set_home', 'initial_pose_move', 'repeat_path', 'repeat_stack', 'fr5_goal_bridge', 'capture_start'}
MOVER_LAUNCH = {'preview_execute', 'execute_path', 'preview_path', 'repeat_path', 'repeat_full_cycle', 'capture_start'}


def program(argv):
    """(실행한 프로그램 이름(.py 뺌), ros2 launch 면 그 launch 파일 이름 아니면 None) — python3 x.py 는 x, ros2 launch pkg a.launch.py 는 ('ros2', 'a')."""
    if not argv: return '', None
    i = 0
    if os.path.basename(argv[0]).startswith('python'):                  # python3 [-u -s …] x.py
        i = next((k for k in range(1, len(argv)) if not argv[k].startswith('-')), 0)
    name = os.path.basename(argv[i])
    name = name[:-3] if name.endswith('.py') else name
    if name == 'ros2' and len(argv) > i + 1 and argv[i + 1] == 'launch':
        lf = next((a for a in argv[i + 2:] if a.endswith('.launch.py')), '')
        return 'ros2', os.path.basename(lf)[:-len('.launch.py')] if lf else ''
    return name, None


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def read_json(p):
    try:
        with open(p, encoding='utf-8') as f: return json.load(f)
    except (OSError, ValueError):
        return None


def write_json(p, d):
    fd, tmp = tempfile.mkstemp(prefix='.tmp_', dir=os.path.dirname(p))
    with os.fdopen(fd, 'w', encoding='utf-8') as f: json.dump(d, f, ensure_ascii=False, indent=1)
    os.chmod(tmp, 0o644)
    os.replace(tmp, p)


def csv_rows(p):
    with open(p, encoding='utf-8-sig') as f:
        return list(csv.DictReader(l for l in f if not l.lstrip().startswith('#')))


def latest_result(out_dir, since=0.0):
    """<out_dir>/latest.json → 그 실행의 result.json (+ '_mtime'). since 보다 오래된 것(이번 작업이 쓴 게 아님)이면 None."""
    lp = os.path.join(out_dir, 'latest.json')
    try:
        mt = os.path.getmtime(lp)
    except OSError:
        return None
    lt = read_json(lp)
    if mt < since or not lt or not lt.get('result_file'): return None
    r = read_json(lt['result_file'])
    if r is not None: r['_mtime'] = mt
    return r


def group_alive(pgid):
    for pid in os.listdir('/proc'):
        if pid.isdigit():
            try:
                if os.getpgid(int(pid)) == pgid: return True
            except (ProcessLookupError, PermissionError):
                pass
    return False


def stop_group(pgid, log):
    """프로세스 그룹 pgid 에 SIGINT, 안 끝나면 STOP_ESCALATE 대로 올린다 (별도 스레드에서 부른다)."""
    t0 = time.monotonic()
    log.append('[robot] 정지: 프로세스 그룹 %d 에 SIGINT (토출 OFF → 동작 취소)' % pgid)
    try:
        os.killpg(pgid, signal.SIGINT)
    except (ProcessLookupError, PermissionError) as e:
        log.append('[robot] 정지: 신호를 못 보냈다 (%s)' % e)
        return
    for after, sig in STOP_ESCALATE:
        while time.monotonic() - t0 < after:
            if not group_alive(pgid): return
            time.sleep(0.5)
        log.append('[robot] 정지: %d초 안에 안 끝났다 → %s' % (after, signal.Signals(sig).name))
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            return


def group_has(pgid, needle):
    """그 프로세스 그룹에 명령줄에 needle(승인 폴더)이 든 프로세스가 있나 — job.json 의 pgid 가 재부팅·번호 재사용으로 남의 것이 됐는지 가린다."""
    for pid in os.listdir('/proc'):
        if not pid.isdigit(): continue
        try:
            if os.getpgid(int(pid)) != pgid: continue
            with open('/proc/%s/cmdline' % pid, 'rb') as f:
                if needle.encode() in f.read(): return True
        except (OSError, ProcessLookupError):
            pass
    return False


def compare(src, cor):
    """원본·보정 CSV 를 행마다 비교 — KEEP 열이 같아야 하고 (라벨 구조 그대로), 경로점 이동량을 잰다."""
    a, b = csv_rows(src), csv_rows(cor)
    if not a or not b: raise ValueError('CSV 가 비었다')
    if list(a[0]) != list(b[0]): raise ValueError('열이 원본과 다르다: %s / %s' % (list(a[0]), list(b[0])))
    if len(a) != len(b): raise ValueError('행 수가 원본과 다르다 (%d / %d)' % (len(a), len(b)))
    moves = []
    try:
        for i, (x, y) in enumerate(zip(a, b)):
            for k in KEEP:
                same = (x[k] or '').strip() == (y[k] or '').strip()
                if not same and k == 'speed_mm_s':
                    try: same = float(x[k]) == float(y[k])
                    except (TypeError, ValueError): pass
                if not same: raise ValueError('%d 행(seq %s)의 %s 가 원본과 다르다 (%s → %s) — 라벨 구조가 바뀐 보정' % (i + 1, x['seq'], k, x[k], y[k]))
            p, q = [float(x[c]) for c in 'xyz'], [float(y[c]) for c in 'xyz']
            n = [float(y[c]) for c in ('nx', 'ny', 'nz')]
            if not all(map(math.isfinite, p + q + n)): raise ValueError('%d 행(seq %s)에 숫자가 아닌 좌표·법선' % (i + 1, x['seq']))
            moves.append(math.dist(p, q))
    except (TypeError, KeyError, AttributeError) as e:
        raise ValueError('CSV 행을 읽지 못했다 (%s)' % e)
    labels = sorted({int(r['label']) for r in a})
    return dict(rows=len(a), labels=labels, move_max_mm=round(max(moves), 4), move_mean_mm=round(sum(moves) / len(moves), 4))


def set_tcp_z(text, value):
    """라벨 YAML 글의 tcp_z_mm 줄을 value 로 바꾼다 (주석은 뒤에 남김, 줄이 없으면 끝에 더함) → (새 글, 원래 값 글자)."""
    m = re.search(r'^tcp_z_mm:[ \t]*([^\s#]*)[ \t]*(#.*)?$', text, re.M)
    val = ('%g' % value) if isinstance(value, float) else str(value)
    note = '# 보정 경로(aiglass): 모든 라벨 %s mm 로 통일' % val
    if not m:
        return text.rstrip('\n') + '\n\ntcp_z_mm: %s  %s (원래 줄 없음 = URDF 값)\n' % (val, note), None
    orig = m.group(1) or 'null'
    rep = 'tcp_z_mm: %s  %s, 원래 %s%s' % (val, note, orig, ('  ' + m.group(2)) if m.group(2) else '')
    return text[:m.start()] + rep + text[m.end():], orig


def drop_zones(text):
    """라벨 YAML 글에서 tcp_z_zones 목록만 비운다 (주석·다른 값은 그대로) → (새 글, 뺀 구간 줄들)."""
    m = re.search(r'^tcp_z_zones:[ \t]*\n((?:[ \t]+-.*(?:\n|$))+)', text, re.M)
    if not m: return text, []
    gone = [l.strip() for l in m.group(1).splitlines() if l.strip()]
    rep = 'tcp_z_zones: []  # 보정 경로(aiglass): 스캔 보정이 높이를 이미 반영 — 손 보정 구간 뺌, 원래 %s\n' % ' '.join(gone)
    return text[:m.start()] + rep + text[m.end():], gone


class Robot:
    MAX_PART = 9                   # part 번호 범위 1..9 (bond_runner 와 같은 한 자리)

    def __init__(self, ws, ros_setup='/opt/ros/humble/setup.bash', root=None):
        self.ws = os.path.abspath(os.path.expanduser(ws))
        self.pkg = os.path.join(self.ws, 'src', 'frcobot_ros2', 'fairino5_v6_moveit2_config')
        self.setup = os.path.join(self.ws, 'install', 'setup.bash')
        self.ros_setup = ros_setup
        legacy = os.path.join(self.pkg, 'path_div', 'corrected')   # 2026-11-01 전 승인 (그 자리에서 계속 쓴다)
        self.root = os.path.abspath(os.path.expanduser(root)) if root else legacy   # 새 승인·검증·실행 기록
        self.roots = [self.root] + ([legacy] if os.path.realpath(legacy) != os.path.realpath(self.root) else [])
        self.ok = os.path.isfile(self.setup) and os.path.isdir(self.pkg)

    # ------------------------------------------------------------ 경로·라벨
    def part_csv(self, part=1):
        """preview_execute.launch.py 의 part:=N 기본 CSV (그 파일의 part_selections 에서 읽는다 — 경로 세트가 바뀌어도 따라감)."""
        try:
            txt = open(os.path.join(self.pkg, 'launch', 'preview_execute.launch.py'), encoding='utf-8').read()
            m = re.search(r'\{PATH_DIV\}/([\w.\-]+)/path\{part\}\.csv', txt)
            folder = m.group(1) if m else 'bonding_path1029'
        except OSError:
            folder = 'bonding_path1029'
        return os.path.join(self.pkg, 'path_div', folder, 'path%d.csv' % part)

    def label_dir(self, part=1):
        return os.path.join(self.pkg, 'path_div', 'part%d_path' % part)

    def label_yaml_dir(self, part=1, label_set='default'):
        """승인 사본을 만들 label YAML 폴더 — 'default': partN_path/yaml_file (기본), 'user': partN_path/yaml_file_user («내 설정»)."""
        if label_set not in ('default', 'user'): raise ValueError('label_set 은 default 또는 user')
        return os.path.join(self.label_dir(part), 'yaml_file' if label_set == 'default' else USER_LABELS)

    def user_label_parts(self):
        """«내 설정» label 묶음(partN_path/yaml_file_user/label_*.yaml)이 있는 part 번호들."""
        out = []
        for n in self.parts():
            d = self.label_yaml_dir(n, 'user')
            if os.path.isdir(d) and any(re.fullmatch(r'label_\d+\.yaml', f) for f in os.listdir(d)): out.append(n)
        return out

    def urdf_tcp_z_mm(self):
        """도구 URDF 의 노즐 TCP 높이 (mm, nozzle_mount_to_tcp 의 origin z — path_trajectory.tool_tcp_z_mm 과 같은 값), 못 읽으면 None."""
        try:
            txt = open(os.path.join(self.pkg, 'urdf', 'fr5_dispenser_tool.urdf'), encoding='utf-8').read()
            m = re.search(r'<joint\s+name="nozzle_mount_to_tcp".*?<origin\s+xyz="([^"]+)"', txt, re.S)
            return round(float(m.group(1).split()[2]) * 1000.0, 4) if m else None
        except (OSError, ValueError, IndexError):
            return None

    def tcp_range(self):
        """대시보드 TCP 입력: 기본값 · URDF 값 · 받는 범위 (URDF ± TCP_Z_SHIFT_MAX_MM)."""
        u = self.urdf_tcp_z_mm()
        return dict(default=TCP_Z_MM, urdf=u, min=None if u is None else round(u - TCP_Z_SHIFT_MAX_MM, 4),
                    max=None if u is None else round(u + TCP_Z_SHIFT_MAX_MM, 4))

    def check_tcp(self, v):
        """승인할 TCP 높이(mm) 검사 → float. 숫자가 아니거나 URDF 에서 ±3 mm 넘게 다르면 ValueError."""
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError('TCP 높이가 숫자가 아니다: %r' % (v,))
        if not math.isfinite(v) or v <= 0: raise ValueError('TCP 높이가 이상하다: %r mm' % v)
        r = self.tcp_range()
        if r['urdf'] is not None and not r['min'] <= v <= r['max']:
            raise ValueError('TCP %g mm 는 URDF %g mm ± %g mm 밖 (%g ~ %g) — 검증이 거절한다' % (v, r['urdf'], TCP_Z_SHIFT_MAX_MM, r['min'], r['max']))
        return round(v, 4)

    def parts(self):
        """경로 세트에 pathN.csv 와 partN_path/yaml_file 이 둘 다 있는 part 번호들."""
        return [n for n in range(1, self.MAX_PART + 1)
                if os.path.isfile(self.part_csv(n)) and os.path.isdir(os.path.join(self.label_dir(n), 'yaml_file'))]

    def part_keys(self):
        """{part: (기본 CSV 실경로, 크기, sha256)} — part_of 비교용 (여러 파일을 볼 때 한 번만 잰다)."""
        out = {}
        for n in self.parts():
            p = os.path.realpath(self.part_csv(n))
            out[n] = (p, os.path.getsize(p), sha256(p))
        return out

    def part_of(self, path, keys=None):
        """보정 입력 CSV → 로봇 part 번호, 아니면 None. 그 part 의 기본 CSV 자체이거나, 다른 폴더라도 내용(sha256)이 꼭 같은 파일이면 그 part
        (내용이 같은 part 가 둘 이상이면 None — 정하지 않는다)."""
        keys = self.part_keys() if keys is None else keys
        rp = os.path.realpath(path or '')
        for n, (p, _, _) in keys.items():
            if rp == p: return n
        try:
            size = os.path.getsize(rp)
        except OSError:
            return None
        same = [n for n, (_, sz, h) in keys.items() if sz == size and sha256(rp) == h]
        return same[0] if len(same) == 1 else None

    def zones_in_use(self, labels, part=1, label_set='default'):
        """{label: tcp_z_zones 목록} — 손으로 넣은 높이 보정 구간이 있는 라벨 (승인 경고용, YAML 을 읽어서)."""
        import yaml
        out = {}
        for k in labels:
            try:
                z = (yaml.safe_load(open(os.path.join(self.label_yaml_dir(part, label_set), 'label_%d.yaml' % k), encoding='utf-8')) or {}).get('tcp_z_zones')
            except (OSError, yaml.YAMLError):
                continue
            if z: out[k] = z
        return out

    def check_approvable(self, viewer, result_dir, part=None):
        """이 보정 결과를 승인할 수 있나 → (비교 통계 dict — part 포함, None) 또는 (None, 이유).
        part 를 안 주면 보정 결과의 원본 CSV 로 정한다 (part_of); 주면 그 part 의 경로로 만든 보정이어야 한다."""
        if not self.ok: return None, '로봇 작업 공간이 없다 (%s)' % self.ws
        if viewer.get('failed'): return None, '정합 실패 결과'
        rc = viewer.get('robot_check') or {}
        if not rc.get('ok'): return None, '로봇 로더 검사를 통과하지 못한 결과'
        cor = os.path.join(result_dir, (viewer.get('files') or {}).get('csv') or '')
        if not os.path.isfile(cor): return None, '보정 CSV 가 없다'
        inp = viewer.get('inputs') or {}
        given = os.path.realpath(inp.get('path') or '')
        found = self.part_of(given)
        if part is None: part = found
        if part is not None and found is not None and found != part:
            return None, 'path%d 보정이 아니다 — path%d 경로로 만든 보정이다' % (part, found)
        if part is None or found != part:
            m = re.fullmatch(r'path(\d)\.csv', os.path.basename(given))
            if m and int(m.group(1)) in self.parts():          # 이름은 pathN.csv 인데 로봇이 쓰는 것과 내용이 다름 (예: bonding_path1026/path1.csv)
                return None, '%s 는 로봇이 쓰는 %s 와 내용이 다르다 — 그 파일로 다시 보정해야 승인할 수 있다' % (
                    os.path.relpath(given, os.path.join(self.pkg, 'path_div')) if given.startswith(self.pkg) else given,
                    os.path.relpath(self.part_csv(int(m.group(1))), os.path.join(self.pkg, 'path_div')))
            return None, ('path%d 보정이 아니다 — ' % part if part else '로봇 경로로 만든 보정이 아니다 — ') + \
                '로봇 작업 공간의 %s/path{%s}.csv (또는 내용이 같은 파일) 로 보정해야 승인할 수 있다' % (
                    os.path.relpath(os.path.dirname(self.part_csv(1)), self.ws), ','.join(map(str, self.parts())))
        src = os.path.realpath(self.part_csv(part))         # 기준은 로봇이 쓰는 그 part 의 CSV (내용이 같은 다른 폴더 파일로 보정했어도)
        if not inp.get('path_sha256'): return None, '원본 해시가 없는 예전 보정 결과 — 다시 보정할 것'
        if sha256(src) != inp['path_sha256']: return None, '원본 path%d 이 보정 뒤에 바뀌었다 — 다시 촬영·보정할 것' % part
        try:
            st = compare(src, cor)
        except (OSError, ValueError) as e:
            return None, str(e)
        lab = st['labels']                                  # 번호가 이어지지 않아도 된다 (CSV 에서 뺀 라벨 — 2026-10-29 path1 의 3·9·15)
        missing = [k for k in lab if not os.path.isfile(os.path.join(self.label_dir(part), 'yaml_file', 'label_%d.yaml' % k))]
        if missing: return None, 'part%d_path 에 label YAML 이 없다: %s' % (part, missing)
        if st['move_max_mm'] > HARD_MAX_MM:
            return None, '보정량이 너무 크다 (최대 %.2f mm > %.1f mm) — 스캔·정합을 확인할 것' % (st['move_max_mm'], HARD_MAX_MM)
        st.update(part=part, source=src, input=given, corrected=cor, sha256=sha256(cor), warn=st['move_max_mm'] > WARN_MAX_MM,
                  zones=self.zones_in_use(lab, part))
        return st, None

    # ------------------------------------------------------------ 승인
    def approve(self, viewer, result_dir, part=None, zones='drop', tcp_z_mm=TCP_Z_MM, label_set='default'):
        """part 를 안 주면 보정 결과의 원본 CSV 로 정한다 (check_approvable). zones='drop': 손 높이 보정 구간을 뺀다 (기본).
        tcp_z_mm: 승인 사본의 모든 라벨을 이 TCP 높이로 통일 (None 이면 라벨 값 그대로).
        label_set='user': «내 설정» partN_path/yaml_file_user 를 복사하고 label 별 TCP·구간 TCP·속도를 그대로 쓴다 (zones='keep', tcp_z_mm=None 으로 고정)."""
        if label_set not in ('default', 'user'): raise ValueError('label_set 은 default 또는 user')
        if label_set == 'user': zones, tcp_z_mm = 'keep', None
        if zones not in ('keep', 'drop'): raise ValueError('zones 는 keep 또는 drop')
        if tcp_z_mm is not None: tcp_z_mm = self.check_tcp(tcp_z_mm)
        st, why = self.check_approvable(viewer, result_dir, part)
        if why: raise ValueError(why)
        part = st['part']
        src_dir = self.label_yaml_dir(part, label_set)
        if label_set == 'user':
            missing = [k for k in st['labels'] if not os.path.isfile(os.path.join(src_dir, 'label_%d.yaml' % k))]
            if not os.path.isdir(src_dir) or missing:
                raise ValueError('part%d_path/%s 에 «내 설정» label YAML 이 없다: %s' % (part, USER_LABELS, missing or '폴더 없음'))
        aid = time.strftime('%Y%m%d_%H%M%S')
        d = os.path.join(self.root, 'path%d' % part, aid)
        if os.path.exists(d): raise ValueError('같은 초에 승인한 것이 있다 — 1초 뒤 다시')
        os.makedirs(d)
        dst = os.path.join(d, 'path%d.csv' % part)
        shutil.copyfile(st['corrected'], dst)
        os.chmod(dst, 0o444)                                # 실행기가 해시로 잠근다 — 바뀌면 시작이 거절된다
        if sha256(dst) != st['sha256'] or compare(st['source'], dst)['rows'] != st['rows']:
            raise ValueError('복사한 승인본이 검사한 보정 CSV 와 다르다')
        # 라벨 YAML 은 늘 승인 폴더로 복사해 쓴다 — 승인 뒤 partN_path 를 고쳐도 이 승인은 그대로이고, 라벨 번호가 이어지지 않아 id_real:=all 로
        # 검증할 때 미리보기가 쓰는 qun_path/ 도 이 폴더에만 생긴다. zones='drop' 이면 사본에서 높이 보정 구간만 비운다 (속도·건너뛰기·tcp_z_mm 그대로)
        import yaml
        dropped, tcp_orig = {}, {}
        labels_dir = os.path.join(d, 'labels')
        os.makedirs(os.path.join(labels_dir, 'yaml_file'))
        for fn in sorted(os.listdir(src_dir)):
            if not fn.endswith('.yaml'): continue
            txt = open(os.path.join(src_dir, fn), encoding='utf-8').read()
            if zones == 'drop':
                orig = (yaml.safe_load(txt) or {}).get('tcp_z_zones') or []
                txt, _ = drop_zones(txt)
                if (yaml.safe_load(txt) or {}).get('tcp_z_zones'): raise ValueError('%s 의 tcp_z_zones 를 비우지 못했다 (YAML 모양이 다름) — 손으로 확인할 것' % fn)
                if orig: dropped[fn] = orig
            if tcp_z_mm is not None:
                txt, tcp_orig[fn] = set_tcp_z(txt, float(tcp_z_mm))
                got = (yaml.safe_load(txt) or {}).get('tcp_z_mm')
                if got is None or abs(float(got) - float(tcp_z_mm)) > 1e-9:
                    raise ValueError('%s 의 tcp_z_mm 을 %g 으로 바꾸지 못했다 (YAML 모양이 다름) — 손으로 확인할 것' % (fn, tcp_z_mm))
            with open(os.path.join(labels_dir, 'yaml_file', fn), 'w', encoding='utf-8') as f: f.write(txt)
        sm = viewer.get('summary') or {}
        opt = viewer.get('options') or {}
        a = dict(id=aid, part=part, created=time.strftime('%Y-%m-%d %H:%M:%S'), dir=d, csv=dst, sha256=st['sha256'],
                 source=st['source'], source_sha256=sha256(st['source']), input=st['input'], result=viewer.get('name'), scan=(viewer.get('inputs') or {}).get('scan'),
                 mode=opt.get('local_mode') if opt.get('local') else 'rigid', rows=st['rows'], labels=st['labels'],
                 move_max_mm=st['move_max_mm'], move_mean_mm=st['move_mean_mm'], classes=sm.get('classes'), rigid_max_mm=sm.get('rigid_max_mm'),
                 h_min_mm=sm.get('h_min_mm'), h_max_mm=sm.get('h_max_mm'), fitness=viewer.get('fitness'),
                 zones=zones, label_path_dir=labels_dir, zones_dropped=dropped,
                 zones_kept=(self.zones_in_use(st['labels'], part, label_set) if label_set == 'user' else st['zones']) if zones == 'keep' else {},
                 tcp_z_mm=float(tcp_z_mm) if tcp_z_mm is not None else None, tcp_z_original=tcp_orig, label_set=label_set, label_src=src_dir)
        write_json(os.path.join(d, 'approval.json'), a)
        return a

    def approve_raw(self, part, label_set='default'):
        """정합 안 함 (2026-11-04 사용자 «정합 안함 모드 — 그냥 바로 csv 경로 실행»): 로봇이 쓰는 pathN.csv 와 partN_path 라벨 YAML 을
        그대로 승인 폴더에 복사한다 — 보정하지 않은 경로라 손 높이 보정 구간·label 별 TCP 도 YAML 그대로 (bond_runner 로 그 part 를 돌리는 것과 같은 경로·설정).
        검증·시작은 보정 승인과 같다 (mode='raw')."""
        src = self.part_csv(part)
        if not os.path.isfile(src): raise ValueError('path%d CSV 가 없다: %s' % (part, src))
        aid = time.strftime('%Y%m%d_%H%M%S')
        d = os.path.join(self.root, 'path%d' % part, aid)
        if os.path.exists(d): raise ValueError('같은 초에 승인한 것이 있다 — 1초 뒤 다시')
        st = compare(src, src)                              # 행·라벨 읽기 (이동 0)
        src_dir = self.label_yaml_dir(part, label_set)     # label_set='user': «내 설정» partN_path/yaml_file_user
        missing = [k for k in st['labels'] if not os.path.isfile(os.path.join(src_dir, 'label_%d.yaml' % k))]
        if missing: raise ValueError('part%d_path/%s 에 label YAML 이 없다: %s' % (part, os.path.basename(src_dir), missing))
        os.makedirs(d)
        dst = os.path.join(d, 'path%d.csv' % part)
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o444)                                # 실행기가 해시로 잠근다
        labels_dir = os.path.join(d, 'labels')
        shutil.copytree(src_dir, os.path.join(labels_dir, 'yaml_file'),
                        ignore=lambda _d, fs: [f for f in fs if not f.endswith('.yaml')])
        a = dict(id=aid, part=part, created=time.strftime('%Y-%m-%d %H:%M:%S'), dir=d, csv=dst, sha256=sha256(dst),
                 source=src, source_sha256=sha256(src), input=src, result=None, scan=None, mode='raw', rows=st['rows'], labels=st['labels'],
                 move_max_mm=0.0, move_mean_mm=0.0, classes=None, zones='keep', label_path_dir=labels_dir, zones_dropped={},
                 zones_kept=self.zones_in_use(st['labels'], part, label_set), tcp_z_mm=None, tcp_z_original={}, label_set=label_set, label_src=src_dir)
        if a['sha256'] != a['source_sha256']: raise ValueError('복사한 승인본이 원본 path%d 와 다르다' % part)
        write_json(os.path.join(d, 'approval.json'), a)
        return a

    def approval_dirs(self, part=None):
        """[(part, 승인 ID, 폴더)] 새것부터 — part 를 주면 그 part 만, 안 주면 모든 part."""
        out = []
        for root in self.roots:
            for n in [part] if part else range(1, self.MAX_PART + 1):
                base = os.path.join(root, 'path%d' % n)
                if os.path.isdir(base):
                    out += [(n, aid, os.path.join(base, aid)) for aid in os.listdir(base) if re.fullmatch(r'\d{8}_\d{6}', aid)]
        return sorted(out, key=lambda t: (t[1], t[0]), reverse=True)

    def approvals(self, part=None, n=5):
        """승인 상태 목록, 새것부터 — part 를 주면 그 part 의 n 개, 안 주면 part 마다 n 개씩."""
        out, per = [], {}
        for k, aid, d in self.approval_dirs(part):
            if per.get(k, 0) >= n: continue
            a = read_json(os.path.join(d, 'approval.json'))
            if a:
                per[k] = per.get(k, 0) + 1
                out.append(self.status(a))
        return out

    def approval(self, aid, part=None):
        """승인 ID → approval.json. part 를 안 주면 모든 part 에서 찾는다 (같은 ID 가 둘 이상이면 거절 — part 를 함께 줄 것)."""
        if not re.fullmatch(r'\d{8}_\d{6}', str(aid or '')): raise ValueError('승인 ID 가 이상하다: %r' % aid)
        if part not in (None, ''):
            try:
                part = int(part)
            except (TypeError, ValueError):
                raise ValueError('part 가 이상하다: %r' % part)
            if not 1 <= part <= self.MAX_PART: raise ValueError('part 가 이상하다: %r' % part)
        found = [a for a in (read_json(os.path.join(d, 'approval.json')) for _, x, d in self.approval_dirs(part or None) if x == aid) if a]
        if not found: raise ValueError('없는 승인: %s' % aid)
        if len(found) > 1: raise ValueError('같은 승인 ID %s 가 여러 part 에 있다 — part 를 함께 줄 것' % aid)
        return found[0]

    # ------------------------------------------------------------ 상태 (결과 파일에서)
    def bundle_of(self, a, ck):
        """실행 전 검사(ck)가 쓴 번들 — 이 승인 폴더 안이고, PLANNED 이고, 이 승인본 CSV(해시)로 계획한 것일 때만."""
        p = (ck or {}).get('preview_result') or ''
        rp = os.path.realpath(p)
        if not p or not rp.startswith(os.path.realpath(os.path.join(a['dir'], 'bundle')) + os.sep): return None
        b = read_json(rp)
        if not b or b.get('status') != 'PLANNED' or b.get('csv_sha256') != a['sha256'] or os.path.realpath(b.get('csv_file') or '') != os.path.realpath(a['csv']):
            return None
        if os.path.realpath(b.get('label_path_dir') or '') != os.path.realpath(a.get('label_path_dir') or self.label_dir(a['part'])): return None
        # 계획에 쓴 라벨 YAML·설정 파일이 그 뒤에 바뀌었으면 다시 검증해야 (실행기도 거절하지만 화면에서 먼저)
        for c in b.get('label_config_files') or []:
            if not c.get('file') or not os.path.isfile(c['file']) or (c.get('sha256') and sha256(c['file']) != c['sha256']): return None
        sf, ss = b.get('settings_file'), b.get('settings_file_sha256') or b.get('settings_sha256')
        if sf and ss and (not os.path.isfile(sf) or sha256(sf) != ss): return None
        return rp

    def status(self, a, since=0.0):
        """승인 a 의 검증·실행 상태 — preview/check/run 폴더의 latest.json → result.json. since: 그 뒤에 쓴 결과만 (작업 판정용)."""
        d = a['dir']
        pv, ck, rn = (latest_result(os.path.join(d, k), since) for k in ('preview', 'check', 'run'))
        bundle = self.bundle_of(a, ck) if ck and ck.get('status') == 'CHECKED' else None
        prog = (rn or {}).get('last_execution_progress') or {}
        s = dict(a, preview=pv and dict(status=pv.get('status'), detail=pv.get('detail')),
                 check=ck and dict(status=ck.get('status'), detail=ck.get('detail'), preview_result=ck.get('preview_result'), at=ck['_mtime']),
                 run=rn and dict(status=rn.get('status'), detail=rn.get('detail'), dispense=rn.get('dispense_output'), dispense_enabled=rn.get('dispense_enabled'), at=rn['_mtime'],
                                 error_mm=(rn.get('path_error_overall_mm') or {}).get('error'),
                                 progress={k: prog.get(k) for k in ('label', 'label_index', 'label_count', 'phase')} if prog else None),
                 bundle=bundle)
        s['csv_ok'] = os.path.isfile(a['csv']) and sha256(a['csv']) == a['sha256']
        src = self.part_csv(a['part'])
        s['source_ok'] = os.path.isfile(src) and sha256(src) == a['source_sha256']
        # 직전 실행이 끝난 상태가 아니면(UNKNOWN·프로세스가 죽어 중간 상태로 남음) 그 뒤에 다시 검증해야 시작할 수 있다
        s['run_unsettled'] = bool(rn and rn.get('status') not in TERMINAL and not (ck and ck['_mtime'] > rn['_mtime']))
        # 마지막 검증 시도가 이 검사보다 나중이면(다시 검증하다 실패·중단) 예전 검사로 시작하지 않는다
        last_v = (read_json(os.path.join(d, 'verify_last.json')) or {}).get('started', 0)
        s['verify_stale'] = bool(ck and (last_v > ck['_mtime'] + 1 or (pv and pv['_mtime'] > ck['_mtime'] + 1)))
        # 시작 가능: 승인본·원본 그대로 + 이 승인본으로 계획한 번들로 한 실행 전 검사 CHECKED
        s['startable'] = bool(s['csv_ok'] and s['source_ok'] and bundle and not s['run_unsettled'] and not s['verify_stale'])
        return s

    # ------------------------------------------------------------ 명령
    def env(self):
        """깨끗한 환경 — ~/.bashrc·lite6_ws·zivid_ws(setup.bash) 가 다른 작업 공간(~/unicon/install 등)을 끼워 넣지 않게 /opt/ros 와 이 작업 공간만 source 한다."""
        return {'HOME': os.path.expanduser('~'), 'USER': os.environ.get('USER') or os.path.basename(os.path.expanduser('~')),
                'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'ROS_DOMAIN_ID': '119', 'PYTHONUNBUFFERED': '1', 'PYTHONNOUSERSITE': '1'}

    def launch(self, args):
        sh = ('source "$1" >/dev/null 2>&1 && source "$2" >/dev/null 2>&1 || { echo "[robot] ROS 2 / 작업 공간을 못 읽었다: $1 $2"; exit 1; }; '
              'shift 2; exec ros2 launch --noninteractive fairino5_v6_moveit2_config "$@"')
        return ['bash', '--noprofile', '--norc', '-c', sh, 'robot', self.ros_setup, self.setup] + list(args)

    def verify_cmd(self, a):
        d, lab = a['dir'], a['labels']
        return self.launch(['preview_execute.launch.py', 'part:=%d' % a['part'], 'csv_file:=' + a['csv'],
                            'label_path_dir:=' + (a.get('label_path_dir') or self.label_dir(a['part'])),
                            # 승인본의 라벨 (기본은 원본 CSV 에서 읽는다). 번호가 이어지지 않으면(CSV 에서 뺀 라벨) 범위로 못 고르니 all = CSV 의 라벨 전부
                            'id_real:=' + ('%d-%d' % (lab[0], lab[-1]) if lab == list(range(lab[0], lab[-1] + 1)) else 'all'),
                            'output_dir:=' + os.path.join(d, 'preview'), 'reference_dir:=' + os.path.join(d, 'bundle'),
                            'execute_output_dir:=' + os.path.join(d, 'check'), 'check_only:=true', 'dispense_enabled:=false',
                            'wait_for_enter_at_path_start:=false', 'wait_for_enter_each_label:=false', 'service_timeout_sec:=300.0'])

    def run_cmd(self, a, s, dispense=True):
        """실제 실행 — dispense=False 면 로봇은 같은 경로를 돌고 디스펜서는 켜지 않는다 (대시보드 «디스펜서 사용» 끔)."""
        return self.launch(['execute_path.launch.py', 'preview_result:=' + s['bundle'], 'check_only:=false', 'dispense_enabled:=%s' % ('true' if dispense else 'false'),
                            'wait_for_enter_at_path_start:=false', 'wait_for_enter_each_label:=false',
                            'output_dir:=' + os.path.join(a['dir'], 'run'),
                            'init_set_file:=' + os.path.join(self.pkg, 'config', 'init_set.yaml')])

    def spawn(self, cmd, a, kind):
        """새 세션(프로세스 그룹)으로, 출력은 승인 폴더의 기록 파일로 (대시보드가 죽어도 실행은 영향 없음). stdin 비움 (/dev/tty 안 씀).
        → (proc, 기록 파일). job.json 에 그룹을 남겨 대시보드를 다시 띄워도 이어받는다."""
        log = os.path.join(a['dir'], '%s_%s.log' % (kind, time.strftime('%Y%m%d_%H%M%S')))
        with open(log, 'w', encoding='utf-8') as f:
            proc = subprocess.Popen(cmd, cwd=self.ws, env=self.env(), stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        now = time.time()
        disp = None if kind != 'run' else 'dispense_enabled:=false' not in cmd     # 실행: 디스펜서 사용 여부 (다시 띄운 대시보드가 이어받을 때 표시용)
        write_json(os.path.join(a['dir'], 'job.json'), dict(kind=kind, pgid=proc.pid, log=log, started=now, aid=a['id'], part=a['part'], dispense=disp))
        if kind == 'verify': write_json(os.path.join(a['dir'], 'verify_last.json'), dict(started=now, log=log))
        return proc, log

    def end_job(self, a, pgid):
        """작업이 끝나면 job.json 을 지운다 (남은 pgid 가 나중에 남의 프로세스 번호가 되지 않게)."""
        p = os.path.join(a['dir'], 'job.json')
        j = read_json(p)
        if j and j.get('pgid') == pgid:
            try: os.remove(p)
            except OSError: pass

    def live_jobs(self, part=None):
        """job.json 이 있고 그 프로세스 그룹이 아직 살아 있는 승인들 (대시보드 재시작 뒤 이어받기) — part 를 안 주면 모든 part, 새것부터."""
        out = []
        for _, aid, d in self.approval_dirs(part):
            j = read_json(os.path.join(d, 'job.json'))
            if j and j.get('pgid') and group_has(j['pgid'], d): out.append(j)
        return out

    # ------------------------------------------------------------ 로봇 쪽 상황 (/proc)
    def processes(self):
        """{'stack': [{pid, mode, ws}], 'busy': [로봇을 쓰는 실행·미리보기 등 {pid, pgid, what, ws}], 'runner': [bond_runner]}."""
        out = dict(stack=[], busy=[], runner=[])
        for pid in os.listdir('/proc'):
            if not pid.isdigit(): continue
            try:
                with open('/proc/%s/cmdline' % pid, 'rb') as f: argv = [x for x in f.read().decode('utf-8', 'replace').split('\0') if x]
                pgid = os.getpgid(int(pid))
            except (OSError, ProcessLookupError):
                continue
            name, launch = program(argv)
            if launch == 'demo_gripper':
                m = next((re.match(r'mode:=(\w+)$', x) for x in argv if x.startswith('mode:=')), None)
                out['stack'].append(dict(pid=int(pid), mode=m.group(1) if m else 'read_only', ws=self.proc_ws(pid)))
            elif launch in MOVER_LAUNCH or (launch is None and name in MOVERS):
                out['busy'].append(dict(pid=int(pid), pgid=pgid, what=(launch + '.launch.py') if launch else name, ws=self.proc_ws(pid)))
            elif launch is None and name == 'bond_runner':
                out['runner'].append(dict(pid=int(pid), ws=self.proc_ws(pid)))
        return out

    @staticmethod
    def proc_ws(pid):
        """그 프로세스가 쓰는 fairino5_v6_moveit2_config 의 작업 공간 (AMENT_PREFIX_PATH 에서 처음 것)."""
        try:
            with open('/proc/%s/environ' % pid, 'rb') as f: env = f.read().decode('utf-8', 'replace').split('\0')
        except OSError:
            return ''
        for kv in env:
            if kv.startswith('AMENT_PREFIX_PATH='):
                for p in kv.split('=', 1)[1].split(':'):
                    if p.endswith('/install/fairino5_v6_moveit2_config'): return os.path.dirname(os.path.dirname(p))
        return ''

    def preflight(self, pr=None, start=True):
        """검증(start=False)·시작 전에 막을 것 → 이유 목록 (비면 됨). pr = processes() 결과 (없으면 새로 읽음)."""
        pr, why = pr or self.processes(), []
        if not pr['stack']: why.append('로봇 드라이버(demo_gripper)가 떠 있지 않다')
        elif len(pr['stack']) > 1: why.append('로봇 드라이버가 %d 개 떠 있다' % len(pr['stack']))
        elif start and pr['stack'][0]['mode'] not in ('real', 'mock'):
            why.append('로봇 드라이버가 %s 모드다 — mode:=real 로 띄워야 움직인다' % pr['stack'][0]['mode'])
        if pr['busy']: why.append('다른 로봇 작업이 돌고 있다 (%s)' % ', '.join('%s pid %d' % (b['what'], b['pid']) for b in pr['busy']))
        if start and pr['runner']: why.append('bond_runner 가 떠 있다 — 그 터미널에서 q 로 끄고 시작할 것 (같이 실행하면 위험)')
        return why

    def drift(self, live_ws='~/aiglass_ws'):
        """이 작업 공간 설정이 live_ws(대시보드 --home-ws, 홈 복귀·토출 테스트를 돌리는 곳)와 다른 파일 (경고만) — init_set·실행/미리보기 설정·모든 part 라벨.
        같은 작업 공간이면 비교하지 않는다 (2026-11-04 통합 전에는 ~/unicon 과 비교했다)."""
        live = os.path.join(os.path.expanduser(live_ws), 'src', 'frcobot_ros2', 'fairino5_v6_moveit2_config')
        if os.path.realpath(live) == os.path.realpath(self.pkg): return []
        rels = ['config/init_set.yaml', 'config/path_execution.yaml', 'config/path_preview.yaml', 'config/case_obstacle.yaml']
        for n in self.parts():
            ld = os.path.join('path_div', 'part%d_path' % n, 'yaml_file')
            rels += [os.path.join(ld, f) for f in sorted(os.listdir(os.path.join(self.pkg, ld)))]
        out = []
        for r in rels:
            a, b = os.path.join(self.pkg, r), os.path.join(live, r)
            try:
                if os.path.isfile(b) and sha256(a) != sha256(b): out.append(r)
            except OSError:
                pass
        return out
