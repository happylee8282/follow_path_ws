#!/usr/bin/env python3
"""label 별 오프셋 규칙(pathN.yaml)을 기준 경로(base/pathN.csv)에 적용해 ../bonding_path1103/pathN.csv 를 만든다.

    python3 -s apply.py 1          # path1 만 (여러 개: 1 4 5, 전부: all)
    python3 -s apply.py all --fig  # 기준 경로와 비교 그림도 out/pathN.png 로

규칙은 늘 base 에 처음부터 적용한다 (몇 번 돌려도 결과가 같다). 값을 0 으로 되돌리면 base 그대로.
  side    위에서 볼 때 진행 방향 왼쪽(+) / 오른쪽(−) 으로 옆 이동 mm (경로 모양을 따라, 오목한 곳에서 생기는 고리는 잘라 냄)
  dx, dy  로봇 좌표 평행 이동 mm
  dz      높이만 mm
  zones   label 일부만: [{s: "10-20", side: 0.2, dx: 0, dy: 0, dz: 0, ramp: 3}] — s = base 의 도포 거리, 앞뒤 ramp mm 에서 서서히 (기본 3)
  dx_profile, dy_profile  [[x, 값], …] — base 점의 로봇 x 에 따라 매끄럽게(단조 3차, PCHIP) 바뀌는 평행 이동 mm (범위 밖은 끝값). 경로 모양을 유지하며 구간마다 다른 양을 줄 때
  ext_start, ext_end  시작·끝을 그 자리 진행 방향(끝 1 mm 평균, 높이 기울기 포함)으로 곧게 mm 늘림 (0.3 mm 간격, 법선은 끝점 것, 접근·이탈도 같이 옮김)
  reshape  {s: "74.3-end", xy: [[x, y], …], cad: AG_COVER_REAR} — base 의 s 구간을 로봇 x·y 점들을 지나는 매끈한 곡선으로 바꿈 (그림에 새로 그린 선).
           s 가 0 에서 시작하면 xy 첫 점이 새 시작, end 까지면 마지막 점이 새 끝, 아니면 그 s 의 base 점에 이어 붙음 ("0-0" = 앞에 덧붙임).
           새 점의 높이·법선은 CAD 부품 cad 의 맨 윗면에서 (path_generator/work/brep_*_jig1015, base 점과 0.005 mm 안으로 같음). 다른 규칙보다 먼저 적용
  trim_start, trim_end  시작·끝을 mm 잘라 냄 (zones·ext 를 적용한 뒤의 거리, 잘린 자리는 행 사이 보간). 접근·이탈은 새 시작·끝 법선 방향, 같은 거리로 다시 만듦.
           처음 잘 때는 label YAML 구간을 자동으로 못 맞춘다 (행 수가 달라짐) — 구간 s 는 따로 옮길 것
  normal_lean {nx: 0.3, length: 6, ramp: 4}  시작·끝 length mm 의 법선에 로봇 x 성분을 더해(ramp mm 에서 서서히) 노즐이 그쪽으로 기울게 함 — 위치는 안 바뀜.
           실행기가 법선을 151 행 평활·기울기 한계로 다듬으므로 실제 축은 그 뒤 값 (label YAML target_max_tilt_deg 와 함께 볼 것). trim 뒤, normal_max_tilt 앞에 적용
  drop     true 면 그 label 을 통째로 뺌 (다른 label 이 그 자리를 덮을 때)
  normal_max_tilt  도 — 그 label 의 법선을 수직(+z)에서 이 각도 안으로 (위에서 본 방향은 그대로, 위치는 안 바뀜). 맨 마지막에 적용.
           벽 법선이 수평보다 아래(> 90°)면 로봇 로더가 그 점을 뒤집어 노즐이 기우는 방향이 점마다 섞이고, 평활화가 반구를 벗어나거나
           «TCP 축–법선 편차» 한계(95°)를 넘는다 (2026-11-05 path1 label 5·7). 노즐 기울기는 원뿔 한계(10°)라 그대로, 기우는 방향만 통일된다.
  tcp_bake {tcp_z_mm: 5.7, tcp_z_zones: [{s_from_mm, s_to_mm, lift_mm}, …], ref_mm: 6.5}
           label YAML 의 TCP 높이(그 label 값 + 구간 lift, 앞뒤 3 mm 섞음 — 실행기 path_preview_data.load_path 와 같은 식)를 경로 위치로 옮김:
           점마다 실행기가 쓸 노즐 축(같은 로더로 구함) 방향으로 −(높이 − ref_mm) mm. s 는 이 출력 경로의 s_mm (label YAML 과 같은 뜻),
           접근·이탈은 label 값. 그러면 대시보드 기본 «TCP 통일 ref_mm» 으로 승인해도 그 label YAML 로 돌린 것과 같은 자리를 지난다
           (2026-11-05 path4 — «내 설정» 을 다른 파트처럼 경로에). 맨 마지막(법선 정리 뒤)에 적용.
side·dx·dy 로 옮길 때 z 는 그 점의 표면 기울기를 따라 맞춘다 (dz = −(nx·dx + ny·dy)/nz). 벽처럼 거의 선 면(nz < 0.5)은 z 를 그대로 둔다.
법선·행 구성(seq·label·type·속도·토출)은 그대로, s_mm 은 다시 잰다. 접근·이탈 점은 시작·끝이 옮긴 만큼 같이 옮긴다.

경로 길이가 바뀐 label 은 ../partN_path/yaml_file/label_K.yaml 의 speed_zones·tcp_z_zones s 를 같은 자리에 오게 다시 맞춘다
(지금 bonding_path1103 경로 → 새 경로, 행마다). 그 YAML 의 속도·TCP 값 자체는 건드리지 않는다.
이 폴더는 보정 대시보드가 쓰는 작업 공간(~/aiglass_ws)의 path_div 안에 있다 — 결과가 곧 대시보드 경로·승인 기준이다 (대시보드는 새로고침).
로봇 경로 실행(미리보기·실행)이 돌고 있으면 아무것도 쓰지 않고 멈춘다."""
import argparse, csv, io, os, re, shutil, subprocess, sys
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PD = os.path.dirname(HERE)                                   # path_div
OUT_DIR = os.path.join(PD, 'bonding_path1103')
STROKE = ('start', 'path', 'end')
KEYS = ('side', 'dx', 'dy', 'dz')


def read_csv(p):
    lines = open(p, encoding='utf-8').read().splitlines(keepends=True)
    return [l for l in lines if l.startswith('#')], list(csv.DictReader(io.StringIO(''.join(l for l in lines if not l.startswith('#')))))


def write_csv(p, head, rows):
    out = io.StringIO(); w = csv.DictWriter(out, fieldnames=list(rows[0].keys()), lineterminator='\n')
    w.writeheader(); w.writerows(rows)
    tmp = p + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f: f.write(''.join(head) + out.getvalue())
    os.replace(tmp, p)


def f5(v): return '%.5f' % v


def cumlen(P): return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def robot_running():
    ps = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout.splitlines()
    pat = re.compile(r'fairino5_v6_moveit2_config/execute_path\.py|ros2 launch .*(preview_execute|execute_path)\.launch')
    return [l for l in ps if pat.search(l)]


def _seg_x(p, q, r, s):
    d1, d2 = q - p, s - r
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-15: return None
    t = ((r[0] - p[0]) * d2[1] - (r[1] - p[1]) * d2[0]) / den
    u = ((r[0] - p[0]) * d1[1] - (r[1] - p[1]) * d1[0]) / den
    return p + t * d1 if 0 < t < 1 and 0 < u < 1 else None


def _untangle(C):
    """자기 교차 고리를 잘라 냄 (교차점 하나로 이음)."""
    C = list(C); changed = True
    while changed:
        changed = False
        for i in range(len(C) - 3):
            for j in range(len(C) - 2, i + 1, -1):
                x = _seg_x(C[i], C[i + 1], C[j], C[j + 1])
                if x is not None:
                    C = C[:i + 1] + [x] + C[j + 1:]; changed = True; break
            if changed: break
    return np.array(C)


def side_xy(P, s, side_of_s):
    """행 위치(xy)를 진행 방향 왼쪽으로 side(s) mm 옮긴 위치. 행마다 그 자리 법선 방향으로 옮기고(경로를 따라 미끄러지지 않게),
    오목한 곳에서 생기는 고리는 잘라 낸 곡선 위 가장 가까운 점으로 붙인다."""
    S = s[-1]
    n = max(200, int(S / 0.02))
    u = np.linspace(0, S, n)
    Pd = np.c_[np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])]
    T = np.gradient(Pd, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
    w = 5; Ts = np.array([T[max(0, i - w):i + w + 1].mean(0) for i in range(n)]); Ts /= np.linalg.norm(Ts, axis=1)[:, None]
    Ld = np.c_[-Ts[:, 1], Ts[:, 0]]
    C = _untangle(Pd + side_of_s(u)[:, None] * Ld)
    L = np.c_[np.interp(s, u, Ld[:, 0]), np.interp(s, u, Ld[:, 1])]; L /= np.linalg.norm(L, axis=1)[:, None]
    O = P[:, :2] + side_of_s(s)[:, None] * L                     # 행마다 그 자리에서 옆으로
    A, B = C[:-1], C[1:]; AB = B - A; ab2 = np.maximum((AB ** 2).sum(1), 1e-18)
    out = np.empty_like(O)
    for i, o in enumerate(O):                                    # 잘라 낸 곡선 위 가장 가까운 점
        tt = np.clip(((o - A) * AB).sum(1) / ab2, 0, 1); Q = A + tt[:, None] * AB
        out[i] = Q[np.argmin(((Q - o) ** 2).sum(1))]
    return out


def weight(s, spans, ramp):
    w = np.zeros_like(s)
    for a, b in spans:
        t = np.clip(1.0 - np.maximum.reduce([a - s, s - b, np.zeros_like(s)]) / ramp, 0, 1)
        w = np.maximum(w, t * t * (3 - 2 * t))
    return w


def apply_label(rows, k, rule):
    """label k 에 규칙 적용. 바뀐 게 있으면 설명 문자열."""
    idx = [i for i, r in enumerate(rows) if r['label'] == str(k) and r['type'] in STROKE]
    P = np.array([[float(rows[i][c]) for c in 'xyz'] for i in idx]); N = np.array([[float(rows[i][c]) for c in ('nx', 'ny', 'nz')] for i in idx])
    s = cumlen(P)
    amt = {q: np.full(len(s), float(rule.get(q, 0) or 0)) for q in KEYS}      # label 전체
    for z in rule.get('zones') or []:
        a, b = (float(v) for v in str(z['s']).split('-'))
        w = weight(s, [(a, b)], float(z.get('ramp', 3)))
        for q in KEYS: amt[q] = amt[q] + w * float(z.get(q, 0) or 0)
    for q, key in (('dx', 'dx_profile'), ('dy', 'dy_profile')):
        if rule.get(key):
            from scipy.interpolate import PchipInterpolator
            pr = np.array(sorted(rule[key]), float)
            f = PchipInterpolator(pr[:, 0], pr[:, 1], extrapolate=False)
            v = f(np.clip(P[:, 0], pr[0, 0], pr[-1, 0]))
            amt[q] = amt[q] + v
    if not any(np.any(amt[q] != 0) for q in KEYS): return None
    Q = P.copy()
    if np.any(amt['side'] != 0):
        Q[:, :2] = side_xy(P, s, lambda u: np.interp(u, s, amt['side']))
    Q[:, 0] += amt['dx']; Q[:, 1] += amt['dy']
    d = Q[:, :2] - P[:, :2]
    follow = N[:, 2] >= 0.5
    Q[:, 2] += np.where(follow, -(N[:, 0] * d[:, 0] + N[:, 1] * d[:, 1]) / np.where(follow, N[:, 2], 1.0), 0.0) + amt['dz']
    for i, q in zip(idx, Q):
        rows[i]['x'], rows[i]['y'], rows[i]['z'] = f5(q[0]), f5(q[1]), f5(q[2])
    for typ, j in (('approach', 0), ('retract', -1)):        # 접근·이탈은 시작·끝과 같이
        dv = Q[j] - P[j]
        for r in rows:
            if r['label'] == str(k) and r['type'] == typ:
                for c, v in zip('xyz', dv): r[c] = f5(float(r[c]) + v)
    s2 = cumlen(Q)
    for i, v in zip(idx, s2): rows[i]['s_mm'] = '%.4f' % v
    mv = np.linalg.norm(Q - P, axis=1)
    parts = ['%s %+g' % (q, rule[q]) for q in KEYS if rule.get(q)] + [k_ for k_ in ('dx_profile', 'dy_profile') if rule.get(k_)] + ['zones %d' % len(rule.get('zones') or [])] * bool(rule.get('zones'))
    return 'label %s: %s → 이동 %.3f~%.3f mm, 길이 %.2f → %.2f mm' % (k, ', '.join(parts), mv.min(), mv.max(), s[-1], s2[-1])


def extend_label(rows, k, ext_start=0.0, ext_end=0.0, step=0.3):
    """label k 의 시작·끝을 곧게 늘린다 (행이 늘어남). → (늘린 앞 행 수, 뒤 행 수, 설명)."""
    k = str(k)
    lk = [i for i, r in enumerate(rows) if r['label'] == k]
    st = [i for i in lk if rows[i]['type'] in STROKE]
    P = np.array([[float(rows[i][c]) for c in 'xyz'] for i in st]); s = cumlen(P)
    tmpl = {rows[i]['type']: dict(rows[i]) for i in lk}
    def mk(typ, p, src):
        r = dict(src); r['type'] = typ; r['x'], r['y'], r['z'] = f5(p[0]), f5(p[1]), f5(p[2]); return r
    head_rows, tail_rows = [], []
    if ext_start > 0:
        j = int(np.searchsorted(s, min(1.0, s[-1] / 2))); tb = P[0] - P[j]; tb /= np.linalg.norm(tb)
        ds = list(np.arange(ext_start, 1e-9, -step))
        head_rows = [mk('start' if n == 0 else 'path', P[0] + d * tb, tmpl['path'] if n else tmpl['start']) for n, d in enumerate(ds)]
    if ext_end > 0:
        j = int(np.searchsorted(s, max(s[-1] - 1.0, s[-1] / 2))); te = P[-1] - P[j]; te /= np.linalg.norm(te)
        ds = list(np.arange(step, ext_end + 1e-9, step))
        if abs(ds[-1] - ext_end) > 1e-6: ds.append(ext_end)
        tail_rows = [mk('end' if n == len(ds) - 1 else 'path', P[-1] + d * te, tmpl['end'] if n == len(ds) - 1 else tmpl['path']) for n, d in enumerate(ds)]
    out = []
    for i, r in enumerate(rows):
        if r['label'] != k: out.append(r); continue
        if r['type'] == 'approach':
            if head_rows:
                dv = np.array([float(head_rows[0][c]) - float(rows[st[0]][c]) for c in 'xyz'])
                r = dict(r); r['x'], r['y'], r['z'] = (f5(float(r[c]) + v) for c, v in zip('xyz', dv))
            out.append(r); out += head_rows; continue
        if r['type'] == 'start' and head_rows: r = dict(r); r['type'] = 'path'; r['speed_mm_s'] = tmpl['path']['speed_mm_s']
        if r['type'] == 'end' and tail_rows: r = dict(r); r['type'] = 'path'
        if r['type'] == 'retract':
            out += tail_rows
            if tail_rows:
                dv = np.array([float(tail_rows[-1][c]) - float(rows[st[-1]][c]) for c in 'xyz'])
                r = dict(r); r['x'], r['y'], r['z'] = (f5(float(r[c]) + v) for c, v in zip('xyz', dv))
        out.append(r)
    rows[:] = out
    idx = [i for i, r in enumerate(rows) if r['label'] == k and r['type'] in STROKE]
    s2 = cumlen(np.array([[float(rows[i][c]) for c in 'xyz'] for i in idx]))
    for i, v in zip(idx, s2): rows[i]['s_mm'] = '%.4f' % v
    return len(head_rows), len(tail_rows), 'label %s: 앞 %g · 뒤 %g mm 늘림 (행 +%d) → 길이 %.2f mm' % (k, ext_start, ext_end, len(head_rows) + len(tail_rows), s2[-1])


CAD = os.path.expanduser('~/aiglass_ws/src/AIglass/path_generator/work/brep_%s_jig1015.%s')   # 경로를 만든 CAD 메시 (path_generator)


def cad_surface(head, part):
    """CAD 메시에서 부품 part 의 삼각형을 로봇 좌표로 (CSV 머리글의 R·t: 로봇 = R·CAD + t). → (V, VN, T)."""
    import json
    d = np.load(CAD % ('mesh', 'npz')); meta = json.load(open(CAD % ('meta', 'json'), encoding='utf-8'))
    h = ''.join(head); R = np.array(json.loads(re.search(r'R=(\[\[.*?\]\])', h).group(1)), float)
    t = np.array([float(v) for v in re.search(r't=\(([^)]*)\)', h).group(1).split(',')])
    fp = np.array([meta[str(int(f))]['part'] for f in d['VF'][d['TRI'][:, 0]]])
    if not (fp == part).any(): raise SystemExit('CAD 에 부품 %s 가 없다' % part)
    return d['VP'] @ R.T + t, d['VN'] @ R.T, d['TRI'][fp == part]


def cad_at(xy, V, VN, T):
    """xy 점마다 위에서 내려 본 CAD 맨 윗면의 z 와 법선 (꼭짓점 법선 보간, 위쪽). base 경로 점은 이 값과 0.005 mm 안으로 같다."""
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    lo = np.minimum(np.minimum(A, B), C)[:, :2]; hi = np.maximum(np.maximum(A, B), C)[:, :2]
    Z, Nn = [], []
    for p in xy:
        best = (-np.inf, None)
        for i in np.nonzero((lo[:, 0] <= p[0]) & (hi[:, 0] >= p[0]) & (lo[:, 1] <= p[1]) & (hi[:, 1] >= p[1]))[0]:
            a, b, c = A[i], B[i], C[i]
            M = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
            if abs(np.linalg.det(M)) < 1e-14: continue
            l1, l2 = np.linalg.solve(M, p[:2] - a[:2])
            if l1 < -1e-9 or l2 < -1e-9 or l1 + l2 > 1 + 1e-9: continue
            z = a[2] + l1 * (b[2] - a[2]) + l2 * (c[2] - a[2])
            if z > best[0]:
                n = (1 - l1 - l2) * VN[T[i, 0]] + l1 * VN[T[i, 1]] + l2 * VN[T[i, 2]]; n /= np.linalg.norm(n)
                best = (z, n if n[2] >= 0 else -n)
        if best[1] is None: raise SystemExit('reshape 점 (%.2f, %.2f) 이 CAD 부품 밖' % (p[0], p[1]))
        Z.append(best[0]); Nn.append(best[1])
    return np.array(Z), np.array(Nn)


def reshape_label(rows, k, spec, head):
    """label k 의 base s 구간 [a, b] 를 xy 점들을 지나는 곡선으로 바꾼다 (행 수가 바뀜). → 설명."""
    from scipy.interpolate import PchipInterpolator
    k = str(k)
    lk = [i for i, r in enumerate(rows) if r['label'] == k]
    st = [i for i in lk if rows[i]['type'] in STROKE]
    P = np.array([[float(rows[i][c]) for c in 'xyz'] for i in st]); s = cumlen(P)
    a, b = str(spec['s']).split('-')
    a = float(a); b = s[-1] if b.strip() == 'end' else float(b)
    xy = [list(map(float, q)) for q in spec['xy']]
    anchor = lambda v: [float(np.interp(v, s, P[:, 0])), float(np.interp(v, s, P[:, 1]))]
    C = np.array(([anchor(a)] if a > 1e-6 else []) + xy + ([anchor(b)] if b < s[-1] - 1e-6 else []))
    u = cumlen(C); step = float(np.median(np.diff(s)))
    uu = np.linspace(0, u[-1], max(2, int(round(u[-1] / step)) + 1))
    Q = np.c_[PchipInterpolator(u, C[:, 0])(uu), PchipInterpolator(u, C[:, 1])(uu)]
    if a > 1e-6: Q = Q[1:]                                       # 이어 붙는 점은 base 쪽 것
    if b < s[-1] - 1e-6: Q = Q[:-1]
    z, Nn = cad_at(Q, *cad_surface(head, spec['cad']))
    tmpl = {rows[i]['type']: dict(rows[i]) for i in lk}
    old = [rows[i] for i in st]
    new = [dict(tmpl['path'], x=f5(q[0]), y=f5(q[1]), z=f5(zz), nx=f5(n[0]), ny=f5(n[1]), nz=f5(n[2])) for q, zz, n in zip(Q, z, Nn)]
    stroke = [r for r, v in zip(old, s) if a > 1e-6 and v <= a + 1e-6] + new + [r for r, v in zip(old, s) if b < s[-1] - 1e-6 and v >= b - 1e-6]
    stroke = [dict(r) for r in stroke]
    for r in stroke[1:-1]: r['type'] = 'path'; r['speed_mm_s'] = tmpl['path']['speed_mm_s']; r['dispense'] = tmpl['path']['dispense']
    for r, typ in ((stroke[0], 'start'), (stroke[-1], 'end')):
        r['type'] = typ; r['speed_mm_s'] = tmpl[typ]['speed_mm_s']; r['dispense'] = tmpl[typ]['dispense']
    sp = np.array([[float(r[c]) for c in 'xyz'] for r in stroke]); s2 = cumlen(sp)
    for r, v in zip(stroke, s2): r['s_mm'] = '%.4f' % v
    out = []
    for i, r in enumerate(rows):
        if r['label'] != k: out.append(r); continue
        if r['type'] in STROKE:
            if i == st[0]: out += stroke
            continue
        r = dict(r); j = 0 if r['type'] == 'approach' else -1                # 접근·이탈은 base 처럼 새 시작·끝 법선 방향, 같은 거리
        ln = np.linalg.norm(np.array([float(r[c]) for c in 'xyz']) - P[j])
        nv = np.array([float(stroke[j][c]) for c in ('nx', 'ny', 'nz')])
        for c, v in zip('xyz', sp[j] + ln * nv): r[c] = f5(v)
        for c, v in zip(('nx', 'ny', 'nz'), nv): r[c] = f5(v)
        out.append(r)
    rows[:] = out
    return 'label %s: s %.2f~%.2f 를 새 곡선 (점 %d 개) 으로 → 길이 %.2f → %.2f mm' % (k, a, b, len(xy), s[-1], s2[-1])


def trim_label(rows, k, a, b):
    """label k 의 시작 a mm·끝 b mm 를 잘라 낸다. → 설명."""
    k = str(k)
    lk = [i for i, r in enumerate(rows) if r['label'] == k]
    st = [i for i in lk if rows[i]['type'] in STROKE]
    P = np.array([[float(rows[i][c]) for c in 'xyz'] for i in st]); N = np.array([[float(rows[i][c]) for c in ('nx', 'ny', 'nz')] for i in st]); s = cumlen(P)
    sa, sb = a, s[-1] - b
    if not 0 <= sa < sb: raise SystemExit('label %s: trim 이 경로 길이 %.2f mm 를 넘는다' % (k, s[-1]))
    at = lambda v: (np.array([np.interp(v, s, P[:, j]) for j in range(3)]), np.array([np.interp(v, s, N[:, j]) for j in range(3)]))
    def mk(src, v):
        p, n = at(v); n = n / np.linalg.norm(n); r = dict(src)
        r['x'], r['y'], r['z'] = f5(p[0]), f5(p[1]), f5(p[2]); r['nx'], r['ny'], r['nz'] = f5(n[0]), f5(n[1]), f5(n[2])
        return r
    first = mk(rows[st[0]], sa) if a > 0 else dict(rows[st[0]]); last = mk(rows[st[-1]], sb) if b > 0 else dict(rows[st[-1]])
    keep = [dict(rows[i]) for i, v in zip(st, s) if sa + 0.05 < v < sb - 0.05]
    stroke = [first] + keep + [last]
    sp = np.array([[float(r[c]) for c in 'xyz'] for r in stroke]); s2 = cumlen(sp)
    for r, v in zip(stroke, s2): r['s_mm'] = '%.4f' % v
    out = []
    for i, r in enumerate(rows):
        if r['label'] != k: out.append(r); continue
        if r['type'] in STROKE:
            if i == st[0]: out += stroke
            continue
        r = dict(r); j = 0 if r['type'] == 'approach' else -1
        ln = np.linalg.norm(np.array([float(r[c]) for c in 'xyz']) - P[j])
        nv = np.array([float(stroke[j][c]) for c in ('nx', 'ny', 'nz')])
        for c, v in zip('xyz', sp[j] + ln * nv): r[c] = f5(v)
        for c, v in zip(('nx', 'ny', 'nz'), nv): r[c] = f5(v)
        out.append(r)
    rows[:] = out
    return 'label %s: 앞 %g · 뒤 %g mm 잘라 냄 → 길이 %.2f → %.2f mm' % (k, a, b, s[-1], s2[-1])


def lean_normals(rows, k, spec):
    """label k 의 시작·끝 법선을 로봇 x 쪽으로 기울인다. → 설명."""
    c, L, ramp = float(spec['nx']), float(spec['length']), float(spec.get('ramp', 4))
    k = str(k); lk = [r for r in rows if r['label'] == k]; st = [r for r in lk if r['type'] in STROKE]
    s = cumlen(np.array([[float(r[q]) for q in 'xyz'] for r in st])); S = s[-1]
    def w(u):
        t = np.clip((L + ramp - u) / ramp, 0, 1); return t * t * (3 - 2 * t)
    def bump(r, wt):
        n = np.array([float(r[q]) for q in ('nx', 'ny', 'nz')]); n[0] += c * wt; n /= np.linalg.norm(n)
        for q, v in zip(('nx', 'ny', 'nz'), n): r[q] = f5(v)
    for r, v in zip(st, s): bump(r, max(w(v), w(S - v)))
    for r in lk:
        if r['type'] not in STROKE: bump(r, 1.0)
    return 'label %s: 시작·끝 %g mm 법선에 nx %+g (앞뒤 %g mm 서서히)' % (k, L, c, ramp)


def clamp_normals(rows, k, deg):
    """label k 의 법선을 수직(+z)에서 deg° 안으로 — 위에서 본 방향은 그대로. → 알림 한 줄."""
    a, n_ch, worst = np.radians(deg), 0, 0.0
    for r in rows:
        if r['label'] != str(k): continue
        n = np.array([float(r[c]) for c in ('nx', 'ny', 'nz')]); n /= np.linalg.norm(n)
        t = np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0)))
        if t <= deg + 1e-9: continue
        h = np.linalg.norm(n[:2])
        if h < 1e-9: raise SystemExit('label %s: 법선이 아래를 똑바로 본다 — 방향을 정할 수 없다' % k)
        n = np.array([n[0] / h * np.sin(a), n[1] / h * np.sin(a), np.cos(a)])
        for c, v in zip(('nx', 'ny', 'nz'), n): r[c] = f5(v)
        n_ch, worst = n_ch + 1, max(worst, t)
    return 'label %s: 법선 %d 점을 수직에서 %g° 안으로 (가장 기울었던 %.1f°)' % (k, n_ch, deg, worst) if n_ch else ''


def tcp_bake(head, rows, part, specs):
    """specs = {label: tcp_bake 규칙} — 실행기의 label TCP·구간 TCP 를 노즐 축 방향 위치 이동으로. → 알림 줄들."""
    import tempfile, warnings
    pkg = os.path.dirname(PD)
    sys.path.insert(0, os.path.join(pkg, 'scripts'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        import path_preview_data as ppd
        from path_preview_orientation import DEFAULTS
        from label_path_config import validate_config
    cfg = yaml.safe_load(open(os.path.join(pkg, 'config', 'path_preview.yaml'), encoding='utf-8'))['preview_path']['ros__parameters']
    if cfg['csv_coordinate_mode'] != 'base_link_absolute' or float(cfg.get('csv_to_base_yaw_deg', 0.0)) != 0.0:
        raise SystemExit('tcp_bake: 로봇 설정이 base_link_absolute · yaw 0 이 아니라 노즐 축을 CSV 좌표로 쓸 수 없다')
    st = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
    labs = sorted({int(r['label']) for r in rows})
    ls = {}
    for k in labs:                                                     # 실행기와 같은 label 별 기울기 한계 (축은 TCP 와 무관)
        f = os.path.join(PD, 'part%d_path' % part, 'yaml_file', 'label_%d.yaml' % k)
        if os.path.isfile(f):
            c = validate_config(yaml.safe_load(open(f, encoding='utf-8')), k, f)
            ls[k] = {q: c[q] for q in ('target_max_tilt_deg', 'max_tilt_deg', 'max_surface_normal_deviation_deg')}
    for i, r in enumerate(rows): r['seq'] = str(i)
    fd, tmp = tempfile.mkstemp(suffix='.csv', dir='/dev/shm' if os.path.isdir('/dev/shm') else None)
    os.close(fd)
    try:
        write_csv(tmp, head, rows)
        d = ppd.load_path(tmp, '', cfg['csv_x_axis'], cfg['csv_z_axis'], st, cfg['csv_coordinate_mode'], None, ls or None, 0.0)
    finally:
        os.remove(tmp)
    ax, up = np.asarray(d['tool_axes_base']), np.asarray(d['unoffset_positions']) * 1000.0
    P = np.array([[float(r[c]) for c in 'xyz'] for r in rows])
    if ax.shape != P.shape or np.abs(up - P).max() > 1e-3:
        raise SystemExit('tcp_bake: 로더가 돌려준 점이 CSV 행과 맞지 않는다 (%s vs %s)' % (ax.shape, P.shape))
    blend, notes = float(ppd.TCP_Z_BLEND_MM), []
    for k, spec in sorted(specs.items()):
        ref, base = float(spec.get('ref_mm', 6.5)), spec.get('tcp_z_mm')
        base = ref if base is None else float(base)
        zones = spec.get('tcp_z_zones') or []
        idx = [i for i, r in enumerate(rows) if r['label'] == str(k)]
        if not idx: raise SystemExit('path%d.yaml label %s: tcp_bake 할 행이 없다' % (part, k))
        dh = []
        for i in idx:
            h = base
            if rows[i]['s_mm'] not in ('', None):                       # 실행기와 같은 식 (path_preview_data.load_path)
                s_ = float(rows[i]['s_mm'])
                for z in zones:
                    a, b, v = float(z['s_from_mm']), float(z['s_to_mm']), base + float(z['lift_mm'])
                    if a <= s_ <= b: h = v
                    elif a - blend < s_ < a: h = base + (v - base) * (s_ - (a - blend)) / blend
                    elif b < s_ < b + blend: h = v + (base - v) * (s_ - b) / blend
            dh.append(h - ref)
            q = P[i] - (h - ref) * ax[i]
            rows[i]['x'], rows[i]['y'], rows[i]['z'] = f5(q[0]), f5(q[1]), f5(q[2])
        sidx = [i for i in idx if rows[i]['type'] in STROKE]
        old_len = float(rows[sidx[-1]]['s_mm'])
        s2 = cumlen(np.array([[float(rows[i][c]) for c in 'xyz'] for i in sidx]))
        for i, v in zip(sidx, s2): rows[i]['s_mm'] = '%.4f' % v
        notes.append('label %s: TCP %g%s → 경로 (노즐 축 방향 %+.2f~%+.2f mm 높이, 기준 %g), 길이 %.2f → %.2f mm'
                     % (k, base, ' + 구간 %d' % len(zones) if zones else '', min(dh), max(dh), ref, old_len, s2[-1]))
    return notes


def ext_counts(head):
    """머리글의 «# post_process ext» 줄 → {label: (앞 행 수, 뒤 행 수)}."""
    out = {}
    for l in head:
        if l.startswith('# post_process ext:'):
            for part in l.split(':', 1)[1].split(';'):
                f = part.split()
                if len(f) == 3: out[f[0]] = (int(f[1]), int(f[2]))
    return out


def matched_s(rows, k, nh, nt):
    s = stroke_s(rows, k)
    return s[nh:len(s) - nt] if nt else s[nh:], s[-1]


def stroke_s(rows, k):
    return np.array([float(r['s_mm']) for r in rows if r['label'] == str(k) and r['type'] in STROKE])


def remap_yaml(part, k, s_old, s_new, end_old=None, end_new=None):
    """label YAML 의 speed_zones·tcp_z_zones s 를 같은 자리에 오게 (행마다 s_old → s_new). 바뀐 구간 수."""
    f = os.path.join(PD, 'part%d_path' % part, 'yaml_file', 'label_%d.yaml' % k)
    end_old = s_old[-1] if end_old is None else end_old; end_new = s_new[-1] if end_new is None else end_new
    if not os.path.isfile(f) or len(s_old) != len(s_new) or (np.allclose(s_old, s_new, atol=5e-3) and abs(end_old - end_new) < 5e-3): return 0
    t = open(f, encoding='utf-8').read(); ch = []
    pat = re.compile(r'\{s_from_mm: ([\d.]+), s_to_mm: ([\d.]+), (speed_m_s|lift_mm): ([^}]+)\}')

    def sub(m):
        a, b = float(m.group(1)), float(m.group(2))
        na = round(float(np.interp(a, s_old, s_new)), 2)
        na = 0.0 if a <= 0.05 else round(a + (s_new[0] - s_old[0]), 2) if a <= s_old[0] + 0.05 else na   # label 시작부터인 구간은 늘린 앞까지
        nb = round(b - (end_old - end_new), 2) if b >= end_old - 0.05 else round(float(np.interp(b, s_old, s_new)), 2)
        if (na, nb) != (a, b): ch.append(1)
        return '{s_from_mm: %g, s_to_mm: %g, %s: %s}' % (na, nb, m.group(3), m.group(4))
    t2 = '\n'.join(pat.sub(sub, l) if not l.lstrip().startswith('#') else l for l in t.split('\n'))
    if ch:
        with open(f + '.tmp', 'w', encoding='utf-8') as fh: fh.write(t2)
        os.replace(f + '.tmp', f)
    return len(ch)


def figure(part, base, rows, out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
    SL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
    fig, ax = plt.subplots(figsize=(10, 8))
    labs = sorted({int(r['label']) for r in rows})
    for j, k in enumerate(labs):
        c = SL[j % len(SL)]
        for R, ls, lw in ((base, (0, (4, 2)), 1.2), (rows, '-', 2.0)):
            Q = np.array([[-float(r['y']), float(r['x'])] for r in R if r['label'] == str(k) and r['type'] in STROKE])
            ax.plot(Q[:, 0], Q[:, 1], color=c, ls=ls, lw=lw)
        ax.annotate(str(k), (Q[len(Q) // 2, 0], Q[len(Q) // 2, 1]), xytext=(6, 6), textcoords='offset points', fontweight='bold')
    ax.set_aspect('equal'); ax.grid(color='#e1e0d9'); ax.set_xlabel('−로봇 y (mm)'); ax.set_ylabel('로봇 x (mm)')
    ax.set_title('path%d — 실선 = 결과, 파선 = base (확대해서 볼 것)' % part, loc='left')
    fig.savefig(out, dpi=110, bbox_inches='tight'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+', help='1~5 또는 all')
    ap.add_argument('--fig', action='store_true', help='out/pathN.png 비교 그림')
    a = ap.parse_args()
    parts = list(range(1, 6)) if 'all' in a.paths else [int(p) for p in a.paths]
    run = [] if os.environ.get('POST_PROCESS_SANDBOX') and not PD.startswith(os.path.expanduser('~/')) else robot_running()   # 시험용 사본(/dev/shm 등)만
    if run:
        raise SystemExit('로봇 경로 실행이 돌고 있어 쓰지 않는다:\n  ' + '\n  '.join(run))
    for part in parts:
        head, rows = read_csv(os.path.join(HERE, 'base', 'path%d.csv' % part))
        base = [dict(r) for r in rows]
        rules = (yaml.safe_load(open(os.path.join(HERE, 'path%d.yaml' % part), encoding='utf-8')) or {}).get('labels') or {}
        notes = []
        for k, rule in sorted(rules.items()):
            if not str(k) in {r['label'] for r in rows}: raise SystemExit('path%d.yaml: CSV 에 label %s 가 없다' % (part, k))
            if (rule or {}).get('drop'):
                rows[:] = [r for r in rows if r['label'] != str(k)]; notes.append('label %s: 뺌' % k)
            elif (rule or {}).get('reshape'):
                notes.append(reshape_label(rows, k, rule['reshape'], head))
        rules = {k: v for k, v in rules.items() if not (v or {}).get('drop')}
        for k, rule in sorted(rules.items()):
            msg = apply_label(rows, k, rule or {})
            if msg: notes.append(msg)
        ext = {}
        for k, rule in sorted(rules.items()):
            es, ee = float((rule or {}).get('ext_start', 0) or 0), float((rule or {}).get('ext_end', 0) or 0)
            if es > 0 or ee > 0:
                nh, nt, msg = extend_label(rows, k, es, ee); ext[str(k)] = (nh, nt); notes.append(msg)
        for k, rule in sorted(rules.items()):
            ta, tb = float((rule or {}).get('trim_start', 0) or 0), float((rule or {}).get('trim_end', 0) or 0)
            if ta > 0 or tb > 0: notes.append(trim_label(rows, k, ta, tb))
            if (rule or {}).get('normal_lean'): notes.append(lean_normals(rows, k, rule['normal_lean']))
        for k, rule in sorted(rules.items()):
            if (rule or {}).get('normal_max_tilt') is not None:
                deg = float(rule['normal_max_tilt'])
                if not 0 < deg < 90: raise SystemExit('path%d.yaml label %s: normal_max_tilt 는 0~90 사이' % (part, k))
                msg = clamp_normals(rows, k, deg)
                if msg: notes.append(msg)
        bake = {k: v['tcp_bake'] for k, v in rules.items() if (v or {}).get('tcp_bake')}
        if bake:
            notes += tcp_bake(head, rows, part, bake)
        for i, r in enumerate(rows): r['seq'] = str(i)
        out = os.path.join(OUT_DIR, 'path%d.csv' % part)
        cur_head, cur = read_csv(out) if os.path.isfile(out) else ([], base)
        cext = ext_counts(cur_head)
        labs = sorted({int(r['label']) for r in rows})
        nz = 0
        for k in labs:
            so, eo = matched_s(cur, k, *cext.get(str(k), (0, 0))); sn, en = matched_s(rows, k, *ext.get(str(k), (0, 0)))
            nz += remap_yaml(part, k, so, sn, eo, en)
        same = len(cur) == len(rows) and all(x == y for x, y in zip(cur, rows))
        if not same:                       # 숫자가 같으면 파일을 다시 쓰지 않는다 (대시보드 보정 결과의 원본 해시가 그대로 남게)
            head = head + ['# post_process/apply.py: %s\n' % ('; '.join(notes) if notes else '오프셋 없음 (base 그대로)')] + \
                (['# post_process ext: %s\n' % '; '.join('%s %d %d' % (k, h, tl) for k, (h, tl) in sorted(ext.items()))] if ext else [])
            write_csv(out, head, rows)
        print('path%d: %s%s' % (part, '바뀐 것 없음' if same else '\n  ' + ('\n  '.join(notes) if notes else 'base 로 되돌림'),
                                ('\n  label YAML 구간 %d 개 다시 맞춤' % nz) if nz else ''))
        snap = os.path.join(OUT_DIR, 'label_yaml', 'part%d' % part)           # 1103 폴더의 label YAML 사본도 맞춤
        if os.path.isdir(snap):
            for k in labs: shutil.copy2(os.path.join(PD, 'part%d_path' % part, 'yaml_file', 'label_%d.yaml' % k), snap)
        if a.fig:
            os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
            figure(part, base, rows, os.path.join(HERE, 'out', 'path%d.png' % part))
    print('결과: %s (대시보드는 새로고침)' % OUT_DIR)


if __name__ == '__main__':
    main()
