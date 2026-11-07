"""현장 조정 단계 — 대시보드가 내보낸 경로 CSV 에 현장에서 손으로 맞춘 것을 규칙 파일대로 다시 적용한다.

    python3 -s path_generator/work/field_adjust.py path_generator/work/field_1103.yaml <결과 폴더> [--check <비교 폴더>]

규칙 파일(YAML)은 경로마다 생성기 출력(base)과 차례대로 적용할 단계(steps)를 적는다. 단계 종류:
  recenter_on_land  labels           좁은 랜드 가운데로 (이 폴더의 recenter_on_land.py)
  split_strokes     label, mid_of    U자·ㄱ자 코너 가운데서 끊기 (로봇 패키지 split_path_strokes.py, --parent-csv = base)
  shape_from_csv    labels, ref      label 의 x·y 모양을 다른 CSV(같은 원본을 스캔 보정·후처리한 것)에서 가져옴.
                                     ref 의 판 안 정합 이동(나머지 label 로 2D 강체 맞춤)은 되돌리고, 높이·법선은 그대로
  offset_outward    labels, mm       진행 방향 왼쪽(바깥)으로 mm 옮김, 오목한 곳에서 생기는 고리는 잘라 냄, 높이·법선 그대로
  extend_start      label, along, dx_mm   label 시작을 앞 label(along) 경로를 따라 x 가 dx_mm 만큼 될 때까지 앞으로 늘림 (겹침이 늘어남)
  extend_start_surface  label, margin_mm   label 시작을 CAD 면(시작점의 면)을 따라 거꾸로, 그 면 끝 모서리 margin_mm 앞까지 늘림
  move_s_ranges     ranges{label: ['a-b',…]}, dx_mm, dy_mm, ramp_mm
                                     label 의 s 구간 안은 전부, 앞뒤 ramp_mm 에서 smoothstep 으로 0 까지 옮김 (노즐 높이 구간과 같은 자리를 옮길 때)
  move_region       labels, x_from, x_full, dx_mm, dy_mm
                                     x ≤ x_full 인 점은 (dx, dy) 를 전부, x_from~x_full 은 smoothstep 으로 0→전부 옮김 (모양 그대로 평행 이동,
                                     이어지는 곳은 거의 곧은 다리에 둔다). z 는 표면 접평면을 따라 dz = −(nx·dx + ny·dy)/nz
각 단계는 CSV 머리글에 한 줄씩 남는다. 행 구성(seq·label·type·speed·dispense)은 split_strokes·extend_start 말고는 그대로다.
--check: 결과를 그 폴더의 같은 이름 CSV 와 행마다 비교한다 (숫자 열 차이 최대값, 행 구성이 같은지).
2026-11-03 처음: bonding_path1029 → bonding_path1103 (11-02·03 에 손으로 고친 path1·4·5 를 그대로 다시 만든다)."""
import argparse, csv, io, os, subprocess, sys, tempfile
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = ('x', 'y', 'z', 'nx', 'ny', 'nz', 's_mm')
STROKE = ('start', 'path', 'end')


# ---------------------------------------------------------------- CSV
def read_csv(p):
    lines = open(p, encoding='utf-8').read().splitlines(keepends=True)
    head = [l for l in lines if l.startswith('#')]
    rows = list(csv.DictReader(io.StringIO(''.join(l for l in lines if not l.startswith('#')))))
    return head, rows


def write_csv(p, head, rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0].keys()), lineterminator='\n')
    w.writeheader(); w.writerows(rows)
    with open(p, 'w', encoding='utf-8') as f:
        f.write(''.join(head) + out.getvalue())


def f5(v): return '%.5f' % v


def stroke_idx(rows, k):
    return [i for i, r in enumerate(rows) if r['label'] == str(k) and r['type'] in STROKE]


def cumlen(P): return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def remeasure(rows, labels):
    """label 의 s_mm 를 3D 누적 거리로 다시 잰다."""
    for k in labels:
        idx = stroke_idx(rows, k)
        s = cumlen(np.array([[float(rows[i][c]) for c in 'xyz'] for i in idx]))
        for i, v in zip(idx, s): rows[i]['s_mm'] = '%.4f' % v


# ---------------------------------------------------------------- 단계
def shape_from_csv(head, rows, labels, ref, **_):
    _, b = read_csv(ref)
    assert len(rows) == len(b) and all((r['seq'], r['label'], r['type']) == (q['seq'], q['label'], q['type']) for r, q in zip(rows, b)), \
        'ref 의 행 구성이 다르다: %s' % ref
    L = {str(k) for k in labels}
    xy = lambda r: [float(r['x']), float(r['y'])]
    idx = [i for i, r in enumerate(rows) if r['label'] not in L]
    for _ in range(3):                                   # 나머지 label 로 판 안 강체 맞춤 (휜 곳 = 큰 잔차는 빼고 다시)
        P = np.array([xy(rows[i]) for i in idx]); Q = np.array([xy(b[i]) for i in idx])
        pc, qc = P.mean(0), Q.mean(0); U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
        R = (U @ Vt).T
        t = qc - R @ pc
        res = np.linalg.norm(Q - (P @ R.T + t), axis=1)
        idx = [i for i, e in zip(idx, res) if e < 0.05]
    for r, q in zip(rows, b):
        if r['label'] not in L: continue
        p = R.T @ (np.array(xy(q)) - t)
        r['x'], r['y'] = f5(p[0]), f5(p[1])
    remeasure(rows, sorted(L))
    return 'shape_from_csv: label %s 의 x·y 를 %s 모양으로 (판 안 정합 회전 %.4f° 되돌림) | 높이·법선 그대로 | s_mm 다시 잼' % (
        '·'.join(sorted(L)), os.path.basename(ref), np.degrees(np.arctan2(R[1, 0], R[0, 0])))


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


def offset_outward(head, rows, labels, mm, **_):
    D = float(mm)
    for k in labels:
        k = str(k)
        idx = stroke_idx(rows, k)
        P = np.array([[float(rows[i]['x']), float(rows[i]['y'])] for i in idx])
        s = cumlen(P); S = s[-1]
        n = max(200, int(S / 0.02))
        u = np.linspace(0, S, n)
        Pd = np.c_[np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])]
        T = np.gradient(Pd, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
        w = 5; Ts = np.array([T[max(0, i - w):i + w + 1].mean(0) for i in range(n)]); Ts /= np.linalg.norm(Ts, axis=1)[:, None]
        C = _untangle(Pd + D * np.c_[-Ts[:, 1], Ts[:, 0]])
        c = cumlen(C)
        v = s / S * c[-1]                                # 원래 행의 s 비율 그대로 다시 나눔
        N = np.c_[np.interp(v, c, C[:, 0]), np.interp(v, c, C[:, 1])]
        for i, q in zip(idx, N): rows[i]['x'], rows[i]['y'] = f5(q[0]), f5(q[1])
        for t in ('approach', 'retract'):                # 접근·이탈은 시작·끝이 옮긴 만큼 같이
            dv = N[0 if t == 'approach' else -1] - P[0 if t == 'approach' else -1]
            for r in rows:
                if r['label'] == k and r['type'] == t:
                    r['x'], r['y'] = f5(float(r['x']) + dv[0]), f5(float(r['y']) + dv[1])
        remeasure(rows, [k])
    return 'offset_outward: label %s 바깥(진행 방향 왼쪽) %+g mm (오목한 곳 고리 잘라 냄) | 높이·법선 그대로 | s_mm 다시 잼' % ('·'.join(map(str, labels)), D)


def extend_start(head, rows, label, along, dx_mm, lift_mm=2.0, min_gap_mm=0.15, **_):
    """label 시작을 앞 label(along)의 경로를 따라 x 가 dx_mm 만큼 바뀐 곳까지 앞으로 늘린다. 행이 늘어나 seq 를 다시 매긴다."""
    k, a = str(label), str(along)
    P = lambda r: np.array([float(r[c]) for c in ('x', 'y', 'z')])
    N = lambda r: np.array([float(r[c]) for c in ('nx', 'ny', 'nz')])
    la = [r for r in rows if r['label'] == a and r['type'] in STROKE]
    lk = [r for r in rows if r['label'] == k]
    st = [r for r in lk if r['type'] == 'start'][0]
    xs = float(st['x']); x_new = xs + float(dx_mm)
    lo, hi = sorted((x_new, xs))
    seg = [j for j in range(len(la) - 1) if min(float(la[j]['x']), float(la[j + 1]['x'])) <= x_new <= max(float(la[j]['x']), float(la[j + 1]['x']))]
    assert seg, 'label %s 경로에 x = %.3f 인 곳이 없다' % (a, x_new)
    i = max(seg)                                          # 앞 label 의 끝 쪽(시작점에 가까운 쪽)
    p_, q_ = la[i], la[i + 1]; t = (x_new - float(p_['x'])) / (float(q_['x']) - float(p_['x']))
    p0 = P(p_) + t * (P(q_) - P(p_)); n0 = N(p_) + t * (N(q_) - N(p_)); n0 /= np.linalg.norm(n0)
    mid = [r for r in la[i + 1:] if (float(r['x']) < xs - 1e-6 if dx_mm < 0 else float(r['x']) > xs + 1e-6)]
    pts = [(p0, n0)] + [(P(r), N(r)) for r in mid] + [(P(r), N(r)) for r in lk if r['type'] in STROKE]
    keep = [pts[0]]
    for p, n in pts[1:-1]:
        if np.linalg.norm(p - keep[-1][0]) >= min_gap_mm: keep.append((p, n))
    keep.append(pts[-1])
    s = cumlen(np.array([p for p, _ in keep]))
    tmpl = {r['type']: r for r in lk}

    def row(typ, p, n, sv, sp, disp):
        r = dict(tmpl[typ]); r.update(type=typ, x=f5(p[0]), y=f5(p[1]), z=f5(p[2]), nx=f5(n[0]), ny=f5(n[1]), nz=f5(n[2]),
                                      s_mm='' if sv is None else '%.4f' % sv, speed_mm_s=sp, dispense=disp)
        return r
    new = [row('approach', p0 + float(lift_mm) * n0, n0, None, tmpl['approach']['speed_mm_s'], '0')]
    for j, (p, n) in enumerate(keep):
        typ = 'start' if j == 0 else 'end' if j == len(keep) - 1 else 'path'
        new.append(row(typ, p, n, s[j], tmpl[typ]['speed_mm_s'], '1'))
    new.append(dict(tmpl['retract']))
    out = []
    for r in rows:
        if r['label'] == k:
            if r['type'] == 'approach': out += new
            continue
        out.append(r)
    for j, r in enumerate(out): r['seq'] = str(j)
    rows[:] = out
    return 'extend_start: label %s 시작을 label %s 경로를 따라 x %+g mm (%.3f → %.3f) 로 늘림, 길이 +%.3f mm | 접근점은 새 시작점에서 법선 %g mm | seq 다시 매김' % (
        k, a, float(dx_mm), xs, x_new, s[-1] - float([r for r in lk if r['type'] == 'end'][0]['s_mm']), float(lift_mm))


def move_region(head, rows, labels, x_from, x_full, dx_mm=0.0, dy_mm=0.0, **_):
    L = {str(k) for k in labels}
    X0, X1, DX, DY = -float(x_from), -float(x_full), float(dx_mm), float(dy_mm)   # −x 로 잰다 (x 가 음수인 템플 쪽)
    mz = 0.0
    for r in rows:
        if r['label'] not in L: continue
        t = min(1.0, max(0.0, (-float(r['x']) - X0) / (X1 - X0)))
        w = t * t * (3 - 2 * t)
        if w <= 0: continue
        dy, dx = DY * w, DX * w
        dz = -(float(r['nx']) * dx + float(r['ny']) * dy) / float(r['nz'])
        r['y'] = f5(float(r['y']) + dy); r['x'] = f5(float(r['x']) + dx); r['z'] = f5(float(r['z']) + dz)
        mz = max(mz, abs(dz))
    remeasure(rows, sorted(L))
    return 'move_region: label %s 의 x ≤ %g 를 (dx %+g, dy %+g) mm 평행 이동, x %g~%g 에서 smoothstep | z 는 접평면 따라 (최대 %.3f mm) | s_mm 다시 잼' % (
        '·'.join(sorted(L)), float(x_full), DX, DY, float(x_from), float(x_full), mz)


def move_s_ranges(head, rows, ranges, dx_mm=0.0, dy_mm=0.0, ramp_mm=3.0, **_):
    """label 의 s 구간 안 점은 (dx, dy) 전부, 구간 앞뒤 ramp_mm 에서 smoothstep 으로 0 까지 옮긴다 (label YAML tcp_z_zones 처럼 구간 + 앞뒤 램프).
    ranges = {label: ['s_from-s_to', …]} (s = 이 단계 직전 CSV 의 s_mm). z 는 접평면을 따라 dz = −(nx·dx + ny·dy)/nz."""
    DX, DY, RP = float(dx_mm), float(dy_mm), float(ramp_mm)
    mz, labs = 0.0, []
    for k, spans in ranges.items():
        k = str(k); labs.append(k)
        sp = [tuple(float(v) for v in str(a).split('-')) for a in spans]
        for i in stroke_idx(rows, k):
            r, s = rows[i], float(rows[i]['s_mm'])
            w = 0.0
            for a, b in sp:
                t = max(0.0, 1.0 - max(a - s, s - b, 0.0) / RP)
                w = max(w, t * t * (3 - 2 * t))
            if w <= 0: continue
            dx, dy = DX * w, DY * w
            dz = -(float(r['nx']) * dx + float(r['ny']) * dy) / float(r['nz'])
            r['x'] = f5(float(r['x']) + dx); r['y'] = f5(float(r['y']) + dy); r['z'] = f5(float(r['z']) + dz)
            mz = max(mz, abs(dz))
    remeasure(rows, labs)
    return 'move_s_ranges: %s 를 (dx %+g, dy %+g) mm 옮김, 구간 앞뒤 %g mm 에서 smoothstep | z 는 접평면 따라 (최대 %.3f mm) | s_mm 다시 잼' % (
        ', '.join('label %s s %s' % (k, '·'.join(map(str, v))) for k, v in ranges.items()), DX, DY, RP, mz)


def extend_start_surface(head, rows, label, margin_mm=0.3, step_mm=0.3, part='AG_COVER_REAR',
                         mesh='brep_mesh_jig1015.npz', meta='brep_meta_jig1015.json', **_):
    """label 시작을 거꾸로(진행 반대 방향) CAD 면을 따라 그 면이 끝나는 모서리 margin_mm 앞까지 늘린다.
    시작점의 법선·진행 방향 평면으로 부품 메시를 잘라 같은 면(시작점의 CAD 면)이 이어지는 데까지 따라간다.
    새 점의 법선 = 그 자리 삼각형 법선, 접근점 = 새 시작점 + 원래 (접근 − 시작) 벡터. 행이 늘어나 seq 를 다시 매긴다."""
    import json, re
    k = str(label)
    R = t = None
    for l in head:
        mm = re.search(r'R=(\[\[.*?\]\])\s+t=\(([^)]*)\)', l)
        if mm: R = np.array(json.loads(mm.group(1)), float); t = np.array([float(v) for v in mm.group(2).split(',')]); break
    assert R is not None, '머리글에 R·t 가 없다'
    z = np.load(os.path.join(HERE, mesh)); mt = json.load(open(os.path.join(HERE, meta), encoding='utf-8'))
    V = z['VP'] @ R.T + t; VF, TRI = z['VF'], z['TRI']
    lk = [r for r in rows if r['label'] == k]
    st = [r for r in lk if r['type'] in STROKE]
    P = np.array([[float(r[c]) for c in 'xyz'] for r in st]); Nn = np.array([[float(r[c]) for c in ('nx', 'ny', 'nz')] for r in st])
    p0, n0 = P[0], Nn[0] / np.linalg.norm(Nn[0])
    j = int(np.searchsorted(np.array([float(r['s_mm']) for r in st]), 1.0))
    tg = P[j] - p0; tg -= n0 * (tg @ n0); tg /= np.linalg.norm(tg)
    pn = np.cross(tg, n0); pn /= np.linalg.norm(pn)
    near = np.linalg.norm(V[TRI].mean(1) - p0, axis=1) < 12
    T = TRI[near]; T = T[[mt[str(int(VF[a]))]['part'] == part for a in T[:, 0]]]
    face0 = int(VF[T[np.argmin(np.linalg.norm(V[T].mean(1) - p0, axis=1)), 0]])
    sec = []                                              # (진행 방향 거리, 법선 방향 거리, 면 번호, 삼각형 법선)
    for tri in T:
        X = V[tri]; d = (X - p0) @ pn; pts = []
        for i in range(3):
            a, b = X[i], X[(i + 1) % 3]; da, db = d[i], d[(i + 1) % 3]
            if da * db < 0: pts.append(a + (b - a) * da / (da - db))
        if len(pts) == 2:
            nt = np.cross(X[1] - X[0], X[2] - X[0]); nt /= np.linalg.norm(nt)
            if nt @ n0 < 0: nt = -nt
            for x in pts: sec.append(((x - p0) @ tg, (x - p0) @ n0, int(VF[tri[0]]), nt))
    sec.sort(key=lambda q: q[0])
    back = [q for q in sec if q[0] <= 0.05 and abs(q[1]) < 1.5]
    same = [q for q in back if q[2] == face0]
    edge = min(q[0] for q in same)                        # 같은 면이 이어지는 가장 먼 곳 (음수)
    L = -edge - float(margin_mm)
    assert L > 0, '시작이 이미 면 끝 %g mm 안' % margin_mm
    al = np.array([q[0] for q in same]); off = np.array([q[1] for q in same]); nts = np.array([q[3] for q in same])
    o = np.argsort(al); al, off, nts = al[o], off[o], nts[o]
    targets = np.arange(-L, -0.5 * float(step_mm) + 1e-9, float(step_mm))
    new_pts = []
    for a in targets:
        w = np.interp(a, al, off)
        nn = np.array([np.interp(a, al, nts[:, c]) for c in range(3)]); nn /= np.linalg.norm(nn)
        new_pts.append((p0 + a * tg + w * n0, nn))
    tmpl = {r['type']: r for r in lk}
    ap = [r for r in lk if r['type'] == 'approach'][0]
    dap = np.array([float(ap[c]) for c in 'xyz']) - p0

    def row(typ, p, n):
        r = dict(tmpl['path' if typ == 'path' else typ]); r.update(type=typ, x=f5(p[0]), y=f5(p[1]), z=f5(p[2]), nx=f5(n[0]), ny=f5(n[1]), nz=f5(n[2]))
        return r
    p_new, n_new = new_pts[0]
    newk = [row('approach', p_new + dap, n_new), row('start', p_new, n_new)]
    newk[0]['s_mm'] = ''
    newk += [row('path', p, n) for p, n in new_pts[1:]]
    for r in lk:
        if r['type'] == 'approach': continue
        r2 = dict(r)
        if r['type'] == 'start': r2['type'] = 'path'; r2['speed_mm_s'] = tmpl['path']['speed_mm_s']
        newk.append(r2)
    out = []
    for r in rows:
        if r['label'] == k:
            if r['type'] == 'approach': out += newk
            continue
        out.append(r)
    for i, r in enumerate(out): r['seq'] = str(i)
    rows[:] = out
    old = float(st[-1]['s_mm'])
    remeasure(rows, [k])
    new_len = float([r for r in rows if r['label'] == k and r['type'] == 'end'][0]['s_mm'])
    return ('extend_start_surface: label %s 시작을 CAD 면(%s 면 %d)을 따라 거꾸로 %.2f mm 늘림 — 그 면 끝 모서리 %.2f mm 앞까지, z %.2f → %.2f | '
            '길이 %.2f → %.2f mm | 접근점은 원래 (접근 − 시작) 그대로 | seq 다시 매김') % (k, part, face0, L, float(margin_mm), p0[2], p_new[2], old, new_len)


def _run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode: raise SystemExit('실패: %s\n%s%s' % (' '.join(cmd), p.stdout, p.stderr))


def recenter_on_land(head, rows, labels, tmp, base, **_):
    os.makedirs(os.path.join(tmp, 'rc'), exist_ok=True)
    src, dst = os.path.join(tmp, 'rc', os.path.basename(base)), os.path.join(tmp, 'rc_out.csv')   # 머리글에 «원본 pathN.csv» 로 남게
    write_csv(src, head, rows)
    _run([sys.executable, '-s', os.path.join(HERE, 'recenter_on_land.py'), src, dst, '--labels', ','.join(map(str, labels))])
    h, r = read_csv(dst); head[:] = h; rows[:] = r
    return None                                           # 그 스크립트가 머리글을 이미 남김


def split_strokes(head, rows, label, mid_of, tmp, base, split_script, overlap_mm=None, **_):
    src, dst = os.path.join(tmp, 'sp_in.csv'), os.path.join(tmp, 'sp_out.csv')
    write_csv(src, head, rows)
    cmd = [sys.executable, '-s', split_script, src, '--parent-csv', base, '--label', str(label), '--mid-of', str(mid_of), '--out', dst]
    if overlap_mm is not None: cmd += ['--overlap-mm', str(overlap_mm)]
    _run(cmd)
    h, r = read_csv(dst); head[:] = h; rows[:] = r
    return None


OPS = dict(recenter_on_land=recenter_on_land, split_strokes=split_strokes, shape_from_csv=shape_from_csv, offset_outward=offset_outward,
           extend_start=extend_start, move_region=move_region, move_s_ranges=move_s_ranges, extend_start_surface=extend_start_surface)


# ---------------------------------------------------------------- 실행·비교
def build(rule, rules_dir, split_script, tmp):
    base = os.path.normpath(os.path.join(rules_dir, rule['base']))
    head, rows = read_csv(base)
    for st in rule.get('steps') or []:
        st = dict(st); op = st.pop('op'); st.pop('why', None)
        if 'ref' in st: st['ref'] = os.path.normpath(os.path.join(rules_dir, st['ref']))
        note = OPS[op](head, rows, tmp=tmp, base=base, split_script=split_script, **st)
        if note: head.append('# field_adjust.py %s\n' % note)
    return head, rows


def compare(rows, ref_rows):
    """행 구성이 같은지, 숫자 열 차이 최대값."""
    if len(rows) != len(ref_rows):
        return False, float('inf')
    same = all((a['seq'], a['label'], a['type'], a['speed_mm_s'], a['dispense']) == (b['seq'], b['label'], b['type'], b['speed_mm_s'], b['dispense'])
               for a, b in zip(rows, ref_rows))
    d = 0.0
    for a, b in zip(rows, ref_rows):
        for c in NUM:
            if a[c] == '' and b[c] == '': continue
            if (a[c] == '') != (b[c] == ''): return same, float('inf')
            d = max(d, abs(float(a[c]) - float(b[c])))
    return same, d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('rules'); ap.add_argument('out_dir')
    ap.add_argument('--check', help='결과와 비교할 폴더 (같은 이름 CSV)')
    ap.add_argument('--tol', type=float, default=2e-5, help='--check 숫자 열 허용 차이 mm (기본 2e-5 — CSV 소수점 5자리 반올림)')
    a = ap.parse_args()
    rules_dir = os.path.dirname(os.path.abspath(a.rules))
    R = yaml.safe_load(open(a.rules, encoding='utf-8'))
    split_script = os.path.normpath(os.path.join(rules_dir, R['split_script']))
    os.makedirs(a.out_dir, exist_ok=True)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, rule in R['paths'].items():
            head, rows = build(rule, rules_dir, split_script, tmp)
            out = os.path.join(a.out_dir, name + '.csv')
            write_csv(out, head, rows)
            msg = '%s: %d 행, label %s' % (name, len(rows), ' '.join(sorted({r['label'] for r in rows}, key=int)))
            if a.check:
                _, ref_rows = read_csv(os.path.join(a.check, name + '.csv'))
                same, d = compare(rows, ref_rows)
                ok = same and d <= a.tol
                bad += not ok
                msg += ' | 비교: 행 구성 %s, 숫자 차이 최대 %.2g mm → %s' % ('같음' if same else '다름', d, '같음' if ok else '다름')
            print(msg)
    if bad: raise SystemExit('%d 개 경로가 비교 폴더와 다르다' % bad)


if __name__ == '__main__':
    main()
