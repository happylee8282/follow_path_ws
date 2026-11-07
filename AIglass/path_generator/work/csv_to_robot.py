# -*- coding: utf-8 -*-
"""경로 CSV 를 로봇 베이스 좌표로 바꾼다 (대시보드 «내보낼 좌표계» 와 같은 식).

  python3 csv_to_robot.py ../path/body.csv                       # → ../path/body_robot.csv (A 배치, 지그 원점 -640,0,10)
  python3 csv_to_robot.py in.csv out.csv --orient A --origin -640,0,10

CAD(STEP, Creo)는 Y 가 위, 원점 = 지그 플레이트 바닥면 중앙.  로봇 = R·CAD + t,  법선 = R·n  (툴벡터 = -n).
--orient  A 안경 앞(커버)이 로봇 쪽 / B 반대쪽 / C 로봇 왼쪽(+Y) / D 로봇 오른쪽(-Y)
--origin  CAD 원점이 놓이는 로봇 베이스 좌표 mm (Z = 로봇 베이스 원점에서 지그 바닥면까지 높이)
          현장(2026-10-19): 지그는 로봇 −X 쪽, 10mm 알루미늄 판 위 → -640,0,10 (기본값)

A·B 는 «로봇 쪽/반대쪽» 이라 지그가 놓인 쪽에 따라 돈다. FRAMES 의 A·B 는 지그가 로봇 +X 쪽일 때이고,
지그 원점 (x,y) 방향을 90° 단위로 반올림한 각 ψ 만큼 Z 축으로 더 돌린다 (−X 쪽 → 180°). C·D 는 로봇 ±Y 절대 방향.
대시보드 «내보낼 좌표계» 와 같은 규칙이다.

이미 로봇 좌표인 파일(첫 줄이 «# frame=robot_base … t=(x,y,z)mm»)은 지그 원점을 옮긴다:
  로봇' = Rz(Δψ)·(로봇 − t) + origin,  법선' = Rz(Δψ)·법선   (Δψ = 위 규칙의 각 차이, C·D 와 CAD 파일은 0)
지그를 다른 자리에 놓았을 때 다시 내보내지 않고 고치는 용도. 예: 1016 (640,0,0) → 현장 (-640,0,10) = 180° 회전 + 10mm.
"""
import argparse, csv, io, json, math, os, re, sys

FRAMES = {
    'A': ([[0, 0, 1], [1, 0, 0], [0, 1, 0]], 'A 안경 앞(커버)이 로봇 쪽'),
    'B': ([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], 'B 안경 앞이 로봇 반대쪽'),
    'C': ([[1, 0, 0], [0, 0, -1], [0, 1, 0]], 'C 안경 앞이 로봇 왼쪽(+Y)'),
    'D': ([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], 'D 안경 앞이 로봇 오른쪽(-Y)'),
}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('src'); ap.add_argument('dst', nargs='?')
ap.add_argument('--orient', default='A', choices=sorted(FRAMES))
ap.add_argument('--origin', default='-640,0,10', help='x,y,z mm')
a = ap.parse_args()
t = [float(v) for v in a.origin.split(',')]
if len(t) != 3: sys.exit('--origin 은 x,y,z 세 값')
dst = a.dst or os.path.splitext(a.src)[0] + '_robot.csv'

lines = io.open(a.src, encoding='utf-8').read().splitlines()
note = [l for l in lines if l.startswith('#')]
body = [l for l in lines if l and not l.startswith('#')]
rows = list(csv.reader(body))
H = rows[0]
ix = [H.index(k) for k in ('x', 'y', 'z')]; inn = [H.index(k) for k in ('nx', 'ny', 'nz')]
fmt = lambda v: ('%.5f' % v).replace('-0.00000', '0.00000')
mul = lambda A, B: [[sum(A[i][k] * B[k][j] for k in range(3)) + 0 for j in range(3)] for i in range(3)]


def quarter(t):
    """지그 원점 (x,y) 의 방향을 90° 단위로: 0=+X, 1=+Y, 2=−X, 3=−Y (원점이면 0)"""
    return round(math.atan2(t[1], t[0]) / (math.pi / 2)) % 4


def rz(q):
    c, s = [1, 0, -1, 0][q], [0, 1, 0, -1][q]
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]]

if note and note[0].startswith('# frame=robot_base'):
    m = re.search(r't=\(([^)]*)\)mm', note[0])
    if not m: sys.exit('첫 줄에서 t=(x,y,z)mm 를 찾지 못했습니다: ' + a.src)
    t0 = [float(v) for v in m.group(1).split(',')]
    fid = re.match(r'# frame=robot_base ([ABCD]) ', note[0])
    dq = (quarter(t) - quarter(t0)) % 4 if fid and fid.group(1) in 'AB' else 0
    Z = rz(dq); rotz = lambda v: [sum(Z[i][j] * v[j] for j in range(3)) for i in range(3)]
    for r in rows[1:]:
        p = rotz([float(r[i]) - t0[k] for k, i in enumerate(ix)]); n = rotz([float(r[i]) for i in inn])
        for k, i in enumerate(ix): r[i] = fmt(p[k] + t[k])
        for k, i in enumerate(inn): r[i] = fmt(n[k])
    tt = ','.join('%g' % v for v in t)
    head = note[0][:m.start()] + 't=(%s)mm' % tt + note[0][m.end():]
    mr = re.search(r'R=(\[\[[^ ]*\]\])', head)
    if dq and mr:
        R0 = json.loads(mr.group(1))
        head = head[:mr.start()] + 'R=' + json.dumps(mul(Z, R0)).replace(' ', '') + head[mr.end():]
    head += '  | 지그 원점 변경: (%s) → (%s)mm' % (m.group(1), tt) + ('  (Z 축 %d° 회전)' % (90 * dq) if dq else '')
    how = '지그 원점 (%s) → (%s)' % (m.group(1), tt) + (', Z 축 %d° 회전' % (90 * dq) if dq else '')
else:
    R, name = FRAMES[a.orient]
    if a.orient in 'AB': R = mul(rz(quarter(t)), R)
    rot = lambda v: [sum(R[i][j] * v[j] for j in range(3)) for i in range(3)]
    for r in rows[1:]:
        p = rot([float(r[i]) for i in ix]); n = rot([float(r[i]) for i in inn])
        for k, i in enumerate(ix): r[i] = fmt(p[k] + t[k])
        for k, i in enumerate(inn): r[i] = fmt(n[k])
    head = '# frame=robot_base %s  R=%s  t=(%s)mm  (로봇 = R·CAD + t, Z 가 위)  | 변환 전: %s' % (
        name, str(R).replace(' ', ''), ','.join('%g' % v for v in t), (note[0][2:] if note else os.path.basename(a.src)))
    how = 'CAD → 로봇 %s' % name
out = rows[1:]
with io.open(dst, 'w', encoding='utf-8', newline='') as f:
    f.write(head + '\n'); w = csv.writer(f, lineterminator='\n'); w.writerow(H); w.writerows(out)
xs = [float(r[ix[0]]) for r in out]; zs = [float(r[ix[2]]) for r in out]
print('%s → %s  (%s, %d행, 로봇 x %.1f~%.1f · z %.1f~%.1f mm)' % (a.src, dst, how, len(out), min(xs), max(xs), min(zs), max(zs)))
