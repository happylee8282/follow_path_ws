# -*- coding: utf-8 -*-
"""scan_correct.py 자체 시험 — CAD 에서 «정답을 아는» 합성 스캔을 만들어 정합·보정이 그 정답을 되찾는지 본다.

  python3 error_compensator/selftest.py                 # 약 1분. 결과 error_compensator/out/selftest/ (합성 스캔·보정 결과·selftest.json)
  python3 error_compensator/selftest.py --path <경로 CSV>

합성 스캔: 자석 뺀 CAD PCD 에서
  ① 안경 부품마다 알려진 강체 이동(0.2~0.5mm, 0.2~0.6°)을 주고, 커버 리어에 국소 들뜸 두 곳(+0.30 / −0.25mm, σ 6mm, +z)을 더한다
  ② 위에서 내려다본 카메라처럼 0.15mm 칸마다 맨 위 점만 남기고(가림), 높이 잡음 σ 0.03mm, 0.2mm 복셀,
     들뜸 위 경로점 하나 둘레 반경 4mm 의 실측을 지워 카메라 그늘(구멍)을 흉내 낸다
  ③ 배율 0.2%·180° 뒤집기·30° 회전·이동을 준 카메라 좌표로 옮겨 Zivid PCD 처럼 쓴다 (VIEWPOINT = 카메라 = 원점)
그다음 scan_correct.py 를 두 모드로 돌려(--local-mode path / surface) 결과 파일을 정답과 비교한다.
합격 기준 (두 모드 공통):
  - 부품 실제 위치: 경로 토출 점에서 «보정 강체 위치 − 정답 강체 위치» 중앙 ≤ 0.03mm, 최대 ≤ 0.10mm
  - 국소 높이: 측정된(ok·local) 점에서 «적용 h − 정답 들뜸의 법선 성분» 중앙 ≤ 0.04mm, 95% ≤ 0.10mm
  - 보정 CSV 를 다시 읽어 CAD 로 되돌린 값 = path_points.csv 의 new_* (1e-4mm 안), 행 구조(seq·label·type·속도·토출) 그대로
  - 경로가 있는 부품의 자세 불확실도(실측 반쪽 빼고 다시 맞춘 경로점 차이) ≤ 0.12mm
  - 로봇 로더 검사(path_preview_data.load_path) 통과 (로봇 패키지가 있을 때)
구멍(그늘) 기준:
  - path 모드: 구멍 안 경로점은 자기 측정 없음(no_scan·mismatch)으로 판정된다
  - surface 모드: 구멍 안 경로점 대부분이 면 보간으로 채워지고, «적용 h − 정답» 중앙 ≤ 0.15mm, 최대 ≤ 0.30mm
"""
import os, sys, json, subprocess, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scanreg as sr
from scanreg import log

ap = argparse.ArgumentParser()
ap.add_argument('--path', default=None, help='경로 CSV (기본: scan_correct.py 와 같은 «가장 최근 경로»)')
ap.add_argument('--out', default=os.path.join(HERE, 'out', 'selftest'))
ap.add_argument('--cad-surface', choices=('points', 'mesh'), default='points', help='scan_correct.py --cad-surface 그대로 (mesh = CAD 메시 면, GPU 만)')
a = ap.parse_args()
ROOT = os.path.dirname(HERE)
CAD = os.path.join(ROOT, 'path_generator', 'pcd', 'BONDING_FIXING_JIG_1015_mesh_0.1mm_no_magnet.pcd')
LAB = os.path.join(ROOT, 'path_generator', 'work', 'assign_jig1015_01_nomag.npz')
META = os.path.join(ROOT, 'path_generator', 'work', 'brep_meta_jig1015_lin025.json')
a.path = a.path or sr.latest_path_csv(['~/Downloads', os.path.join(ROOT, 'path_generator', 'path')])
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(7)


def rigid(axis, deg, shift, c):
    """중심 c 기준 axis 축 deg 회전 + shift 이동 (설계 → 실제)."""
    ax = np.asarray(axis, float); ax /= np.linalg.norm(ax)
    R = sr.rodrigues(np.radians(deg) * ax)
    return 1.0, R, c - R @ c + np.asarray(shift, float)


# ---------------------------------------------------------------- ① 정답 부품 위치·국소 들뜸
cad = sr.load_cad(CAD, LAB, META, max_points=5_000_000)
C, CN, Z = cad['P'], cad['N'], cad['zone']
zn = cad['zones']
# 커버 리어는 판 안 고정(scanreg.INPLANE_LOCK, scan_correct --inplane lock 기본)이라 정답도 높이·기울기만 (판 안 회전 성분 없는 축, 판 안 이동 0).
# 2026-11-01 전에는 ((0.3, 1.0, 0.2), 0.55, (0.25, -0.35, 0.20)) — 템플·스피커는 판 안 이동이 그대로 있어 6자유도 정합도 시험한다
truth_spec = {'AG_COVER_REAR': ((0.3, 1.0, 0.0), 0.55, (0.0, 0.0, 0.20)),
              'AG_TEMPLE_LOWER_LEFT': ((0.0, 0.2, 1.0), 0.30, (-0.30, 0.40, -0.15)),
              'AG_TEMPLE_LOWER_RIGHT': ((1.0, 0.0, 0.3), 0.20, (0.20, 0.25, 0.30)),
              'SPEAKER_L': ((0.0, 0.0, 1.0), 0.40, (0.15, -0.20, 0.10)),
              'SPEAKER_R': ((0.0, 0.0, 1.0), -0.40, (-0.15, 0.20, 0.10))}
M_true = [sr.IDENT] * len(zn)
for nm, (ax, deg, sh) in truth_spec.items():
    k = zn.index(nm)
    M_true[k] = rigid(ax, deg, sh, C[Z == k].mean(0))
BUMPS = [((-35.0, 75.0), 0.30, 6.0), ((40.0, 72.0), -0.25, 6.0)]   # 커버 리어 위 (x, y), 높이 mm, σ mm


def bump(P):
    b = np.zeros(len(P))
    for (bx, by), hb, s in BUMPS:
        b += hb * np.exp(-((P[:, 0] - bx) ** 2 + (P[:, 1] - by) ** 2) / (2 * s * s))
    return b


Cp, Np, _ = sr.posed_cad(cad, M_true)
cov = Z == zn.index('AG_COVER_REAR')
Cp[cov, 2] += bump(Cp[cov])

# 구멍(카메라 그늘 흉내) 자리: 커버 리어 토출 경로점 중 들뜸(정답 h)이 가장 큰 점 — 거기서 경로를 따라 길쭉한 띠
# (±HOLE_U × ±HOLE_V mm) 의 실측을 지운다. 경로 방향으로 길어서 경로 이웃 상속(path 모드)이 못 미치고,
# 옆 경로의 실측(HOLE_V 밖)은 남아 면 보간(surface 모드)이 닿는다.
from scipy.spatial import cKDTree
HOLE_U, HOLE_V = 5.0, 3.0
path_src = sr.read_path_csv(a.path)
P0p = (path_src['P'] - path_src['t']) @ path_src['R']
pzone = Z[cKDTree(C).query(P0p, workers=-1)[1]]
P1p = P0p.copy()
for k in range(len(zn)):
    if M_true[k] is sr.IDENT: continue
    mk_ = pzone == k
    P1p[mk_] = sr.apply(M_true[k], P0p[mk_])
cand = np.flatnonzero(path_src['disp'] & (pzone == zn.index('AG_COVER_REAR')))
if not len(cand):
    cand = np.flatnonzero(path_src['disp'])          # 커버 리어 경로가 없는 CSV 면 아무 토출 점 (들뜸 정답 0 — 보간 기구만 시험)
hi_ = cand[np.argmax(np.abs(bump(P1p[cand])))]
hc = P1p[hi_]
same_lab = cand[path_src['label'][cand] == path_src['label'][hi_]]
nb_ = same_lab[same_lab != hi_]
tangent = P1p[nb_[np.argmin(np.abs(nb_ - hi_))]][:2] - hc[:2]      # 같은 경로의 이웃 점 방향 = 경로 접선
tangent /= max(np.linalg.norm(tangent), 1e-9)


def in_hole(P, mu, mv):
    d = P[:, :2] - hc[:2]
    u = d @ tangent
    v = d @ np.array([-tangent[1], tangent[0]])
    return (np.abs(u) < mu) & (np.abs(v) < mv)

# ---------------------------------------------------------------- ② 위에서 본 가림 + 잡음
up = Np[:, 2] > 0.05
Q = Cp[up]
g = 0.15
ij = np.floor((Q[:, :2] - Q[:, :2].min(0)) / g).astype(np.int64)
key = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
o = np.lexsort((-Q[:, 2], key))                 # 칸마다 가장 높은 점이 앞
first = np.r_[True, key[o][1:] != key[o][:-1]]
V = Q[o[first]].copy()
V[:, 2] += rng.normal(0, 0.03, len(V))
V = sr.voxel_down(V, 0.2)
keep = ~in_hole(V, HOLE_U, HOLE_V)
log('합성 스캔: 위에서 보이는 점 %s → 0.2mm 복셀 %s 점 · 구멍(그늘) (%.1f, %.1f) 경로 방향 ±%.0f × 옆 ±%.0fmm — %d 점 지움'
    % (format(first.sum(), ','), format(len(V), ','), hc[0], hc[1], HOLE_U, HOLE_V, int((~keep).sum())))
V = V[keep]

# ---------------------------------------------------------------- ③ 카메라 좌표로 (정답 T_scan→jig 의 역)
R_cam = sr.rodrigues(np.radians(30) * np.array([0, 0, 1.0])) @ sr.rodrigues(np.pi * np.array([1.0, 0, 0]))
T_true = (1 / 1.002, R_cam.T, np.array([3.0, -12.0, 527.0]))      # 스캔 → 지그 (정답)
S = sr.apply(sr.inverse(T_true), V)
scan_fn = os.path.join(a.out, 'synthetic_scan.pcd')
sr.write_pcd(scan_fn, S, ['x', 'y', 'z'], notes=['frame_id: zivid_optical_frame (synthetic, selftest.py)', 'units: mm'])

# ---------------------------------------------------------------- scan_correct.py 그대로 (path · surface 두 모드)
def run_mode(mode):
    out = os.path.join(a.out, 'result' if mode == 'path' else 'result_' + mode)
    cmd = [sys.executable] + (['-s'] if sys.flags.no_user_site else []) + [     # python3 -s 로 띄웠으면 그대로 (dashboard.py 와 같음)
           os.path.join(HERE, 'scan_correct.py'), '--scan', scan_fn, '--path', a.path, '--out', out,
           '--local-mode', mode, '--all-parts', '--stability',   # 정답을 넣은 부품 5개 모두 정합해 아래에서 비교 + 자세 불확실도 검사 (실제 실행은 경로 부품만, 진단 끔)
           '--cad-surface', a.cad_surface]
    log('실행: ' + ' '.join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-2500:])
    if r.returncode:
        print(r.stderr[-3000:]); raise SystemExit('scan_correct.py 실패 (%s)' % mode)
    return out


def load_out(out):
    rep = json.load(open(os.path.join(out, 'report.json'), encoding='utf-8'))
    rows = [l.rstrip('\n').split(',') for l in open(os.path.join(out, 'path_points.csv'), encoding='utf-8') if l[0].isdigit()]
    return dict(rep=rep, out=out,
                zone=np.array([zn.index(r_[3]) for r_ in rows]),
                P0=np.array([[float(v) for v in r_[5:8]] for r_ in rows]),
                Pn=np.array([[float(v) for v in r_[8:11]] for r_ in rows]),
                rig=np.array([[float(v) for v in r_[11:14]] for r_ in rows]),
                h_app=np.array([float(r_[16]) for r_ in rows]),
                cls=np.array([r_[18] for r_ in rows]),
                h_fld=np.array([float(r_[21]) if r_[21] else np.nan for r_ in rows]),
                trust=np.array([float(r_[23]) if r_[23] else 0.0 for r_ in rows]))


res_p = load_out(run_mode('path'))
res_s = load_out(run_mode('surface'))

# ---------------------------------------------------------------- 정답과 비교
disp = path_src['disp']
N0 = path_src['N'] @ path_src['R']
zone, P0 = res_p['zone'], res_p['P0']
P1_true = P0.copy()
N1_true = N0.copy()
for k in np.unique(zone):
    if M_true[k] is sr.IDENT: continue
    m = zone == k
    P1_true[m] = sr.apply(M_true[k], P0[m])
    N1_true[m] = N0[m] @ M_true[k][1].T
b_true = np.where(zone == zn.index('AG_COVER_REAR'), bump(P1_true) * N1_true[:, 2], 0.0)
hole = disp & in_hole(P1_true, HOLE_U - 1.0, HOLE_V - 1.0)   # 가장자리 1mm(국소 반경)는 자기 측정이 닿을 수 있어 뺌


def core_checks(r, tag):
    """두 모드 공통 기준: 강체 위치 · 측정된 점의 h · 보정 CSV 재읽기 · 자세 불확실도."""
    e_rig = np.linalg.norm((r['P0'] + r['rig']) - P1_true, axis=1)[disp]
    meas = disp & np.isin(r['cls'], ['ok', 'local'])
    e_h = np.abs(r['h_app'] - b_true)[meas]
    cp = sr.read_path_csv(os.path.join(r['out'], os.path.splitext(os.path.basename(a.path))[0] + '_corrected.csv'))
    e_csv = np.abs((cp['P'] - cp['t']) @ cp['R'] - r['Pn']).max()
    r['same_rows'] = all(r1[i] == r2[i] for r1, r2 in zip(path_src['rows'], cp['rows'])
                         for i in (path_src['ci'][k] for k in ('seq', 'label', 'type', 'speed_mm_s', 'dispense')))
    return [
        ('[%s] 부품 강체 위치 오차 중앙 (경로 토출 점)' % tag, float(np.median(e_rig)), 0.03),
        ('[%s] 부품 강체 위치 오차 최대' % tag, float(e_rig.max()), 0.10),
        ('[%s] 국소 높이 오차 중앙 (측정된 점 %d)' % (tag, meas.sum()), float(np.median(e_h)) if len(e_h) else np.inf, 0.04),
        ('[%s] 국소 높이 오차 95%%' % tag, float(np.percentile(e_h, 95)) if len(e_h) else np.inf, 0.10),
        ('[%s] 보정 CSV 재읽기 ↔ path_points new_* 차이 최대' % tag, float(e_csv), 2e-4),
    ] + [('[%s] %s 자세 불확실도 (실측 반쪽 빼고 다시 맞춘 차이)' % (tag, z['name']), z['stability']['max_mm'], 0.12)
         for z in r['rep']['zones'][1:] if z.get('stability')]


s_est, R_est, t_est = sr.from_mat(res_p['rep']['jig']['T_scan_to_jig'])
e_T = np.linalg.norm(sr.apply((s_est, R_est, t_est), S[::50]) - sr.apply(T_true, S[::50]), axis=1).max()
checks = [('지그 정합: 스캔 점 위치 오차 최대 (정답 T 대비)', e_T, 0.05)] + core_checks(res_p, 'path') + core_checks(res_s, 'surface')
# 구멍(그늘): surface 모드는 면 보간으로 채워 정답 들뜸에 가까워야 한다
filled = np.isfinite(res_s['h_fld']) & hole
e_hole_s = np.abs(res_s['h_app'] - b_true)[hole]
e_hole_p = np.abs(res_p['h_app'] - b_true)[hole]
if hole.any():
    checks += [('[surface] 구멍 점 %d 개 중 안 채운 비율' % hole.sum(), float(1 - filled.sum() / hole.sum()), 0.5),
               ('[surface] 구멍 점 h 오차 중앙 (정답 들뜸 중앙 %.3f)' % float(np.median(np.abs(b_true[hole]))),
                float(np.median(e_hole_s)), 0.15),
               ('[surface] 구멍 점 h 오차 최대', float(e_hole_s.max()), 0.30)]
hole_unmeasured = bool(hole.any()) and bool(np.isin(res_p['cls'][hole], ['no_scan', 'mismatch']).all())

ok = True
print('\n  %-56s %10s %10s' % ('항목', '값 mm', '기준 mm'))
for name, v, lim in checks:
    good = v <= lim
    ok &= good
    print('  %-56s %10.4f %10.4f  %s' % (name, v, lim, '통과' if good else '실패'))
for tag, r in (('path', res_p), ('surface', res_s)):
    print('  %-56s %10s %10s  %s' % ('[%s] 행 구조(seq·label·type·속도·토출) 그대로' % tag, '', '', '통과' if r['same_rows'] else '실패'))
    ok &= r['same_rows']
print('  %-56s %10s %10s  %s' % ('[path] 구멍 점은 자기 측정 없음(no_scan·mismatch) 판정', '', '',
                                 '통과' if hole_unmeasured else '실패 (구멍 %d 점: %s)' % (hole.sum(), sorted(set(res_p['cls'][hole])))))
ok &= hole_unmeasured
rc = res_p['rep'].get('robot_check') or {}
print('  %-56s %10s %10s  %s' % ('로봇 로더 검사', '', '', '통과' if rc.get('ok') else '생략/실패: %s' % rc.get('error', '')))
if hole.any():
    print('  구멍 %d 점 (정답 들뜸 %+.3f ~ %+.3f mm): h 오차 중앙 path %.3f → surface %.3f · 보간 신뢰 중앙 %.2f'
          % (hole.sum(), b_true[hole].min(), b_true[hole].max(), np.median(e_hole_p), np.median(e_hole_s),
             np.median(res_s['trust'][filled]) if filled.any() else 0))
print('  판정 분포: path %s · surface %s · 들뜸 정답 범위 %+.3f ~ %+.3f mm'
      % (res_p['rep']['path_summary']['classes'], res_s['rep']['path_summary']['classes'], b_true[disp].min(), b_true[disp].max()))
for z in res_p['rep']['zones'][1:]:
    if z['status'] == 'ok' and z['name'] in truth_spec:
        k = zn.index(z['name'])
        c = np.array(z['center'])
        sh_t = sr.apply(M_true[k], c[None])[0] - c
        print('  %-22s 이동 추정 (%+.3f, %+.3f, %+.3f) / 정답 (%+.3f, %+.3f, %+.3f) · 회전 %.3f° / %.3f°'
              % (z['name'], *z['shift_mm'], *sh_t, z['rot_deg'], abs(truth_spec[z['name']][1])))
json.dump(dict(ok=bool(ok), checks=[dict(name=n, value=float(v), limit=l) for n, v, l in checks],
               same_rows={t: bool(r['same_rows']) for t, r in (('path', res_p), ('surface', res_s))},
               hole=dict(points=int(hole.sum()), unmeasured=hole_unmeasured, filled=int(filled.sum()),
                         err_med_path=float(np.median(e_hole_p)) if hole.any() else None,
                         err_med_surface=float(np.median(e_hole_s)) if hole.any() else None),
               robot_check=rc, path=a.path), open(os.path.join(a.out, 'selftest.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('\n자체 시험 %s' % ('통과' if ok else '실패'))
sys.exit(0 if ok else 1)
