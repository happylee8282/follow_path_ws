# -*- coding: utf-8 -*-
"""실측(Zivid) 스캔으로 지그·안경 부품의 실제 위치를 재고, 대시보드에서 뽑은 본딩 경로 CSV 를 그 위치에 맞게 보정한다.

  python3 error_compensator/scan_correct.py                       # 가장 최근 스캔 + 가장 최근 경로 CSV (아래 «입력 찾기»)
  python3 error_compensator/scan_correct.py --path ~/Downloads/path1.csv --scan error_compensator/scans/zivid_20261027_115940.pcd
  python3 error_compensator/scan_correct.py --rigid-only          # 국소 높이 보정 없이 부품 강체 보정만
  python3 error_compensator/scan_correct.py --local-mode surface  # 자기 측정 없는 점(그늘)을 부품 면 전체 실측으로 보간
  python3 error_compensator/scan_correct.py --view                # 결과를 open3d 창으로 (실측 = 잔차 색, 경로 = 자홍 원래 / 청록 보정)
  python3 error_compensator/scan_correct.py --all-parts           # 경로가 닿지 않는 부품까지 전부 정합 (기본은 경로 부품만 — 경로마다 부품이 하나)
  python3 error_compensator/scan_correct.py --stability           # 자세 불확실도 진단(실측 반쪽 빼고 다시 맞춤, 약 14초)도 — 보정값에는 안 쓰고 경고·보고서만
  python3 error_compensator/scan_correct.py --inplane free        # 커버 리어도 판 안 방향(x·y·판 안 회전)까지 맞춤 (2026-11-01 전 방식 — 기본은 높이·기울기만, README 10절)

입력 찾기: --scan 을 안 주면 error_compensator/scans 와 ~/Downloads/pcd 의 실측 PCD(CAD 합성 PCD 가 아닌 x y z PCD) 중 촬영 시각
          (이름의 YYYYMMDD_HHMMSS, 없으면 수정 시각)이 가장 늦은 것,
          --path 를 안 주면 ~/Downloads 와 path_generator/path 의 대시보드 경로 CSV 중 가장 최근에 바뀐 것 (_corrected.csv 는 뺌).
CAD 는 자석을 뺀 지그 1015 0.1mm PCD (path_generator/pcd/BONDING_FIXING_JIG_1015_mesh_0.1mm_no_magnet.pcd, 만드는 법은 error_compensator/README.md).
결과(--out, 기본 error_compensator/out/<경로>__<스캔>/): <경로>_corrected.csv (로봇 CSV 와 같은 형식·좌표), report.md / report.json,
  path_points.csv (경로점마다 보정 전후·강체 이동·국소 높이·판정), T_scan_to_jig.txt, T_part_<부품>.txt, scan_in_jig.pcd, overview.png, path_h.png,
  viewer.json + viewer_scan.bin (대시보드 error_compensator/dashboard.py 가 읽는 3D 데이터)
흐름·판정 기준은 scanreg.py 머리말, 사용법은 error_compensator/README.md.
"""
import os, re, sys, json, time, hashlib, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import scanreg as sr
from scanreg import log

# 로봇 패키지: jet 에서는 이 저장소(src/AIglass) 옆의 작업 공간 src/frcobot_ros2 가 로봇이 실제로 쓰는 것 (저장소의 frcobot_ros2 는 올릴 때의 사본)
ROBOT_CFG = next((d for d in (os.path.join(os.path.dirname(ROOT), 'frcobot_ros2', 'fairino5_v6_moveit2_config'),
                              os.path.join(ROOT, 'frcobot_ros2', 'fairino5_v6_moveit2_config')) if os.path.isdir(d)),
                 os.path.join(ROOT, 'frcobot_ros2', 'fairino5_v6_moveit2_config'))
DEF_CAD = os.path.join(ROOT, 'path_generator', 'pcd', 'BONDING_FIXING_JIG_1015_mesh_0.1mm_no_magnet.pcd')
DEF_LABELS = os.path.join(ROOT, 'path_generator', 'work', 'assign_jig1015_01_nomag.npz')
DEF_META = os.path.join(ROOT, 'path_generator', 'work', 'brep_meta_jig1015_lin025.json')
DEF_MESH = os.path.join(ROOT, 'path_generator', 'work', 'brep_mesh_jig1015_lin025.npz')
SCAN_DIRS = [os.path.join(HERE, 'scans'), '~/Downloads/pcd']
PATH_DIRS = ['~/Downloads', os.path.join(ROOT, 'path_generator', 'path')]
VIEW_SCAN_MAX = 1_000_000      # 대시보드로 보낼 실측 점 수 상한 (넘으면 고르게 솎음)
SCALE_TOL = 0.015              # 지그 정합 배율이 1 에서 이보다 벗어나면 정합 실패 (Zivid 배율 오차는 0.4% 안팎, 다른 지그를 찍으면 수 %)
FIT_MIN = 0.90                 # 지그 범위 안 실측 중 CAD 1mm 안에 붙는 비율이 이보다 낮으면 정합 실패 (정상 99.7%, 다른 지그 80%)
STABLE_WARN_MM = 0.15          # 자세 불확실도(실측 반쪽 빼고 다시 맞춘 경로점 차이)가 이보다 크면 경고 — 합성 시험(국소 들뜸 포함)은 0.08 안팎

ap = argparse.ArgumentParser(description='스캔 정합 → 안경 부품 실제 위치 → 본딩 경로 CSV 보정')
ap.add_argument('--scan', default=None, help='실측 PCD (Zivid 카메라 좌표 mm). 생략하면 가장 최근 스캔')
ap.add_argument('--path', default=None, help='대시보드 경로 CSV (# frame=robot_base 또는 CAD). 생략하면 가장 최근 경로')
ap.add_argument('--cad', default=DEF_CAD, help='CAD 합성 PCD (x y z normal_x normal_y normal_z)')
ap.add_argument('--labels', default=DEF_LABELS, help='CAD PCD 의 점별 면 번호 (mesh_pcd.py 산출물)')
ap.add_argument('--meta', default=DEF_META, help='면 번호 → 부품 이름 (brep_meta_*.json)')
ap.add_argument('--out', default=None, help='결과 폴더 (기본 error_compensator/out/<경로>__<스캔>)')
ap.add_argument('--cad-points', type=int, default=2_500_000, help='CAD 에서 고르게 뽑아 쓸 점 수')
ap.add_argument('--cad-up', default='auto', help='CAD 위 방향 축 (+z, +y …, 기본 auto)')
ap.add_argument('--cad-surface', choices=('points', 'mesh'), default='points',
                help='정합·잔차의 CAD 면: points = CAD 점 표본(--cad-points)의 최근접점과 그 법선 (기존) · mesh = CAD 메시 면 위 가장 가까운 점 '
                     '(--mesh, GPU 만 — 표본을 몇 개 중 하나 뽑느냐에 따른 잡음이 없다. 2026-11-02 시험 중, README 8절)')
ap.add_argument('--mesh', default=DEF_MESH, help='(--cad-surface mesh) CAD 메시 (mesh_pcd.py 에 넣은 brep_mesh_*.npz)')
ap.add_argument('--voxel', type=float, default=0.5, help='지그 정합 ICP 에 쓸 스캔 복셀 mm')
ap.add_argument('--no-scale', action='store_true', help='지그 정합에서 배율은 고정 (회전·이동만)')
ap.add_argument('--rigid-only', action='store_true', help='국소 높이 보정 없이 부품 강체 보정만')
ap.add_argument('--all-parts', action='store_true', help='경로가 닿지 않는 부품도 전부 정합한다 (기본: 경로의 토출 점이 닿는 부품만 — jet 에서 부품별 정합 33초 → 8초)')
ap.add_argument('--figures', choices=('bg', 'fg', 'off'), default='bg',
                help='overview.png·path_h.png (matplotlib 약 6초): bg = 나머지를 다 쓰고 끝낸 뒤 따로 그림 (기본 — 대시보드는 끝나자마자 결과를 연다, '
                     '그림은 몇 초 뒤 생기고 오류는 figures.log) · fg = 끝나기 전에 그림 · off = 안 그림')
ap.add_argument('--stability', action='store_true', help='자세 불확실도 진단: 경로 부품의 실측을 반쪽씩 빼고 다시 맞춰 경로점이 얼마나 달라지는지 (jet 약 14초). '
                                                       '보정값에는 쓰이지 않고 경고·보고서에만 — 기본 끔')
ap.add_argument('--inplane', choices=('lock', 'free'), default='lock',
                help='lock = %s 는 판 안 방향(x·y·판 안 회전)을 지그 값으로 두고 높이·기울기만 맞춤 (기본, 2026-11-01 — 지그 홈에 끼워진 부품인데 '
                     '좁은 리브·랜드가 카메라에서 뭉개져 ICP 가 판 안으로 0.4~0.6mm 끌려갔다) · free = 전부 6자유도 (그 전 방식)' % ', '.join(sr.INPLANE_LOCK))
ap.add_argument('--local-mode', choices=('path', 'surface', 'bend'), default='path',
                help='자기 측정이 없는 경로점: path = 경로 방향 이웃 측정만 이어 받음(기존) · surface = 부품 면 전체(반경 --field-radius) 실측 잔차로 보간 (그늘 채움, 실측이 멀수록 0 으로 감쇠) · '
                     'bend = 부품 실측 전체로 매끈한 변위장(휨·들뜸)을 맞춰 모든 경로점에 벡터로 더함 + 자기 측정이 있는 곳은 남은 국소 잔차')
ap.add_argument('--bend-spacing', type=float, default=sr.BEND_SPACING_MM, help='(--local-mode bend) 변위장 격자 간격 mm')
ap.add_argument('--bend-smooth', type=float, default=sr.BEND_SMOOTH, help='(--local-mode bend) 휨 벌점 (클수록 매끈)')
ap.add_argument('--bend-comps', choices=('z', 'xyz'), default=sr.BEND_COMPS, help='(--local-mode bend) 변위 성분')
ap.add_argument('--bend-detail', action='store_true', help='(--local-mode bend) 경로 자리 실측이 변위장과 다른 만큼을 경로를 따라 매끈하게 더 더함 («휨 모델 + 경로 실측»)')
ap.add_argument('--bend-detail-sigma', type=float, default=sr.BEND_DETAIL_SIGMA, help='(--bend-detail) 경로를 따라 매끈하게 할 σ mm')
ap.add_argument('--dump', default=None, help='정합 결과(지그 좌표 실측·잔차·부품 위치)를 이 .npz 로 저장 (bend_eval.py 비교용)')
ap.add_argument('--field-radius', type=float, default=sr.FIELD_R_MM, help='(--local-mode surface) 면 보간에 쓸 실측 반경 mm')
ap.add_argument('--radius', type=float, default=sr.LOC_R_MM, help='국소 높이를 잴 경로점 둘레 반경 mm')
ap.add_argument('--tol', type=float, default=sr.TOL_MM, help='|국소 높이| 이하 = ok')
ap.add_argument('--limit', type=float, default=sr.LIMIT_MM, help='|국소 높이| 초과 = over (국소 보정 안 함, 확인 필요)')
ap.add_argument('--no-robot-check', action='store_true', help='보정 CSV 를 로봇 로더(path_preview_data)로 검사하지 않는다')
ap.add_argument('--robot-pkg', default=ROBOT_CFG, help='로봇 로더 검사에 쓸 fairino5_v6_moveit2_config (scripts/path_preview_data.py, config/path_preview.yaml) — 기본 %(default)s')
ap.add_argument('--view', action='store_true', help='open3d 창으로 결과 보기')
ap.add_argument('--force', action='store_true', help='정합 실패로 판정돼도 보정 CSV 를 쓴다 (진단용)')
args = ap.parse_args()
ROBOT_CFG = os.path.abspath(os.path.expanduser(args.robot_pkg))
t_start = time.time()

# ---------------------------------------------------------------- 입력
args.scan = args.scan or sr.latest_scan(SCAN_DIRS)
args.path = args.path or sr.latest_path_csv(PATH_DIRS)
if not args.scan: raise SystemExit('스캔 PCD 를 찾지 못했다 — --scan 으로 지정 (%s 에서 찾음)' % SCAN_DIRS)
if not args.path: raise SystemExit('경로 CSV 를 찾지 못했다 — --path 로 지정 (%s 에서 찾음)' % PATH_DIRS)
for k in ('scan', 'path', 'cad', 'labels', 'meta'):
    if not os.path.exists(getattr(args, k)):
        hint = ' (만드는 법: error_compensator/README.md «0.1mm CAD PCD»)' if k in ('cad', 'labels') else ''
        raise SystemExit('%s 파일이 없다: %s%s' % (k, getattr(args, k), hint))
stem = lambda p: os.path.splitext(os.path.basename(p))[0]
args.out = args.out or os.path.join(HERE, 'out', sr.out_name(args.path, args.scan, not args.rigid_only,
                                                             'bend_local' if args.local_mode == 'bend' and args.bend_detail else args.local_mode,
                                                             args.inplane))
os.makedirs(args.out, exist_ok=True)
log('스캔  %s (%s)' % (args.scan, time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(args.scan)))))
log('경로  %s (%s)' % (args.path, time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(args.path)))))

PATH_SHA = hashlib.sha256(open(args.path, 'rb').read()).hexdigest()   # 읽기 직전 — 로봇 승인이 «보정에 쓴 원본» 을 확인
path = sr.read_path_csv(args.path)
S, s0, vp, _ = sr.load_scan(args.scan)
cad = sr.load_cad(args.cad, args.labels, args.meta, args.cad_points, args.cad_up)
log('CAD  %s: %s 점 중 %d 개마다 1개 → %s 점, 위 = %s, 판 윗면 %.3f mm, 정합 단위 %s'
    % (os.path.basename(args.cad), format(cad['n_total'], ','), cad['step'], format(len(cad['P']), ','),
       np.round(cad['up'], 3).tolist(), cad['plate_top'], ', '.join(cad['zones'])))
log('실측 %s 점 · 경로 %d 행 (경로 %d 개, 토출 점 %d) · 좌표 %s'
    % (format(len(S), ','), len(path['P']), len(set(path['label'])), path['disp'].sum(), path['frame']))
log('최근접점 찾기: %s' % sr.nn_backend())
if args.cad_surface == 'mesh':
    if not sr.gpu():
        raise SystemExit('--cad-surface mesh 는 GPU(gpu_nn) 가 있어야 한다: %s' % sr.nn_backend())
    ms = sr.load_mesh(cad, args.mesh)
    log('CAD 면 = 메시 %s: 삼각형 %s 개 (꼭짓점 %s) — 정합·잔차를 점 표본이 아니라 면 위 가장 가까운 점으로'
        % (os.path.basename(args.mesh), format(len(ms['T']), ','), format(len(ms['V']), ',')))

# ---------------------------------------------------------------- ① ② ③ 정합
jig = sr.register_jig(cad, S, s0, vp, scale=not args.no_scale, voxel=args.voxel)
X = sr.apply(jig['T'], S)
only = None if args.all_parts else sr.path_zones(cad, path)          # 경로가 닿는 부품만 (나머지는 지그 값·skip)
log('부품별 정합 (설계 위치 → 실제 위치, 지그 좌표)%s'
    % ('' if only is None else ' — 경로가 닿는 부품 %s 만 (--all-parts 면 전부)' % ', '.join(cad['zones'][k] for k in only)))
M, zres = sr.register_zones(cad, X, jig['front'], only=only, lock=sr.INPLANE_LOCK if args.inplane == 'lock' else ())
res = sr.residual_field(cad, X, jig['front'], M)
flat, dome = sr.plate_flatness(cad, X, res)
if 'pv_mm' in flat:
    log('판 윗면 평면도: 잔차를 2차 곡면으로 맞추면 P-V %.2f mm (%+.2f ~ %+.2f), 곡면을 뺀 잔차 σ %.3f mm%s'
        % (flat['pv_mm'], flat['min_mm'], flat['max_mm'], flat['resid_sigma_mm'],
           ' → 판은 평평하므로 카메라 깊이 왜곡(돔). 국소 높이에 섞일 수 있다' if flat['pv_mm'] > 0.3 else ''))
# 정합 확인: 지그 범위(위에서 본 CAD 상자, 판 밑 ~ 부품 위) 안 실측 중 실제 위치 CAD 1mm 안에 붙는 비율 + 배율
_E, _u = sr.plane_basis(cad['up']), cad['up']
_qc, _hc = cad['P'] @ _E, cad['P'] @ _u
_inb = ((X @ _E >= _qc.min(0)) & (X @ _E <= _qc.max(0))).all(1) & (X @ _u > _hc.min() - 2) & (X @ _u < _hc.max() + 5)
fitness = float(np.mean(np.abs(np.nan_to_num(res['r'][_inb], nan=99)) < 1.0)) if _inb.any() else 0.0
failed = []
if abs(jig['scale'] - 1) > SCALE_TOL:
    failed.append('지그 정합 배율 %.4f — 1 에서 %.1f%% 벗어남 (한도 %.1f%%)' % (jig['scale'], 100 * abs(jig['scale'] - 1), 100 * SCALE_TOL))
if fitness < FIT_MIN:
    failed.append('지그 범위 실측 중 CAD 1mm 안에 붙는 점 %.0f%% (한도 %.0f%%)' % (100 * fitness, 100 * FIT_MIN))
log('정합 확인: 지그 범위 실측 %s 점 중 CAD 1mm 안 %.1f%% · 배율 %.5f · 판 안 상관 %.3f → %s'
    % (format(int(_inb.sum()), ','), 100 * fitness, jig['scale'], jig['coarse']['corr'], '실패' if failed else '정상'))
if failed:
    log('정합 실패: %s — 다른 지그를 찍었거나, 지그가 일부만 찍혔거나, 배경·이물이 많이 남은 스캔이다. %s'
        % (' · '.join(failed), '--force 라 보정 CSV 는 쓴다 (진단용)' if args.force else '보정 CSV 는 만들지 않는다 (진단 그림·보고서만)'))

# ---------------------------------------------------------------- ④ 경로 보정
if args.dump:
    np.savez_compressed(args.dump, X=X.astype(np.float32), r=res['r'].astype(np.float32), zone=res['zone'].astype(np.int16),
                        face=res['face'].astype(np.int32), n=res['n'].astype(np.float32), ok=res['ok'], front=jig['front'],
                        M=np.array([sr.to_mat(Mk) for Mk in M]), M_ident=np.array([Mk is sr.IDENT for Mk in M]),
                        scan=os.path.abspath(args.scan), path=os.path.abspath(args.path))
    log('정합 결과 저장: %s' % args.dump)
cor = sr.correct_path(cad, path, M, X, res, local=not args.rigid_only, r_loc=args.radius, tol=args.tol, limit=args.limit,
                      mode=args.local_mode, r_field=args.field_radius,
                      bend=dict(spacing=args.bend_spacing, smooth=args.bend_smooth, comps=args.bend_comps, detail=args.bend_detail,
                                detail_sigma=args.bend_detail_sigma))
R, t = path['R'], path['t']
P_rob = cor['P'] @ R.T + t
N_rob = cor['N'] @ R.T
s_new = sr.arc_s(cor['P'], path['label'], path['disp'])
disp = path['disp']
zn = cad['zones']
dome_path = dome(cor['P'][disp])
cnt = {c: int((cor['cls'][disp] == c).sum()) for c in sr.CLASSES}
rig = np.linalg.norm(cor['rigid'][disp], axis=1)
tot = np.linalg.norm(cor['P'][disp] - cor['P0'][disp], axis=1)
hz = cor['h_apply'][disp]
log('경로 보정: 토출 점 %d | 강체(부품 위치) 이동 평균 %.3f · 최대 %.3f mm | 국소 높이 %+.3f ~ %+.3f mm (적용) | 전체 이동 최대 %.3f mm'
    % (disp.sum(), rig.mean(), rig.max(), hz.min(), hz.max(), tot.max()))
log('  판정: ok %d · local %d · over %d · mismatch %d · no_scan %d   (|h| ≤ %.2f ok, ≤ %.2f local, 초과 over = 국소 보정 안 함)'
    % (cnt['ok'], cnt['local'], cnt['over'], cnt['mismatch'], cnt['no_scan'], args.tol, args.limit))
fld = disp & np.isfinite(cor['h_fld'])
surface = args.local_mode == 'surface' and not args.rigid_only
bendm = args.local_mode == 'bend' and not args.rigid_only
if bendm:
    for k, f in sorted(cor['bend_fit'].items()):
        bz = cor['bend'][disp & (cor['zone'] == k)]
        log('  변위장(bend%s, 격자 %.0fmm · 휨 벌점 %g · 성분 %s) %-20s 실측 %d 점 · 잔차 RMS %.3f → %.3f mm · 부품 위 최대 %.3f mm · 경로점 z %+.3f ~ %+.3f · 판 안 최대 %.3f mm'
            % (' + 경로 실측 σ%.0fmm' % args.bend_detail_sigma if args.bend_detail else '', f['spacing'], f['smooth'], f['comps'], zn[k], f['n'], f['rms_before'], f['rms_after'], f['max_mm'],
               (bz @ cad['up']).min(), (bz @ cad['up']).max(), np.linalg.norm(bz - np.outer(bz @ cad['up'], cad['up']), axis=1).max()))
if surface:
    log('  면 보간(surface, 반경 %.0fmm): 자기 측정 없는 점 %d 개 중 %d 개 채움 — h %+.3f ~ %+.3f mm · 신뢰 중앙 %.2f (낮을수록 0 으로 감쇠)'
        % (args.field_radius, int((disp & ~np.isfinite(cor['h_raw'])).sum()), int(fld.sum()),
           cor['h_fld'][fld].min() if fld.any() else 0, cor['h_fld'][fld].max() if fld.any() else 0,
           float(np.median(cor['fld_trust'][fld])) if fld.any() else 0))
# 경로가 있는 부품: 경로 위치의 판 돔 값, (--stability) 자세 불확실도(실측 반쪽 빼고 다시 맞춘 차이 — 진단만, 보정값에는 안 쓴다)
used = set(int(k) for k in np.unique(cor['zone'][disp]))
for k in sorted(used):
    mk = disp & (cor['zone'] == k)
    zres[k]['path_points'] = int(mk.sum())
    zres[k]['dome_at_path_mm'] = float(dome(cor['P'][mk]).mean())
    if args.stability and k and zres[k]['status'] == 'ok':
        stb = sr.pose_stability(cad, X, jig['front'], M, k, cor['P0'][mk],
                                dof=sr.inplane_lock_dof(cad['up']) if zres[k].get('inplane') == 'lock' else None)
        zres[k]['stability'] = stb
        worst = max(stb['halves'], key=lambda h_: h_['max_mm'])
        log('  %-22s 자세 불확실도: 실측 반쪽씩 빼고 다시 맞추면 경로점이 최대 %.3f mm (중앙 %.3f) 달라짐 — 가장 큰 것: %s 뺌 (회전 %.2f°)'
            % (zn[k], stb['max_mm'], stb['median_mm'], worst['drop'], worst['rot_deg']))

labels = []
for L in sorted(set(path['label'])):
    m = (path['label'] == L) & disp
    zc = np.bincount(cor['zone'][m], minlength=len(zn))
    c = {k: int((cor['cls'][m] == k).sum()) for k in sr.CLASSES}
    labels.append(dict(label=int(L), zone=zn[int(np.argmax(zc))], points=int(m.sum()),
                       length_before_mm=float(np.nansum(np.linalg.norm(np.diff(cor['P0'][m], axis=0), axis=1))),
                       length_after_mm=float(np.nansum(np.linalg.norm(np.diff(cor['P'][m], axis=0), axis=1))),
                       rigid_mean_mm=float(np.linalg.norm(cor['rigid'][m], axis=1).mean()),
                       rigid_max_mm=float(np.linalg.norm(cor['rigid'][m], axis=1).max()),
                       h_min_mm=float(cor['h_apply'][m].min()), h_max_mm=float(cor['h_apply'][m].max()),
                       h_raw_median_mm=float(np.nanmedian(cor['h_raw'][m])) if np.isfinite(cor['h_raw'][m]).any() else None,
                       mismatch_dz_mm=float(np.nanmedian(cor['axis_dz'][m])) if np.isfinite(cor['axis_dz'][m]).any() else None,
                       field_filled=int((m & fld).sum()),
                       move_max_mm=float(np.linalg.norm(cor['P'][m] - cor['P0'][m], axis=1).max()), **c))
warn = ['정합 실패 — %s. %s' % (' · '.join(failed), '보정 CSV 를 진단용으로 썼다 (--force) — 로봇에 쓰지 말 것' if args.force
                                 else '보정 CSV 를 만들지 않았다. 지그 전체가 찍힌 스캔인지, 맞는 지그(1015)인지 확인')] if failed else []
if not failed and jig['coarse']['corr'] < 0.8:
    warn.append('판 안 초기 정합 상관이 %.2f 로 낮다 — 결과 자세를 그림으로 확인할 것' % jig['coarse']['corr'])
for z in zres[1:]:
    if z['status'] == 'rejected': warn.append('%s: %s' % (z['name'], z['note']))
for k in sorted(used):
    if k and zres[k]['status'] != 'ok':
        warn.append('경로가 있는 부품 %s 는 부품별 정합이 안 됐다 (%s) — 지그 위치 그대로 씀' % (zn[k], zres[k].get('note', zres[k]['status'])))
    stb = zres[k].get('stability')
    if stb and stb['max_mm'] > STABLE_WARN_MM:
        worst = max(stb['halves'], key=lambda h_: h_['max_mm'])
        warn.append('%s 자세가 실측의 어느 반쪽을 쓰느냐에 따라 크게 바뀐다: 지그 좌표 %s 을 빼고(나머지 반만으로) 맞추면 회전 %.2f°, 경로점이 최대 %.2f mm '
                    '(중앙 %.2f) 달라짐 — 두 반쪽이 서로 다른 자세를 가리킨다(한쪽이 CAD 와 다르게 놓였거나 휨·들뜸, 또는 스캔 이상). '
                    '이 부품의 강체 보정값은 경로점에서 ±%.2f mm 정도 불확실'
                    % (zn[k], worst['drop'], worst['rot_deg'], worst['max_mm'], worst['median_mm'], stb['median_mm']))
if cnt['over']:
    bad = sorted(set(int(L) for L in path['label'][disp & (cor['cls'] == 'over')]))
    warn.append('국소 높이가 ±%.1fmm 를 넘는 점 %d 개 (경로 %s) — 부품이 들떴거나 스캔이 이상하다. 그 점은 강체 보정만 했다. 실행 전 확인'
                % (args.limit, cnt['over'], bad))
if cnt['mismatch']:
    mm_ = disp & (cor['cls'] == 'mismatch')
    bad = sorted(set(int(L) for L in path['label'][mm_]))
    dz = cor['axis_dz'][mm_]
    warn.append('니들 축 위에 실측은 있는데 CAD 면 높이와 맞지 않는 점 %d 개 (경로 %s, 실측이 경로점보다 중앙 %+.2f mm · %.0f%% 가 아래) — '
                '그 자리 실물 형상이 CAD 와 다르다(랜드가 안 보이고 아래 면이 보임, 들뜸·이물 등). %s. 실물 확인'
                % (mm_.sum(), bad, np.median(dz), 100 * np.mean(dz < 0),
                   '면 주변 실측으로 보간 (surface)' if surface else '이웃 측정이 없으면 강체 보정만'))
if cnt['no_scan']:
    ns_ = disp & (cor['cls'] == 'no_scan')
    bad = sorted(set(int(L) for L in path['label'][ns_]))
    if surface:
        nf = int((ns_ & fld).sum())
        warn.append('니들 축 위에 실측이 없는 점 %d 개 (경로 %s) — 카메라 그늘·가림. %d 개는 부품 면 주변(반경 %.0fmm) 실측으로 보간했고(신뢰가 낮으면 0 으로 감쇠), '
                    '나머지는 부품 강체 보정만' % (cnt['no_scan'], bad, nf, args.field_radius))
    else:
        warn.append('니들 축 위에 실측이 없는 점 %d 개 (경로 %s) — 카메라 그늘·가림. 그 점은 부품 강체 보정만 (이웃 측정이 가까우면 이어 받음)'
                    % (cnt['no_scan'], bad))
if 'pv_mm' in flat and flat['pv_mm'] > 0.3 and not args.rigid_only:
    warn.append('지그 판이 실측에서 P-V %.2fmm 휘어 보인다(판은 평평 → 카메라 깊이 왜곡). 경로 위치에서 돔 값 %+.2f ~ %+.2f mm — '
                '부품별 정합이 부품마다 평균 높이·기울기는 흡수하지만 남은 휨은 국소 높이에 섞인다'
                % (flat['pv_mm'], dome_path.min(), dome_path.max()))
for w in warn: log('경고: ' + w)

# ---------------------------------------------------------------- 저장
base = stem(args.path)
out_csv = os.path.join(args.out, base + '_corrected.csv')
zone_txt = ' '.join('%s(%+.3f,%+.3f,%+.3f mm, %.3f°%s)' % (zn[k], *zres[k]['shift_mm'], zres[k]['rot_deg'],
                                                           ', 판 안 고정' if zres[k].get('inplane') == 'lock' else '')
                    for k in sorted(used) if zres[k]['status'] == 'ok')
extra = ['corrected=%s %s  scan=%s  cad=%s  원본=%s'
         % (os.path.relpath(os.path.abspath(__file__), ROOT), time.strftime('%Y-%m-%d %H:%M'), os.path.basename(args.scan),
            os.path.basename(args.cad), os.path.abspath(args.path)),
         '보정: 지그 정합(판 RMS %.3fmm, 배율 %.5f) → 부품 실제 위치 %s → 국소 높이 %s (h %+.3f ~ %+.3f mm) | ok %d local %d over %d mismatch %d no_scan %d'
         % (jig['icp']['plate']['rms'], jig['scale'], zone_txt or '(없음)', '끔' if args.rigid_only else '법선 방향·' + args.local_mode,
            hz.min(), hz.max(), cnt['ok'], cnt['local'], cnt['over'], cnt['mismatch'], cnt['no_scan'])]
write_csv = not failed or args.force
if write_csv:
    sr.write_path_csv(out_csv, path, P_rob, N_rob, s_new, extra)
elif os.path.exists(out_csv):
    os.remove(out_csv)                       # 예전 실행의 보정 CSV 가 남아 있으면 지운다 (실패한 스캔과 섞이지 않게)
np.savetxt(os.path.join(args.out, 'T_scan_to_jig.txt'), sr.to_mat(jig['T']), fmt='%.9f',
           header='x_jig = M @ [x_scan, 1]  (upper-left 3x3 = s*R, s=%.6f), jig = CAD frame mm' % jig['scale'])
for z in zres[1:]:
    if z['status'] == 'ok':
        np.savetxt(os.path.join(args.out, 'T_part_%s.txt' % z['name']), np.array(z['T_cad_to_actual']), fmt='%.9f',
                   header='x_actual = M @ [x_cad, 1]  (%s: CAD design pose -> pose measured on the jig, jig/CAD frame mm)' % z['name'])
sr.write_pcd(os.path.join(args.out, 'scan_in_jig.pcd'), np.column_stack([X, res['r']]), ['x', 'y', 'z', 'dev'],
             notes=['scan %s aligned to jig CAD frame (%s)' % (os.path.basename(args.scan), os.path.basename(args.cad)),
                    'units: mm', 'dev: signed distance to CAD moved to measured part poses (mm), NaN = no CAD within %.0f mm' % sr.LOC_RMAX_MM])
with open(os.path.join(args.out, 'path_points.csv'), 'w', encoding='utf-8', newline='') as f:
    f.write('# CAD(지그) 좌표 mm | cad_* = 원래 경로점, new_* = 보정 경로점, rigid_* = 부품 실제 위치로 옮긴 양, '
            'h_raw = 둘레 실측 잔차 가중 중앙값, h = 경로를 따라 매끈하게, h_apply = 실제 더한 값(법선 방향), k = 쓴 실측 점 수, '
            'axis_dz = (mismatch) 니들 축 위 실측의 높이 − 경로점, dome = 그 자리 판 돔 값, '
            'h_field/k_field/field_trust = (surface 모드) 면 보간 값·점 수·신뢰, bend_* = (bend 모드) 부품 변위장 값\n')
    f.write('seq,label,type,zone,face,cad_x,cad_y,cad_z,new_x,new_y,new_z,rigid_dx,rigid_dy,rigid_dz,h_raw,h,h_apply,k,class,dome,axis_dz,'
            'h_field,k_field,field_trust,bend_dx,bend_dy,bend_dz\n')
    dm = dome(cor['P'])
    f3 = lambda v: ','.join('%.4f' % x for x in v)
    for i, r in enumerate(path['rows']):
        f.write(','.join([r[path['ci']['seq']], r[path['ci']['label']], path['type'][i], zn[cor['zone'][i]], '%d' % cor['face'][i],
                          f3(cor['P0'][i]), f3(cor['P'][i]), f3(cor['rigid'][i]),
                          '%.4f' % cor['h_raw'][i] if np.isfinite(cor['h_raw'][i]) else '',
                          '%.4f' % cor['h'][i], '%.4f' % cor['h_apply'][i], '%d' % cor['k'][i], cor['cls'][i], '%.4f' % dm[i],
                          '%.4f' % cor['axis_dz'][i] if np.isfinite(cor['axis_dz'][i]) else '',
                          '%.4f' % cor['h_fld'][i] if np.isfinite(cor['h_fld'][i]) else '',
                          '%d' % cor['k_fld'][i], '%.3f' % cor['fld_trust'][i], f3(cor['bend'][i])]) + '\n')

# 로봇 로더 검사: 현장 preview/execute 가 쓰는 path_preview_data.load_path 로 보정 CSV 를 그대로 읽어 본다
robot_check = None
if not args.no_robot_check and write_csv:
    try:
        import warnings, yaml
        sys.path.insert(0, os.path.join(ROBOT_CFG, 'scripts'))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            import path_preview_data as ppd
            from path_preview_orientation import DEFAULTS
        cfg = yaml.safe_load(open(os.path.join(ROBOT_CFG, 'config', 'path_preview.yaml'), encoding='utf-8'))['preview_path']['ros__parameters']
        st = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
        d = ppd.load_path(out_csv, '', cfg['csv_x_axis'], cfg['csv_z_axis'], st, cfg['csv_coordinate_mode'], None, None,
                          cfg.get('csv_to_base_yaw_deg', 0.0))
        robot_check = dict(ok=True, points=len(d['positions']), labels=len(d['available_labels']))
        log('로봇 로더 검사 통과: path_preview_data.load_path (%s, %s) — 점 %d, 경로 %d · %s'
            % (cfg['csv_coordinate_mode'], cfg['orientation_mode'], robot_check['points'], robot_check['labels'], ROBOT_CFG))
    except Exception as e:          # 로봇 패키지가 없는 PC 이거나 CSV 가 로더 검사에 걸림
        robot_check = dict(ok=False, error='%s: %s' % (type(e).__name__, e))
        log('로봇 로더 검사 실패/생략: %s' % robot_check['error'])

report = dict(
    created=time.strftime('%Y-%m-%d %H:%M:%S'), scan=os.path.abspath(args.scan), path=os.path.abspath(args.path),
    cad=os.path.abspath(args.cad), out_csv=out_csv if write_csv else None, failed=failed, fitness=fitness, frame=dict(kind=path['frame'], R=path['R'].tolist(), t=path['t'].tolist()),
    jig=dict(scale=jig['scale'], rotation_deg=jig['rotation_deg'], T_scan_to_jig=sr.to_mat(jig['T']).tolist(), cam_known=jig['cam_known'],
             coarse=jig['coarse'], plate_rms_mm=jig['icp']['plate']['rms'], all_rms_mm=jig['icp']['all']['rms']),
    plate_flatness=flat, dome_at_path_mm=[float(dome_path.min()), float(dome_path.max())] if disp.any() else None,
    zones=[{k: v for k, v in z.items()} for z in zres],
    path_summary=dict(points=int(disp.sum()), labels=len(labels), classes=cnt, rigid_mean_mm=float(rig.mean()), rigid_max_mm=float(rig.max()),
                      h_min_mm=float(hz.min()), h_max_mm=float(hz.max()), move_max_mm=float(tot.max()),
                      local=not args.rigid_only, local_mode=args.local_mode, inplane=args.inplane, cad_surface=args.cad_surface, radius_mm=args.radius, tol_mm=args.tol, limit_mm=args.limit,
                      smooth_mm=sr.SMOOTH_MM, field_radius_mm=args.field_radius, field_filled=int(fld.sum()),
                      field_trust_median=float(np.median(cor['fld_trust'][fld])) if fld.any() else None,
                      bend={zn[k]: f for k, f in cor['bend_fit'].items()} if bendm else None,
                      bend_dz_min_mm=float((cor['bend'][disp] @ cad['up']).min()) if bendm else None,
                      bend_dz_max_mm=float((cor['bend'][disp] @ cad['up']).max()) if bendm else None),
    labels=labels, warnings=warn, robot_check=robot_check, nn=sr.nn_backend(), time_s=time.time() - t_start)
json.dump(report, open(os.path.join(args.out, 'report.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- 그림
def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'):
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
            plt.rcParams['font.family'] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams['axes.unicode_minus'] = False
    E = sr.plane_basis(cad['up'])
    ax_lbl = ['CAD ' + 'xyz'[int(np.argmax(np.abs(E[:, i])))] for i in range(2)]
    Q = X @ E
    r = res['r']
    keep = np.isfinite(r)
    sub = np.flatnonzero(keep)[::max(1, keep.sum() // 250_000)]
    q0, q1 = cor['P0'] @ E, cor['P'] @ E
    lo, hi = q0[disp].min(0) - 6, q0[disp].max(0) + 6
    fig, axs = plt.subplots(2, 1, figsize=(15, 15), gridspec_kw=dict(height_ratios=[1.25, 1]))
    for a, zoom in zip(axs, (False, True)):
        s_ = sub if not zoom else sub[((Q[sub] >= lo) & (Q[sub] <= hi)).all(1)]
        sc = a.scatter(Q[s_, 0], Q[s_, 1], c=np.clip(r[s_], -0.5, 0.5), s=0.3 if not zoom else 1.2, cmap='coolwarm', vmin=-0.5, vmax=0.5,
                       rasterized=True)
        for L in sorted(set(path['label'])):
            m = (path['label'] == L) & disp
            a.plot(q0[m, 0], q0[m, 1], '-', color='k', lw=0.6, alpha=0.7)
            a.plot(q1[m, 0], q1[m, 1], '-', color='#00a08a', lw=1.0)
        if zoom:
            for c, col in (('local', '#e0a000'), ('over', '#d00000'), ('mismatch', '#ff00ff'), ('no_scan', '#888888')):
                m = disp & (cor['cls'] == c)
                if m.any(): a.plot(q1[m, 0], q1[m, 1], '.', color=col, ms=3, label='%s %d' % (c, m.sum()))
            k = np.flatnonzero(disp)[::25]
            sc_ = 20.0
            a.quiver(q0[k, 0], q0[k, 1], (q1[k, 0] - q0[k, 0]) * sc_, (q1[k, 1] - q0[k, 1]) * sc_, angles='xy', scale_units='xy',
                     scale=1, width=0.0016, color='#5b2a86')
            for L in sorted(set(path['label'])):
                m = np.flatnonzero((path['label'] == L) & disp)
                a.annotate(str(L), q1[m[0]], fontsize=8, color='#00695c')
            a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1])
            a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8,
                     title='점 = 판정 (ok 는 표시 안 함) · 보라 화살표 = 평면 이동 ×%g' % sc_, title_fontsize=8)
        a.set_aspect('equal'); a.set_xlabel(ax_lbl[0]); a.set_ylabel(ax_lbl[1])
    txt = ['배율 %.5f · 판 RMS %.3f mm · 판 휨 P-V %.2f mm' % (jig['scale'], jig['icp']['plate']['rms'], flat.get('pv_mm', np.nan))]
    for z in zres[1:]:
        if z['status'] == 'ok':
            txt.append('%s: (%+.2f, %+.2f, %+.2f) mm, %.2f°' % (z['name'], *z['shift_mm'], z['rot_deg']))
    axs[0].set_title(('[정합 실패 — %s]\n' % ' · '.join(failed) if failed else '') +
                     '실측(지그 좌표) 색 = 부품 실제 위치 CAD 대비 잔차 (파랑 −0.5 ~ 빨강 +0.5 mm) · 검정 = 원래 경로, 청록 = 보정 경로\n'
                     + ' | '.join(txt), fontsize=9)
    axs[1].set_title('경로 확대 — %s (번호 = label)' % os.path.basename(args.path), fontsize=9)
    fig.colorbar(sc, ax=axs, shrink=0.5, label='잔차 mm (+ = CAD 면 위)')
    fig.savefig(os.path.join(args.out, 'overview.png'), dpi=110, bbox_inches='tight')
    plt.close(fig)

    # 경로를 따라: 강체 이동 크기, 국소 높이 (측정·매끈·적용), 판 돔 값
    fig, axs = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    off, ticks = 0.0, []
    for L in sorted(set(path['label'])):
        m = np.flatnonzero((path['label'] == L) & disp)
        s = s_new[m] + off
        axs[0].plot(s, np.linalg.norm(cor['rigid'][m], axis=1), '-', color='#5b2a86', lw=1)
        axs[0].plot(s, np.einsum('ij,ij->i', cor['rigid'][m], cor['N'][m]), '-', color='#999', lw=0.8)
        axs[1].plot(s, cor['h_raw'][m], '.', color='#bbb', ms=2)
        axs[1].plot(s, cor['h'][m], '-', color='#00a08a', lw=1.2)
        axs[1].plot(s, cor['h_apply'][m], '-', color='#e0a000', lw=0.8)
        axs[1].plot(s, dome(cor['P'][m]) - np.median(dome(cor['P'][disp])), ':', color='#d00000', lw=0.8)
        ticks.append(((s[0] + s[-1]) / 2, str(L)))
        axs[0].axvline(s[-1] + 1.5, color='#ddd', lw=0.6); axs[1].axvline(s[-1] + 1.5, color='#ddd', lw=0.6)
        off = s[-1] + 3.0
    axs[0].set_ylabel('부품 위치 이동 mm\n(보라 = 크기, 회색 = 법선 성분)')
    for v in (args.tol, -args.tol): axs[1].axhline(v, color='#9c9', lw=0.6, ls='--')
    for v in (args.limit, -args.limit): axs[1].axhline(v, color='#c99', lw=0.6, ls='--')
    axs[1].set_ylabel('국소 높이 h mm\n(회색 점 = 측정, 청록 = 매끈, 주황 = 적용,\n빨강 점선 = 판 돔 값(중앙값 기준))')
    axs[1].set_xticks([p for p, _ in ticks]); axs[1].set_xticklabels([s for _, s in ticks], fontsize=8)
    axs[1].set_xlabel('경로 label (경로를 따라 이어 붙인 호 길이)')
    axs[0].set_title('경로를 따라 본 보정량 — %s' % os.path.basename(args.path), fontsize=10)
    fig.savefig(os.path.join(args.out, 'path_h.png'), dpi=110, bbox_inches='tight')
    plt.close(fig)


def figures_safe():
    try:
        figures()
    except ImportError as e:
        log('matplotlib 이 없어 그림 생략 (%s)' % e)


if args.figures == 'fg':
    figures_safe()


# ---------------------------------------------------------------- 보고서
def md():
    L = ['# 스캔 정합 · 경로 보정 결과', ''] + (['> **정합 실패 — %s.** %s' % (' · '.join(failed), '보정 CSV 는 진단용(--force) — 로봇에 쓰지 말 것.' if write_csv
                                                 else '보정 CSV 를 만들지 않았다. 지그 전체가 찍힌 스캔인지, 맞는 지그(1015)인지 확인.'), ''] if failed else []) + [
         '- 만든 때: %s · 걸린 시간 %.0f 초' % (report['created'], time.time() - t_start),
         '- 스캔: `%s`' % args.scan, '- 경로: `%s` (경로 %d 개, 토출 점 %d)' % (args.path, len(labels), disp.sum()),
         '- CAD: `%s`' % args.cad, '- 보정 경로: %s' % ('`%s`' % out_csv if write_csv else '만들지 않음 (정합 실패)'), '',
         '## 1. 지그 정합 (스캔 → 지그 좌표)', '',
         '| 항목 | 값 |', '|---|---|',
         '| 판 안 초기 회전 · 상관 | %.2f° · %.3f (다른 방향 대비 %.2f배) |' % (jig['coarse']['inplane_deg'], jig['coarse']['corr'], jig['coarse']['peak_ratio']),
         '| ICP 배율 | %.5f (%+.3f%%) |' % (jig['scale'], 100 * (jig['scale'] - 1)),
         '| 지그 판 RMS (점-면) | %.3f mm |' % jig['icp']['plate']['rms'],
         '| 지그 범위 실측 중 CAD 1mm 안 | %.1f%% (한도 %.0f%%) |' % (100 * fitness, 100 * FIT_MIN),
         '| 판 윗면 휨 (2차 곡면 P-V) | %s |' % ('%.2f mm (%+.2f ~ %+.2f), 잔차 σ %.3f mm' % (flat['pv_mm'], flat['min_mm'], flat['max_mm'], flat['resid_sigma_mm'])
                                              if 'pv_mm' in flat else '-'),
         '', '## 2. 부품 실제 위치 (설계 대비, 지그 좌표 mm)', '',
         '| 부품 | 상태 | 실측 점 | 중심 이동 (x, y, z) | 회전 ° | 부품 위 최대 변위 | RMS | 경로점 | 자세 불확실도 (최대/중앙) | 경로 위치 판 돔 값 |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for z in zres[1:]:
        stb = z.get('stability')
        tail = '%s | %s | %s |' % (z.get('path_points', '-'), '%.3f / %.3f' % (stb['max_mm'], stb['median_mm']) if stb else '-',
                                   '%+.2f' % z['dome_at_path_mm'] if 'dome_at_path_mm' in z else '-')
        if z['status'] == 'ok':
            L.append('| %s | ok%s | %d | (%+.3f, %+.3f, %+.3f) | %.3f | %.3f | %.3f | ' % (z['name'], ' · 판 안 고정' if z.get('inplane') == 'lock' else '',
                                                                                     z['n'], *z['shift_mm'], z['rot_deg'], z['max_disp_mm'], z['rms_mm']) + tail)
        else:
            L.append('| %s | %s | %d | - | - | - | %s | ' % (z['name'], z['status'], z['n'], z.get('note', '')) + tail)
    L += ['', '- 자세 불확실도 = 그 부품 실측을 판 평면 주축으로 반씩 나눠 한쪽 반(4가지)을 빼고 다시 맞췄을 때 경로점이 달라지는 양. '
          '실측이 CAD 와 고르게 맞으면 0.0x mm (국소 들뜸을 넣은 합성 시험 0.08), %.2f mm 넘으면 경고. %s' % (STABLE_WARN_MM,
          '' if args.stability else '이번 실행은 진단을 끔 (`--stability` / 대시보드 «자세 불확실도 진단», 약 14초) — 보정값과는 무관.'),
          '- 판 돔 값 = 지그 판 윗면 실측 휨(2차 곡면)을 그 자리에서 읽은 값. 판은 평평하므로 카메라 깊이 왜곡 — 부품 z 이동에 섞여 있을 수 있다.',
          '- 판 안 고정 = 판 안 방향(x·y·판 안 회전)은 지그 값 그대로, 높이·기울기만 실측으로 맞춤 (`--inplane %s`; 커버 리어 — 좁은 리브·랜드가 카메라에서 뭉개져 '
          '6자유도 ICP 는 판 안으로 바깥쪽 0.4~0.6mm 끌려갔다, README 10절). 중심 이동의 x·y 는 기울기로 생기는 몫뿐이다.' % args.inplane]
    L += ['', '## 3. 경로 보정', '',
          '- 강체(부품 실제 위치) 이동: 평균 %.3f · 최대 %.3f mm' % (rig.mean(), rig.max()),
          '- 국소 높이 (법선 방향, 반경 %.1fmm 실측 잔차의 가중 중앙값을 경로를 따라 σ %.1fmm 로 매끈하게): %s'
          % (args.radius, sr.SMOOTH_MM, '끔 (--rigid-only)' if args.rigid_only else '적용 %+.3f ~ %+.3f mm' % (hz.min(), hz.max())),
          '- 자기 측정이 없는 점 처리 모드: %s' % ('끔 (--rigid-only)' if args.rigid_only else
          'surface — 부품 면 주변(반경 %.0fmm) 실측 잔차로 보간, %d 개 채움 (신뢰 중앙 %s; 실측이 멀수록 0 으로 감쇠)'
          % (args.field_radius, int(fld.sum()), '%.2f' % np.median(cor['fld_trust'][fld]) if fld.any() else '-') if surface
          else 'bend — 부품 실측 전체로 매끈한 변위장(휨·들뜸, 격자 %.0fmm·성분 %s)을 맞춰 모든 경로점에 벡터로 더함%s'
          % (args.bend_spacing, args.bend_comps, ' + 경로 자리 실측이 변위장과 다른 만큼(경로를 따라 σ %.0fmm)' % args.bend_detail_sigma if args.bend_detail else '')
          if bendm else 'path — 경로 방향 이웃 측정만 이어 받음 (기존)'),
          '- 판정: ok %d · local %d · over %d · mismatch %d · no_scan %d (ok ≤ %.2f < local ≤ %.2f < over)'
          % (cnt['ok'], cnt['local'], cnt['over'], cnt['mismatch'], cnt['no_scan'], args.tol, args.limit),
          '  - ok·local·over: 경로점 둘레(반경 %.1fmm)에 같은 부품·비슷한 방향 면의 실측이 있어 국소 높이를 잼' % args.radius,
          '  - mismatch: 니들 축 위에 실측은 있지만 CAD 면 높이와 안 맞음 (실물 형상이 CAD 와 다름) · no_scan: 니들 축 위에 실측 없음 (그늘·가림)',
          '  - mismatch·no_scan 점은 %s' % ('부품 면 주변 실측으로 보간하고(h_field × 신뢰), 그것도 없으면 부품 강체 보정만 (surface)' if surface
                                            else '경로를 따라 가까운 측정이 있으면 그 h 를 이어 받고, 없으면 부품 강체 보정만'),
          '- 보정 전후 최대 이동: %.3f mm' % tot.max(), '',
          '| label | 부품 | 점 | 강체 평균/최대 | 국소 h 범위 | 최대 이동 | ok | local | over | mismatch (실측 높이차) | no_scan |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for d in labels:
        L.append('| %d | %s | %d | %.3f / %.3f | %+.3f ~ %+.3f | %.3f | %d | %d | %d | %d%s | %d |' % (
            d['label'], d['zone'], d['points'], d['rigid_mean_mm'], d['rigid_max_mm'], d['h_min_mm'], d['h_max_mm'], d['move_max_mm'],
            d['ok'], d['local'], d['over'], d['mismatch'], ' (%+.2f)' % d['mismatch_dz_mm'] if d['mismatch_dz_mm'] is not None else '',
            d['no_scan']))
    L += ['', '## 4. 확인할 것', '']
    L += ['- ' + w for w in warn] or ['- 없음']
    L += ['- 지그는 로봇 위 설계 자리(경로 CSV 첫 줄 R·t)에 정확히 놓였다고 본다 — 카메라-로봇 보정(tf_config 의 zivid_optical_frame)이 아직 없어 '
          '지그 자체의 배치 오차는 이 보정에 들어 있지 않다.']
    if robot_check:
        L.append('- 로봇 로더 검사: %s' % ('통과 (점 %d, 경로 %d)' % (robot_check['points'], robot_check['labels']) if robot_check['ok']
                                         else '실패/생략 — ' + robot_check['error']))
    L += ['', '## 5. 파일', ''] + (['- `%s_corrected.csv` — 로봇 CSV (원본과 같은 행·좌표계, x·y·z·n·s_mm 만 바뀜)' % base] if write_csv else []) + [
          '- `path_points.csv` — 경로점마다 보정 전후(CAD 좌표)·강체 이동·국소 높이·판정',
          '- `T_scan_to_jig.txt`, `T_part_<부품>.txt` — 4x4 변환', '- `scan_in_jig.pcd` — 지그 좌표 실측 + 잔차(dev)',
          '- `overview.png`, `path_h.png` — 그림']
    open(os.path.join(args.out, 'report.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')


md()


# ---------------------------------------------------------------- 대시보드 데이터 (error_compensator/dashboard.py)
def clean(o):
    """JSON 으로 쓸 수 있게: numpy → 파이썬, NaN/inf → None."""
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.ndarray): return clean(o.tolist())
    if isinstance(o, (np.floating, float)): return round(float(o), 5) if np.isfinite(o) else None
    if isinstance(o, (np.integer, np.bool_)): return o.item()
    return o


def viewer():
    """viewer_scan.bin = 지그 좌표 실측 (x, y, z, 잔차) float32 · viewer.json = 나머지 (경로점 보정 전후·판정, 부품 자세, 요약)."""
    good = np.flatnonzero(np.isfinite(X).all(1))
    stride = max(1, int(np.ceil(len(good) / VIEW_SCAN_MAX)))
    sel = good[::stride]
    np.column_stack([X[sel], res['r'][sel]]).astype('<f4').tofile(os.path.join(args.out, 'viewer_scan.bin'))
    note = next((n for n in cad['notes'] if 'synthetic' in n), '')
    ex = re.search(r'excluded parts: (\S+)', note)
    msh = re.search(r'\((brep_mesh_\S+?\.npz)\)', note)
    ci = path['ci']
    d = dict(version=1, created=report['created'], name=os.path.basename(os.path.normpath(args.out)),
             inputs=dict(scan=os.path.abspath(args.scan), path=os.path.abspath(args.path), cad=os.path.abspath(args.cad),
                         path_sha256=PATH_SHA if hashlib.sha256(open(args.path, 'rb').read()).hexdigest() == PATH_SHA else None),   # 보정 중에 바뀌면 None (승인 거절)
             options=dict(local=not args.rigid_only, local_mode=args.local_mode, field_radius=args.field_radius, bend_spacing=args.bend_spacing,
                          bend_smooth=args.bend_smooth, bend_comps=args.bend_comps, bend_detail=args.bend_detail,
                          radius=args.radius, tol=args.tol, limit=args.limit, no_scale=args.no_scale, all_parts=args.all_parts, stability=args.stability,
                          inplane=args.inplane, cad_surface=args.cad_surface),
             frame=report['frame'], up=cad['up'], plate_top=cad['plate_top'],
             cad=dict(mesh=msh.group(1) if msh else None, excluded=ex.group(1).split(',') if ex else []),
             jig=report['jig'], flat=flat, zones=zres, summary=report['path_summary'], labels=labels, warnings=warn,
             robot_check=robot_check, classes=list(sr.CLASSES), failed=failed, fitness=fitness,
             path=dict(seq=[int(r[ci['seq']]) for r in path['rows']], label=path['label'], type=list(path['type']), disp=disp.astype(int),
                       P0=cor['P0'], P=cor['P'], N=cor['N'], robot=P_rob, zone=[zn[k] for k in cor['zone']], face=cor['face'],
                       cls=list(cor['cls']), h_raw=cor['h_raw'], h=cor['h'], h_apply=cor['h_apply'], k=cor['k'], axis_dz=cor['axis_dz'],
                       dome=dome(cor['P']), rigid=cor['rigid'], h_fld=cor['h_fld'], k_fld=cor['k_fld'], fld_trust=cor['fld_trust'], bend=cor['bend']),
             scan=dict(file='viewer_scan.bin', n=int(len(sel)), stride=stride, n_total=int(len(X)), fields=['x', 'y', 'z', 'dev']),
             files=dict(csv=os.path.basename(out_csv) if write_csv else None, report='report.md', report_json='report.json', points='path_points.csv',
                        overview='overview.png', path_h='path_h.png', pcd='scan_in_jig.pcd'))
    json.dump(clean(d), open(os.path.join(args.out, 'viewer.json'), 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)


viewer()
log('저장: %s' % args.out)
if args.figures == 'bg':
    # 따로 그린다: fork 한 자식이 stdout 을 figures.log 로 돌려(대시보드가 기다리는 파이프를 붙잡지 않게) 그리고 끝낸다 — 이 프로세스는 바로 끝남.
    # 자식은 GPU 를 안 쓴다 (warp 는 부모에서 이미 끝남). 2026-11-02 jet: 끝나는 시점이 약 6초 앞당겨짐
    sys.stdout.flush(); sys.stderr.flush()
    if os.fork() == 0:
        try:
            fd = os.open(os.path.join(args.out, 'figures.log'), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            os.dup2(fd, 1); os.dup2(fd, 2)
            figures_safe()
            log('그림 끝')
        except BaseException:
            import traceback; traceback.print_exc()
        finally:
            sys.stdout.flush(); sys.stderr.flush()
            os._exit(0)
    log('그림(overview.png·path_h.png)은 따로 그리는 중 — 몇 초 뒤 생김 (figures.log)')
log('보정 경로 CSV: %s' % (out_csv if write_csv else '만들지 않음 (정합 실패 — 보고서·그림·3D 로 원인 확인)'))
if failed and not args.force:
    sys.exit(2)

# ---------------------------------------------------------------- 보기 창
if args.view:
    try:
        import open3d as o3d
    except ImportError:
        raise SystemExit('open3d 가 없어 창을 못 띄운다 (pip install open3d). scan_in_jig.pcd 와 그림으로 확인')
    V3 = o3d.utility.Vector3dVector
    t_ = np.clip((np.nan_to_num(res['r']) + 0.5) / 1.0, 0, 1)
    col = np.stack([t_, 1 - np.abs(2 * t_ - 1) * 0.6, 1 - t_], 1)
    col[~np.isfinite(res['r'])] = [0.5, 0.5, 0.5]
    pc = o3d.geometry.PointCloud(V3(X)); pc.colors = V3(col)
    geoms = [pc]
    for P_, c in ((cor['P0'], [1, 0, 1]), (cor['P'], [0, 0.75, 1])):
        seg = np.flatnonzero((path['label'][:-1] == path['label'][1:]) & disp[:-1] & disp[1:])
        ls = o3d.geometry.LineSet(V3(P_), o3d.utility.Vector2iVector(np.c_[seg, seg + 1]))
        ls.paint_uniform_color(c)
        geoms.append(ls)
    o3d.visualization.draw_geometries(geoms, window_name='실측(잔차 색) · 원래 경로(자홍) · 보정 경로(청록) — 지그 좌표')
