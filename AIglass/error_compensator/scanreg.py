# -*- coding: utf-8 -*-
"""실측(Zivid) 스캔 ↔ 지그 CAD 정합과 본딩 경로 보정 — pac/paintpath 의 scan(register·judge·correct)을 이 프로젝트에 맞게 옮긴 것.

흐름 (scan_correct.py 가 차례로 부른다)
  ① 지그 정합 (register_jig)   판 윗면 RANSAC → 위에서 본 높이 지도 FFT 상관(판 안 회전·이동) → 점-면 ICP.
                                 ICP 는 처음엔 카메라를 향한 CAD 전체, 마지막은 지그 판만 (안경 부품이 틀어져 있어도 지그 좌표는 흔들리지 않게).
                                 = 예전 ws/align/align_test.py ①~③ (ws 는 2026-10-29 삭제, git fab9a5c 에 있음). ICP 는 pac register.icp 의 Tukey 가중 + 약한 방향 잘라내기 + 접선 거리 제한.
  ② 부품별 정합 (register_zones) 안경 부품(커버 리어·좌우 템플·좌우 스피커 묶음)마다 그 CAD 만으로 강체 ICP → M (설계 위치 → 실제 위치, 지그 좌표)
                                 scan_correct 는 경로가 닿는 부품만 (path_zones — 경로마다 부품이 하나뿐이라 나머지는 시간만 쓴다; --all-parts 면 전부).
                                 = pac register ② 국소 정합(조립 오차). 정보가 없는 방향은 풀지 않고 지그 값 그대로.
                                 INPLANE_LOCK 부품(커버 리어)은 판 안 방향을 지그 값으로 두고 높이·기울기만 푼다 (scan_correct --inplane, 2026-11-01).
  ③ 잔차 (residual_field)      실측 점 → 실제 위치로 옮긴 CAD 면까지 부호 거리 (+ = CAD 면 바깥/위) = pac register ③ 변형.
  ④ 경로 보정 (correct_path)   경로점 p → M·p (부품 실제 위치), 그 둘레 실측 잔차의 가중 중앙값 h 를 경로를 따라 매끈하게 해서 법선 방향으로 더한다.
                                 판정(pac judge 의 standard/limit): ok |h| ≤ tol · local tol < |h| ≤ limit · over |h| > limit (국소 보정 안 함)
                                 · no_scan 둘레에 쓸 실측 점이 없음 (카메라 그늘 등 — 부품 강체 보정만, 이웃 값이 있으면 이어 받음)
                                 mode='surface' (면 전체 보간): 자기 측정이 없는 점을 경로 방향 이웃만이 아니라 부품 면 위 반경 FIELD_R_MM 의
                                 실측 잔차(거리 가중 중앙값)로 채운다 — 강체 정합이 남긴 잔차 = 휨·들뜸이므로, CAD 면을 실측에 맞춰 휜 높이장을
                                 읽는 것과 같다. 가장 가까운 실측까지의 거리로 신뢰도를 매겨 멀수록 0(강체만)으로 줄인다. 판정 이름은 그대로.
좌표: CAD = 지그 좌표 (STEP 그대로. 1015 는 Z 위, 원점 = 지그 판 바닥면 중앙, mm). 경로 CSV 는 «로봇 = R·CAD + t» (첫 줄 # frame=).
변환 표기: 닮음 변환 T = (s, R, t), x' = s·R·x + t.  T_scan = 스캔 → 지그(CAD),  M[부품] = 설계 위치 → 실제 위치 (지그 좌표).
"""
import os, re, json, time
import numpy as np
from numpy.lib import recfunctions as rfn
from scipy.spatial import cKDTree
import scipy.fft as sfft
_GPU = []                         # 최근접점·ICP 를 Orin GPU 로 (gpu_nn — Warp, SSD 에 깐 것). 처음 쓸 때 불러온다 (대시보드 서버는 scanreg 만 읽고 GPU 는 안 씀)

PLATE = 'BONDING_FIXING_JIG_PLATE'
JIG = 'JIG'                       # 지그 판 영역 이름 (부품별 정합 안 함 = 기준)
GLASS_PARTS = ('AG_COVER_REAR', 'AG_TEMPLE_LOWER_LEFT', 'AG_TEMPLE_LOWER_RIGHT')
WORK_DIST = 770.0                 # 카메라 위치를 모를 때 판에서 이만큼 위에 있다고 본다 (Zivid 작업 거리 mm)
UNIT_MM = {'mm': 1.0, 'cm': 10.0, 'm': 1000.0, 'um': 1e-3}

WEAK_RATIO = 1e-3                 # ICP 정보 행렬 고유값 / 최댓값 이 이보다 작은 방향은 풀지 않는다 (pac register)
ICP_STOP_ROT = 1e-5               # ICP 한 반복의 회전(rad)·배율 변화가 이보다 작고 이동이 ICP_STOP_MM 보다 작으면 수렴으로 본다
ICP_STOP_MM = 1e-3                #   (0.1mm 공차 대비 충분히 작다. 2e-6/2e-4 였을 때는 단계마다 상한 40회까지 돌았다 — jet 측정: 경로점 차이 ≤0.02mm, 반복 −26%)
MESH_ICP_ITERS = 150              # (--cad-surface mesh) ICP 단계마다 반복 상한 — 면 위 가장 가까운 점은 연속으로 움직여 점 표본보다 천천히 수렴한다
                                  #   (템플: 점 18회, 메시 35~62회. 상한 40 이면 0.02 mm 덜 간 자리에서 멈췄다 — 2026-11-02)
LOCAL_MIN_PTS = 300               # 부품별 정합에 필요한 실측 점 수 (pac register)
ZONE_ASSIGN_MM = 3.0              # 실측 점을 이 거리 안의 가장 가까운 CAD 부품에 배정
ZONE_SCHED = (3.0, 1.5, 0.8, 0.5)  # 부품별 ICP 대응 거리 단계 (마지막은 잡음 수준 — 국소 변형이 강체 값으로 새지 않게)
ZONE_MAX_ROT_DEG = 5.0            # 부품별 정합이 이보다 크게 돌거나
ZONE_MAX_SHIFT_MM = 5.0           # 이보다 크게 옮기면 잘못 맞은 것으로 보고 버린다 (지그 값 사용 + 경고)
INPLANE_LOCK = ('AG_COVER_REAR',)  # 부품별 정합에서 판 안 방향(이동 2 · 판 법선 둘레 회전 1)은 지그 값으로 두고 높이·기울기만 맞출 부품 (scan_correct --inplane lock, 기본)
                                   #   커버 리어는 지그 홈에 끼워져 판 안으로는 거의 안 움직이는데, 경로 옆 0.7mm 리브·1~2mm 랜드가 카메라에서 둥글게 뭉개져
                                   #   점-면 ICP 가 판 안으로 바깥(+y, 안경 윗변 쪽) 0.4~0.6mm 끌려갔다 — 스캔 8장 모두 같은 쪽 (2026-11-01, README 10절)

LOC_R_MM = 1.0                    # 경로점 둘레 이 반경 안 실측 점의 잔차로 국소 높이를 잰다
LOC_DEG = 35.0                    # 그 실측 점이 붙은 CAD 면의 법선이 경로 법선과 이 각 안일 때만 (벽·옆면 점 제외)
LOC_RMAX_MM = 4.0                 # |잔차| 가 이보다 큰 점은 다른 면에 잘못 붙은 점으로 보고 뺀다
LOC_MIN_PTS = 8                   # 쓸 수 있는 실측 점이 이보다 적으면 그 경로점은 자기 측정 없음
AXIS_R_MM = 0.5                   # 자기 측정이 없을 때: 니들 축(법선) 둘레 이 반경 안에
AXIS_H_MM = 5.0                   #   축 방향 ±이 거리 안 실측이 있으면 «mismatch» (실측은 있는데 CAD 높이와 다름), 없으면 «no_scan»
SMOOTH_MM = 1.5                   # 경로를 따라 국소 높이를 이 σ(호 길이 mm)로 매끈하게
SMOOTH_PRIOR = 0.05               # 매끈하게 할 때 0(보정 없음)에 주는 가중 — 측정에서 멀어지면 0 으로 줄어든다
FIELD_R_MM = 8.0                  # (mode=surface) 자기 측정이 없는 경로점: 부품 면 위 이 반경 안 실측 잔차로 보간
FIELD_SOFT_MM = 4.0               #   보간 신뢰 = exp(−½((가장 가까운 실측 거리 − r_loc)/이 값)²) — 실측이 멀수록 0(강체만)으로
# (mode=bend) 부품 변위장 — 2026-10-29 bend_eval.py (path1, 커버 리어, 스캔 12장·부품 2개): 같은 배치 한 장씩 16쌍의 보정 경로점 차 p95
#   경로 주변(path) 0.35 · 강체만 0.24 · bend z/15mm/10 0.21 mm. 경로 자리 h 는 대부분 3mm 안에서 바뀌는 짧은 무늬(같은 배치에서 반복 — 모서리 근처 카메라
#   효과나 국소 형상으로 보임)라 국소 잔차는 더하지 않는다. 라벨 하나가 통째로 실측이 없으면 랜드 실측보다 약 +0.08mm 높게 본다 (노즐이 뜨는 쪽)
BEND_SPACING_MM = 15.0            #   격자 간격 (판 평면 mm) — 안경테 휨·끝 들뜸 같은 긴 파장만, 잡음·국소 형상은 못 따라가게
BEND_SMOOTH = 10.0                #   2차 미분(휨) 벌점 — 데이터 점 수/격자 수 에 곱한다 (클수록 매끈)
BEND_COMPS = 'z'                  #   변위 성분: z = 위아래만 (들뜸·휨), xyz = 판 안 방향까지
BEND_DETAIL = False               #   True 면 변위장을 뺀 국소 잔차(자기 측정이 있는 곳)를 경로를 따라 매끈하게 더 더한다 (σ 1.5mm 면 반복성 p95 0.35 로 나빠짐)
BEND_DETAIL_SIGMA = 10.0          #   그 국소 잔차를 경로를 따라 이 σ(mm)로 — 3mm 안 짧은 무늬는 버리고 경로 단위로 어긋난 것만
                                  #   (가리기 시험 긴 파장 |차| 중앙 0.086 — 가장 정확, 반복성 p95 0.28). 옆 경로로 넘겨 주면(3D 거리) 오히려 나빠졌다
TOL_MM = 0.10                     # |h| ≤ tol = ok (CAD 강체 보정과 같음)
LIMIT_MM = 1.0                    # |h| > limit = over (국소 보정하지 않음 — 부품 들뜸·스캔 이상인지 확인)
CLASSES = ('ok', 'local', 'over', 'mismatch', 'no_scan')

_T0 = time.time()


def gpu():
    """쓸 수 있는 gpu_nn 모듈, 없으면 None (라이브러리·GPU 없음, AIGLASS_GPU=0)."""
    if not _GPU:
        try:
            import gpu_nn
            _GPU.append(gpu_nn if gpu_nn.available() else None)
        except Exception:
            _GPU.append(None)
    return _GPU[0]


def nn_index(P):
    """최근접점 색인 (k=1) — GPU(gpu_nn) 를 쓸 수 있으면 GPU, 아니면 cKDTree. 둘 다 .query(X, distance_upper_bound=…, workers=…) → (dd, j), 같은 답.
    jet 측정 (2026-11-02): ICP·부품 배정·잔차의 KD-tree 만들기+찾기 약 15초가 GPU 로 1초 안팎."""
    return gpu().NN(P) if gpu() else cKDTree(P)


def nn_backend():
    if gpu():
        return gpu().describe()
    try:
        import gpu_nn
        return gpu_nn.describe()
    except Exception as e:
        return 'CPU (cKDTree — gpu_nn 못 읽음: %s)' % e


def log(*a):
    print('[%5.1fs]' % (time.time() - _T0), *a, flush=True)


# ---------------------------------------------------------------- PCD (align_test 와 같음)
def read_pcd(path):
    """(헤더 dict, 주석 목록, 구조화 배열). binary 는 memmap 이라 1GB 파일도 필요한 만큼만 읽는다."""
    hdr, notes = {}, []
    with open(path, 'rb') as f:
        while 'DATA' not in hdr:
            line = f.readline()
            if not line:
                raise ValueError('%s: PCD 헤더에 DATA 줄이 없다' % path)
            s = line.decode('utf-8', 'ignore').strip()
            if s.startswith('#'): notes.append(s[1:].strip())
            elif s: k, *v = s.split(); hdr[k.upper()] = v
        off = f.tell()
    n = int(hdr['POINTS'][0])
    cnt = [int(c) for c in hdr.get('COUNT', ['1'] * len(hdr['FIELDS']))]
    dt = np.dtype([(nm if nm != '_' else '_pad%d' % i, '<%s%s' % (t.lower(), s), (c,) if c > 1 else ())
                   for i, (nm, s, t, c) in enumerate(zip(hdr['FIELDS'], hdr['SIZE'], hdr['TYPE'], cnt))])
    kind = hdr['DATA'][0].lower()
    if kind == 'binary':
        a = np.memmap(path, dt, 'r', offset=off, shape=(n,))
    elif kind == 'ascii':
        with open(path, 'rb') as f:
            f.seek(off)
            a = rfn.unstructured_to_structured(np.loadtxt(f, ndmin=2), dt)
    else:
        raise ValueError('%s: DATA %s 는 지원하지 않는다 (binary / ascii 만)' % (path, kind))
    return hdr, notes, a


def cols(a, names):
    return np.stack([np.asarray(a[k], np.float64) for k in names], 1)


def write_pcd(path, data, names, notes=()):
    head = '# .PCD v0.7 - Point Cloud Data file format\n' + ''.join('# %s\n' % s for s in notes)
    k = len(names)
    head += ('VERSION 0.7\nFIELDS %s\nSIZE %s\nTYPE %s\nCOUNT %s\nWIDTH %d\nHEIGHT 1\n'
             'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n') % (
        ' '.join(names), ' '.join(['4'] * k), ' '.join(['F'] * k), ' '.join(['1'] * k), len(data), len(data))
    with open(path, 'wb') as f:
        f.write(head.encode('utf-8'))
        f.write(np.ascontiguousarray(data, '<f4').tobytes())


# ---------------------------------------------------------------- 닮음 변환 (s, R, t):  x' = s·R·x + t
IDENT = (1.0, np.eye(3), np.zeros(3))


def apply(T, P):
    s, R, t = T
    return s * np.asarray(P) @ R.T + t


def compose(A, B):
    """A∘B — B 를 먼저, 그다음 A."""
    sa, Ra, ta = A; sb, Rb, tb = B
    return sa * sb, Ra @ Rb, sa * Ra @ tb + ta


def inverse(T):
    s, R, t = T
    return 1 / s, R.T, -(R.T @ t) / s


def to_mat(T):
    s, R, t = T
    M = np.eye(4); M[:3, :3] = s * R; M[:3, 3] = t
    return M


def from_mat(M):
    M = np.asarray(M, float)
    s = float(np.cbrt(np.linalg.det(M[:3, :3])))
    return s, M[:3, :3] / s, M[:3, 3].copy()


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def rot_between(a, b):
    """단위벡터 a 를 b 로 돌리는 최소 회전."""
    v, c = np.cross(a, b), a @ b
    if c < -1 + 1e-9:
        p = np.eye(3)[np.argmin(np.abs(a))]
        return rodrigues(np.pi * np.cross(a, p) / np.linalg.norm(np.cross(a, p)))
    K = skew(v)
    return np.eye(3) + K + K @ K / (1 + c)


def rot_angle_axis(R):
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return float(ang), ax / max(np.linalg.norm(ax), 1e-12)


def plane_basis(u):
    """u 에 수직인 정규직교 두 축 (3x2)."""
    a = np.eye(3)[np.argmin(np.abs(u))]
    e1 = a - (a @ u) * u; e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(u, e1)], 1)


def rot2(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


# ---------------------------------------------------------------- 점군 도구
def voxel_down(P, v):
    """복셀마다 평균 한 점."""
    k = np.floor((P - P.min(0)) / v).astype(np.int64)
    dim = k.max(0) + 1
    _, inv, cnt = np.unique((k[:, 0] * dim[1] + k[:, 1]) * dim[2] + k[:, 2], return_inverse=True, return_counts=True)
    inv = inv.ravel()
    return np.stack([np.bincount(inv, P[:, i]) for i in range(3)], 1) / cnt[:, None]


def ransac_plane(P, thr, rng, iters=500):
    """가장 많은 점을 지나는 평면 (법선 n, 평면 위 한 점 p, 인라이어 마스크)."""
    best, n, p = -1, None, None
    for _ in range(iters):
        a, b, c = P[rng.integers(0, len(P), 3)]
        m = np.cross(b - a, c - a); ln = np.linalg.norm(m)
        if ln < 1e-9: continue
        m /= ln
        k = np.count_nonzero(np.abs((P - a) @ m) < thr)
        if k > best: best, n, p = k, m, a
    for _ in range(3):                              # 인라이어로 최소제곱 재적합
        inl = np.abs((P - p) @ n) < thr
        p = P[inl].mean(0)
        n = np.linalg.svd(P[inl] - p, full_matrices=False)[2][2]
    return n, p, np.abs((P - p) @ n) < thr


def height_map(Q, h, c0, res, G):
    """판 평면 좌표 Q(N×2)를 G×G 격자에 찍고 칸마다 최대 높이."""
    ij = np.floor((Q - c0) / res + G / 2).astype(np.int64)
    ok = (ij >= 0).all(1) & (ij < G).all(1)
    H = np.zeros((G, G))
    np.maximum.at(H, (ij[ok, 0], ij[ok, 1]), h[ok])
    return H


def search_inplane(Qs, hs, Qc, hc, res=1.0, step=2.0):
    """위에서 본 높이 지도의 상관이 가장 큰 판 안 회전 θ 와 이동 t2 (스캔 q → R2(θ)·q + t2).
    각도는 360° 를 step 간격으로 훑고 최고점 주변을 step/8 로 다시 본다. 이동은 FFT 상관의 최고점.
    FFT 는 scipy.fft 로 여러 스레드에서, 격자는 2의 거듭제곱 대신 next_fast_len (jet: numpy.fft 1024² 9.3초 → 540² 2.7초, 결과 같음).
    GPU(gpu_nn) 가 있으면 각도별 높이 지도를 GPU 에서 한꺼번에 찍는다 (칸 계산 같음 — 2026-11-02)."""
    g = gpu()
    c0 = (Qc.min(0) + Qc.max(0)) / 2
    ext = max(np.ptp(Qc, 0).max(), np.ptp(Qs, 0).max())
    G = sfft.next_fast_len(int(np.ceil(2 * ext / res + 8)), real=True)      # 순환 상관이 겹치지 않게 범위의 2배 + 여유
    Hc = g.height_maps(Qc - c0, hc, np.zeros(1), np.zeros(2), res, G)[0] if g else height_map(Qc, hc, c0, res, G)   # 회전 0·c0 = 0 이면 칸 계산이 height_map 과 같다
    Fc, nc = sfft.rfft2(Hc, workers=-1), np.linalg.norm(Hc)
    m = Qs.mean(0)

    def scores(ths, batch=24):
        """각도마다 (정규 상관 최고값, 그때 이동 칸). GPU 면 높이 지도를 한꺼번에 만들고 FFT 도 묶어서 (jet: 197 각도 2.5~5초 → 1초 안팎)."""
        out = []
        for a in range(0, len(ths), batch if g else 1):
            th = ths[a:a + (batch if g else 1)]
            Hs = g.height_maps(Qs - m, hs, th, c0, res, G) if g else height_map((Qs - m) @ rot2(th[0]).T + c0, hs, c0, res, G)[None]
            C = sfft.irfft2(Fc * np.conj(sfft.rfft2(Hs, axes=(-2, -1), workers=-1)), s=(G, G), axes=(-2, -1), workers=-1)
            for Hk, Ck in zip(Hs, C):
                k = np.argmax(Ck)
                d = (np.array(np.unravel_index(k, Ck.shape)) + G // 2) % G - G // 2
                out.append((Ck.flat[k] / (nc * np.linalg.norm(Hk) + 1e-12), d))
        return out

    coarse = np.deg2rad(np.arange(0, 360, step))
    sc = np.array([v for v, _ in scores(coarse)])
    b = int(np.argmax(sc))
    fine = coarse[b] + np.deg2rad(np.arange(-step, step + 1e-9, step / 8))
    res_f = scores(fine)
    i = int(np.argmax([r[0] for r in res_f]))
    th, (corr, d) = fine[i], res_f[i]
    far = np.abs((coarse - coarse[b] + np.pi) % (2 * np.pi) - np.pi) > np.deg2rad(20)
    return th, c0 + d * res - rot2(th) @ m, corr, sc[b] / max(sc[far].max(), 1e-12)


def wmedian(v, w):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, 0.5 * cw[-1])])


# ---------------------------------------------------------------- ICP
def icp(src, tgt, nrm, T, sched, tree=None, scale=False, up=None, iters=40, ratio=WEAK_RATIO, tag='', quiet=False, dof=None):
    """닮음(scale=True) 또는 강체 점-면 ICP. 잔차 r = (s·R·p + t − q)·n 을 Tukey 가중 최소제곱으로 줄인다.
    선형화(가중 중심 c, 회전 열은 가중 반경 L 로 나눔): δr = ω·((x−c)×n) + dt·n + ds·((x−c)·n).
    pac register.icp 처럼 정보 행렬 AᵀWA 의 고유값이 ratio·최댓값보다 작은 방향은 풀지 않고(길쭉하거나 위에서만 보인 부품의
    퇴화 방향이 잡음으로 흐르지 않게), 최근접 CAD 점에서 면을 따라 tmax 넘게 떨어진 대응(CAD 면 끝 너머의 점)은 뺀다.
    up 을 주면 스케일은 그 축에 수직인 성분으로만 추정한다 (align_test: 판이 휘어 보이면 전체 배율이 같이 줄어드는 것을 막음).
    dof 를 주면 그 열들(6×k, [ω; t] 공간의 기저)이 펼치는 방향만 푼다 — 나머지는 T 그대로 (inplane_lock_dof: 판 안 고정).
    → (T, info{rms, n, n_free, ev, dmax})"""
    tree = tree if tree is not None else nn_index(tgt)
    P_in = np.eye(3) - np.outer(up, up) if up is not None else np.eye(3)
    info = dict(rms=np.inf, n=0, n_free=0, ev=[], dmax=None)
    g = tree.icp(src, nrm) if hasattr(tree, 'icp') else None   # GPU (gpu_nn.NN·MeshNN): 반복 전체를 커널로 (같은 식)
    if type(tree).__name__ == 'MeshNN':
        iters = max(iters, MESH_ICP_ITERS)
    for dmax in sched:
        tmax = max(0.5, dmax / 2)
        for it in range(iters):
            if g is not None:
                nr, ws, swx = g.step_a(T, dmax, tmax)
                if nr < 12:
                    info.update(rms=np.inf, n=nr)
                    return T, info
                c = swx / ws
                sxx, srr, H, hr = g.step_b(c, P_in)
                L = max(float(np.sqrt(sxx / ws)), 1e-6)
                D = np.r_[1 / L, 1 / L, 1 / L, 1.0, 1.0, 1.0, 1 / L][:7 if scale else 6]
                AtA, Atr = H[:len(D), :len(D)] * np.outer(D, D), hr[:len(D)] * D
                if dof is not None:
                    AtA, Atr = dof.T @ AtA @ dof, dof.T @ Atr
            else:
                X = apply(T, src)
                dd, j = tree.query(X, distance_upper_bound=dmax, workers=-1)
                ok = np.isfinite(dd)
                x, q, n = X[ok], tgt[j[ok]], nrm[j[ok]]
                r = np.einsum('ij,ij->i', x - q, n)
                m = np.sqrt(np.maximum(dd[ok] ** 2 - r * r, 0.0)) < tmax
                x, n, r = x[m], n[m], r[m]
                if len(r) < 12:
                    info.update(rms=np.inf, n=int(len(r)))
                    return T, info
                w = np.clip(1 - (r / dmax) ** 2, 0, None) ** 2
                ws = w.sum()
                c = (w[:, None] * x).sum(0) / ws
                xc = x - c
                L = max(float(np.sqrt((w * (xc ** 2).sum(1)).sum() / ws)), 1e-6)
                A = [np.cross(xc, n) / L, n] + ([np.einsum('ij,ij->i', xc @ P_in, n)[:, None] / L] if scale else [])
                A = np.hstack(A)
                if dof is not None:
                    A = A @ dof
                Aw = A * w[:, None]
                AtA, Atr = Aw.T @ A, Aw.T @ r
                nr, srr = len(r), np.sum(w * r * r)
            ev, V = np.linalg.eigh(AtA)
            keep = ev > ratio * ev.max()
            dx = -(V[:, keep] @ ((V[:, keep].T @ Atr) / ev[keep]))
            if dof is not None:
                dx = dof @ dx
            wv, dt = dx[:3] / L, dx[3:6]
            sd = 1 + (dx[6] / L if scale else 0.0)
            Rd = rodrigues(wv)
            T = compose((sd, Rd, c - sd * Rd @ c + dt), T)
            if np.linalg.norm(wv) < ICP_STOP_ROT and np.linalg.norm(dt) < ICP_STOP_MM and abs(sd - 1) < ICP_STOP_ROT:
                break
        rms = float(np.sqrt(srr / ws))
        info.update(rms=rms, n=int(nr), n_free=int((~keep).sum()), ev=(ev / ev.max()).tolist(), dmax=dmax)
        if not quiet:
            log('  ICP %-12s 대응 ≤%.1fmm  반복 %2d  대응점 %6d/%d  가중 RMS(점-면) %.3f mm  s=%.5f%s'
                % (tag, dmax, it + 1, nr, len(src), rms, T[0], '  (안 푼 방향 %d)' % info['n_free'] if info['n_free'] else ''))
    return T, info


# ---------------------------------------------------------------- 입력
def zone_name(part, center_x):
    """CAD 부품 → 부품별 정합 단위. 지그 판 = JIG, 안경 부품 3개는 그대로, 스피커 묶음(브래킷·FPCB·테이프·스피커)은 좌우로 한 덩어리."""
    if part == PLATE:
        return JIG
    if part in GLASS_PARTS:
        return part
    if 'SPK' in part or 'SPEAKER' in part or part.startswith('L01603F'):
        return 'SPEAKER_L' if center_x < 0 else 'SPEAKER_R'
    return part


def load_cad(pcd, labels, meta, max_points=2_500_000, up='auto'):
    """CAD 합성 PCD (x y z normal_x normal_y normal_z) + 점별 면 번호 + 면 메타 → 점·법선·면·부품별 정합 단위.
    up='auto' 면 지그 판 법선이 가장 많이 향한 축 중 부품이 솟은 쪽을 위로 본다 (1015 = +z, 옛 ASM = +y)."""
    hdr, notes, a = read_pcd(pcd)
    n = len(a)
    step = max(1, int(np.ceil(n / max_points)))
    sub = np.asarray(a[::step])          # 합성 PCD 는 삼각형 안에 무작위로 찍혀 있어 일정 간격으로 뽑아도 밀도가 고르다
    P, N = cols(sub, 'xyz'), cols(sub, ['normal_x', 'normal_y', 'normal_z'])
    lab = np.load(labels)['labels']
    if len(lab) != n:
        raise SystemExit('라벨 점 수(%d)가 CAD PCD(%d)와 다르다: %s / %s' % (len(lab), n, labels, pcd))
    face = lab[::step].astype(np.int32)
    m = json.load(open(meta, encoding='utf-8'))
    nf = len(m)
    part_of_face = [m[str(i)]['part'] for i in range(nf)]
    zof = [zone_name(m[str(i)]['part'], m[str(i)]['center'][0]) for i in range(nf)]
    # PCD 에 점이 있는 부품만 정합 단위로 (EXCLUDE 로 뺀 자석 등은 없음, 면 → -1)
    zones = [JIG] + sorted(set(zof[f] for f in np.unique(face)) - {JIG})
    zone_of_face = np.array([zones.index(z) if z in zones else -1 for z in zof], np.int32)
    zone = zone_of_face[face]
    is_plate = zone == 0
    if isinstance(up, str) and up != 'auto':
        u = np.zeros(3); u['xyz'.index(up[-1].lower())] = -1.0 if up.startswith('-') else 1.0
    else:
        k = int(np.argmax(np.abs(N[is_plate]).mean(0)))      # 판은 윗면·밑면이 넓어 그 축 법선이 가장 많다
        u = np.eye(3)[k] * (1.0 if np.median(P[~is_plate, k]) > np.median(P[is_plate, k]) else -1.0)
    h = P @ u
    upf = is_plate & (N @ u > 0.98)
    hist, edges = np.histogram(h[upf], bins=np.arange(h[upf].min(), h[upf].max() + 0.05, 0.02))
    pk = edges[np.argmax(hist)] + 0.01
    top = float(np.median(h[upf][np.abs(h[upf] - pk) < 0.1]))
    return dict(P=P, N=N, face=face, zone=zone, zones=zones, zone_of_face=zone_of_face, part_of_face=part_of_face,
                up=u, plate_top=top, step=step, n_total=n, path=pcd, notes=notes)


def load_mesh(cad, npz):
    """CAD 메시(brep_mesh_*.npz — CAD 점 PCD 를 찍은 바로 그 메시)를 cad['mesh'] 에 — 정합 대상을 점 표본이 아니라 면 그대로 (scan_correct --cad-surface mesh).
    면 번호는 CAD 점 라벨과 같다 (mesh_pcd.py: 삼각형 면 = 첫 꼭짓점의 VF). 정합 단위가 없는 면(자석 등 PCD 에서 뺀 부품)의 삼각형은 뺀다.
    GPU(gpu_nn.MeshNN) 로만 돈다."""
    z = np.load(npz)
    V, VN, VF, T = z['VP'].astype(np.float64), z['VN'].astype(np.float64), z['VF'].astype(np.int64), z['TRI'].astype(np.int64)
    zof = cad['zone_of_face']
    tface = VF[T[:, 0]]
    tzone = np.where(tface < len(zof), zof[np.minimum(tface, len(zof) - 1)], -1)
    keep = tzone >= 0
    T, tface, tzone = T[keep], tface[keep], tzone[keep]
    vz = np.where(VF < len(zof), zof[np.minimum(VF, len(zof) - 1)], -1)
    TN = VN[T].sum(1)
    TN /= np.maximum(np.linalg.norm(TN, axis=1, keepdims=True), 1e-12)
    cad['mesh'] = dict(V=V, VN=VN, T=T, face=tface.astype(np.int32), zone=tzone.astype(np.int32), vzone=vz, C=V[T].mean(1), TN=TN,
                       path=npz, front=None)
    return cad['mesh']


def mesh_front(cad, cam):
    """카메라를 향한 삼각형 (CAD 점의 front 와 같은 규칙: (카메라 − 중심)·법선 > 0)."""
    ms = cad['mesh']
    return np.einsum('ij,ij->i', cam - ms['C'], ms['TN']) > 0


def mesh_index(cad, sel, M=None):
    """삼각형 sel 의 GPU 면 색인 (MeshNN) 과 그 삼각형 번호 — M 을 주면 부품마다 실제 위치로 옮긴 꼭짓점 (posed_cad 의 메시 판)."""
    ms = cad['mesh']
    V, VN = ms['V'], ms['VN']
    if M is not None:
        V, VN = V.copy(), VN.copy()
        for k, Mk in enumerate(M):
            if Mk is IDENT: continue
            m = ms['vzone'] == k
            V[m] = apply(Mk, ms['V'][m])
            VN[m] = ms['VN'][m] @ Mk[1].T
    tri = np.flatnonzero(sel)
    return gpu().MeshNN(V, ms['T'][tri], VN), tri


def load_scan(path, init_scale=None):
    """실측 PCD → (점 mm·원래 배율 적용 전, 초기 배율, 카메라 위치(스캔 좌표), 주석)."""
    hdr, notes, a = read_pcd(path)
    S = cols(a, 'xyz')
    S = S[np.isfinite(S).all(1)]
    unit = next((s.split(':', 1)[1].strip() for s in notes if s.lower().startswith('units:')), 'mm')
    s0 = init_scale if init_scale else UNIT_MM.get(unit, 1.0)
    vp = np.array([float(v) for v in hdr.get('VIEWPOINT', ['0'] * 3)[:3]])
    return S, s0, vp, notes


# ---------------------------------------------------------------- ① 지그 정합
def register_jig(cad, S, s0, vp, scale=True, voxel=0.5, final_dist=0.8, ref='plate', seed=0):
    """스캔 → 지그(CAD) 닮음 변환. → dict(T, cam, front, cam_known, coarse, icp)"""
    rng = np.random.default_rng(seed)
    up, C, CN = cad['up'], cad['P'], cad['N']
    is_plate = cad['zone'] == 0
    top = cad['plate_top']
    S2 = voxel_down(S, 2.0)
    n_s, p_s, inl = ransac_plane(S2, 0.8, rng)
    # PCD 의 VIEWPOINT 가 판에서 충분히 떨어져 있으면 그곳을 카메라로 본다 (Zivid 카메라 좌표).
    # 이미 다른 좌표(예: frame_id: jig)로 옮긴 스캔이면 원점이 판 근처라 카메라 위치를 모른다 → 판 위 WORK_DIST 에서 내려다본다고 가정
    cam_known = abs((vp - p_s) @ n_s) * s0 > 100
    if cam_known:
        if n_s @ (vp - p_s) < 0: n_s = -n_s
    else:
        h_s = (S2 - p_s) @ n_s
        if (h_s > 2).sum() < (h_s < -2).sum(): n_s = -n_s
    R1 = rot_between(n_s, up)
    T1 = (s0, R1, top * up - s0 * R1 @ p_s)
    log('① 판 윗면: 스캔 평면 인라이어 %.0f%%, %s → CAD 판 윗면 높이 %.3f mm'
        % (100 * inl.mean(), '카메라 광축 대비 기울기 %.1f°' % np.degrees(np.arccos(np.clip(abs(n_s[2]), 0, 1)))
           if cam_known else '카메라 위치 정보 없음 → 판 위 %.0fmm 에서 내려다본다고 가정' % WORK_DIST, top))

    E = plane_basis(up)
    X1 = apply(T1, voxel_down(S, 1.0))
    feat = lambda h: np.where(h > 1.0, h, 0.0)          # 판 위 1mm 이상 솟은 것만 (판 자체의 잡음 제외)
    th, t2, corr, peak = search_inplane(X1 @ E, feat(X1 @ up - top), C @ E, feat(C @ up - top))
    T0 = compose((1.0, E @ rot2(th) @ E.T + np.outer(up, up), E @ t2), T1)
    log('② 판 안: 회전 %.2f°, 이동 (%.1f, %.1f) mm, 정규상관 %.3f (다른 방향 대비 %.2f배)'
        % (np.degrees(th), t2[0], t2[1], corr, peak))

    def camera(T_):
        return apply(T_, vp[None])[0] if cam_known else apply(T_, S2.mean(0)[None])[0] + WORK_DIST * up

    front = np.einsum('ij,ij->i', camera(T0) - C, CN) > 0     # 카메라를 향한 CAD 면만 (밑면·뒷면은 찍힐 수 없다)
    ms = cad.get('mesh')                                       # 메시 모드: ICP 대상 = 같은 규칙으로 고른 삼각형 (load_mesh)
    ft = mesh_front(cad, camera(T0)) if ms else None
    Sv = voxel_down(S, voxel)
    T, i1 = icp(Sv, C[front], CN[front], T0, (3.0, 1.5, 1.0), scale=scale, up=up, tag='전체',
                tree=mesh_index(cad, ft)[0] if ms else None)
    sel = front & (is_plate if ref == 'plate' else True)
    T, i2 = icp(Sv, C[sel], CN[sel], T, (1.5, 1.0, final_dist), scale=scale, up=up, tag='지그 판' if ref == 'plate' else '전체(마무리)',
                tree=mesh_index(cad, ft & (ms['zone'] == 0 if ref == 'plate' else True))[0] if ms else None)
    cam = camera(T)
    front = np.einsum('ij,ij->i', cam - C, CN) > 0
    if ms:
        ms['front'] = mesh_front(cad, cam)                     # 이 스캔의 카메라를 향한 삼각형 — register_zones·residual_field·pose_stability 가 쓴다
    s, R, t = T
    ang, ax = rot_angle_axis(R)
    log('③ 지그 정합: 배율 %.5f (%+.3f%%), 회전 %.3f°, 이동 %s mm, 판 RMS %.3f mm'
        % (s, 100 * (s - 1), ang, np.round(t, 3), i2['rms']))
    return dict(T=T, cam=cam, front=front, cam_known=bool(cam_known),
                coarse=dict(plane_inlier_ratio=float(inl.mean()), plate_top_mm=top, inplane_deg=float(np.degrees(th)),
                            corr=float(corr), peak_ratio=float(peak)),
                icp=dict(all=i1, plate=i2), scale=float(s), rotation_deg=ang)


# ---------------------------------------------------------------- ② 부품별 정합
def posed_cad(cad, M, mask=None):
    """부품마다 M[k] (설계 → 실제) 로 옮긴 CAD 점·법선."""
    C, CN, Z = cad['P'], cad['N'], cad['zone']
    if mask is not None:
        C, CN, Z = C[mask], CN[mask], Z[mask]
    Cp, Np = C.copy(), CN.copy()
    for k, Mk in enumerate(M):
        if Mk is IDENT: continue
        m = Z == k
        Cp[m] = apply(Mk, C[m])
        Np[m] = CN[m] @ Mk[1].T
    return Cp, Np, Z


def inplane_lock_dof(up):
    """판 안 고정 정합에서 풀 방향 — 판 안 두 축 둘레 회전(기울기)과 판 법선(up) 방향 이동. icp(dof=…) 에 넘길 6×3 기저 ([ω; t])."""
    E = plane_basis(up)
    D = np.zeros((6, 3))
    D[:3, 0], D[:3, 1], D[3:, 2] = E[:, 0], E[:, 1], up
    return D


def register_zones(cad, X, front, rounds=2, sched=ZONE_SCHED, max_pts=60000, only=None, lock=()):
    """지그 좌표로 옮긴 실측 X 에서 안경 부품(JIG 밖 영역)마다 강체 ICP. → (M 목록, 영역별 결과 목록)
    실측 점은 (실제 위치로 옮긴) 카메라를 향한 CAD 중 ZONE_ASSIGN_MM 안 가장 가까운 점의 부품에 배정하고, 두 번째 바퀴에서 다시 배정한다.
    only = 정합할 부품 번호 목록 (None = 전부). 나머지는 지그 값(IDENT)·status 'skip' — 경로가 닿는 부품만 맞추면 jet 에서 33초 → 8초
    (path_zones 참고. 안 맞춘 부품 쪽 실측은 설계 위치 CAD 에 배정되므로 경계 몇 점만 달라진다: 측정 4/45,000 점).
    lock = 판 안 방향을 지그 값으로 두고 높이·기울기만 맞출 부품 이름 (INPLANE_LOCK 참고) — 결과의 inplane 'lock' / 'free'."""
    zones = cad['zones']
    dof_lock = inplane_lock_dof(cad['up'])
    M = [IDENT] * len(zones)
    out = [dict(name=z, status='reference' if k == 0 else 'skip', n=0) for k, z in enumerate(zones)]
    if only is not None:
        for k in range(1, len(zones)):
            if k not in only: out[k]['note'] = '경로가 닿지 않는 부품 — 정합 생략 (지그 값 사용)'
    Cf, CNf, Zf = cad['P'][front], cad['N'][front], cad['zone'][front]
    ms = cad.get('mesh')
    for rnd in range(rounds):
        if ms:
            idx, tri = mesh_index(cad, ms['front'], M)
            dd, j = idx.query(X, distance_upper_bound=ZONE_ASSIGN_MM)
            zx = np.where(np.isfinite(dd), ms['zone'][tri[np.minimum(j, len(tri) - 1)]], -1)
        else:
            Cp, _, _ = posed_cad(cad, M, front)
            dd, j = nn_index(Cp).query(X, distance_upper_bound=ZONE_ASSIGN_MM, workers=-1)
            zx = np.where(np.isfinite(dd), Zf[np.minimum(j, len(Zf) - 1)], -1)
        for k, name in enumerate(zones):
            if k == 0 or (only is not None and k not in only):
                continue
            sel = np.flatnonzero(zx == k)
            mk = Zf == k
            if len(sel) < LOCAL_MIN_PTS or mk.sum() < 100:
                out[k].update(status='skip', n=int(len(sel)), note='실측 점 %d 개 — 스캔에 거의 없어 지그 값 사용' % len(sel))
                M[k] = IDENT
                continue
            if len(sel) > max_pts:
                sel = sel[np.linspace(0, len(sel) - 1, max_pts).astype(np.int64)]
            T0 = inverse(M[k]) if M[k] is not IDENT else IDENT
            Tk, inf = icp(X[sel], Cf[mk], CNf[mk], T0, sched if rnd == 0 else sched[-2:], tag=name[:12], quiet=rnd < rounds - 1,
                          dof=dof_lock if name in lock else None, tree=mesh_index(cad, ms['front'] & (ms['zone'] == k))[0] if ms else None)
            Mk = inverse(Tk)
            c = Cf[mk].mean(0)
            sh = apply(Mk, c[None])[0] - c
            rot = rot_angle_axis(Mk[1])[0]
            if not np.isfinite(inf['rms']) or rot > ZONE_MAX_ROT_DEG or np.linalg.norm(sh) > ZONE_MAX_SHIFT_MM:
                out[k].update(status='rejected', n=int(len(sel)), rms_mm=inf['rms'], rot_deg=rot, shift_mm=sh.tolist(),
                              note='정합 결과(회전 %.1f°, 이동 %.1fmm)가 한도를 넘어 버림 — 지그 값 사용' % (rot, np.linalg.norm(sh)))
                M[k] = IDENT
                continue
            M[k] = Mk
            disp = np.linalg.norm(apply(Mk, Cf[mk]) - Cf[mk], axis=1)
            out[k].update(status='ok', n=int(len(sel)), rms_mm=inf['rms'], rot_deg=rot, shift_mm=sh.tolist(), center=c.tolist(),
                          max_disp_mm=float(disp.max()), n_free=inf['n_free'], T_cad_to_actual=to_mat(Mk).tolist(),
                          inplane='lock' if name in lock else 'free', note='')
    for k, o in enumerate(out):
        if o['status'] == 'ok':
            log('  %-22s 실측 %6d 점 | 중심 이동 (%+.3f, %+.3f, %+.3f) mm | 회전 %.3f° | 부품 위 최대 변위 %.3f mm | RMS %.3f%s%s'
                % (o['name'], o['n'], *o['shift_mm'], o['rot_deg'], o['max_disp_mm'], o['rms_mm'],
                   ' | 판 안 고정 (높이·기울기만)' if o['inplane'] == 'lock' else '',
                   ' | 안 푼 방향 %d' % o['n_free'] if o['n_free'] else ''))
        elif k:
            log('  %-22s %s' % (o['name'], o.get('note', o['status'])))
    return M, out


# ---------------------------------------------------------------- ③ 잔차
def residual_field(cad, X, front, M, max_dist=LOC_RMAX_MM):
    """실측 점마다 실제 위치로 옮긴(카메라를 향한) CAD 최근접점 → 부호 잔차 r (+ = CAD 면 바깥/위), 부품, 면, CAD 법선."""
    if cad.get('mesh'):                                        # 메시 모드: 실제 위치로 옮긴 메시 면까지 (점 표본 대신)
        ms = cad['mesh']
        idx, tri = mesh_index(cad, ms['front'], M)
        dd, j, Q, N = idx.query_full(X, max_dist)
        ok = np.isfinite(dd)
        t_ = tri[np.minimum(j, len(tri) - 1)]
        r = np.full(len(X), np.nan)
        r[ok] = np.einsum('ij,ij->i', X[ok] - Q[ok], N[ok])
        return dict(r=r, zone=np.where(ok, ms['zone'][t_], -1), face=np.where(ok, ms['face'][t_], -1), n=np.where(ok[:, None], N, 0.0), ok=ok)
    Cp, Np, Z = posed_cad(cad, M, front)
    F = cad['face'][front]
    dd, j = nn_index(Cp).query(X, distance_upper_bound=max_dist, workers=-1)
    ok = np.isfinite(dd)
    j = np.minimum(j, len(Cp) - 1)
    r = np.full(len(X), np.nan)
    r[ok] = np.einsum('ij,ij->i', X[ok] - Cp[j[ok]], Np[j[ok]])
    return dict(r=r, zone=np.where(ok, Z[j], -1), face=np.where(ok, F[j], -1), n=Np[j], ok=ok)


def plate_flatness(cad, X, res):
    """지그 판 윗면에 닿은 실측 점의 잔차를 판 좌표 2차식으로 맞춘다 — 판은 평평하므로 P-V 는 카메라 깊이 왜곡(돔) 크기.
    → (요약 dict, 계수 함수 f(P) = 그 위치의 돔 값)"""
    up, top = cad['up'], cad['plate_top']
    E = plane_basis(up)
    m = res['ok'] & (res['zone'] == 0) & (res['n'] @ up > 0.98) & (np.abs(X @ up - top) < 1.5) & (np.abs(res['r']) < 2)
    Q = X[m] @ E

    def design(Q_):
        return np.column_stack([Q_[:, 0] ** 2, Q_[:, 0] * Q_[:, 1], Q_[:, 1] ** 2, Q_, np.ones(len(Q_))])

    if m.sum() < 100:
        return dict(points=int(m.sum())), (lambda P: np.zeros(len(P)))
    coef = np.linalg.lstsq(design(Q), res['r'][m], rcond=None)[0]
    fit = design(Q) @ coef
    out = dict(points=int(m.sum()), pv_mm=float(np.ptp(fit)), max_mm=float(fit.max()), min_mm=float(fit.min()),
               resid_sigma_mm=float(np.std(res['r'][m] - fit)))
    return out, (lambda P: design(np.asarray(P) @ E) @ coef)


# ---------------------------------------------------------------- ③b 부품 변위장 (mode=bend)
def _bspline(t):
    """균일 3차 B-스플라인: 격자 좌표 t → (첫 마디 번호 i-1, 4개 가중)."""
    i = np.floor(t).astype(np.int64)
    u = t - i
    w = np.stack([(1 - u) ** 3, 3 * u ** 3 - 6 * u ** 2 + 4, -3 * u ** 3 + 3 * u ** 2 + 3 * u + 1, u ** 3], 1) / 6.0
    return i - 1, w


def fit_bend(cad, X, res, k, P_cad, spacing=BEND_SPACING_MM, smooth=BEND_SMOOTH, comps=BEND_COMPS, max_pts=80000, keep=None):
    """부품 k 의 실측 잔차로 매끈한 변위장 D(p) 를 맞춘다 — 안경테는 CAD 와 같은 모양이고 놓을 때 뜨거나 휜다고 보고,
    강체 정합이 남긴 잔차 r_i (실측 − 실제 위치 CAD, 그 면 법선 방향) ≈ n_i · D(p_i) 를 판 평면 좌표의 3차 B-스플라인 D 로 푼다.
    윗면 실측은 D_z 를, 옆면 실측은 판 안 성분을 보여 준다. 경로가 없는 면·그늘진 경로 자리도 이어진 면의 실측으로 정해진다.
    P_cad = 그 부품의 CAD 점(실제 위치) — 격자 범위. keep = 쓸 실측 점 마스크 (가리기 시험용).
    → dict(D(P) → (m,3) 변위, n, rms_before, rms_after, max_mm(부품 위 |D| 최대), spacing, smooth, comps) 또는 실측이 모자라면 None."""
    import scipy.sparse as sp
    up = cad['up']
    E = plane_basis(up)
    basis = {'z': [up], 'xyz': [E[:, 0], E[:, 1], up]}[comps]
    sel = (res['zone'] == k) & res['ok'] & np.isfinite(res['r']) & (np.abs(res['r']) < LOC_RMAX_MM)
    if keep is not None: sel &= keep
    sel = np.flatnonzero(sel)
    if len(sel) < LOCAL_MIN_PTS: return None
    if len(sel) > max_pts: sel = sel[np.linspace(0, len(sel) - 1, max_pts).astype(np.int64)]
    q, r, nn = X[sel] @ E, res['r'][sel], res['n'][sel]
    qc = P_cad @ E
    lo, hi = np.minimum(qc.min(0), q.min(0)) - spacing, np.maximum(qc.max(0), q.max(0)) + spacing
    na, nb = (np.ceil((hi - lo) / spacing).astype(int) + 3)
    nn_nodes = na * nb

    def weights(Q):
        t = np.clip((Q - lo) / spacing, 1.0, np.array([na, nb]) - 2.0 - 1e-9)
        (ia, wa), (ib, wb) = _bspline(t[:, 0]), _bspline(t[:, 1])
        idx = (ia[:, None, None] + np.arange(4)[None, :, None]) * nb + (ib[:, None, None] + np.arange(4)[None, None, :])
        return idx.reshape(len(Q), 16), (wa[:, :, None] * wb[:, None, :]).reshape(len(Q), 16)

    idx, w = weights(q)
    nc = len(basis)
    proj = np.stack([nn @ b for b in basis], 1)          # 실측 점 법선 · 각 변위 성분 방향
    rows = np.repeat(np.arange(len(q)), 16 * nc)
    cols = (idx[:, None, :] + (np.arange(nc) * nn_nodes)[None, :, None]).reshape(-1)
    vals = (w[:, None, :] * proj[:, :, None]).reshape(-1)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(q), nc * nn_nodes))

    def d2(n):
        return sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(max(n - 2, 1), n))

    def d1(n):
        return sp.diags([-1.0, 1.0], [0, 1], shape=(max(n - 1, 1), n))

    Ia, Ib = sp.identity(na), sp.identity(nb)
    Pen = sp.kron(d2(na).T @ d2(na), Ib) + sp.kron(Ia, d2(nb).T @ d2(nb)) + 2 * sp.kron(d1(na).T @ d1(na), d1(nb).T @ d1(nb))  # 얇은 판 휨 에너지
    Pen = sp.block_diag([Pen] * nc) + 1e-6 * sp.identity(nc * nn_nodes)
    lam = smooth * len(q) / nn_nodes
    wt = np.ones(len(q))
    c = np.zeros(nc * nn_nodes)
    for it in range(4):                                   # Tukey 가중 반복 (다른 면에 잘못 붙은 점·이물 무시)
        Aw = A.multiply(wt[:, None]).tocsr()
        c = np.linalg.solve((A.T @ Aw + lam * Pen).toarray(), Aw.T @ r)
        e = r - A @ c
        sc = 1.4826 * np.median(np.abs(e)) + 1e-6
        u = e / (4.685 * sc)
        wt = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)

    C = c.reshape(nc, nn_nodes)

    def D(P):
        P = np.asarray(P, float).reshape(-1, 3)
        i_, w_ = weights(P @ E)
        comp = (C[:, i_] * w_[None]).sum(2)              # (nc, m)
        return sum(comp[j][:, None] * basis[j][None, :] for j in range(nc))

    e0, e1 = r, r - A @ c
    good = wt > 0
    return dict(D=D, n=int(len(q)), rms_before=float(np.sqrt(np.mean(e0[good] ** 2))), rms_after=float(np.sqrt(np.mean(e1[good] ** 2))),
                max_mm=float(np.linalg.norm(D(P_cad[::max(1, len(P_cad) // 20000)]), axis=1).max()),
                spacing=spacing, smooth=smooth, comps=comps)


# ---------------------------------------------------------------- 경로 CSV (대시보드 «경로 CSV»)
def read_path_csv(fn):
    """→ dict(head=[# 줄…], cols=[열 이름], rows=[[문자열…]…], P (m,3), N (m,3), label, type, disp, R, t, frame)."""
    lines = open(fn, encoding='utf-8-sig').read().splitlines()
    head = [l for l in lines if l.lstrip().startswith('#')]
    body = [l for l in lines if l.strip() and not l.lstrip().startswith('#')]
    cols_ = body[0].split(',')
    rows = [l.split(',') for l in body[1:]]
    ci = {k: i for i, k in enumerate(cols_)}
    for k in ('seq', 'label', 'type', 'x', 'y', 'z', 'nx', 'ny', 'nz', 'dispense'):
        if k not in ci:
            raise SystemExit('%s: 대시보드 경로 CSV 가 아니다 (열 %s 없음)' % (fn, k))
    num = lambda ks: np.array([[float(r[ci[k]]) for k in ks] for r in rows])
    fr = next((l for l in head if l.lstrip().startswith('# frame=')), '')
    R, t, frame = np.eye(3), np.zeros(3), 'cad'
    if 'frame=robot_base' in fr:
        mR = re.search(r'R=(\[\[.*?\]\])', fr)
        mt = re.search(r't=\(([^)]*)\)', fr)
        if not (mR and mt):
            raise SystemExit('%s: 첫 줄 frame=robot_base 에서 R·t 를 읽지 못했다' % fn)
        R, t, frame = np.array(json.loads(mR.group(1)), float), np.array([float(v) for v in mt.group(1).split(',')]), 'robot_base'
    elif fr and 'frame=CAD' not in fr:
        raise SystemExit('%s: 알 수 없는 좌표계 주석: %s' % (fn, fr[:80]))
    fm = re.search(r'faces=\[([^\]]*)\]', fr)
    return dict(head=head, cols=cols_, rows=rows, ci=ci, P=num('xyz'), N=num(['nx', 'ny', 'nz']),
                label=np.array([int(r[ci['label']]) for r in rows]), type=np.array([r[ci['type']].strip() for r in rows]),
                disp=np.array([r[ci['dispense']].strip() == '1' for r in rows]), R=R, t=t, frame=frame,
                faces=[int(v) for v in fm.group(1).split()] if fm else [], path=fn)


def cad_tree(cad):
    """CAD 점 전체의 최근접점 색인 (nn_index) — 처음 한 번만 만들어 cad 에 둔다 (210만 점 CPU 약 1초; path_zones 와 correct_path 가 같이 쓴다)."""
    if 'tree' not in cad:
        cad['tree'] = nn_index(cad['P'])
    return cad['tree']


def path_zones(cad, path):
    """경로의 토출 점이 닿는 부품 번호 목록 (가장 가까운 CAD 점의 부품 — correct_path 와 같은 규칙), JIG 제외, 오름차순.
    register_zones(only=…) 에 넘겨 그 부품만 정합한다 — 경로마다 부품이 하나뿐이라(path1 = 커버 리어, path5 = 오른쪽 템플) 나머지 ICP 는 시간만 쓴다."""
    P0 = (path['P'] - path['t']) @ path['R']
    _, j = cad_tree(cad).query(P0[path['disp']], workers=-1)
    return sorted(set(int(k) for k in cad['zone'][j]) - {0})


def write_path_csv(fn, src, P_robot, N_robot, s_mm, extra_head=()):
    """원본 행 그대로(seq·label·type·속도·토출) 두고 x,y,z,nx,ny,nz,s_mm 만 바꿔 쓴다 — 로봇 로더(path_preview_data)의 검사를 그대로 통과."""
    ci = src['ci']
    with open(fn, 'w', encoding='utf-8', newline='') as f:
        for l in src['head']:
            f.write(l + '\n')
        for l in extra_head:
            f.write('# ' + l + '\n')
        f.write(','.join(src['cols']) + '\n')
        for i, r in enumerate(src['rows']):
            r = list(r)
            for k, v in zip(('x', 'y', 'z'), P_robot[i]): r[ci[k]] = '%.5f' % v
            for k, v in zip(('nx', 'ny', 'nz'), N_robot[i]): r[ci[k]] = '%.5f' % v
            if 's_mm' in ci:
                r[ci['s_mm']] = '' if not np.isfinite(s_mm[i]) else '%.4f' % s_mm[i]
            f.write(','.join(r) + '\n')


# ---------------------------------------------------------------- ④ 경로 보정
def _smooth(s, h, w, sigma, prior):
    """호 길이 s 를 따라 가우시안 가중 평균 (측정 없는 점 w=0, 0 에 prior 가중) → (값, 가중 합)."""
    K = np.exp(-0.5 * ((s[:, None] - s[None, :]) / sigma) ** 2) * w[None, :]
    W = K.sum(1)
    return (K @ np.nan_to_num(h)) / (W + prior), W


class BallTree:
    """반경 안 이웃(query_ball_point, 번호 오름차순)만 쓰는 KD-tree — 경로점(Q) 둘레 rmax 안에 들 수 있는 실측만으로 만든다.
    실측 110만 점 전체로 만들 때(jet 약 0.3초)와 같은 이웃 (번호도 원래 X 번호)."""

    def __init__(self, X, Q, rmax):
        lo, hi = Q.min(0) - rmax - 1e-6, Q.max(0) + rmax + 1e-6
        self.idx = np.flatnonzero(((X >= lo) & (X <= hi)).all(1))
        self.tree = cKDTree(X[self.idx])

    def query_ball_point(self, p, r):
        return np.sort(self.idx[np.asarray(self.tree.query_ball_point(p, r), np.int64)])


def correct_path(cad, path, M, X, res, local=True, r_loc=LOC_R_MM, tol=TOL_MM, limit=LIMIT_MM, sigma=SMOOTH_MM,
                 mode='path', r_field=FIELD_R_MM, bend=None, keep=None):
    """경로점(CAD 좌표)을 부품 실제 위치 M 으로 옮기고 국소 높이 h 를 법선 방향으로 더한다.
    mode='path'    자기 측정이 없는 점은 경로를 따라 이웃 측정을 이어 받는다 (기존)
    mode='surface' 자기 측정이 없는 점을 부품 면 위 반경 r_field 실측 잔차의 거리 가중 중앙값으로 채우고(h_fld),
                   가장 가까운 실측까지의 거리에 따른 신뢰 fld_trust 를 가중으로 경로 스무딩에 넣는다
    mode='bend'    부품마다 실측 잔차 전체로 매끈한 변위장 D 를 맞춰(fit_bend) 모든 경로점에 벡터로 더하고, 자기 측정이 있는 곳은
                   D 를 뺀 국소 잔차를 경로를 따라 매끈하게 더 더한다 (bend = dict(spacing, smooth, comps, detail) 로 바꿈)
    keep = 쓸 실측 점 마스크 (가리기 시험용 — 없으면 전부)
    → dict(P (m,3), N (m,3) 보정된 CAD 좌표, zone, h_raw, h, k(쓴 실측 점 수), cls, rigid (강체 보정 이동 벡터),
           h_fld/k_fld/fld_trust (surface 보간 값·점 수·신뢰, path 모드는 NaN/0))"""
    R, t = path['R'], path['t']
    P0 = (path['P'] - t) @ R                       # CAD = Rᵀ(로봇 − t)  (행 벡터)
    N0 = path['N'] @ R
    N0 /= np.linalg.norm(N0, axis=1, keepdims=True)
    lab, disp = path['label'], path['disp']
    m = len(P0)
    # 경로점의 부품 = 가장 가까운 CAD 점(앞·뒤 면 모두)의 부품. 접근·이탈 점은 같은 경로의 시작·끝 점을 따른다
    dd, j = cad_tree(cad).query(P0, workers=-1)
    zone = cad['zone'][j].copy()
    face = cad['face'][j].copy()
    for L in np.unique(lab):
        idx = np.flatnonzero(lab == L)
        d_idx = idx[disp[idx]]
        if len(d_idx) == 0:
            continue
        for i in idx[~disp[idx]]:
            zone[i] = zone[d_idx[np.argmin(np.abs(d_idx - i))]]
    P1, N1 = P0.copy(), N0.copy()
    for k in np.unique(zone):
        if M[k] is IDENT: continue
        mk = zone == k
        P1[mk] = apply(M[k], P0[mk])
        N1[mk] = N0[mk] @ M[k][1].T
    rigid = P1 - P0

    h_raw = np.full(m, np.nan)
    kcnt = np.zeros(m, np.int32)
    axis_dz = np.full(m, np.nan)                   # 자기 측정이 없는 점: 니들 축 위 실측의 축 방향 높이 중앙값 (− = 실측이 아래)
    if keep is not None:                           # 가리기 시험: 가린 실측은 없는 것으로
        X = X[keep]
        res = {k_: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k_, v in res.items()}
    tree = BallTree(X, P1[disp], max(r_loc, AXIS_H_MM, r_field if mode == 'surface' else 0.0))
    cmin = np.cos(np.radians(LOC_DEG))
    for i in np.flatnonzero(disp):
        nb = np.asarray(tree.query_ball_point(P1[i], r_loc), np.int64)
        g = nb[(res['zone'][nb] == zone[i]) & np.isfinite(res['r'][nb]) & (np.abs(res['r'][nb]) < LOC_RMAX_MM)
               & (res['n'][nb] @ N1[i] > cmin)] if len(nb) else nb
        kcnt[i] = len(g)
        if len(g) >= LOC_MIN_PTS:
            d2 = ((X[g] - P1[i]) ** 2).sum(1)
            h_raw[i] = wmedian(res['r'][g], np.exp(-d2 / (2 * (r_loc / 2) ** 2)))
        else:
            nb = np.asarray(tree.query_ball_point(P1[i], AXIS_H_MM), np.int64)
            if len(nb):
                v = X[nb] - P1[i]
                ax_t = v @ N1[i]
                on = np.linalg.norm(v - np.outer(ax_t, N1[i]), axis=1) < AXIS_R_MM
                if on.sum() >= LOC_MIN_PTS:
                    axis_dz[i] = float(np.median(ax_t[on]))
    # surface 모드: 자기 측정이 없는 점을 부품 면 위 반경 r_field 의 실측 잔차로 채운다 (강체 잔차 = 휨·들뜸 높이장)
    h_fld = np.full(m, np.nan)
    k_fld = np.zeros(m, np.int32)
    fld_trust = np.zeros(m)
    if local and mode == 'surface':
        for i in np.flatnonzero(disp & ~np.isfinite(h_raw)):
            nb = np.asarray(tree.query_ball_point(P1[i], r_field), np.int64)
            if not len(nb): continue
            g = nb[(res['zone'][nb] == zone[i]) & np.isfinite(res['r'][nb]) & (np.abs(res['r'][nb]) < LOC_RMAX_MM)
                   & (res['n'][nb] @ N1[i] > cmin)]
            if len(g) < LOC_MIN_PTS: continue
            d = np.linalg.norm(X[g] - P1[i], axis=1)
            # σ = r_field/3: 가까운 실측이 지배하게 (바깥 링은 점 수가 r 에 비례해 많아져, 넓은 σ 는 먼 값으로 끌린다)
            h_fld[i] = wmedian(res['r'][g], np.exp(-d ** 2 / (2 * (r_field / 3) ** 2)))
            k_fld[i] = len(g)
            fld_trust[i] = np.exp(-0.5 * (max(d.min() - r_loc, 0.0) / FIELD_SOFT_MM) ** 2)
    # bend 모드: 부품 변위장 — 경로가 있는 부품마다 맞춘다
    Dv = np.zeros((m, 3))
    bend_fit = {}
    if local and mode == 'bend':
        bo = {**dict(spacing=BEND_SPACING_MM, smooth=BEND_SMOOTH, comps=BEND_COMPS, detail=BEND_DETAIL, detail_sigma=BEND_DETAIL_SIGMA), **(bend or {})}
        sigma = bo['detail_sigma']
        for k in np.unique(zone[disp]):
            if k == 0: continue
            mk = cad['zone'] == k
            Pk = apply(M[k], cad['P'][mk][::max(1, int(mk.sum()) // 40000)]) if M[k] is not IDENT else cad['P'][mk][::max(1, int(mk.sum()) // 40000)]
            f = fit_bend(cad, X, res, int(k), Pk, bo['spacing'], bo['smooth'], bo['comps'])
            if f is None: continue
            bend_fit[int(k)] = {kk: vv for kk, vv in f.items() if kk != 'D'}
            sel = zone == k
            Dv[sel] = f['D'](P1[sel])
        if not bo['detail']:
            h_raw_detail = np.full(m, np.nan)
        else:
            h_raw_detail = h_raw - np.einsum('ij,ij->i', Dv, N1)      # 변위장을 뺀 국소 잔차
    own0 = np.isfinite(h_raw)
    if local and mode == 'bend':
        own0 = np.isfinite(h_raw_detail)
        h_raw_use = h_raw_detail
    else:
        h_raw_use = h_raw
    h_in = np.where(own0, h_raw_use, h_fld)
    w_in = np.where(own0, 1.0, np.where(np.isfinite(h_fld), fld_trust, 0.0))
    h = np.zeros(m)
    W = np.zeros(m)
    for L in np.unique(lab):
        idx = np.flatnonzero((lab == L) & disp)
        if len(idx) == 0: continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P1[idx], axis=0), axis=1))]
        h[idx], W[idx] = _smooth(s, h_in[idx], w_in[idx], sigma, SMOOTH_PRIOR)
    if local and mode == 'bend':                   # h = 법선 방향 총 보정 (변위장의 법선 성분 + 국소) — 판정·표시용
        h = h + np.einsum('ij,ij->i', Dv, N1)
    # 판정: 자기 측정이 있는 점은 매끈한 h 크기로 ok/local/over, 없는 점은 mismatch(축 위에 다른 높이의 실측)/no_scan(축 위 실측 없음).
    # 자기 측정이 없는 점도 경로를 따라 가까운 측정이 있으면(W) 그 h 를 이어 받는다 — 한계를 넘으면 over
    own = np.isfinite(h_raw)
    cls = np.full(m, '', object)
    cls[disp & ~own] = 'no_scan'
    cls[disp & ~own & np.isfinite(axis_dz)] = 'mismatch'
    cls[disp & own & (np.abs(h) <= tol)] = 'ok'
    cls[disp & own & (np.abs(h) > tol) & (np.abs(h) <= limit)] = 'local'
    cls[disp & (np.abs(h) > limit)] = 'over'
    if local and mode == 'bend':
        # 보정 벡터 = 변위장 D + (h − D·n) n. 크기가 limit 를 넘으면 over (강체만)
        off = Dv + (h - np.einsum('ij,ij->i', Dv, N1))[:, None] * N1
        big = np.linalg.norm(off, axis=1) > limit
        cls[disp & big] = 'over'
        off[big] = 0.0
        h_apply = np.einsum('ij,ij->i', off, N1)
    else:
        h_apply = np.where(np.abs(h) <= limit, h, 0.0) if local else np.zeros(m)
        off = h_apply[:, None] * N1
    # 접근·이탈 점은 같은 경로의 시작·끝 점과 같은 보정 (그 사이 리프트 거리·방향 유지)
    for L in np.unique(lab):
        idx = np.flatnonzero(lab == L)
        d_idx = idx[disp[idx]]
        if len(d_idx) == 0: continue
        for i in idx[~disp[idx]]:
            j_ = d_idx[np.argmin(np.abs(d_idx - i))]
            h_apply[i], off[i] = h_apply[j_], off[j_]
    P2 = P1 + off
    N1 /= np.linalg.norm(N1, axis=1, keepdims=True)
    return dict(P0=P0, N0=N0, P=P2, N=N1, zone=zone, face=face, cad_dist=dd, h_raw=h_raw, h=h, h_apply=h_apply, k=kcnt,
                cls=cls, rigid=rigid, W=W, axis_dz=axis_dz, h_fld=h_fld, k_fld=k_fld, fld_trust=fld_trust, mode=mode,
                bend=Dv, bend_fit=bend_fit, offset=off)


def pose_stability(cad, X, front, M, k, P_eval, dof=None):
    """부품 k 의 강체 자세가 실측의 어느 한쪽에 끌려 정해졌는지 본다: 그 부품에 배정된 실측 점을 판 평면의 주축 두 개로 반씩 나눠
    한쪽 반(4가지)을 빼고 다시 맞춘 뒤(전체 정합 자세에서 시작, 대응 거리 뒤 3단계 — IDENT 부터 4단계와 결과가 같고 반복은 절반),
    경로점 P_eval(CAD)이 전체로 맞춘 자리에서 얼마나 벗어나는지.
    실측이 CAD 와 고르게 맞으면 0.0x mm, 한 구역이 CAD 와 다르면(들뜸·변형) 그 구역을 뺄 때 크게 바뀐다. → dict(max_mm, halves[…])"""
    ms = cad.get('mesh')
    if ms:
        idx, tri = mesh_index(cad, ms['front'], M)
        dd, j = idx.query(X, distance_upper_bound=ZONE_ASSIGN_MM)
        sel = np.flatnonzero(np.isfinite(dd) & (ms['zone'][tri[np.minimum(j, len(tri) - 1)]] == k))
    else:
        Cp, _, Zf = posed_cad(cad, M, front)
        dd, j = nn_index(Cp).query(X, distance_upper_bound=ZONE_ASSIGN_MM, workers=-1)
        sel = np.flatnonzero(np.isfinite(dd) & (Zf[np.minimum(j, len(Zf) - 1)] == k))
    mk = cad['zone'][front] == k
    Cf, CNf = cad['P'][front][mk], cad['N'][front][mk]
    E = plane_basis(cad['up'])
    Q = X[sel] @ E
    Q = Q - np.median(Q, 0)
    _, _, Vt = np.linalg.svd(Q[::max(1, len(Q) // 20000)], full_matrices=False)
    base = apply(M[k], P_eval)
    T0, tree = inverse(M[k]), (mesh_index(cad, ms['front'] & (ms['zone'] == k))[0] if ms else nn_index(Cf))
    halves = []
    for a_i in (0, 1):
        u = Q @ Vt[a_i]
        d3 = E @ Vt[a_i]                           # 그 주축의 3D 방향 (지그 좌표)
        for sgn in (1, -1):
            keep = sel[sgn * u < 0]                # sgn 쪽 반을 뺀다
            Tk, inf = icp(X[keep], Cf, CNf, T0, ZONE_SCHED[-3:], tree=tree, quiet=True, dof=dof)
            d = np.linalg.norm(apply(inverse(Tk), P_eval) - base, axis=1)
            v = sgn * d3                           # 뺀 반쪽 방향
            j_ = int(np.argmax(np.abs(v)))
            halves.append(dict(drop='%s%s 쪽 반' % ('+' if v[j_] > 0 else '−', 'xyz'[j_]), dir=v.round(3).tolist(),
                               n=int(len(keep)), rot_deg=rot_angle_axis(inverse(Tk)[1])[0], median_mm=float(np.median(d)),
                               max_mm=float(d.max())))
    return dict(max_mm=max(h['max_mm'] for h in halves), median_mm=max(h['median_mm'] for h in halves), halves=halves)


def arc_s(P, lab, disp):
    """경로마다 시작점부터 토출 점을 따라 잰 호 길이 (접근·이탈 = NaN) — 대시보드 CSV 의 s_mm."""
    s = np.full(len(P), np.nan)
    for L in np.unique(lab):
        idx = np.flatnonzero((lab == L) & disp)
        if len(idx):
            s[idx] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[idx], axis=0), axis=1))]
    return s


# ---------------------------------------------------------------- 입력 찾기 (scan_correct.py 기본값, dashboard.py 목록)
def _walk(d, depth=None):
    """d 아래 파일 (숨김·__MACOSX 폴더와 ._ 파일 제외). depth = 내려갈 하위 폴더 단계 (None = 끝까지)."""
    d = os.path.expanduser(d)
    if not os.path.isdir(d):
        return
    for root, sub, files in os.walk(d):
        if depth is not None and root[len(d):].count(os.sep) >= depth + 1:
            sub[:] = []
            continue
        sub[:] = sorted(s for s in sub if not s.startswith('.') and s != '__MACOSX')
        for fn in sorted(files):
            if not fn.startswith('._'):
                yield os.path.join(root, fn)


def out_name(path, scan, local=True, mode='path', inplane='lock'):
    """결과 폴더 이름: <스캔>__<경로>[__모드][__free] — 대시보드 촬영 스캔은 <일자>_<작업번호>(20261030_001) 라 이름 순 = 작업 순 (2026-10-30 부터, 그 전은 <경로>__<스캔>).
    <경로> = 경로 CSV 이름 (~/Downloads·uploads 바로 밑이 아니면 앞에 폴더 이름), 국소 보정을 끄면 __rigid, 그 밖 모드는 __<모드> (path 는 꼬리 없음),
    판 안까지 맞추면(--inplane free, 2026-11-01 전 방식) 끝에 __free."""
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]
    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    p = stem(path) if parent in ('Downloads', 'uploads') else '%s-%s' % (parent, stem(path))
    tail = '__rigid' if not local else '' if mode == 'path' else '__' + mode
    tail += '__free' if inplane == 'free' else ''
    return re.sub(r'[^\w.\-가-힣]+', '_', '%s__%s%s' % (stem(scan), p, tail))


def path_csv_info(p):
    """대시보드 경로 CSV(첫 줄 # frame=, 그 뒤 # 주석 줄들, 다음 줄 열 이름 seq,label,type…)면 {path, mtime, settings 요약}, 아니면 None.
    # 주석 줄은 몇 줄이든 건너뛴다 (2026-10-30: split_path_strokes.py·recenter_on_land.py 가 첫 줄 뒤에 주석을 붙인 bonding_path1030/path4·5 가 빠졌었다)."""
    try:
        with open(p, encoding='utf-8-sig') as f:
            l1 = f.readline()
            l2 = f.readline()
            for _ in range(20):
                if not l2.lstrip().startswith('#'):
                    break
                l2 = f.readline()
    except (OSError, UnicodeDecodeError):
        return None
    if not (l1.startswith('# frame=') and l2.startswith('seq,label,type')):
        return None
    st = re.search(r'settings: (.*?)(?: faces=\[([^\]]*)\])?\s*$', l1)
    note = ''
    if st:
        kv = dict(re.findall(r'(\w+)=(\S+)', st.group(1)))
        note = ' '.join('%s=%s' % (k, kv[k]) for k in ('mode', 'outer', 'gauge') if k in kv)
        if st.group(2): note += ' 면 %d' % len(st.group(2).split())
    return dict(path=p, mtime=os.path.getmtime(p), note=note.strip())


def list_path_csvs(dirs):
    """dirs 안(한 단계 하위 폴더까지)의 대시보드 경로 CSV, 최근에 바뀐 것부터 (*_corrected.csv 제외)."""
    out = []
    for d in dirs:
        for p in _walk(d, depth=1):
            if p.lower().endswith('.csv') and not p.endswith('_corrected.csv'):
                info = path_csv_info(p)
                if info: out.append(info)
    return sorted(out, key=lambda r: -r['mtime'])


def latest_path_csv(dirs):
    c = list_path_csvs(dirs)
    return c[0]['path'] if c else None


def pcd_header(p, limit=4096):
    """PCD 머리(DATA 줄까지)의 글자 — 실측 스캔인지 가리는 데 쓴다."""
    with open(p, 'rb') as f:
        head = f.read(limit).decode('utf-8', 'ignore')
    return head.split('\nDATA')[0] if '\nDATA' in head else head


def is_scan_pcd(head):
    """실측 스캔 PCD 인가: x y z 필드가 있고, mesh_pcd.py 가 만든 CAD 합성 PCD(# synthetic)가 아니다."""
    f = re.search(r'^FIELDS (.*)$', head, re.M)
    return bool(f) and {'x', 'y', 'z'} <= set(f.group(1).split()) and 'synthetic' not in head


def list_scans(dirs):
    """dirs 안(하위 폴더 포함)의 실측 스캔 PCD, 촬영 시각이 늦은 것부터. 촬영 시각 = 이름의 YYYYMMDD_HHMMSS (zivid_20261027_115940),
    없으면 파일 수정 시각 (대시보드 촬영 <일자>_<작업번호>.pcd 는 수정 시각 = 촬영 시각이라 named 로 친다). 같은 이름·크기의 파일이 여러 폴더에 있으면 dirs 앞쪽 폴더의 것만. → [{path, time, named, points, frame}]"""
    out, seen = [], set()
    for d in dirs:
        for p in _walk(d):
            if not p.lower().endswith('.pcd'): continue
            try:
                head = pcd_header(p)
            except OSError:
                continue
            if not is_scan_pcd(head): continue
            key = (os.path.basename(p), os.path.getsize(p))
            if key in seen: continue
            seen.add(key)
            mt = re.search(r'(20\d{6})_(\d{6})', os.path.basename(p))
            t_ = time.mktime(time.strptime(mt.group(1) + mt.group(2), '%Y%m%d%H%M%S')) if mt else os.path.getmtime(p)
            pts = re.search(r'^POINTS (\d+)', head, re.M)
            fr = re.search(r'frame_id:\s*(\S+)', head)
            job = re.match(r'20\d{6}_\d{3,4}\.pcd$', os.path.basename(p), re.I)
            out.append(dict(path=p, time=t_, named=bool(mt or job), points=int(pts.group(1)) if pts else None,
                            frame=fr.group(1) if fr else ''))
    return sorted(out, key=lambda r: -r['time'])


def latest_scan(dirs):
    c = list_scans(dirs)
    return c[0]['path'] if c else None
