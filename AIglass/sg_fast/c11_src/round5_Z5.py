"""F007 round5 / Z5: 영역 적응형 평활 (CAD 상 평탄/매끄러운 영역에서만, 광선 방향 이동) 전처리 + 재정합.

가설: CAD 가 매끄러운 곳에서 측정 점이 mm 스케일로 울퉁불퉁한 것(국소 2차곡면 잔차 템플 0.024–0.028 mm @1.5 mm)은
      측정 기원 성분을 포함한다. 특징(모서리·주름·단차·빈 픽셀 주변)을 건드리지 않고 매끄러운 영역 안에서만 강건 국소
      2차곡면(MLS) 으로 평활하면, 특징 편향 없이 그 영역의 잔차가 줄고 (전처리 측정 기준) RMSE 가 내려간다.
      단, 그 울퉁불퉁함이 실제 형상(텍스처)이면 낮아진 수치는 '측정 변경 효과'이다 → 원본 PCD 지표와 함께 보고.

연산자 (점 생성/삭제 없음, 같은 인덱스, 각 점은 자기 카메라 광선 위에서만 이동):
  - 픽셀 격자: results/f007_diag/spectral/pixel_grid.npz (row, col; 1점/1픽셀). 광선 (u,v)=(x/z,y/z).
  - 출발 PCD: guided1.0 (results/f002_v3/pcd_guided1.0.npz; v3 평가 계열과 동일 기준).
  - 값: y = K/z (역깊이, K=515²; 평면은 (u,v) 에서 정확히 선형) 를 픽셀 오프셋의 2차식으로 강건 정규화 컨볼루션 적합
        (가우시안 σ=s/2, 반경 s, Tukey c=0.15 mm, IRLS 3회). 지지 = 같은 평활 영역의 연결 성분 픽셀만
        (다른 body/라벨, 특징 건너편과 섞지 않음). 중심 픽셀의 적합값 ŷ → z' = K/ŷ, P' = P·z'/z (광선 방향).
  - 경계 테이퍼: 영역 경계로부터 거리 d_b 에 대해 smoothstep(d_b/1 mm), 지지 피복률 cov<0.3 은 0, 0.3–0.6 선형.
  - 안전장치: |Δz|>0.25 mm 이면 이동하지 않음(특징 의심).
  영역 검출 (공통): 측정 유효 ∧ 비산/혼합 아님 ∧ SOR 유효 ∧ (빈 픽셀·라벨 경계·SOR 제거점·깊이 불연속(jump)) 로부터
        ≥ 1 mm ∧ cos(입사각) ≥ 0.3 ∧ 측정 단차 없음 (1 mm 강건 2차곡면 잔차 |r|>0.1 mm 픽셀이 1.5 mm 이내에 없음).
    변형 A (PCD 만): 측정 점에서 추정한 법선(1 mm·3 mm 척도 강건 2차곡면)의 최대 각도 변화가 1.5 mm·3 mm 이내에서 < t°.
    변형 B (CAD 마스크): 정합된 CAD(v3 R12 자세) 렌더 법선의 최대 각도 변화가 1.5 mm 이내 < t° ∧ CAD 특징
        (주름>10°, 깊이 점프, body 경계, 렌더 누락) 로부터 ≥ e mm. CAD 는 '어디서' 평활할지만 결정, 값은 측정점만 사용.
검증 (dev + 검증 시험만으로 선택, val 미사용, 기준은 결과를 보기 전에 CRIT 에 고정):
  (a) 실측 지그: 평탄부 잔차 감소, 각인/카운터보어 에지 위치·상단 높이 변화, 지그 CAD 잔차.
  (b) SYNTHETIC (실측 아님, 표시): CAD 가시 표면(같은 픽셀 격자, 실측 빈 픽셀 마스크) + 템플 2 mm 굽힘 + 0.05 mm 텍스처
      + 실측 평탄부 고역 잔차 PSD 의 상관 노이즈 + 카메라 5-tap 블러 → guided1.0 → Z5. 굽힘·특징 편향, 텍스처/노이즈 제거율.
  (c) 실측 제품: >5 mm (LP5), >10 mm (LP10) 파장 잔차 신호 변화 (v3 R12 자세, 원 CAD).
  선택: 변형별로 CRIT 통과 후보 중 dev 절단 손실 mean(min(p2pl²,0.09)) (v3 R12 + Y3 변형 메쉬 고정, 제품 dev 점) 최소.
등록: 선택 cfg 의 P' 를 results/f002_v3/pcd_z5_<cfg>.npz 로 저장 → SG_PCD_FILTER=z5_<cfg> 로
      body 별 강체 (R12 설정 p2pl Tukey 0.3, SCHED, 초기값 v3 R12, dev) → Y3 body 별 비강체 cfg (selection.json, dev) → record.
      record 는 전처리 PCD 지표 + metrics_rawpcd(원본) 저장. extra 에 같은 변환/메쉬로 guided1.0 PCD 지표 추가.

사용 (src 에서): SG_SERIES=v3 SG_RIGID_INIT=R12_piecewise_tukey_multistart SG_PCD_FILTER=guided1.0 \
      ../.venv/bin/python round5_Z5.py prep|validate|select|make
      SG_SERIES=v3 SG_RIGID_INIT=R12_piecewise_tukey_multistart SG_PCD_FILTER=z5_<cfg> ../.venv/bin/python round5_Z5.py register
      (Z5_SOLVER=band(기본)|lu: 비강체 SPD 선형계 직접해. band = FFD 격자 대역 순서 + LAPACK 대역 Cholesky, SuperLU 와
       해 상대차 7e-14, 전체 적합 V 차 ≤3e-14 mm 로 검증 (B_t10_e1_s5 재실행). Z5_USE_CACHE=1: 검증된 이전 비강체 캐시 재사용)
      SG_PCD_FILTER=guided1.0 ... round5_Z5.py control   # 대조군(평활 없음, 같은 파이프라인; 기록 안 함)
      ... round5_Z5.py report                            # results/f007_round5/Z5/summary.json
원본 데이터/CAD, 고정 평가 집합, 다른 src 파일, 병렬 작업(round5_Z1..Z4) 파일은 수정하지 않는다.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

R12 = "R12_piecewise_tukey_multistart"
assert os.environ.get("SG_SERIES") == "v3", "SG_SERIES=v3 필요"
assert os.environ.get("SG_RIGID_INIT", R12) == R12
FILT = os.environ.get("SG_PCD_FILTER", "")
assert FILT == "guided1.0" or FILT.startswith("z5_"), "SG_PCD_FILTER=guided1.0 (준비/검증) 또는 z5_<cfg> (등록)"

from common import PCD_SHA256, RESULTS, ROOT, load_pcd, save_json  # noqa: E402

OUT = ROOT / "results" / "f007_round5" / "Z5"
SCR = Path("/private/tmp/claude-501/-Users-woojaejoo-Documents-Hardness-smartglass/"
           "319b2bcf-9c07-4a17-8bc2-b11501f9096f/scratchpad/Z5")
OUT.mkdir(parents=True, exist_ok=True)
SCR.mkdir(parents=True, exist_ok=True)
BASE_PCD = RESULTS / "f002_v3" / "pcd_guided1.0.npz"
PIXGRID = RESULTS / "f007_diag" / "spectral" / "pixel_grid.npz"
Y3_EXP = "Y3_perbody_devsel_trunc"
Y5A_EXP = "Y5_combined_perbody_cfgobj"
Y3_SEL = RESULTS / "f007_round4" / "Y3" / "selection.json"

S0 = 0.2067          # 공칭 픽셀 간격 (mm, z≈515)
KY = 515.0 ** 2      # y = KY / z
JUMP_TAN = np.tan(np.radians(80.0))
BETWEEN_TOL = 0.3
TUKEY_C = 0.15       # mm (광선/깊이 방향 잔차)
IRLS = 3
TAPER_MM = 1.0
MAX_MOVE = 0.25      # mm
D_MISS = 1.0         # mm: 빈 픽셀·라벨 경계·SOR 제거·깊이 불연속으로부터 최소 거리
STEP_THR = 0.1       # mm: 1 mm 강건 2차곡면 잔차 (단차 0.2 mm 의 절반)
STEP_R = 1.5         # mm
COS_MIN = 0.3
SCALES = (1.5, 3.0, 5.0)
A_T = (8.0, 15.0)            # 변형 A: 최대 법선 각 변화 (deg)
B_SETS = ((2.0, 3.0), (5.0, 1.5), (10.0, 1.0))  # 변형 B: (CAD 법선 각 변화 deg within 1.5 mm, CAD 특징 거리 mm)
TAP5_U = [0.18031549199002958, 0.2122275230680193, 0.21491396988390224, 0.2122275230680193, 0.18031549199002958]
TAP5_V = [0.16958722828237852, 0.21584359995196123, 0.22913834353132045, 0.21584359995196123, 0.16958722828237852]

# 사전 선언 통과 기준 (검증 결과를 보기 전에 고정)
CRIT = dict(
    V1_synth_bend_extra_bias_rms_mm=0.010, V1_synth_bend_extra_bias_absmean_mm=0.010,   # 이동된 템플 점, 무노이즈 & 노이즈
    V2_synth_noiseless_disp_rms_moved_mm=0.010,      # 무노이즈 CAD(블러) 에서 Z5 이동량 RMS (이동된 제품 점)
    V2_synth_noiseless_disp_p99_moved_mm=0.030,
    V2_synth_noiseless_disp_rms_feature_band_mm=0.005,  # CAD 특징 1 mm 이내 제품 평가점
    V3_jig_edge_disp_change_mm=0.02, V3_jig_top_height_loss_change_mm=0.02, V3_jig_resid_rms_increase_mm=0.002,
    V4_real_lp5_change_ratio=0.10, V4_real_lp10_change_ratio=0.05,
)
MKEYS = ("product_all", "product_val", "rim_all", "rim_val", "product_all_unfiltered", "product_val_unfiltered",
         "rim_all_unfiltered", "rim_val_unfiltered")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jload(p):
    return json.loads(Path(p).read_text())


# ================================================================================================ grid / masks
def shifted(A, di, dj, fill):
    out = np.full_like(A, fill)
    H, W = A.shape[:2]
    out[max(0, -di):H - max(0, di), max(0, -dj):W - max(0, dj)] = A[max(0, di):H - max(0, -di), max(0, dj):W - max(0, -dj)]
    return out


NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
NB4 = [(0, 1), (1, 0), (0, -1), (-1, 0)]


def flying_mask(Z):
    """diag_preprocess.flying_mask 와 동일 정의 (깊이 불연속 jump, 혼합, 고립)."""
    valid = np.isfinite(Z)
    s = Z * (S0 / 515.0)
    nvalid = np.zeros(Z.shape, int)
    jump = np.zeros(Z.shape, bool)
    fg = np.full(Z.shape, np.inf)
    bg = np.full(Z.shape, -np.inf)
    for di, dj in NB8:
        Zn = shifted(Z, di, dj, np.nan)
        ok = np.isfinite(Zn) & valid
        nvalid += ok
        jmp = ok & (np.abs(Zn - Z) > s * JUMP_TAN * np.hypot(di, dj))
        jump |= jmp
        fg = np.where(ok, np.minimum(fg, Zn), fg)
        bg = np.where(ok, np.maximum(bg, Zn), bg)
    mixed = jump & (Z - fg > BETWEEN_TOL) & (bg - Z > BETWEEN_TOL)
    isolated = valid & (nvalid <= 2)
    return dict(jump=jump & valid, flagged=(mixed | isolated) & valid)


def blur_masked(Z, K, dzmax=0.3):
    """round4_Y2.blur_masked 와 동일 (에지 보존 정규화 컨볼루션)."""
    R = K.shape[0] // 2
    H, W = Z.shape
    Zp = np.pad(Z, R, constant_values=np.nan)
    num = np.zeros_like(Z); den = np.zeros_like(Z)
    v0 = np.isfinite(Z)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            w = K[dy + R, dx + R]
            Zs = Zp[R + dy:R + dy + H, R + dx:R + dx + W]
            ok = np.isfinite(Zs) & v0 & (np.abs(Zs - Z) < dzmax)
            num += np.where(ok, w * Zs, 0.0); den += np.where(ok, w, 0.0)
    return np.where(v0, num / np.maximum(den, 1e-12), np.nan)


def f_guided(Z, G, r, eps=0.05 ** 2):
    """diag_preprocess.f_guided 와 동일 (guided1.0 재현용, 합성 체인)."""
    k = max(1, int(round(r / S0)))
    zr = np.nanmedian(Z)
    I = np.where(G, Z - zr, 0.0)
    g = G.astype(float)
    box = lambda A: ndimage.uniform_filter(A, 2 * k + 1, mode="constant")
    nb = np.maximum(box(g), 1e-12)
    mI = box(I) / nb
    mII = box(I * I) / nb
    var = np.maximum(mII - mI * mI, 0)
    a = var / (var + eps)
    b = mI - a * mI
    ma = box(a * g) / nb
    mb = box(b * g) / nb
    return np.where(G, ma * I + mb + zr, Z)


def masked_gauss(A, M, sig_px):
    num = ndimage.gaussian_filter(np.where(M, A, 0.0), sig_px, mode="constant")
    den = ndimage.gaussian_filter(M.astype(float), sig_px, mode="constant")
    return np.where(M, num / np.maximum(den, 1e-9), np.nan)


def edt_mm(E):
    return ndimage.distance_transform_edt(~E) * S0


def disk_offsets(r_mm, stride=1):
    k = int(np.ceil(r_mm / S0))
    return [(di, dj) for di in range(-k, k + 1, stride) for dj in range(-k, k + 1, stride)
            if (di * di + dj * dj) * S0 * S0 <= r_mm * r_mm * 1.0001 and (di, dj) != (0, 0)]


def max_normal_angle(N, lab, r_mm, stride=1):
    """각 픽셀: 반경 r 내 같은 라벨 픽셀과의 법선 최대 각 (deg). N 은 (H,W,3) 단위벡터 (무효 = nan)."""
    H, W = lab.shape
    k = int(np.ceil(r_mm / S0))
    Np = np.pad(N, ((k, k), (k, k), (0, 0)), constant_values=np.nan)
    Lp = np.pad(lab, k, constant_values=-99)
    mind = np.ones((H, W))
    for di, dj in disk_offsets(r_mm, stride):
        Nn = Np[k + di:k + di + H, k + dj:k + dj + W]
        Ln = Lp[k + di:k + di + H, k + dj:k + dj + W]
        d = np.einsum("ijk,ijk->ij", N, Nn)
        ok = (Ln == lab) & np.isfinite(d)
        mind = np.where(ok, np.minimum(mind, d), mind)
    out = np.degrees(np.arccos(np.clip(mind, -1, 1)))
    return np.where(np.isfinite(N[..., 0]), out, np.nan)


# ================================================================================================ robust local quadric
MON = [(p, d - p) for d in range(5) for p in range(d + 1)]
BASIS = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
_KC = {}


def _kernels(k):
    if k not in _KC:
        dr, dc = np.mgrid[-k:k + 1, -k:k + 1].astype(float)
        disk = dr ** 2 + dc ** 2 <= k * k * 1.0001
        sig = k / 2.0
        G = np.where(disk, np.exp(-(dr ** 2 + dc ** 2) / (2 * sig * sig)), 0.0)
        a, b = dc / k, dr / k
        # 상관(correlation) = 뒤집은 커널의 컨볼루션
        _KC[k] = ({pq: (G * a ** pq[0] * b ** pq[1])[::-1, ::-1].copy() for pq in MON}, float(G.sum()))
    return _KC[k]


def quad_fit(Y, Wt, k, centers, grad=False):
    """정규화 컨볼루션 가중 2차곡면 적합: 각 center 픽셀에서 Σ_j K(j-i) Wt_j (Y_j - φ(Δ)c)² 최소.
    반환 yhat (H,W; center 외 nan), cov (= Σ K Wt / Σ K), [gy_c, gy_r (픽셀당 기울기)]."""
    Ks, gs = _kernels(k)
    M = {pq: fftconvolve(Wt, Ks[pq], mode="same") for pq in MON}
    WY = Wt * Y
    Rr = {pq: fftconvolve(WY, Ks[pq], mode="same") for pq in BASIS}
    idx = np.nonzero(centers)
    n = len(idx[0])
    A = np.empty((n, 6, 6))
    for i, (p1, q1) in enumerate(BASIS):
        for j, (p2, q2) in enumerate(BASIS):
            A[:, i, j] = M[(p1 + p2, q1 + q2)][idx]
    rhs = np.stack([Rr[pq][idx] for pq in BASIS], 1)
    m00 = np.maximum(A[:, 0, 0], 1e-12)
    ridge = np.array([0, 1e-8, 1e-8, 1e-5, 1e-5, 1e-5])
    A[:, np.arange(6), np.arange(6)] += ridge[None] * m00[:, None]
    ok = A[:, 0, 0] > 1e-6
    c = np.full((n, 6), np.nan)
    if ok.any():
        c[ok] = np.linalg.solve(A[ok], rhs[ok][..., None])[..., 0]
    yhat = np.full(Y.shape, np.nan); yhat[idx] = c[:, 0]
    cov = np.full(Y.shape, 0.0); cov[idx] = A[:, 0, 0] / gs
    if grad:
        gc = np.full(Y.shape, np.nan); gr = np.full(Y.shape, np.nan)
        gc[idx] = c[:, 1] / k; gr[idx] = c[:, 2] / k
        return yhat, cov, gc, gr
    return yhat, cov


def robust_quad(Y, S, k, grad=False, c=TUKEY_C, iters=IRLS):
    """S: 지지=중심 픽셀 마스크. Tukey IRLS. 반환 yhat, resid(r=Y-yhat on S), cov0 (비가중 피복률), [gc, gr]."""
    Yr = np.where(S, Y, 0.0)
    ref = float(np.median(Y[S])) if S.any() else 0.0
    Yr = np.where(S, Yr - ref, 0.0)
    Wt = S.astype(float)
    cov0 = None
    out = None
    for it in range(iters):
        out = quad_fit(Yr, Wt, k, S, grad=grad)
        if cov0 is None:
            cov0 = out[1]
        r = np.where(S, Yr - out[0], 0.0)
        u = r / c
        Wt = np.where(S & (np.abs(u) < 1) & np.isfinite(u), (1 - u * u) ** 2, 0.0)
    yhat = out[0] + ref
    r = np.where(S, Y - yhat, np.nan)
    if grad:
        return yhat, r, cov0, out[2], out[3]
    return yhat, r, cov0


def per_region(fn, Y, regions, k, min_px=1, **kw):
    """regions: int 영상 (0 = 제외). 각 영역 bbox(+k) 에서 fn 실행 후 결과 합성."""
    H, W = Y.shape
    objs = ndimage.find_objects(regions)
    outs = None
    for lab_id, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        r0, r1 = max(0, sl[0].start - k - 1), min(H, sl[0].stop + k + 1)
        c0, c1 = max(0, sl[1].start - k - 1), min(W, sl[1].stop + k + 1)
        Sc = regions[r0:r1, c0:c1] == lab_id
        if Sc.sum() < min_px:
            continue
        res = fn(Y[r0:r1, c0:c1], Sc, k, **kw)
        if outs is None:
            outs = [np.full((H, W), np.nan) for _ in res]
        for o, rr in zip(outs, res):
            o[r0:r1, c0:c1][Sc] = rr[Sc]
    return outs


# ================================================================================================ context
class Ctx:
    """격자, 렌더(v3 R12 자세 CAD), 비산 마스크, 라벨 영상. prep 단계에서 캐시."""

    def __init__(self):
        from evaluate import load_sets
        self.SETS = load_sets()
        self.Praw = load_pcd()
        z = np.load(BASE_PCD)
        assert str(z["source_sha256"]) == PCD_SHA256
        self.Pb = z["P"].astype(np.float64)
        g = np.load(PIXGRID)
        self.row, self.col = g["row"].astype(int), g["col"].astype(int)
        self.H, self.W = int(self.row.max() + 1), int(self.col.max() + 1)
        H, W = self.H, self.W
        IDX = np.full((H, W), -1, np.int64)
        IDX[self.row, self.col] = np.arange(len(self.Praw))
        assert (IDX >= 0).sum() == len(self.Praw), "1 점/1 픽셀 위반"
        self.IDX = IDX
        self.pm = IDX >= 0
        self.ids = IDX[self.pm]
        f = SCR / "prep.npz"
        if not f.exists():
            self._prep(f)
        d = np.load(f)
        for k in d.files:
            setattr(self, k, d[k])
        # 라벨 / 유효 영상
        self.lab_img = np.full((H, W), -2); self.lab_img[self.pm] = self.SETS["label"][self.ids]
        self.val_img = np.zeros((H, W), bool); self.val_img[self.pm] = self.SETS["valid"][self.ids]
        self.split_img = np.full((H, W), -1); self.split_img[self.pm] = self.SETS["split"][self.ids]
        self.rim_img = np.zeros((H, W), bool); self.rim_img[self.pm] = self.SETS["rim"][self.ids]
        self.rayn = np.sqrt(self.RU ** 2 + self.RV ** 2 + 1)
        self.Zb = self.to_img(self.Pb[:, 2])
        self.Zraw = self.to_img(self.Praw[:, 2])

    def to_img(self, v, fill=np.nan):
        A = np.full((self.H, self.W) + np.shape(v)[1:], fill, dtype=float)
        A[self.row, self.col] = v
        return A

    def _prep(self, f):
        from cad_io import load_cached
        from expt import EXP_DIR
        from scene import CAD_CACHE, CadScene
        from segment import BODIES
        t0 = time.time()
        H, W = self.H, self.W
        P = self.Praw
        u, v = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]

        def design(a, b, deg=5):
            return np.stack([a ** i * b ** j for i in range(deg + 1) for j in range(deg + 1 - i)], 1)
        cn, rn = (self.col - W / 2) / (W / 2), (self.row - H / 2) / (H / 2)
        fit = self.SETS["split"] != 1  # 광선 모델에 val 점 미사용 (Y2 와 동일)
        A = design(cn[fit], rn[fit])
        cu, *_ = np.linalg.lstsq(A, u[fit], rcond=None)
        cv, *_ = np.linalg.lstsq(A, v[fit], rcond=None)
        rr, cc = np.mgrid[0:H, 0:W]
        Af = design(((cc - W / 2) / (W / 2)).ravel(), ((rr - H / 2) / (H / 2)).ravel())
        RU = (Af @ cu).reshape(H, W); RV = (Af @ cv).reshape(H, W)
        RU[self.row, self.col] = u; RV[self.row, self.col] = v  # 측정 픽셀은 정확한 광선
        Zraw = np.full((H, W), np.nan); Zraw[self.row, self.col] = P[:, 2]
        F = flying_mask(Zraw)
        # CAD 렌더 (지그/마그넷 T_jig, body = v3 R12 자세)
        parts = load_cached(CAD_CACHE)
        Tz = np.load(EXP_DIR / R12 / "transforms.npz")
        D = np.stack([RU, RV, np.ones((H, W))], -1).reshape(-1, 3)
        Dn = D / np.linalg.norm(D, axis=1, keepdims=True)
        T_jig = self.SETS["T_jig"]
        scenes = [(0, CadScene(parts, groups=("jig",)), T_jig), (6, CadScene(parts, groups=("magnet",)), T_jig)]
        scenes += [(b, CadScene(parts, groups=("product",), names=ns), Tz[f"T_WC_body{b}"]) for b, (_, ns) in BODIES.items()]
        t = np.full(len(Dn), np.inf); lab = np.full(len(Dn), -1)
        Nc = np.zeros((len(Dn), 3)); XW = np.zeros((len(Dn), 3))
        for code, sc, T in scenes:
            R = T[:3, :3]
            o = np.tile(T[:3, 3], (len(Dn), 1))
            r = sc.raycast(o, Dn @ R.T)
            better = r["hit"] & (r["t"] < t)
            t[better] = r["t"][better]; lab[better] = code
            Nc[better] = r["n"][better] @ R
            XW[better] = o[better] + (Dn[better] @ R.T) * r["t"][better, None]
        hit = np.isfinite(t)
        Nc *= -np.sign((Nc * Dn).sum(1))[:, None]
        Nc[~hit] = np.nan
        zc = np.where(hit, t * Dn[:, 2], np.nan)
        cosi = np.abs((Nc * Dn).sum(1))
        np.savez_compressed(f, RU=RU, RV=RV, jump=F["jump"], flagged=F["flagged"], z_cad=zc.reshape(H, W),
                            lab_r=lab.reshape(H, W), N_cad=Nc.reshape(H, W, 3), cos_cad=cosi.reshape(H, W),
                            XW=XW.reshape(H, W, 3))
        log(f"prep done {time.time() - t0:.0f}s, render hit {hit.mean():.3f}")

    # ---------------------------------------------------------------- CAD 특징 맵 (변형 B, 합성 평가)
    def cad_maps(self):
        """CAD 렌더 특징 맵. 법선은 렌더 깊이(정확한 CAD 표면 위치)에서 0.6 mm 척도 2차곡면으로 계산
        (open3d 면 법선은 퇴화(sliver) 삼각형에서 부정확하므로 사용하지 않음)."""
        f = SCR / "cad_maps.npz"
        if f.exists():
            d = np.load(f)
            return {k: d[k] for k in d.files}
        labr, zc = self.lab_r, self.z_cad
        sup = (labr >= 0) & np.isfinite(zc)
        N = depth_normals(self, zc, np.where(sup, labr + 1, 0), 0.6)
        E = ~sup
        s = zc * (S0 / 515.0)
        for di, dj in NB4:
            Nn = shifted(N, di, dj, np.nan)
            ln = shifted(labr, di, dj, -9)
            Zn = shifted(zc, di, dj, np.nan)
            ang = np.degrees(np.arccos(np.clip(np.einsum("ijk,ijk->ij", N, Nn), -1, 1)))
            E |= (ln != labr) | ~np.isfinite(Zn) | (np.nan_to_num(ang, nan=0) > 10) | (np.abs(Zn - zc) > s * JUMP_TAN)
        d_feat = edt_mm(E)
        maxang = max_normal_angle(np.where(sup[..., None], N, np.nan), labr, 1.5)
        ray = np.stack([self.RU, self.RV, np.ones_like(self.RU)], -1) / self.rayn[..., None]
        cosd = np.abs(np.einsum("ijk,ijk->ij", N, ray))
        fn = np.einsum("ijk,ijk->ij", N, np.nan_to_num(self.N_cad))
        out = dict(d_feat=d_feat, maxang15=maxang, E_cad=E, N_depth=N, cos_depth=cosd,
                   facenormal_agree_deg=np.degrees(np.arccos(np.clip(np.abs(fn), 0, 1))))
        np.savez_compressed(f, **out)
        return out


def depth_normals(ctx, Z, regions, rs, robust=False):
    """깊이 영상 Z 의 국소 2차곡면(역깊이) 적합 기울기로부터 카메라 좌표 단위 법선 (카메라 쪽)."""
    k = max(2, int(round(rs / S0)))
    Y = np.where(regions > 0, KY / np.where(np.isfinite(Z), Z, 1.0), np.nan)
    if robust:
        fn = lambda Yc, Sc, kk: robust_quad(Yc, Sc, kk, grad=True)
    else:
        fn = lambda Yc, Sc, kk: robust_quad(Yc, Sc, kk, grad=True, iters=1)
    yhat, r, cov, gc, gr = per_region(fn, Y, regions, k)
    return normals_from_fit(ctx, yhat, gc, gr)


def normals_from_fit(ctx, yhat, gc, gr):
    z = KY / yhat
    zc_ = -KY * gc / yhat ** 2; zr_ = -KY * gr / yhat ** 2
    RUc, RUr = np.gradient(ctx.RU, axis=1), np.gradient(ctx.RU, axis=0)
    RVc, RVr = np.gradient(ctx.RV, axis=1), np.gradient(ctx.RV, axis=0)
    ray = np.stack([ctx.RU, ctx.RV, np.ones_like(ctx.RU)], -1)
    Pc = zc_[..., None] * ray + z[..., None] * np.stack([RUc, RVc, np.zeros_like(RUc)], -1)
    Pr = zr_[..., None] * ray + z[..., None] * np.stack([RUr, RVr, np.zeros_like(RUr)], -1)
    n = np.cross(Pc, Pr)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    n *= -np.sign(np.einsum("ijk,ijk->ij", n, ray))[..., None]
    return n


# ================================================================================================ Z5 operator
def detect(ctx, Z, flagged=None, jump=None):
    """측정 깊이 영상 Z (H,W) 에서 공통 마스크 성분과 변형 A 의 법선 변화 계산 (PCD 만 사용)."""
    H, W = Z.shape
    meas = np.isfinite(Z)
    if flagged is None:
        F = flying_mask(Z)
        flagged, jump = F["flagged"], F["jump"]
    lab = np.where(meas, ctx.lab_img, -2)
    sup = meas & ~flagged & ctx.val_img
    # 라벨 경계 (빈 픽셀 = -2, SOR 제거/비산 = -3 으로 취급)
    labx = np.where(sup, lab, np.where(meas, -3, -2))
    Bd = np.zeros((H, W), bool)
    for di, dj in NB4:
        Bd |= shifted(labx, di, dj, -2) != labx
    Bd |= ~sup
    d_bnd = edt_mm(Bd)
    d_jump = edt_mm(jump)
    Y = np.where(sup, KY / np.where(meas, Z, 1.0), np.nan)
    regions = np.where(sup, labx + 4, 0).astype(int)  # 라벨별 지지 (값 = label+4 > 0)
    out = {}
    for rs in (1.0, 3.0):
        k = int(round(rs / S0))
        yhat, r, cov, gc, gr = per_region(lambda Yc, Sc, kk: robust_quad(Yc, Sc, kk, grad=True), Y, regions, k)
        n = normals_from_fit(ctx, yhat, gc, gr)
        ray = np.stack([ctx.RU, ctx.RV, np.ones_like(ctx.RU)], -1)
        out[f"n{rs}"] = n
        if rs == 1.0:
            out["r1"] = r
            out["cos_pcd"] = np.abs(np.einsum("ijk,ijk->ij", n, ray / ctx.rayn[..., None]))
    step = sup & (np.abs(np.nan_to_num(out["r1"])) > STEP_THR)
    d_step = edt_mm(step)
    labn = np.where(sup, lab, -9)
    ma1 = max_normal_angle(np.where(sup[..., None], out["n1.0"], np.nan), labn, 1.5)
    ma3 = max_normal_angle(np.where(sup[..., None], out["n3.0"], np.nan), labn, 3.0, stride=2)
    common = sup & (d_bnd >= D_MISS) & (d_jump >= D_MISS) & (d_step > STEP_R)
    return dict(sup=sup, common=common, ma1=ma1, ma3=ma3, cos_pcd=out["cos_pcd"], lab=lab, d_bnd=d_bnd, flagged=flagged,
                n_step=int(step.sum()))


def masks(ctx, det, cadm):
    """후보 마스크: A_t{t}, B_t{t}_e{e}."""
    M = {}
    com = det["common"]
    for t in A_T:
        M[f"A_t{t:g}"] = com & (det["cos_pcd"] >= COS_MIN) & (np.nan_to_num(det["ma1"], nan=99) < t) & \
                         (np.nan_to_num(det["ma3"], nan=99) < t)
    for t, e in B_SETS:
        M[f"B_t{t:g}_e{e:g}"] = com & (ctx.lab_r == det["lab"]) & (cadm["cos_depth"] >= COS_MIN) & \
                                (np.nan_to_num(cadm["maxang15"], nan=99) < t) & (cadm["d_feat"] >= e)
    return M


def smooth(ctx, Z, mask, s_mm):
    """마스크 영역(연결 성분별)에서 강건 2차곡면 평활 → 새 깊이 영상 Z' (마스크 밖 불변), 이동량 정보."""
    k = int(round(s_mm / S0))
    comp, ncomp = ndimage.label(mask, structure=np.ones((3, 3)))
    Y = np.where(mask, KY / np.where(np.isfinite(Z), Z, 1.0), np.nan)
    res = per_region(lambda Yc, Sc, kk: robust_quad(Yc, Sc, kk), Y, comp, k, min_px=50)
    if res is None:
        return Z.copy(), dict(n_comp=int(ncomp), n_big_rejected=0, moved=np.zeros(Z.shape, bool))
    yhat, r, cov = res
    zf = KY / yhat
    dz = zf - Z
    # 테이퍼: 성분 경계 거리 (마스크 밖까지의 거리), 피복률
    d_b = ndimage.distance_transform_edt(mask) * S0
    x = np.clip(d_b / TAPER_MM, 0, 1)
    tap = x * x * (3 - 2 * x)
    tap *= np.clip((np.nan_to_num(cov) - 0.3) / 0.3, 0, 1)
    big = np.abs(np.nan_to_num(dz)) > MAX_MOVE
    tap = np.where(np.isfinite(dz) & ~big & mask, tap, 0.0)
    dzt = np.where(tap > 0, tap * np.nan_to_num(dz), 0.0)
    return Z + dzt, dict(n_comp=int(ncomp), n_big_rejected=int((big & mask).sum()), moved=dzt != 0)


def apply_to_points(ctx, P, Zf):
    """깊이 영상 Z' → 점 좌표 (광선 방향 스케일). 이동 없는 점은 그대로."""
    z_new = Zf[ctx.row, ctx.col]
    sc = z_new / P[:, 2]
    sc = np.where(np.isfinite(sc), sc, 1.0)
    return P * sc[:, None]


# ================================================================================================ validation helpers
def rstat(x):
    x = np.asarray(x)[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), rms=float(np.sqrt(np.mean(x ** 2))), mean=float(np.mean(x)),
                p99_abs=float(np.percentile(np.abs(x), 99)), max_abs=float(np.abs(x).max()))


class Jig:
    """실측 지그: 각인/카운터보어 에지(CAD 렌더 단차) 위치·상단 높이, 지그 CAD 잔차 (diag_preprocess.Ctx 와 같은 정의)."""

    def __init__(self, ctx):
        from cad_io import load_cached
        from scene import CAD_CACHE, CadScene
        self.ctx = ctx
        self.SJ = CadScene(load_cached(CAD_CACHE), groups=("jig",))
        self.T = ctx.SETS["T_jig"]
        lab, valid = ctx.SETS["label"], ctx.SETS["valid"]
        good = np.zeros(len(ctx.Praw), bool); good[ctx.ids] = ~ctx.flagged[ctx.pm]
        self.jig_idx = np.nonzero((lab == 0) & valid & good)[0]
        zc, labr = ctx.z_cad, ctx.lab_r
        jig_r = labr == 0
        far_nonjig = ndimage.distance_transform_edt(labr == 0) * S0 > 2.0
        E = np.zeros(zc.shape, bool)
        for di, dj in NB4:
            zn = shifted(zc, di, dj, np.nan); ln = shifted(labr, di, dj, -1)
            E |= jig_r & (ln == 0) & (np.abs(zn - zc) > 0.1)
        self.edge_dist = edt_mm(E)
        wpx = 2 * int(round(1.0 / S0)) + 1
        ztop = ndimage.minimum_filter(np.where(jig_r, zc, np.inf), wpx)
        zbot = ndimage.maximum_filter(np.where(jig_r, zc, -np.inf), wpx)
        self.step_H = zbot - ztop
        self.zmid = 0.5 * (zbot + ztop)
        self.region = jig_r & far_nonjig & (ctx.lab_img == 0)
        top = np.where(jig_r, zc, np.nan) < self.zmid
        self.step = self.region & (self.step_H >= 0.3) & (self.edge_dist <= 1.0)
        bnd = np.zeros_like(self.step)
        for di, dj in NB4:
            bnd |= self.step & top & shifted(self.step & ~top, di, dj, False)
        self.edge_len = float(bnd.sum() * S0)
        dz0 = self.ray_dz(ctx.Pb)
        self.inl = np.zeros((ctx.H, ctx.W), bool)
        self.inl[ctx.row[self.jig_idx], ctx.col[self.jig_idx]] = np.abs(dz0) <= 0.3
        self.flat = self.region & (self.edge_dist > 2.0) & self.inl

    def ray_dz(self, Pf):
        X = Pf[self.jig_idx]
        d = X / np.linalg.norm(X, axis=1, keepdims=True)
        r = self.SJ.raycast(np.tile(self.T[:3, 3], (len(d), 1)), d @ self.T[:3, :3].T)
        return X[:, 2] - np.where(r["hit"], r["t"] * d[:, 2], np.nan)

    def metrics(self, Pf, moved_pt=None):
        from scene import transform
        ctx = self.ctx
        c = self.SJ.closest(transform(self.T, Pf[self.jig_idx]))
        inl = c["dist"] <= 0.3
        out = dict(jig_p2pl_corr=rstat(c["p2pl"][inl]), jig_ratio=float(inl.mean()))
        dz = self.ray_dz(Pf)
        img = np.full((ctx.H, ctx.W), np.nan)
        img[ctx.row[self.jig_idx], ctx.col[self.jig_idx]] = dz
        img[~self.inl] = np.nan
        # 평탄부 (CAD 에지 > 2 mm): 원 잔차 및 σ=3 mm 고역 잔차
        fl = self.flat & np.isfinite(img)
        hp = img - masked_gauss(np.nan_to_num(img), fl, 3.0 / S0)
        out["flat_dz"] = rstat(img[fl]); out["flat_hp3"] = rstat(hp[fl])
        if moved_pt is not None:
            mv = np.zeros((ctx.H, ctx.W), bool); mv[ctx.row, ctx.col] = moved_pt
            out["flat_hp3_moved"] = rstat(hp[fl & mv]); out["flat_moved_frac"] = float(mv[fl].mean())
        st = self.step & np.isfinite(img)
        zc = ctx.z_cad
        zm = zc + img
        top_cad = st & (zc < self.zmid); top_meas = st & (zm < self.zmid)
        out["edge_disp_mm"] = float((top_cad.sum() - top_meas.sum()) * S0 * S0 / max(self.edge_len, 1e-9))
        near = st & (self.edge_dist <= 0.4)
        out["top_height_loss_mm"] = float(np.nanmean(img[near & (zc < self.zmid)]))
        out["bottom_fill_mm"] = float(-np.nanmean(img[near & (zc >= self.zmid)]))
        out["edge_band_0-0.4_rms"] = rstat(img[self.region & np.isfinite(img) & (self.edge_dist < 0.4)])["rms"]
        out["n_step_px"] = int(st.sum())
        return out


class Real:
    """실측 제품 잔차 (v3 R12 자세 원 CAD / Y3 변형 메쉬), LP5/LP10 신호 변화, dev 절단 손실."""

    def __init__(self, ctx):
        from cad_io import load_cached
        from expt import EXP_DIR
        from nonrigid_experiments import bodies
        from scene import CAD_CACHE, CadScene
        from segment import BODIES
        self.ctx = ctx
        parts = load_cached(CAD_CACHE)
        self.BSC = {b: CadScene(parts, groups=("product",), names=ns) for b, (_, ns) in BODIES.items()}
        Tz = np.load(EXP_DIR / R12 / "transforms.npz")
        self.T12 = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
        B = bodies()
        D = np.load(EXP_DIR / Y3_EXP / "deformed_vertices.npz")
        self.Y3SC = {}
        for b, db in B.items():
            db.V = np.vstack([D[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
            self.Y3SC[b] = db.scene()
        lab, valid, split = ctx.SETS["label"], ctx.SETS["valid"], ctx.SETS["split"]
        self.prod_idx = np.nonzero((lab >= 1) & valid)[0]
        self.dev_idx = np.nonzero((lab >= 1) & valid & (split == 0))[0]
        self.lab = lab
        r0, d0 = self.p2pl(ctx.Pb, self.prod_idx, self.BSC)
        self.r0 = r0; self.corr0 = np.isfinite(d0) & (d0 <= 0.3)

    def p2pl(self, Pf, idx, scenes):
        from scene import transform
        r = np.full(len(Pf), np.nan); d = np.full(len(Pf), np.nan)
        for b, T in self.T12.items():
            ii = idx[self.lab[idx] == b]
            c = scenes[b].closest(transform(T, Pf[ii]))
            r[ii], d[ii] = c["p2pl"], c["dist"]
        return r, d

    def lp(self, Pf, moved_pt):
        ctx = self.ctx
        r1, _ = self.p2pl(Pf, self.prod_idx, self.BSC)
        r0 = self.r0
        out = {}
        for sig_mm, key in ((0.94, "lp5"), (1.87, "lp10")):
            dd, s0, hp0, hp1, mv = [], [], [], [], []
            for b in range(1, 6):
                ii = np.nonzero(self.corr0 & (self.lab == b))[0]
                rr, cc = ctx.row[ii], ctx.col[ii]
                M = np.zeros((ctx.H, ctx.W), bool); M[rr, cc] = True
                A0 = np.zeros((ctx.H, ctx.W)); A0[rr, cc] = r0[ii]
                A1 = np.zeros((ctx.H, ctx.W)); A1[rr, cc] = r1[ii]
                L0 = masked_gauss(A0, M, sig_mm / S0)[rr, cc]; L1 = masked_gauss(A1, M, sig_mm / S0)[rr, cc]
                dd.append(L1 - L0); s0.append(L0); hp0.append(r0[ii] - L0); hp1.append(r1[ii] - L1); mv.append(moved_pt[ii])
            dd, s0, hp0, hp1, mv = map(np.concatenate, (dd, s0, hp0, hp1, mv))
            fin = np.isfinite(dd) & np.isfinite(hp1) & np.isfinite(s0)
            dd, s0, hp0, hp1, mv = dd[fin], s0[fin], hp0[fin], hp1[fin], mv[fin]
            out[key] = dict(sigma_mm=sig_mm, lp_raw_rms=float(np.sqrt(np.mean(s0 ** 2))),
                            lp_change_rms=float(np.sqrt(np.mean(dd ** 2))),
                            lp_change_ratio=float(np.sqrt(np.mean(dd ** 2)) / np.sqrt(np.mean(s0 ** 2))),
                            lp_change_rms_moved=float(np.sqrt(np.mean(dd[mv] ** 2))) if mv.any() else 0.0,
                            hp_base_rms=float(np.sqrt(np.mean(hp0 ** 2))), hp_new_rms=float(np.sqrt(np.mean(hp1 ** 2))),
                            hp_base_rms_moved=float(np.sqrt(np.mean(hp0[mv] ** 2))) if mv.any() else None,
                            hp_new_rms_moved=float(np.sqrt(np.mean(hp1[mv] ** 2))) if mv.any() else None)
        return out

    def local(self, Pf, moved_pt):
        """이동된 제품 dev/val 대응점(기준 PCD 대응)의 국소 RMSE: R12 원 CAD 와 Y3 메쉬 기준."""
        out = {}
        split = self.ctx.SETS["split"]
        for nm, sc in (("R12", self.BSC), ("Y3", self.Y3SC)):
            r0, d0 = self.p2pl(self.ctx.Pb, self.prod_idx, sc)
            r1, d1 = self.p2pl(Pf, self.prod_idx, sc)
            for sp_name, sp in (("dev", 0), ("val", 1)):
                m = np.zeros(len(Pf), bool); m[self.prod_idx] = True
                m &= moved_pt & (split == sp) & (d0 <= 0.3) & (d1 <= 0.3)
                out[f"{nm}_{sp_name}_moved"] = dict(n=int(m.sum()), rmse_base=float(np.sqrt(np.mean(r0[m] ** 2))) if m.any() else None,
                                                   rmse_new=float(np.sqrt(np.mean(r1[m] ** 2))) if m.any() else None)
        return out

    def dev_loss(self, Pf):
        r, d = self.p2pl(Pf, self.dev_idx, self.Y3SC)
        r, d = r[self.dev_idx], d[self.dev_idx]
        inl = d <= 0.3
        return dict(loss_trunc=float(np.mean(np.where(inl, np.minimum(r ** 2, 0.09), 0.09))),
                    ratio=float(inl.mean()), rmse=float(np.sqrt(np.mean(r[inl] ** 2))))


class Synth:
    """SYNTHETIC (실측 아님): v3 R12 자세 CAD 렌더 + 굽힘/텍스처/상관 노이즈 + 5-tap 블러, 실측 빈 픽셀 마스크."""

    def __init__(self, ctx, cadm, region_noise, seed=11):
        rng = np.random.default_rng(seed)
        self.ctx = ctx
        H, W = ctx.H, ctx.W
        good = ctx.pm & np.isfinite(ctx.z_cad)
        self.good = good
        self.Z0 = np.where(good, ctx.z_cad, np.nan)
        lab_r = ctx.lab_r
        isprod = (lab_r >= 1) & (lab_r <= 5)
        self.prod_eval = good & isprod & (ctx.lab_img == lab_r) & ctx.val_img
        self.temple = self.prod_eval & np.isin(lab_r, (2, 3))
        self.N = cadm["N_depth"]  # 렌더 깊이 기반 CAD 법선 (면 법선은 sliver 삼각형에서 부정확)
        self.ray = np.stack([ctx.RU, ctx.RV, np.ones_like(ctx.RU)], -1)
        self.rdotn = np.einsum("ijk,ijk->ij", self.ray, np.nan_to_num(self.N))  # Δz → 법선 변위 계수
        cos = np.nan_to_num(cadm["cos_depth"], nan=1.0)
        self.feat_band = self.prod_eval & (cadm["d_feat"] < 1.0)
        # 노이즈: 실측(기준 PCD) 광선 잔차의 body 별 σ=3 mm 고역, 평탄 영역(region_noise)에서 PSD 추정, RMS 일치
        Pimg = ctx.to_img(ctx.Pb)
        rt = np.linalg.norm(Pimg, axis=-1) - ctx.z_cad * ctx.rayn
        rn = rt * cos
        Mp = region_noise & self.prod_eval & (np.abs(rn) <= 0.3)
        hp = np.zeros((H, W))
        for b in range(1, 6):
            Mb = Mp & (lab_r == b)
            if Mb.any():
                hp[Mb] = (rt - masked_gauss(np.nan_to_num(rt), Mb, 3.0 / S0))[Mb]
        hpn = np.where(Mp, hp * cos, 0.0)
        tgt = float(np.sqrt(np.mean(hpn[Mp] ** 2)))
        sh = (2 * H, 2 * W)
        A = np.where(Mp, hpn, 0.0)
        num = np.fft.irfft2(np.abs(np.fft.rfft2(A, sh)) ** 2, sh)
        den = np.fft.irfft2(np.abs(np.fft.rfft2(Mp.astype(float), sh)) ** 2, sh)
        C = np.where(den > 500, num / np.maximum(den, 1), 0.0)
        ly = np.fft.fftfreq(sh[0]) * sh[0]; lx = np.fft.fftfreq(sh[1]) * sh[1]
        LX, LY = np.meshgrid(lx, ly)
        rl = np.hypot(LX, LY)
        taper = np.where(rl < 60, 0.5 * (1 + np.cos(np.pi * rl / 60)), 0.0)
        psd = np.maximum(np.real(np.fft.fft2(C * taper)), 0.0)
        n = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=psd.shape)) * np.sqrt(psd)))[:H, :W]
        n *= tgt / np.sqrt(np.mean(n[Mp] ** 2))
        self.noise_n = np.where(isprod, n, 0.0)
        self.noise_z = self.noise_n / np.maximum(cos, COS_MIN) / ctx.rayn
        self.noise_info = dict(region="B_t5_e1.5 평탄 영역 ∩ 제품 평가점 ∩ |p2pl|<=0.3 (기준 PCD, v3 R12)", n_px=int(Mp.sum()),
                               hp3_normal_rms_mm=tgt, corr_lag1px=float(C[0, 1] / C[0, 0]), corr_lag3px=float(C[0, 3] / C[0, 0]))
        t = ndimage.gaussian_filter(rng.normal(size=(H, W)), 0.3 / S0)
        t *= 0.05 / np.sqrt(np.mean(t[self.prod_eval] ** 2))
        self.tex_z = np.where(isprod, t, 0.0) / np.maximum(cos, COS_MIN) / ctx.rayn
        XW = ctx.XW
        bend = np.zeros((H, W))
        c_cover = XW[(lab_r == 1) & good].mean(0)
        yW_cam = ctx.SETS["T_jig"][:3, :3].T @ np.array([0, 1.0, 0])
        for b in (2, 3):
            mb = (lab_r == b) & good
            X = XW[mb]; c = X.mean(0)
            _, _, Vt = np.linalg.svd(X - c, full_matrices=False)
            s = (X - c) @ Vt[0]
            if abs((c_cover - c) @ Vt[0] - s.min()) > abs((c_cover - c) @ Vt[0] - s.max()):
                s = -s
            s = (s - s.min()) / (s.max() - s.min())
            bend[mb] = 2.0 * s ** 2 * yW_cam[2]
        self.bend_z = bend
        self.K5 = np.outer(TAP5_V, TAP5_U)

    def measured(self, bb, tt, nn):
        Zt = self.Z0 + bb * self.bend_z + tt * self.tex_z
        Zm = blur_masked(Zt, self.K5, 0.3) + nn * self.noise_z
        return Zt, Zm

    def dn(self, dZ):
        """깊이 차 영상 → 법선 방향 변위 (같은 광선 위)."""
        return dZ * self.rdotn


# ================================================================================================ stages
def stage_prep():
    ctx = Ctx()
    cadm = ctx.cad_maps()
    t0 = time.time()
    det = detect(ctx, ctx.Zb, ctx.flagged, ctx.jump)
    log(f"detect real {time.time() - t0:.0f}s, n_step={det['n_step']}")
    np.savez_compressed(SCR / "det_real.npz", **{k: v for k, v in det.items() if isinstance(v, np.ndarray)})
    M = masks(ctx, det, cadm)
    rep = {}
    lab = ctx.lab_img
    for k, m in M.items():
        rep[k] = dict(n_px=int(m.sum()), frac_product_eval=float(m[(lab >= 1) & ctx.val_img].mean()),
                      frac_jig=float(m[lab == 0].mean()),
                      frac_product_dev=float(m[(lab >= 1) & ctx.val_img & (ctx.split_img == 0)].mean()))
        log(k, rep[k])
    # 마스크 정밀도 (dev 제품점): CAD 특징 1 mm 이내 비율, A 와 B 의 겹침
    devp = (lab >= 1) & ctx.val_img & (ctx.split_img == 0)
    for k, m in M.items():
        rep[k]["dev_frac_within_1mm_cad_feature"] = float((cadm["d_feat"][m & devp] < 1.0).mean()) if (m & devp).any() else None
        rep[k]["dev_median_cad_feature_dist_mm"] = float(np.median(cadm["d_feat"][m & devp])) if (m & devp).any() else None
        rep[k]["dev_cad_maxang15_p95_deg"] = float(np.nanpercentile(cadm["maxang15"][m & devp], 95)) if (m & devp).any() else None
    save_json(rep, OUT / "masks_real.json")
    np.savez_compressed(SCR / "masks_real.npz", **M)


def candidates():
    c = []
    for t in A_T:
        for s in SCALES:
            c.append((f"A_t{t:g}_s{s:g}", f"A_t{t:g}", s))
    for t, e in B_SETS:
        for s in SCALES:
            c.append((f"B_t{t:g}_e{e:g}_s{s:g}", f"B_t{t:g}_e{e:g}", s))
    return c


def run_operator(ctx, Z, Mset, cands, cache=None):
    """Z (기준 깊이) → 후보별 Z'."""
    out = {}
    for name, mk, s in cands:
        t0 = time.time()
        Zf, info = smooth(ctx, Z, Mset[mk], s)
        out[name] = (Zf, info)
    return out


def stage_validate():
    from expt import EXP_DIR  # noqa: F401
    ctx = Ctx()
    cadm = ctx.cad_maps()
    Mreal = dict(np.load(SCR / "masks_real.npz"))
    cands = candidates()
    res = {name: dict(cfg=dict(mask=mk, s_mm=s)) for name, mk, s in cands}
    # ---------------- (c)+(a) 실측
    real = Real(ctx)
    jig = Jig(ctx)
    base_jig = jig.metrics(ctx.Pb)
    base_dev = real.dev_loss(ctx.Pb)
    log("base jig", json.dumps(base_jig)[:300], "base dev", base_dev)
    for name, mk, s in cands:
        t0 = time.time()
        f = SCR / f"real_{name}.npz"
        if f.exists():
            Zf = np.load(f)["Zf"]; info = jload(SCR / f"real_{name}.json")
        else:
            Zf, info = smooth(ctx, ctx.Zb, Mreal[mk], s)
            info = dict(n_comp=info["n_comp"], n_big_rejected=info["n_big_rejected"])
            np.savez_compressed(f, Zf=Zf); (SCR / f"real_{name}.json").write_text(json.dumps(info))
        Pf = apply_to_points(ctx, ctx.Pb, Zf)
        d = np.linalg.norm(Pf - ctx.Pb, axis=1)
        moved = d > 0
        lab = ctx.SETS["label"]
        prod = (lab >= 1)
        r = res[name]
        r["operator"] = info
        r["movement"] = dict(frac_all=float(moved.mean()), frac_product=float(moved[prod].mean()),
                             frac_product_eval=float(moved[prod & ctx.SETS["valid"]].mean()), frac_jig=float(moved[lab == 0].mean()),
                             rms_moved_product_mm=float(np.sqrt(np.mean(d[moved & prod] ** 2))) if (moved & prod).any() else 0.0,
                             max_product_mm=float(d[prod].max()), rms_all_product_mm=float(np.sqrt(np.mean(d[prod] ** 2))))
        r["jig"] = jig.metrics(Pf, moved)
        r["real_lp"] = real.lp(Pf, moved)
        r["real_local"] = real.local(Pf, moved)
        r["dev_loss"] = real.dev_loss(Pf)
        log(f"real {name}: {time.time() - t0:.0f}s moved prod {r['movement']['frac_product_eval']:.3f} rms {r['movement']['rms_moved_product_mm']:.4f} "
            f"lp5 {r['real_lp']['lp5']['lp_change_ratio']:.3f} lp10 {r['real_lp']['lp10']['lp_change_ratio']:.3f} "
            f"jig edge {r['jig']['edge_disp_mm'] - base_jig['edge_disp_mm']:+.4f} top {r['jig']['top_height_loss_mm'] - base_jig['top_height_loss_mm']:+.4f} "
            f"dev loss {base_dev['loss_trunc']:.5f}->{r['dev_loss']['loss_trunc']:.5f} local Y3 dev {r['real_local']['Y3_dev_moved']}")
    save_json(dict(base_jig=base_jig, base_dev=base_dev, res=res), SCR / "validate_real.json")
    # ---------------- (b) 합성
    syn = Synth(ctx, cadm, Mreal["B_t5_e1.5"])
    log("synth noise", syn.noise_info)
    conds = {"S0": (0, 0, 0), "SB": (1, 0, 0), "SN": (0, 0, 1), "STN": (0, 1, 1), "SBN": (1, 0, 1)}
    SF = {}
    for cn, (bb, tt, nn) in conds.items():
        t0 = time.time()
        Zt, Zm = syn.measured(bb, tt, nn)
        Fm = flying_mask(Zm)
        good = np.isfinite(Zm) & ~Fm["flagged"]
        Zg = f_guided(Zm, good, 1.0)
        det = detect(ctx, Zg, Fm["flagged"], Fm["jump"])
        Ms = masks(ctx, det, cadm)
        SF[cn] = dict(Zt=Zt, Zg=Zg, out={})
        for name, mk, s in cands:
            Zf, info = smooth(ctx, Zg, Ms[mk], s)
            SF[cn]["out"][name] = Zf
        log(f"synth {cn} {time.time() - t0:.0f}s")
    pe, tp = syn.prod_eval, syn.temple
    for name, mk, s in cands:
        r = res[name]
        o = {cn: SF[cn]["out"][name] for cn in conds}
        disp = {cn: syn.dn(o[cn] - SF[cn]["Zg"]) for cn in conds}   # Z5 가 만든 법선 변위
        mv = {cn: np.abs(np.nan_to_num(o[cn] - SF[cn]["Zg"])) > 0 for cn in conds}
        err = {cn: syn.dn(o[cn] - SF[cn]["Zt"]) for cn in conds}     # 참값 대비 오차
        errg = {cn: syn.dn(SF[cn]["Zg"] - SF[cn]["Zt"]) for cn in conds}
        sy = {}
        sy["moved_frac_product_eval"] = {cn: float(mv[cn][pe].mean()) for cn in conds}
        sy["S0_disp_moved"] = rstat(disp["S0"][pe & mv["S0"]])
        sy["S0_disp_feature_band"] = rstat(disp["S0"][syn.feat_band])
        sy["S0_disp_product_eval"] = rstat(disp["S0"][pe])
        bm = tp & mv["SB"] & mv["S0"]
        sy["bend_extra_bias_noiseless"] = rstat((disp["SB"] - disp["S0"])[bm])
        bmn = tp & mv["SBN"] & mv["SN"]
        sy["bend_extra_bias_noisy"] = rstat((err["SBN"] - err["SN"])[bmn] - (errg["SBN"] - errg["SN"])[bmn])
        # 노이즈(=실측형 굴곡) 제거: 이동된 제품점에서 (F(SN)-F(S0)) vs (G(SN)-G(S0))
        mn = pe & mv["SN"]
        nin = syn.dn(SF["SN"]["Zg"] - SF["S0"]["Zg"])[mn]
        nout = syn.dn(o["SN"] - o["S0"])[mn]
        sy["noise_moved"] = dict(n=int(mn.sum()), in_rms=float(np.sqrt(np.mean(nin ** 2))), out_rms=float(np.sqrt(np.mean(nout ** 2))),
                                 removed_rms_frac=float(1 - np.sqrt(np.mean(nout ** 2)) / np.sqrt(np.mean(nin ** 2))),
                                 err_rms_guided=float(np.sqrt(np.mean(errg["SN"][mn] ** 2))), err_rms_z5=float(np.sqrt(np.mean(err["SN"][mn] ** 2))))
        # 텍스처 보존: (F(STN)-F(SN)) vs 측정 텍스처 (G(STN)-G(SN)), 이동된 제품점
        mt = pe & mv["STN"] & mv["SN"]
        tin = syn.dn(SF["STN"]["Zg"] - SF["SN"]["Zg"])[mt]
        tout = syn.dn(o["STN"] - o["SN"])[mt]
        ttrue = syn.dn(SF["STN"]["Zt"] - SF["SN"]["Zt"])[mt]
        sy["texture_moved"] = dict(n=int(mt.sum()), true_rms=float(np.sqrt(np.mean(ttrue ** 2))),
                                   measured_in_rms=float(np.sqrt(np.mean(tin ** 2))), out_rms=float(np.sqrt(np.mean(tout ** 2))),
                                   gain=float(np.dot(tout, tin) / np.dot(tin, tin)),
                                   removed_rms_frac=float(1 - np.sqrt(np.mean(tout ** 2)) / np.sqrt(np.mean(tin ** 2))))
        r["synthetic"] = sy
    # ---------------- 판정
    bj = base_jig
    for name, mk, s in cands:
        r = res[name]; sy = r["synthetic"]; jg = r["jig"]; lp = r["real_lp"]
        chk = dict(
            V1_bend_noiseless_rms=sy["bend_extra_bias_noiseless"].get("rms", 0) <= CRIT["V1_synth_bend_extra_bias_rms_mm"],
            V1_bend_noiseless_mean=abs(sy["bend_extra_bias_noiseless"].get("mean", 0)) <= CRIT["V1_synth_bend_extra_bias_absmean_mm"],
            V1_bend_noisy_rms=sy["bend_extra_bias_noisy"].get("rms", 0) <= CRIT["V1_synth_bend_extra_bias_rms_mm"],
            V1_bend_noisy_mean=abs(sy["bend_extra_bias_noisy"].get("mean", 0)) <= CRIT["V1_synth_bend_extra_bias_absmean_mm"],
            V2_disp_rms=sy["S0_disp_moved"].get("rms", 0) <= CRIT["V2_synth_noiseless_disp_rms_moved_mm"],
            V2_disp_p99=sy["S0_disp_moved"].get("p99_abs", 0) <= CRIT["V2_synth_noiseless_disp_p99_moved_mm"],
            V2_feature_band=sy["S0_disp_feature_band"].get("rms", 0) <= CRIT["V2_synth_noiseless_disp_rms_feature_band_mm"],
            V3_edge=abs(jg["edge_disp_mm"] - bj["edge_disp_mm"]) <= CRIT["V3_jig_edge_disp_change_mm"],
            V3_top=abs(jg["top_height_loss_mm"] - bj["top_height_loss_mm"]) <= CRIT["V3_jig_top_height_loss_change_mm"],
            V3_resid=jg["jig_p2pl_corr"]["rms"] - bj["jig_p2pl_corr"]["rms"] <= CRIT["V3_jig_resid_rms_increase_mm"],
            V4_lp5=lp["lp5"]["lp_change_ratio"] <= CRIT["V4_real_lp5_change_ratio"],
            V4_lp10=lp["lp10"]["lp_change_ratio"] <= CRIT["V4_real_lp10_change_ratio"])
        r["checks"] = chk
        r["pass"] = bool(all(chk.values()))
        log(f"{name}: pass={r['pass']} fails={[k for k, v in chk.items() if not v]} bendN {sy['bend_extra_bias_noisy'].get('rms', 0):.4f} "
            f"S0 {sy['S0_disp_moved'].get('rms', 0):.4f} feat {sy['S0_disp_feature_band'].get('rms', 0):.4f} "
            f"noise_rm {sy['noise_moved']['removed_rms_frac']:.2f} tex_rm {sy['texture_moved']['removed_rms_frac']:.2f} "
            f"dev {r['dev_loss']['loss_trunc']:.5f}")
    doc = dict(crit=CRIT, base_jig=base_jig, base_dev=base_dev, synth_noise=syn.noise_info,
               synthetic_label="SYNTHETIC — 실측 검증 아님. 필터 편향/제거율 측정 전용", candidates=res,
               timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
    save_json(doc, OUT / "validation.json")


def stage_select():
    V = jload(OUT / "validation.json")
    sel = {}
    for var in ("A", "B"):
        ok = {k: v for k, v in V["candidates"].items() if k.startswith(var) and v["pass"]}
        if not ok:
            sel[var] = None
            log(f"variant {var}: 통과 후보 없음")
            continue
        best = min(ok, key=lambda k: ok[k]["dev_loss"]["loss_trunc"])
        sel[var] = dict(cfg=best, dev_loss=ok[best]["dev_loss"], n_pass=len(ok),
                        passed=sorted(ok), all_dev_loss={k: v["dev_loss"]["loss_trunc"] for k, v in V["candidates"].items()})
        log(f"variant {var}: {best} dev {ok[best]['dev_loss']} (pass {len(ok)})")
    save_json(dict(criterion="변형별 CRIT 통과 후보 중 dev 절단 손실 (v3 R12 + Y3 메쉬 고정, 제품 dev) 최소; val 미사용",
                   base_dev=V["base_dev"], selection=sel), OUT / "selection.json")
    return sel


def stage_make(names=None):
    ctx = Ctx()
    names = names or [v["cfg"] for v in jload(OUT / "selection.json")["selection"].values() if v]
    for name in names:
        Zf = np.load(SCR / f"real_{name}.npz")["Zf"]
        Pf = apply_to_points(ctx, ctx.Pb, Zf)
        d = np.linalg.norm(Pf - ctx.Pb, axis=1)
        # 광선 보존 검사
        u0, v0 = ctx.Pb[:, 0] / ctx.Pb[:, 2], ctx.Pb[:, 1] / ctx.Pb[:, 2]
        u1, v1 = Pf[:, 0] / Pf[:, 2], Pf[:, 1] / Pf[:, 2]
        ray_err = float(max(np.abs(u1 - u0).max(), np.abs(v1 - v0).max()) / 4.0165e-4)
        note = (f"Z5 영역 적응형 평활 {name}: guided1.0 PCD 에서 출발, 매끄러운 영역(변형 {name[0]})에서만 강건 국소 2차곡면 "
                f"(역깊이) 적합값으로 자기 광선 방향 이동. 점 생성/삭제 없음, 인덱스 동일. 이동 점 {int((d > 0).sum())} "
                f"({(d > 0).mean():.3f}), RMS(이동점) {np.sqrt(np.mean(d[d > 0] ** 2)):.4f} mm, 최대 {d.max():.4f} mm. src/round5_Z5.py")
        np.savez_compressed(RESULTS / "f002_v3" / f"pcd_z5_{name}.npz", P=Pf, source_sha256=np.array(PCD_SHA256),
                            filter=np.array(f"z5_{name}"), base=np.array("guided1.0"), note=np.array(note))
        log(f"wrote pcd_z5_{name}.npz; ray err {ray_err:.2e} px; {note}")


# ================================================================================================ registration (SG_PCD_FILTER=z5_<cfg>)
SCHED_NR = ((0.75, 15), (0.5, 45))
MU, LAM0, TAU, CONV_DISP = 0.05, 1e-6, 0.3, 1e-3
BODY_IDS = (1, 2, 3, 4, 5)
_W = {}


_BAND = {}  # 미지수 개수 3n → (FFD 격자 기반 대역 순서 치환)


def band_perm(dims):
    """FFD 제어점 격자 (lin=(i*ny+j)*nz+k, 미지수 = comp*n+lin) → 긴 축이 가장 느리게 변하는 순서 + 성분 교차 배치.
    반환 p: 원 인덱스 → 새 인덱스. 대역폭 ≈ 3(3 d2 d3 + 3 d3 + 3)."""
    dims = tuple(int(d) for d in dims)
    n = int(np.prod(dims))
    order = np.argsort(dims, kind="stable")[::-1]
    seq = np.arange(n).reshape(dims).transpose(order).ravel()
    pos = np.empty(n, np.int64); pos[seq] = np.arange(n)
    return (pos[None, :] * 3 + np.arange(3)[:, None]).ravel()


def spsolve_band(A, b):
    """SPD 직접해: 격자 대역 순서 치환 후 LAPACK 대역 Cholesky (pbtrf/pbtrs). SuperLU 와 같은 선형계를 정확히 풂
    (차이는 반올림 수준). 치환이 없으면 SuperLU."""
    from scipy.linalg import cho_solve_banded, cholesky_banded
    N = A.shape[0]
    p = _BAND.get(N)
    if p is None:
        return _spsolve_lu(A, b)
    C = A.tocoo(); C.sum_duplicates()
    i, j = p[C.row], p[C.col]
    low = i >= j
    off = (i - j)[low]
    ab = np.zeros((int(off.max()) + 1, N))
    ab[off, j[low]] = C.data[low]
    cb = cholesky_banded(ab, lower=True, check_finite=False)
    bp = np.empty(N); bp[p] = np.asarray(b, float)
    return cho_solve_banded((cb, True), bp, check_finite=False)[p]


def _spsolve_lu(A, b):
    from scipy.sparse.linalg import splu
    lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    return lu.solve(np.asarray(b, float))


SOLVER = os.environ.get("Z5_SOLVER", "band")  # band (대역 Cholesky) | lu (Y3 와 같은 SuperLU)


def _patch():
    import nonrigid
    nonrigid.spsolve = spsolve_band if SOLVER == "band" else _spsolve_lu

    def ffd_displace(self, X, chunk=100000):
        c = getattr(self, "_z5_cache", None)
        if c is None or c[0] is not X:
            self._z5_cache = (X, self.basis(X))
        return self._z5_cache[1] @ self.u
    nonrigid.FFD3D.displace = ffd_displace


def _init_worker(T_path):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    _patch()
    from rigid_experiments import DEV, LAB, P, PARTS
    Tz = np.load(T_path)
    _W.update(P=P, PARTS=PARTS, DEV=DEV, LAB=LAB, body_T={b: Tz[f"T_WC_body{b}"] for b in BODY_IDS})


def _fit_body(task):
    b, cfg = task
    from nonrigid import FFD3D, DeformableBody, fit_ffd3d, shape_metrics
    from nonrigid_experiments import MAX_DISP, STRAIN_P99
    from scene import transform
    from segment import BODIES
    P, DEV, LAB = _W["P"], _W["DEV"], _W["LAB"]
    db = DeformableBody([p for p in _W["PARTS"] if p["name"] in BODIES[b][1]])
    X = transform(_W["body_T"][b], P[DEV[LAB[DEV] == b]])
    t0 = time.time()
    assert cfg["model"] == "ffd3d"
    dims = FFD3D(db.V0.min(0), db.V0.max(0), cfg["h"]).dims
    _BAND.clear(); _BAND[3 * int(np.prod(dims))] = band_perm(dims)
    _, info = fit_ffd3d(db, X, cfg["h"], cfg["lam_b"], cfg["lam_m"], LAM0, d_schedule=SCHED_NR, kernel="tukey", kparam=0.3,
                        conv_disp=CONV_DISP, mu_p2p=MU)
    sm = shape_metrics(db)
    f = info["history"][-1]
    strict = bool(f["d_max"] == SCHED_NR[-1][0] and f["disp_rms"] < CONV_DISP)
    shape_ok = bool(sm["max_disp_mm"] <= MAX_DISP and sm["strain_p99"] <= STRAIN_P99 and sm["flipped_triangles"] == 0)
    return b, dict(cfg=cfg, shape=sm, shape_ok=shape_ok, converged_strict=strict, time_s=time.time() - t0,
                   info={k: v for k, v in info.items() if k != "history"}), db.V.copy()


def brief(m):
    return {k: dict(rmse=m[k].get("rmse_p2pl"), ratio=m[k]["ratio"], n_corr=m[k]["n_corr"]) for k in MKEYS + ("product_dev", "rim_dev")}


def stage_register(nproc=5):
    from evaluate import metrics
    from expt import BODY_NAMES, EXP_DIR, record
    from icp import MeshTarget, icp, pose_diff
    from nonrigid_experiments import GEN_GAP, MAX_DISP, STRAIN_P99, bodies
    from rigid_experiments import BSC, DEV, LAB, P, SCHED, SETS
    from scene import transform
    from segment import BODIES
    cfgname = FILT[3:]
    Pg = np.load(BASE_PCD)["P"].astype(np.float64)
    Praw = load_pcd()
    d = np.linalg.norm(P - Pg, axis=1)
    moved = d > 0
    lab = SETS["label"]
    pchg = dict(base="guided1.0", frac_moved_all=float(moved.mean()), frac_moved_product=float(moved[lab >= 1].mean()),
                frac_moved_product_eval=float(moved[(lab >= 1) & SETS["valid"]].mean()),
                frac_moved_rim_eval=float(moved[(lab >= 1) & SETS["valid"] & SETS["rim"]].mean()),
                rms_moved_mm=float(np.sqrt(np.mean(d[moved] ** 2))), max_mm=float(d.max()),
                rms_vs_raw_product_mm=float(np.sqrt(np.mean(np.sum((P - Praw)[lab >= 1] ** 2, 1)))),
                note="평가 좌표가 매끄러운 영역에서 변경됨 (광선 방향 이동). 점 생성/삭제 없음.")
    T12 = np.load(EXP_DIR / R12 / "transforms.npz")
    T0 = {b: T12[f"T_WC_body{b}"] for b in BODY_IDS}
    # ---- 강체 (R12 설정, 초기값 v3 R12, dev)
    t0 = time.time()
    body_T, infos, conv = {}, {}, True
    for b, (nm, _) in BODIES.items():
        idx = DEV[LAB[DEV] == b]
        Tb, info = icp(P[idx], MeshTarget(BSC[b]), T0[b], mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED)
        body_T[b] = Tb
        conv &= bool(info["converged"])
        rot, tr = pose_diff(T0[b], Tb)
        infos[nm] = dict(converged=info["converged"], iterations=info["iterations"], final=info["final"], n_src=int(len(idx)),
                         delta_vs_R12_rot_deg=rot,
                         delta_vs_R12_disp_rms_mm=float(np.sqrt(np.mean(np.sum((transform(Tb, P[idx]) - transform(T0[b], P[idx])) ** 2, 1)))))
    fit_r = dict(converged=bool(conv), time_s=time.time() - t0, per_body=infos)
    eid_r = f"Z5_{cfgname}_R12"
    Tp = SCR / f"T_{eid_r}.npz"
    nr_cache = SCR / f"nonrigid_{cfgname}.npz"
    use_cache = os.environ.get("Z5_USE_CACHE") == "1" and nr_cache.exists() and Tp.exists()
    if use_cache:  # 캐시된 비강체 결과 재사용: 같은 PCD 로 강체를 다시 풀어 캐시 변환과 일치하는지 확인
        Tc = np.load(Tp)
        dT = max(float(np.abs(Tc[f"T_WC_body{b}"] - body_T[b]).max()) for b in BODY_IDS)
        log(f"rigid re-run vs cached rigid T: max |dT| = {dT:.2e}")
        assert dT < 1e-9, "강체 재실행 결과가 캐시와 다름"
        fit_r["cache_check_max_abs_dT"] = dT
    else:
        np.savez(Tp, **{f"T_WC_body{b}": T for b, T in body_T.items()})
    log(f"rigid done {fit_r['time_s']:.0f}s conv={conv}")
    # 선택(검증 통과 + dev 기준) 된 cfg 만 기록
    selz = jload(OUT / "selection.json")["selection"]
    chosen = [v["cfg"] for v in selz.values() if v]
    assert cfgname in chosen, f"{cfgname} 는 선택되지 않음 (선택={chosen})"
    V = jload(OUT / "validation.json")["candidates"][cfgname]
    assert V["pass"], "검증 미통과 cfg"
    mg, _ = metrics(Pg, SETS, body_T, BSC, BODY_NAMES)
    rec_r, _ = record(eid_r, "F007/F004", f"Z5 region-adaptive smoothing ({cfgname}) PCD + per-body rigid (R12 settings, init v3 R12)",
                      dict(preprocess=dict(name=f"z5_{cfgname}", **V["cfg"], base="guided1.0"),
                           rigid=dict(model="5 rigid bodies p2pl", kernel="tukey", kparam=0.3, schedule=SCHED, init=R12, target="original CAD"),
                           fit_data="dev split only"),
                      P, SETS, body_T, BSC, fit_r,
                      hypothesis="매끄러운 영역에서만 광선 방향 강건 2차곡면 평활한 PCD 로 강체 재정합 (R12 설정)",
                      notes="P = Z5 전처리 PCD (평가 좌표가 매끄러운 영역에서 변경됨). metrics_rawpcd = 원본 PCD, extra.metrics_guided_pcd = guided1.0 PCD (같은 변환).",
                      shape_ok=True, extra=dict(pcd_change=pchg, metrics_guided_pcd=brief(mg), validation=V))
    log(f"recorded {eid_r}")
    # ---- 비강체 (Y3 body 별 cfg, dev)
    _patch()
    sel = {int(b): v for b, v in jload(Y3_SEL)["selection"].items()}
    B = bodies()
    if use_cache:
        zc = np.load(nr_cache)
        meta = json.loads(str(zc["meta"]))
        per, shapes, conv_n, t_fit = meta["per"], meta["shapes"], bool(meta["conv"]), float(meta["t_fit"])
        for b in BODY_IDS:
            B[b].V = zc[f"V_body{b}"]
        solver = "SPD SuperLU MMD_AT_PLUS_A (exact direct; cached run of the previous session, verified)"
        log(f"nonrigid loaded from cache {nr_cache.name} conv={conv_n}")
    else:
        ctxm = mp.get_context("spawn")
        order = sorted(BODY_IDS, key=lambda b: {2: 0, 3: 1, 1: 2, 5: 3, 4: 4}[b])
        with ctxm.Pool(min(nproc, 5), initializer=_init_worker, initargs=(str(Tp),)) as pool:
            outs = pool.map(_fit_body, [(b, sel[b]["cfg"]) for b in order], chunksize=1)
        per, shapes, conv_n, t_fit = {}, {}, True, 0.0
        for b, res, Vb in outs:
            B[b].V = Vb
            nm = BODY_NAMES[b]
            per[nm] = dict(res["info"], model=res["cfg"], converged_strict=res["converged_strict"], time_s=res["time_s"])
            shapes[nm] = res["shape"]
            conv_n &= res["converged_strict"]
            t_fit += res["time_s"]
        np.savez_compressed(nr_cache, **{f"V_body{b}": db.V for b, db in B.items()},
                            meta=json.dumps(dict(per=per, shapes=shapes, conv=bool(conv_n), t_fit=t_fit, fit_r=fit_r, solver=SOLVER),
                                            default=float))
        solver = ("SPD banded Cholesky (LAPACK pbtrf, FFD-lattice band ordering; exact direct, verified = SuperLU to 7e-14 rel.)"
                  if SOLVER == "band" else "SPD SuperLU MMD_AT_PLUS_A (exact direct)")
        log(f"nonrigid fits done t_fit={t_fit:.0f}s conv={conv_n}")
    # 형상 지표는 V 에서 다시 계산해 캐시/결과와 일치 확인
    from nonrigid import shape_metrics
    for b in BODY_IDS:
        sm = shape_metrics(B[b])
        for kk in ("max_disp_mm", "strain_p99", "flipped_triangles"):
            assert abs(sm[kk] - shapes[BODY_NAMES[b]][kk]) < 1e-9, (b, kk)
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    mg, _ = metrics(Pg, SETS, body_T, scenes, BODY_NAMES)
    fit = dict(converged=bool(conv_n), time_s=t_fit, per_body=per,
               convergence_rule="strict: last schedule stage d_max=0.5 reached and disp_rms<1e-3 mm")
    extra = dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim,
                 shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP), rigid_init_exp=eid_r,
                 pcd_change=pchg, metrics_guided_pcd=brief(mg), validation=V,
                 y3_selection={BODY_NAMES[b]: sel[b]["key"] for b in BODY_IDS})
    eid = f"Z5_{cfgname}_Y3"
    title = f"Z5 smoothing ({cfgname}) PCD + Rigid({eid_r}) + per-body Y3 models: " + ", ".join(
        f"{BODY_NAMES[b]}={sel[b]['key']}" for b in BODY_IDS)
    params = dict(preprocess=dict(name=f"z5_{cfgname}", **V["cfg"], base="guided1.0"),
                  body_models={BODY_NAMES[b]: sel[b]["cfg"] for b in BODY_IDS}, lam_0=LAM0, mu_p2p=MU, schedule=SCHED_NR,
                  kernel="tukey", kparam=0.3, rigid_init=eid_r, fit_data="dev split only",
                  solver_patch=solver + ", cached V0 basis (identical math)")
    record(eid, "F007/F008", title, params, P, SETS, body_T, scenes, fit,
           hypothesis="매끄러운 영역의 측정 굴곡을 광선 방향 평활로 줄이면 Y3 대비 (전처리 측정 기준) RMSE·비율 개선; 원본 기준 변화는 정합 이득만",
           notes=("P = Z5 전처리 PCD (평가 좌표가 매끄러운 영역에서 변경됨). metrics_rawpcd = 원본 PCD, extra.metrics_guided_pcd = "
                  "guided1.0 PCD (같은 변환·메쉬). " + ("" if (shape_ok and conv_n) else "INVALID: 형상 일관성/수렴 실패.")),
           shape_ok=shape_ok, extra=extra, deformed={b: db.deformed_parts() for b, db in B.items()})
    log(f"nonrigid done t_fit={t_fit:.0f}s conv={conv_n} shape_ok={shape_ok} gap {gap:.3f}/{gap_rim:.3f}")


def stage_control(nproc=5):
    """대조군 (기록하지 않음): 평활 없는 guided1.0 PCD 로 같은 파이프라인 (강체 R12 설정 재실행 → Y3 비강체).
    Z5 결과의 '정합 변화' 중 강체 재실행 자체의 효과를 분리하기 위함."""
    from evaluate import metrics
    from expt import BODY_NAMES, EXP_DIR
    from icp import MeshTarget, icp
    from nonrigid import shape_metrics
    from nonrigid_experiments import bodies
    from rigid_experiments import BSC, DEV, LAB, P, SCHED, SETS
    from segment import BODIES
    assert FILT == "guided1.0"
    T12 = np.load(EXP_DIR / R12 / "transforms.npz")
    body_T = {}
    for b, (nm, _) in BODIES.items():
        idx = DEV[LAB[DEV] == b]
        body_T[b], _ = icp(P[idx], MeshTarget(BSC[b]), T12[f"T_WC_body{b}"], mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED)
    Tp = SCR / "T_control_guided_R12rerun.npz"
    np.savez(Tp, **{f"T_WC_body{b}": T for b, T in body_T.items()})
    mr, _ = metrics(P, SETS, body_T, BSC, BODY_NAMES)
    _patch()
    sel = {int(b): v for b, v in jload(Y3_SEL)["selection"].items()}
    with mp.get_context("spawn").Pool(min(nproc, 5), initializer=_init_worker, initargs=(str(Tp),)) as pool:
        outs = pool.map(_fit_body, [(b, sel[b]["cfg"]) for b in (2, 3, 1, 5, 4)], chunksize=1)
    B = bodies()
    conv = {}
    for b, res, Vb in outs:
        B[b].V = Vb
        conv[BODY_NAMES[b]] = res["converged_strict"]
    scenes = {b: db.scene() for b, db in B.items()}
    mn, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    mraw, _ = metrics(load_pcd(), SETS, body_T, scenes, BODY_NAMES)
    doc = dict(note="대조군 (실험 기록 아님): guided1.0 PCD, 강체 R12 설정 재실행(초기값 v3 R12, dev) + Y3 body 별 비강체 (dev). "
                    "Z5 와 동일 파이프라인에서 평활만 제외.", solver=SOLVER, converged_strict=conv,
               rigid_guided=brief(mr), nonrigid_guided=brief(mn), nonrigid_raw=brief(mraw),
               shape={BODY_NAMES[b]: {k: v for k, v in shape_metrics(B[b]).items() if k in ("max_disp_mm", "strain_p99", "flipped_triangles")}
                      for b in B})
    save_json(doc, OUT / "control_guided_rerun.json")
    log("control done", json.dumps({k: doc["nonrigid_guided"][k] for k in ("product_val", "rim_val")}))


# ================================================================================================ report
def ceiling(masks_npz=None):
    """상한 분석: Y3/Y5_A (guided1.0 평가) 대응점 잔차에서 매끄러운 영역 마스크 점의 잔차가 0 이 되면 RMSE 는 얼마인가."""
    from evaluate import load_sets
    from expt import EXP_DIR
    E = load_sets()
    g = np.load(PIXGRID)
    M = dict(np.load(masks_npz or SCR / "masks_real.npz"))
    out = {}
    for exp in (Y3_EXP, Y5A_EXP):
        z = np.load(EXP_DIR / exp / "residuals.npz")
        idx, p2pl, p2s = z["idx"], z["p2pl"].astype(float), z["p2s"].astype(float)
        split, rim, inl = E["split"][idx], E["rim"][idx], p2s <= 0.3
        for mk, mimg in M.items():
            m = mimg[g["row"][idx], g["col"][idx]]
            for reg, rm in (("product", np.ones(len(idx), bool)), ("rim", rim)):
                for sp, sm in (("all", np.ones(len(idx), bool)), ("val", split == 1)):
                    a = rm & sm & inl
                    out[f"{exp}|{mk}|{reg}_{sp}"] = dict(
                        rmse=float(np.sqrt(np.mean(p2pl[a] ** 2))), frac_corr_in_mask=float(np.mean(m[a])),
                        mse_share=float(np.sum(p2pl[a & m] ** 2) / np.sum(p2pl[a] ** 2)),
                        local_rmse=float(np.sqrt(np.mean(p2pl[a & m] ** 2))) if (a & m).any() else None,
                        rmse_if_mask_resid_zero=float(np.sqrt(np.sum(p2pl[a & ~m] ** 2) / a.sum())))
    return out


def stage_report():
    from expt import EXP_DIR
    V = jload(OUT / "validation.json")
    S = jload(OUT / "selection.json")
    keys = MKEYS
    def mm(m):
        return {k: dict(rmse=m[k].get("rmse_p2pl"), ratio=m[k]["ratio"], max_abs_p2pl_corr=m[k].get("max_abs_p2pl"),
                        max_p2s_all=m[k].get("max_p2s_all"), n_corr=m[k].get("n_corr")) for k in keys}
    recs = {}
    for exp in (Y3_EXP, Y5A_EXP, R12):
        r = jload(EXP_DIR / exp / "record.json")
        recs[exp] = dict(guided_pcd=mm(r["metrics"]), raw_pcd=mm(r["metrics_rawpcd"]), converged=r["converged"],
                         shape_consistency=r["shape_consistency"])
    z5 = {}
    for var, sel in S["selection"].items():
        if not sel:
            continue
        for stg in ("R12", "Y3"):
            eid = f"Z5_{sel['cfg']}_{stg}"
            f = EXP_DIR / eid / "record.json"
            if not f.exists():
                continue
            r = jload(f)
            ex = r["extra"]
            d = dict(exp_id=eid, preprocessed_pcd=mm(r["metrics"]), raw_pcd=mm(r["metrics_rawpcd"]),
                     guided_pcd={k: dict(rmse=v["rmse"], ratio=v["ratio"]) for k, v in ex["metrics_guided_pcd"].items() if k in keys},
                     converged=r["converged"], shape_consistency=r["shape_consistency"], pass_all=r["pass_all"],
                     pcd_change=ex["pcd_change"])
            if stg == "Y3":
                d.update(gap_product=ex["generalization_gap_product"], gap_rim=ex["generalization_gap_rim"],
                         shape={k: {kk: v[kk] for kk in ("max_disp_mm", "strain_p99", "flipped_triangles")} for k, v in ex["shape"].items()},
                         per_body_conv={k: v["converged_strict"] for k, v in r["fit"]["per_body"].items()})
                y3 = recs[Y3_EXP]["guided_pcd"]
                d["decomposition_vs_Y3_guided_eval"] = {
                    k: dict(total=d["preprocessed_pcd"][k]["rmse"] - y3[k]["rmse"],
                            registration=d["guided_pcd"][k]["rmse"] - y3[k]["rmse"],
                            measurement_change=d["preprocessed_pcd"][k]["rmse"] - d["guided_pcd"][k]["rmse"],
                            ratio_total=d["preprocessed_pcd"][k]["ratio"] - y3[k]["ratio"],
                            ratio_registration=d["guided_pcd"][k]["ratio"] - y3[k]["ratio"],
                            ratio_measurement_change=d["preprocessed_pcd"][k]["ratio"] - d["guided_pcd"][k]["ratio"]) for k in keys}
            z5[eid] = d
    cand = {k: dict(pass_=v["pass"], fails=[c for c, ok in v["checks"].items() if not ok], dev_loss=v["dev_loss"]["loss_trunc"],
                    moved_frac_product_eval=v["movement"]["frac_product_eval"], rms_moved_product=v["movement"]["rms_moved_product_mm"],
                    max_product=v["movement"]["max_product_mm"], lp5=v["real_lp"]["lp5"]["lp_change_ratio"],
                    lp10=v["real_lp"]["lp10"]["lp_change_ratio"],
                    bend_noisy=v["synthetic"]["bend_extra_bias_noisy"], bend_noiseless=v["synthetic"]["bend_extra_bias_noiseless"],
                    S0_moved=v["synthetic"]["S0_disp_moved"], S0_feature_band=v["synthetic"]["S0_disp_feature_band"],
                    noise_removed=v["synthetic"]["noise_moved"]["removed_rms_frac"],
                    texture_removed=v["synthetic"]["texture_moved"]["removed_rms_frac"], texture_gain=v["synthetic"]["texture_moved"]["gain"],
                    jig_flat_hp3_moved=v["jig"].get("flat_hp3_moved"), local=v["real_local"]) for k, v in V["candidates"].items()}
    doc = dict(key="Z5", base_pcd="guided1.0", crit=CRIT, selection=S, candidates=cand, base_jig=V["base_jig"],
               synth_noise=V["synth_noise"], synthetic_label=V["synthetic_label"], experiments=z5, references=recs,
               ceiling=ceiling(), masks=jload(OUT / "masks_real.json"), timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
    if (OUT / "control_guided_rerun.json").exists():
        ctl = jload(OUT / "control_guided_rerun.json")
        doc["control_guided_rerun"] = ctl
        for eid, d in z5.items():
            if eid.endswith("_Y3"):
                c = ctl["nonrigid_guided"]
                d["decomposition_vs_control"] = {k: dict(
                    total=d["preprocessed_pcd"][k]["rmse"] - c[k]["rmse"],
                    registration_due_to_smoothing=d["guided_pcd"][k]["rmse"] - c[k]["rmse"],
                    measurement_change=d["preprocessed_pcd"][k]["rmse"] - d["guided_pcd"][k]["rmse"],
                    ratio_total=d["preprocessed_pcd"][k]["ratio"] - c[k]["ratio"],
                    ratio_registration=d["guided_pcd"][k]["ratio"] - c[k]["ratio"]) for k in keys}
    doc["final_records"] = sorted(z5)
    doc["notes"] = ("평가 좌표가 매끄러운 영역에서 변경됨 (Z5 PCD). 원본(raw) PCD 지표는 같은 변환/메쉬. "
                    "SYNTHETIC 결과는 실측이 아닌 방법 검증용. pcd_z5_A_t15_s5.npz 는 검증 전 생성되었고 V2 미통과 → 미사용(파일 note 에 표시).")
    save_json(doc, OUT / "summary.json")
    log("summary written")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "prep"
    if cmd == "prep":
        assert FILT == "guided1.0"
        stage_prep()
    elif cmd == "validate":
        assert FILT == "guided1.0"
        stage_validate()
    elif cmd == "select":
        stage_select()
    elif cmd == "make":
        stage_make(sys.argv[2:] or None)
    elif cmd == "report":
        stage_report()
    elif cmd == "control":
        stage_control()
    elif cmd == "register":
        assert FILT.startswith("z5_")
        stage_register()
