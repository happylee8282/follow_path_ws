"""edge_sena_v4 — [SYNTHETIC] 합성 측정 조건 SENA 의 그림자측 인공물 생성 모델 (v4, 평가 기반시설 전용).

사양: results/edge_prep/v4/analysis/design.md §3.3 'SENA 생성 모델', design_result.json synthetic_model_recommendation 'SENA'.
하네스(src/edge_harness.py, 수정 안 함)의 Synth.measure('SENA') 는 blur_ea(Ztrue + noise_z + A_add) 로 측정을 만든다.
이 스크립트는 그 A_add (참 깊이 eval_ZC 에 더할 인공물 깊이 영상, mm; 대상 밖·빈 픽셀 0) 를 만든다.

원칙
  - 평가 기반시설이다. 후보 알고리즘이 아니다. CAD 렌더(eval_ZC, render_full.npz)·라벨(eval_LR, eval_LAB)을 쓴다.
  - 보정(모수 선택)과 충실도 검사는 dev 픽셀(eval_SPL == 0)만 쓴다. val 은 쓰지 않는다(보고도 하지 않는다).
  - i.i.d. 이상점 모델을 쓰지 않는다. 인공물은 '측정이 CAD 가장자리 내림 대신 내부 면 연장을 따른다'는 기하 모델이다.
  - 기존 파일은 수정하지 않는다. 산출: results/edge_prep/v4/{sena_model.npz, sena_report.json, sena_README.md, sena_fig*.png}

모델 (사양 (1)–(3))
  (1) 기하: 실측 빈 픽셀 마스크(IDX < 0) 그대로. 유효 픽셀마다 최근접 빈 픽셀 거리 d(px, EDT) 와 방향 k ∈ {+u, −u, +v, −v}
      (edge_analysis_v4 와 같은 정의: |Δcol| ≥ |Δrow| 이면 ±u). 틈 유형: 7×7 안 빈 픽셀 렌더(render_full)가 Ztrue(x) 보다
      0.5 mm 이상 깊으면 '단차 틈'. d > 3 px 픽셀은 7×7 창에 빈 픽셀이 없으므로 최근접 빈 픽셀의 7×7 창도 함께 본다
      (빈 픽셀 렌더가 없음(광선이 아무것도 맞히지 않음) = 깊음).
  (2) 번짐: z_lin(x) = 같은 참 성분(렌더 라벨 같고 깊이 연속)에서 d_E ≥ d(x)+2 px 인 9×9 픽셀로 맞춘 평면의 x 값.
      A_smear = w_k(d)·(z_lin − Ztrue), w_k(d) = min(1, w0_k·exp(−(d−1)/ℓ_k)), 단차 틈의 제품(렌더 라벨) 픽셀만, d < 7.5.
      참 성분 연결: 4-이웃, 같은 렌더 라벨, |Δz| ≤ 0.5 mm 또는 기울기 연속(한쪽 이웃 기준 2차 차분 ≤ 0.5 mm).
      (가파른 면은 이웃 깊이 차가 0.5 mm 를 넘으므로 단순 |Δz| 연결은 가장자리 내림 면을 조각낸다.)
  (3) 스커트: 평가 라벨은 제품인데 렌더는 지그·마그넷인 측정 픽셀. 값 = 같은 body 의 렌더=평가 라벨 제품 픽셀(최근접 픽셀과
      같은 참 성분) 평면 외삽 + 잡음(제품 잡음 수준이 되도록 하네스 잡음에 더하는 독립 공간상관 잡음, 고정 시드).
보정 (사양 (4)): 방향 k × d=1..7 별 'CAD 기준 up' 중앙값과 up>0.3 비율을 실측 dev 와 맞추도록 (w0_k, ℓ_k) 8 모수를 격자 탐색.
  실측 up(주) = −(Zraw − (ZC + O))·RAYN — O 는 edge_analysis_v4.offset_map 의 저주파 자세·변형 오프셋(분석·사양 인용값과 같은 정의).
  보조 upC = −(Zraw − ZC)·RAYN 도 함께 보고한다(판정은 주 정의로, 사전 고정).
  합성 up = −(Z_SENA − Ztrue)·RAYN, 같은 픽셀 집합 (평가 라벨 제품, 렌더=평가 라벨, dev, 측정됨).
충실도 검사 (사양 (4)(5), 필수)
  (4) 28 칸(4 방향 × d 1..7) 모두 |Δ중앙값| ≤ 0.05 mm, |Δ비율| ≤ 0.05.
  (5) 합성 부유점(d ≤ 3.5 px, up > 0.3)에서 CAD-free 단측 외삽 편차 upf 중앙값 |·| ≤ 0.05 mm
      (design §2.1 의 세 설정 R/DSUP/차수 = 5/3/평면, 8/4/2차, 12/5/평면 모두). 실측 dev 값도 같은 구현으로 함께 보고.
실행: cd src && SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python edge_sena_v4.py [plot]
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import edge_harness as eh
from common import save_json

warnings.filterwarnings("ignore", category=RuntimeWarning)
assert eh.SERIES == "v4" and eh.INPUT_FILTER == "guided1.0", "SG_SERIES=v4 SG_PCD_FILTER=guided1.0 로 실행"
OUT = eh.OUTROOT
T0 = time.time()

D = eh._prep_load()
H, W = int(D["H"]), int(D["W"])
PIX = float(D["pixel_mm"])
MEAS = D["IDX"] >= 0
Zraw, ZC = D["Zraw"], D["eval_ZC"]
LR, LAB, SPL = D["eval_LR"], D["eval_LAB"], D["eval_SPL"]
RAYN, COS = D["RAYN"], D["eval_COS"]
PRODC = (1, 2, 3, 4, 5)
DIRS = ("+u", "-u", "+v", "-v")
STEP = 0.5
DMAX = 7
WIN = 4            # 9×9
GAP_SUPPORT = 2    # d_E ≥ d + 2
TOL = 0.05
TAU = eh.TAU       # 0.3
UPF_SETTINGS = ((5, 3, 1), (8, 4, 2), (12, 5, 1))   # (창 반경 R, 지지점 최소 빈 픽셀 거리 DSUP, 다항 차수)
UPF_TUKEY_C = 0.15
SEED_SYNTH = 5     # 하네스 eval_synth 기본 시드
SEED_SKIRT = 20261028
W0_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0)
L_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 1e9)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def shift(A, di, dj, fill):
    return eh._shift(A, di, dj, fill)


# ============================================================================ (1) 기하
def render_full():
    z = np.load(OUT / "analysis" / "render_full.npz")
    return z["ZCf"], z["LRf"]


def geometry(ZCf, Ztrue):
    d_miss, (mir, mic) = ndimage.distance_transform_edt(MEAS, return_indices=True)   # 측정 픽셀 → 최근접 빈 픽셀 (인접 = 1)
    dr, dc = mir - np.arange(H)[:, None], mic - np.arange(W)[None, :]
    kdir = np.where(np.abs(dc) >= np.abs(dr), np.where(dc > 0, 0, 1), np.where(dr > 0, 2, 3))   # 0:+u 1:-u 2:+v 3:-v
    miss = ~MEAS
    Zg = np.where(miss, np.where(np.isfinite(ZCf), ZCf, 1e6), -np.inf)   # 렌더 없음(광선이 아무것도 안 맞음) = 깊음
    zmax7 = ndimage.maximum_filter(Zg, size=7)
    zg = np.maximum(zmax7, zmax7[mir, mic])
    gstep = np.isfinite(Ztrue) & ((zg - Ztrue) >= STEP)
    # 분석(edge_analysis_v4.shadow_analysis)의 원 정의: x 의 7×7 만, 렌더 없음 제외 — 비교 보고용
    zmax7a = ndimage.maximum_filter(np.where(miss & np.isfinite(ZCf), ZCf, -np.inf), size=7)
    gstep_analysis = np.isfinite(Ztrue) & ((zmax7a - Ztrue) >= STEP)
    return dict(d=d_miss, kdir=kdir, dist=np.rint(d_miss).astype(int), gstep=gstep, gstep_analysis=gstep_analysis,
                mir=mir, mic=mic)


def truth_components(Zt, M, L):
    """참 깊이 연속 성분: 4-이웃, 같은 렌더 라벨, |Δz| ≤ STEP 또는 기울기 연속(어느 한쪽 이웃 기준 2차 차분 ≤ STEP)."""
    ids = -np.ones((H, W), np.int64)
    flat = np.nonzero(M.ravel())[0]
    ids.ravel()[flat] = np.arange(len(flat))
    Zf = np.where(M, Zt, np.nan)
    rows, cols = [], []
    for di, dj in ((0, 1), (1, 0)):
        z0, z1 = Zf, shift(Zf, di, dj, np.nan)                 # z1 = 다음 픽셀
        zm, z2 = shift(Zf, -di, -dj, np.nan), shift(Zf, 2 * di, 2 * dj, np.nan)
        l0, l1 = L, shift(L, di, dj, -9)
        lm, l2 = shift(L, -di, -dj, -9), shift(L, 2 * di, 2 * dj, -9)
        same = M & shift(M, di, dj, False) & (l0 == l1)
        c1 = np.abs(z1 - z0) <= STEP
        c2 = (lm == l0) & (np.abs(z1 - 2 * z0 + zm) <= STEP)
        c3 = (l2 == l1) & (np.abs(z2 - 2 * z1 + z0) <= STEP)
        ok = same & (c1 | c2 | c3)
        rr, cc = np.nonzero(ok)
        rows.append(ids[rr, cc])
        cols.append(ids[rr + di, cc + dj])
    r, c = np.concatenate(rows), np.concatenate(cols)
    G = coo_matrix((np.ones(len(r)), (r, c)), shape=(len(flat), len(flat)))
    n, lab = connected_components(G, directed=False)
    C = -np.ones((H, W), np.int64)
    C.ravel()[flat] = lab
    return C, int(n)


# ============================================================================ (2) 번짐 평면
def smear_plane(Zt, M, C, d, tgt):
    """z_lin(x) − Ztrue(x): 같은 참 성분, d_E(p) ≥ d(x)+2, 9×9 창의 균등 가중 평면 LS. 지지점 < 6 또는 퇴화면 NaN."""
    S = np.zeros((H, W, 3, 3))
    b = np.zeros((H, W, 3))
    for di in range(-WIN, WIN + 1):
        for dj in range(-WIN, WIN + 1):
            Cs = shift(C, di, dj, -1)
            Zs = shift(Zt, di, dj, np.nan)
            Ds = shift(d, di, dj, 0.0)
            ok = tgt & (Cs == C) & (C >= 0) & np.isfinite(Zs) & (Ds >= d + GAP_SUPPORT)
            f = np.array([1.0, di, dj])
            o = ok.astype(float)
            S += o[..., None, None] * np.outer(f, f)[None, None]
            b += (o * np.where(ok, Zs - Zt, 0.0))[..., None] * f[None, None]
    npt = S[..., 0, 0]
    sel = tgt & (npt >= 6)
    Ss, bs = S[sel], b[sel]
    ev = np.linalg.eigvalsh(Ss)
    good = ev[:, 0] > 1e-6 * np.maximum(ev[:, -1], 1e-12) * 1e3   # 공선(1차원) 지지점 배제
    sol = np.full((len(Ss), 3), np.nan)
    sol[good] = np.linalg.solve(Ss[good], bs[good][..., None])[..., 0]
    out = np.full((H, W), np.nan)
    out[sel] = sol[:, 0]
    return out, npt


# ============================================================================ (3) 스커트
def skirt_field(Zt, M, C, syn):
    """평가 라벨 제품 ∧ 렌더 지그·마그넷 픽셀 → 같은 body 의 렌더=평가 라벨 제품 평면 외삽 − Ztrue (+ 추가 잡음)."""
    SK = M & (LAB >= 1) & ~np.isin(LR, PRODC)
    AG = M & np.isin(LR, PRODC) & (LR == LAB)
    rel = np.full((H, W), np.nan)
    cosp = np.full((H, W), np.nan)
    RS, sig = 6, 3.0
    nfb = 0
    for bdy in PRODC:
        sk = SK & (LAB == bdy)
        if not sk.any():
            continue
        ag = AG & (LR == bdy)
        _, (nr, nc) = ndimage.distance_transform_edt(~ag, return_indices=True)
        for r, c in zip(*np.nonzero(sk)):
            pr, pc = nr[r, c], nc[r, c]
            r0, r1, c0, c1 = max(0, r - RS), min(H, r + RS + 1), max(0, c - RS), min(W, c + RS + 1)
            m = ag[r0:r1, c0:c1] & (C[r0:r1, c0:c1] == C[pr, pc])
            yy, xx = np.nonzero(m)
            cosp[r, c] = COS[pr, pc]
            if len(yy) >= 6:
                dy, dx = yy + r0 - r, xx + c0 - c
                A = np.c_[np.ones(len(dy)), dy, dx]
                wgt = np.exp(-0.5 * (dy ** 2 + dx ** 2) / sig ** 2)
                z = Zt[r0:r1, c0:c1][m]
                sw = np.sqrt(wgt)
                coef, *_ = np.linalg.lstsq(A * sw[:, None], z * sw, rcond=None)
                zx = coef[0]
            else:
                zx = Zt[pr, pc]
                nfb += 1
            rel[r, c] = zx - Zt[r, c]
    # 추가 잡음: 하네스 잡음은 렌더 라벨(지그) 수준이므로 제품 수준(법선 RMS 비)까지 독립 공간상관 잡음을 더한다
    cos = np.maximum(COS, 0.3)
    nn = syn.noise_z * cos * RAYN                    # 하네스 법선 잡음 (영역별 배율 × 단위 필드)
    unit_std = 1.0 / (np.sqrt(4 * np.pi) * 1.0)      # gaussian_filter(N(0,1), σ=1) 의 표준편차
    Mp, Mj = M & np.isin(LR, PRODC), M & (LR == 0)
    fp, fj = np.std(nn[Mp]) / unit_std, np.std(nn[Mj]) / unit_std
    wn2 = ndimage.gaussian_filter(np.random.default_rng(SEED_SKIRT).normal(size=(H, W)), 1.0)
    extra = wn2 * np.sqrt(max(fp ** 2 - fj ** 2, 0.0)) / np.maximum(np.nan_to_num(cosp, nan=1.0), 0.3) / RAYN
    A = np.where(SK & np.isfinite(rel), rel + extra, 0.0)
    info = dict(n_skirt_pixels=int(SK.sum()), n_skirt_in_fixed_set=int((SK & D["VALID"]).sum()), n_fallback_nearest=int(nfb),
                noise_scale_product=float(fp), noise_scale_jig=float(fj),
                rel_median_mm=float(np.nanmedian(rel[SK])), rel_p10=float(np.nanpercentile(rel[SK], 10)),
                rel_p90=float(np.nanpercentile(rel[SK], 90)))
    return A, SK, info


# ============================================================================ 모델 조립·측정
class Model:
    def __init__(self):
        self.syn = eh.Synth(SEED_SYNTH)
        self.M, self.Zt = self.syn.M, self.syn.Ztrue
        self.ZCf, self.LRf = render_full()
        self.G = geometry(self.ZCf, self.Zt)
        log("geometry")
        self.C, self.ncomp = truth_components(self.Zt, self.M, LR)
        log("components", self.ncomp)
        d = self.G["d"]
        self.tgt_s = self.M & np.isin(LR, PRODC) & self.G["gstep"] & (d < DMAX + 0.5)
        self.zlin_rel, self.npt = smear_plane(self.Zt, self.M, self.C, d, self.M & np.isin(LR, PRODC) & (d < DMAX + 0.5))
        self.smear_ok = self.tgt_s & np.isfinite(self.zlin_rel)
        log("smear plane", int(self.tgt_s.sum()), "valid", int(self.smear_ok.sum()))
        self.A_skirt, self.SK, self.skirt_info = skirt_field(self.Zt, self.M, self.C, self.syn)
        log("skirt", self.skirt_info)
        self.base_noise = self.Zt + self.syn.noise_z

    def weight(self, w0, ell):
        """w_k(d) 영상: w0, ell 은 방향별 4-튜플."""
        d, k = self.G["d"], self.G["kdir"]
        w0a, la = np.asarray(w0, float)[k], np.asarray(ell, float)[k]
        return np.minimum(1.0, w0a * np.exp(-(d - 1.0) / la))

    def A(self, w0, ell, skirt=True):
        A = np.where(self.smear_ok, self.weight(w0, ell) * np.nan_to_num(self.zlin_rel), 0.0)
        if skirt:
            A = A + self.A_skirt
        return np.where(self.M, A, 0.0)

    def measure(self, A):
        return eh.blur_ea(self.base_noise + A, self.M, self.syn.k)


# ============================================================================ 통계
def real_up(ZCf):
    """실측 dev 'CAD 기준 up': 주 = 오프셋 보정 up (edge_analysis_v4 와 같은 정의), 보조 = upC."""
    import edge_analysis_v4 as ea
    kinds = ("step", "shadow", "flush", "occl")
    _, LRf = render_full()
    PMc = MEAS & np.isin(LRf, PRODC) & np.isfinite(ZC)
    Tc, _, _ = ea.classify(PMc, ZC, LR)
    PMm = MEAS & (LAB >= 1) & np.isfinite(Zraw)
    Tm, _, _ = ea.classify(PMm, Zraw, LAB)
    anyb = ~MEAS.copy()
    for k in kinds:
        anyb |= Tc[k][0] | Tc[k][1] | Tm[k][0] | Tm[k][1]
    dany = ndimage.distance_transform_edt(~anyb)
    O = ea.offset_map(Zraw, LRf, dany)
    up = -(Zraw - (ZCf + O)) * RAYN
    upC = -(Zraw - ZC) * RAYN
    return up, upC, dany


_CELLS = {}


def _cells(base, G):
    key = (id(base), id(G))
    if key not in _CELLS:
        _CELLS[key] = {f"{kn}|d{d}": np.nonzero((base & (G["kdir"] == k) & (G["dist"] == d)).ravel())[0]
                       for k, kn in enumerate(DIRS) for d in range(1, DMAX + 1)}
    return _CELLS[key]


def cell_table(up, base, G):
    """방향 k × d 칸별 up 중앙값·up>0.3 비율 (진단용 up<−0.3 비율 포함)."""
    t = {}
    u = up.ravel()
    for key, ix in _cells(base, G).items():
        x = u[ix]
        x = x[np.isfinite(x)]
        t[key] = dict(n=int(len(x)), median=float(np.median(x)) if len(x) else np.nan,
                      frac_up_gt0p3=float(np.mean(x > TAU)) if len(x) else np.nan,
                      frac_dn_gt0p3=float(np.mean(x < -TAU)) if len(x) else np.nan)
    return t


def compare(ts, tr):
    out, nfail = {}, 0
    for key in tr:
        dm = ts[key]["median"] - tr[key]["median"]
        df = ts[key]["frac_up_gt0p3"] - tr[key]["frac_up_gt0p3"]
        ok = bool(abs(dm) <= TOL and abs(df) <= TOL)
        nfail += not ok
        out[key] = dict(d_median=float(dm), d_frac=float(df), ok=ok)
    return out, nfail


def dir_loss(ts, tr, kn):
    s = 0.0
    for d in range(1, DMAX + 1):
        key = f"{kn}|d{d}"
        dm = ts[key]["median"] - tr[key]["median"]
        df = ts[key]["frac_up_gt0p3"] - tr[key]["frac_up_gt0p3"]
        s += 1e3 * (max(0.0, abs(dm) - TOL) ** 2 + max(0.0, abs(df) - TOL) ** 2) + dm ** 2 + df ** 2
    return s


# ============================================================================ (5) CAD-free 단측 외삽 편차 upf (design §2.1)
def depth_components(Zm, Mv):
    ids = -np.ones((H, W), np.int64)
    flat = np.nonzero(Mv.ravel())[0]
    ids.ravel()[flat] = np.arange(len(flat))
    rows, cols = [], []
    for di, dj in ((0, 1), (1, 0)):
        ok = Mv & shift(Mv, di, dj, False) & (np.abs(shift(Zm, di, dj, np.nan) - Zm) <= STEP)
        rr, cc = np.nonzero(ok)
        rows.append(ids[rr, cc])
        cols.append(ids[rr + di, cc + dj])
    r, c = np.concatenate(rows), np.concatenate(cols)
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(len(flat), len(flat))), directed=False)
    C = -np.ones((H, W), np.int64)
    C.ravel()[flat] = lab
    return C


def upf_map(Zm, targets, R, dsup, deg, n_iter=8):
    """CAD-free: 같은 깊이 연속 성분(4-이웃 |Δz| ≤ 0.5)·빈 픽셀에서 dsup px 이상 떨어진 지지점(중심 제외)으로 가우시안 가중
    (σ = R/2) Tukey IRLS(c = 0.15 mm) 다항 적합 → 중심 예측 − 측정 (광선 방향, + = 측정이 위로 뜸). 지지점 부족이면 NaN."""
    Mv = np.isfinite(Zm)
    C = depth_components(Zm, Mv)
    dE = ndimage.distance_transform_edt(Mv)
    out = np.full((H, W), np.nan)
    sig = R / 2.0
    need = 6 if deg == 1 else 12
    for r, c in zip(*np.nonzero(targets & Mv)):
        r0, r1, c0, c1 = max(0, r - R), min(H, r + R + 1), max(0, c - R), min(W, c + R + 1)
        m = (C[r0:r1, c0:c1] == C[r, c]) & (dE[r0:r1, c0:c1] >= dsup)
        m[r - r0, c - c0] = False
        yy, xx = np.nonzero(m)
        if len(yy) < need:
            continue
        dy, dx = (yy + r0 - r).astype(float), (xx + c0 - c).astype(float)
        cols = [np.ones(len(dy)), dy, dx] + ([dy * dy, dy * dx, dx * dx] if deg == 2 else [])
        A = np.stack(cols, 1)
        z = Zm[r0:r1, c0:c1][m]
        g = np.exp(-0.5 * (dy ** 2 + dx ** 2) / sig ** 2)
        wt = g.copy()
        coef = None
        for _ in range(n_iter):
            sw = np.sqrt(wt)
            coef, *_ = np.linalg.lstsq(A * sw[:, None], z * sw, rcond=None)
            res = (z - A @ coef) * RAYN[r, c]
            u = res / UPF_TUKEY_C
            tw = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
            if (tw > 0).sum() < need:
                break
            wt = g * tw
        out[r, c] = (coef[0] - Zm[r, c]) * RAYN[r, c]
    return out


def upf_stats(upf, floating):
    x = upf[floating]
    x = x[np.isfinite(x)]
    return dict(n_floating=int(floating.sum()), n_with_fit=int(len(x)),
                median=float(np.median(x)) if len(x) else np.nan,
                p25=float(np.percentile(x, 25)) if len(x) else np.nan, p75=float(np.percentile(x, 75)) if len(x) else np.nan,
                frac_abs_le_0p15=float(np.mean(np.abs(x) <= 0.15)) if len(x) else np.nan)


# ============================================================================ 보정
def calibrate(md, base, tr):
    """1단계: 네 방향 같은 (w0, ℓ) 격자로 방향별 손실 → 방향별 최적. 2단계: 다른 방향 고정 좌표 탐색 2회."""
    G = md.G
    grid = [(w0, l) for w0 in W0_GRID for l in L_GRID if not (w0 == 0.0 and l != L_GRID[0])]
    best = {kn: (np.inf, None) for kn in DIRS}
    for w0, l in grid:
        Zs = md.measure(md.A((w0,) * 4, (l,) * 4))
        ts = cell_table(-(Zs - md.Zt) * RAYN, base, G)
        for kn in DIRS:
            s = dir_loss(ts, tr, kn)
            if s < best[kn][0]:
                best[kn] = (s, (w0, l))
    w0 = [best[kn][1][0] for kn in DIRS]
    ell = [best[kn][1][1] for kn in DIRS]
    log("stage1", w0, ell)
    hist = [dict(stage=1, w0=list(w0), ell=list(ell))]
    for rnd in range(2):
        for i, kn in enumerate(DIRS):
            bs, bp = np.inf, None
            for a, l in grid:
                w0t, lt = list(w0), list(ell)
                w0t[i], lt[i] = a, l
                Zs = md.measure(md.A(w0t, lt))
                s = dir_loss(cell_table(-(Zs - md.Zt) * RAYN, base, G), tr, kn)
                if s < bs:
                    bs, bp = s, (a, l)
            w0[i], ell[i] = bp
        log(f"stage2 round{rnd}", w0, ell)
        hist.append(dict(stage=f"2.{rnd}", w0=list(w0), ell=list(ell)))
    return w0, ell, hist


# ============================================================================ main
def main():
    md = Model()
    G = md.G
    up_r, upC_r, dany = real_up(md.ZCf)
    base = MEAS & (LAB >= 1) & (LR == LAB) & np.isfinite(Zraw) & (SPL == 0) & md.M   # dev 만
    tr = cell_table(up_r, base, G)
    trC = cell_table(upC_r, base, G)
    trV = cell_table(up_r, base & D["VALID"], G)   # 보조: 고정 평가 집합(VALID)만
    log("real targets")
    # 기준선: SEN (A=0), SEN+스커트만, w=1 상한
    up_sen = -(md.measure(np.zeros((H, W))) - md.Zt) * RAYN
    ts_sen = cell_table(up_sen, base, G)
    up_w1 = -(md.measure(md.A((1.0,) * 4, (1e9,) * 4)) - md.Zt) * RAYN
    ts_w1 = cell_table(up_w1, base, G)
    w0, ell, hist = calibrate(md, base, tr)
    A = md.A(w0, ell)
    Zs = md.measure(A)
    up_s = -(Zs - md.Zt) * RAYN
    ts = cell_table(up_s, base, G)
    cmp_main, nfail_main = compare(ts, tr)
    cmp_aux, nfail_aux = compare(ts, trC)
    cmp_V, nfail_V = compare(ts, trV)
    cmp_sen, nfail_sen = compare(ts_sen, tr)
    cmp_w1, nfail_w1 = compare(ts_w1, tr)
    log("cells fail main", nfail_main, "aux", nfail_aux, "SEN", nfail_sen, "w=1", nfail_w1)
    # (5) upf
    near = base & (G["d"] <= 3.5)
    fl_s = near & (up_s > TAU)
    fl_r = near & (up_r > TAU)
    fl_rC = near & (upC_r > TAU)
    Zs_sen = md.measure(np.zeros((H, W)))
    fl_sen = near & (up_sen > TAU)
    upf_res = {}
    upf_maps = {}
    Zr = np.where(MEAS, Zraw, np.nan)
    # 합성 부유점 분해: 번짐이 0.1 mm 이상 올린 픽셀(번짐 구동) 대 그 밖(잡음·블러·스커트 인접으로 뜬 점)
    smear_up = -(A - md.A_skirt) * RAYN
    smear_px = smear_up > 0.1
    for R, ds, deg in UPF_SETTINGS:
        key = f"R{R}_DSUP{ds}_{'plane' if deg == 1 else 'quad'}"
        u_s = upf_map(Zs, fl_s, R, ds, deg)
        u_r = upf_map(Zr, fl_r | fl_rC, R, ds, deg)
        u_0 = upf_map(Zs_sen, fl_sen, R, ds, deg)
        st_s = upf_stats(u_s, fl_s)
        upf_res[key] = dict(
            synthetic_SENA=st_s,
            synthetic_SENA_smear_driven=upf_stats(u_s, fl_s & smear_px),
            synthetic_SENA_other=upf_stats(u_s, fl_s & ~smear_px),
            synthetic_SEN_no_artifact=upf_stats(u_0, fl_sen),
            real_dev_up_offsetcorr=upf_stats(u_r, fl_r),
            real_dev_upC=upf_stats(u_r, fl_rC),
            pass_abs_median_le_0p05=bool(np.isfinite(st_s["median"]) and abs(st_s["median"]) <= TOL))
        upf_maps[key] = (u_s, u_r)
        log("upf", key, "SENA", st_s["median"], "real(up)", upf_res[key]["real_dev_up_offsetcorr"]["median"],
            "real(upC)", upf_res[key]["real_dev_upC"]["median"])
    # 진단 (판정 아님): (5) 실패 원인 분리 — 하네스 잡음을 뺀 같은 A_add(무잡음 = SE + A), 번짐 w=1 상한(무잡음)
    diag5 = {}
    for nm, Aa in (("calibrated_noise_free", A), ("smear_w1_noise_free", md.A((1.0,) * 4, (1e9,) * 4))):
        Zd = eh.blur_ea(md.Zt + Aa, md.M, md.syn.k)
        fl = near & (-(Zd - md.Zt) * RAYN > TAU)
        diag5[nm] = {f"R{R}_DSUP{ds}_{'plane' if deg == 1 else 'quad'}": upf_stats(upf_map(Zd, fl, R, ds, deg), fl)["median"]
                     for R, ds, deg in UPF_SETTINGS}
        diag5[nm]["n_floating"] = int(fl.sum())
    log("diag5", diag5)
    pass4 = nfail_main == 0
    pass5 = all(v["pass_abs_median_le_0p05"] for v in upf_res.values())
    status = "ready" if (pass4 and pass5) else "fidelity_failed"
    # 저장
    tgt_info = dict(
        n_smear_target=int(md.tgt_s.sum()), n_smear_valid_plane=int(md.smear_ok.sum()),
        frac_smear_target_without_plane=float(1 - md.smear_ok.sum() / max(md.tgt_s.sum(), 1)),
        n_truth_components=md.ncomp,
        gstep_vs_analysis_definition_d_le3=dict(
            agree=float(np.mean(G["gstep"][base & (G["d"] <= 3.5)] == G["gstep_analysis"][base & (G["d"] <= 3.5)])),
            frac_step_this=float(G["gstep"][base & (G["d"] <= 3.5)].mean()),
            frac_step_analysis=float(G["gstep_analysis"][base & (G["d"] <= 3.5)].mean())))
    np.savez_compressed(OUT / "sena_model.npz", A_add=A.astype(np.float64),
                        A_smear=np.where(md.M, A - md.A_skirt, 0.0), A_skirt=md.A_skirt,
                        w0=np.array(w0), ell=np.array(ell), dirs=np.array(DIRS),
                        smear_target=md.smear_ok, skirt_target=md.SK,
                        info=json.dumps(dict(series="v4", status=status, w0=dict(zip(DIRS, w0)), ell=dict(zip(DIRS, ell)),
                                             synth_seed=SEED_SYNTH, skirt_noise_seed=SEED_SKIRT), ensure_ascii=False))
    rep = dict(
        series="v4", status=status, created="2026-10-28",
        spec="results/edge_prep/v4/analysis/design.md §3.3 SENA, design_result.json synthetic_model_recommendation",
        harness_contract="Synth.measure('SENA') = blur_ea(Ztrue + noise_z + A_add); A_add 대상 밖·빈 픽셀 0",
        params=dict(w0=dict(zip(DIRS, w0)), ell_px=dict(zip(DIRS, [float(x) if x < 1e8 else "inf" for x in ell])),
                    grid=dict(w0=list(W0_GRID), ell=[x if x < 1e8 else "inf" for x in L_GRID]), calibration_history=hist),
        definitions=dict(
            real_up_main="−(Zraw − (ZC + O))·RAYN, O = edge_analysis_v4.offset_map (저주파 자세·변형 오프셋)",
            real_up_aux="upC = −(Zraw − ZC)·RAYN", synthetic_up="−(Z_SENA − Ztrue)·RAYN",
            pixels="측정됨 ∧ 평가 라벨 제품 ∧ 렌더 라벨 = 평가 라벨 ∧ dev(eval_SPL==0); 칸 = 방향 k × d=rint(EDT) 1..7",
            tolerance=TOL),
        targets_real_dev_main=tr, targets_real_dev_aux_upC=trC, targets_real_dev_aux_VALID_only=trV,
        synthetic_SENA=ts, synthetic_SEN_baseline=ts_sen, synthetic_smear_w1_upper=ts_w1,
        fidelity4=dict(main=dict(cells=cmp_main, n_fail=nfail_main, n_cells=len(cmp_main), pass_=pass4),
                       aux_upC=dict(cells=cmp_aux, n_fail=nfail_aux),
                       aux_VALID_only=dict(cells=cmp_V, n_fail=nfail_V),
                       SEN_baseline_vs_real=dict(n_fail=nfail_sen), smear_w1_upper_vs_real=dict(n_fail=nfail_w1, cells=cmp_w1)),
        fidelity5_upf=dict(settings=upf_res, pass_=pass5,
                           diagnostic_not_judged=dict(upf_median_by_setting=diag5,
                                                      note="무잡음(SE+A) 변형으로 하네스 잡음 기여와 번짐 기하 기여를 분리")),
        model_info=dict(smear=tgt_info, skirt=md.skirt_info,
                        A_add_stats=dict(n_nonzero=int((A != 0).sum()), smear_nonzero=int(((A - md.A_skirt) != 0).sum()),
                                         up_equiv_p50_smear=float(np.median(-(A - md.A_skirt)[(A - md.A_skirt) != 0] * RAYN[(A - md.A_skirt) != 0])),
                                         up_equiv_p90_smear=float(np.percentile(-(A - md.A_skirt)[(A - md.A_skirt) != 0] * RAYN[(A - md.A_skirt) != 0], 90)))),
        note="val 픽셀은 보정·검사·보고 어디에도 쓰지 않았다. 판정 정의(주 = 오프셋 보정 up, 허용 ±0.05, upf 세 설정 모두)는 결과 전에 고정.")
    save_json(rep, OUT / "sena_report.json")
    np.savez_compressed(OUT / "sena_plotcache.npz", Zs=Zs.astype(np.float32), fl_s=fl_s, fl_r=fl_r,
                        **{f"upf_s_{k}": v[0].astype(np.float32) for k, v in upf_maps.items()},
                        **{f"upf_r_{k}": v[1].astype(np.float32) for k, v in upf_maps.items()})
    log("saved", status)
    return rep


def harness_check():
    """항등 후보로 하네스 SENA 측정 동작 확인."""
    r = eh.eval_synth(lambda Z, i: Z, conds=("S0", "SEN", "SENA"), cand_class="empirical_shadow")
    o = dict(verdict=r["verdict"],
             band_input_rms={c: r[c]["product"]["band"]["input"]["rms"] for c in ("S0", "SEN", "SENA")},
             band_input_n={c: r[c]["product"]["band"]["input"]["n"] for c in ("S0", "SEN", "SENA")},
             rim_band_input_rms={c: r[c]["rim"]["band"]["input"]["rms"] for c in ("S0", "SEN", "SENA")},
             jig_band_input_rms={c: r[c]["jig"]["band"]["input"]["rms"] for c in ("S0", "SEN", "SENA")},
             product_bins_input_rms={c: {k: v["input"]["rms"] for k, v in r[c]["product"].items()} for c in ("S0", "SEN", "SENA")},
             moves={c: r[c]["moves"] for c in ("S0", "SEN", "SENA")})
    return o


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    rep = json.loads((OUT / "sena_report.json").read_text())
    pc = dict(np.load(OUT / "sena_plotcache.npz"))
    sm_ = np.load(OUT / "sena_model.npz")
    pc.update(A=sm_["A_add"], A_skirt=sm_["A_skirt"], Zt=np.where(MEAS & np.isfinite(ZC), ZC, np.nan))
    ink, ink2, grid = "#0b0b0b", "#52514e", "#e4e3df"
    ser = dict(real=("실측 dev (주 정의)", "#2a78d6", "-", "o"), sena=("SENA (보정)", "#eb6834", "-", "s"),
               sen=("SEN (인공물 없음)", "#8a8984", "--", None), w1=("번짐 w=1 상한", "#1baf7a", ":", "^"))
    tabs = dict(real=rep["targets_real_dev_main"], sena=rep["synthetic_SENA"], sen=rep["synthetic_SEN_baseline"],
                w1=rep["synthetic_smear_w1_upper"])
    dd = np.arange(1, DMAX + 1)
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.6), sharex=True)
    for j, kn in enumerate(DIRS):
        for i, (stat, ylab) in enumerate((("median", "CAD 기준 up 중앙값 (mm)"), ("frac_up_gt0p3", "up > 0.3 mm 비율"))):
            a = ax[i, j]
            yr = np.array([tabs["real"][f"{kn}|d{d}"][stat] for d in dd])
            a.fill_between(dd, yr - TOL, yr + TOL, color="#2a78d6", alpha=0.12, lw=0, label="허용 ±0.05")
            for s_, (lab, col, ls, mk) in ser.items():
                y = [tabs[s_][f"{kn}|d{d}"][stat] for d in dd]
                a.plot(dd, y, ls=ls, color=col, lw=2, marker=mk, ms=6, label=lab)
            if stat == "median":
                a.axhline(0, color=grid, lw=1, zorder=0)
            nf = sum(not rep["fidelity4"]["main"]["cells"][f"{kn}|d{d}"]["ok"] for d in dd)
            if i == 0:
                a.set_title(f"빈 쪽 방향 {kn} — 불합격 칸 {nf}/7", fontsize=10, color=ink)
            if j == 0:
                a.set_ylabel(ylab, color=ink2)
            if i == 1:
                a.set_xlabel("최근접 빈 픽셀 거리 d (px)", color=ink2)
            a.grid(True, color=grid, lw=0.6)
            a.tick_params(colors=ink2, labelsize=8)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
    h_, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=5, fontsize=8, frameon=False)
    p = rep["params"]
    fig.suptitle(f"SENA 충실도 (4): 방향 × 거리 칸 28개 중 불합격 {rep['fidelity4']['main']['n_fail']} — "
                 f"w0={p['w0']}, ℓ={p['ell_px']}", fontsize=9.5, color=ink)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "sena_fig1_fidelity_cells.png", dpi=120)
    plt.close(fig)
    # upf 분포
    keys = list(rep["fidelity5_upf"]["settings"].keys())
    fig, ax = plt.subplots(1, len(keys), figsize=(13, 3.6), sharey=True)
    bins = np.linspace(-1.0, 1.5, 51)
    for a, k in zip(ax, keys):
        us, ur = pc[f"upf_s_{k}"], pc[f"upf_r_{k}"]
        xs = us[pc["fl_s"]]
        xr = ur[pc["fl_r"]]
        xs, xr = xs[np.isfinite(xs)], xr[np.isfinite(xr)]
        a.hist(np.clip(xr, bins[0], bins[-1]), bins, density=True, histtype="step", lw=2, color="#2a78d6",
               label=f"실측 dev 부유점 (중앙값 {np.median(xr):+.3f})")
        a.hist(np.clip(xs, bins[0], bins[-1]), bins, density=True, histtype="step", lw=2, color="#eb6834",
               label=f"SENA 부유점 (중앙값 {np.median(xs):+.3f})")
        a.axvspan(-TOL, TOL, color=grid, alpha=0.7, lw=0)
        a.set_title(k, fontsize=9.5, color=ink)
        a.set_xlabel("CAD-free 단측 외삽 편차 upf (mm, + = 위로 뜸)", color=ink2, fontsize=8.5)
        a.legend(fontsize=7.5, frameon=False)
        a.tick_params(colors=ink2, labelsize=8)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[0].set_ylabel("밀도", color=ink2)
    fig.suptitle("SENA 충실도 (5): 부유점(d ≤ 3.5 px, up > 0.3)의 upf 분포 — 회색 띠 = |중앙값| ≤ 0.05 허용", fontsize=9.5, color=ink)
    fig.tight_layout()
    fig.savefig(OUT / "sena_fig2_upf.png", dpi=120)
    plt.close(fig)
    # A_add 예시: −u 번짐이 가장 많은 창
    A, Ask = pc["A"], pc["A_skirt"]
    up_eq = -(A) * RAYN
    sm = np.abs(A - Ask) > 1e-6
    cnt = ndimage.uniform_filter(sm.astype(float), 61)
    r, c = np.unravel_index(np.argmax(cnt), cnt.shape)
    r0, c0 = max(0, r - 45), max(0, c - 60)
    sl = (slice(r0, r0 + 90), slice(c0, c0 + 120))
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    cm0 = plt.get_cmap("viridis").copy()
    cm0.set_bad("#d9d9d9")
    im0 = ax[0].imshow(np.where(MEAS, pc["Zt"], np.nan)[sl], cmap=cm0)
    ax[0].set_title("참 깊이 Ztrue (mm), 빈 픽셀 회색", fontsize=9.5)
    fig.colorbar(im0, ax=ax[0], fraction=0.04)
    cm1 = plt.get_cmap("RdBu_r").copy()
    cm1.set_bad("#f2f2f0")
    v = np.where(MEAS & (A != 0), np.clip(up_eq, -1, 1), np.nan)[sl]
    im1 = ax[1].imshow(v, cmap=cm1, vmin=-1, vmax=1)
    ax[1].set_title("A_add 광선 방향 등가 (−A·RAYN, mm; + 위로), 0 은 옅은 회색", fontsize=9.5)
    fig.colorbar(im1, ax=ax[1], fraction=0.04)
    v2 = np.where(MEAS, np.clip(-(pc["Zs"] - pc["Zt"]) * RAYN, -1, 1), np.nan)[sl]
    im2 = ax[2].imshow(v2, cmap=cm1, vmin=-1, vmax=1)
    ax[2].set_title("SENA 측정 − 참 (up, mm), 빈 픽셀 옅은 회색", fontsize=9.5)
    fig.colorbar(im2, ax=ax[2], fraction=0.04)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"A_add 예시 창 (행 {r0}–{r0 + 90}, 열 {c0}–{c0 + 120}; 열 = u 방향)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "sena_fig3_example.png", dpi=120)
    plt.close(fig)
    print("plots done")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot()
    else:
        rep = main()
        hc = harness_check()
        rep["harness_identity_check"] = hc
        save_json(rep, OUT / "sena_report.json")
        print(json.dumps(dict(status=rep["status"], params=rep["params"], n_fail=rep["fidelity4"]["main"]["n_fail"],
                              upf={k: v["synthetic_SENA"]["median"] for k, v in rep["fidelity5_upf"]["settings"].items()},
                              harness=hc["verdict"]), indent=1, ensure_ascii=False, default=float))
