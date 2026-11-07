"""F007 진단 (key=spectral): 잔차의 이미지 좌표 스펙트럼 / 이방성 분석 — 구조광 리플(H1) vs 표면 텍스처 판별.

원본 PCD/CAD/평가집합/실험결과는 읽기 전용. 출력은 results/f007_diag/spectral/ 에만 쓴다. expt.record() 미호출.

절차
 1. 픽셀 격자 복원: PCD 는 organized cloud 에서 NaN 을 뺀 row-major 순서 → u=x/z 가 감소하는 지점이 새 행,
    행 내 열 증분 = round(du / pitch(u,v)), 행간 열 오프셋은 인접 행의 u→열 보간으로 정수 정렬.
 2. 신호 (픽셀 격자 래스터, 점이 없으면 NaN). 각도 규약: 0° = +열(u, 이미지 가로), 90° = +행(v, 세로).
    - p2pl_R12 / p2pl_N10 : 고정 평가 잔차(대응점 p2s<=TAU 만), body 별
    - p2pl_jig : 지그점(label 0 ∧ valid) vs 지그 CAD (T_jig), 대응점만
    - raw_hp   : CAD 미사용. 깊이 z(행,열) − 가우시안 가중 국소 2차곡면 회귀(σ_w=6 px; HP 반전력 파장 ≈4.1 mm), 법선 투영
    - cad_hp   : 같은 픽셀 광선으로 CAD 를 raycast (R12 / T_jig 자세) 한 가상 깊이에 동일 필터 = 필터에 새는 CAD 형상
    - p2plhp   : p2pl 에 동일 필터 (저주파 정합오차 제거 → mm 스케일만)
    마스크: corr(대응점), int(경계에서 ≥3 px 떨어진 대응점), smooth10/smooth3 (int ∧ 3x3 이웃 max|cad_hp| < 10/3 µm)
 3. 분석: (a) 주기 피크 — 1D 행/열 Welch 스펙트럼의 '좁은 선' 검출(주엽 제외 국소 배경, 감마 오경보 임계),
    2D Welch(지그 64 px, 제품 32 px) 링-중앙값 배경 대비 비축(off-axis) 피크, 축 능선(axis ridge) 지수;
    (b) 이방성 — 마스크 Blackman-Tukey 2D PSD 대역 구조텐서, 마스크 FFT 배리오그램의 방향별 γ, 부품 세그먼트별
    (커버 팔 ±55°, 템플 원위부 ±40°, 근위부 ~0°) 이방성 방향을 이미지 좌표계 vs 부품 좌표계로 비교, 합성 등방장으로
    귀무분포 보정 (합성 데이터는 방법 검정 전용);
    (c) 재질별 진폭 스펙트럼 / 옥타브 대역 RMS, 필터 전달함수 지문(스펙트럼 영점 위치);
    (d) 진단: CAD 미사용 깊이 평활(라벨 내 국소 2차곡면)이 고정 지표에 미치는 영향 (기존 R12/N10 변환 고정, dev 선택 → val 보고).
사용: SG_SERIES=v2 python diag_spectral.py
"""
from __future__ import annotations

import time

import matplotlib
import numpy as np
from scipy import ndimage, stats
from scipy.signal import fftconvolve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, save_json  # noqa: E402
from evaluate import TAU, metrics  # noqa: E402
from expt import BODY_NAMES, EXP_DIR  # noqa: E402
from nonrigid_experiments import bodies  # noqa: E402
from rigid_experiments import BSC, LAB, P, SETS, T_JIG, VALID  # noqa: E402
from scene import CadScene, transform  # noqa: E402
from segment import BODIES  # noqa: E402

OUT = RESULTS / "f007_diag" / "spectral"
OUT.mkdir(parents=True, exist_ok=True)
EXPS = {"R12": "R12_piecewise_tukey_multistart", "N10": "N10_ffd3d_h5_b1_m100_mu0.05"}
SIG_W = 6.0            # 국소 2차곡면 HP 필터 σ (px)
TOL = {"smooth10": 0.010, "smooth3": 0.003}  # mm: CAD 누설 허용치
ERODE = 3              # px: 경계 제외 폭
BT_L = 32              # px: 영역 BT-PSD 최대 lag
BT_LS = 16             # px: 세그먼트 BT-PSD 최대 lag
NAMES = {0: "JIG", **{b: n for b, (n, _) in BODIES.items()}}
BANDS = {"B1_0.4-1mm": (0.4, 1.0), "B2_1-3mm": (1.0, 3.0), "B3_3-6mm": (3.0, 6.0)}
OCTAVES = ((0.4, 0.8), (0.8, 1.6), (1.6, 3.2), (3.2, 6.4))
RNG = np.random.default_rng(0)


# =================================================================================================================
# 1. 픽셀 격자
def pixel_grid(P):
    u = P[:, 0] / P[:, 2]; v = P[:, 1] / P[:, 2]
    n = len(P)
    newrow = np.r_[True, np.diff(u) < 0]
    rid = np.cumsum(newrow) - 1
    starts = np.nonzero(newrow)[0]; ends = np.r_[starts[1:], n]
    du = np.diff(u); same = ~newrow[1:]
    i = np.nonzero(same & (du < 4.4e-4))[0]

    def feats(a, b, deg=3):
        return np.stack([a ** p * b ** q for p in range(deg + 1) for q in range(deg + 1 - p)], 1)

    cf, *_ = np.linalg.lstsq(feats((u[i] + u[i + 1]) / 2, (v[i] + v[i + 1]) / 2), du[i], rcond=None)
    ratio = du / (feats((u[:-1] + u[1:]) / 2, (v[:-1] + v[1:]) / 2) @ cf)
    step = np.where(same, np.rint(ratio), 0)
    cr = np.r_[0, np.cumsum(step)]
    cr = cr - np.repeat(cr[starts], ends - starts)
    col = cr.copy(); errs = []
    prev = [(u[starts[0]:ends[0]], col[starts[0]:ends[0]])]
    for k in range(1, len(starts)):
        s, e = starts[k], ends[k]
        uk = u[s:e]
        for pu, pc in prev[::-1][:5]:
            m = (uk >= pu[0]) & (uk <= pu[-1])
            if m.sum() >= 10:
                o = np.median(np.interp(uk[m], pu, pc) - cr[s:e][m])
                errs.append(abs(o - np.rint(o))); col[s:e] = cr[s:e] + np.rint(o)
                break
        else:
            raise RuntimeError(f"row {k}: no overlap")
        prev.append((uk, col[s:e]))
    col = (col - col.min()).astype(int)
    assert len(np.unique(rid.astype(np.int64) * 10000 + col)) == n, "pixel collision"
    vrow = np.array([np.median(v[s:e]) for s, e in zip(starts, ends)])
    info = dict(n_rows=int(rid.max() + 1), n_cols=int(col.max() + 1), n_points=int(n),
                fill_fraction=float(n / ((rid.max() + 1) * (col.max() + 1))),
                pitch_u_rad=float(np.median(du[i])), pitch_v_rad=float(np.median(np.diff(vrow))),
                max_step_fraction_error=float(np.abs(ratio - np.rint(ratio))[same].max()),
                max_row_offset_fraction_error=float(np.max(errs)),
                pitch_variation_rel=float(np.ptp(du[i]) / np.median(du[i])))
    return rid, col, info


def raster(shape, rr, cc, vals):
    img = np.full(shape, np.nan)
    img[rr, cc] = vals
    return img


def disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


# =================================================================================================================
# 2. 국소 2차곡면 필터 (가우시안 가중 정규화 컨볼루션)
def lq_filter(Z, M, sig=SIG_W, min_support=0.6):
    """반환: a0(평활값), gx, gy (px 당 기울기) — M 밖 / 지지 부족 = NaN."""
    R = int(np.ceil(3 * sig))
    y, x = np.mgrid[-R:R + 1, -R:R + 1] / sig
    w = np.exp(-(x * x + y * y) / 2)
    m = M.astype(float); zm = np.where(M, Z, 0.0)

    def corr(img, K):
        return fftconvolve(img, K[::-1, ::-1], mode="same")

    mon = {(a, b): corr(m, w * x ** a * y ** b) for a in range(5) for b in range(5 - a)}
    phi = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    sel = M & (mon[(0, 0)] / w.sum() >= min_support)
    ii = np.nonzero(sel)
    A = np.empty((len(ii[0]), 6, 6))
    for a_, (a1, b1) in enumerate(phi):
        for b_, (a2, b2) in enumerate(phi):
            A[:, a_, b_] = mon[(a1 + a2, b1 + b2)][ii]
    bv = np.stack([corr(zm, w * x ** a * y ** b)[ii] for a, b in phi], 1)
    sol = np.linalg.solve(A + 1e-12 * np.eye(6), bv[..., None])[..., 0]
    a0 = np.full(Z.shape, np.nan); gx = a0.copy(); gy = a0.copy()
    a0[ii], gx[ii], gy[ii] = sol[:, 0], sol[:, 1] / sig, sol[:, 2] / sig
    return a0, gx, gy


def hp_normal(Z, M, px_mm, sig=SIG_W):
    a0, gx, gy = lq_filter(Z, M, sig)
    nz = 1.0 / np.sqrt(1 + (gx / px_mm) ** 2 + (gy / px_mm) ** 2)
    return (Z - a0) * nz, nz


def hp_plain(R, M, sig=SIG_W):
    return R - lq_filter(R, M, sig)[0]


def hp_transfer(sig=SIG_W, N=256):
    """완전 지지에서의 HP 전달함수 (축 방향 단면) — 방법 검증용."""
    R = int(np.ceil(3 * sig)); y, x = np.mgrid[-R:R + 1, -R:R + 1] / sig; w = np.exp(-(x * x + y * y) / 2)
    phi = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    k = (w[..., None] * phi) @ np.linalg.inv(np.einsum("ij,ijk,ijl->kl", w, phi, phi))[:, 0]
    K = np.zeros((N, N)); K[:k.shape[0], :k.shape[1]] = k; K = np.roll(K, (-R, -R), (0, 1))
    f = np.fft.fftfreq(N)[:N // 2]
    h = 1 - np.real(np.fft.fft2(K))[0, :N // 2]
    return f, h


# =================================================================================================================
# 3. 스펙트럼 도구
def integral_ok(valid, size):
    I = np.pad(np.cumsum(np.cumsum(valid.astype(np.int32), 0), 1), ((1, 0), (1, 0)))
    s = I[size:, size:] - I[:-size, size:] - I[size:, :-size] + I[:-size, :-size]
    return s == size * size


def tiles(valid, size, stride=None):
    stride = stride or size // 2
    ok = integral_ok(valid, size)
    return [(r0, c0) for r0 in range(0, ok.shape[0], stride) for c0 in range(0, ok.shape[1], stride) if ok[r0, c0]]


def largest_rect(valid, min_side=8):
    """최대 면적 gap-free 축정렬 직사각형. 반환 (r0, c0, h, w)."""
    if not valid.any():
        return (0, 0, 0, 0)
    rs, cs = np.nonzero(valid.any(1))[0], np.nonzero(valid.any(0))[0]
    ro, co = rs[0], cs[0]
    valid = valid[rs[0]:rs[-1] + 1, cs[0]:cs[-1] + 1]
    H, W = valid.shape
    h = np.zeros(W, int); best = (0, 0, 0, 0, 0)
    for r in range(H):
        h = np.where(valid[r], h + 1, 0)
        hl = h.tolist() + [0]
        st = []
        for c in range(W + 1):
            cur = hl[c]
            start = c
            while st and st[-1][1] >= cur:
                s0, hh = st.pop()
                wdt = c - s0
                if hh >= min_side and wdt >= min_side and hh * wdt > best[0]:
                    best = (hh * wdt, r - hh + 1, s0, hh, wdt)
                start = s0
            st.append((start, cur))
    return (best[1] + ro, best[2] + co, best[3], best[4]) if best[0] else (0, 0, 0, 0)


def detrend_plane(T):
    y, x = np.mgrid[:T.shape[0], :T.shape[1]]
    A = np.c_[np.ones(T.size), x.ravel(), y.ravel()]
    c, *_ = np.linalg.lstsq(A, T.ravel(), rcond=None)
    return T - (A @ c).reshape(T.shape)


def psd2d(T):
    """Hann 창 2D 주기도 (fftshift). 단위: Σ S / N_pix = 분산 (mm²)."""
    h, w = T.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    S = np.abs(np.fft.fft2(detrend_plane(T) * win)) ** 2 / (win ** 2).sum()
    return np.fft.fftshift(S)


def welch2d(img, valid, size):
    tl = tiles(valid, size)
    if not tl:
        return None
    S = np.mean([psd2d(img[r0:r0 + size, c0:c0 + size]) for r0, c0 in tl], 0)
    return dict(S=S, n_tiles=len(tl), k_eff=max(1, int(round(len(tl) / 3.0))), size=size)


def freq_grid(n):
    f = np.fft.fftshift(np.fft.fftfreq(n))
    return np.meshgrid(f, f)  # FX: 열(u) 방향, FY: 행(v) 방향 [cycles/px]


def bt_psd(img, valid, L, nfft=None, min_pairs=50):
    """마스크 Blackman-Tukey 2D PSD: 비편향 마스크 공분산 C(τ) (|τ|<=L) × 방사 Hann lag 창 → FFT.
    불규칙 영역(gap 포함)에서도 전체 픽셀 사용. 단위는 psd2d 와 동일 (Σ S / nfft² = C(0))."""
    nfft = nfft or 4 * L
    r = np.where(valid, img - np.mean(img[valid]), 0.0); m = valid.astype(float)
    H, W = img.shape
    sh = (H + L + 1, W + L + 1)
    C = np.fft.irfft2(np.abs(np.fft.rfft2(r, sh)) ** 2, sh)
    N = np.fft.irfft2(np.abs(np.fft.rfft2(m, sh)) ** 2, sh)
    rows = np.r_[np.arange(sh[0] - L, sh[0]), np.arange(0, L + 1)]
    cols = np.r_[np.arange(sh[1] - L, sh[1]), np.arange(0, L + 1)]
    Nm = N[np.ix_(rows, cols)]
    Cm = np.where(Nm >= min_pairs, C[np.ix_(rows, cols)] / np.maximum(Nm, 1), 0.0)
    ty, tx = np.mgrid[-L:L + 1, -L:L + 1]
    d = np.hypot(tx, ty)
    w = np.where(d < L, 0.5 * (1 + np.cos(np.pi * d / L)), 0.0)
    A = np.zeros((nfft, nfft))
    A[ty % nfft, tx % nfft] = Cm * w
    S = np.fft.fftshift(np.real(np.fft.fft2(A)))
    return dict(S=np.clip(S, 0, None), nfft=nfft, L=L, var=float(Cm[L, L]), n_px=int(valid.sum()),
                frac_lags_supported=float((Nm[d < L] >= min_pairs).mean()))


def radial(S, nfft, px_mm, nbins):
    FX, FY = freq_grid(nfft)
    fr = np.hypot(FX, FY)
    edges = np.linspace(0, 0.5, nbins + 1)
    k = np.digitize(fr, edges)
    vals = np.array([S[k == i].mean() if (k == i).any() else np.nan for i in range(1, nbins + 1)])
    fc = 0.5 * (edges[1:] + edges[:-1])
    return fc / px_mm, vals


def band_var(S, nfft, px_mm, lam_lo, lam_hi):
    FX, FY = freq_grid(nfft)
    fr = np.hypot(FX, FY) / px_mm
    m = (fr >= 1 / lam_hi) & (fr < 1 / lam_lo)
    return float(S[m].sum() / nfft ** 2)


def band_tensor(S, nfft, px_mm, lam_lo, lam_hi):
    """대역 PSD 의 방향 2차 모멘트 → 지배 '변화 방향'(주파수 벡터 방향), 이방성 1-λmin/λmax, 축 능선 지수."""
    FX, FY = freq_grid(nfft)
    fr = np.hypot(FX, FY) / px_mm
    m = (fr >= 1 / lam_hi) & (fr <= 1 / lam_lo)
    if m.sum() < 4:
        return None
    w = S[m]; fx, fy = FX[m], FY[m]
    nrm = np.hypot(fx, fy); ux, uy = fx / nrm, fy / nrm
    M = np.array([[np.sum(w * ux * ux), np.sum(w * ux * uy)], [np.sum(w * ux * uy), np.sum(w * uy * uy)]]) / w.sum()
    ev, V = np.linalg.eigh(M)
    th = np.degrees(np.arctan2(V[1, 1], V[0, 1])) % 180
    ang = np.degrees(np.arctan2(fy, fx)) % 180
    hist, _ = np.histogram(ang, bins=18, range=(0, 180), weights=w)
    cnt, _ = np.histogram(ang, bins=18, range=(0, 180))
    dax = np.minimum.reduce([np.abs(ang - 0), np.abs(ang - 90), np.abs(ang - 180)])
    on = dax <= 7.5
    on_u = (ang <= 7.5) | (ang >= 172.5); on_v = np.abs(ang - 90) <= 7.5
    off_mean = w[~on].mean() if (~on).any() else np.nan
    ridge_u = float(max(w[on_u].sum() - on_u.sum() * off_mean, 0) / w.sum()) if on_u.any() else None
    ridge_v = float(max(w[on_v].sum() - on_v.sum() * off_mean, 0) / w.sum()) if on_v.any() else None
    return dict(variation_dir_deg=float(th), feature_long_axis_deg=float((th + 90) % 180),
                anisotropy=float(1 - ev[0] / ev[1]), band_rms_mm=float(np.sqrt(w.sum() / nfft ** 2)),
                axis_ridge_index=float(w[on].mean() / w[~on].mean()) if on.any() and (~on).any() else None,
                axis_ridge_index_u=float(w[(np.abs(ang % 180) <= 7.5) | (ang >= 172.5)].mean() / w[~on].mean()) if (~on).any() else None,
                axis_ridge_index_v=float(w[np.abs(ang - 90) <= 7.5].mean() / w[~on].mean()) if (~on).any() else None,
                u_ridge_excess_var_frac=ridge_u, v_ridge_excess_var_frac=ridge_v,
                angular_power_10deg=(hist / np.maximum(cnt, 1)).tolist())


def peaks2d_ring(S, n, k_eff, px_mm, pfa=0.01, axis_excl=1):
    """링(|f| 동일) 중앙값 배경 대비 비축 피크. 축(±axis_excl bin) 은 1D 선 검출 / 축 능선 지수로 따로 본다."""
    FX, FY = freq_grid(n)
    kr = np.rint(np.hypot(FX, FY) * n).astype(int)
    axis = (np.abs(FX * n) <= axis_excl) | (np.abs(FY * n) <= axis_excl)
    bg = np.full(S.shape, np.nan)
    for k in range(2, n // 2 + 1):
        ring = (kr == k) & ~axis
        if ring.sum() >= 6:
            bg[kr == k] = np.median(S[ring])
    # 국소 배경: 5x5 이웃 중 중심 3x3 제외 중앙값 → 링 배경과 큰 쪽 사용 (분리형 필터 영점선/능선에 의한 오검출 방지)
    ring_k = np.ones((5, 5), bool); ring_k[1:4, 1:4] = False
    loc = ndimage.generic_filter(np.log(S + 1e-30), np.median, footprint=ring_k, mode="wrap")
    bg = np.fmax(bg, np.exp(loc))
    ratio = S / bg
    frad = np.hypot(FX, FY)
    cand = np.isfinite(ratio) & ~axis & ((FY > 0) | ((FY == 0) & (FX > 0))) & (frad <= 0.45) & (frad >= 3.0 / n)
    n_test = int(cand.sum())
    if n_test == 0:
        return None
    thr = stats.gamma.ppf(1 - pfa / n_test, k_eff) / k_eff * 1.5  # 1.5: 링 중앙값 배경 자체의 추정 오차 여유
    lm = ratio == ndimage.maximum_filter(np.nan_to_num(ratio), size=3, mode="wrap")
    pk = np.nonzero(cand & lm & (ratio > thr))
    tot = S.sum() - S[n // 2, n // 2]
    out = []
    for r_, c_ in zip(*pk):
        sl = (slice(max(r_ - 1, 0), r_ + 2), slice(max(c_ - 1, 0), c_ + 2))
        fx, fy = FX[r_, c_], FY[r_, c_]; f = np.hypot(fx, fy)
        out.append(dict(f_cyc_per_mm=float(f / px_mm), period_mm=float(px_mm / f), period_px=float(1 / f),
                        variation_dir_deg=float(np.degrees(np.arctan2(fy, fx)) % 180), ratio=float(ratio[r_, c_]),
                        var_fraction=float(2 * np.clip(S[sl] - bg[sl], 0, None).sum() / tot)))
    out.sort(key=lambda d: -d["ratio"])
    i = np.nanargmax(np.where(cand, ratio, np.nan))
    return dict(threshold_ratio=float(thr), n_tested=n_test, k_eff=int(k_eff), n_peaks=len(out), peaks=out[:6],
                var_frac_sidelobe_0p22_0p40=float(S[(frad > 0.22) & (frad <= 0.40)].sum() / tot),
                var_frac_near_nyquist_gt0p40=float(S[frad > 0.40].sum() / tot),
                max_ratio=float(ratio.flat[i]), max_ratio_period_px=float(1 / np.hypot(FX.flat[i], FY.flat[i])),
                max_ratio_dir_deg=float(np.degrees(np.arctan2(FY.flat[i], FX.flat[i])) % 180))


def welch1d(img, valid, axis, L=64):
    """행(axis=1: u 방향) 또는 열(axis=0: v 방향) gap-free 길이 L 구간의 평균 주기도 (50% 겹침, 선형 추세 제거)."""
    A = img if axis == 1 else img.T
    V = valid if axis == 1 else valid.T
    win = np.hanning(L); xs = np.arange(L)
    acc = np.zeros(L // 2 + 1); n = 0
    for row, vr in zip(A, V):
        if vr.sum() < L:
            continue
        d = np.diff(np.r_[0, vr.astype(int), 0])
        for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            for k in range(s, e - L + 1, L // 2):
                seg = row[k:k + L]
                seg = seg - np.polyval(np.polyfit(xs, seg, 1), xs)
                acc += np.abs(np.fft.rfft(seg * win)) ** 2 / (win ** 2).sum(); n += 1
    if n == 0:
        return None
    return np.fft.rfftfreq(L), acc / n, n


def lines1d(f, S, n, px_mm, pfa=0.01):
    """좁은 스펙트럼 선 검출: 배경 = max(왼쪽 i-5..i-2 중앙값, 오른쪽 i+2..i+5 중앙값) (Hann 주엽 ±1 bin 제외)
    → 넓은 혹(필터 sidelobe, HP 전이대)은 한쪽 배경이 비슷하여 걸리지 않음. 오경보 임계 = 감마(k_eff) 분위수 × 1.5."""
    k_eff = max(1, n // 3)
    nb = len(f)
    bg = np.full(nb, np.nan)
    for i in range(4, nb - 2):
        lft = S[max(i - 5, 1):i - 1]; rgt = S[i + 2:min(i + 6, nb)]
        if len(lft) >= 2 and len(rgt) >= 1:
            bg[i] = max(np.median(lft), np.median(rgt))
    ratio = S / bg
    sel = np.isfinite(ratio)
    thr = stats.gamma.ppf(1 - pfa / max(sel.sum(), 1), k_eff) / k_eff * 1.5
    lm = (ratio >= np.r_[0, ratio[:-1]]) & (ratio >= np.r_[ratio[1:], 0])
    pk = np.nonzero(sel & lm & (ratio > thr))[0]
    tot = S[1:].sum()
    i = np.nanargmax(np.where(sel, ratio, np.nan))
    mins = []
    for j in range(3, nb - 1):
        if S[j] < S[j - 1] and S[j] <= S[j + 1] and f[j] >= 0.12:
            lo, hi = max(0, j - 6), min(nb, j + 7)
            depth = min(S[lo:j].max(), S[j + 1:hi].max()) / S[j] if j + 1 < hi else 1
            if depth >= 3:
                mins.append(dict(f_cpx=float(f[j]), period_px=float(1 / f[j]), depth=float(depth)))
    return dict(threshold=float(thr), k_eff=int(k_eff), n_lines=len(pk),
                lines=[dict(f_cpx=float(f[j]), period_px=float(1 / f[j]), period_mm=float(px_mm / f[j]), ratio=float(ratio[j]),
                            var_fraction=float(max(S[j] - bg[j], 0) / tot)) for j in pk],
                max_ratio=float(ratio[i]), max_ratio_period_px=float(1 / f[i]), spectral_nulls=mins,
                **{'var_frac_sidelobe_0.22-0.40cpx': float(S[(f > 0.22) & (f <= 0.40)].sum() / tot),
                   'var_frac_near_nyquist_gt0.40cpx': float(S[f > 0.40].sum() / tot)})


# =================================================================================================================
# 4. 마스크 FFT 배리오그램
def variogram_map(img, valid, maxlag=40):
    m = valid.astype(float); r = np.where(valid, img - np.mean(img[valid]), 0.0)
    H, W = img.shape
    sh = (H + maxlag + 1, W + maxlag + 1)
    F = lambda a: np.fft.rfft2(a, sh)  # noqa: E731
    Fm, Fr, Fr2 = F(m), F(m * r), F(m * r * r)
    cc = lambda A, B: np.fft.irfft2(np.conj(A) * B, sh)  # noqa: E731
    N = cc(Fm, Fm)
    G = (cc(Fm, Fr2) + cc(Fr2, Fm) - 2 * cc(Fr, Fr)) / np.maximum(2 * N, 1e-9)
    rows = np.r_[np.arange(sh[0] - maxlag, sh[0]), np.arange(0, maxlag + 1)]
    cols = np.r_[np.arange(sh[1] - maxlag, sh[1]), np.arange(0, maxlag + 1)]
    Gm = G[np.ix_(rows, cols)]; Nm = N[np.ix_(rows, cols)]
    Gm = np.where(Nm < 100, np.nan, np.clip(Gm, 0, None))
    return Gm, float(np.var(img[valid]))


def directional(Gm, maxlag, theta_deg, lags_px):
    th = np.radians(theta_deg)
    yy = maxlag + np.asarray(lags_px, float) * np.sin(th); xx = maxlag + np.asarray(lags_px, float) * np.cos(th)
    G = np.where(np.isfinite(Gm), Gm, 0); Wt = np.isfinite(Gm).astype(float)
    g = ndimage.map_coordinates(G, [yy, xx], order=1); w = ndimage.map_coordinates(Wt, [yy, xx], order=1)
    return np.where(w > 0.99, g / np.maximum(w, 1e-9), np.nan)


def aniso_fit(Gm, maxlag, h_px):
    """반경 h 에서 γ(θ) = a + b cos 2(θ-θ0) → θ0 = 가장 빨리 변하는 방향, 이방성 b/a."""
    th = np.arange(0, 180, 5.0)
    g = np.array([directional(Gm, maxlag, t, [h_px])[0] for t in th])
    ok = np.isfinite(g)
    if ok.sum() < 24:
        return None
    A = np.c_[np.ones(ok.sum()), np.cos(2 * np.radians(th[ok])), np.sin(2 * np.radians(th[ok]))]
    c, *_ = np.linalg.lstsq(A, g[ok], rcond=None)
    return dict(h_px=float(h_px), gamma_mean=float(c[0]), aniso=float(np.hypot(c[1], c[2]) / c[0]),
                max_variation_dir_deg=float(np.degrees(0.5 * np.arctan2(c[2], c[1])) % 180))


# =================================================================================================================
def long_axis(mask):
    rr, cc = np.nonzero(mask)
    X = np.c_[cc, rr].astype(float); X -= X.mean(0)
    w, V = np.linalg.eigh(X.T @ X)
    return float(np.degrees(np.arctan2(V[1, 1], V[0, 1])) % 180), float(np.sqrt(w[1] / max(w[0], 1e-9)))


def ang_diff(a, b):
    d = abs((a - b) % 180)
    return float(min(d, 180 - d))


def crop(mask, pad):
    rs, cs = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
    return slice(max(rs[0] - pad, 0), rs[-1] + pad + 1), slice(max(cs[0] - pad, 0), cs[-1] + pad + 1)


def synthetic_iso_null(mask, sig_px, hs, n_sim=40, seed=1):
    """[합성 데이터 — 방법 검정 전용] 같은 마스크 위 등방 가우시안 상관장(σ=sig_px)의 이방성 추정치 분포."""
    rng = np.random.default_rng(seed)
    out = {h: [] for h in hs}
    for _ in range(n_sim):
        z = ndimage.gaussian_filter(rng.standard_normal(mask.shape), sig_px, mode="wrap")
        Gm, _ = variogram_map(z, mask, 20)
        for h in hs:
            a = aniso_fit(Gm, 20, h)
            if a:
                out[h].append(a["aniso"])
    return {h: dict(p50=float(np.median(v)), p95=float(np.percentile(v, 95))) for h, v in out.items() if v}


def corr_length_px(Gm, var, maxlag):
    """방향 평균 γ(h)/var 가 1-1/e 를 넘는 최소 lag (px) — 합성 귀무장 σ 결정용."""
    for h in np.arange(1, maxlag):
        g = np.nanmean([directional(Gm, maxlag, t, [h])[0] for t in range(0, 180, 15)])
        if g / var >= 1 - np.exp(-1):
            return float(h)
    return float(maxlag)


# =================================================================================================================
def build_regions(rid, col, shape, pitch):
    Zimg = raster(shape, rid, col, P[:, 2])
    dirs = P / np.linalg.norm(P, axis=1, keepdims=True)
    Rz = {k: np.load(EXP_DIR / e / "residuals.npz") for k, e in EXPS.items()}
    Tz = {k: np.load(EXP_DIR / e / "transforms.npz") for k, e in EXPS.items()}
    assert np.array_equal(Rz["R12"]["idx"], Rz["N10"]["idx"])
    idx = Rz["R12"]["idx"]; body = Rz["R12"]["body"]
    SJ = CadScene(groups=("jig",))
    regions = {}
    for b in list(BODIES) + [0]:
        if b == 0:
            pid = np.nonzero((LAB == 0) & VALID)[0]
            rj = SJ.closest(transform(T_JIG, P[pid]))
            corr = {"p2pl_jig": rj["dist"] <= TAU}
            sig = {"p2pl_jig": rj["p2pl"]}
            T_cad, scene = T_JIG, SJ
        else:
            mb = body == b
            pid = idx[mb]
            corr = {f"p2pl_{k}": Rz[k]["p2s"][mb] <= TAU for k in EXPS}
            sig = {f"p2pl_{k}": Rz[k]["p2pl"][mb].astype(float) for k in EXPS}
            T_cad, scene = Tz["R12"][f"T_WC_body{b}"], BSC[b]
        rr, cc = rid[pid], col[pid]
        zmed = float(np.median(P[pid, 2])); px_mm = pitch * zmed
        o = np.tile(T_cad[:3, 3], (len(pid), 1)); d = dirs[pid] @ T_cad[:3, :3].T
        rc = scene.raycast(o, d)
        zc = np.where(rc["hit"], rc["t"] * dirs[pid, 2], np.nan)
        Mall = np.zeros(shape, bool); Mall[rr, cc] = True
        imgs = {k: raster(shape, rr[corr[k]], cc[corr[k]], v[corr[k]]) for k, v in sig.items()}
        Zr = np.where(Mall, Zimg, np.nan); Zc = raster(shape, rr, cc, zc)
        imgs["raw_hp"], nz = hp_normal(Zr, Mall, px_mm)
        imgs["cad_hp"], _ = hp_normal(Zc, Mall & np.isfinite(Zc), px_mm)
        for k in list(sig):
            imgs[k.replace("p2pl", "p2plhp")] = hp_plain(imgs[k], np.isfinite(imgs[k]))
        Mcorr = np.isfinite(imgs["p2pl_R12" if b else "p2pl_jig"])
        Mint = ndimage.binary_erosion(Mall, disk(ERODE)) & Mcorr
        mx = ndimage.maximum_filter(np.nan_to_num(np.abs(imgs["cad_hp"]), nan=1.0), size=3)
        masks = {"corr": Mcorr, "int": Mint}
        for tn, tol in TOL.items():
            masks[tn] = Mint & (mx < tol) & np.isfinite(imgs["raw_hp"])
        reg = dict(name=NAMES[b], b=b, pid=pid, px_mm=px_mm, zmed=zmed, M_all=Mall, masks=masks, imgs=imgs, Zc=Zc)
        reg["long_axis_deg"], reg["aspect"] = long_axis(Mall) if b else (float("nan"), 1.0)
        if b:
            dz = -(Zr - Zc) * nz; pr = imgs["p2pl_R12"]  # CAD 외향 법선은 카메라 쪽(−z) → p2pl ≈ −Δz·n_z
            ok = np.isfinite(dz) & np.isfinite(pr) & masks["int"]
            reg["check_ray_vs_p2pl"] = dict(median_abs_diff_mm=float(np.median(np.abs(dz[ok] - pr[ok]))),
                                            p90_abs_diff_mm=float(np.percentile(np.abs(dz[ok] - pr[ok]), 90)),
                                            corr_coef=float(np.corrcoef(dz[ok], pr[ok])[0, 1]))
        regions[b] = reg
    return regions, Tz


def segments_of(regions):
    """부품 세그먼트: int 마스크 연결성분(≥300 px), 템플은 열 700 / 760 기준으로 근위/원위 분리. 지그는 4분면."""
    segs = []
    for b, reg in regions.items():
        Mi = reg["masks"]["int"] if b else reg["masks"]["smooth10"]
        if b == 0:
            H, W = Mi.shape
            for qn, (rs, cs) in {"Q1": ((0, H // 2), (0, W // 2)), "Q2": ((0, H // 2), (W // 2, W)),
                                 "Q3": ((H // 2, H), (0, W // 2)), "Q4": ((H // 2, H), (W // 2, W))}.items():
                m = np.zeros_like(Mi); m[rs[0]:rs[1], cs[0]:cs[1]] = Mi[rs[0]:rs[1], cs[0]:cs[1]]
                segs.append(dict(name=f"JIG_{qn}", b=0, mask=m, long_axis=float("nan"), aspect=1.0))
            continue
        lab, n = ndimage.label(Mi)
        sz = np.bincount(lab.ravel())[1:]
        for k in np.argsort(sz)[::-1]:
            if sz[k] < 300:
                break
            m = lab == k + 1
            parts = [("", m)]
            if b in (2, 3):
                cc = np.arange(m.shape[1])[None, :]
                parts = [("_prox", m & (cc < 700)), ("_dist", m & (cc >= 760))]
            for sfx, mm in parts:
                if mm.sum() < 300:
                    continue
                la, asp = long_axis(mm)
                rr, cc_ = np.nonzero(mm)
                segs.append(dict(name=f"{reg['name']}{sfx}_r{int(rr.mean())}c{int(cc_.mean())}", b=b, mask=mm,
                                 long_axis=la, aspect=asp))
    return segs


def kernel_from_nulls(f1, f2):
    """대칭 5-tap 1D 커널 [c,b,a,b,c] 로 H(f1)=H(f2)=0, H(0)=1 을 푼다 (분리형 평활 필터 지문 해석)."""
    A = np.array([[1, 2 * np.cos(2 * np.pi * f1), 2 * np.cos(4 * np.pi * f1)],
                  [1, 2 * np.cos(2 * np.pi * f2), 2 * np.cos(4 * np.pi * f2)], [1, 2, 2]])
    a, b_, c = np.linalg.solve(A, [0, 0, 1])
    return [float(c), float(b_), float(a), float(b_), float(c)]


def k_box(w):
    h = int(np.ceil((w - 1) / 2)); k = np.ones(2 * h + 1); fr = (w - (2 * h - 1)) / 2
    k[0] = k[-1] = fr
    k /= k.sum()
    return np.outer(k, k)


def k_gauss(sg):
    R = int(np.ceil(3 * sg)); x = np.arange(-R, R + 1); g = np.exp(-x ** 2 / (2 * sg * sg)); g /= g.sum()
    return np.outer(g, g)


def blur_masked(Zf, kern, dzmax):
    """에지 보존 정규화 컨볼루션: 중심과 |Δz|<dzmax 인 유효 이웃만 가중."""
    R = kern.shape[0] // 2
    num = np.zeros(Zf.shape); den = np.zeros(Zf.shape)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            w = kern[dy + R, dx + R]
            Zs = np.roll(np.roll(Zf, -dy, 0), -dx, 1)
            ok = np.isfinite(Zs) & np.isfinite(Zf) & (np.abs(Zs - Zf) < dzmax)
            num += np.where(ok, w * Zs, 0); den += np.where(ok, w, 0)
    return np.where(np.isfinite(Zf), num / np.maximum(den, 1e-12), np.nan)


def scenes_for(Tz):
    bT = {k: {b: Tz[k][f"T_WC_body{b}"] for b in BODIES} for k in EXPS}
    D = np.load(EXP_DIR / EXPS["N10"] / "deformed_vertices.npz")
    B = bodies()
    for b, db in B.items():
        db.V = np.vstack([D[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
    return bT, {"R12": BSC, "N10": {b: db.scene() for b, db in B.items()}}


KEYS = ("product_dev", "product_val", "rim_dev", "rim_val", "product_val_unfiltered", "rim_val_unfiltered")


def eval_variant(Pp, bT, scenes, cls_of_point=None):
    ent = {}
    for k in EXPS:
        m, R = metrics(Pp, SETS, bT[k], scenes[k], BODY_NAMES)
        ent[k] = {kk: dict(rmse=round(m[kk]["rmse_p2pl"], 4), ratio=round(m[kk]["ratio"], 4)) for kk in KEYS}
        ent[k]["_R"] = R
    return ent


def fixed_set_breakdown(R0, R1, cls_img, rid, col):
    """두 잔차(원본 R0, 변형 R1)에서 모두 대응점인 고정 점집합의 RMS 를 픽셀 클래스별로 비교 (val 분할만)."""
    inl = (R0["p2s"] <= TAU) & (R1["p2s"] <= TAU) & (SETS["split"][R0["idx"]] == 1)
    cls = cls_img[rid[R0["idx"]], col[R0["idx"]]]
    out = {}
    for c, nm in ((0, "edge(<3px from mask boundary)"), (1, "interior_cad_complex"), (2, "interior_cad_smooth10")):
        m = inl & (cls == c)
        if m.sum() > 50:
            out[nm] = dict(n=int(m.sum()), rms_orig=float(np.sqrt(np.mean(R0["p2pl"][m] ** 2))),
                           rms_variant=float(np.sqrt(np.mean(R1["p2pl"][m] ** 2))))
    m = inl
    out["all_val_fixed_set"] = dict(n=int(m.sum()), rms_orig=float(np.sqrt(np.mean(R0["p2pl"][m] ** 2))),
                                    rms_variant=float(np.sqrt(np.mean(R1["p2pl"][m] ** 2))))
    return out


def select_on_dev(out, base_key):
    sel = {}
    for k in EXPS:
        base = out[base_key][k]["product_dev"]
        cands = [(v[k]["product_dev"]["rmse"], s_) for s_, v in out.items() if isinstance(v, dict) and k in v
                 and v[k]["product_dev"]["ratio"] >= base["ratio"] - 1e-9]
        best = min(cands)[1]
        sel[k] = dict(selected_on_dev=best, product_val=out[best][k]["product_val"], rim_val=out[best][k]["rim_val"],
                      product_val_baseline=out[base_key][k]["product_val"], rim_val_baseline=out[base_key][k]["rim_val"])
    return sel


def blur_forward_diag(regions, rid, col, shape, Tz, cls_img):
    """[CAD 사용 — 순방향 센서 모델 검정] CAD 가상 깊이를 카메라 평활 커널 K 로 흐린 값과의 차 (K*Zc−Zc) 를
    PCD 에서 광선 방향으로 빼 준다 ≡ 'PCD vs 센서처럼 흐린 CAD' 비교. 개선이 크면 잔차의 상당 부분이 PSF(블러)로 설명된다."""
    bT, scenes = scenes_for(Tz)
    dirs = P / np.linalg.norm(P, axis=1, keepdims=True)
    out = {"orig": eval_variant(P, bT, scenes)}
    R0 = {k: out["orig"][k].pop("_R") for k in EXPS}
    kernels = {"box3": k_box(3), "box5": k_box(5), "gauss1": k_gauss(1.0), "gauss2": k_gauss(2.0), "box5+gauss1": None}
    from scipy.signal import convolve2d
    kernels["box5+gauss1"] = convolve2d(k_box(5), k_gauss(1.0))
    for kn, K in kernels.items():
        s_ = np.zeros(len(P))
        for b in BODIES:
            Zc = regions[b]["Zc"]
            Zb = blur_masked(Zc, K, 1.0)
            pid = regions[b]["pid"]
            dz = (Zb - Zc)[rid[pid], col[pid]]
            ok = np.isfinite(dz)
            s_[pid[ok]] = -dz[ok] / dirs[pid[ok], 2]
        Pp = P + s_[:, None] * dirs
        ent = eval_variant(Pp, bT, scenes)
        R1 = {k: ent[k].pop("_R") for k in EXPS}
        ent["shift_rms_mm"] = float(np.sqrt(np.mean(s_[LAB >= 1] ** 2)))
        ent["breakdown_R12"] = fixed_set_breakdown(R0["R12"], R1["R12"], cls_img, rid, col)
        out[kn] = ent
        print("blur", kn, {k: (ent[k]["product_val"], ent[k]["rim_val"]) for k in EXPS})
    out["dev_selection"] = select_on_dev(out, "orig")
    return out


def smoothing_diag(rid, col, shape, Tz, cls_img):
    """[CAD 미사용 전처리 검정] 라벨(body) 내 국소 2차곡면 평활(σ px)로 깊이를 바꾸고 점을 광선 방향으로 이동한 P' 의 고정 지표.
    정합 변환은 원본 PCD dev 로 적합된 R12/N10 그대로 (재적합 없음). σ=0 은 원본 (record.json 재현 확인). dev 선택 → val 보고."""
    Z = raster(shape, rid, col, P[:, 2])
    Limg = np.full(shape, -9, np.int16); Limg[rid, col] = LAB
    bT, scenes = scenes_for(Tz)
    out = {}
    R0 = None
    for sig in (0, 2, 3, 4, 6):
        if sig == 0:
            Pp = P; moved = dict(rms_shift_mm=0.0)
        else:
            Zs = Z.copy()
            for b in BODIES:
                a0, *_ = lq_filter(Z, Limg == b, sig)
                ok = np.isfinite(a0)
                Zs[ok] = a0[ok]
            Pp = P * (Zs / Z)[rid, col][:, None]
            sh = np.linalg.norm(Pp - P, axis=1)[LAB >= 1]
            moved = dict(rms_shift_mm=float(np.sqrt(np.mean(sh ** 2))), p99_shift_mm=float(np.percentile(sh, 99)))
        ent = eval_variant(Pp, bT, scenes)
        R1 = {k: ent[k].pop("_R") for k in EXPS}
        if sig == 0:
            R0 = R1
        else:
            ent["breakdown_R12"] = fixed_set_breakdown(R0["R12"], R1["R12"], cls_img, rid, col)
        ent["moved"] = moved
        out[f"sigma_{sig}px"] = ent
        print("smoothing", sig, {k: (ent[k]["product_val"], ent[k]["rim_val"]) for k in EXPS})
    out["dev_selection"] = select_on_dev(out, "sigma_0px")
    return out


def method_checks(regions):
    """[합성 데이터 — 방법 검정 전용, 실데이터 검증 아님]
    (1) 각도 규약: 40° 방향으로 변하는 정현파 + 잡음 → aniso_fit / band_tensor 가 40° 를 복원하는지
    (2) 파이프라인 자체 영점 여부: 지그 smooth10 마스크 위 백색잡음 → hp_plain → 1D 스펙트럼에 깊은 영점이 생기지 않아야 함
    (3) 카메라형 분리 5-tap 평활을 가한 백색잡음 → 같은 영점(≈0.21, 0.41 cyc/px)이 검출되는지 (지문 해석 검증)"""
    rng = np.random.default_rng(5)
    out = {}
    H = W = 200
    y, x = np.mgrid[:H, :W]
    th = np.radians(40.0)
    z = np.sin(2 * np.pi * (x * np.cos(th) + y * np.sin(th)) / 12.0) + 0.3 * rng.standard_normal((H, W))
    M = np.ones((H, W), bool)
    Gm, _ = variogram_map(z, M, 20)
    a = aniso_fit(Gm, 20, 3)
    bt = bt_psd(z, M, 32)
    btn = band_tensor(bt["S"], bt["nfft"], 0.2, 1.0, 5.0)
    out["synthetic_direction_40deg"] = dict(vario_dir=a["max_variation_dir_deg"], bt_dir=btn["variation_dir_deg"])
    Mj = regions[0]["masks"]["smooth10"]
    wn = np.where(Mj, rng.standard_normal(Mj.shape), np.nan)
    hp = hp_plain(wn, Mj)
    f1, s1, n1 = welch1d(hp, np.isfinite(hp) & Mj, 1, 128)
    out["synthetic_white_noise_pipeline_nulls"] = lines1d(f1, s1, n1, 0.2)["spectral_nulls"]
    k5 = np.array([0.18, 0.212, 0.215, 0.212, 0.18]); k5 /= k5.sum()
    wf = ndimage.convolve1d(ndimage.convolve1d(rng.standard_normal(Mj.shape), k5, axis=0), k5, axis=1)
    hp2 = hp_plain(np.where(Mj, wf, np.nan), Mj)
    f2, s2, n2 = welch1d(hp2, np.isfinite(hp2) & Mj, 1, 128)
    out["synthetic_5tap_filtered_noise_nulls"] = lines1d(f2, s2, n2, 0.2)["spectral_nulls"]
    return out


def compact_summary(rep):
    """summary.json: 핵심 수치만 (전체는 summary_full.json)."""
    sp = rep["spectra"]
    jig_oct = sp["JIG"]["raw_hp@smooth10"]["bt"]["octave_rms_mm"]
    amp = {}
    for nm in ("COVER_REAR", "TEMPLE_L", "TEMPLE_R", "SPK_R", "SPK_L", "JIG"):
        d = {}
        for key in ("raw_hp@int", "raw_hp@smooth10", "p2pl_R12@int", "p2plhp_R12@int", "p2pl_jig@smooth10"):
            if key in sp[nm]:
                oc = sp[nm][key]["bt"]["octave_rms_mm"]
                d[key] = dict(octave_rms_mm={k: round(v, 4) for k, v in oc.items()},
                              ratio_to_jig_raw_hp_smooth10={k: round(v / jig_oct[k], 1) for k, v in oc.items()},
                              rms_mm=round(float(np.sqrt(sp[nm][key]["bt"]["var"])), 4), n_px=sp[nm][key]["n_px"])
        amp[nm] = d
    periodic = {}
    for nm, e in sp.items():
        for key in ("raw_hp@int", "raw_hp@smooth10", "p2plhp_R12@int", "p2pl_R12@int", "p2pl_jig@smooth10"):
            if key not in e:
                continue
            ent = {}
            for an in ("along_u_rows", "along_v_cols"):
                if an in e[key]:
                    q = e[key][an]
                    ent[an] = dict(L=q["L"], n_seg=q["n_segments"], threshold=round(q["threshold"], 2), max_ratio=round(q["max_ratio"], 2),
                                   max_ratio_period_px=round(q["max_ratio_period_px"], 2),
                                   lines=[dict(period_px=round(l_["period_px"], 2), ratio=round(l_["ratio"], 2), var_fraction=round(l_["var_fraction"], 5))
                                          for l_ in q["lines"]],
                                   spectral_nulls_cpx=[round(m_["f_cpx"], 3) for m_ in q["spectral_nulls"]],
                                   var_frac_sidelobe=round(q["var_frac_sidelobe_0.22-0.40cpx"], 4),
                                   var_frac_near_nyquist=round(q["var_frac_near_nyquist_gt0.40cpx"], 4))
            for wk in ("welch32", "welch64"):
                if wk in e[key] and e[key][wk]["peaks_offaxis"]:
                    q = e[key][wk]["peaks_offaxis"]
                    ent[f"{wk}_2d_offaxis"] = dict(n_tiles=e[key][wk]["n_tiles"], threshold=round(q["threshold_ratio"], 2),
                                                   max_ratio=round(q["max_ratio"], 2), n_peaks=q["n_peaks"],
                                                   peaks=[dict(period_px=round(x["period_px"], 2), dir_deg=round(x["variation_dir_deg"]),
                                                               ratio=round(x["ratio"], 1), var_fraction=round(x["var_fraction"], 5)) for x in q["peaks"]])
            b2 = e[key]["bt"]["bands"]["B2_1-3mm"]
            ent["band_1-3mm"] = dict(variation_dir_deg=round(b2["variation_dir_deg"], 1), anisotropy=round(b2["anisotropy"], 3),
                                     u_ridge_excess_var_frac=round(b2["u_ridge_excess_var_frac"], 3),
                                     v_ridge_excess_var_frac=round(b2["v_ridge_excess_var_frac"], 3))
            periodic.setdefault(nm, {})[key] = ent
    segs = []
    for s_ in rep["segments"]:
        d = dict(name=s_["name"], n_px=s_["n_px"], long_axis_deg=round(s_["long_axis_deg"], 1) if np.isfinite(s_["long_axis_deg"]) else None)
        for k, e in s_.items():
            if "@" in k:
                a = e.get("vario_h3px")
                if a:
                    d[k] = dict(n_px=e["n_px"], rms=round(e["rms"], 4), max_var_dir_deg=round(a["max_variation_dir_deg"], 1),
                                aniso=round(a["aniso"], 3), null95_synthetic=round(a["null_p95_synthetic"], 3) if a["null_p95_synthetic"] else None,
                                significant=a["significant"],
                                angle_to_cross_axis=round(ang_diff(a["max_variation_dir_deg"], s_["long_axis_deg"] + 90), 1)
                                if np.isfinite(s_["long_axis_deg"]) else None)
        segs.append(d)
    reg = {nm: dict(rms_mm={k: {m: (round(v, 4) if v else None) for m, v in r.items()} for k, r in d["rms_mm"].items()
                            if k in ("p2pl_R12", "p2plhp_R12", "raw_hp", "cad_hp", "p2pl_jig", "p2plhp_jig")},
                    rms_vs_cad_complexity=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
                                           for row in d["rms_vs_cad_complexity"]],
                    n_px=d["n_px"], long_axis_deg=d["long_axis_deg"])
           for nm, d in rep["regions"].items()}

    def strip(dd):
        return {k: v for k, v in dd.items() if not k.startswith("_")}
    sm = rep["smoothing_diag"]; bl = rep["blur_forward_diag"]
    return dict(
        key="spectral", pixel_grid=rep["pixel_grid"], filter_fingerprint=rep["filter_fingerprint"],
        method_checks_synthetic=rep["method_checks_synthetic"], hp_filter=dict(sigma_px=SIG_W, half_power_wavelength_px=rep["hp_half_power_wavelength_px"]),
        a_periodic=periodic, b_orientation=dict(rayleigh_all_segments=rep["orientation_rayleigh_all_segments"],
                                                significant_only=rep["orientation_consistency"], segments=segs),
        c_amplitude=amp, regions=reg,
        d_cad_free_smoothing=dict(dev_selection=sm["dev_selection"],
                                  per_sigma={k: dict(R12=strip(v["R12"]), N10=strip(v["N10"]), moved=v["moved"], breakdown_R12_val=v.get("breakdown_R12"))
                                             for k, v in sm.items() if k.startswith("sigma")}),
        e_cad_blur_forward_model=dict(dev_selection=bl["dev_selection"],
                                      per_kernel={k: dict(R12=strip(v["R12"]), N10=strip(v["N10"]), shift_rms_mm=v.get("shift_rms_mm"),
                                                          breakdown_R12_val=v.get("breakdown_R12")) for k, v in bl.items() if k != "dev_selection"}))


# =================================================================================================================
def main():
    t0 = time.time()
    rid, col, ginfo = pixel_grid(P)
    shape = (ginfo["n_rows"], ginfo["n_cols"])
    pitch = ginfo["pitch_u_rad"]
    print("grid", ginfo)
    fh, hh = hp_transfer()
    rep = dict(pixel_grid=ginfo, sig_w_px=SIG_W, hp_half_power_wavelength_px=float(1 / fh[np.argmax(hh >= 0.5)]),
               tol_mm=TOL, erode_px=ERODE, tau=TAU, bands_mm=BANDS,
               angle_convention="0° = +열(u, 이미지 가로), 90° = +행(v, 이미지 세로). variation_dir = 신호가 가장 빨리 변하는 방향"
                                "(주파수 벡터 방향); feature_long_axis = 그에 수직(구조/줄무늬의 연장 방향)")
    np.savez_compressed(OUT / "pixel_grid.npz", row=rid.astype(np.int16), col=col.astype(np.int16))

    regions, Tz = build_regions(rid, col, shape, pitch)
    print("regions t=%.0fs" % (time.time() - t0))

    # ---- (0) 영역 요약, RMS (마스크별), CAD 복잡도 구간별 RMS ------------------------------------------------------
    rep["regions"] = {}
    cad_bins = np.array([0, 0.003, 0.01, 0.03, 0.1, np.inf])
    for b, reg in regions.items():
        d = dict(n_points=int(len(reg["pid"])), px_mm=reg["px_mm"], z_median_mm=reg["zmed"], long_axis_deg=reg["long_axis_deg"],
                 aspect=reg["aspect"], n_px={mn: int(m.sum()) for mn, m in reg["masks"].items()})
        if "check_ray_vs_p2pl" in reg:
            d["check_ray_depth_resid_vs_p2pl"] = reg["check_ray_vs_p2pl"]
        d["rms_mm"] = {}
        for k, im in reg["imgs"].items():
            d["rms_mm"][k] = {mn: (float(np.sqrt(np.mean(im[m & np.isfinite(im)] ** 2))) if (m & np.isfinite(im)).sum() > 50 else None)
                              for mn, m in reg["masks"].items()}
        ch = np.abs(reg["imgs"]["cad_hp"]); Mi = reg["masks"]["int"]
        rows = []
        for lo, hi in zip(cad_bins[:-1], cad_bins[1:]):
            m = Mi & (ch >= lo) & (ch < hi)
            if m.sum() < 30:
                continue
            ent = dict(cad_hp_lo=float(lo), cad_hp_hi=float(hi), n_px=int(m.sum()), frac=float(m.sum() / Mi.sum()))
            for k in ("p2plhp_R12", "p2plhp_N10", "raw_hp", "p2pl_R12", "p2plhp_jig", "p2pl_jig"):
                if k in reg["imgs"]:
                    v = reg["imgs"][k][m]; v = v[np.isfinite(v)]
                    ent[k] = float(np.sqrt(np.mean(v ** 2))) if len(v) > 30 else None
            rows.append(ent)
        d["rms_vs_cad_complexity"] = rows
        rep["regions"][reg["name"]] = d

    # ---- (a,c) 스펙트럼 ---------------------------------------------------------------------------------------
    plan = {"p2pl_R12": ("corr", "int", "smooth10"), "p2pl_N10": ("int",), "p2plhp_R12": ("int", "smooth10"),
            "p2plhp_N10": ("int",), "raw_hp": ("int", "smooth10", "smooth3"), "cad_hp": ("int",),
            "p2pl_jig": ("corr", "smooth10"), "p2plhp_jig": ("smooth10",)}
    rep["spectra"] = {}; store = {}
    for b, reg in regions.items():
        nm = reg["name"]; px = reg["px_mm"]; rep["spectra"][nm] = {}
        for k, mnames in plan.items():
            if k not in reg["imgs"]:
                continue
            for mn in mnames:
                im = reg["imgs"][k]
                vm = np.isfinite(im) & reg["masks"][mn]
                if vm.sum() < 300:
                    continue
                key = f"{k}@{mn}"; ent = dict(n_px=int(vm.sum()))
                # BT PSD (전체 영역)
                bt = bt_psd(im, vm, BT_L)
                fr, ps = radial(bt["S"], bt["nfft"], px, BT_L)
                ent["bt"] = dict(L=BT_L, var=bt["var"], frac_lags_supported=bt["frac_lags_supported"],
                                 radial_f_cyc_per_mm=fr.tolist(), radial_psd=ps.tolist(),
                                 octave_rms_mm={f"{a}-{c}mm": float(np.sqrt(max(band_var(bt["S"], bt["nfft"], px, a, c), 0)))
                                                for a, c in OCTAVES},
                                 bands={bn: band_tensor(bt["S"], bt["nfft"], px, *lim) for bn, lim in BANDS.items()})
                store[(nm, key, "bt")] = bt
                # 최대 gap-free 직사각형
                r0, c0, h_, w_ = largest_rect(vm, min_side=12)
                if h_:
                    ent["largest_rect"] = dict(r0=int(r0), c0=int(c0), h=int(h_), w=int(w_), h_mm=h_ * px, w_mm=w_ * px,
                                               rms=float(np.std(detrend_plane(im[r0:r0 + h_, c0:c0 + w_]))))
                    sq = min(h_, w_)
                    if sq >= 24:
                        rs, cs = r0 + (h_ - sq) // 2, c0 + (w_ - sq) // 2
                        Ssq = psd2d(im[rs:rs + sq, cs:cs + sq])
                        ent["largest_rect"]["square_px"] = int(sq)
                        ent["largest_rect"]["peaks_offaxis"] = peaks2d_ring(Ssq, sq, 1, px)
                        ent["largest_rect"]["bands"] = {bn: band_tensor(Ssq, sq, px, *lim) for bn, lim in BANDS.items()}
                # Welch 2D (제품 32, 지그 64)
                size = 64 if b == 0 else 32
                Wl = welch2d(im, vm, size)
                if Wl is not None:
                    ent[f"welch{size}"] = dict(n_tiles=Wl["n_tiles"], k_eff=Wl["k_eff"],
                                               peaks_offaxis=peaks2d_ring(Wl["S"], size, Wl["k_eff"], px),
                                               bands={bn: band_tensor(Wl["S"], size, px, *lim) for bn, lim in BANDS.items()})
                    store[(nm, key, "welch")] = Wl
                # 1D 행/열 선 검출
                for ax_, an in ((1, "along_u_rows"), (0, "along_v_cols")):
                    L1 = 128 if b == 0 else (64 if b in (2, 3) else 32)
                    w1 = welch1d(im, vm, ax_, L1)
                    if w1 is None and L1 > 32:
                        L1 = 32; w1 = welch1d(im, vm, ax_, L1)
                    if w1 is not None:
                        f1, s1, n1 = w1
                        ent[an] = dict(L=L1, n_segments=n1, f_cpx=f1.tolist(), psd=s1.tolist(), **lines1d(f1, s1, n1, px))
                        store[(nm, key, an)] = (f1, s1, n1)
                rep["spectra"][nm][key] = ent
        print("spectra", nm, "t=%.0fs" % (time.time() - t0))

    # ---- (b) 배리오그램 (영역) -------------------------------------------------------------------------------
    rep["variogram"] = {}; vg_store = {}
    ML = 40; lags = np.array([1, 2, 3, 5, 7, 10, 15, 20, 30])
    for b, reg in regions.items():
        nm = reg["name"]; px = reg["px_mm"]; rep["variogram"][nm] = {}
        for k, mnames in (("p2pl_R12", ("int", "smooth10")), ("p2plhp_R12", ("int", "smooth10")), ("raw_hp", ("int", "smooth10")),
                          ("p2pl_N10", ("int",)), ("p2pl_jig", ("smooth10",)), ("p2plhp_jig", ("smooth10",))):
            if k not in reg["imgs"]:
                continue
            for mn in mnames:
                im = reg["imgs"][k]; vm = np.isfinite(im) & reg["masks"][mn]
                if vm.sum() < 1500:
                    continue
                Gm, var = variogram_map(im, vm, ML)
                vg_store[(nm, f"{k}@{mn}")] = (Gm, var)
                dirs_ = {"u_0deg": 0.0, "v_90deg": 90.0, "diag_45deg": 45.0, "diag_135deg": 135.0}
                if b:
                    dirs_["part_long_axis"] = reg["long_axis_deg"]; dirs_["part_cross_axis"] = (reg["long_axis_deg"] + 90) % 180
                rep["variogram"][nm][f"{k}@{mn}"] = dict(
                    var=var, lags_px=lags.tolist(), lags_mm=(lags * px).tolist(),
                    directional_sqrt_gamma={dn: np.sqrt(directional(Gm, ML, th, lags)).tolist() for dn, th in dirs_.items()},
                    aniso={f"{h}px": aniso_fit(Gm, ML, h) for h in (3, 5, 10, 15)},
                    corr_length_px=corr_length_px(Gm, var, ML))
    print("variogram t=%.0fs" % (time.time() - t0))

    # ---- (b) 세그먼트 방향 판정 ------------------------------------------------------------------------------
    segs = segments_of(regions)
    rep["segments"] = []
    for sg in segs:
        reg = regions[sg["b"]]; px = reg["px_mm"]
        ent = dict(name=sg["name"], body=reg["name"], n_px=int(sg["mask"].sum()), long_axis_deg=sg["long_axis"], aspect=sg["aspect"])
        variants = ((("p2plhp_R12", "int"), ("raw_hp", "int"), ("raw_hp", "smooth10")) if sg["b"]
                    else (("p2plhp_jig", "smooth10"), ("raw_hp", "smooth10")))
        for k, mv in variants:
            im = reg["imgs"][k]; vm = sg["mask"] & np.isfinite(im) & reg["masks"][mv]
            if vm.sum() < 300:
                continue
            sl = crop(vm, 25)
            Gm, var = variogram_map(im[sl], vm[sl], 20)
            cl = corr_length_px(Gm, var, 20)
            null = synthetic_iso_null(vm[sl], max(cl / 1.5, 1.0), (3, 5), n_sim=40)
            e2 = dict(rms=float(np.sqrt(np.mean(im[vm] ** 2))), corr_length_px=cl, null_sigma_px=max(cl / 1.5, 1.0))
            for h in (3, 5):
                a = aniso_fit(Gm, 20, h)
                if a is None:
                    continue
                a["null_p95_synthetic"] = null.get(h, {}).get("p95")
                a["significant"] = bool(a["null_p95_synthetic"] is not None and a["aniso"] > a["null_p95_synthetic"])
                a["angle_to_image_u"] = ang_diff(a["max_variation_dir_deg"], 0.0)
                if sg["b"]:
                    a["angle_to_part_long_axis"] = ang_diff(a["max_variation_dir_deg"], sg["long_axis"])
                e2[f"vario_h{h}px"] = a
            bt = bt_psd(im[sl], vm[sl], BT_LS)
            e2["bt_band_1-5mm"] = band_tensor(bt["S"], bt["nfft"], px, 1.0, 5.0)
            e2["n_px"] = int(vm.sum())
            ent[f"{k}@{mv}"] = e2
        rep["segments"].append(ent)
    # 일관성: 유의한 세그먼트의 θ(이미지) vs θ-장축(부품) 축방향 평균 결합도 R (1=완전 일치, 0=무작위)
    cons = {}
    for k in ("p2plhp_R12@int", "raw_hp@int", "raw_hp@smooth10"):
        for h in (3, 5):
            th_img, th_part, names = [], [], []
            for s in rep["segments"]:
                e = s.get(k, {}).get(f"vario_h{h}px")
                if e and e["significant"] and np.isfinite(s["long_axis_deg"]) and s["aspect"] >= 1.5:
                    th_img.append(e["max_variation_dir_deg"]); th_part.append(e["max_variation_dir_deg"] - s["long_axis_deg"])
                    names.append(s["name"])
            if len(th_img) >= 2:
                R_img = float(np.abs(np.mean(np.exp(2j * np.radians(th_img)))))
                R_part = float(np.abs(np.mean(np.exp(2j * np.radians(th_part)))))
                cons[f"{k}_h{h}"] = dict(n=len(th_img), segments=names, theta_image=th_img,
                                         theta_minus_long_axis=[float(t % 180) for t in th_part],
                                         R_image_frame=R_img, R_part_frame=R_part)
    rep["orientation_consistency"] = cons
    # 전 세그먼트(유의성 무관) 축방향 Rayleigh 검정: 이미지 좌표계 vs 부품 좌표계(θ-장축) 에서의 방향 집중도
    ray = {}
    for k in ("p2plhp_R12@int", "raw_hp@int", "raw_hp@smooth10"):
        th_img, th_part, names = [], [], []
        for s_ in rep["segments"]:
            e = s_.get(k, {}).get("vario_h3px")
            if e and np.isfinite(s_["long_axis_deg"]) and s_["aspect"] >= 1.5:
                th_img.append(e["max_variation_dir_deg"]); th_part.append((e["max_variation_dir_deg"] - s_["long_axis_deg"]) % 180)
                names.append(s_["name"])
        n_ = len(th_img)
        if n_ >= 3:
            res = dict(n=n_, segments=names, theta_image=th_img, theta_minus_long_axis=th_part)
            for fr, th in (("image", th_img), ("part", th_part)):
                z = np.exp(2j * np.radians(th)).mean()
                Rn = n_ * abs(z)
                pval = float(np.exp(np.sqrt(1 + 4 * n_ + 4 * (n_ ** 2 - Rn ** 2)) - (1 + 2 * n_)))
                res[f"R_{fr}"] = float(abs(z)); res[f"mean_dir_{fr}_deg"] = float(np.degrees(np.angle(z)) / 2 % 180)
                res[f"rayleigh_p_{fr}"] = min(pval, 1.0)
            ray[k] = res
    rep["orientation_rayleigh_all_segments"] = ray
    print("segments t=%.0fs" % (time.time() - t0))

    # ---- (d) 보정/전처리 후보 진단 (기록 없음, 변환 고정) ----------------------------------------------------------
    cls_img = np.full(shape, -1, np.int8)
    for b in BODIES:
        reg = regions[b]
        cls_img[reg["masks"]["corr"]] = 0
        cls_img[reg["masks"]["int"]] = 1
        cls_img[reg["masks"]["smooth10"]] = 2
    rep["smoothing_diag"] = smoothing_diag(rid, col, shape, Tz, cls_img)
    print("smoothing t=%.0fs" % (time.time() - t0))
    rep["blur_forward_diag"] = blur_forward_diag(regions, rid, col, shape, Tz, cls_img)
    print("blur t=%.0fs" % (time.time() - t0))
    # 필터 지문: 지그 raw_hp@smooth10 1D 스펙트럼 영점 → 5-tap 커널
    fp = {}
    for an in ("along_u_rows", "along_v_cols"):
        e = rep["spectra"]["JIG"]["raw_hp@smooth10"].get(an)
        if e and len(e["spectral_nulls"]) >= 2:
            f1, f2 = sorted(m_["f_cpx"] for m_ in e["spectral_nulls"])[:2]
            fp[an] = dict(null1_cpx=f1, null2_cpx=f2, null1_period_px=1 / f1, null1_period_mm=regions[0]["px_mm"] / f1,
                          kernel_5tap=kernel_from_nulls(f1, f2))
    rep["filter_fingerprint"] = fp
    rep["method_checks_synthetic"] = method_checks(regions)
    print("method checks", rep["method_checks_synthetic"])

    save_json(rep, OUT / "summary_full.json")
    save_json(compact_summary(rep), OUT / "summary.json")
    np.savez_compressed(OUT / "rasters.npz", **{f"{reg['name']}__{k}": im.astype(np.float32) for reg in regions.values()
                                                 for k, im in reg["imgs"].items()},
                        **{f"{reg['name']}__mask_{mn}": m for reg in regions.values() for mn, m in reg["masks"].items()})
    make_figures(regions, rep, store, vg_store, segs, shape)
    print("done t=%.0fs" % (time.time() - t0))
    return rep


# =================================================================================================================
COL = {"COVER_REAR": "C0", "TEMPLE_L": "C1", "TEMPLE_R": "C2", "SPK_R": "C3", "SPK_L": "C4", "JIG": "k"}


def make_figures(regions, rep, store, vg_store, segs, shape):
    # fig1 래스터 개관
    fig, ax = plt.subplots(2, 2, figsize=(22, 16))
    comp = {k: np.full(shape, np.nan) for k in ("p2pl", "p2plhp", "raw_hp", "cad_hp")}
    for reg in regions.values():
        for k in comp:
            kk = {"p2pl": "p2pl_R12", "p2plhp": "p2plhp_R12"}.get(k, k) if reg["b"] else {"p2pl": "p2pl_jig", "p2plhp": "p2plhp_jig"}.get(k, k)
            im = reg["imgs"].get(kk)
            comp[k] = np.where(np.isfinite(im), im, comp[k])
    ttl = {"p2pl": "signed p2pl (product: R12, jig: jig CAD @T_jig), corr only",
           "p2plhp": f"p2pl high-pass (local quadric sigma={SIG_W:.0f}px)",
           "raw_hp": "raw PCD depth high-pass (NO CAD), normal-projected",
           "cad_hp": "CAD virtual scan through the same filter (geometry leakage)"}
    for a, (k, im) in zip(ax.ravel(), comp.items()):
        lim = 0.2 if k == "p2pl" else 0.1
        h = a.imshow(im, cmap="seismic", vmin=-lim, vmax=lim, interpolation="nearest")
        plt.colorbar(h, ax=a, fraction=0.03, label="mm"); a.set_title(ttl[k]); a.set_xlabel("column (u)"); a.set_ylabel("row (v)")
    for sg in segs:
        rr, cc = np.nonzero(sg["mask"])
        ax[1, 0].text(cc.mean(), rr.mean(), sg["name"].split("_r")[0], fontsize=7, color="lime")
    plt.tight_layout(); plt.savefig(OUT / "fig1_rasters.png", dpi=55); plt.close()

    # fig2 확대
    crops = [(2, "p2pl_R12", (560, 700, 250, 950), 0.2), (2, "raw_hp", (560, 700, 250, 950), 0.1),
             (2, "cad_hp", (560, 700, 250, 950), 0.1), (0, "raw_hp", (200, 560, 330, 780), 0.01)]
    fig, ax = plt.subplots(len(crops), 1, figsize=(18, 22))
    for a, (b, k, (r0, r1, c0, c1), lim) in zip(ax, crops):
        im = regions[b]["imgs"][k][r0:r1, c0:c1]
        h = a.imshow(im, cmap="seismic", vmin=-lim, vmax=lim, interpolation="nearest", extent=(c0, c1, r1, r0))
        plt.colorbar(h, ax=a, fraction=0.02, label="mm"); a.set_title(f"{NAMES[b]} {k}  (color limit ±{lim} mm)")
    plt.tight_layout(); plt.savefig(OUT / "fig2_crops.png", dpi=55); plt.close()

    # fig3 방사 진폭 스펙트럼 (BT) + 옥타브 RMS
    fig, ax = plt.subplots(1, 3, figsize=(24, 7))
    for a, (pk, jk, t) in zip(ax[:2], (("raw_hp@int", "raw_hp@smooth10", "raw PCD high-pass (no CAD): product int / jig smooth10"),
                                        ("p2plhp_R12@int", "p2plhp_jig@smooth10", "p2pl high-pass: product R12 int / jig smooth10"))):
        for nm, cl in COL.items():
            key = jk if nm == "JIG" else pk
            if (nm, key, "bt") in store:
                bt = store[(nm, key, "bt")]
                px = [r for r in regions.values() if r["name"] == nm][0]["px_mm"]
                fr, ps = radial(bt["S"], bt["nfft"], px, BT_L)
                a.loglog(fr, np.sqrt(ps) * px, color=cl, label=nm)
        fh, hh = hp_transfer()
        a.set_xlabel("spatial frequency (cycles/mm)"); a.set_ylabel("amplitude spectral density (mm per cyc/mm)")
        a.set_title(t); a.grid(True, which="both", alpha=0.3); a.legend(fontsize=8)
        for lam in (1, 3):
            a.axvline(1 / lam, color="gray", ls=":")
    octs = [f"{a_}-{c_}mm" for a_, c_ in OCTAVES]
    x = np.arange(len(octs)); wdt = 0.13
    for i, (nm, cl) in enumerate(COL.items()):
        key = "raw_hp@smooth10" if nm == "JIG" else "raw_hp@int"
        e = rep["spectra"][nm].get(key)
        if e:
            ax[2].bar(x + i * wdt, [e["bt"]["octave_rms_mm"][o] for o in octs], wdt, color=cl, label=nm)
    ax[2].set_xticks(x + 2.5 * wdt); ax[2].set_xticklabels([f"λ {o}" for o in octs]); ax[2].set_yscale("log")
    ax[2].set_ylabel("RMS in wavelength octave (mm)"); ax[2].set_title("raw_hp octave RMS (product int, jig smooth10)")
    ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3, which="both")
    plt.tight_layout(); plt.savefig(OUT / "fig3_amplitude_spectra.png", dpi=65); plt.close()

    # fig4 1D 스펙트럼 (u vs v) — 선 / 필터 영점
    sel = [("JIG", "raw_hp@smooth10"), ("JIG", "p2pl_jig@smooth10"), ("TEMPLE_L", "raw_hp@int"), ("TEMPLE_R", "raw_hp@int"),
           ("TEMPLE_L", "p2plhp_R12@int"), ("TEMPLE_R", "p2plhp_R12@int"), ("COVER_REAR", "raw_hp@int"), ("SPK_R", "raw_hp@int")]
    fig, ax = plt.subplots(2, 4, figsize=(26, 11))
    for a, (nm, key) in zip(ax.ravel(), sel):
        for an, cl in (("along_u_rows", "C0"), ("along_v_cols", "C3")):
            if (nm, key, an) in store:
                f1, s1, n1 = store[(nm, key, an)]
                a.semilogy(f1, s1, color=cl, label=f"{an} (L={2 * (len(f1) - 1)}, n={n1})")
        a.set_title(f"{nm} {key}"); a.set_xlabel("cycles/px"); a.legend(fontsize=8); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "fig4_1d_spectra_u_vs_v.png", dpi=55); plt.close()

    # fig5 2D PSD (BT, log)
    sel = [("TEMPLE_L", "p2plhp_R12@int"), ("TEMPLE_R", "p2plhp_R12@int"), ("COVER_REAR", "p2plhp_R12@int"), ("SPK_R", "p2plhp_R12@int"),
           ("TEMPLE_L", "raw_hp@int"), ("TEMPLE_R", "raw_hp@int"), ("COVER_REAR", "raw_hp@int"), ("JIG", "raw_hp@smooth10")]
    fig, ax = plt.subplots(2, 4, figsize=(24, 12))
    for a, (nm, key) in zip(ax.ravel(), sel):
        if (nm, key, "bt") in store:
            bt = store[(nm, key, "bt")]
            Sd = np.log10(np.maximum(bt["S"], bt["S"].max() * 1e-4))
            a.imshow(Sd, extent=(-0.5, 0.5, 0.5, -0.5), cmap="magma")
            a.set_title(f"{nm} {key}\nlog10 BT-PSD (L={bt['L']}px, n_px={bt['n_px']})")
            a.set_xlabel("f_u (cyc/px)"); a.set_ylabel("f_v (cyc/px)")
            for r_ in (1 / 5.0, 1 / 15.0):
                a.add_patch(plt.Circle((0, 0), r_, fill=False, ec="cyan", ls=":", lw=0.8))
    plt.tight_layout(); plt.savefig(OUT / "fig5_psd2d.png", dpi=60); plt.close()

    # fig6 세그먼트 방향
    fig, ax = plt.subplots(1, 3, figsize=(30, 8))
    for a, k in zip(ax, ("p2plhp_R12@int", "raw_hp@int", "raw_hp@smooth10")):
        names, la, th, an, sig, nul = [], [], [], [], [], []
        for s in rep["segments"]:
            kk = k if not s["name"].startswith("JIG") else ("p2plhp_jig@smooth10" if k.startswith("p2plhp") else "raw_hp@smooth10")
            e = s.get(kk, {}).get("vario_h3px")
            if not e:
                continue
            names.append(s["name"].split("_r")[0] if not s["name"].startswith("JIG") else s["name"]); la.append(s["long_axis_deg"])
            th.append(e["max_variation_dir_deg"]); an.append(e["aniso"]); sig.append(e["significant"]); nul.append(e["null_p95_synthetic"] or np.nan)
        y = np.arange(len(names))
        a.scatter(th, y, c=["r" if s_ else "gray" for s_ in sig], s=[300 * max(v, 0.02) for v in an], label="max-variation dir (size=aniso; red=significant)")
        a.scatter(la, y, marker="|", s=300, c="b", label="part long axis")
        a.scatter([(v + 90) % 180 if np.isfinite(v) else np.nan for v in la], y, marker="|", s=300, c="c", label="part cross axis")
        for yy, (v, nn) in enumerate(zip(an, nul)):
            a.text(182, yy, f"an={v:.2f} (null95={nn:.2f})", fontsize=8, va="center")
        a.set_yticks(y); a.set_yticklabels(names, fontsize=8); a.set_xlim(-5, 230); a.set_xlabel("image angle (deg; 0=u, 90=v)")
        a.axvline(0, color="k", lw=0.5); a.axvline(90, color="k", lw=0.5); a.axvline(180, color="k", lw=0.5)
        a.set_title(f"{k}: variogram anisotropy at h=3px (0.6 mm) per segment"); a.legend(fontsize=8, loc="lower right")
    plt.tight_layout(); plt.savefig(OUT / "fig6_segment_orientation.png", dpi=65); plt.close()

    # fig7 방향 배리오그램
    fig, ax = plt.subplots(2, 3, figsize=(24, 13))
    for a, nm in zip(ax.ravel(), ["COVER_REAR", "TEMPLE_L", "TEMPLE_R", "SPK_R", "SPK_L", "JIG"]):
        for key, ls in (("p2plhp_R12@int", "-"), ("raw_hp@int", "--"), ("p2plhp_jig@smooth10", "-"), ("raw_hp@smooth10", "--")):
            if key not in rep["variogram"].get(nm, {}) or (nm != "JIG" and "smooth10" in key):
                continue
            d = rep["variogram"][nm][key]
            for (dn, v), cl in zip(d["directional_sqrt_gamma"].items(), ("C0", "C1", "C2", "C3", "C4", "C5")):
                a.plot(d["lags_mm"], v, color=cl, ls=ls, marker=".", label=f"{key} {dn}")
        a.set_title(f"{nm}: directional sqrt(variogram)"); a.set_xlabel("lag (mm)"); a.set_ylabel("sqrt γ (mm)")
        a.legend(fontsize=6); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "fig7_directional_variogram.png", dpi=60); plt.close()

    # fig8 CAD 복잡도 구간별 RMS
    fig, ax = plt.subplots(1, 2, figsize=(18, 6))
    for a, k in zip(ax, ("p2plhp_R12", "raw_hp")):
        for nm, cl in COL.items():
            rows = rep["regions"][nm]["rms_vs_cad_complexity"]
            kk = k if nm != "JIG" else ("p2plhp_jig" if k == "p2plhp_R12" else k)
            xs = [r["cad_hp_hi"] if np.isfinite(r["cad_hp_hi"]) else 0.3 for r in rows if r.get(kk) is not None]
            ys = [r[kk] for r in rows if r.get(kk) is not None]
            a.semilogx(xs, ys, "o-", color=cl, label=nm)
        a.set_xlabel("upper edge of |cad_hp| bin (mm; 0.3 = >0.1)"); a.set_ylabel("RMS (mm)"); a.set_title(f"{k} RMS vs local CAD complexity")
        a.grid(alpha=0.3, which="both"); a.legend()
    plt.tight_layout(); plt.savefig(OUT / "fig8_rms_vs_cad_complexity.png", dpi=65); plt.close()

    # fig9 평활 진단
    sd = rep["smoothing_diag"]
    sigs = [int(k.split("_")[1][:-2]) for k in sd if k.startswith("sigma")]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    for k, mk in (("R12", "o"), ("N10", "s")):
        for kk, cl in (("product_val", "C0"), ("rim_val", "C1"), ("product_dev", "C2")):
            ax[0].plot(sigs, [sd[f"sigma_{s}px"][k][kk]["rmse"] for s in sigs], marker=mk, color=cl, label=f"{k} {kk}")
            ax[1].plot(sigs, [sd[f"sigma_{s}px"][k][kk]["ratio"] for s in sigs], marker=mk, color=cl, label=f"{k} {kk}")
    ax[0].axhline(0.1, color="r", ls=":"); ax[1].axhline(0.9, color="r", ls=":")
    ax[0].set_ylabel("rmse_p2pl (mm)"); ax[1].set_ylabel("ratio (p2s<=0.3)")
    for a in ax:
        a.set_xlabel("CAD-free depth smoothing sigma (px; 0=original)  [transforms fixed]"); a.grid(alpha=0.3); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "fig9_smoothing_diag.png", dpi=65); plt.close()


if __name__ == "__main__":
    main()
