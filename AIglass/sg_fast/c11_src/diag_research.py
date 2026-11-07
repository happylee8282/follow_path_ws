"""F007 진단 (key=research): H4 센서/재질 한계 — 문헌 조사 + 단일 촬영 PCD 의 정량 정합성 점검.

원본 데이터는 읽기 전용. 결과: results/f007_diag/research/ (summary.json, README.md, *.png)
실행: cd src && SG_SERIES=v2 ../.venv/bin/python diag_research.py

(A) 실측 PCD (읽기 전용)
  A1 픽셀 격자 복원: u=x/z, v=y/z 의 이웃 간격(rad/px), 격자선 이탈(px), BFS 로 전역 정수 픽셀 좌표 부여
      → 조직화(organized) 영상 복원. 카메라 모델 후보(Zivid 2+ 5MP 계열 vs Zivid 2 M70 등)와 각 피치 비교.
  A2 업샘플링(2x2 보간) 흔적 검사: 짝/홀 픽셀 열·행의 2차차분 강건 std 비.
  A3 잔차장: 제품 = R12 p2pl(CAD 기준), 지그 = 지그 CAD p2pl(T_jig). 픽셀 2차차분 강건 노이즈, 고역(σ≤3mm) RMS.
  A4 창(32x32 px=6.4mm) 2D PSD: 2차곡면 detrend + Hann. 반경 PSD, 유효 Gaussian 평활 σ_eff 적합,
      비등방성(카메라 u/v 축 vs body 장축) — 센서 기원(카메라 축 고정) vs 표면 기원(부품 축 추종) 판별 단서.
(Q) 빠른 점검: CAD 무관 광선방향 평활 P' 를 R12 자세 고정으로 고정 평가(metrics) — 기록(expt.record) 없음
(B) 합성(SYNTHETIC, 방법 검증 전용 — 실측 검증 아님)
  백색잡음 격자(0.2 mm)에 Gaussian 평활 σ_s px 적용 → 동일 지표(2차곡면 거칠기 r=0.6/1.5/3 mm 비, PSD σ_eff)
  로 실측 지그/제품 서명과 비교, 평활 전 등가 픽셀 잡음 σ_raw 역산.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, load_pcd, local_plane_stats  # noqa: E402
from evaluate import load_sets  # noqa: E402
from scene import CadScene, transform  # noqa: E402

OUT = RESULTS / "f007_diag" / "research"
OUT.mkdir(parents=True, exist_ok=True)
EXP = RESULTS / "experiments_v2" / "R12_piecewise_tukey_multistart"
NAMES = {0: "JIG", 1: "COVER_REAR", 2: "TEMPLE_L", 3: "TEMPLE_R", 4: "SPK_R", 5: "SPK_L"}
RNG = np.random.default_rng(0)
MAD = 1.4826


def rstd(a):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    return float(MAD * np.median(np.abs(a - np.median(a)))) if len(a) else float("nan")


# ----------------------------------------------------------------------------- A1 grid
def build_grid(P):
    u = P[:, 0] / P[:, 2]
    v = P[:, 1] / P[:, 2]
    UV = np.c_[u, v]
    tree = cKDTree(UV)
    d, nb = tree.query(UV, k=9)
    pitch0 = float(np.median(d[:, 1]))
    I = np.repeat(np.arange(len(P)), 8)
    J = nb[:, 1:].ravel()
    D = (UV[J] - UV[I]) / pitch0
    S = np.rint(D)
    frac = np.abs(D - S)
    ok = (np.abs(S).sum(1) == 1) & (frac.max(1) < 0.15)
    I, J, S, D = I[ok], J[ok], S[ok].astype(int), D[ok]
    # 격자 통계
    hz = S[:, 1] == 0
    pitch_u = np.abs(D[hz, 0]) * pitch0
    pitch_v = np.abs(D[~hz, 1]) * pitch0
    offgrid = np.r_[D[hz, 1], D[~hz, 0]]  # 행/열 방향 수직 이탈 (px)
    n = len(P)
    G = coo_matrix((np.ones(len(I)), (I, J)), shape=(n, n)).tocsr()
    ncomp, comp = connected_components(G, directed=False)
    sizes = np.bincount(comp)
    step = {}
    # BFS 전파
    gi = np.full(n, np.iinfo(np.int64).min, dtype=np.int64)
    gj = np.full(n, np.iinfo(np.int64).min, dtype=np.int64)
    Gc = G.tocsr()
    order_comp = np.argsort(-sizes)
    assigned = np.zeros(n, bool)
    main_pts = None
    for rank, c in enumerate(order_comp):
        members = np.nonzero(comp == c)[0]
        root = members[0]
        order, pred = breadth_first_order(Gc, root, directed=False, return_predecessors=True)
        if rank == 0:
            gi[root], gj[root] = 0, 0
        else:
            if main_pts is None:
                main_idx = np.nonzero(assigned)[0]
                main_tree = cKDTree(UV[main_idx])
                main_pts = main_idx
            _, k = main_tree.query(UV[root])
            ref = main_pts[k]
            # 국소 피치(참조점 주변) 로 간극 보정
            dd = (UV[root] - UV[ref]) / pitch0
            gi[root] = gi[ref] + int(np.rint(dd[0]))
            gj[root] = gj[ref] + int(np.rint(dd[1]))
        for node in order[1:]:
            p = pred[node]
            dd = np.rint((UV[node] - UV[p]) / pitch0).astype(int)
            gi[node] = gi[p] + dd[0]
            gj[node] = gj[p] + dd[1]
        assigned[order] = True
    gi -= gi.min()
    gj -= gj.min()
    H, W = int(gj.max()) + 1, int(gi.max()) + 1
    lin = gj * W + gi
    uniq, cnt = np.unique(lin, return_counts=True)
    collisions = int((cnt > 1).sum())
    stats = dict(pitch_rad_median=pitch0, pitch_u_rad_p05_p50_p95=np.percentile(pitch_u, [5, 50, 95]).tolist(),
                 pitch_v_rad_p05_p50_p95=np.percentile(pitch_v, [5, 50, 95]).tolist(),
                 focal_px_equiv=1.0 / pitch0,
                 spacing_mm_at_z=dict({f"{z}": z * pitch0 for z in (495, 505, 517, 600)}),
                 offgrid_perp_px_p50_p95_p99=np.percentile(np.abs(offgrid), [50, 95, 99]).tolist(),
                 n_components=int(ncomp), largest_components=sizes[order_comp[:5]].tolist(),
                 image_HxW=[H, W], fill_ratio=float(n / (H * W)), pixel_collisions=collisions)
    return gi, gj, H, W, stats


def camera_candidates(pitch):
    # Zivid FAQ FOV 표 (support.zivid.com FAQ) / 센서 해상도 (Point Cloud Structure 문서)
    c = {
        "Zivid 2+ M60/MR60 (2448x2048, 579 mm @600)": 579 / 2448 / 600,
        "Zivid 2+ M60/MR60 (1096 mm @1100)": 1096 / 2448 / 1100,
        "Zivid 2+ M130/MR130 (793 mm @1300)": 793 / 2448 / 1300,
        "Zivid 2+ L110/LR110 (1096 mm @1100)": 1096 / 2448 / 1100,
        "Zivid 2 M70 (1944x1200, 754 mm @700)": 754 / 1944 / 700,
        "Zivid 2 L100 (1147 mm @1000)": 1147 / 1944 / 1000,
        "Zivid 3 XL250 (2816x2816, 1750 mm @2500)": 1750 / 2816 / 2500,
    }
    return {k: dict(pitch_rad=v, ratio_to_measured=v / pitch, subsample2x2_ratio=2 * v / pitch) for k, v in c.items()}


# ----------------------------------------------------------------------------- helpers
def quad_rough(Pts, tree, ids, rad, min_nb=12):
    """residual_structure.quad_rough 와 동일 정의 (국소 PCA 좌표 2차곡면 잔차 std)."""
    out = np.full(len(ids), np.nan)
    for k, i in enumerate(ids):
        nb = tree.query_ball_point(Pts[i], rad)
        if len(nb) < min_nb:
            continue
        X = Pts[nb] - Pts[nb].mean(0)
        _, v = np.linalg.eigh(X.T @ X)
        L = X @ v
        uu, s, h = L[:, 2], L[:, 1], L[:, 0]
        A = np.c_[np.ones_like(uu), uu, s, uu * uu, uu * s, s * s]
        c, *_ = np.linalg.lstsq(A, h, rcond=None)
        out[k] = np.std(h - A @ c)
    return out


def masked_gauss(img, mask, sig):
    a = np.where(mask, img, 0.0)
    w = ndimage.gaussian_filter(mask.astype(float), sig, mode="constant")
    s = ndimage.gaussian_filter(a, sig, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / w


WIN = 32
YY, XX = np.mgrid[0:WIN, 0:WIN] - (WIN - 1) / 2
QB = np.c_[np.ones(WIN * WIN), XX.ravel(), YY.ravel(), XX.ravel() ** 2, (XX * YY).ravel(), YY.ravel() ** 2]
HANN = np.outer(np.hanning(WIN), np.hanning(WIN))
FREQ = np.fft.fftfreq(WIN)  # cycles / px


PERWIN: list = []   # window_psd 호출마다 창별 band RMS 누적 (호출 전 clear)
PITCH_MM = [0.207]


def perwin_median():
    if not PERWIN:
        return None
    return {k: float(np.median([d[k] for d in PERWIN])) for k in PERWIN[0]}


def window_psd(img, mask, stride=8, max_win=4000, clean_k=6.0):
    """mask 가 전부 참인 WINxWIN 창: 2차곡면 detrend → Hann → |FFT|^2. 반환 평균 2D PSD (px 단위 주파수)."""
    H, W = img.shape
    ys = np.arange(0, H - WIN, stride)
    xs = np.arange(0, W - WIN, stride)
    full = ndimage.uniform_filter(mask.astype(float), WIN, mode="constant", origin=(-(WIN // 2), -(WIN // 2)))
    cand = [(y, x) for y in ys for x in xs if full[y, x] > 0.9999]
    if len(cand) > max_win:
        cand = [cand[i] for i in RNG.choice(len(cand), max_win, replace=False)]
    acc = np.zeros((WIN, WIN))
    n = 0
    rms = []
    nrej = 0
    for y, x in cand:
        w = img[y:y + WIN, x:x + WIN]
        if not np.all(np.isfinite(w)):
            continue
        c, *_ = np.linalg.lstsq(QB, w.ravel(), rcond=None)
        r = (w.ravel() - QB @ c).reshape(WIN, WIN)
        s = rstd(r)
        if np.max(np.abs(r)) > clean_k * max(s, 1e-6) + 1e-4:  # 국소 단차/특징 창 제외
            nrej += 1
            continue
        F = np.fft.fft2(r * HANN)
        p1 = np.abs(F) ** 2 / np.sum(HANN ** 2)
        acc += p1
        rms.append(float(np.sqrt(np.mean(r ** 2))))
        PERWIN.append(band_rms(p1, PITCH_MM[0]))
        n += 1
    return (acc / max(n, 1)), n, nrej, rms


def radial(psd2, pitch_mm):
    fx, fy = np.meshgrid(FREQ, FREQ)
    fr = np.hypot(fx, fy)
    bins = np.linspace(0, 0.5, 17)
    k = np.digitize(fr.ravel(), bins) - 1
    pr = np.array([psd2.ravel()[k == i].mean() if np.any(k == i) else np.nan for i in range(len(bins) - 1)])
    fc = 0.5 * (bins[1:] + bins[:-1])
    return fc / pitch_mm, pr  # cycles/mm


def fit_sigma_eff(f_cpm, pr, fmin=0.3, fmax=1.8, drange=3e-3):
    """백색잡음*Gaussian 모델: PSD ∝ exp(-(2π f σ)^2) → log PSD 의 f^2 기울기 = -(2πσ)^2. σ (mm).
    적합 대역: [fmin, PSD 가 최대값의 drange 배로 처음 떨어지는 주파수] ∩ [fmin, fmax] (Hann 누설 바닥 회피)."""
    pr = np.asarray(pr); f_cpm = np.asarray(f_cpm)
    below = np.nonzero((f_cpm > fmin) & (pr < drange * np.nanmax(pr)))[0]
    if len(below):
        fmax = min(fmax, f_cpm[below[0]])
    m = (f_cpm >= fmin) & (f_cpm <= fmax) & np.isfinite(pr) & (pr > 0)
    if m.sum() < 3:
        return float("nan")
    a = np.polyfit(f_cpm[m] ** 2, np.log(pr[m]), 1)[0]
    return float(np.sqrt(max(-a, 0)) / (2 * np.pi))


BANDS_MM = ((0.4, 1.0), (1.0, 2.0), (2.0, 6.7))  # 파장 λ 구간 (mm)


def band_rms(psd2, pitch_mm):
    """창 PSD → 파장 대역별 RMS (mm). Parseval: sum(psd2)/N^2 ≈ Hann 가중 평균제곱."""
    fx, fy = np.meshgrid(FREQ / pitch_mm, FREQ / pitch_mm)
    fr = np.hypot(fx, fy)
    out = {}
    for lo, hi in BANDS_MM:
        m = (fr > 1.0 / hi) & (fr <= 1.0 / lo)
        out[f"lambda_{lo}-{hi}mm"] = float(np.sqrt(psd2[m].sum() / WIN ** 2))
    out["total_ex_dc"] = float(np.sqrt(psd2[fr > 0].sum() / WIN ** 2))
    return out


def anisotropy(psd2, pitch_mm, fmin=0.4, fmax=2.0):
    """주파수 대역 내 power 의 방향 분포: 2차 모멘트 텐서 → 장축 각도(카메라 u 축 기준, deg) 와 비등방 비."""
    fx, fy = np.meshgrid(FREQ / pitch_mm, FREQ / pitch_mm)
    fr = np.hypot(fx, fy)
    m = (fr >= fmin) & (fr <= fmax)
    w = psd2[m]
    T = np.array([[np.sum(w * fx[m] ** 2), np.sum(w * fx[m] * fy[m])], [np.sum(w * fx[m] * fy[m]), np.sum(w * fy[m] ** 2)]])
    ev, evec = np.linalg.eigh(T)
    ang = float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180)  # 주파수 공간 장축 (= 잔차 줄무늬의 변화 방향)
    return dict(freq_major_axis_deg_from_u=ang, ratio=float(ev[1] / max(ev[0], 1e-30)))


# ----------------------------------------------------------------------------- B synthetic
def synth_field(sig_px, n=400, seed=0):
    g = np.random.default_rng(seed).standard_normal((n, n))
    return ndimage.gaussian_filter(g, sig_px, mode="wrap") if sig_px > 0 else g


def synthetic_study(pitch_mm, sigmas=(0.0, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)):
    rows = []
    n = 400
    yy, xx = np.mgrid[0:n, 0:n] * pitch_mm
    for s in sigmas:
        f = synth_field(s, n)
        sd = float(f.std())
        Pts = np.c_[xx.ravel(), yy.ravel(), f.ravel()]  # σ_raw = 1 (단위) 백색잡음 평활장, 평면
        tree = cKDTree(Pts[:, :2])
        inner = np.nonzero(((xx > 4) & (xx < xx.max() - 4) & (yy > 4) & (yy < yy.max() - 4)).ravel())[0]
        ids = RNG.choice(inner, 600, replace=False)
        # 2차곡면 거칠기: 잡음 진폭이 격자 간격보다 작은 실측 상황을 흉내내기 위해 z 를 작은 배율로 축소 후 역스케일
        scale = 1e-3
        P3 = Pts.copy(); P3[:, 2] *= scale
        t3 = cKDTree(P3)
        q = {f"r{r}": float(np.nanmedian(quad_rough(P3, t3, ids, r))) / scale for r in (0.6, 1.5, 3.0)}
        rms06, *_ = local_plane_stats(P3, 0.6, ids, min_nb=6)
        d2 = f[:, :-2] - 2 * f[:, 1:-1] + f[:, 2:]
        PERWIN.clear()
        psd2, nw, _, _ = window_psd(f, np.ones_like(f, bool), stride=16, max_win=400, clean_k=1e9)
        fc, pr = radial(psd2, pitch_mm)
        rows.append(dict(sigma_px=s, sigma_mm=s * pitch_mm, field_std=sd, quad_median=q, band_rms_per_unit_raw=band_rms(psd2, pitch_mm),
                         ratio_r15_r06=q["r1.5"] / q["r0.6"], ratio_r3_r15=q["r3.0"] / q["r1.5"],
                         pca_r06_median=float(np.nanmedian(rms06)) / scale,
                         d2_rstd=rstd(d2), sigma_eff_fit_mm=fit_sigma_eff(fc, pr), psd_radial=pr.tolist(), psd_f_cpm=fc.tolist()))
    return rows


# ----------------------------------------------------------------------------- Q quick check
def ray_smoothing_check(P, gi, gj, H, W, S, sig_mm_list=(0.2, 0.4, 0.8, 1.6), jump=0.3):
    """CAD 무관 전처리 빠른 점검: 조직화 격자에서 깊이 불연속(|Δrange|>jump mm)으로 끊긴 영역 내부만
    range 를 Gaussian 평활(광선 방향 고정) → P'. R12 변환 고정(재정합 없음)으로 고정 평가 metrics 계산."""
    from cad_io import load_cached
    from evaluate import metrics
    from scene import CAD_CACHE
    from segment import BODIES
    parts = load_cached(CAD_CACHE)
    bsc = {b: CadScene(parts, groups=("product",), names=ns) for b, (_, ns) in BODIES.items()}
    Tz = np.load(EXP / "transforms.npz")
    bT = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
    names = {b: nm for b, (nm, _) in BODIES.items()}
    rng_ = np.linalg.norm(P, axis=1)
    dirs = P / rng_[:, None]
    IMG = np.full((H, W), np.nan); IMG[gj, gi] = rng_
    IDX = np.full((H, W), -1, dtype=np.int64); IDX[gj, gi] = np.arange(len(P))
    # 영역 그래프 (4-이웃, 작은 깊이 차)
    e = []
    for dy, dx in ((0, 1), (1, 0)):
        a = IDX[:H - dy, :W - dx]; b = IDX[dy:, dx:]
        ok = (a >= 0) & (b >= 0)
        ok &= np.abs(IMG[:H - dy, :W - dx] - IMG[dy:, dx:]) < jump
        e.append(np.c_[a[ok], b[ok]])
    e = np.vstack(e)
    G = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(P), len(P)))
    nreg, reg = connected_components(G, directed=False)
    REG = np.full((H, W), -1); REG[gj, gi] = reg
    sizes = np.bincount(reg)
    out = {}
    m0, _ = metrics(P, S, bT, bsc, names)
    keys = ("product_all", "product_val", "rim_all", "rim_val", "product_val_unfiltered", "rim_val_unfiltered")
    pick = lambda m: {k: dict(rmse=m[k].get("rmse_p2pl"), ratio=m[k]["ratio"]) for k in keys}
    out["baseline_R12_fixed_pose"] = pick(m0)
    big = np.nonzero(sizes >= 500)[0]
    for sm in sig_mm_list:
        sp = sm / PITCH_MM[0]  # mm → px
        new = rng_.copy()
        for r_ in big:
            ys, xs = np.nonzero(REG == r_)
            y0, y1 = max(ys.min() - 1, 0), min(ys.max() + 2, H)
            x0, x1 = max(xs.min() - 1, 0), min(xs.max() + 2, W)
            msk = REG[y0:y1, x0:x1] == r_
            sub = IMG[y0:y1, x0:x1]
            sm_img = masked_gauss(sub, msk, sp)
            ids = IDX[y0:y1, x0:x1][msk]
            new[ids] = sm_img[msk]
        P2 = dirs * new[:, None]
        m1, _ = metrics(P2, S, bT, bsc, names)
        out[f"sigma_{sm}mm"] = pick(m1)
        out[f"sigma_{sm}mm"]["mean_abs_shift_mm_products"] = float(np.mean(np.abs(new - rng_)[S["label"] >= 1]))
        out[f"sigma_{sm}mm"]["sigma_px"] = float(sp)
        out[f"sigma_{sm}mm"]["fraction_product_points_smoothed"] = float(np.isin(reg[S["label"] >= 1], big).mean())
        print("smooth", sm, out[f"sigma_{sm}mm"]["product_val"], out[f"sigma_{sm}mm"]["rim_val"])
    out["n_regions"] = int(nreg); out["n_regions_ge500"] = int(len(big)); out["jump_mm"] = jump
    out["note"] = ("빠른 점검: R12 자세 고정·재정합 없음, expt.record 미사용. 평활은 CAD 무관(깊이 불연속 기반 영역). "
                   "RMSE 감소는 센서 잡음 제거와 실제 형상 평활을 구분하지 못함 → 증거 아님, 가설 점검용.")
    return out


# ----------------------------------------------------------------------------- 문헌 (WebSearch/WebFetch, 2026-10-27 조회)
LITERATURE = [
    dict(topic="Zivid 2+ M60/MR60 사양 (작업거리 ~500 mm 에 해당하는 유일한 Zivid 2+ 모델)",
         findings=["초점거리 600 mm, 최적 작업거리 350–900 mm, 권장 300–1100 mm, FOV 570x460 mm @600 (FAQ: 579x469)",
                   "spatial resolution 0.24 mm @600 mm (5 MP 2448x2048 센서)",
                   "point precision 80 µm (compare 페이지) / 71 µm (KB FAQ) @600 mm, 1σ 시간적(capture-to-capture) 변동",
                   "dimension trueness > 99.8 % (오차 < 0.2 %), FAQ: 0.16 % @600 mm",
                   "local planarity precision ≈100 µm 은 데이터시트 PDF 의 검색엔진 추출값(미검증, PDF 본문 미판독)",
                   "참고: Zivid 2 M70 point precision 55 µm(스펙 페이지)/85 µm(FAQ), local planarity 75 µm, global planarity trueness < 160 µm, spatial res 0.39 mm @700"],
         urls=["https://www.zivid.com/en/compare-and-select-3d", "https://support.zivid.com/en/latest/camera/support/faq.html",
               "https://www.zivid.com/zivid-2-plus-m60", "https://www.zivid.com/zivid-2-specs",
               "https://www.zivid.com/hubfs/User%20guides%20and%20datasheets/Zivid%202+%20M60%20Datasheet.pdf"]),
    dict(topic="지표 정의 (Zivid specs terminology)",
         findings=["point precision: 연속 촬영 간 단일 점의 1σ 유클리드 변동 (단일 촬영으로 측정 불가)",
                   "local planarity precision: 작은 patch(예 50x50 px)의 평면 잔차 1σ 를 FOV 평균",
                   "global planarity trueness: FOV 전체 평면 기준 평균 편차; dimension trueness: 5–50 cm 기준길이 오차의 70-percentile",
                   "사양 측정 시 필터 설정은 명시되지 않음"],
         urls=["https://support.zivid.com/camera/reference-articles/specs_terminology.html"]),
    dict(topic="모델별 기본 설정 (Default Settings 표)",
         findings=["Zivid 2+ M60: Stripe engine, 3D sampling blueSubsample2x2, Gaussian 켜짐 σ=0.75, noise removal threshold 2, outlier 5, reflection Global, cluster removal 켜짐, noise repair 켜짐, hole repair 켜짐(0.1/strictness 4), noise suppression 꺼짐, contrast distortion 꺼짐",
                   "Zivid 2+ MR60: Omni engine, by2x2, Gaussian 꺼짐, noise suppression 켜짐, repair 켜짐, hole repair 0.4/1",
                   "Zivid 2 M70: Phase engine, sampling all, Gaussian σ=1.0, contrast distortion correction 켜짐(0.3)",
                   "→ 본 PCD 의 0.20 mm 간격(전체 해상도)은 M60/MR60 기본값(2x2 subsample, 간격 ~0.4 mm)과 다름: 비기본 설정 또는 upsample 사용"],
         urls=["https://support.zivid.com/reference-articles/default-settings.html",
               "https://support.zivid.com/reference-articles/settings/processing-settings/resampling.html"]),
    dict(topic="Zivid 필터가 디테일에 미치는 영향",
         findings=["Gaussian smoothing: σ 클수록 강한 평활, 에지도 평활(2.9.0 에서 에지 보존 개선). σ 단위/범위는 문서에 명시 없음",
                   "Noise filter Removal(SNR): 1=커버리지 우선, 2–6 일반, 7+ 검사용; 어두운 부품은 2–3 권장",
                   "Noise Suppression: 잡음·이상점 감소, 상호반사 ripple 감소; 미세 디테일이 필요하면 끄라고 명시(평활 효과)",
                   "Noise Repair / Hole Repair: 결측 영역을 주변 유효점 보간으로 채움 (HoleSize, Strictness)",
                   "Contrast distortion: 렌즈 blur 로 고대비/텍스처 경사 영역에서 점이 이동 → correction(점 이동)/removal; 강도 과다 시 과보정",
                   "Cluster removal(MinArea mm²), Reflection filter(Local/Global), Resampling upsample2x2 는 에지에서 artifact 가능",
                   "Ripple: Phase engine 이 취약, Stripe/Omni 는 자연 억제; 대책으로 Noise Suppression 또는 Gaussian σ 상향(예 2)"],
         urls=["https://support.zivid.com/reference-articles/settings/processing-settings/gaussian-smoothing.html",
               "https://support.zivid.com/reference-articles/settings/processing-settings/noise-filter.html",
               "https://support.zivid.com/reference-articles/settings/processing-settings/contrast-distortion-filter.html",
               "https://downloads.zivid.com/sdk/releases/2.12.0+6afd4961-1/doc/cpp/Settings_8h.html",
               "https://downloads.zivid.com/sdk/releases/2.11.1+de9b5dae-1/doc/cpp/classZivid_1_1Settings_1_1Processing.html",
               "https://support.zivid.com/camera/support/dealing-with-ripples.html"]),
    dict(topic="어두운/광택/반투명 플라스틱과 HDR·노출 권장",
         findings=["어두운·광택 표면은 신호가 가장 약함 → 높은 노출 필요, HDR 에 저조도 전용 acquisition 추가, 프로젝터 밝기 최대·gain 최소, aperture 로 SNR 조절",
                   "SNR 향상: 더 가까이, 주변광 감소, 표면을 카메라 쪽으로, acquisition clone(2개>1개, 3개 더 개선) — 'cloned acquisitions 는 잡음을 평균'",
                   "FAQ: 어두운/무광 표면은 Specular 계열 preset + 긴 노출 + HDR; 반투명은 Omni engine + Consumer Goods preset, 초점거리 부근",
                   "주변광 flicker ripple: 노출을 10000 µs(50 Hz)/8333 µs(60 Hz) 배수로",
                   "정확도: Infield verification/correction, warm-up, Thermal Stabilization 권장"],
         urls=["https://support.zivid.com/academy/camera/capturing-high-quality-point-clouds/getting-the-right-exposure-for-good-point-clouds.html",
               "https://support.zivid.com/en/latest/camera/support/faq.html",
               "https://support.zivid.com/reference-articles/settings/vision-engine/omni-engine.html",
               "https://support.zivid.com/academy/applications/bin-picking/prepare-for-production.html"]),
    dict(topic="구조광 위상천이의 잡음 이론과 반투명 재질 subsurface scattering 편향",
         findings=["위상 잡음 σφ ≈ sqrt(2/N)·σI/B (N-step, B=변조 진폭): 반사율↓ → B↓ → 깊이 잡음↑ (표준 이론; Zuo et al. 2018 review 계열, 원문 미확인)",
                   "subsurface scattering: 변조(SNR) 저하 + 위상 offset → 표면 아래로의 깊이 편향 (Holroyd & Lawrence CVPR 2011 해석 모델)",
                   "법선 방향 이동으로 편향 보상 가능 (Lutzke, Kühmstedt, Notni, Opt. Eng. 50(6) 2011)",
                   "반투명 수지 평판: 기존 FPP 평면적합 RMSE 225.4 µm → direct-global 분리로 110.1 µm (IMEKO 2025)",
                   "반투명 nylon/PP 구 직경 오차 25/44 µm (IEEE Sensors J. 2024, Ding & Sun)",
                   "단일 촬영 PSD 로는 '변조 저하로 인한 무작위 잡음'과 '편향(정적)'을 구분할 수 없음"],
         urls=["https://meekohi.com/Holroyd11",
               "https://proceedings.spiedigitallibrary.org/journals/optical-engineering/volume-50/issue-06/063601/Measuring-error-compensation-on-three-dimensional-scans-of-translucent-objects/10.1117/1.3582858.full",
               "https://acta.imeko.info/index.php/proceedings/9559-improvement-of-3d-shape-measurement-of-translucent-objects-by-applying-direct-global-light-separation",
               "https://research.buaa.edu.cn/en/publications/3-d-shape-measurement-of-translucent-objects-based-on-fringe-proj/",
               "https://pmc.ncbi.nlm.nih.gov/articles/PMC11946306/"]),
    dict(topic="스캔 스프레이(무광 코팅)",
         findings=["AESUB Yellow ≈1 µm, Orange 2–6 µm(판매처)/10–20 µm(리뷰), Blue 8–15 µm, Transparent 15–20 µm — 두께 차감 필요",
                   "반투명 재질에서 표면 코팅은 내부 산란을 차단 (PMC8512858 등)"],
         urls=["https://www.aniwaa.com/review/3d-scanners/reviewing-aesub-3d-scanning-spray/",
               "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8512858/"]),
    dict(topic="플라스틱 부품 구조광–CAD/기준 비교에서 달성 가능한 수준",
         findings=["POM 기어(GOM ATOS Core 5M, 측면 분해능 80 µm, CT 기준): 이끝/플랭크 확장불확도 < 50 µm, 이뿌리 > 100 µm (k=2); 반투명 억제 위해 안료 배합",
                   "구조광 반복 측정: 계통오차가 스캐너별 같은 부호로 일관, 전체 불확도 ≈0.05 mm (Polo et al., gauge block)",
                   "Zivid 자체 사양 기준 단일 촬영 1σ point precision 71–80 µm(@600)이 목표 0.1 mm 와 같은 자릿수 → 평균화 없이 0.1 mm 미만은 여유가 작음(추론)"],
         urls=["https://jsss.copernicus.org/articles/9/51/2020/", "https://arxiv.org/pdf/1910.13199"]),
    dict(topic="센서 잡음 vs 표면 텍스처 분리 방법",
         findings=["Subtraction/averaging method (Giusca, Leach et al. 2012; ISO 25178-600 용어): 같은 위치 연속 2회 측정 차이로 잡음 추정 (σ = Sq(z1−z2)/√2, 통계적 귀결), N회 평균은 무작위 성분만 1/√N 감소",
                   "VDI/VDE 2634-2: 면 측정 광학 3D 시스템의 probing error, flatness measurement error 인수/재검증 시험",
                   "부품을 이동/회전한 반복 촬영: 카메라/패턴 좌표계에 고정된 오차와 부품에 고정된 오차(실형상)를 분리 (일반 측정 원리)",
                   "사출 금형 EDM 텍스처 VDI 3400 Ref 12–45: Ra 0.4–18 µm → 0.1 mm RMS·mm 파장 굴곡을 텍스처만으로 설명하기 어려움(형상오차/센서 기원 필요)"],
         urls=["https://eprintspublications.npl.co.uk/5359/", "https://eprints.nottingham.ac.uk/44022",
               "https://vdi.de/en/home/vdi-standards/details/vdivde-2634-blatt-2-optical-3-d-measuring-systems-optical-systems-based-on-area-scanning",
               "https://hlhrapid.com/knowledge/injection-moulding-vdi-surface-finish/"]),
    dict(topic="Zivid 잡음 모델 연구 및 데이터 형식",
         findings=["Zivid 2 축방향 잡음은 거리·입사각에 비선형 증가(50° 이상에서 두드러짐), 주변광과 무관 (Sensors 2025, 25(3) 950)",
                   "ZDF/조직화 점군은 픽셀당 XYZ, RGB, SNR 제공; Studio PCD 기본 export 는 비조직화 → SNR 정보 손실",
                   "Omni v2(SDK 2.12): 투명 물체 floating cluster 90 % 감소"],
         urls=["https://pmc.ncbi.nlm.nih.gov/articles/PMC11819956/",
               "https://support.zivid.com/reference-articles/point-cloud-structure-and-output-formats.html",
               "https://blog.zivid.com/zivid-sdk-2.12-state-of-the-art-point-clouds-for-transparency"]),
]


def write_summary(num):
    g, par, hp, wp, wz, mt, q, near = (num["grid"], num["parity_upsampling_test"], num["highpass_sigma3mm"], num["window_psd"],
                                       num["window_psd_pcd_z_only"], num["synthetic_match"], num["quick_check_ray_smoothing"],
                                       num["jig_vs_distance_to_product"])
    scale_z2 = (num["z_median_mm"] / 600.0) ** 2
    spec = dict(point_precision_um_at600=[71, 80], scaled_to_zmed_um_assuming_z2=[71 * scale_z2, 80 * scale_z2],
                note="z² 스케일은 삼각측량 일반 관계 가정(가설)")
    checks = dict(
        camera_grid=dict(pitch_rad=g["pitch_rad_median"], focal_px_equiv=g["focal_px_equiv"], spacing_mm_at_z=g["spacing_mm_at_z"],
                         offgrid_perp_px_p99=g["offgrid_perp_px_p50_p95_p99"][2], image_HxW=g["image_HxW"], fill_ratio=g["fill_ratio"],
                         candidate_ratio_measured={k: round(v["ratio_to_measured"], 3) for k, v in num["camera_candidates"].items()},
                         interpretation="5MP Zivid 2+ 계열 전체해상도 픽셀피치와 일치(비 0.98–1.01), 2x2 subsample(비≈2)·Zivid 2 M70(1.38) 아님. 작업거리 490–527 mm 를 권장범위에 포함하는 Zivid 2+ 는 M60/MR60 뿐 → M60/MR60 추정(모델 정보 미저장, 추론)"),
        upsampling_parity={k: dict(u=round(v["parity_ratio_u"], 3), v=round(v["parity_ratio_v"], 3)) for k, v in par.items()},
        pixel_scale_white_equiv_noise_um={k: round(v["white_equiv_pixel_noise_mm"] * 1e3, 2) for k, v in par.items()},
        highpass_sigma3mm_interior={k: dict(rms_um=round(v["rms"] * 1e3, 1), robust_std_um=round(v["robust_std"] * 1e3, 1)) for k, v in hp.items()},
        window_6p6mm_detrended_rms_median_um=dict({k: round(v["window_rms_median"] * 1e3, 1) for k, v in wp.items() if "window_rms_median" in v},
                                                  **{k + "_pcd_z_only": round(v["window_rms_median"] * 1e3, 1) for k, v in wz.items()}),
        band_rms_median_window_pcd_z_only_um={k: {b: round(x * 1e3, 2) for b, x in v["band_rms_mm_median_window"].items()} for k, v in wz.items()},
        sigma_eff_psd_slope_mm=dict(pcd_z_only={k: round(v["sigma_eff_fit_mm"], 3) for k, v in wz.items()},
                                    cad_residual={k: round(v["sigma_eff_fit_mm"], 3) for k, v in wp.items() if "sigma_eff_fit_mm" in v},
                                    synthetic_validation=[(r["sigma_mm"], r["sigma_eff_fit_mm"]) for r in num["synthetic_SYNTHETIC_ONLY"]]),
        synthetic_model_match=mt,
        anisotropy={k: dict(freq_major_deg=round(v["anisotropy"]["freq_major_axis_deg_from_u"], 1), ratio=round(v["anisotropy"]["ratio"], 2),
                            body_long_axis_deg=round(v["body_long_axis_deg_from_u"], 1)) for k, v in wp.items() if "anisotropy" in v},
        jig_vs_distance_to_product=near,
        quick_check_ray_smoothing=q,
        spec_comparison=spec,
    )
    summary = dict(
        key="research", series="v2", created="2026-10-27",
        scope="H4 센서/재질 한계: 문헌 조사 + 단일 촬영 PCD 정량 정합성 점검 (원본 데이터 읽기 전용, expt.record 미사용)",
        script="src/diag_research.py", outputs=["summary.json", "numbers.json", "README.md", "fig1_highpass_residual_map.png",
                                                 "fig2_psd_real_vs_synthetic.png", "fig3_psd2d_anisotropy.png", "fig4_synthetic_signature.png"],
        literature=LITERATURE,
        data_checks=checks,
        answer_heavy_smoothing=dict(
            verdict="부분적으로 일치(정량적으로 모순 없음) — 단, 단일 촬영으로는 증명 불가",
            reasoning=[
                f"지그 픽셀 스케일 잡음 {par['JIG']['white_equiv_pixel_noise_mm']*1e3:.2f} µm, 6.6 mm 창 RMS {wz['JIG']['window_rms_median']*1e3:.1f} µm 는 Zivid point precision(71–80 µm@600) 보다 1–2 자릿수 작음 → 공간 평활 없이는 설명 곤란",
                f"PSD 기울기로 본 유효 Gaussian σ: 지그 {wz['JIG']['sigma_eff_fit_mm']:.2f}, TEMPLE_L {wz['TEMPLE_L']['sigma_eff_fit_mm']:.2f}, TEMPLE_R {wz['TEMPLE_R']['sigma_eff_fit_mm']:.2f} mm (≈2 px) — 2차곡면 거칠기 비 서명도 σs≈1.7–2.1 px 로 지그·제품 동일",
                f"동일 스펙트럼 모양에 진폭만 제품/지그 ≈8–17 배 (대역 RMS) → '같은 처리 파이프라인 + 제품 측 SNR 저하' 가설과 일치",
                f"합성 모델(백색잡음*Gaussian) 역산: 평활 전 등가 픽셀 잡음 지그 {mt['JIG']['implied_raw_pixel_noise_mm']*1e3:.0f}–{mt['JIG']['implied_raw_pixel_noise_from_d2_mm']*1e3:.0f} µm (사양 z² 환산 {spec['scaled_to_zmed_um_assuming_z2'][0]:.0f}–{spec['scaled_to_zmed_um_assuming_z2'][1]:.0f} µm 와 같은 자릿수), 템플 {mt['TEMPLE_R@cad_smooth']['implied_raw_pixel_noise_mm']*1e3:.0f}–{mt['TEMPLE_L@cad_smooth']['implied_raw_pixel_noise_from_d2_mm']*1e3:.0f} µm",
                f"같은 모델이 예측하는 평활 후 제품 잡음장 std {mt['TEMPLE_R@cad_smooth']['implied_filtered_field_std_mm']*1e3:.0f}–{mt['TEMPLE_L@cad_smooth']['implied_filtered_field_std_mm']*1e3:.0f} µm 는 실측 6.6 mm 창 RMS(53–92 µm)의 약 50–70 % → 나머지(특히 λ 2–6.7 mm, 에지/리브 주변)는 실형상 오차·계통 센서오차·CAD 불일치 몫으로 남음",
                "Zivid 문서상 M60 기본 Gaussian σ=0.75(단위 미기재)보다 유효 σ 가 큼 → 추가 필터(noise suppression/repair), 광학 blur·디모자이크, 혹은 비기본 설정 가능성(촬영 설정 파일 필요)",
            ]),
        preprocessing_implication=[
            f"추가 공간 평활(광선 방향, CAD 무관) 빠른 점검: product val RMSE {q['baseline_R12_fixed_pose']['product_val']['rmse']:.4f} → σ0.4 mm {q['sigma_0.4mm']['product_val']['rmse']:.4f}, σ1.6 mm {q['sigma_1.6mm']['product_val']['rmse']:.4f}; rim val {q['baseline_R12_fixed_pose']['rim_val']['rmse']:.4f} → {q['sigma_0.4mm']['rim_val']['rmse']:.4f}/{q['sigma_1.6mm']['rim_val']['rmse']:.4f} → 평활 전처리는 효과 없음/악화",
            "점들이 픽셀 광선 위에 정확히 놓임(이탈 p99 0.003 px) → 조직화 영상으로 복원 가능; 전처리는 광선 방향(깊이)만 수정하는 것이 물리적으로 타당",
            "유의미한 전처리 개선은 PCD 단독으로는 기대 어려움: SNR 맵(ZDF)·반복 촬영 평균·노출/HDR 최적화 등 데이터 측 조치가 필요",
        ],
        proven=[
            "PCD 는 규칙적 픽셀 광선 격자(피치 4.015e-4 rad, 이탈 p99 0.003 px)의 비조직화 export 이며 ROI 747x1032 px, 충전율 91.6 %",
            "2x2 보간 업샘플링 흔적 없음(짝/홀 2차차분 비 0.96–1.00)",
            "지그 대비 제품의 mm 스케일 잔차 진폭이 8–17 배 크고, 스펙트럼 모양(유효 σ≈0.4 mm)은 유사",
            "지그 잔차/잡음은 제품 경계 2 mm 이내에서 증가(고역 robust std 10 → 36–65 µm)",
            "추가 공간 평활은 고정 평가 정의에서 RMSE 를 낮추지 못함(R12 자세 고정 기준)",
        ],
        hypotheses=[
            "카메라 = Zivid 2+ M60 또는 MR60, Sampling=all(또는 동등) — 격자 피치·작업거리로부터의 추론",
            "제품 mm 스케일 굴곡의 주성분 = 어두운/반투명 플라스틱의 낮은 SNR 로 인한 센서 잡음이 Zivid 처리로 ~0.4 mm 상관을 갖게 된 것",
            "대안 가설(배제 못함): 사출 형상오차(sink/휨), 형상 의존 subsurface 편향, 제품–지그 상호반사, CAD 불일치",
            "사양 point precision 의 z² 스케일 환산",
        ],
        questions_for_user=["카메라 모델/시리얼, SDK 버전, 촬영 settings .yml (engine, sampling, 필터) 과 원본 .zdf 제공 가능 여부",
                            "제품 재질·색·광택·반투명 여부 및 지그 재질/표면(가공/코팅)",
                            "반복 촬영(동일 자세 N회, 부품 이동 촬영) 가능 여부"],
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float))
    return summary


# ----------------------------------------------------------------------------- main
def main():
    P = load_pcd()
    S = load_sets()
    lab, valid = S["label"], S["valid"]
    gi, gj, H, W, gstats = build_grid(P)
    pitch = gstats["pitch_rad_median"]
    zmed = float(np.median(P[:, 2]))
    pitch_mm = pitch * zmed
    PITCH_MM[0] = pitch_mm
    print("grid", json.dumps(gstats)[:600])

    # 잔차: 제품 = R12, 지그 = 지그 CAD
    R = np.load(EXP / "residuals.npz")
    res = np.full(len(P), np.nan)
    res[R["idx"]] = R["p2pl"]
    jig_idx = np.nonzero((lab == 0) & valid)[0]
    jsc = CadScene(groups=("jig",))
    rj = jsc.closest(transform(S["T_jig"], P[jig_idx]))
    jres = rj["p2pl"]
    ok = rj["dist"] <= 0.5  # 지그 CAD 에서 0.5 mm 이내 (지그 위 이물/미분류 제외)
    res[jig_idx[ok]] = jres[ok]

    LABI = np.full((H, W), -9, dtype=np.int16)
    LABI[gj, gi] = lab
    RES = np.full((H, W), np.nan)
    RES[gj, gi] = res
    Z = np.full((H, W), np.nan)
    Z[gj, gi] = P[:, 2]

    # A2 업샘플링 흔적: 짝/홀 열·행 2차차분 (지역 강건 std)
    parity = {}
    for L in range(6):
        m = (LABI == L) & np.isfinite(RES)
        F = np.where(m, RES, np.nan)
        d2u = F[:, :-2] - 2 * F[:, 1:-1] + F[:, 2:]
        d2v = F[:-2, :] - 2 * F[1:-1, :] + F[2:, :]
        cu = np.arange(1, W - 1) % 2
        cv = np.arange(1, H - 1) % 2
        eu, ou = rstd(d2u[:, cu == 0]), rstd(d2u[:, cu == 1])
        ev, ov = rstd(d2v[cv == 0, :]), rstd(d2v[cv == 1, :])
        parity[NAMES[L]] = dict(d2u_rstd_even=eu, d2u_rstd_odd=ou, d2v_rstd_even=ev, d2v_rstd_odd=ov,
                                parity_ratio_u=min(eu, ou) / max(eu, ou), parity_ratio_v=min(ev, ov) / max(ev, ov),
                                white_equiv_pixel_noise_mm=float(np.sqrt((eu ** 2 + ou ** 2 + ev ** 2 + ov ** 2) / 4) / np.sqrt(6)))

    # A3 고역 성분 (σ=3 mm Gaussian 의 잔여, 라벨별 마스크 정규화 합성곱)
    sig_px = 3.0 / pitch_mm
    HP = np.full((H, W), np.nan)
    hp_stats = {}
    for L in range(6):
        m = (LABI == L) & np.isfinite(RES)
        if m.sum() < 1000:
            continue
        lo = masked_gauss(RES, m, sig_px)
        hp = RES - lo
        # 경계 효과 제외: 마스크 내부(경계로부터 1 mm 이상)만
        inner = ndimage.binary_erosion(m, iterations=int(round(1.0 / pitch_mm)))
        HP[m] = hp[m]
        a = hp[inner]
        hp_stats[NAMES[L]] = dict(n=int(inner.sum()), rms=float(np.sqrt(np.nanmean(a ** 2))), robust_std=rstd(a),
                                  p95_abs=float(np.nanpercentile(np.abs(a), 95)))

    # A3b 지그 잔차 vs 제품까지 거리 (상호반사/에지 혼합 흔적)
    prod_mask = (LABI >= 1)
    dist_px = ndimage.distance_transform_edt(~prod_mask)
    dmm = dist_px * pitch_mm
    jm = (LABI == 0) & np.isfinite(RES)
    # 지그 국소 노이즈: 2차차분 강건 std (5x5 이웃 중앙값 대신 전역 bin 별 강건 std)
    d2 = np.full((H, W), np.nan)
    F0 = np.where(jm, RES, np.nan)
    d2[:, 1:-1] = F0[:, :-2] - 2 * F0[:, 1:-1] + F0[:, 2:]
    near = []
    for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 1e9)):
        m = jm & (dmm >= lo) & (dmm < hi)
        if m.sum() < 200:
            continue
        near.append(dict(lo_mm=lo, hi_mm=hi if hi < 1e8 else None, n=int(m.sum()),
                         mean_res_mm=float(np.nanmean(RES[m])), median_res_mm=float(np.nanmedian(RES[m])),
                         hp_rstd_mm=rstd(HP[m]), hp_mean_mm=float(np.nanmean(HP[m])),
                         d2_white_equiv_mm=rstd(d2[m]) / np.sqrt(6)))

    # A4 창 PSD
    psd = {}
    psd2s = {}
    for L in range(6):
        m = (LABI == L) & np.isfinite(RES)
        PERWIN.clear()
        p2, nw, nrej, rms = window_psd(RES, m)
        bmed = perwin_median()
        if nw < 5:
            psd[NAMES[L]] = dict(n_windows=nw, n_rejected=nrej)
            continue
        fc, pr = radial(p2, pitch_mm)
        # body 장축 방향 (uv footprint PCA)
        pts = np.c_[gi[(lab == L)], gj[(lab == L)]].astype(float)
        pts -= pts.mean(0)
        ev, evec = np.linalg.eigh(pts.T @ pts)
        body_ang = float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180)
        psd2s[NAMES[L]] = p2
        psd[NAMES[L]] = dict(n_windows=nw, n_rejected=nrej, window_mm=WIN * pitch_mm,
                             window_rms_median=float(np.median(rms)), f_cpm=fc.tolist(), psd_radial=pr.tolist(),
                             sigma_eff_fit_mm=fit_sigma_eff(fc, pr), band_rms_mm_meanpsd=band_rms(p2, pitch_mm),
                             band_rms_mm_median_window=bmed,
                             anisotropy=anisotropy(p2, pitch_mm), body_long_axis_deg_from_u=body_ang,
                             body_elongation=float(np.sqrt(ev[1] / max(ev[0], 1e-9))))
    # PCD 단독(지그와 동일 조건) : z 를 2차곡면 detrend 한 창 PSD (CAD 무관)
    psd_z = {}
    for L in (0, 2, 3):
        m = (LABI == L) & np.isfinite(Z) & np.isfinite(RES)
        PERWIN.clear()
        p2, nw, nrej, rms = window_psd(Z, m)
        bmed = perwin_median()
        if nw >= 5:
            fc, pr = radial(p2, pitch_mm)
            psd_z[NAMES[L]] = dict(n_windows=nw, window_rms_median=float(np.median(rms)), sigma_eff_fit_mm=fit_sigma_eff(fc, pr),
                                   band_rms_mm_meanpsd=band_rms(p2, pitch_mm), band_rms_mm_median_window=bmed,
                                   f_cpm=fc.tolist(), psd_radial=pr.tolist())

    # B 합성
    syn = synthetic_study(pitch_mm)

    # 실측 서명 (residual_structure_R12.json 의 2차곡면 거칠기) vs 합성
    rs = json.loads((RESULTS / "f005_v2" / "residual_structure_R12.json").read_text())["quadric_roughness"]
    real_sig = {
        "JIG": [rs["jig"][f"pcd_r{r}"]["median"] for r in (0.6, 1.5, 3.0)],
        "TEMPLE_L@cad_smooth": [rs["TEMPLE_L"][f"pcd_r{r}_at_cad_smooth"]["median"] for r in (0.6, 1.5, 3.0)],
        "TEMPLE_R@cad_smooth": [rs["TEMPLE_R"][f"pcd_r{r}_at_cad_smooth"]["median"] for r in (0.6, 1.5, 3.0)],
    }
    sig_s = np.array([r["sigma_px"] for r in syn])
    rat = np.array([r["ratio_r15_r06"] for r in syn])
    q06 = np.array([r["quad_median"]["r0.6"] for r in syn])
    fstd = np.array([r["field_std"] for r in syn])
    d2s = np.array([r["d2_rstd"] for r in syn])
    match = {}
    for k, (a, b, c) in real_sig.items():
        r_obs = b / a
        # 비율은 σ_s 에 대해 단조 증가 → 선형 보간 역함수
        o = np.argsort(rat)
        s_fit = float(np.interp(r_obs, rat[o], sig_s[o]))
        q_at = float(np.interp(s_fit, sig_s, q06))
        f_at = float(np.interp(s_fit, sig_s, fstd))
        sraw = a / q_at
        d2_at = float(np.interp(s_fit, sig_s, d2s))
        pk = k.split("@")[0]
        d2_obs = parity[pk]["white_equiv_pixel_noise_mm"] * np.sqrt(6)
        match[k] = dict(obs_quad_median_mm=[a, b, c], obs_ratio_r15_r06=r_obs, obs_ratio_r3_r15=c / b,
                        fitted_sigma_s_px=s_fit, fitted_sigma_s_mm=s_fit * pitch_mm,
                        implied_raw_pixel_noise_mm=float(sraw), implied_filtered_field_std_mm=float(sraw * f_at),
                        implied_raw_pixel_noise_from_d2_mm=float(d2_obs / d2_at),
                        note="SYNTHETIC 모델(백색잡음*Gaussian) 기준 역산 — 가설적 해석")

    quick = ray_smoothing_check(P, gi, gj, H, W, S)
    summary_num = dict(quick_check_ray_smoothing=quick, grid=gstats, camera_candidates=camera_candidates(pitch), z_median_mm=zmed, pitch_mm_at_zmed=pitch_mm,
                       parity_upsampling_test=parity, highpass_sigma3mm=hp_stats, jig_vs_distance_to_product=near, window_psd=psd, window_psd_pcd_z_only=psd_z,
                       synthetic_SYNTHETIC_ONLY=syn, synthetic_match=match)
    (OUT / "numbers.json").write_text(json.dumps(summary_num, indent=1, ensure_ascii=False, default=float))
    write_summary(json.loads(json.dumps(summary_num, default=float)))

    # ---------------- 그림
    # F1 고역 잔차 영상
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    lim = 0.15
    im = ax[0].imshow(HP, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="upper", interpolation="nearest")
    ax[0].set_title("High-pass residual (resid - G_3mm), jig+products [mm]\n(real data, organized pixel grid)")
    plt.colorbar(im, ax=ax[0], fraction=0.03)
    # 확대: TEMPLE_L 일부와 인접 지그
    ys, xs = np.nonzero(LABI == 2)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    sl = (slice(max(cy - 120, 0), cy + 120), slice(max(cx - 200, 0), cx + 200))
    im2 = ax[1].imshow(HP[sl], cmap="RdBu_r", vmin=-lim, vmax=lim, origin="upper", interpolation="nearest")
    ax[1].set_title("Zoom near TEMPLE_L centre (240x400 px = %.0fx%.0f mm)" % (240 * pitch_mm, 400 * pitch_mm))
    plt.colorbar(im2, ax=ax[1], fraction=0.03)
    for a in ax:
        a.set_xlabel("pixel u (camera)"); a.set_ylabel("pixel v")
    fig.tight_layout(); fig.savefig(OUT / "fig1_highpass_residual_map.png", dpi=110); plt.close(fig)

    # F2 반경 PSD (실측) + 합성 Gaussian
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for k, d in psd.items():
        if "psd_radial" in d:
            ax[0].semilogy(d["f_cpm"], d["psd_radial"], "o-", label=f"{k} (n={d['n_windows']}, σeff={d['sigma_eff_fit_mm']:.2f} mm)")
    for k, d in psd_z.items():
        ax[0].semilogy(d["f_cpm"], d["psd_radial"], "--", lw=1, color={"JIG": "C0", "TEMPLE_L": "C1", "TEMPLE_R": "C2"}[k],
                       label=f"{k} PCD-z only (σeff={d['sigma_eff_fit_mm']:.2f} mm)")
    ax[0].set_xlabel("spatial frequency [cycles/mm]"); ax[0].set_ylabel("PSD [mm^2 / px^-2]")
    ax[0].set_title("Real data: window PSD of CAD residual (32x32 px, quadric detrended)")
    ax[0].axvline(1 / 1.0, color="k", ls=":", lw=0.8); ax[0].axvline(1 / 2.0, color="k", ls=":", lw=0.8)
    ax[0].text(1.02, ax[0].get_ylim()[0] * 3, "λ=1mm"); ax[0].text(0.52, ax[0].get_ylim()[0] * 3, "λ=2mm")
    ax[0].legend(fontsize=7)
    for r in syn:
        pr = np.array(r["psd_radial"])
        ax[1].semilogy(r["psd_f_cpm"], pr / pr[1], label=f"σs={r['sigma_px']} px (fit {r['sigma_eff_fit_mm']:.2f} mm)")
    for k in ("JIG", "TEMPLE_L", "TEMPLE_R", "COVER_REAR"):
        if k in psd and "psd_radial" in psd[k]:
            pr = np.array(psd[k]["psd_radial"])
            ax[1].semilogy(psd[k]["f_cpm"], pr / pr[1], "k--" if k == "JIG" else "-", lw=2.2, label=f"REAL {k} (norm.)")
    ax[1].set_xlabel("cycles/mm"); ax[1].set_title("SYNTHETIC white noise * Gaussian(σs) vs REAL (normalised shape)")
    ax[1].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "fig2_psd_real_vs_synthetic.png", dpi=110); plt.close(fig)

    # F3 2D PSD
    keys = [k for k in ("JIG", "COVER_REAR", "TEMPLE_L", "TEMPLE_R") if k in psd2s]
    fig, ax = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4))
    for a, k in zip(np.atleast_1d(ax), keys):
        p2 = np.fft.fftshift(psd2s[k])
        ext = np.array([FREQ.min(), FREQ.max(), FREQ.min(), FREQ.max()]) / pitch_mm
        a.imshow(np.log10(p2 + 1e-30), extent=ext, origin="lower", cmap="magma")
        an = psd[k]["anisotropy"]
        a.set_title(f"{k}: 2D PSD (log)\nfreq-major {an['freq_major_axis_deg_from_u']:.0f}°, ratio {an['ratio']:.2f}\nbody long axis {psd[k]['body_long_axis_deg_from_u']:.0f}°", fontsize=9)
        a.set_xlabel("f_u [c/mm]"); a.set_ylabel("f_v [c/mm]")
    fig.tight_layout(); fig.savefig(OUT / "fig3_psd2d_anisotropy.png", dpi=110); plt.close(fig)

    # F4 합성 서명 곡선
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(sig_s, rat, "o-", label="SYNTHETIC r1.5/r0.6")
    ax[0].plot(sig_s, [r["ratio_r3_r15"] for r in syn], "s-", label="SYNTHETIC r3/r1.5")
    for k, d in match.items():
        ax[0].axhline(d["obs_ratio_r15_r06"], ls="--", lw=1, color="C3" if k == "JIG" else "C2")
        ax[0].text(sig_s.max() * 0.55, d["obs_ratio_r15_r06"] * 1.02, f"REAL {k}: {d['obs_ratio_r15_r06']:.1f} → σs≈{d['fitted_sigma_s_px']:.1f}px", fontsize=7)
    ax[0].set_xlabel("Gaussian smoothing σs [px] (pixel = %.3f mm)" % pitch_mm); ax[0].set_ylabel("quadric roughness ratio")
    ax[0].legend(fontsize=8); ax[0].set_title("Scale signature: SYNTHETIC curve vs REAL ratios")
    ax[1].semilogy(sig_s, q06, "o-", label="SYNTHETIC quad r0.6 per unit raw σ")
    ax[1].semilogy(sig_s, fstd, "s-", label="SYNTHETIC field std per unit raw σ")
    ax[1].semilogy(sig_s, [r["d2_rstd"] for r in syn], "^-", label="SYNTHETIC 2nd-diff robust std")
    ax[1].set_xlabel("σs [px]"); ax[1].legend(fontsize=8); ax[1].set_title("Attenuation factors (SYNTHETIC)")
    fig.tight_layout(); fig.savefig(OUT / "fig4_synthetic_signature.png", dpi=110); plt.close(fig)
    print(json.dumps(dict(parity=parity, hp=hp_stats, match=match,
                          psd={k: {kk: vv for kk, vv in d.items() if kk not in ("f_cpm", "psd_radial")} for k, d in psd.items()},
                          psd_z=psd_z,
                          syn=[{k: v for k, v in r.items() if k not in ("psd_radial", "psd_f_cpm")} for r in syn]), indent=1, default=float))


if __name__ == "__main__":
    main()
