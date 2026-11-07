"""F007 진단 (KEY=preprocess): Zivid PCD 전처리 필요성 검토.

원본 데이터(data/**), 기존 결과(results/** 중 f007_diag/preprocess 제외)는 읽기 전용. expt.record() 미사용.
단계 (python diag_preprocess.py <stage ...>, 중간 산출물은 scratchpad 캐시):
  grid      : u=x/z, v=y/z 로 조직화 픽셀 격자 복원(피치 추정, 정수 인덱스, 1점/1픽셀 검증), 깊이 영상
  flying    : 깊이 불연속 기반 혼합/비산 픽셀 검출 vs 기존 센서 유효 마스크(SETS['valid'], SOR+radius)
  render    : CAD 가시 표면을 같은 픽셀 격자에 ray casting (지그=T_jig, body=R12 자세)
  filters   : 실측 깊이 영상에 후보 필터(gauss/bilateral/jbf/median/guided/mls2) x 스케일(0.5..3 mm) 적용
  validate  : (a) 실측 지그(에지 변위·상단 높이 손실·잔차) (b) 합성(SYNTHETIC) 편향/굽힘/텍스처/노이즈
              (c) 실측 제품 >5 mm 파장 신호 변화, 진단(입사각·영상축 이방성)
  register  : 통과 필터에 대해 per-body 강체 ICP(R12 설정, R12 시작) + N10 비강체, 전처리/원본 측정 평가
  report    : summary.json, README.md, 그림
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from common import ROOT, load_pcd, save_json

assert not os.environ.get("SG_PCD_FILTER"), "진단은 원본 PCD 기준: SG_PCD_FILTER 를 설정하지 말 것"
OUT = ROOT / "results/f007_diag/preprocess"
SCR = Path("/private/tmp/claude-501/-Users-woojaejoo-Documents-Hardness-smartglass/"
           "cd5822ce-08cb-4c6d-9372-55ee15a4b438/scratchpad/preprocess")
OUT.mkdir(parents=True, exist_ok=True)
SCR.mkdir(parents=True, exist_ok=True)

SCALES = (0.5, 1.0, 1.5, 2.0, 3.0)          # 필터 지지 반경 r (mm). 가우시안류 σ = r/2
FILTERS = ("gauss", "bilateral", "jbf", "median", "guided", "mls2")
SIG_R_BIL = 0.25    # bilateral range σ (mm, 원 깊이 차)
SIG_R_JBF = 0.15    # joint-bilateral range σ (mm, 사전 평활 guide 깊이 차)
EPS_GUIDED = 0.05 ** 2  # guided filter ε (mm²)
S0 = 0.2067         # 공칭 픽셀 간격 (mm, z≈515)
JUMP_TAN = np.tan(np.radians(80.0))   # 입사각 80° 를 넘는 인접 픽셀 깊이 차 = 불연속
BETWEEN_TOL = 0.3   # mm: 전경/배경 양쪽 모두에서 이만큼 떨어진 픽셀 = 혼합(비산) 픽셀

# 사전 선언 통과 기준 (결과를 보기 전에 고정)
CRIT = dict(
    C1_synth_noiseless_bias_rms_product_mm=0.010, C1_synth_noiseless_bias_rms_rim_mm=0.010,
    C2_synth_bend_extra_bias_rms_mm=0.005,
    C3_jig_resid_rms_increase_mm=0.002, C3_jig_edge_disp_change_mm=0.02, C3_jig_top_height_loss_change_mm=0.02,
    C4_real_lp5_change_ratio=0.10,
)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(obj, path):
    save_json(obj, path)


# ----------------------------------------------------------------------------------------------- grid
def stage_grid():
    P = load_pcd()
    n = len(P)
    u, v = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
    du = np.diff(u)
    p0 = float(np.median(du[(du > 0) & (du < 6e-4)]))
    starts = np.r_[0, np.nonzero(du < -20 * p0)[0] + 1]
    ends = np.r_[starts[1:], n]
    # (1) 행 내부 연속 점: 단위 간격 쌍으로 국소 피치 모델 p(u,v) 적합 후 열 증분 = round(du / p_loc)
    inrow = np.ones(n - 1, bool)
    inrow[starts[1:] - 1] = False
    unit = inrow & (np.abs(du / p0 - 1) < 0.2)
    um, vm = 0.5 * (u[1:] + u[:-1]), 0.5 * (v[1:] + v[:-1])

    def design(a, b, deg=3):
        return np.stack([a ** i * b ** j for i in range(deg + 1) for j in range(deg + 1 - i)], 1)

    cpu, *_ = np.linalg.lstsq(design(um[unit], vm[unit]), du[unit], rcond=None)
    ploc = design(um, vm) @ cpu
    inc = np.round(du / ploc)
    frac_in = (du / ploc - inc)[inrow]
    col_rel = np.zeros(n)
    row = np.zeros(n, int)
    for k, (s, e) in enumerate(zip(starts, ends)):
        row[s:e] = k
        col_rel[s + 1:e] = np.cumsum(inc[s:e - 1])
    # (2) 행간 열 오프셋: 이전 행의 u->col 보간으로 정렬. 행 번호는 v 계단(모두 1 확인)
    vstep = []
    col = col_rel.copy()
    for k in range(1, len(starts)):
        s0, e0, s1, e1 = starts[k - 1], ends[k - 1], starts[k], ends[k]
        cprev = np.interp(u[s1:e1], u[s0:e0], col[s0:e0])
        ok = (u[s1:e1] >= u[s0]) & (u[s1:e1] <= u[e0 - 1])
        off = np.round(np.median(cprev[ok] - col_rel[s1:e1][ok]))
        col[s1:e1] = col_rel[s1:e1] + off
        vstep.append(float(np.median(v[s1:e1]) - np.median(v[s0:e0])))
    col = col.astype(int)
    col -= col.min()
    H, W = int(row.max() + 1), int(col.max() + 1)
    lin = row * W + col
    n_unique = len(np.unique(lin))
    # (3) 검증: 부드러운 사상 (col,row)->(u,v) 다항식 적합 잔차 (픽셀 단위). 1 점/픽셀, 정수성
    cn, rn = (col - W / 2) / (W / 2), (row - H / 2) / (H / 2)
    A = design(cn, rn, 5)
    cu, *_ = np.linalg.lstsq(A, u, rcond=None)
    cv, *_ = np.linalg.lstsq(A, v, rcond=None)
    res_u = (u - A @ cu) / p0
    res_v = (v - A @ cv) / p0
    # 전 픽셀 광선 방향 (빈 픽셀 포함)
    rr, cc = np.mgrid[0:H, 0:W]
    Af = design(((cc - W / 2) / (W / 2)).ravel(), ((rr - H / 2) / (H / 2)).ravel(), 5)
    RU = (Af @ cu).reshape(H, W)
    RV = (Af @ cv).reshape(H, W)
    RU.ravel()[lin] = u
    RV.ravel()[lin] = v
    IDX = np.full(H * W, -1, np.int64)
    IDX[lin] = np.arange(n)
    IDX = IDX.reshape(H, W)
    Z = np.full((H, W), np.nan)
    Z.ravel()[lin] = P[:, 2]
    # 국소 피치 (사상 Jacobian): du/dcol, dv/drow
    dudc = np.gradient(RU, axis=1)
    dvdr = np.gradient(RV, axis=0)
    rep = dict(n_points=n, H=H, W=W, n_pixels=H * W, fill_ratio=n / (H * W), n_rows_detected=len(starts),
               row_v_step_over_pitch=dict(min=float(np.min(vstep) / p0), max=float(np.max(vstep) / p0)),
               pitch_u_median=p0, pitch_mm_at_z515=p0 * 515.0,
               local_pitch_du_dcol_pct=[float(np.percentile(dudc, q)) for q in (0, 50, 100)],
               local_pitch_dv_drow_pct=[float(np.percentile(dvdr, q)) for q in (0, 50, 100)],
               pitch_variation_pct=float(100 * (dudc.max() - dudc.min()) / np.median(dudc)),
               one_point_per_pixel=bool(n_unique == n), n_unique_pixels=int(n_unique),
               in_row_increment_frac_abs_p99=float(np.percentile(np.abs(frac_in), 99)),
               in_row_increment_frac_abs_max=float(np.abs(frac_in).max()),
               max_gap_in_row_px=int(inc[inrow].max()),
               poly5_residual_px=dict(u_rms=float(np.sqrt(np.mean(res_u ** 2))), u_max=float(np.abs(res_u).max()),
                                      v_rms=float(np.sqrt(np.mean(res_v ** 2))), v_max=float(np.abs(res_v).max())),
               z_range=[float(P[:, 2].min()), float(P[:, 2].max())],
               file_order="row-major (row 내 u 증가, 행 순서 v 증가); 무효 픽셀은 제거된 비조직 PCD")
    np.savez_compressed(SCR / "grid.npz", row=row, col=col, IDX=IDX, Z=Z, RU=RU, RV=RV, H=H, W=W)
    jdump(rep, OUT / "grid.json")
    log("grid", json.dumps(rep, ensure_ascii=False)[:600])
    return rep


def load_grid():
    g = np.load(SCR / "grid.npz")
    return {k: g[k] for k in g.files}


def img_xyz(Z, RU, RV):
    return np.stack([Z * RU, Z * RV, Z], -1)


# ----------------------------------------------------------------------------------------------- flying pixels
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def shifted(A, di, dj, fill):
    out = np.full_like(A, fill)
    H, W = A.shape[:2]
    out[max(0, -di):H - max(0, di), max(0, -dj):W - max(0, dj)] = A[max(0, di):H - max(0, -di), max(0, dj):W - max(0, -dj)]
    return out


def flying_mask(Z):
    """깊이 불연속 기반 분류. 반환: dict(jump, mixed, isolated, flagged).
    jump  : 8-이웃 중 |Δz| > s·tan(80°)·|Δpix| (입사각 80° 초과 기울기 = 깊이 불연속) 가 있는 픽셀
    mixed : jump 픽셀 중 깊이가 이웃 전경(min z)·배경(max z) 양쪽에서 모두 > 0.3 mm 떨어짐 (경계 사이에 뜬 혼합 픽셀)
    isolated : 유효 8-이웃 ≤ 2
    """
    valid = np.isfinite(Z)
    s = Z * (S0 / 515.0)
    zmin = np.where(valid, Z, np.inf)
    zmax = np.where(valid, Z, -np.inf)
    nvalid = np.zeros(Z.shape, int)
    jump = np.zeros(Z.shape, bool)
    fg = np.full(Z.shape, np.inf)
    bg = np.full(Z.shape, -np.inf)
    for di, dj in NB8:
        Zn = shifted(Z, di, dj, np.nan)
        ok = np.isfinite(Zn) & valid
        nvalid += ok
        thr = s * JUMP_TAN * np.hypot(di, dj)
        jmp = ok & (np.abs(Zn - Z) > thr)
        jump |= jmp
        fg = np.where(ok, np.minimum(fg, Zn), fg)
        bg = np.where(ok, np.maximum(bg, Zn), bg)
    mixed = jump & (Z - fg > BETWEEN_TOL) & (bg - Z > BETWEEN_TOL)
    isolated = valid & (nvalid <= 2)
    return dict(jump=jump & valid, mixed=mixed & valid, isolated=isolated, flagged=(mixed | isolated) & valid)


def stage_flying():
    from evaluate import TAU, load_sets, residuals
    from expt import EXP_DIR
    from rigid_experiments import BSC, P
    G = load_grid()
    SETS = load_sets()
    F = flying_mask(G["Z"])
    IDX = G["IDX"]
    pm = IDX >= 0
    ids = IDX[pm]
    per_pt = {k: np.zeros(len(P), bool) for k in F}
    for k, M in F.items():
        per_pt[k][ids] = M[pm]
    valid = SETS["valid"]
    lab = SETS["label"]
    Tz = np.load(EXP_DIR / "R12_piecewise_tukey_multistart" / "transforms.npz")
    body_T = {b: Tz[f"T_WC_body{b}"] for b in range(1, 6)}
    R = residuals(P, SETS, body_T, BSC, "unfiltered")  # 제품 라벨 전체 (센서 필터 미적용)
    p2s = np.full(len(P), np.nan)
    p2s[R["idx"]] = R["p2s"]
    rep = dict(def_jump=f"|dz| > s*tan(80deg)*|dpix| (s = z*pitch)", def_mixed=f"jump & fg/bg 양쪽 > {BETWEEN_TOL} mm",
               def_isolated="valid 8-neighbors <= 2", counts={k: int(v.sum()) for k, v in per_pt.items()},
               sensor_valid_removed=int((~valid).sum()))
    fl = per_pt["flagged"]
    rep["confusion_all"] = dict(both_removed=int((fl & ~valid).sum()), only_flying=int((fl & valid).sum()),
                                only_sor=int((~fl & ~valid).sum()), both_kept=int((~fl & valid).sum()))
    groups = {"product": lab >= 1, "jig": lab == 0, "unknown": lab == -1}
    rep["by_label"] = {}
    for gn, gm in groups.items():
        rep["by_label"][gn] = dict(n=int(gm.sum()), sor_removed=int((gm & ~valid).sum()), flying_flagged=int((gm & fl).sum()),
                                   jump_adjacent=int((gm & per_pt["jump"]).sum()),
                                   overlap=int((gm & fl & ~valid).sum()))
    # 제품 라벨 점: 각 마스크가 제거한 점의 CAD 거리 (R12) — 잘 맞는 점(p2s<=τ)을 제거하는가?
    prod = lab >= 1
    def p2s_stats(m):
        x = p2s[m & prod]
        x = x[np.isfinite(x)]
        return dict(n=int(len(x)), frac_p2s_le_tau=float(np.mean(x <= TAU)) if len(x) else None,
                    median_p2s=float(np.median(x)) if len(x) else None)
    rep["product_removed_cad_dist_R12"] = dict(sor_removed=p2s_stats(~valid), flying_flagged=p2s_stats(fl),
                                               sor_only=p2s_stats(~valid & ~fl), flying_only=p2s_stats(fl & valid),
                                               jump_adjacent_kept_by_sor=p2s_stats(per_pt["jump"] & valid),
                                               all_product=p2s_stats(np.ones(len(P), bool)))
    # SOR 제거점이 깊이 불연속 근처(2 px)에 있는가
    near = ndimage.binary_dilation(F["jump"], iterations=2)
    per_near = np.zeros(len(P), bool); per_near[ids] = near[pm]
    rep["sor_removed_near_jump_2px_frac"] = float(per_near[~valid].mean())
    rep["sor_removed_near_hole_2px_frac"] = None
    hole = ndimage.binary_dilation(~pm, iterations=2)
    per_hole = np.zeros(len(P), bool); per_hole[ids] = hole[pm]
    rep["sor_removed_near_hole_2px_frac"] = float(per_hole[~valid].mean())
    rep["flagged_near_hole_2px_frac"] = float(per_hole[fl].mean()) if fl.any() else None
    np.savez_compressed(SCR / "flying.npz", **{k: v for k, v in F.items()}, **{f"pt_{k}": v for k, v in per_pt.items()},
                        p2s_R12=p2s)
    jdump(rep, OUT / "flying_pixels.json")
    log("flying", json.dumps(rep, ensure_ascii=False)[:1500])
    return rep


# ----------------------------------------------------------------------------------------------- render (CAD on pixel grid)
def stage_render():
    """CAD 가시 표면 ray casting: 지그(+마그넷)=T_jig, body b = R12 자세. 같은 픽셀 광선(RU,RV,1)."""
    from cad_io import load_cached
    from expt import EXP_DIR
    from scene import CAD_CACHE, CadScene
    from evaluate import load_sets
    from segment import BODIES
    G = load_grid()
    SETS = load_sets()
    parts = load_cached(CAD_CACHE)
    Tz = np.load(EXP_DIR / "R12_piecewise_tukey_multistart" / "transforms.npz")
    H, W = int(G["H"]), int(G["W"])
    D = np.stack([G["RU"], G["RV"], np.ones((H, W))], -1).reshape(-1, 3)
    Dn = D / np.linalg.norm(D, axis=1, keepdims=True)
    scenes = [(0, CadScene(parts, groups=("jig",)), SETS["T_jig"]), (6, CadScene(parts, groups=("magnet",)), SETS["T_jig"])]
    scenes += [(b, CadScene(parts, groups=("product",), names=ns), Tz[f"T_WC_body{b}"]) for b, (_, ns) in BODIES.items()]
    t = np.full(len(Dn), np.inf)
    lab = np.full(len(Dn), -1)
    Nc = np.zeros((len(Dn), 3))
    XW = np.zeros((len(Dn), 3))
    for code, sc, T in scenes:
        R = T[:3, :3]
        o = np.tile(T[:3, 3], (len(Dn), 1))
        r = sc.raycast(o, Dn @ R.T)
        better = r["hit"] & (r["t"] < t)
        t[better] = r["t"][better]
        lab[better] = code
        Nc[better] = r["n"][better] @ R  # W -> camera
        XW[better] = o[better] + (Dn[better] @ R.T) * r["t"][better, None]
    hit = np.isfinite(t)
    Nc *= -np.sign((Nc * Dn).sum(1))[:, None]  # 카메라를 향하도록
    zc = np.where(hit, t * Dn[:, 2], np.nan)
    cosi = np.abs((Nc * Dn).sum(1))
    np.savez_compressed(SCR / "render.npz", z_cad=zc.reshape(H, W), lab=lab.reshape(H, W), N=Nc.reshape(H, W, 3),
                        cos=cosi.reshape(H, W), XW=XW.reshape(H, W, 3))
    IDX = G["IDX"]
    pm = IDX >= 0
    rep = dict(hit_ratio=float(hit.mean()), counts={str(c): int((lab == c).sum()) for c in range(-1, 7)},
               meas_pixels_cad_miss=int((pm.ravel() & ~hit).sum()))
    # 라벨 일치: 측정 픽셀의 SETS label vs 렌더 라벨
    sl = SETS["label"][IDX[pm]]
    rl = lab.reshape(H, W)[pm]
    rep["label_agreement_product"] = float(np.mean(rl[sl >= 1] == sl[sl >= 1]))
    rep["label_agreement_jig"] = float(np.mean(rl[sl == 0] == 0))
    jdump(rep, OUT / "render.json")
    log("render", rep)
    return rep


def load_render():
    r = np.load(SCR / "render.npz")
    return {k: r[k] for k in r.files}


# ----------------------------------------------------------------------------------------------- filters
def _disk_offsets(r):
    k = int(np.ceil(r / (S0 * 0.95)))
    return k, [(di, dj) for di in range(-k, k + 1) for dj in range(-k, k + 1) if (di * di + dj * dj) * S0 * S0 <= r * r * 1.0001]


def _view(Ap, k, di, dj, H, W):
    return Ap[k + di:k + di + H, k + dj:k + dj + W]


def f_gauss(Z, G, r):
    k, offs = _disk_offsets(r)
    sig = r / 2
    K = np.zeros((2 * k + 1, 2 * k + 1))
    for di, dj in offs:
        K[di + k, dj + k] = np.exp(-(di * di + dj * dj) * S0 * S0 / (2 * sig * sig))
    zr = np.nanmedian(Z)
    num = ndimage.convolve(np.where(G, Z - zr, 0.0), K, mode="constant")
    den = ndimage.convolve(G.astype(float), K, mode="constant")
    return np.where(G, num / np.maximum(den, 1e-12) + zr, Z)


def _bilateral(Z, G, r, guide, sig_r):
    k, offs = _disk_offsets(r)
    sig = r / 2
    H, W = Z.shape
    zr = np.nanmedian(Z)
    Zp = np.pad(np.where(G, Z - zr, 0.0), k)
    Gp = np.pad(G, k)
    gp = np.pad(np.where(G, guide - zr, 0.0), k)
    gc = np.where(G, guide - zr, 0.0)
    num = np.zeros((H, W)); den = np.zeros((H, W))
    for di, dj in offs:
        ws = np.exp(-(di * di + dj * dj) * S0 * S0 / (2 * sig * sig))
        dg = _view(gp, k, di, dj, H, W) - gc
        w = ws * _view(Gp, k, di, dj, H, W) * np.exp(-dg * dg / (2 * sig_r * sig_r))
        num += w * _view(Zp, k, di, dj, H, W)
        den += w
    return np.where(G, num / np.maximum(den, 1e-12) + zr, Z)


def f_bilateral(Z, G, r):
    return _bilateral(Z, G, r, Z, SIG_R_BIL)


def f_jbf(Z, G, r):
    guide = f_gauss(Z, G, max(0.5, r / 2))
    return _bilateral(Z, G, r, guide, SIG_R_JBF)


def f_median(Z, G, r, chunk=24):
    from numpy.lib.stride_tricks import sliding_window_view
    k, offs = _disk_offsets(r)
    H, W = Z.shape
    zr = np.nanmedian(Z)
    Zp = np.pad(np.where(G, Z - zr, np.nan), k, constant_values=np.nan).astype(np.float32)
    foot = np.zeros((2 * k + 1, 2 * k + 1), bool)
    for di, dj in offs:
        foot[di + k, dj + k] = True
    out = np.array(Z, copy=True)
    for r0 in range(0, H, chunk):
        r1 = min(H, r0 + chunk)
        win = sliding_window_view(Zp[r0:r1 + 2 * k], (2 * k + 1, 2 * k + 1))[:, :W]  # (rows, W, kk, kk)
        vals = win[..., foot]
        g = G[r0:r1]
        if g.any():
            med = np.nanmedian(vals[g], axis=-1)
            blk = out[r0:r1]
            blk[g] = med.astype(np.float64) + zr
    return out


def f_guided(Z, G, r):
    k = max(1, int(round(r / S0)))
    zr = np.nanmedian(Z)
    I = np.where(G, Z - zr, 0.0)
    g = G.astype(float)
    box = lambda A: ndimage.uniform_filter(A, 2 * k + 1, mode="constant")
    nb = np.maximum(box(g), 1e-12)
    mI = box(I) / nb
    mII = box(I * I) / nb
    var = np.maximum(mII - mI * mI, 0)
    a = var / (var + EPS_GUIDED)
    b = mI - a * mI
    ma = box(a * g) / nb
    mb = box(b * g) / nb
    return np.where(G, ma * I + mb + zr, Z)


def f_mls2(X, G, r):
    """MLS 투영 (차수 2): 3D 반경 r 이웃(가우시안 h=r/2), 1차: 가중 PCA 법선, 2차: 법선 방향 높이 2차곡면 적합,
    중심점을 법선 방향으로 곡면(0,0) 값만큼 이동. 깊이 불연속(>r)은 3D 거리 컷오프로 자동 제외."""
    k, offs = _disk_offsets(r)
    h = r / 2
    H, W = G.shape
    c0 = np.nanmean(X[G], 0)
    Xr = np.where(G[..., None], X - c0, np.nan).astype(np.float32)
    Xp = np.pad(Xr, ((k, k), (k, k), (0, 0)), constant_values=np.nan)
    Xc = np.nan_to_num(Xr)
    r2 = np.float32(r * r)
    inv2h2 = np.float32(1.0 / (2 * h * h))
    sw = np.zeros((H, W), np.float32)
    s1 = np.zeros((H, W, 3), np.float32)
    s2 = np.zeros((H, W, 6), np.float32)
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    for di, dj in offs:
        Dl = _view(Xp, k, di, dj, H, W) - Xc
        d2 = np.einsum("ijk,ijk->ij", Dl, Dl)
        w = np.where(d2 <= r2, np.exp(-d2 * inv2h2), 0).astype(np.float32)
        Dl = np.nan_to_num(Dl)
        sw += w
        s1 += w[..., None] * Dl
        for q, (a, b) in enumerate(pairs):
            s2[..., q] += w * Dl[..., a] * Dl[..., b]
    sw = np.maximum(sw, 1e-12)
    m = s1 / sw[..., None]
    C = np.zeros((H, W, 3, 3))
    for q, (a, b) in enumerate(pairs):
        C[..., a, b] = C[..., b, a] = s2[..., q] / sw - m[..., a] * m[..., b]
    C[~G] = np.eye(3)
    _, V = np.linalg.eigh(C)
    n = V[..., :, 0]
    n *= -np.sign(np.einsum("ijk,ijk->ij", n, X))[..., None]
    t1, t2 = V[..., :, 2], V[..., :, 1]
    n, t1, t2 = n.astype(np.float32), t1.astype(np.float32), t2.astype(np.float32)
    mon = [(i, j) for d in range(5) for i in range(d + 1) for j in [d - i]]  # i+j<=4
    mid = {ij: q for q, ij in enumerate(mon)}
    M = np.zeros((H, W, len(mon)), np.float32)
    rhs = np.zeros((H, W, 6), np.float32)
    basis = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    inv_r = np.float32(1.0 / r)
    for di, dj in offs:
        Dl = _view(Xp, k, di, dj, H, W) - Xc
        d2 = np.einsum("ijk,ijk->ij", Dl, Dl)
        w = np.where(d2 <= r2, np.exp(-d2 * inv2h2), 0).astype(np.float32)
        Dl = np.nan_to_num(Dl)
        a = np.einsum("ijk,ijk->ij", Dl, t1) * inv_r
        b = np.einsum("ijk,ijk->ij", Dl, t2) * inv_r
        hh = np.einsum("ijk,ijk->ij", Dl, n)
        pa = [np.ones_like(a), a, a * a, a * a * a, a * a * a * a]
        pb = [np.ones_like(b), b, b * b, b * b * b, b * b * b * b]
        for (i, j), q in mid.items():
            M[..., q] += w * pa[i] * pb[j]
        wh = w * hh
        for q, (i, j) in enumerate(basis):
            rhs[..., q] += wh * pa[i] * pb[j]
    A = np.zeros((H, W, 6, 6))
    for p, (i1, j1) in enumerate(basis):
        for q, (i2, j2) in enumerate(basis):
            A[..., p, q] = M[..., mid[(i1 + i2, j1 + j2)]]
    swd = sw.astype(np.float64)
    ridge = np.array([0, 1e-6, 1e-6, 1e-3, 1e-3, 1e-3])
    A += ridge[None, None, :, None] * np.eye(6)[None, None] * swd[..., None, None]
    A[~G] = np.eye(6)
    rr = rhs.astype(np.float64)
    rr[~G] = 0
    try:
        c = np.linalg.solve(A, rr[..., None])[..., 0]
    except np.linalg.LinAlgError:
        c = np.zeros_like(rr)
    shift = c[..., 0]
    neff = sw  # 가중합 (중심 1 포함)
    ok = G & (neff >= 6) & np.isfinite(shift) & (np.abs(shift) < r)
    out = np.array(X, copy=True)
    out[ok] = X[ok] + shift[ok, None] * n[ok].astype(np.float64)
    return out


DEPTH_FILTERS = {"gauss": f_gauss, "bilateral": f_bilateral, "jbf": f_jbf, "median": f_median, "guided": f_guided}


def apply_filter(name, r, Z, G, RU, RV):
    """반환: 3D 점 영상 (H,W,3). 깊이 필터는 광선 방향 이동, mls2 는 추정 법선 방향 이동. G 밖 픽셀은 원본 유지."""
    if name == "mls2":
        X = img_xyz(Z, RU, RV)
        return f_mls2(X, G, r)
    Zf = DEPTH_FILTERS[name](Z, G, r)
    return img_xyz(Zf, RU, RV)


def stage_filters():
    G = load_grid()
    F = np.load(SCR / "flying.npz")
    Z, RU, RV, IDX = G["Z"], G["RU"], G["RV"], G["IDX"]
    good = np.isfinite(Z) & ~F["flagged"]
    pm = IDX >= 0
    ids = IDX[pm]
    P = load_pcd()
    timing = {}
    for name in FILTERS:
        for r in SCALES:
            fn = SCR / f"real_{name}_{r}.npz"
            if fn.exists():
                continue
            t0 = time.time()
            Xf = apply_filter(name, r, Z, good, RU, RV)
            Pf = np.empty_like(P)
            Pf[ids] = Xf[pm]
            d = (Pf - P).astype(np.float32)
            np.savez_compressed(fn, d=d)
            timing[f"{name}_{r}"] = time.time() - t0
            log(f"filter {name} r={r}: {timing[f'{name}_{r}']:.1f}s |d| rms={np.sqrt(np.mean(np.sum(d.astype(float)**2,1))):.4f}")
    old = json.loads((OUT / "filter_timing.json").read_text()) if (OUT / "filter_timing.json").exists() else {}
    old.update(timing)
    jdump(old, OUT / "filter_timing.json")


def filtered_pcd(name, r):
    """재현용 공개 진입점: 원본 PCD -> 격자 복원 -> 깊이 불연속 마스크 -> 필터 -> P' (같은 인덱스, (N,3) mm).
    캐시 없이 원본만으로 계산한다 (results/ 에 쓰지 않음)."""
    P = load_pcd()
    if not (SCR / "grid.npz").exists():
        stage_grid()
    G = load_grid()
    Z, RU, RV, IDX = G["Z"], G["RU"], G["RV"], G["IDX"]
    good = np.isfinite(Z) & ~flying_mask(Z)["flagged"]
    Xf = apply_filter(name, r, Z, good, RU, RV)
    Pf = P.copy()
    pm = IDX >= 0
    Pf[IDX[pm]] = Xf[pm]
    return Pf


def load_filtered(name, r, P):
    if name == "raw":
        return P
    return P + np.load(SCR / f"real_{name}_{r}.npz")["d"].astype(np.float64)


# ----------------------------------------------------------------------------------------------- validation helpers
def masked_gauss(A, M, sig_px):
    num = ndimage.gaussian_filter(np.where(M, A, 0.0), sig_px, mode="constant")
    den = ndimage.gaussian_filter(M.astype(float), sig_px, mode="constant")
    return np.where(M, num / np.maximum(den, 1e-9), np.nan)


def rstat(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), rms=float(np.sqrt(np.mean(x ** 2))), mean=float(np.mean(x)),
                p99_abs=float(np.percentile(np.abs(x), 99)))


EDGE_BINS = ((0.0, 0.4), (0.4, 1.0), (1.0, 2.0), (2.0, 1e9))


class Ctx:
    """검증 공통 데이터 (한 번 로드)."""

    def __init__(self):
        from cad_io import load_cached
        from evaluate import load_sets
        from expt import EXP_DIR
        from scene import CAD_CACHE, CadScene
        from segment import BODIES
        self.G = load_grid()
        self.R = load_render()
        self.F = np.load(SCR / "flying.npz")
        self.SETS = load_sets()
        self.P = load_pcd()
        parts = load_cached(CAD_CACHE)
        self.SJ = CadScene(parts, groups=("jig",))
        self.BSC = {b: CadScene(parts, groups=("product",), names=ns) for b, (_, ns) in BODIES.items()}
        Tz = np.load(EXP_DIR / "R12_piecewise_tukey_multistart" / "transforms.npz")
        self.T12 = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
        self.T_jig = self.SETS["T_jig"]
        IDX = self.G["IDX"]
        self.pm = IDX >= 0
        self.ids = IDX[self.pm]
        self.good_img = np.isfinite(self.G["Z"]) & ~self.F["flagged"]
        self.good_pt = np.zeros(len(self.P), bool)
        self.good_pt[self.ids] = self.good_img[self.pm]
        lab, valid = self.SETS["label"], self.SETS["valid"]
        self.jig_idx = np.nonzero((lab == 0) & valid & self.good_pt)[0]
        self.prod_idx = np.nonzero((lab >= 1) & valid)[0]
        self.rowcol = np.stack([self.G["row"], self.G["col"]], 1)
        H, W = self.G["Z"].shape
        self.H, self.W = H, W
        self.rayn = np.sqrt(self.G["RU"] ** 2 + self.G["RV"] ** 2 + 1)
        self._jig_edges()
        self._raw_refs()
        # 지그 에지 분석용 고정 inlier 마스크 (원본 기준 |Δz| <= 0.3 mm; 지그 CAD 불일치 영역 제외, 모든 변형에 동일 적용)
        dz0 = self.jig_ray_dz(self.P)
        self.jig_inl_img = np.zeros((self.H, self.W), bool)
        rc = self.rowcol[self.jig_idx]
        self.jig_inl_img[rc[:, 0], rc[:, 1]] = np.abs(dz0) <= 0.3

    # ---- (a) jig step edges from CAD render
    def _jig_edges(self):
        R, G = self.R, self.G
        zc = R["z_cad"]
        labr = R["lab"]
        lab_img = np.full(zc.shape, -2)
        lab_img[self.pm] = self.SETS["label"][self.ids]
        self.lab_img = lab_img
        jig_r = labr == 0
        nonjig = (labr != 0)
        far_nonjig = ndimage.distance_transform_edt(~nonjig) * S0 > 2.0
        E = np.zeros(zc.shape, bool)
        for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            zn = shifted(zc, di, dj, np.nan)
            ln = shifted(labr, di, dj, -1)
            E |= jig_r & (ln == 0) & (np.abs(zn - zc) > 0.1)
        self.jig_edge = E
        self.jig_edge_dist = ndimage.distance_transform_edt(~E) * S0
        wpx = 2 * int(round(1.0 / S0)) + 1
        zfill = np.where(jig_r, zc, np.nan)
        ztop = ndimage.minimum_filter(np.where(jig_r, zc, np.inf), wpx)
        zbot = ndimage.maximum_filter(np.where(jig_r, zc, -np.inf), wpx)
        self.jig_step_H = zbot - ztop
        self.jig_zmid = 0.5 * (zbot + ztop)
        self.jig_region = jig_r & far_nonjig & (lab_img == 0)
        top = zfill < self.jig_zmid
        step = self.jig_region & (self.jig_step_H >= 0.3) & (self.jig_edge_dist <= 1.0)
        self.jig_step = step
        self.jig_top = top
        # 상단 영역 경계 길이 (CAD): 상단 step 픽셀 중 4-이웃에 하단 step 픽셀이 있는 것
        bnd = np.zeros_like(step)
        for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            bnd |= step & top & shifted(step & ~top, di, dj, False)
        self.jig_edge_len_mm = float(bnd.sum() * S0)

    def jig_ray_dz(self, Pf):
        """지그 점: 이동된 점의 자기 광선 위 CAD 깊이와의 차 Δz = z' - z_cad(ray') (양수 = CAD 보다 낮음/멀다)."""
        X = Pf[self.jig_idx]
        d = X / np.linalg.norm(X, axis=1, keepdims=True)
        T = self.T_jig
        r = self.SJ.raycast(np.tile(T[:3, 3], (len(d), 1)), d @ T[:3, :3].T)
        zc = np.where(r["hit"], r["t"] * d[:, 2], np.nan)
        return X[:, 2] - zc

    def jig_metrics(self, Pf):
        from evaluate import TAU
        from scene import transform
        out = {}
        Xw = transform(self.T_jig, Pf[self.jig_idx])
        c = self.SJ.closest(Xw)
        inl = c["dist"] <= TAU
        out["jig_p2pl_corr"] = rstat(c["p2pl"][inl])
        out["jig_ratio"] = float(inl.mean())
        dz = self.jig_ray_dz(Pf)
        img = np.full((self.H, self.W), np.nan)
        rc = self.rowcol[self.jig_idx]
        img[rc[:, 0], rc[:, 1]] = dz
        img[~self.jig_inl_img] = np.nan
        reg = self.jig_region & np.isfinite(img)
        out["dz_by_edge_dist"] = {f"{lo}-{hi if hi < 1e8 else 'inf'}": rstat(img[reg & (self.jig_edge_dist >= lo) & (self.jig_edge_dist < hi)])
                                  for lo, hi in EDGE_BINS}
        st = self.jig_step & np.isfinite(img)
        zc = self.R["z_cad"]
        zm = zc + img
        top_cad = st & (zc < self.jig_zmid)
        top_meas = st & (zm < self.jig_zmid)
        area = (top_cad.sum() - top_meas.sum()) * S0 * S0
        out["edge_disp_mm"] = float(area / max(self.jig_edge_len_mm, 1e-9))  # + : 상단 영역 침식(에지가 상단쪽으로 이동)
        out["edge_misclass_frac"] = float(np.mean(top_cad[st] != top_meas[st]))
        near = st & (self.jig_edge_dist <= 0.4)
        out["top_height_loss_mm"] = float(np.nanmean(img[near & (zc < self.jig_zmid)]))   # + : 상단 모서리가 낮아짐
        out["bottom_fill_mm"] = float(-np.nanmean(img[near & (zc >= self.jig_zmid)]))     # + : 하단 모서리가 메워짐
        out["n_step_px"] = int(st.sum())
        return out

    # ---- (c) real product residual & low-pass signal
    def _raw_refs(self):
        from scene import transform
        lab = self.SETS["label"]
        r = np.full(len(self.P), np.nan)
        d = np.full(len(self.P), np.nan)
        for b, T in self.T12.items():
            ii = self.prod_idx[lab[self.prod_idx] == b]
            c = self.BSC[b].closest(transform(T, self.P[ii]))
            r[ii], d[ii] = c["p2pl"], c["dist"]
        self.raw_p2pl = r
        self.raw_corr = np.isfinite(d) & (d <= 0.3)

    def product_p2pl(self, Pf):
        from scene import transform
        lab = self.SETS["label"]
        r = np.full(len(self.P), np.nan)
        for b, T in self.T12.items():
            ii = self.prod_idx[lab[self.prod_idx] == b]
            r[ii] = self.BSC[b].closest(transform(T, Pf[ii]))["p2pl"]
        return r

    def lp_metrics(self, Pf):
        r1 = self.product_p2pl(Pf)
        r0 = self.raw_p2pl
        lab = self.SETS["label"]
        out = {}
        for sig_mm, key in ((0.94, "lp5"), (1.87, "lp10")):
            d_all, s0_all, hp0, hp1 = [], [], [], []
            for b in range(1, 6):
                m = self.raw_corr & (lab == b)
                ii = np.nonzero(m)[0]
                rc = self.rowcol[ii]
                M = np.zeros((self.H, self.W), bool); M[rc[:, 0], rc[:, 1]] = True
                A0 = np.zeros((self.H, self.W)); A0[rc[:, 0], rc[:, 1]] = r0[ii]
                A1 = np.zeros((self.H, self.W)); A1[rc[:, 0], rc[:, 1]] = r1[ii]
                L0 = masked_gauss(A0, M, sig_mm / S0)[rc[:, 0], rc[:, 1]]
                L1 = masked_gauss(A1, M, sig_mm / S0)[rc[:, 0], rc[:, 1]]
                d_all.append(L1 - L0); s0_all.append(L0)
                hp0.append(r0[ii] - L0); hp1.append(r1[ii] - L1)
            d_all, s0_all = np.concatenate(d_all), np.concatenate(s0_all)
            hp0, hp1 = np.concatenate(hp0), np.concatenate(hp1)
            fin = np.isfinite(d_all) & np.isfinite(hp1)  # CAD 퇴화 삼각형의 NaN 법선 (open3d) 제외
            d_all, s0_all, hp0, hp1 = d_all[fin], s0_all[fin], hp0[fin], hp1[fin]
            out[key] = dict(sigma_mm=sig_mm, lp_raw_rms=float(np.sqrt(np.mean(s0_all ** 2))),
                            lp_change_rms=float(np.sqrt(np.mean(d_all ** 2))),
                            lp_change_ratio=float(np.sqrt(np.mean(d_all ** 2)) / np.sqrt(np.mean(s0_all ** 2))),
                            hp_raw_rms=float(np.sqrt(np.mean(hp0 ** 2))), hp_filt_rms=float(np.sqrt(np.mean(hp1 ** 2))))
        m = self.raw_corr & np.isfinite(r1)
        out["n_nonfinite_p2pl"] = int((self.raw_corr & ~np.isfinite(r1)).sum())
        out["product_p2pl_rms_rawcorr_set"] = dict(raw=float(np.sqrt(np.mean(r0[m] ** 2))), filt=float(np.sqrt(np.mean(r1[m] ** 2))))
        out["product_shift_normal_rms"] = float(np.sqrt(np.mean((r1[m] - r0[m]) ** 2)))
        return out


def masked_psd(hpimg, M, maxlag_px=60, min_pairs=500):
    """마스크 정규화 자기공분산 C(τ) = IFFT|F(hp·M)|² / IFFT|F(M)|² (zero-pad, 겹침 수 >= min_pairs),
    반경 maxlag 코사인 테이퍼 후 FFT -> PSD (마스크 경계 누설 제거). 반환 (psd on padded grid, C)."""
    sh = (2 * M.shape[0], 2 * M.shape[1])
    A = np.where(M, hpimg, 0.0)
    num = np.fft.irfft2(np.abs(np.fft.rfft2(A, sh)) ** 2, sh)
    den = np.fft.irfft2(np.abs(np.fft.rfft2(M.astype(float), sh)) ** 2, sh)
    C = np.where(den > min_pairs, num / np.maximum(den, 1), 0.0)
    ly = np.fft.fftfreq(sh[0]) * sh[0]
    lx = np.fft.fftfreq(sh[1]) * sh[1]
    LX, LY = np.meshgrid(lx, ly)
    rl = np.hypot(LX, LY)
    taper = np.where(rl < maxlag_px, 0.5 * (1 + np.cos(np.pi * rl / maxlag_px)), 0.0)
    psd = np.maximum(np.real(np.fft.fft2(C * taper)), 0.0)
    return psd, C


def radial_corr(C, maxlag_px=40):
    sh = C.shape
    ly = np.fft.fftfreq(sh[0]) * sh[0]
    lx = np.fft.fftfreq(sh[1]) * sh[1]
    LX, LY = np.meshgrid(lx, ly)
    rl = np.rint(np.hypot(LX, LY)).astype(int)
    out = []
    for k in range(maxlag_px + 1):
        m = rl == k
        out.append(float(C[m].mean()))
    out = np.array(out)
    return (out / out[0]).tolist(), (np.arange(maxlag_px + 1) * S0).tolist()


# ----------------------------------------------------------------------------------------------- synthetic (SYNTHETIC ONLY)
class Synth:
    """SYNTHETIC: CAD 가시 표면(같은 픽셀 격자, R12/T_jig 자세) + 측정 통계 기반 상관 노이즈 / 2 mm 굽힘 / 0.05 mm 텍스처.
    실측 검증이 아니며, 필터의 '참 표면 대비 편향' 측정 전용."""

    def __init__(self, ctx: Ctx, seed=11):
        rng = np.random.default_rng(seed)
        G, R, S = ctx.G, ctx.R, ctx.SETS
        lab_r = R["lab"]
        prod_r = (lab_r >= 1) & (lab_r <= 5) & ctx.pm
        rr, cc = np.nonzero(prod_r)
        m = 30
        r0, r1 = max(0, rr.min() - m), min(ctx.H, rr.max() + m + 1)
        c0, c1 = max(0, cc.min() - m), min(ctx.W, cc.max() + m + 1)
        self.sl = (slice(r0, r1), slice(c0, c1))
        sl = self.sl
        self.RU, self.RV = G["RU"][sl], G["RV"][sl]
        self.rayn = ctx.rayn[sl]
        zc = R["z_cad"][sl]
        self.lab = lab_r[sl]
        self.N = R["N"][sl]
        self.cos = R["cos"][sl]
        IDX = G["IDX"][sl]
        self.good = (IDX >= 0) & np.isfinite(zc) & ~ctx.F["flagged"][sl]
        self.Z0 = np.where(self.good, zc, np.nan)
        lab_s = np.full(IDX.shape, -2); lab_s[IDX >= 0] = S["label"][IDX[IDX >= 0]]
        val_s = np.zeros(IDX.shape, bool); val_s[IDX >= 0] = S["valid"][IDX[IDX >= 0]]
        rim_s = np.zeros(IDX.shape, bool); rim_s[IDX >= 0] = S["rim"][IDX[IDX >= 0]]
        self.prod_eval = self.good & (self.lab >= 1) & (self.lab <= 5) & (lab_s == self.lab) & val_s
        self.rim = self.prod_eval & rim_s
        self.temple = self.prod_eval & np.isin(self.lab, (2, 3))
        # 에지: 4-이웃 깊이 차 > 0.5 mm 또는 빈 픽셀 인접
        E = np.zeros(IDX.shape, bool)
        for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            zn = shifted(self.Z0, di, dj, np.nan)
            E |= self.good & (~np.isfinite(zn) | (np.abs(zn - self.Z0) > 0.5))
        self.edge_dist = ndimage.distance_transform_edt(~E) * S0
        # --- 측정 잔차 통계 (실측): 광선 길이 잔차 r_t = |P| - t_cad, body 별 σ=3 mm 고역통과 -> 2D PSD
        Pimg = np.full(IDX.shape + (3,), np.nan)
        Pimg[IDX >= 0] = ctx.P[IDX[IDX >= 0]]
        rt = np.linalg.norm(Pimg, axis=-1) - zc * self.rayn
        self.rt = rt
        hp = np.zeros(IDX.shape)
        rn = rt * self.cos  # 법선 방향 잔차 (p2pl 과 같은 영역)
        Mp = self.prod_eval & (np.abs(rn) <= 0.3)
        for b in range(1, 6):
            Mb = Mp & (self.lab == b)
            hp[Mb] = (rt - masked_gauss(np.nan_to_num(rt), Mb, 3.0 / S0))[Mb]
        hpn = np.where(Mp, hp * self.cos, 0.0)
        Mj = self.good & (self.lab == 0) & (lab_s == 0) & val_s & (np.abs(rt) <= 0.3)
        hpj = np.zeros(IDX.shape)
        hpj[Mj] = (rt - masked_gauss(np.nan_to_num(rt), Mj, 3.0 / S0))[Mj]
        self.hp_prod, self.Mp, self.hp_jig, self.Mj = hp, Mp, hpj, Mj
        self.noise_stats = dict(prod_hp3_ray_rms=float(np.sqrt(np.mean(hp[Mp] ** 2))),
                                prod_hp3_normal_rms=float(np.sqrt(np.mean(hpn[Mp] ** 2))),
                                jig_hp3_ray_rms=float(np.sqrt(np.mean(hpj[Mj] ** 2))),
                                model="제품: 법선 방향 고역(σ=3mm) 잔차의 2D PSD 위상 무작위 대체(surrogate), RMS 일치; "
                                      "광선 방향으로 n_n/max(cos,0.3) 적용 -> 합성 p2pl 통계가 실측 p2pl 고역 통계와 일치. "
                                      "지그: 광선 방향 고역 잔차 PSD 대체")

        def surrogate(hpimg, M, target_rms):
            psd, C = masked_psd(hpimg, M)
            w = rng.normal(size=psd.shape)
            n = np.real(np.fft.ifft2(np.fft.fft2(w) * np.sqrt(psd)))[:M.shape[0], :M.shape[1]]
            return n * target_rms / np.sqrt(np.mean(n[M] ** 2)), C
        nprod_n, self.C_prod = surrogate(hpn, Mp, self.noise_stats["prod_hp3_normal_rms"])
        njig, self.C_jig = surrogate(hpj, Mj, self.noise_stats["jig_hp3_ray_rms"])
        self.hpn = hpn
        # 검증: 합성 노이즈 자기상관 vs 실측 (법선, 제품)
        self.noise_n_img = np.where(Mp, nprod_n, 0.0)
        _, Cs = masked_psd(self.noise_n_img, Mp)
        self.corr_check = dict(real=radial_corr(self.C_prod)[0], synth=radial_corr(Cs)[0], lag_mm=radial_corr(Cs)[1])
        isprod = (self.lab >= 1) & (self.lab <= 5)
        noise_t = np.where(isprod, nprod_n / np.maximum(self.cos, 0.3), njig)
        self.noise_z = noise_t / self.rayn
        # --- 텍스처 (SYNTHETIC 실제 형상): 등방 가우시안 상관 σ=0.3 mm, 법선 RMS 0.05 mm, 제품만
        t = ndimage.gaussian_filter(rng.normal(size=IDX.shape), 0.3 / S0)
        t *= 0.05 / np.sqrt(np.mean(t[self.prod_eval] ** 2))
        self.tex_n = np.where(isprod, t, 0.0)
        self.tex_z = self.tex_n / np.maximum(self.cos, 0.3) / self.rayn
        # --- 굽힘 (SYNTHETIC): 템플 길이 방향 s∈[0,1] (COVER_REAR 쪽 0), +Y_W 로 2 s² mm
        XW = R["XW"][sl]
        bend_z = np.zeros(IDX.shape)
        c_cover = XW[(self.lab == 1) & self.good].mean(0)
        yW_cam = ctx.T_jig[:3, :3].T @ np.array([0, 1.0, 0])  # 지그 W 의 +Y 를 카메라 좌표로
        for b in (2, 3):
            mb = (self.lab == b) & self.good
            X = XW[mb]
            c = X.mean(0)
            _, _, Vt = np.linalg.svd(X - c, full_matrices=False)
            s = (X - c) @ Vt[0]
            if abs((c_cover - c) @ Vt[0] - s.min()) > abs((c_cover - c) @ Vt[0] - s.max()):
                s = -s
            s = (s - s.min()) / (s.max() - s.min())
            bend_z[mb] = 2.0 * s ** 2 * yW_cam[2]
        self.bend_z = bend_z
        self.bend_amp = 2.0

    def run(self, name, r):
        """반환 dict: 조건별 영역별 법선 방향 오차 통계."""
        conds = {"S0_cad_noiseless": (0, 0, 0), "SB_bend_noiseless": (1, 0, 0), "ST_texture_noiseless": (0, 1, 0),
                 "SN_cad_noise": (0, 0, 1), "SA_bend_texture_noise": (1, 1, 1)}
        Pf, Pt = {}, {}
        for cn, (bb, tt, nn) in conds.items():
            Zt = self.Z0 + bb * self.bend_z + tt * self.tex_z
            Zm = Zt + nn * self.noise_z
            Pt[cn] = img_xyz(Zt, self.RU, self.RV)
            Pf[cn] = img_xyz(Zm, self.RU, self.RV) if name == "raw" else apply_filter(name, r, Zm, self.good, self.RU, self.RV)
        regions = {"product": self.prod_eval, "rim": self.rim, "temple": self.temple,
                   "interior_gt2mm": self.prod_eval & (self.edge_dist >= 2.0)}
        for lo, hi in EDGE_BINS[:3]:
            regions[f"edge_{lo}-{hi}"] = self.prod_eval & (self.edge_dist >= lo) & (self.edge_dist < hi)
        out = {}
        e = {cn: np.einsum("ijk,ijk->ij", Pf[cn] - Pt[cn], self.N) for cn in conds}
        for cn in conds:
            out[cn] = {rn: rstat(e[cn][M]) for rn, M in regions.items()}
        # 굽힘 추가 편향 (템플): e(SB) - e(S0)
        db = e["SB_bend_noiseless"] - e["S0_cad_noiseless"]
        out["bend_extra_bias"] = {rn: rstat(db[M]) for rn, M in (("temple", self.temple),
                                                                   ("temple_interior_gt2mm", self.temple & (self.edge_dist >= 2)))}
        # 텍스처 보존: (F(CAD+tex) - F(CAD))·n vs tex_n
        tout = np.einsum("ijk,ijk->ij", Pf["ST_texture_noiseless"] - Pf["S0_cad_noiseless"], self.N)
        M = self.prod_eval & (self.edge_dist >= 1.0)
        tin = self.tex_n[M] * np.einsum("ijk,ijk->ij", np.stack([self.RU, self.RV, np.ones_like(self.RU)], -1) /
                                         self.rayn[..., None], self.N)[M] / np.maximum(self.cos[M], 0.3)
        to = tout[M]
        out["texture_retention"] = dict(gain=float(np.dot(to, tin) / np.dot(tin, tin)),
                                        retained_rms_ratio=float(np.sqrt(np.mean(to ** 2)) / np.sqrt(np.mean(tin ** 2))),
                                        lost_rms_mm=float(np.sqrt(np.mean((to - tin) ** 2))), in_rms_mm=float(np.sqrt(np.mean(tin ** 2))))
        # 필터 응답(측정점 이동량, 법선): 합성 조건별 RMS((F(m) - m)·n)
        out["filter_shift"] = {}
        for cn, (bb, tt, nn) in conds.items():
            Zm = self.Z0 + bb * self.bend_z + tt * self.tex_z + nn * self.noise_z
            sh = np.einsum("ijk,ijk->ij", Pf[cn] - img_xyz(Zm, self.RU, self.RV), self.N)
            out["filter_shift"][cn] = {rn: rstat(sh[M]) for rn, M in regions.items()}
        # 노이즈 감소 (SN): F(CAD+noise) - CAD 의 RMS vs noise 법선 RMS
        nin = np.einsum("ijk,ijk->ij", img_xyz(self.noise_z, self.RU, self.RV), self.N)
        out["noise_in_normal_rms"] = {rn: rstat(nin[Mr]) for rn, Mr in (("product", self.prod_eval), ("rim", self.rim))}
        return out


    def real_shift(self, ctx, Pf):
        """실측: 같은 영역 마스크에서 필터 이동량 RMS((P' - P)·n_CAD)."""
        IDX = ctx.G["IDX"][self.sl]
        D = np.full(IDX.shape + (3,), np.nan)
        m = IDX >= 0
        D[m] = Pf[IDX[m]] - ctx.P[IDX[m]]
        sh = np.einsum("ijk,ijk->ij", D, self.N)
        regions = {"product": self.prod_eval, "rim": self.rim, "temple": self.temple,
                   "interior_gt2mm": self.prod_eval & (self.edge_dist >= 2.0)}
        for lo, hi in EDGE_BINS[:3]:
            regions[f"edge_{lo}-{hi}"] = self.prod_eval & (self.edge_dist >= lo) & (self.edge_dist < hi)
        return {rn: rstat(sh[M]) for rn, M in regions.items()}


# ----------------------------------------------------------------------------------------------- noise vs texture diagnostics (raw)
def diagnostics(ctx: Ctx, syn: Synth):
    out = {}
    # D1 입사각: 고역통과 광선 잔차 RMS vs cos (β: RMS_t ∝ cos^-β ; β≈0 광선 노이즈, β≈1 법선 방향 형상(텍스처) 또는 입사각 의존 노이즈)
    hp, Mp, cs = syn.hp_prod, syn.Mp, syn.cos
    bins = [(0.3, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 1.01)]
    rows = []
    for lo, hi in bins:
        m = Mp & (cs >= lo) & (cs < hi)
        if m.sum() > 200:
            rows.append(dict(cos_lo=lo, cos_hi=hi, n=int(m.sum()), rms_ray=float(np.sqrt(np.mean(hp[m] ** 2))),
                             rms_normal=float(np.sqrt(np.mean((hp[m] * cs[m]) ** 2))), cos_mean=float(cs[m].mean())))
    x = np.log([r_["cos_mean"] for r_ in rows]); y = np.log([r_["rms_ray"] for r_ in rows])
    w = np.array([r_["n"] for r_ in rows], float)
    beta = -np.polyfit(x, y, 1, w=np.sqrt(w))[0] if len(rows) >= 2 else np.nan
    out["D1_incidence"] = dict(highpass="body 별 σ=3 mm 가우시안 고역통과, 광선 길이 잔차 (R12 자세, CAD 렌더 대비)",
                               bins=rows, beta_rms_ray_vs_cos=float(beta))
    # D2 영상축 이방성: 고역통과 잔차 PSD 를 파장 0.6–4 mm 대역에서 방향 섹터별 적분
    def aniso(hpimg, M):
        F = np.fft.fftshift(np.abs(np.fft.fft2(np.where(M, hpimg, 0))) ** 2)
        fy = np.fft.fftshift(np.fft.fftfreq(M.shape[0], S0)); fx = np.fft.fftshift(np.fft.fftfreq(M.shape[1], S0))
        FX, FY = np.meshgrid(fx, fy)
        fr = np.hypot(FX, FY)
        ang = (np.degrees(np.arctan2(FY, FX)) + 180) % 180  # 0 = 영상 u(열) 방향 주파수, 90 = v(행) 방향
        band = (fr >= 1 / 4.0) & (fr <= 1 / 0.6)
        sec = {}
        for a0 in (0, 45, 90, 135):
            d = np.abs(((ang - a0) + 90) % 180 - 90)
            sec[str(a0)] = float(F[band & (d < 22.5)].mean())
        v = np.array(list(sec.values()))
        return dict(sector_mean_power=sec, max_over_min=float(v.max() / v.min()),
                    dominant_freq_dir_deg=int(list(sec)[int(np.argmax(v))]))
    jig_flat = syn.Mj & (ctx.jig_edge_dist[syn.sl] > 2.0)
    prod_int = Mp & (syn.edge_dist >= 1.0)
    out["D2_image_axis_anisotropy"] = {"product_all": aniso(hp, Mp), "product_interior_ge1mm": aniso(hp, prod_int),
                                       "jig": aniso(syn.hp_jig, syn.Mj), "jig_flat_gt2mm_from_cad_edges": aniso(syn.hp_jig, jig_flat)}
    for b, nm in ((1, "COVER_REAR"), (2, "TEMPLE_L"), (3, "TEMPLE_R")):
        Mb = Mp & (syn.lab == b)
        rr, cc = np.nonzero(Mb)
        X = np.c_[cc, rr].astype(float)
        _, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
        ax = float((np.degrees(np.arctan2(Vt[0, 1], Vt[0, 0])) + 180) % 180)
        out["D2_image_axis_anisotropy"][nm] = aniso(hp, Mb) | dict(body_long_axis_image_deg=ax)
    # D3 1D 스펙트럼: 행(v) 방향 / 열(u) 방향 마스크 정규화 자기상관 -> 주기 성분(피크) 탐지
    def corr1d(hpimg, M, axis, maxlag=60):
        A = np.where(M, hpimg, 0.0)
        out = []
        for L in range(maxlag + 1):
            if axis == 0:
                a, b, ma, mb = A[L:], A[:A.shape[0] - L], M[L:], M[:M.shape[0] - L]
            else:
                a, b, ma, mb = A[:, L:], A[:, :A.shape[1] - L], M[:, L:], M[:, :M.shape[1] - L]
            mm = ma & mb
            out.append(float((a * b)[mm].mean()) if mm.sum() > 500 else np.nan)
        out = np.array(out)
        return (out / out[0]).tolist()
    out["D3_corr1d"] = dict(lag_mm=(np.arange(61) * S0).tolist(),
                            product_interior_along_v=corr1d(hp, prod_int, 0), product_interior_along_u=corr1d(hp, prod_int, 1),
                            jig_flat_along_v=corr1d(syn.hp_jig, jig_flat, 0), jig_flat_along_u=corr1d(syn.hp_jig, jig_flat, 1))
    out["D2_note"] = ("각도 = 주파수 벡터 방향(0°: 열/u 방향으로 변하는 물결 = 세로 줄무늬). body 장축 방향과 무관하게 영상축에 "
                      "고정된 이방성은 센서(패턴 투영) 기원 가설을 지지, body 형상 축을 따르면 실제 형상 가설을 지지 (가설 수준)")
    return out


def diag_features(ctx: Ctx, syn: Synth):
    """D4: 고역 잔차 vs CAD 특징(주름=인접 픽셀 법선각>10°, 깊이 점프>0.5 mm, body 경계, 빈 픽셀) 거리.
    D5: 픽셀 스케일 노이즈 = 깊이 2차 차분 RMS (실측 vs 같은 픽셀 CAD 렌더), CAD 특징에서 1 mm 이상 떨어진 내부."""
    N, good, lab = syn.N, syn.good, syn.lab
    E = np.zeros(good.shape, bool)
    for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        Nn = shifted(N, di, dj, np.nan)
        ln = shifted(lab, di, dj, -9)
        Zn = shifted(syn.Z0, di, dj, np.nan)
        ang = np.degrees(np.arccos(np.clip(np.einsum("ijk,ijk->ij", N, Nn), -1, 1)))
        E |= good & ((ln != lab) | (ang > 10) | ~np.isfinite(Zn) | (np.abs(Zn - syn.Z0) > 0.5))
    dist = ndimage.distance_transform_edt(~E) * S0
    hpn, Mp = syn.hpn, syn.Mp
    rows = []
    for lo, hi in ((0, 0.3), (0.3, 0.6), (0.6, 1), (1, 2), (2, 3), (3, 5), (5, 1e9)):
        m = Mp & (dist >= lo) & (dist < hi)
        rows.append(dict(lo=lo, hi=hi if hi < 1e8 else None, n=int(m.sum()), frac=float(m.sum() / Mp.sum()),
                         hp_normal_rms=float(np.sqrt(np.mean(hpn[m] ** 2)))))
    out = dict(D4_hp_residual_vs_cad_feature_distance=dict(
        definition="CAD 특징 = 인접 픽셀 CAD 법선각>10° (곡률반경<~1.2 mm) | 깊이점프>0.5 mm | body 경계 | 빈 픽셀; "
                   "잔차 = 법선 방향, body 별 σ=3 mm 고역통과 (R12 자세)", bins=rows))
    Zm = ctx.G["Z"][syn.sl]
    d5 = {}
    for reg, M in (("product_interior_ge1mm_from_features", Mp & (dist >= 1.0)),
                   ("jig_flat_gt2mm_from_cad_edges", syn.Mj & ctx.jig_region[syn.sl] & (ctx.jig_edge_dist[syn.sl] > 2.0))):
        rr = {}
        for ax_, sl2 in (("u", (slice(1, -1), slice(2, None), slice(1, -1), slice(None, -2))),
                         ("v", (slice(2, None), slice(1, -1), slice(None, -2), slice(1, -1)))):
            res = {}
            for nm, Zx in (("meas", Zm), ("cad", syn.Z0)):
                a = Zx[sl2[0], sl2[1]] - 2 * Zx[1:-1, 1:-1] + Zx[sl2[2], sl2[3]]
                m = M[1:-1, 1:-1] & np.isfinite(a) & np.isfinite(Zm[1:-1, 1:-1])
                res[nm] = float(1.4826 * np.median(np.abs(a[m])))  # robust σ (MAD) — 경계 이상치 영향 제거
                res[nm + "_rms"] = float(np.sqrt(np.nanmean(a[m] ** 2)))
                res["n"] = int(m.sum())
            res["white_noise_sigma_equiv_mm"] = float(np.sqrt(max(res["meas"] ** 2 - res["cad"] ** 2, 0) / 6))
            rr[ax_] = res
        d5[reg] = rr
    out["D5_pixel_scale_second_difference"] = dict(
        definition="깊이 2차 차분 z[i-1]-2z[i]+z[i+1] RMS (mm). 백색 노이즈 σ 이면 sqrt(6)σ 증가; "
                   "meas/cad = robust σ (1.4826·MAD), *_rms = 단순 RMS; white_noise_sigma_equiv = sqrt((meas²-cad²)/6)", regions=d5)
    return out


def stage_diag2():
    ctx = Ctx(); syn = Synth(ctx)
    out = diag_features(ctx, syn)
    jdump(out, OUT / "diagnostics_features.json")
    log("diag2", json.dumps(out)[:1500])


def stage_validate():
    ctx = Ctx()
    syn = Synth(ctx)
    log("ctx/synth ready", syn.noise_stats, "crop", syn.Z0.shape, "jig edge len mm", ctx.jig_edge_len_mm,
        "jig step px", int(ctx.jig_step.sum()))
    diag = diagnostics(ctx, syn)
    jdump(dict(diag, noise_stats=syn.noise_stats), OUT / "diagnostics_noise_vs_texture.json")
    log("diag", json.dumps(diag["D1_incidence"]["beta_rms_ray_vs_cos"]), json.dumps(diag["D2_image_axis_anisotropy"])[:800])
    jdump(syn.corr_check, OUT / "synthetic_noise_corr_check.json")
    np.savez_compressed(SCR / "synth_maps.npz", hp_prod=syn.hp_prod, hpn=syn.hpn, Mp=syn.Mp, noise_n=syn.noise_n_img, noise_z=syn.noise_z,
                        bend_z=syn.bend_z, tex_n=syn.tex_n, lab=syn.lab, edge_dist=syn.edge_dist, Z0=syn.Z0)
    variants = [("raw", 0.0)] + [(f, r) for f in FILTERS for r in SCALES]
    for name, r in variants:
        fn = SCR / f"val_{name}_{r}.json"
        if fn.exists():
            continue
        t0 = time.time()
        Pf = load_filtered(name, r, ctx.P)
        res = dict(filter=name, r=r, jig=ctx.jig_metrics(Pf), real_lp=ctx.lp_metrics(Pf), real_shift=syn.real_shift(ctx, Pf),
                   synthetic=syn.run(name, r))
        fn.write_text(json.dumps(res, default=float))
        log(f"validate {name} {r}: {time.time() - t0:.1f}s jig_rms={res['jig']['jig_p2pl_corr']['rms']:.4f} "
            f"edge_disp={res['jig']['edge_disp_mm']:.4f} toploss={res['jig']['top_height_loss_mm']:.4f} "
            f"lp5={res['real_lp']['lp5']['lp_change_ratio']:.3f} S0prod={res['synthetic']['S0_cad_noiseless']['product']['rms']:.4f} "
            f"S0rim={res['synthetic']['S0_cad_noiseless']['rim']['rms']:.4f} SNprod={res['synthetic']['SN_cad_noise']['product']['rms']:.4f}")


# ----------------------------------------------------------------------------------------------- registration on P'
MKEYS = ("product_all", "product_val", "rim_all", "rim_val", "product_all_unfiltered", "product_val_unfiltered",
         "rim_all_unfiltered", "rim_val_unfiltered")


def msub(m):
    return {k: {kk: m[k].get(kk) for kk in ("rmse_p2pl", "ratio", "max_abs_p2pl", "mae_p2pl", "n_corr", "n_eval")} for k in MKEYS}


def register_variant(name, r, do_nonrigid=True):
    from evaluate import metrics
    from expt import BODY_NAMES, EXP_DIR
    from icp import MeshTarget, icp, pose_diff
    from nonrigid import fit_ffd3d, shape_metrics
    from nonrigid_experiments import bodies
    from rigid_experiments import BSC, DEV, LAB, P, SCHED, SETS
    from scene import transform
    key = f"{name}_{r}"
    fn = OUT / f"register_{key}.json"
    if fn.exists():
        return json.loads(fn.read_text())
    Tz = np.load(EXP_DIR / "R12_piecewise_tukey_multistart" / "transforms.npz")
    T12 = {b: Tz[f"T_WC_body{b}"] for b in range(1, 6)}
    Pf = load_filtered(name, r, P)
    t0 = time.time()
    T, rinfo = {}, {}
    for b in range(1, 6):
        idx = DEV[LAB[DEV] == b]
        Tb, inf = icp(Pf[idx], MeshTarget(BSC[b]), T12[b], mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED)
        T[b] = Tb
        rot, tr = pose_diff(T12[b], Tb)
        rinfo[BODY_NAMES[b]] = dict(converged=inf["converged"], iterations=inf["iterations"], rot_vs_R12_deg=rot,
                                    centroid_shift_vs_R12_mm=float(np.linalg.norm(transform(Tb, P[idx]).mean(0) -
                                                                                  transform(T12[b], P[idx]).mean(0))),
                                    point_disp_rms_vs_R12_mm=float(np.sqrt(np.mean(np.sum((transform(Tb, P[idx]) -
                                                                                          transform(T12[b], P[idx])) ** 2, 1)))))
    t_rigid = time.time() - t0
    m_pre, _ = metrics(Pf, SETS, T, BSC, BODY_NAMES)
    m_raw, _ = metrics(P, SETS, T, BSC, BODY_NAMES)
    out = dict(filter=name, r=r, rigid=dict(init="R12 transforms (single start)", kernel="tukey 0.3", schedule=SCHED,
                                            fit_data="dev split of P'", per_body=rinfo, time_s=t_rigid,
                                            eval_preprocessed=msub(m_pre), eval_raw=msub(m_raw)))
    np.savez_compressed(OUT / f"transforms_rigid_{key}.npz", **{f"T_WC_body{b}": T[b] for b in T})
    log(f"[{key}] rigid {t_rigid:.0f}s pre val {m_pre['product_val']['rmse_p2pl']:.4f}/{m_pre['product_val']['ratio']:.3f} "
        f"raw val {m_raw['product_val']['rmse_p2pl']:.4f}/{m_raw['product_val']['ratio']:.3f}")
    if do_nonrigid:
        t0 = time.time()
        B = bodies()
        ninfo, shapes = {}, {}
        for b, db in B.items():
            idx = DEV[LAB[DEV] == b]
            X = transform(T[b], Pf[idx])
            _, inf = fit_ffd3d(db, X, 5, 1.0, 100.0, 1e-6, d_schedule=((0.75, 15), (0.5, 45)), kernel="tukey", kparam=0.3,
                               mu_p2p=0.05)
            ninfo[BODY_NAMES[b]] = dict(converged=inf["converged"], iterations=inf["iterations"], final=inf["final"])
            shapes[BODY_NAMES[b]] = shape_metrics(db)
        scenes = {b: db.scene() for b, db in B.items()}
        m_pre, _ = metrics(Pf, SETS, T, scenes, BODY_NAMES)
        m_raw, _ = metrics(P, SETS, T, scenes, BODY_NAMES)
        gap = m_pre["product_val"]["rmse_p2pl"] / m_pre["product_dev"]["rmse_p2pl"]
        gap_rim = m_pre["rim_val"]["rmse_p2pl"] / m_pre["rim_dev"]["rmse_p2pl"]
        shape_ok = bool(all(s["max_disp_mm"] <= 3.0 and s["strain_p99"] <= 0.01 and s["flipped_triangles"] == 0
                            for s in shapes.values()) and gap <= 1.2 and gap_rim <= 1.2)
        out["nonrigid"] = dict(model="N10 FFD3D h=5 lam_b=1 lam_m=100 mu_p2p=0.05 sched ((0.75,15),(0.5,45)) tukey 0.3",
                               rigid_init="rigid fit on P' above", per_body=ninfo, shape=shapes, shape_ok=shape_ok,
                               gen_gap_product=gap, gen_gap_rim=gap_rim, time_s=time.time() - t0,
                               eval_preprocessed=msub(m_pre), eval_raw=msub(m_raw))
        np.savez_compressed(SCR / f"deformed_{key}.npz", **{f"V_body{b}": db.V for b, db in B.items()})
        log(f"[{key}] N10 {time.time() - t0:.0f}s pre val {m_pre['product_val']['rmse_p2pl']:.4f}/{m_pre['product_val']['ratio']:.3f} "
            f"raw val {m_raw['product_val']['rmse_p2pl']:.4f}/{m_raw['product_val']['ratio']:.3f} shape_ok={shape_ok}")
    fn.write_text(json.dumps(out, indent=1, default=float))
    return out


def stage_register():
    args = [a for a in sys.argv[2:]]
    for a in args:
        name, r = a.split(":")
        register_variant(name, float(r), do_nonrigid=True)


def stage_altmask():
    """진단 전용: 고정 평가 정의의 valid(SOR+radius) 대신 깊이 불연속 마스크(~flagged)를 쓸 때의 R12/N10 지표.
    고정 평가 집합은 바꾸지 않으며, 이 값은 비교 참고용이다."""
    from evaluate import _stats, residuals
    from nonrigid_experiments import bodies
    from rigid_experiments import BSC, P, SETS
    from expt import EXP_DIR
    F = np.load(SCR / "flying.npz")
    flagged = F["pt_flagged"]
    Tz = np.load(EXP_DIR / "R12_piecewise_tukey_multistart" / "transforms.npz")
    T12 = {b: Tz[f"T_WC_body{b}"] for b in range(1, 6)}
    B = bodies()
    Vz = np.load(SCR / "deformed_raw_0.0.npz")
    Traw = np.load(OUT / "transforms_rigid_raw_0.0.npz")
    Tr = {b: Traw[f"T_WC_body{b}"] for b in range(1, 6)}
    for b, db in B.items():
        db.V = Vz[f"V_body{b}"]
    out = {}
    for nm, T, sc in (("R12", T12, BSC), ("N10_control", Tr, {b: db.scene() for b, db in B.items()})):
        R = residuals(P, SETS, T, sc, "unfiltered")
        idx = R["idx"]
        rim, split = SETS["rim"][idx], SETS["split"][idx]
        for mname, keep in (("sensor_valid_SOR", SETS["valid"][idx]), ("depth_discontinuity", ~flagged[idx]),
                            ("unfiltered", np.ones(len(idx), bool))):
            for rn, rm in (("product", np.ones(len(idx), bool)), ("rim", rim)):
                for sn, sm in (("all", np.ones(len(idx), bool)), ("val", split == 1)):
                    m = keep & rm & sm
                    st = _stats(R["p2pl"][m], R["p2s"][m], m.sum())
                    out[f"{nm}|{mname}|{rn}_{sn}"] = {k: st.get(k) for k in ("rmse_p2pl", "ratio", "n_eval", "n_corr")}
    jdump(out, OUT / "alt_validity_mask_metrics.json")
    for k, v in out.items():
        if k.endswith("_val"):
            log(k, f"{v['rmse_p2pl']:.4f} {v['ratio']:.4f} n={v['n_eval']}")


# ----------------------------------------------------------------------------------------------- report
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
FCOL = {f: PAL[i] for i, f in enumerate(FILTERS)}
FMARK = {"gauss": "o", "bilateral": "s", "jbf": "^", "median": "D", "guided": "v", "mls2": "P"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK2); ax.yaxis.label.set_color(INK2)


def load_val():
    rows = {}
    for f in SCR.glob("val_*.json"):
        d = json.loads(f.read_text())
        rows[(d["filter"], float(d["r"]))] = d
    return rows


def criteria_table(V):
    raw = V[("raw", 0.0)]
    j0 = raw["jig"]
    out = []
    for (name, r), d in sorted(V.items(), key=lambda kv: (FILTERS.index(kv[0][0]) if kv[0][0] in FILTERS else -1, kv[0][1])):
        if name == "raw":
            continue
        S = d["synthetic"]
        j = d["jig"]
        c = dict(
            C1_bias_product=S["S0_cad_noiseless"]["product"]["rms"], C1_bias_rim=S["S0_cad_noiseless"]["rim"]["rms"],
            C2_bend_extra=S["bend_extra_bias"]["temple"]["rms"],
            C3_jig_rms_increase=j["jig_p2pl_corr"]["rms"] - j0["jig_p2pl_corr"]["rms"],
            C3_edge_disp_change=j["edge_disp_mm"] - j0["edge_disp_mm"],
            C3_top_loss_change=j["top_height_loss_mm"] - j0["top_height_loss_mm"],
            C4_lp5_change_ratio=d["real_lp"]["lp5"]["lp_change_ratio"])
        ok = dict(C1=c["C1_bias_product"] <= CRIT["C1_synth_noiseless_bias_rms_product_mm"] and
                  c["C1_bias_rim"] <= CRIT["C1_synth_noiseless_bias_rms_rim_mm"],
                  C2=c["C2_bend_extra"] <= CRIT["C2_synth_bend_extra_bias_rms_mm"],
                  C3=c["C3_jig_rms_increase"] <= CRIT["C3_jig_resid_rms_increase_mm"] and
                  abs(c["C3_edge_disp_change"]) <= CRIT["C3_jig_edge_disp_change_mm"] and
                  c["C3_top_loss_change"] <= CRIT["C3_jig_top_height_loss_change_mm"],
                  C4=c["C4_lp5_change_ratio"] <= CRIT["C4_real_lp5_change_ratio"])
        eff = dict(real_product_rms_fixed_R12=d["real_lp"]["product_p2pl_rms_rawcorr_set"]["filt"],
                   real_product_rms_fixed_R12_raw=d["real_lp"]["product_p2pl_rms_rawcorr_set"]["raw"],
                   real_shift_interior_rms=d["real_shift"]["interior_gt2mm"]["rms"],
                   real_shift_product_rms=d["real_shift"]["product"]["rms"],
                   synth_shift_interior_S0=d["synthetic"]["filter_shift"]["S0_cad_noiseless"]["interior_gt2mm"]["rms"],
                   synth_shift_interior_SN=d["synthetic"]["filter_shift"]["SN_cad_noise"]["interior_gt2mm"]["rms"],
                   synth_SN_err_product=S["SN_cad_noise"]["product"]["rms"],
                   synth_SN_err_interior=S["SN_cad_noise"]["interior_gt2mm"]["rms"],
                   synth_noise_in_product=S["noise_in_normal_rms"]["product"]["rms"],
                   texture_gain=S["texture_retention"]["gain"], texture_lost_rms=S["texture_retention"]["lost_rms_mm"],
                   jig_edge_band_0_0p4_rms=j["dz_by_edge_dist"]["0.0-0.4"]["rms"],
                   jig_edge_band_0p4_1_rms=j["dz_by_edge_dist"]["0.4-1.0"]["rms"])
        out.append(dict(filter=name, r=r, values=c, pass_=ok, pass_all=all(ok.values()), effect=eff))
    return out


def fig_masks(ctx_like):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from evaluate import load_sets
    G = load_grid(); F = np.load(SCR / "flying.npz"); S = load_sets()
    Z = G["Z"]; IDX = G["IDX"]; pm = IDX >= 0
    valid = np.zeros(Z.shape, bool); valid[pm] = S["valid"][IDX[pm]]
    fl = F["flagged"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))
    im = ax[0].imshow(Z, cmap="gray_r", vmin=np.nanpercentile(Z, 1), vmax=np.nanpercentile(Z, 99), interpolation="nearest")
    plt.colorbar(im, ax=ax[0], fraction=0.03, label="z (mm, camera)")
    ax[0].set_title(f"복원된 깊이 영상 {Z.shape[0]}x{Z.shape[1]} (흰색 = 빈 픽셀, 채움 {pm.mean():.1%})", fontsize=10)
    ax[1].imshow(np.where(pm, 0.85, 1.0), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for m, col, lab in ((pm & ~valid & ~fl, PAL[1], "SOR+radius 만 제거"), (fl & ~valid, PAL[0], "둘 다 제거"),
                        (fl & valid, PAL[7], "깊이 불연속 검출만")):
        rr, cc = np.nonzero(m)
        ax[1].scatter(cc, rr, s=0.4, c=col, label=f"{lab} ({m.sum():,})", rasterized=True)
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8, markerscale=12, frameon=False)
    ax[1].set_title("혼합/비산 픽셀: 깊이 불연속 규칙 vs 기존 센서 유효 마스크", fontsize=10)
    for a in ax:
        a.set_xlabel("col (u)"); a.set_ylabel("row (v)")
    plt.tight_layout(); plt.savefig(OUT / "fig1_depth_and_masks.png", dpi=110); plt.close()


def fig_tradeoff(T, V):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for f in FILTERS:
        rows = [t for t in T if t["filter"] == f]
        rs = [t["r"] for t in rows]
        ax[0].plot(rs, [t["values"]["C1_bias_rim"] for t in rows], color=FCOL[f], marker=FMARK[f], ms=6, lw=2, label=f)
        ax[1].plot(rs, [t["effect"]["real_product_rms_fixed_R12"] for t in rows], color=FCOL[f], marker=FMARK[f], ms=6, lw=2, label=f)
        ax[2].plot(rs, [t["values"]["C4_lp5_change_ratio"] for t in rows], color=FCOL[f], marker=FMARK[f], ms=6, lw=2, label=f)
    ax[0].axhline(CRIT["C1_synth_noiseless_bias_rms_rim_mm"], color=INK2, ls="--", lw=1)
    ax[0].text(0.5, CRIT["C1_synth_noiseless_bias_rms_rim_mm"] * 1.12, "C1 기준 0.01 mm", fontsize=8, color=INK2)
    ax[0].set_yscale("log"); ax[0].set_title("[합성] 노이즈 없는 CAD 에 필터 적용 시 테두리 편향 RMS", fontsize=10)
    ax[0].set_ylabel("편향 RMS (mm, 법선)")
    raw = T[0]["effect"]["real_product_rms_fixed_R12_raw"]
    ax[1].axhline(raw, color=INK2, ls="--", lw=1); ax[1].text(0.5, raw * 1.04, f"원본 {raw:.4f}", fontsize=8, color=INK2)
    ax[1].axhline(0.1, color=PAL[7], ls=":", lw=1); ax[1].text(0.5, 0.102, "목표 0.1", fontsize=8, color=PAL[7])
    ax[1].set_yscale("log"); ax[1].set_title("[실측] R12 자세 고정, 전처리 PCD 의 제품 p2pl RMS\n(원본 대응점 집합, 전처리-측정 평가)", fontsize=10)
    ax[1].set_ylabel("RMS (mm)")
    ax[2].axhline(CRIT["C4_real_lp5_change_ratio"], color=INK2, ls="--", lw=1)
    ax[2].text(0.5, CRIT["C4_real_lp5_change_ratio"] * 1.12, "C4 기준 10%", fontsize=8, color=INK2)
    ax[2].set_yscale("log"); ax[2].set_title("[실측] >5 mm 파장 잔차 성분 변화율\nRMS(ΔLP)/RMS(LP), LP σ=0.94 mm", fontsize=10)
    from matplotlib.ticker import FuncFormatter
    for a in ax:
        a.set_xlabel("필터 반경 r (mm)"); _style(a)
        a.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax[0].legend(fontsize=8, frameon=False, ncol=2)
    plt.tight_layout(); plt.savefig(OUT / "fig2_filter_tradeoff.png", dpi=110); plt.close()


def fig_response(T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    fs = ("bilateral", "mls2", "median", "guided")
    fig, ax = plt.subplots(1, len(fs), figsize=(18, 4.4), sharey=True)
    for a, f in zip(ax, fs):
        rows = [t for t in T if t["filter"] == f]
        rs = [t["r"] for t in rows]
        a.plot(rs, [t["effect"]["real_shift_interior_rms"] for t in rows], color=PAL[0], marker="o", lw=2, label="실측 PCD")
        a.plot(rs, [t["effect"]["synth_shift_interior_S0"] for t in rows], color=PAL[1], marker="s", lw=2,
               label="[합성] CAD 만 (노이즈 0)")
        a.plot(rs, [t["effect"]["synth_shift_interior_SN"] for t in rows], color=PAL[2], marker="^", lw=2,
               label="[합성] CAD + 실측통계 노이즈")
        a.set_title(f"{f}: 측정점 이동량 RMS (제품 내부 >2 mm)", fontsize=10)
        a.set_xlabel("필터 반경 r (mm)"); _style(a)
    ax[0].set_ylabel("RMS((F(m) - m)·n) (mm)")
    ax[0].legend(fontsize=8, frameon=False)
    plt.tight_layout(); plt.savefig(OUT / "fig3_filter_response_test.png", dpi=110); plt.close()


def fig_diag(D, corr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    b = D["D1_incidence"]["bins"]
    cs = [x["cos_mean"] for x in b]
    ax[0].plot(cs, [x["rms_ray"] for x in b], color=PAL[0], marker="o", lw=2, label="광선 방향 RMS")
    ax[0].plot(cs, [x["rms_normal"] for x in b], color=PAL[1], marker="s", lw=2, label="법선 방향 RMS")
    for x in b:
        ax[0].annotate(f"n={x['n']}", (x["cos_mean"], x["rms_ray"]), fontsize=7, color=INK2, xytext=(3, 3), textcoords="offset points")
    ax[0].set_xlabel("|cos(입사각)|"); ax[0].set_ylabel("고역(σ=3 mm) 잔차 RMS (mm)")
    ax[0].set_title(f"[실측] 입사각 의존성: β={D['D1_incidence']['beta_rms_ray_vs_cos']:.2f}\n(β≈0 광선 노이즈, β≈1 법선 방향 형상)", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)
    ax[1].plot(corr["lag_mm"], corr["real"], color=PAL[0], lw=2, label="실측 제품 고역 잔차 (법선)")
    ax[1].plot(corr["lag_mm"], corr["synth"], color=PAL[1], lw=2, ls="--", label="[합성] surrogate 노이즈")
    ax[1].set_xlabel("lag (mm)"); ax[1].set_ylabel("자기상관"); ax[1].set_title("합성 노이즈 통계 일치 확인", fontsize=10)
    ax[1].legend(fontsize=8, frameon=False)
    c = D["D3_corr1d"]
    ax[2].plot(c["lag_mm"], c["product_interior_along_u"], color=PAL[0], lw=2, label="제품 내부, u(열) 방향")
    ax[2].plot(c["lag_mm"], c["product_interior_along_v"], color=PAL[1], lw=2, label="제품 내부, v(행) 방향")
    ax[2].plot(c["lag_mm"], c["jig_flat_along_u"], color=PAL[2], lw=2, ls="--", label="지그 평면, u 방향")
    ax[2].plot(c["lag_mm"], c["jig_flat_along_v"], color=PAL[3], lw=2, ls="--", label="지그 평면, v 방향")
    ax[2].set_xlabel("lag (mm)"); ax[2].set_ylabel("자기상관"); ax[2].set_title("[실측] 영상축 1D 자기상관 (주기 리플 탐지)", fontsize=10)
    ax[2].legend(fontsize=8, frameon=False)
    for a in ax:
        _style(a)
    plt.tight_layout(); plt.savefig(OUT / "fig4_noise_vs_texture_diagnostics.png", dpi=110); plt.close()


def fig_bias_maps(variants):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    ctx = Ctx(); syn = Synth(ctx)
    fig, ax = plt.subplots(1, len(variants), figsize=(6.2 * len(variants), 5.4))
    for a, (name, r) in zip(np.atleast_1d(ax), variants):
        Pt = img_xyz(syn.Z0, syn.RU, syn.RV)
        Pf = apply_filter(name, r, syn.Z0, syn.good, syn.RU, syn.RV)
        e = np.einsum("ijk,ijk->ij", Pf - Pt, syn.N)
        e = np.where(syn.prod_eval, e, np.nan)
        im = a.imshow(e, cmap="RdBu_r", vmin=-0.1, vmax=0.1, interpolation="nearest")
        a.set_title(f"[합성] {name} r={r} mm: 노이즈 없는 CAD 편향\n제품 RMS {np.sqrt(np.nanmean(e ** 2)):.4f} mm", fontsize=10)
        a.set_xticks([]); a.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.02, label="법선 편향 (mm)")
    plt.savefig(OUT / "fig5_synthetic_bias_maps.png", dpi=110, bbox_inches="tight"); plt.close()


def fig_registration(REG, base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    names = list(REG)
    fig, ax = plt.subplots(1, 2, figsize=(15, 0.6 * len(names) + 2.4), sharey=True)
    for a, k in zip(ax, ("product_val", "rim_val")):
        for i, n in enumerate(names):
            d = REG[n]
            for stage, col, dy in (("rigid", PAL[0], 0.12), ("nonrigid", PAL[1], -0.12)):
                if stage not in d:
                    continue
                pre = d[stage]["eval_preprocessed"][k]["rmse_p2pl"]; rw = d[stage]["eval_raw"][k]["rmse_p2pl"]
                a.plot([pre, rw], [i + dy, i + dy], color=GRID, lw=2, zorder=1)
                a.scatter([pre], [i + dy], color=col, s=50, zorder=2, label=f"{'강체' if stage == 'rigid' else 'N10'}: 전처리-측정 평가" if i == 0 else None)
                a.scatter([rw], [i + dy], facecolor="white", edgecolor=col, lw=1.6, s=50, zorder=3,
                          label=f"{'강체' if stage == 'rigid' else 'N10'}: 원본-측정 평가" if i == 0 else None)
        a.axvline(0.1, color=PAL[7], ls=":", lw=1)
        lab = {"raw_0.0": "원본 PCD (대조군)", "bilateral_1.0": "bilateral_1.0 (검증 실패, 참고)"}
        a.set_yticks(range(len(names))); a.set_yticklabels([lab.get(n, n + " (검증 통과)") for n in names], fontsize=8)
        a.set_xlabel(f"{k} RMSE p2pl (mm)"); a.set_title(k, fontsize=10); _style(a)
    ax[0].legend(fontsize=8, frameon=False, loc="lower left")
    plt.tight_layout(); plt.savefig(OUT / "fig6_registration_on_preprocessed.png", dpi=110); plt.close()


def stage_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    from common import verify_inputs
    from expt import EXP_DIR
    V = load_val()
    T = criteria_table(V)
    grid = json.loads((OUT / "grid.json").read_text())
    fly = json.loads((OUT / "flying_pixels.json").read_text())
    D = json.loads((OUT / "diagnostics_noise_vs_texture.json").read_text())
    corr = json.loads((OUT / "synthetic_noise_corr_check.json").read_text())
    REG = {}
    for f in sorted(OUT.glob("register_*.json")):
        d = json.loads(f.read_text())
        REG[f"{d['filter']}_{d['r']}"] = d
    base = {}
    for e in ("R12_piecewise_tukey_multistart", "N10_ffd3d_h5_b1_m100_mu0.05"):
        m = json.loads((EXP_DIR / e / "record.json").read_text())["metrics"]
        base[e] = msub(m)
    fig_masks(None); fig_tradeoff(T, V); fig_response(T); fig_diag(D, corr)
    if REG:
        order = sorted(REG, key=lambda k: (k != "raw_0.0", k))
        fig_registration({k: REG[k] for k in order}, base)
    if not (OUT / "fig5_synthetic_bias_maps.png").exists():
        fig_bias_maps([("bilateral", 0.5), ("bilateral", 1.0), ("mls2", 1.0)])
    # 필터 응답 기반 '필터로 제거 가능한 노이즈' 상한: 가설 H_noise(실측 = CAD형 표면 + 실측 고역 잔차 스펙트럼의 노이즈)에서
    # 노이즈 기인 이동량 = sqrt(SN² − S0²) (σ_n = 실측 고역 법선 RMS 일 때). 실측 이동량 전부를 노이즈로 돌려도
    # σ_r <= σ_n · real_shift / sqrt(SN² − S0²)  (제품 내부 >2 mm). 가장 엄격한(최소) 값이 상한.
    sig_n = D["noise_stats"]["prod_hp3_normal_rms"]
    nb = []
    for t in T:
        e = t["effect"]
        sn = np.sqrt(max(e["synth_shift_interior_SN"] ** 2 - e["synth_shift_interior_S0"] ** 2, 1e-12))
        nb.append(dict(filter=t["filter"], r=t["r"], real_shift=e["real_shift_interior_rms"], synth_noise_shift=float(sn),
                       sigma_upper_bound_mm=float(sig_n * e["real_shift_interior_rms"] / sn)))
    best = min(nb, key=lambda x: x["sigma_upper_bound_mm"])
    noise_bound = dict(sigma_hp_residual_normal_mm=sig_n, per_filter=nb, tightest=best,
                       variance_fraction_upper_bound=float((best["sigma_upper_bound_mm"] / sig_n) ** 2))
    FEAT = json.loads((OUT / "diagnostics_features.json").read_text())
    ALT = json.loads((OUT / "alt_validity_mask_metrics.json").read_text()) if (OUT / "alt_validity_mask_metrics.json").exists() else None
    summ = dict(key="preprocess", inputs=verify_inputs(), grid=grid, flying_pixels=fly, criteria_predeclared=CRIT,
                filterable_noise_upper_bound=noise_bound, diagnostics_features=FEAT, alt_validity_mask_metrics=ALT,
                filter_params=dict(scales_mm=SCALES, gauss_sigma="r/2", bilateral_sigma_r_mm=SIG_R_BIL,
                                   jbf=dict(guide="gauss r/2 (>=0.5)", sigma_r_mm=SIG_R_JBF), guided_eps_mm2=EPS_GUIDED,
                                   mls2="3D radius r, Gaussian h=r/2, PCA normal + quadric height, move along normal",
                                   support="valid & not flagged (depth-discontinuity) pixels; flagged pixels left unchanged"),
                filter_table=T, passing=[f"{t['filter']}_{t['r']}" for t in T if t["pass_all"]],
                raw_validation=V[("raw", 0.0)], diagnostics=D, registration=REG, baselines_recorded=base)
    rr = REG.get("raw_0.0", {})
    summ["evaluation_labels"] = dict(
        eval_preprocessed="전처리-측정 평가: metrics(P', SETS, T', scenes') — 측정 좌표 자체가 바뀐 값 (평활 효과 포함)",
        eval_raw="원본-측정 평가: P' 로 적합한 T'/변형으로 metrics(P_raw, ...) — 정합 자체의 이득만")
    summ["conclusions"] = [
        "검증 통과 필터(guided r0.5-3, mls2 r0.5)로 정합해도 원본-측정 평가는 변화 없음 (RMSE -0.0004~+0.0002 mm, 비율 -0.0013~+0.0009); "
        "전처리-측정 평가 개선도 N10 제품 val 최대 -0.0011 mm (0.1265->0.1254), 비율 +0.003",
        "노이즈를 줄이는 필터(gauss/bilateral/jbf/median r>=0.5, mls2 r>=1)는 노이즈 없는 합성 CAD 에서 편향 >= 0.019 mm(테두리 >= 0.025) — 사전기준 C1 실패",
        f"필터 응답 시험: 실측 고역잔차 스펙트럼의 필터 제거 가능 노이즈 σ <= {best['sigma_upper_bound_mm']:.4f} mm "
        f"(고역 {sig_n:.4f} mm 분산의 {100 * noise_bound['variance_fraction_upper_bound']:.1f}% 이하)",
        "픽셀 노이즈(2차 차분, 강건): 제품 3.6-4.5 µm, 지그 0.3-0.5 µm; 고역 잔차는 CAD 특징 0.3 mm 이내 0.141 vs >5 mm 0.058 mm",
        "깊이 불연속 혼합/고립 픽셀 1750 (0.25%); SOR+radius 22661 중 20918 은 불연속이 아닌 모서리점 (제품 제거점 55% 가 CAD 0.3 mm 이내)",
    ]
    summ["proven_vs_hypothesis"] = dict(
        proven=["격자 복원(1점/픽셀, 광선 잔차 0.0015 px)", "혼합 픽셀 0.25%, SOR 은 모서리 제거 필터로 작동",
                "픽셀 노이즈 µm 수준", "유효 노이즈 감소 필터는 CAD 형상 편향 >= 0.019 mm (합성)",
                "필터 제거 가능 노이즈 상한 σ<=0.022 mm", "통과 필터의 정합 이득 없음 (원본-측정 평가)",
                "고역 잔차가 CAD 특징 근처 집중"],
        hypothesis=["정체 주원인 = 특징 수준 실제-CAD 형상 차이 또는 mm-cm 스케일의 매끄러운 계통 센서 편향 (반복 촬영/독립 기준 측정 필요)",
                    "β=1.27 은 법선 방향 형상 편차 쪽을 지지하나 입사각 의존 센서 오차와 구분 불가",
                    "지그 잔차 0.142 mm 장파장 성분의 원인(지그 가공 vs 카메라) 미확인"])
    summ["raw_control_check"] = dict(rigid_val=rr.get("rigid", {}).get("eval_raw", {}).get("product_val"),
                                     nonrigid_val=rr.get("nonrigid", {}).get("eval_raw", {}).get("product_val"),
                                     recorded_R12_val=base["R12_piecewise_tukey_multistart"]["product_val"],
                                     recorded_N10_val=base["N10_ffd3d_h5_b1_m100_mu0.05"]["product_val"])
    jdump(summ, OUT / "summary.json")
    log("report written; passing:", summ["passing"])
    return summ


STAGES = {"grid": stage_grid, "flying": stage_flying, "render": stage_render, "filters": stage_filters,
          "validate": stage_validate, "diag2": stage_diag2, "register": stage_register, "altmask": stage_altmask,
          "report": stage_report}

if __name__ == "__main__":
    sel = sys.argv[1:2] if sys.argv[1:2] == ["register"] else sys.argv[1:]  # register 는 뒤 인자를 변형 목록으로 사용
    for st in sel:
        t0 = time.time()
        STAGES[st]()
        log(f"stage {st} done in {time.time() - t0:.1f}s")
