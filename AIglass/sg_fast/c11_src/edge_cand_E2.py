"""F007 모서리 전처리 후보 E2 — 에지 보존 순방향 모델(KERN5_ea) 기반 면내 Landweber 디블러 (곡률 증거 게이트·잔차 보존형).

사양: results/edge_prep/v4/analysis/design.md §4 E2, design_result.json candidates[1] (id=E2). 채택 기준: CRIT_V2['deblur'] (고정).

철칙
  - 후보 알고리즘 경로(algorithm/prepare/apply)는 get_inputs() 키만 쓴다: Zraw(역산 대상), Zin(출력 기준), P_raw/P_in(광선 이동).
    CAD·라벨(eval_*)·정합 자세·잔차는 쓰지 않는다. 합성에서는 Zraw = Zin = Zm.
  - 파라미터 선택: 합성(eval_synth)으로 K·s0·c 범위를 좁히고, 최종 cfg 는 R12 고정 product dev 절단 손실로 고른다. val 은 보고만.
  - 점 삭제 없음, 광선 방향 이동만 (points_from_depth).

사양과 다른 점 (이유는 README.md 에 기록)
  - 축 순서: 사양 문구는 B = B_v·B_u 이지만 '(edge_analysis_v4.blur_ea 와 같은 정의)' 를 우선했다. blur_ea 는 axis 0(행 = v) 먼저,
    axis 1(열 = u) 나중이다 → B = B_1·B_0. 둘째 축의 단차 마스크는 첫 축 결과(B_0 y)로 정한다(blur_ea 와 같음). 그래서 B·y ≡ blur_ea(y).
  - σ_ρ 하한 1e-5 mm (무잡음 S0/SE 에서 MAD = 0 으로 나눔 방지).

사용 (src 에서): SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python edge_cand_E2.py [verify synth dev robust final diag diag_real plot report | all]
"""
from __future__ import annotations

import hashlib
import json
import sys
import time

import numpy as np
import scipy.sparse as sp
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage
from scipy.sparse.csgraph import connected_components

import edge_harness as H
from common import save_json

ID = "E2"
OUT = H.OUTROOT / ID
OUT.mkdir(parents=True, exist_ok=True)
KERN5 = H.KERN5_V4 / H.KERN5_V4.sum()
GRID_K = (1, 2, 3, 5, 8)
GRID_S0 = (2, 3, 5)
GRID_C = (0.05, 0.10, 0.20)
THRS = (0.3, 0.5, 1.0)
DEFAULT = dict(K=3, s0=3.0, c=0.10, thr=0.5, base="a")
SIG_FLOOR = 1e-5
COND = ("S0", "SE", "SEN")


# ============================================================================ CAD-free 구성 요소 (get_inputs() 키만 사용)
def _shift(A, di, dj, fill):
    out = np.full_like(A, fill)
    Hh, Ww = A.shape[:2]
    out[max(0, -di):Hh - max(0, di), max(0, -dj):Ww - max(0, dj)] = A[max(0, di):Hh - max(0, -di), max(0, dj):Ww - max(0, -dj)]
    return out


def axis_operator(A, vid, N, k, thr, axis):
    """축 하나의 에지 보존 평활 행렬 (N×N, 유효 픽셀만). 행 i 의 j 번째 가중 = k_j·1[유효(i+j) ∧ |A_{i+j} − A_i| < thr], 행 합 정규화.
    반환: (행렬, 행별 같은 면 유효 이웃 수(중심 제외))."""
    r = len(k) // 2
    rows, cols, vals = [], [], []
    for j, w in zip(range(-r, r + 1), k):
        di, dj = (j, 0) if axis == 0 else (0, j)
        As = _shift(A, di, dj, np.nan)
        Vs = _shift(vid, di, dj, -1)
        with np.errstate(invalid="ignore"):
            ok = (vid >= 0) & (Vs >= 0) & np.isfinite(As) & (np.abs(As - A) < thr)
        rows.append(vid[ok]); cols.append(Vs[ok]); vals.append(np.full(int(ok.sum()), w))
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    B = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    rs = np.asarray(B.sum(1)).ravel()
    B = sp.diags(1.0 / rs) @ B
    nnb = np.diff(B.indptr) - 1
    return B.tocsr(), nnb


def build_operator(y, k=KERN5, thr=0.5):
    """B = B_1·B_0 (blur_ea 와 같은 순서·마스크). 마스크는 y 로 고정 → 선형 연산자."""
    M = np.isfinite(y)
    N = int(M.sum())
    vid = np.full(y.shape, -1, np.int64)
    vid[M] = np.arange(N)
    zr = float(np.median(y[M]))
    A0 = np.where(M, y - zr, np.nan)
    B0, nb0 = axis_operator(A0, vid, N, k, thr, 0)
    A1 = np.full(y.shape, np.nan)
    A1[M] = B0 @ A0[M]
    B1, nb1 = axis_operator(A1, vid, N, k, thr, 1)
    B = (B1 @ B0).tocsr()
    return dict(M=M, N=N, vid=vid, zr=zr, B=B, BT=B.T.tocsr(), nb0=nb0, nb1=nb1)


def sigma_max(B, BT, iters=20, seed=0):
    v = np.random.default_rng(seed).normal(size=B.shape[1])
    v /= np.linalg.norm(v)
    s = 0.0
    for _ in range(iters):
        u = BT @ (B @ v)
        s = float(np.sqrt(np.linalg.norm(u)))  # ||BᵀB v|| → σ_max²
        v = u / np.linalg.norm(u)
    return s


def landweber(op, yv, Ks):
    """x₀ = y, x_{k+1} = x_k + β Bᵀ(y − B x_k), β = 1/σ_max². 반환 {K: x_K}."""
    B, BT = op["B"], op["BT"]
    beta = 1.0 / op["sigma_max"] ** 2
    x = yv.copy()
    out = {0: x.copy()}
    for it in range(1, max(Ks) + 1):
        x = x + beta * (BT @ (yv - B @ x))
        if it in Ks:
            out[it] = x.copy()
    return out


def depth_components(y, jt=0.5):
    """깊이 연속 성분 C: 4-이웃 |Δz| ≤ jt 간선 (빈 픽셀 = -1)."""
    M = np.isfinite(y)
    N = int(M.sum())
    vid = np.full(y.shape, -1, np.int64)
    vid[M] = np.arange(N)
    rr, cc = [], []
    for di, dj in ((1, 0), (0, 1)):
        Vs = _shift(vid, di, dj, -1)
        Ys = _shift(y, di, dj, np.nan)
        with np.errstate(invalid="ignore"):
            ok = (vid >= 0) & (Vs >= 0) & (np.abs(Ys - y) <= jt)
        rr.append(vid[ok]); cc.append(Vs[ok])
    G = sp.csr_matrix((np.ones(sum(len(a) for a in rr)), (np.concatenate(rr), np.concatenate(cc))), shape=(N, N))
    _, lab = connected_components(G, directed=False)
    C = np.full(y.shape, -1, np.int64)
    C[M] = lab
    return C


def roughness(y, C, win=9, chunk=48):
    """재질 거칠기 R̂ = 1.4826·median_{9×9, 같은 C}|ℓ|, ℓ = y − mean4(y) (4-이웃 모두 유효·|Δz| < 0.5 인 픽셀만)."""
    M = np.isfinite(y)
    nb = [_shift(y, di, dj, np.nan) for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1))]
    with np.errstate(invalid="ignore"):
        okl = M.copy()
        for Yn in nb:
            okl &= np.isfinite(Yn) & (np.abs(Yn - y) < 0.5)
        ell = np.where(okl, y - (nb[0] + nb[1] + nb[2] + nb[3]) / 4.0, np.nan)
    L = np.abs(ell)
    p = win // 2
    Lp = np.pad(L, p, constant_values=np.nan)
    Cp = np.pad(C, p, constant_values=-2)
    R = np.full(y.shape, np.nan)
    Hh = y.shape[0]
    for r0 in range(0, Hh, chunk):
        r1 = min(Hh, r0 + chunk)
        Lw = sliding_window_view(Lp[r0:r1 + 2 * p], (win, win))
        Cw = sliding_window_view(Cp[r0:r1 + 2 * p], (win, win))
        cen = C[r0:r1][:, :, None, None]
        V = np.where(Cw == cen, Lw, np.nan).reshape(r1 - r0, y.shape[1], -1)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                R[r0:r1] = 1.4826 * np.nanmedian(V, axis=-1)
    R[~M] = np.nan
    return R


def otsu(v, bins=256):
    v = v[np.isfinite(v)]
    h, e = np.histogram(v, bins=bins)
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    sb = w0 * w1 * (m0 - m1) ** 2
    return float(c[np.argmax(sb)])


def material_class(y, C):
    """R̂ 이진 재질 맵 (True = 거침 = '제품형'). R̂ 미정의 픽셀은 가장 가까운 정의 픽셀의 값을 쓴다."""
    M = np.isfinite(y)
    R = roughness(y, C)
    lr = np.log10(np.maximum(R, 1e-9))
    tR = otsu(lr[M & np.isfinite(R)])
    cls = lr >= tR
    und = M & ~np.isfinite(R)
    if und.any():
        _, (ii, jj) = ndimage.distance_transform_edt(~np.isfinite(R), return_indices=True)
        cls[und] = cls[ii[und], jj[und]]
    cls[~M] = False
    return cls, R, tR


def prepare(y, k=KERN5, thr=0.5, Ks=GRID_K):
    """측정 깊이 y (Zraw) 에서 Landweber 증분과 곡률 증거 맵을 만든다 (cfg 공통 부분)."""
    t0 = time.time()
    op = build_operator(y, k, thr)
    op["sigma_max"] = sigma_max(op["B"], op["BT"], 20)
    M, vid = op["M"], op["vid"]
    yv = y[M] - op["zr"]
    xs = landweber(op, yv, tuple(Ks))
    By = op["B"] @ yv
    rho = np.full(y.shape, np.nan)
    rho[M] = yv - By
    num = ndimage.uniform_filter(np.where(M, rho, 0.0), 3, mode="constant")
    den = ndimage.uniform_filter(M.astype(float), 3, mode="constant")
    rbar = np.where(M, num / np.maximum(den, 1e-12), np.nan)
    C = depth_components(y, 0.5)
    cls, R, tR = material_class(y, C)
    sig = {}
    s = np.full(y.shape, np.nan)
    for nm, m in (("rough", M & cls), ("smooth", M & ~cls)):
        v = rbar[m]
        sg = 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else SIG_FLOOR
        sig[nm] = max(sg, SIG_FLOOR)
        s[m] = np.abs(rbar[m]) / sig[nm]
    nbok = np.zeros(y.shape, bool)
    nbok[M] = (op["nb0"] >= 3) & (op["nb1"] >= 3)
    delta = {K: np.where(M, 0.0, np.nan) for K in Ks}
    for K in Ks:
        delta[K][M] = xs[K] - yv
    info = dict(sigma_max=op["sigma_max"], beta=1.0 / op["sigma_max"] ** 2, sigma_rho=sig, t_R_log10=tR,
                frac_rough=float(cls[M].mean()), frac_nb_ok=float(nbok[M].mean()), N=op["N"], thr=thr,
                kernel=[float(a) for a in k], secs=time.time() - t0)
    return dict(M=M, delta=delta, s=s, nbok=nbok, info=info)


def apply_cfg(pp, K, s0, c):
    """δ' = w·clip(δ, −c, c), w = clip((s − s0)/s0, 0, 1), 같은 면 유효 이웃 < 3 (한 축이라도) 이면 w = 0."""
    M = pp["M"]
    w = np.clip((pp["s"] - s0) / s0, 0.0, 1.0)
    w = np.where(pp["nbok"] & M, w, 0.0)
    d = np.where(M, w * np.clip(pp["delta"][K], -c, c), 0.0)
    return d, w


_PC = {}


def _key(y, k, thr):
    return (hashlib.sha1(np.ascontiguousarray(y).tobytes()).hexdigest(), tuple(np.round(k, 6)), float(thr))


def prepared(y, k=KERN5, thr=0.5):
    key = _key(y, k, thr)
    if key not in _PC:
        if len(_PC) > 6:
            _PC.pop(next(iter(_PC)))
        _PC[key] = prepare(y, k, thr)
    return _PC[key]


def algorithm(Zmeas, inputs, K=3, s0=3.0, c=0.10, thr=0.5, base="a"):
    """하네스 규약 algorithm(Zmeas, inputs) → 깊이 영상. inputs 는 get_inputs() 와 같은 키만 쓴다 (Zraw, Zin).
    출력 (a) z' = Zin + δ', (b) z' = Zraw + δ'. 빈 픽셀 NaN."""
    y = inputs["Zraw"]
    pp = prepared(y, KERN5, thr)
    d, _ = apply_cfg(pp, K, s0, c)
    zb = inputs["Zin"] if base == "a" else inputs["Zraw"]
    return np.where(pp["M"], zb + d, np.nan)


def candidate_points(cfg, inputs=None):
    """실측 후보 PCD: points_from_depth (광선 방향 이동). (a) 기준 P_in, (b) 기준 P_raw."""
    inp = inputs or H.get_inputs()
    Z = algorithm(inp["Zraw"], inp, cfg["K"], cfg["s0"], cfg["c"], cfg["thr"], cfg["base"])
    Pb = inp["P_in"] if cfg["base"] == "a" else inp["P_raw"]
    return H.points_from_depth(Z, Pb)


def cfg_name(cfg):
    return f"K{cfg['K']}_s{cfg['s0']:g}_c{cfg['c']:g}_t{cfg['thr']:g}_{cfg['base']}"


# ============================================================================ 평가 단계 (평가 전용: 하네스 함수만 호출)
def _syn_summary(o):
    v = o["verdict"]
    r = dict(pass_synthetic=v["pass_synthetic"], SE_band_cand=v["clean_band_rms"], SE_ratio=v["clean_ratio"],
             SE_band_input=o["SE"]["product"]["band"]["input"]["rms"],
             S0_band_cand=v["s0_band_rms"], SEN_band_ratio=v["band_ratio"],
             SEN_worst_bin_delta=v["nonharm_SEN"]["worst_bin_delta"], SEN_interior_delta=v["nonharm_SEN"]["interior_delta"],
             SEN_nonharm_ok=v["nonharm_SEN"]["ok"], clean_ok=v["clean_ok"], s0_guard_ok=v["s0_guard_ok"], band_ok=v["band_ok"],
             SEN_band_input=o["SEN"]["product"]["band"]["input"]["rms"], SEN_band_cand=o["SEN"]["product"]["band"]["cand"]["rms"],
             moves={cd: o[cd]["moves"] for cd in COND if cd in o})
    return r


def run_synth_cfg(cfg, conds=COND):
    alg = lambda Zm, inp: algorithm(Zm, inp, cfg["K"], cfg["s0"], cfg["c"], cfg["thr"], cfg["base"])
    return H.eval_synth(alg, conds=conds, cand_class="deblur")


def stage_verify():
    """연산자 정의 검증: B·y ≡ blur_ea(y) (실측·합성 SE), σ_max, 시간."""
    inp = H.get_inputs()
    rep = {}
    syn = H.Synth(5)
    for nm, y in (("real_Zraw", inp["Zraw"]), ("synth_SE", syn.measure("SE")), ("synth_Ztrue", syn.Ztrue)):
        t0 = time.time()
        op = build_operator(y, KERN5, 0.5)
        tb = time.time() - t0
        op["sigma_max"] = sigma_max(op["B"], op["BT"], 20)
        M = op["M"]
        By = np.full(y.shape, np.nan); By[M] = op["B"] @ (y[M] - op["zr"]) + op["zr"]
        ref = H.blur_ea(y, M, KERN5, 0.5)
        dd = np.abs(By - ref)[M]
        rep[nm] = dict(N=op["N"], nnz=int(op["B"].nnz), build_secs=tb, sigma_max=op["sigma_max"],
                       max_abs_diff_vs_blur_ea=float(np.nanmax(dd)), frac_nb_ok=float(((op["nb0"] >= 3) & (op["nb1"] >= 3)).mean()))
        print(nm, rep[nm], flush=True)
    t0 = time.time()
    pp = prepare(inp["Zraw"], KERN5, 0.5)
    rep["real_prepare"] = pp["info"]
    for K in GRID_K:
        d = pp["delta"][K][pp["M"]]
        rep["real_prepare"][f"delta_K{K}_abs_p50_p99_max"] = [float(np.percentile(np.abs(d), 50)), float(np.percentile(np.abs(d), 99)),
                                                             float(np.abs(d).max())]
    for s0 in GRID_S0:
        rep["real_prepare"][f"frac_gate_open_s0_{s0}"] = float(np.mean((pp["s"] > s0)[pp["M"]] & pp["nbok"][pp["M"]]))
    print("prepare", time.time() - t0, json.dumps(rep["real_prepare"], default=float), flush=True)
    save_json(rep, OUT / "verify.json")
    return rep


def stage_synth():
    """합성 K × s0 × c 격자 (thr = 0.5, 출력 기준은 합성에서 a ≡ b). CRIT_V2['deblur'] 판정."""
    rows = []
    t0 = time.time()
    for K in GRID_K:
        for s0 in GRID_S0:
            for c in GRID_C:
                cfg = dict(DEFAULT, K=K, s0=float(s0), c=c)
                o = run_synth_cfg(cfg)
                r = dict(cfg=cfg, name=cfg_name(cfg), **_syn_summary(o))
                rows.append(r)
                print(f"[synth {time.time() - t0:.0f}s] {r['name']} pass={r['pass_synthetic']} SE {r['SE_band_cand']:.4f}/"
                      f"{r['SE_ratio']:.3f} S0 {r['S0_band_cand']:.4f} SEN ratio {r['SEN_band_ratio']:.3f} "
                      f"worst {r['SEN_worst_bin_delta']:+.4f} int {r['SEN_interior_delta']:+.4f}", flush=True)
    # 입력(무보정) 기준값: 같은 하네스로 항등 알고리즘
    o0 = H.eval_synth(lambda Zm, inp: Zm.copy(), conds=COND, cand_class="deblur")
    ident = dict(SE_band_input=o0["SE"]["product"]["band"]["input"]["rms"], S0_band_input=o0["S0"]["product"]["band"]["input"]["rms"],
                 SEN_band_input=o0["SEN"]["product"]["band"]["input"]["rms"], info=o0["info"],
                 bins={cd: {rn: {b: dict(input=v["input"]["rms"], n=v["input"]["n"]) for b, v in o0[cd][rn].items()}
                            for rn in ("product", "jig")} for cd in COND})
    out = dict(grid=rows, identity=ident, n_pass=int(sum(r["pass_synthetic"] for r in rows)))
    save_json(out, OUT / "synth_grid.json")
    print("n_pass", out["n_pass"], flush=True)
    return out


def dev_loss(o):
    return o["cand"]["product_dev"]["loss_trunc"]


def stage_dev():
    """실측 선택: 합성 통과 cfg (없으면 전체, 참고용) × 출력 기준 (a)/(b) → R12 고정 product dev 절단 손실. val 미사용."""
    sg = json.loads((OUT / "synth_grid.json").read_text())
    flags = {r["name"]: r for r in sg["grid"]}
    passing = [r["name"] for r in sg["grid"] if r["pass_synthetic"]]
    # 합성 통과가 없으면 (사전 기준상 후보 실패) 참고용 풀 = 합성 안전 조건(SEN 무해 + S0 가드)만 만족하는 cfg
    safe = [r["name"] for r in sg["grid"] if r["SEN_nonharm_ok"] and r["s0_guard_ok"]]
    pool_names = passing if passing else safe
    pool_kind = ("synthetic_pass" if passing else
                 "reference_only: 합성 통과 0 → SEN 무해·S0 가드 만족 cfg 중 dev 최소 (사전 기준 불통과, 채택 아님)")
    inp = H.get_inputs()
    rows = []
    t0 = time.time()
    base_dev = None
    for r0 in sg["grid"]:  # 전체 격자를 실측 dev 로 기록 (선택은 pool 안에서만)
        for base in ("a", "b"):
            cfg = dict(r0["cfg"], base=base)
            P = candidate_points(cfg, inp)
            o = H.eval_fixed(P, "R12")
            base_dev = o["input"]["product_dev"]["loss_trunc"]
            rows.append(dict(cfg=cfg, name=cfg_name(cfg), synth_name=r0["name"], in_pool=r0["name"] in pool_names,
                             pass_synthetic=r0["pass_synthetic"], dev_loss=dev_loss(o), dev_loss_input=base_dev,
                             dev_rmse=o["cand"]["product_dev"]["rmse"], dev_ratio=o["cand"]["product_dev"]["ratio"],
                             dev_rmse_input=o["input"]["product_dev"]["rmse"], dev_ratio_input=o["input"]["product_dev"]["ratio"],
                             rim_dev_loss=o["cand"]["rim_dev"]["loss_trunc"], rim_dev_loss_input=o["input"]["rim_dev"]["loss_trunc"],
                             max_move_mm=float(np.max(np.linalg.norm(P - inp["P_in"], axis=1))),
                             n_moved=int((np.linalg.norm(P - inp["P_in"], axis=1) > 1e-3).sum())))
            print(f"[dev {time.time() - t0:.0f}s] {rows[-1]['name']} pool={rows[-1]['in_pool']} dev_loss {rows[-1]['dev_loss']:.6f} "
                  f"(input {base_dev:.6f})", flush=True)
    pool_rows = [r for r in rows if r["in_pool"]]
    best = min(pool_rows, key=lambda r: r["dev_loss"])
    best_any = min(rows, key=lambda r: r["dev_loss"])
    out = dict(pool=pool_kind, n_pool_cfg=len(pool_names), rows=rows, selected=best, best_over_all_grid=best_any,
               dev_loss_input=base_dev, n_rows_dev_decrease=int(sum(r["dev_loss"] < base_dev for r in rows)))
    save_json(out, OUT / "dev_grid.json")
    print("selected", best["name"], best["dev_loss"], "input", base_dev, flush=True)
    return out


class _SynthThr(H.Synth):
    """[강건성 전용] 합성 순방향 변형: 에지 보존 임계 thr 또는 커널 교체 (하네스 파일은 바꾸지 않고 실행 중 하위 클래스로 대체)."""
    THR = 0.5
    KER = None

    def measure(self, cond="SEN"):
        k = self.k if self.KER is None else self.KER
        if cond == "SE":
            return H.blur_ea(self.Ztrue, self.M, k, thr=self.THR)
        if cond == "SEN":
            return H.blur_ea(self.Ztrue + self.noise_z, self.M, k, thr=self.THR)
        return super().measure(cond)


def _gauss_kernel(sig=2.0, rad=6):
    x = np.arange(-rad, rad + 1)
    g = np.exp(-0.5 * (x / sig) ** 2)
    return g / g.sum()


def stage_robust():
    """강건성: (i) 알고리즘 thr 0.3/0.5/1.0, (ii) 합성 순방향 thr 0.3/0.5/1.0 (알고리즘 thr 고정), (iii) gauss σ2 에지 보존 순방향(보고)."""
    dv = json.loads((OUT / "dev_grid.json").read_text())
    sel = dv["selected"]["cfg"]
    inp = H.get_inputs()
    res = dict(selected=sel, alg_thr={}, synth_thr={}, synth_gauss2={})
    for thr in THRS:
        cfg = dict(sel, thr=thr)
        o = run_synth_cfg(cfg)
        P = candidate_points(cfg, inp)
        f = H.eval_fixed(P, "R12")
        j = H.eval_jig(P, one_sided=True)
        res["alg_thr"][f"{thr:g}"] = dict(synth=_syn_summary(o), dev_loss=dev_loss(f), dev_loss_input=f["input"]["product_dev"]["loss_trunc"],
                                         dev_decrease=bool(dev_loss(f) < f["input"]["product_dev"]["loss_trunc"]),
                                         jig_pass=j["verdict"]["pass"])
        print("alg_thr", thr, res["alg_thr"][f"{thr:g}"]["synth"]["pass_synthetic"], res["alg_thr"][f"{thr:g}"]["dev_loss"], flush=True)
    orig = H.Synth
    try:
        for thr in THRS:
            _SynthThr.THR, _SynthThr.KER = thr, None
            H.Synth = _SynthThr
            o = run_synth_cfg(sel)
            res["synth_thr"][f"{thr:g}"] = _syn_summary(o)
            print("synth_thr", thr, res["synth_thr"][f"{thr:g}"]["pass_synthetic"], flush=True)
        _SynthThr.THR, _SynthThr.KER = 0.5, _gauss_kernel(2.0, 6)
        H.Synth = _SynthThr
        o = run_synth_cfg(sel)
        res["synth_gauss2"] = _syn_summary(o)
        print("synth_gauss2", res["synth_gauss2"]["pass_synthetic"], flush=True)
    finally:
        H.Synth = orig
        _SynthThr.THR, _SynthThr.KER = 0.5, None
    v_alg = [r["synth"]["pass_synthetic"] for r in res["alg_thr"].values()]
    v_syn = [r["pass_synthetic"] for r in res["synth_thr"].values()]
    res["invariant_alg_thr_synth_verdict"] = bool(len(set(v_alg)) == 1)
    res["invariant_alg_thr_dev_decrease"] = bool(len(set(r["dev_decrease"] for r in res["alg_thr"].values())) == 1)
    res["invariant_synth_thr_verdict"] = bool(len(set(v_syn)) == 1)
    save_json(res, OUT / "robust.json")
    return res


def _dev_bins(P, model="R12"):
    """[평가 전용] dev 경계 거리 구간 지표 (하네스 eval_fixed 는 val 구간만 준다). 선택에는 쓰지 않는다(보고)."""
    from evaluate import load_sets, residuals
    D = H._prep_load()
    S = load_sets()
    sc, T = H._scenes(model)
    out = {}
    for tag, PP in (("input", D["P_in"]), ("cand", P)):
        R = residuals(PP, S, T, sc, "product")
        idx = R["idx"]
        db = D["eval_DB"][D["row"][idx], D["col"][idx]]
        sp_ = S["split"][idx]
        o = {}
        for lo, hi in zip(H.DBINS[:-1], H.DBINS[1:]):
            o[f"product_dev|d{lo:g}-{hi:g}"] = H._fstats(R["p2pl"], R["p2s"], (sp_ == 0) & (db >= lo) & (db < hi))
        o["product_dev|band"] = H._fstats(R["p2pl"], R["p2s"], (sp_ == 0) & (db < H.BAND_MM))
        out[tag] = o
    return out


def stage_final():
    dv = json.loads((OUT / "dev_grid.json").read_text())
    sg = json.loads((OUT / "synth_grid.json").read_text())
    sel = dv["selected"]["cfg"]
    name = f"edge_E2_{cfg_name(sel)}"
    inp = H.get_inputs()
    P = candidate_points(sel, inp)
    pp = prepared(inp["Zraw"], KERN5, sel["thr"])
    d, w = apply_cfg(pp, sel["K"], sel["s0"], sel["c"])
    M = pp["M"]
    syn = run_synth_cfg(sel)
    fr = H.eval_fixed(P, "R12")
    fy = H.eval_fixed(P, "Y3")
    jg = H.eval_jig(P, one_sided=True)
    dbr = _dev_bins(P, "R12")
    meta = dict(candidate=ID, cfg=sel, algorithm="edge-aware KERN5 Landweber deblur, curvature-evidence gate, residual-preserving",
                prepare_info=pp["info"], selection="synthetic CRIT_V2 deblur pass -> R12 fixed product dev loss_trunc (val unused)",
                synthetic_pass=syn["verdict"]["pass_synthetic"])
    f = H.save_candidate(name, P, meta)
    moves = dict(frac_gate_open=float((w[M] > 0).mean()), frac_moved_gt_1um=float((np.abs(d[M]) > 1e-3).mean()),
                 abs_move_p50_p99_max=[float(np.percentile(np.abs(d[M]), 50)), float(np.percentile(np.abs(d[M]), 99)),
                                      float(np.abs(d[M]).max())], sigma_rho=pp["info"]["sigma_rho"])
    # [평가 전용 집계] 이동 점이 어느 평가 라벨·경계 거리에 있는가 (후보 경로와 무관)
    D = H._prep_load()
    mv = M & (np.abs(d) > 1e-3)
    LAB, DB = D["eval_LAB"], D["eval_DB"]
    moves["moved_by_eval_label"] = dict(product=int((mv & (LAB >= 1)).sum()), jig=int((mv & (LAB == 0)).sum()),
                                        other=int((mv & (LAB < 0)).sum()),
                                        product_valid=int((mv & (LAB >= 1) & D["VALID"]).sum()))
    moves["moved_product_by_DB"] = {f"d{lo:g}-{hi:g}": int((mv & (LAB >= 1) & D["VALID"] & (DB >= lo) & (DB < hi)).sum())
                                    for lo, hi in zip(H.DBINS[:-1], H.DBINS[1:])}
    moves["product_valid_points"] = int(((LAB >= 1) & D["VALID"]).sum())
    out = dict(name=name, file=str(f), cfg=sel, synth=syn, fixed_R12=fr, fixed_Y3=fy, jig=jg, dev_bins_R12=dbr, moves=moves)
    save_json(out, OUT / "final.json")
    np.savez_compressed(OUT / "final_maps.npz", delta=np.where(M, d, np.nan).astype(np.float32), w=w.astype(np.float32),
                        s=pp["s"].astype(np.float32))
    print(json.dumps(dict(name=name, synth=syn["verdict"], R12_dev=(fr["input"]["product_dev"], fr["cand"]["product_dev"]),
                          jig=jg["verdict"]), default=float, indent=1, ensure_ascii=False), flush=True)
    return out


def stage_diag():
    """[진단, 평가 전용 — 후보 경로 아님] 합성 SE/SEN band 오차가 어디에 있고, Landweber 자체(게이트·상한 없음)가 얼마나 복원하는가.
    eval_* 배열은 여기서만 (평가 마스크·참값 비교) 쓴다."""
    D = H._prep_load()
    syn = H.Synth(5)
    LAB, LR = D["eval_LAB"], D["eval_LR"]
    prod = syn.M & (LAB >= 1) & (LR == LAB) & D["VALID"]
    band = prod & (D["eval_DB"] < H.BAND_MM)
    interior = prod & (D["eval_DB"] >= H.DBINS[-2])
    cosn = D["eval_COS"]
    err = lambda Z: (Z - syn.Ztrue) * D["RAYN"] * cosn
    rms = lambda e, m: float(np.sqrt(np.nanmean(e[m] ** 2)))
    rep = {}
    for cond in COND:
        Zm = syn.measure(cond)
        op = build_operator(Zm, KERN5, 0.5)
        op["sigma_max"] = sigma_max(op["B"], op["BT"], 20)
        M = op["M"]
        yv = Zm[M] - op["zr"]
        Ks = (1, 2, 3, 5, 8, 20, 50)
        xs = landweber(op, yv, Ks)
        nbok = np.zeros(Zm.shape, bool); nbok[M] = (op["nb0"] >= 3) & (op["nb1"] >= 3)
        e0 = err(Zm)
        r = dict(band_input=rms(e0, band), interior_input=rms(e0, interior), n_band=int(band.sum()))
        mse = e0[band] ** 2
        r["band_mse_share_nb_lt3"] = float(mse[~nbok[band]].sum() / mse.sum())
        r["band_frac_nb_lt3"] = float((~nbok[band]).mean())
        srt = np.sort(mse)[::-1]
        r["band_mse_share_top1pct"] = float(srt[:max(1, len(srt) // 100)].sum() / srt.sum())
        r["band_mse_share_abs_gt_0.1"] = float(mse[np.abs(e0[band]) > 0.1].sum() / mse.sum())
        r["band_rms_excl_nb_lt3"] = rms(e0, band & nbok)
        for lo, hi in zip(H.DBINS[:-1], H.DBINS[1:]):
            m = band & (D["eval_DB"] >= lo) & (D["eval_DB"] < hi)
            if m.any():
                r[f"band_input_d{lo:g}-{hi:g}"] = rms(e0, m)
        lw = {}
        for K in Ks:
            Z = np.full(Zm.shape, np.nan); Z[M] = xs[K] + op["zr"]
            Zg = np.where(nbok, Z, Zm)
            lw[K] = dict(band_nogate=rms(err(Z), band), band_nbgate=rms(err(Zg), band),
                         interior_nogate=rms(err(Z), interior), band_nbok_only_nogate=rms(err(Z), band & nbok))
        r["landweber_ungated"] = lw
        if cond == "SE":
            # 오라클 연산자 (참 깊이로 마스크를 정한 B_true; SE 측정 = B_true·Ztrue 정확히) — 접근법 자체의 상한 확인용
            opt = build_operator(syn.Ztrue, KERN5, 0.5)
            opt["sigma_max"] = sigma_max(opt["B"], opt["BT"], 20)
            Mt = opt["M"]
            assert np.array_equal(Mt, M)
            yt = Zm[Mt] - opt["zr"]
            r["oracle_consistency_max_abs"] = float(np.max(np.abs(opt["B"] @ (syn.Ztrue[Mt] - opt["zr"]) - yt)))
            Ko = (1, 2, 3, 5, 8, 20, 50, 200)
            xo = landweber(opt, yt, Ko)
            ol = {}
            for K in Ko:
                Z = np.full(Zm.shape, np.nan); Z[Mt] = xo[K] + opt["zr"]
                ol[K] = dict(band=rms(err(Z), band), interior=rms(err(Z), interior),
                             l2_all=float(np.sqrt(np.mean((xo[K] - (syn.Ztrue[Mt] - opt["zr"])) ** 2))))
            ol[0] = dict(band=r["band_input"], interior=r["interior_input"],
                         l2_all=float(np.sqrt(np.mean((yt - (syn.Ztrue[Mt] - opt["zr"])) ** 2))))
            r["landweber_oracle_operator"] = ol
            # 마스크 불일치 비율 (측정 y 기반 B vs 참 기반 B_true)
            r["operator_mask_mismatch_frac_rows"] = float(np.mean(np.diff(op["B"].indptr) != np.diff(opt["B"].indptr)))
        rep[cond] = r
        print(cond, json.dumps(r, default=float), flush=True)
    # SEN band 비의 구조적 하한: 블러 편향(SE 오차)을 완벽히 제거하고 잡음 성분(e_SEN − e_SE ≈ B·n)만 남는 경우
    eSE, eSEN = err(syn.measure("SE")), err(syn.measure("SEN"))
    rep["SEN_ratio_floor_if_blur_bias_removed_perfectly"] = dict(
        band=rms(eSEN - eSE, band) / rms(eSEN, band), interior=rms(eSEN - eSE, interior) / rms(eSEN, interior),
        band_noise_part_rms=rms(eSEN - eSE, band), band_SEN_rms=rms(eSEN, band), band_SE_rms=rms(eSE, band),
        # 잡음 자체(블러 전)를 그대로 남기는 경우 (디블러가 잡음 평활까지 되돌림)
        band_unblurred_noise_ratio=rms(syn.noise_z * D["RAYN"] * cosn, band) / rms(eSEN, band))
    print("floor", rep["SEN_ratio_floor_if_blur_bias_removed_perfectly"], flush=True)
    save_json(rep, OUT / "diag.json")
    return rep


def stage_diag_real():
    """[진단 — 후보 아님, 선택에 쓰지 않음] 곡률 게이트를 끈(같은 면 이웃 게이트만) Landweber 증분을 실측에 그대로 더하면
    R12 고정 dev 손실이 줄어드는가 — '면내 디블러 방향 자체' 가 실측 제품에 이로운지 확인 (E3 진행 조건 판단 자료)."""
    inp = H.get_inputs()
    pp = prepared(inp["Zraw"], KERN5, 0.5)
    M = pp["M"]
    rows = []
    for K in (1, 2, 3):
        for c in GRID_C:
            d = np.where(M & pp["nbok"], np.clip(pp["delta"][K], -c, c), 0.0)
            Z = np.where(M, inp["Zin"] + d, np.nan)
            P = H.points_from_depth(Z, inp["P_in"])
            o = H.eval_fixed(P, "R12")
            rows.append(dict(K=K, c=c, dev_loss=dev_loss(o), dev_loss_input=o["input"]["product_dev"]["loss_trunc"],
                             dev_rmse=o["cand"]["product_dev"]["rmse"], dev_ratio=o["cand"]["product_dev"]["ratio"],
                             val_loss_report=o["cand"]["product_val"]["loss_trunc"],
                             val_loss_input_report=o["input"]["product_val"]["loss_trunc"],
                             frac_moved=float((np.abs(d[M]) > 1e-3).mean())))
            print(rows[-1], flush=True)
    save_json(dict(note="진단 전용 (곡률 게이트 없음, 후보 아님, 선택에 쓰지 않음)", rows=rows), OUT / "diag_real.json")


SER = ("#2a78d6", "#eb6834", "#1baf7a")  # 범주 슬롯 1–3 (dataviz 기본 팔레트, 고정 순서)
INK, INK2, GRID_C_ = "#0b0b0b", "#52514e", "#e4e3df"


def stage_plot():
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": GRID_C_, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False})
    sg = json.loads((OUT / "synth_grid.json").read_text())
    dg = json.loads((OUT / "diag.json").read_text())
    dv = json.loads((OUT / "dev_grid.json").read_text())
    dr = json.loads((OUT / "diag_real.json").read_text())
    se_in = sg["identity"]["SE_band_input"]
    cm = H.CRIT_V2["deblur"]
    # fig1: 합성 격자 (c = 0.10)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    xs = np.arange(len(GRID_K))
    for i, s0 in enumerate(GRID_S0):
        rr = [next(r for r in sg["grid"] if r["cfg"]["K"] == K and r["cfg"]["s0"] == s0 and abs(r["cfg"]["c"] - 0.10) < 1e-9)
              for K in GRID_K]
        kw = dict(color=SER[i], lw=2, marker="o", ms=6, label=f"s0 = {s0}")
        ax[0].plot(xs, [r["SE_band_cand"] for r in rr], **kw)
        ax[1].plot(xs, [r["S0_band_cand"] for r in rr], **kw)
        ax[2].plot(xs, [r["SEN_band_ratio"] for r in rr], **kw)
    ax[0].axhline(se_in, color=INK2, lw=1, ls=":"); ax[0].text(4.1, se_in, "입력", va="bottom", ha="right", fontsize=8, color=INK2)
    ax[0].axhline(cm["clean_ratio_max"] * se_in, color=INK, lw=1, ls="--")
    ax[0].text(4.1, cm["clean_ratio_max"] * se_in, "0.8 × 입력", va="bottom", ha="right", fontsize=8, color=INK)
    ax[0].axhline(cm["clean_band_max"], color=INK, lw=1, ls="--")
    ax[0].text(4.1, cm["clean_band_max"], "기준 0.010", va="bottom", ha="right", fontsize=8, color=INK)
    ax[0].set_ylim(0, 0.06); ax[0].set_title("SE (무잡음 에지 보존 블러) 복원: 제품 band RMS", fontsize=10)
    ax[1].axhline(cm["s0_guard"], color=INK, lw=1, ls="--"); ax[1].text(4.1, cm["s0_guard"], "S0 가드 0.015", va="bottom", ha="right",
                                                                    fontsize=8, color=INK)
    ax[1].set_ylim(0, 0.03); ax[1].set_title("S0 (무블러 참값) 과선명화: 제품 band RMS", fontsize=10)
    ax[2].axhline(H.CRIT_V2["common"]["band_ratio_max"], color=INK, lw=1, ls="--")
    ax[2].text(4.1, 0.90, "기준 0.90", va="bottom", ha="right", fontsize=8, color=INK)
    ax[2].set_ylim(0.85, 1.03); ax[2].set_title("SEN (잡음 + 블러): 제품 band 비 (cand/입력)", fontsize=10)
    for a in ax:
        a.set_xticks(xs); a.set_xticklabels([str(k) for k in GRID_K]); a.set_xlabel("Landweber 반복 K")
    ax[0].set_ylabel("법선 오차 RMS (mm)"); ax[0].legend(fontsize=8, loc="lower left", frameon=False)
    fig.suptitle(f"E2 합성 판정 (CRIT_V2 deblur, c = 0.10 mm) — 45 cfg 중 통과 {sg['n_pass']}", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "fig1_synth_grid.png", dpi=130); plt.close(fig)
    # fig2: Landweber 자체 상한 (게이트·상한 없음): 측정 기반 마스크 vs 오라클 마스크
    fig, a = plt.subplots(figsize=(6.6, 4.0))
    lw = dg["SE"]["landweber_ungated"]; lo = dg["SE"]["landweber_oracle_operator"]
    k1 = sorted(int(k) for k in lw); k2 = sorted(int(k) for k in lo if int(k) > 0)
    a.plot(k1, [lw[str(k)]["band_nogate"] for k in k1], color=SER[0], lw=2, marker="o", ms=6, label="측정 y 로 만든 연산자 (E2 실제)")
    a.plot(k2, [lo[str(k)]["band"] for k in k2], color=SER[1], lw=2, marker="o", ms=6, label="참 깊이로 만든 연산자 (오라클, 진단)")
    a.axhline(se_in, color=INK2, lw=1, ls=":"); a.text(200, se_in, "입력 (SE)", ha="right", va="bottom", fontsize=8, color=INK2)
    a.axhline(cm["clean_ratio_max"] * se_in, color=INK, lw=1, ls="--")
    a.text(200, cm["clean_ratio_max"] * se_in, "0.8 × 입력", ha="right", va="bottom", fontsize=8)
    a.axhline(cm["clean_band_max"], color=INK, lw=1, ls="--"); a.text(200, cm["clean_band_max"], "기준 0.010", ha="right", va="bottom",
                                                                    fontsize=8)
    a.set_xscale("log"); a.set_ylim(0, 0.11); a.set_xlabel("Landweber 반복 K (로그)"); a.set_ylabel("SE 제품 band RMS (mm)")
    a.set_title("게이트·상한 없는 Landweber 의 SE 복원 한계", fontsize=10); a.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig2_landweber_limit.png", dpi=130); plt.close(fig)
    # fig3: 실측 R12 고정 dev 절단 손실 변화 (%)
    fig, a = plt.subplots(figsize=(8.6, 4.0))
    groups = [(s0, b) for s0 in GRID_S0 for b in ("a", "b")]
    base = dv["dev_loss_input"]
    rng = np.random.default_rng(0)
    for gi, (s0, b) in enumerate(groups):
        rr = [r for r in dv["rows"] if r["cfg"]["s0"] == s0 and r["cfg"]["base"] == b]
        y = np.array([100 * (r["dev_loss"] / base - 1) for r in rr])
        x = gi + rng.uniform(-0.18, 0.18, len(y))
        pool = np.array([r["in_pool"] for r in rr])
        a.scatter(x[pool], y[pool], s=34, color=SER[0], edgecolor="white", linewidth=1, zorder=3,
                  label="합성 안전 조건 만족 (참고 풀)" if gi == 0 else None)
        a.scatter(x[~pool], y[~pool], s=34, facecolor="none", edgecolor=SER[0], linewidth=1.2, zorder=3,
                  label="합성 안전 조건 불만족" if gi == 0 else None)
    yd = np.array([100 * (r["dev_loss"] / base - 1) for r in dr["rows"]])
    a.scatter(len(groups) + rng.uniform(-0.18, 0.18, len(yd)), yd, s=34, color=SER[1], edgecolor="white", linewidth=1, zorder=3,
              label="곡률 게이트 없음 (진단, 후보 아님)")
    a.axhline(0, color=INK, lw=1)
    a.set_xticks(range(len(groups) + 1))
    a.set_xticklabels([f"s0={s0}\n기준 ({b})" for s0, b in groups] + ["게이트 없음\nK1–3"], fontsize=8)
    a.set_yscale("symlog", linthresh=0.01)
    a.set_yticks([-0.01, 0, 0.01, 0.1, 1, 4])
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+g}" if v else "0"))
    a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_ylabel("dev 절단 손실 변화 (%, 0 = 입력)")
    sel = dv["selected"]
    a.set_title(f"R12 고정 product dev 절단 손실 — 90 cfg 중 감소 {dv['n_rows_dev_decrease']}, 선택 {sel['name']} "
                f"(+{100 * (sel['dev_loss'] / base - 1):.4f} %)", fontsize=9.5)
    a.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "fig3_real_dev.png", dpi=130); plt.close(fig)
    # fig4: 선택 cfg 의 실측 이동량 지도
    fm = np.load(OUT / "final_maps.npz")
    dlt = np.abs(fm["delta"])
    fig, a = plt.subplots(figsize=(7.2, 5.4))
    mv = dlt > 1e-3
    show = ndimage.binary_dilation(mv, iterations=1)
    rgb = np.ones(dlt.shape + (3,))
    rgb[np.isfinite(dlt)] = (0.88, 0.88, 0.86)
    rgb[show] = (0x2a / 255, 0x78 / 255, 0xd6 / 255)
    a.imshow(rgb, interpolation="nearest")
    a.set_axis_off()
    a.set_title(f"선택 cfg 실측 이동 픽셀 (|δ'| > 1 µm, {int(mv.sum()):,} 픽셀, 표시용 1 px 확장)\n"
                f"회색 = 측정 픽셀, 흰색 = 빈 픽셀, 파랑 = 이동. |δ'| 최대 {np.nanmax(dlt):.3f} mm", fontsize=9.5)
    fig.tight_layout(); fig.savefig(OUT / "fig4_real_moves.png", dpi=130); plt.close(fig)
    print("plots done", flush=True)


def stage_report():
    sg = json.loads((OUT / "synth_grid.json").read_text())
    dg = json.loads((OUT / "diag.json").read_text())
    dv = json.loads((OUT / "dev_grid.json").read_text())
    rb = json.loads((OUT / "robust.json").read_text())
    fn = json.loads((OUT / "final.json").read_text())
    dr = json.loads((OUT / "diag_real.json").read_text())
    vf = json.loads((OUT / "verify.json").read_text())
    g = sg["grid"]
    fr, fy, jg = fn["fixed_R12"], fn["fixed_Y3"], fn["jig"]
    sv = fn["synth"]["verdict"]
    din, dca = fr["input"]["product_dev"]["loss_trunc"], fr["cand"]["product_dev"]["loss_trunc"]
    keys = ("product_dev", "product_val", "rim_dev", "rim_val", "product_all")
    pick = lambda f: {t: {k: f[t][k] for k in keys} | {k: v for k, v in f[t].items() if "|d" in k} for t in ("input", "cand")}
    crit = dict(
        synth_SE_clean=dict(ok=bool(sv["clean_ok"]), cand=sv["clean_band_rms"], ratio=sv["clean_ratio"], need="≤0.010 & ≤0.8×입력"),
        synth_S0_guard=dict(ok=bool(sv["s0_guard_ok"]), cand=sv["s0_band_rms"], need="≤0.015"),
        synth_SEN_band=dict(ok=bool(sv["band_ok"]), ratio=sv["band_ratio"], need="≤0.90"),
        synth_SEN_nonharm=dict(sv["nonharm_SEN"]),
        real_R12_dev_loss_decrease=dict(ok=bool(dca < din), input=din, cand=dca, delta=dca - din),
        jig_one_sided=dict(jg["verdict"], ok=bool(jg["verdict"]["pass"])),
        robustness_verdict_invariant=dict(ok=bool(rb["invariant_alg_thr_synth_verdict"] and rb["invariant_synth_thr_verdict"]),
                                          alg_thr={t: r["synth"]["pass_synthetic"] for t, r in rb["alg_thr"].items()},
                                          synth_thr={t: r["pass_synthetic"] for t, r in rb["synth_thr"].items()},
                                          synth_gauss2_report=rb["synth_gauss2"]["pass_synthetic"]))
    rep = dict(
        id=ID, status="fail", candidate_file=fn["file"], candidate_name=fn["name"], cand_class="deblur", selected_cfg=fn["cfg"],
        adopted=False,
        spec="results/edge_prep/v4/analysis/design.md §4 E2, design_result.json candidates[id=E2]",
        criteria="decisions.md 2026-10-28 CRIT_V2 (deblur) — 변경 없음",
        deviations_from_spec=[
            "축 순서: 사양 문구 'B = B_v·B_u' 대신 '(blur_ea 와 같은 정의)' 를 따랐다 — blur_ea 는 axis0(행, v) 먼저. B·y ≡ blur_ea(y) 확인 (최대 차 2.3e-13 mm).",
            "σ_ρ 하한 1e-5 mm (무잡음 S0/SE 에서 MAD = 0 나눔 방지).",
            "thr 는 선택 격자에 넣지 않고 0.5 로 고정, 강건성 변형(0.3/1.0)으로만 평가 (과제 지시).",
            "합성 통과 cfg 가 0 개라 '합성으로 좁힌 범위' 가 비었다. 실측 dev 선택은 합성 안전 조건(SEN 무해·S0 가드) 만족 20 cfg × 출력 기준 (a)/(b) 를 참고 풀로 썼다 (채택 아님).",
        ],
        operator_check=vf,
        synthetic=dict(n_cfg=len(g), n_pass=sg["n_pass"], identity=dict(SE_band_input=sg["identity"]["SE_band_input"],
                                                                        SEN_band_input=sg["identity"]["SEN_band_input"]),
                       best_SE_band_cand=min(r["SE_band_cand"] for r in g), best_SE_ratio=min(r["SE_ratio"] for r in g),
                       best_SEN_band_ratio=min(r["SEN_band_ratio"] for r in g),
                       n_SEN_nonharm_ok=int(sum(r["SEN_nonharm_ok"] for r in g)), n_S0_guard_ok=int(sum(r["s0_guard_ok"] for r in g)),
                       n_clean_ok=int(sum(r["clean_ok"] for r in g)), n_band_ok=int(sum(r["band_ok"] for r in g)),
                       selected_cfg_verdict=sv, grid_file="synth_grid.json"),
        structural_diagnostics=dict(
            SE_landweber_ungated_band={k: v["band_nogate"] for k, v in dg["SE"]["landweber_ungated"].items()},
            SE_landweber_oracle_band={k: v["band"] for k, v in dg["SE"]["landweber_oracle_operator"].items()},
            SE_operator_mask_mismatch_frac_rows=dg["SE"]["operator_mask_mismatch_frac_rows"],
            SE_band_mse_share_nb_lt3=dg["SE"]["band_mse_share_nb_lt3"],
            SEN_ratio_floor_if_blur_bias_removed_perfectly=dg["SEN_ratio_floor_if_blur_bias_removed_perfectly"],
            real_ungated_dev=dr["rows"]),
        dev_selection=dict(pool=dv["pool"], n_pool_cfg=dv["n_pool_cfg"], n_rows=len(dv["rows"]),
                           n_rows_dev_decrease=dv["n_rows_dev_decrease"], dev_loss_input=dv["dev_loss_input"],
                           selected=dv["selected"], best_over_all_grid=dv["best_over_all_grid"],
                           worst=max(dv["rows"], key=lambda r: r["dev_loss"])),
        fixed_R12=pick(fr), fixed_Y3=pick(fy), dev_bins_R12=fn["dev_bins_R12"], jig=jg, moves=fn["moves"],
        robustness=rb, criteria_check=crit,
        dev_loss_input_vs_cand=dict(input=din, cand=dca, delta=dca - din, rel=dca / din - 1, decreased=bool(dca < din)),
        files=[str(OUT / f) for f in ("report.json", "README.md", "fig1_synth_grid.png", "fig2_landweber_limit.png",
                                      "fig3_real_dev.png", "fig4_real_moves.png", "synth_grid.json", "dev_grid.json", "robust.json",
                                      "final.json", "diag.json", "diag_real.json", "verify.json")] + [fn["file"]],
    )
    save_json(rep, OUT / "report.json")
    print(json.dumps(rep["criteria_check"], indent=1, default=float, ensure_ascii=False))


if __name__ == "__main__":
    stages = dict(verify=stage_verify, synth=stage_synth, dev=stage_dev, robust=stage_robust, final=stage_final, diag=stage_diag,
                  diag_real=stage_diag_real, plot=stage_plot, report=stage_report)
    args = sys.argv[1:] or ["all"]
    if args == ["all"]:
        args = ["verify", "synth", "dev", "robust", "final", "diag", "diag_real", "plot", "report"]
    for a in args:
        print(f"===== {a}", flush=True)
        stages[a]()
