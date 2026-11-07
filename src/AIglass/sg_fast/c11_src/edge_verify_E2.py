"""E2 독립 반증 검증 (edge_cand_E2 결과 재현·재구현). 기존 파일은 읽기만 하고 쓰지 않는다.

단계
  integrity : 저장된 후보 PCD 무결성 (형상·NaN·광선 방향 이동·이동 상한·이동 점 분포) + 후보 코드로 재생성 비교
  indep     : 후보 알고리즘을 sparse 행렬 없이 함수형(B, Bᵀ 명시 수반)으로 독립 재구현 → 저장 PCD·final_maps 와 비교
  fixed     : 저장 PCD 를 하네스 eval_fixed(R12/Y3), eval_jig(one_sided=True/False) 로 재평가
  synth     : 선택 cfg 를 (후보 코드 / 독립 구현) 으로 eval_synth(S0,SE,SEN, cand_class='deblur') 재실행
  grid      : 45 cfg 합성 격자 재실행 (thr 0.5) + 사양 thr 0.3 / 1.0 격자 확장 (보고)
  oracle    : 오라클(참 깊이 마스크) Landweber 의 SE 상한과 SEN 하한 재계산 (독립 구현)
  dev       : 실측 dev 90 조합 재실행 (R12 고정 product dev 절단 손실, val 미사용)
출력: JSON 은 인자로 받은 폴더(스크래치)에만 쓴다.
사용 (src 에서): SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python edge_verify_E2.py <outdir> <stage...>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

import edge_harness as H

K5 = np.array([0.18, 0.21, 0.22, 0.21, 0.18]); K5 = K5 / K5.sum()
CAND = H.RESULTS / "f002_v4" / "pcd_edge_E2_K1_s5_c0.05_t0.5_a.npz"
E2DIR = H.OUTROOT / "E2"
SEL = dict(K=1, s0=5.0, c=0.05, thr=0.5, base="a")


def sh(A, di, dj, fill):  # out[i, j] = A[i + di, j + dj]
    out = np.full_like(A, fill)
    Hh, Ww = A.shape
    out[max(0, -di):Hh - max(0, di), max(0, -dj):Ww - max(0, dj)] = A[max(0, di):Hh - max(0, -di), max(0, dj):Ww - max(0, -dj)]
    return out


def jfloat(o):
    if isinstance(o, dict):
        return {str(k): jfloat(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jfloat(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jfloat(o.tolist())
    return o


# ============================================================================ 독립 구현 (함수형 연산자)
class AxisOp:
    """축 하나의 에지 보존 정규화 평활 (마스크 고정). W_j(i) = k_j·ok_j(i)/Σ_j k_j ok_j(i)."""

    def __init__(self, A, M, axis, k, thr):
        r = len(k) // 2
        self.offs = [(j, 0) if axis == 0 else (0, j) for j in range(-r, r + 1)]
        oks = []
        for (di, dj), w in zip(self.offs, k):
            As = sh(A, di, dj, np.nan)
            Ms = sh(M, di, dj, False)
            with np.errstate(invalid="ignore"):
                oks.append(M & Ms & (np.abs(As - A) < thr))
        den = sum(w * o for w, o in zip(k, oks))
        self.W = [np.where(M, w * o / np.maximum(den, 1e-300), 0.0) for w, o in zip(k, oks)]
        self.nnb = sum(o.astype(int) for o in oks) - M.astype(int)  # 중심 제외 같은 면 유효 이웃 수
        self.M = M

    def fwd(self, v):  # v: 무효 픽셀 0
        return sum(Wj * sh(v, di, dj, 0.0) for Wj, (di, dj) in zip(self.W, self.offs))

    def adj(self, u):
        return sum(sh(Wj * u, -di, -dj, 0.0) for Wj, (di, dj) in zip(self.W, self.offs))


class Op:
    """B = B_1·B_0 (axis 0 먼저, 둘째 축 마스크는 B_0 y 기준 — 하네스 blur_ea 와 같음)."""

    def __init__(self, y, k=K5, thr=0.5):
        M = np.isfinite(y)
        self.M = M
        self.zr = float(np.median(y[M]))
        A0 = np.where(M, y - self.zr, np.nan)
        self.B0 = AxisOp(A0, M, 0, k, thr)
        A1 = np.where(M, self.B0.fwd(np.where(M, A0, 0.0)), np.nan)
        self.B1 = AxisOp(A1, M, 1, k, thr)

    def fwd(self, v):
        return self.B1.fwd(self.B0.fwd(v))

    def adj(self, u):
        return self.B0.adj(self.B1.adj(u))

    def sigma_max(self, iters=60, seed=11):
        v = np.where(self.M, np.random.default_rng(seed).normal(size=self.M.shape), 0.0)
        v /= np.linalg.norm(v)
        s = 0.0
        for _ in range(iters):
            u = self.adj(self.fwd(v))
            s = float(np.sqrt(np.linalg.norm(u)))
            v = u / np.linalg.norm(u)
        return s


def components(y, jt=0.5):
    M = np.isfinite(y)
    Hh, Ww = y.shape
    flat = np.arange(Hh * Ww).reshape(Hh, Ww)
    ea, eb = [], []
    with np.errstate(invalid="ignore"):
        d = M[:-1] & M[1:] & (np.abs(y[1:] - y[:-1]) <= jt)
        ea.append(flat[:-1][d]); eb.append(flat[1:][d])
        d = M[:, :-1] & M[:, 1:] & (np.abs(y[:, 1:] - y[:, :-1]) <= jt)
        ea.append(flat[:, :-1][d]); eb.append(flat[:, 1:][d])
    a, b = np.concatenate(ea), np.concatenate(eb)
    G = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(Hh * Ww, Hh * Ww)).tocsr()
    _, lab = connected_components(G, directed=False)
    C = lab.reshape(Hh, Ww).astype(np.int64)
    C[~M] = -1
    return C


def roughness_indep(y, C, win=9, chunk=64):
    M = np.isfinite(y)
    n4 = [sh(y, -1, 0, np.nan), sh(y, 1, 0, np.nan), sh(y, 0, -1, np.nan), sh(y, 0, 1, np.nan)]
    with np.errstate(invalid="ignore"):
        ok = M & np.all([np.isfinite(a) & (np.abs(a - y) < 0.5) for a in n4], axis=0)
    L = np.where(ok, np.abs(y - sum(n4) / 4.0), np.nan).astype(np.float32)
    p = win // 2
    R = np.full(y.shape, np.nan)
    Hh = y.shape[0]
    offs = [(di, dj) for di in range(-p, p + 1) for dj in range(-p, p + 1)]
    for r0 in range(0, Hh, chunk):
        r1 = min(Hh, r0 + chunk)
        stack = np.empty((len(offs), r1 - r0, y.shape[1]), np.float32)
        for t, (di, dj) in enumerate(offs):
            Ls = sh(L, di, dj, np.nan)[r0:r1]
            Cs = sh(C, di, dj, -2)[r0:r1]
            stack[t] = np.where(Cs == C[r0:r1], Ls, np.nan)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            R[r0:r1] = 1.4826 * np.nanmedian(stack, axis=0)
    R[~M] = np.nan
    return R


def otsu_edges(v, bins=256):
    """표준 Otsu: 클래스 0 = 구간 0..i, 임계 = 구간 i 의 상단 가장자리."""
    h, e = np.histogram(v, bins=bins)
    p = h / h.sum()
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(p); mu = np.cumsum(p * c); mt = mu[-1]
    with np.errstate(all="ignore"):
        sb = (mt * w0 - mu) ** 2 / (w0 * (1 - w0))
    sb[~np.isfinite(sb)] = -1
    i = int(np.argmax(sb))
    return float(e[i + 1]), float(c[i])


def indep_prepare(y, thr=0.5, Ks=(1,), sig_iters=60, otsu_mode="center"):
    from scipy import ndimage
    t0 = time.time()
    op = Op(y, K5, thr)
    M = op.M
    smax = op.sigma_max(sig_iters)
    beta = 1.0 / smax ** 2
    yv = np.where(M, y - op.zr, 0.0)
    By = op.fwd(yv)
    x = yv.copy()
    xs = {}
    for it in range(1, max(Ks) + 1):
        x = x + beta * op.adj(yv - op.fwd(x))
        x = np.where(M, x, 0.0)
        if it in Ks:
            xs[it] = x.copy()
    rho = np.where(M, yv - By, 0.0)
    num = sum(sh(rho, di, dj, 0.0) for di in (-1, 0, 1) for dj in (-1, 0, 1))
    den = sum(sh(M.astype(float), di, dj, 0.0) for di in (-1, 0, 1) for dj in (-1, 0, 1))
    rbar = np.where(M, num / np.maximum(den, 1), np.nan)
    C = components(y)
    R = roughness_indep(y, C)
    lr = np.log10(np.maximum(R, 1e-9))
    t_edge, t_center = otsu_edges(lr[M & np.isfinite(R)])
    tR = t_center if otsu_mode == "center" else t_edge
    cls = lr >= tR
    und = M & ~np.isfinite(R)
    if und.any():
        _, (ii, jj) = ndimage.distance_transform_edt(~np.isfinite(R), return_indices=True)
        cls[und] = cls[ii[und], jj[und]]
    cls &= M
    s = np.full(y.shape, np.nan)
    sig = {}
    for nm, m in (("rough", M & cls), ("smooth", M & ~cls)):
        v = rbar[m]
        sig[nm] = max(1.4826 * float(np.median(np.abs(v - np.median(v)))), 1e-5)
        s[m] = np.abs(rbar[m]) / sig[nm]
    nbok = M & (op.B0.nnb >= 3) & (op.B1.nnb >= 3)
    delta = {K: np.where(M, xs[K] - yv, np.nan) for K in Ks}
    info = dict(sigma_max=smax, beta=beta, sigma_rho=sig, t_R_center=t_center, t_R_edge=t_edge, frac_rough=float(cls[M].mean()),
                frac_nb_ok=float(nbok[M].mean()), secs=time.time() - t0)
    return dict(M=M, delta=delta, s=s, nbok=nbok, info=info, op=op, cls=cls)


def indep_apply(pp, K, s0, c):
    M = pp["M"]
    w = np.where(pp["nbok"], np.clip((pp["s"] - s0) / s0, 0.0, 1.0), 0.0)
    d = np.where(M, w * np.clip(pp["delta"][K], -c, c), 0.0)
    return d, w


_IC = {}


def indep_algorithm(Zmeas, inputs, K=1, s0=5.0, c=0.05, thr=0.5, base="a"):
    y = inputs["Zraw"]
    key = (hash(np.ascontiguousarray(y).tobytes()), thr, K)
    if key not in _IC:
        _IC.clear()
        _IC[key] = indep_prepare(y, thr, Ks=(K,))
    pp = _IC[key]
    d, _ = indep_apply(pp, K, s0, c)
    zb = inputs["Zin"] if base == "a" else inputs["Zraw"]
    return np.where(pp["M"], zb + d, np.nan)


# ============================================================================ 단계
def st_integrity(out):
    import edge_cand_E2 as E
    D = H._prep_load()
    z = np.load(CAND)
    P = z["P"]
    Pin = D["P_in"]
    meta = json.loads(str(z["note"]))
    r = dict(shape=list(P.shape), same_shape=P.shape == Pin.shape, all_finite=bool(np.isfinite(P).all()),
             sha_ok=str(z["source_sha256"]) == H.PCD_SHA256, filter=str(z["filter"]), meta_cfg=meta["cfg"])
    dv = P - Pin
    mv = np.linalg.norm(dv, axis=1)
    cross = np.linalg.norm(np.cross(P, Pin), axis=1) / np.linalg.norm(Pin, axis=1)  # 광선 이탈 (mm)
    dz = P[:, 2] - Pin[:, 2]
    r.update(max_move_3d=float(mv.max()), n_moved_gt_1um=int((mv > 1e-3).sum()), max_lateral_off_ray=float(cross.max()),
             max_abs_dz=float(np.abs(dz).max()), n_dz_gt_c=int((np.abs(dz) > 0.05 + 1e-9).sum()))
    # final_maps delta 와 일치
    fm = np.load(E2DIR / "final_maps.npz")
    dimg = fm["delta"].astype(float)
    dd = dimg[D["row"], D["col"]]
    r["max_abs_dz_minus_final_maps_delta"] = float(np.nanmax(np.abs(dz - dd)))
    # 후보 코드로 재생성
    inp = H.get_inputs()
    t0 = time.time()
    P2 = E.candidate_points(SEL, inp)
    r["regen_secs"] = time.time() - t0
    r["regen_max_abs_diff"] = float(np.abs(P2 - P).max())
    # 이동 점 분포 (평가 전용 집계)
    pm = D["IDX"] >= 0
    moved = np.zeros(D["IDX"].shape, bool)
    moved[D["row"], D["col"]] = np.abs(dz) > 1e-3
    LAB, DB, V = D["eval_LAB"], D["eval_DB"], D["VALID"]
    r["moved_pixels_dz_gt_1um"] = int(moved.sum())
    r["moved_by_label"] = dict(product=int((moved & (LAB >= 1)).sum()), jig=int((moved & (LAB == 0)).sum()),
                               other=int((moved & (LAB < 0)).sum()), product_valid=int((moved & (LAB >= 1) & V).sum()))
    r["moved_beyond_4mm_DB_all"] = int((moved & (DB >= 4.0)).sum())
    r["moved_product_valid_beyond_4mm"] = int((moved & (LAB >= 1) & V & (DB >= 4.0)).sum())
    # 지그 이동 점의 경계 거리 (보고)
    r["moved_jig_DB_quantiles"] = [float(q) for q in np.percentile(DB[moved & (LAB == 0)], [10, 50, 90])]
    out["integrity"] = r
    print(json.dumps(jfloat(r), indent=1), flush=True)


def st_indep(out):
    D = H._prep_load()
    inp = H.get_inputs()
    z = np.load(CAND)
    P = z["P"]
    y = inp["Zraw"]
    pp = indep_prepare(y, 0.5, Ks=(1, 2, 3, 5, 8))
    r = dict(info=pp["info"])
    # 연산자: blur_ea 와 비교, 수반 검사
    op = pp["op"]
    M = op.M
    By = np.where(M, op.fwd(np.where(M, y - op.zr, 0.0)) + op.zr, np.nan)
    ref = H.blur_ea(y, M, K5, 0.5)
    r["op_vs_blur_ea_max_abs"] = float(np.nanmax(np.abs(By - ref)[M]))
    rng = np.random.default_rng(3)
    a = np.where(M, rng.normal(size=M.shape), 0.0); b = np.where(M, rng.normal(size=M.shape), 0.0)
    r["adjoint_rel_err"] = float(abs(np.sum(op.fwd(a) * b) - np.sum(a * op.adj(b))) / abs(np.sum(op.fwd(a) * b)))
    # E2 의 sparse 연산자와 증분 비교 (K 별)
    import edge_cand_E2 as E
    ppE = E.prepare(y, E.KERN5, 0.5)
    r["E2_info"] = ppE["info"]
    r["delta_maxdiff_vs_E2"] = {K: float(np.nanmax(np.abs(pp["delta"][K] - ppE["delta"][K])[M])) for K in (1, 2, 3, 5, 8)}
    r["s_rel_maxdiff_vs_E2"] = float(np.nanmax(np.abs(pp["s"] - ppE["s"])[M] / np.maximum(ppE["s"][M], 1e-9)))
    r["nbok_mismatch"] = int((pp["nbok"] != ppE["nbok"]).sum())
    # 선택 cfg 출력 비교
    d, w = indep_apply(pp, 1, 5.0, 0.05)
    Z = np.where(M, inp["Zin"] + d, np.nan)
    P3 = H.points_from_depth(Z, inp["P_in"])
    r["sel_indep_vs_saved_max_abs"] = float(np.abs(P3 - P).max())
    dE, wE = E.apply_cfg(ppE, 1, 5.0, 0.05)
    r["sel_gate_open_indep_vs_E2"] = [int((w[M] > 0).sum()), int((wE[M] > 0).sum())]
    r["sel_moved_indep_vs_E2"] = [int((np.abs(d[M]) > 1e-3).sum()), int((np.abs(dE[M]) > 1e-3).sum())]
    r["sel_delta_maxdiff"] = float(np.abs(d - dE)[M].max())
    # Otsu 경계 정의(구간 상단) 를 쓴 경우의 차이
    pp2 = indep_prepare(y, 0.5, Ks=(1,), otsu_mode="edge")
    d2, _ = indep_apply(pp2, 1, 5.0, 0.05)
    r["otsu_edge_variant"] = dict(info=pp2["info"], moved=int((np.abs(d2[M]) > 1e-3).sum()), maxdiff_vs_sel=float(np.abs(d2 - d)[M].max()))
    out["indep"] = r
    print(json.dumps(jfloat(r), indent=1, default=float), flush=True)


def st_fixed(out):
    z = np.load(CAND)
    P = z["P"]
    r = {}
    for m in ("R12", "Y3"):
        o = H.eval_fixed(P, m)
        r[m] = {t: {k: v for k, v in o[t].items() if k.startswith(("product_", "rim_"))} for t in ("input", "cand")}
    r["jig_one_sided"] = H.eval_jig(P, one_sided=True)
    r["jig_two_sided"] = H.eval_jig(P, one_sided=False)["verdict"]
    out["fixed"] = r
    for m in ("R12", "Y3"):
        for k in ("product_dev", "product_val", "rim_dev", "rim_val"):
            i, c = r[m]["input"][k], r[m]["cand"][k]
            print(m, k, f"{i['rmse']:.6f}->{c['rmse']:.6f} {i['ratio']:.5f}->{c['ratio']:.5f} {i['loss_trunc']:.7f}->{c['loss_trunc']:.7f}")
    print(json.dumps(jfloat(r["jig_one_sided"]["verdict"]), indent=1), flush=True)


def _vsum(o):
    v = o["verdict"]
    return dict(pass_synthetic=v["pass_synthetic"], SE_band_input=o["SE"]["product"]["band"]["input"]["rms"],
                SE_band_cand=v["clean_band_rms"], SE_ratio=v["clean_ratio"], clean_ok=v["clean_ok"], S0_band_cand=v["s0_band_rms"],
                s0_guard_ok=v["s0_guard_ok"], SEN_band_input=o["SEN"]["product"]["band"]["input"]["rms"],
                SEN_band_ratio=v["band_ratio"], band_ok=v["band_ok"], SEN_nonharm=v["nonharm_SEN"],
                moves={c: o[c]["moves"] for c in ("S0", "SE", "SEN")})


def st_synth(out):
    import edge_cand_E2 as E
    r = {}
    t0 = time.time()
    o = H.eval_synth(lambda Zm, inp: E.algorithm(Zm, inp, **SEL), conds=("S0", "SE", "SEN"), cand_class="deblur")
    r["E2_code"] = _vsum(o)
    print("E2 code", time.time() - t0, json.dumps(jfloat(r["E2_code"])), flush=True)
    t0 = time.time()
    o = H.eval_synth(lambda Zm, inp: indep_algorithm(Zm, inp, **SEL), conds=("S0", "SE", "SEN"), cand_class="deblur")
    r["indep"] = _vsum(o)
    print("indep", time.time() - t0, json.dumps(jfloat(r["indep"])), flush=True)
    o = H.eval_synth(lambda Zm, inp: Zm.copy(), conds=("S0", "SE", "SEN"), cand_class="deblur")
    r["identity"] = _vsum(o)
    out["synth"] = r


def st_grid(out):
    import edge_cand_E2 as E
    res = {}
    for thr in (0.5, 0.3, 1.0):
        rows = []
        for K in (1, 2, 3, 5, 8):
            for s0 in (2.0, 3.0, 5.0):
                for c in (0.05, 0.10, 0.20):
                    cfg = dict(K=K, s0=s0, c=c, thr=thr, base="a")
                    o = H.eval_synth(lambda Zm, inp: E.algorithm(Zm, inp, **cfg), conds=("S0", "SE", "SEN"), cand_class="deblur")
                    v = _vsum(o)
                    rows.append(dict(cfg=cfg, **{k: v[k] for k in ("pass_synthetic", "SE_band_cand", "SE_ratio", "clean_ok", "S0_band_cand",
                                                                   "s0_guard_ok", "SEN_band_ratio", "band_ok")},
                                     nonharm_ok=v["SEN_nonharm"]["ok"], worst=v["SEN_nonharm"]["worst_bin_delta"],
                                     interior=v["SEN_nonharm"]["interior_delta"]))
        res[f"thr{thr:g}"] = dict(n=len(rows), n_pass=sum(r["pass_synthetic"] for r in rows), n_clean_ok=sum(r["clean_ok"] for r in rows),
                                  n_band_ok=sum(r["band_ok"] for r in rows), n_s0_guard_ok=sum(r["s0_guard_ok"] for r in rows),
                                  n_nonharm_ok=sum(r["nonharm_ok"] for r in rows), best_SE=min(r["SE_band_cand"] for r in rows),
                                  best_SE_ratio=min(r["SE_ratio"] for r in rows), best_SEN_ratio=min(r["SEN_band_ratio"] for r in rows),
                                  rows=rows)
        print(thr, {k: v for k, v in res[f"thr{thr:g}"].items() if k != "rows"}, flush=True)
    # 구현자 synth_grid.json 과 thr 0.5 행별 비교
    sg = json.loads((E2DIR / "synth_grid.json").read_text())
    mx = 0.0
    for a, b in zip(sg["grid"], res["thr0.5"]["rows"]):
        assert a["cfg"]["K"] == b["cfg"]["K"] and a["cfg"]["s0"] == b["cfg"]["s0"] and a["cfg"]["c"] == b["cfg"]["c"]
        for ka, kb in (("SE_band_cand", "SE_band_cand"), ("S0_band_cand", "S0_band_cand"), ("SEN_band_ratio", "SEN_band_ratio"),
                       ("SEN_worst_bin_delta", "worst"), ("SEN_interior_delta", "interior")):
            mx = max(mx, abs(a[ka] - b[kb]))
        assert a["pass_synthetic"] == b["pass_synthetic"] and a["SEN_nonharm_ok"] == b["nonharm_ok"] and a["s0_guard_ok"] == b["s0_guard_ok"]
    res["max_abs_diff_vs_reported_grid"] = mx
    out["grid"] = res


def st_oracle(out):
    D = H._prep_load()
    syn = H.Synth(5)
    LAB, LR = D["eval_LAB"], D["eval_LR"]
    prod = syn.M & (LAB >= 1) & (LR == LAB) & D["VALID"]
    band = prod & (D["eval_DB"] < H.BAND_MM)
    err = lambda Z: (Z - syn.Ztrue) * D["RAYN"] * D["eval_COS"]
    rms = lambda e, m: float(np.sqrt(np.nanmean(e[m] ** 2)))
    Zse = syn.measure("SE")
    r = dict(SE_band_input=rms(err(Zse), band))
    for tag, ysrc in (("oracle_true_mask", syn.Ztrue), ("measured_mask", Zse)):
        op = Op(ysrc, K5, 0.5)
        M = op.M
        smax = op.sigma_max(60)
        beta = 1.0 / smax ** 2
        zr = op.zr
        yv = np.where(M, Zse - zr, 0.0)
        if tag == "oracle_true_mask":
            r["oracle_forward_consistency"] = float(np.abs(op.fwd(np.where(M, syn.Ztrue - zr, 0.0)) - yv)[M].max())
        x = yv.copy()
        lw = {}
        for it in range(1, 201):
            x = np.where(M, x + beta * op.adj(yv - op.fwd(x)), 0.0)
            if it in (1, 2, 3, 5, 8, 20, 50, 200):
                lw[it] = rms(err(np.where(M, x + zr, np.nan)), band)
        r[tag] = dict(sigma_max=smax, band=lw)
        print(tag, r[tag], flush=True)
    eSE, eSEN = err(Zse), err(syn.measure("SEN"))
    r["SEN_floor"] = dict(band_SEN=rms(eSEN, band), noise_part=rms(eSEN - eSE, band), ratio=rms(eSEN - eSE, band) / rms(eSEN, band),
                          need_for_0p90=0.90 * rms(eSEN, band))
    print(r["SEN_floor"], flush=True)
    out["oracle"] = r


def st_dev(out):
    import edge_cand_E2 as E
    inp = H.get_inputs()
    dv = json.loads((E2DIR / "dev_grid.json").read_text())
    rows = []
    t0 = time.time()
    for r0 in dv["rows"]:
        cfg = r0["cfg"]
        P = E.candidate_points(cfg, inp)
        o = H.eval_fixed(P, "R12")
        rows.append(dict(name=r0["name"], dev_loss=o["cand"]["product_dev"]["loss_trunc"], dev_loss_input=o["input"]["product_dev"]["loss_trunc"],
                         reported=r0["dev_loss"], in_pool=r0["in_pool"]))
        print(f"[{time.time() - t0:.0f}s] {r0['name']} {rows[-1]['dev_loss']:.8f} rep {r0['dev_loss']:.8f}", flush=True)
    base = rows[0]["dev_loss_input"]
    pool = [r for r in rows if r["in_pool"]]
    out["dev"] = dict(n=len(rows), n_decrease=sum(r["dev_loss"] < base for r in rows), base=base,
                      max_abs_diff_vs_reported=max(abs(r["dev_loss"] - r["reported"]) for r in rows),
                      selected_in_pool=min(pool, key=lambda r: r["dev_loss"])["name"], best_all=min(rows, key=lambda r: r["dev_loss"])["name"],
                      min_rel=min(r["dev_loss"] / base - 1 for r in rows), max_rel=max(r["dev_loss"] / base - 1 for r in rows), rows=rows)
    print({k: v for k, v in out["dev"].items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    od = Path(sys.argv[1]); od.mkdir(parents=True, exist_ok=True)
    stages = dict(integrity=st_integrity, indep=st_indep, fixed=st_fixed, synth=st_synth, grid=st_grid, oracle=st_oracle, dev=st_dev)
    for s in sys.argv[2:]:
        out = {}
        t0 = time.time()
        print("=====", s, flush=True)
        stages[s](out)
        (od / f"verify_{s}.json").write_text(json.dumps(jfloat(out), indent=1, ensure_ascii=False, default=float))
        print("done", s, time.time() - t0, flush=True)
