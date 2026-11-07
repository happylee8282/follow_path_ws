"""F005/F007: 잔차 구조 분석 (감사 지적 #1/#11/#21 — 대화형 분석을 코드·결과 파일로 보존).

입력: 강체 실험(기본 R12) 의 transforms/residuals, 고정 평가 집합.
출력: results/f005*/residual_structure.json
 (a) variogram: body 별 lag 0.3–20 mm 의 sqrt(γ), 상관계수 ρ(s)=1-γ/var. 전체 / 'CAD 매끈' 부분집합
     CAD 매끈 정의: 각 점의 CAD 최근접점 집합에 대해 반경 1 mm 국소 2차곡면 잔차 std < 0.003 mm
 (b) 국소 2차곡면 거칠기 (반경 0.6/1.5/3 mm, 1200 점 표본): PCD 원본 vs CAD 최근접점 가상 스캔, 지그 포함
 (c) 잔차 vs 입사각 / 경계 거리 / PCD 곡률 구간 통계
 (d) 템플 유사변환 스케일 보정량(ppm)과 RMSE 개선
 (e) 센서 필터(SOR+radius) 제거 제품점의 CAD 거리 분포, τ 이내 비율, 테두리/측벽 비율
사용: python residual_structure.py [RIGID_EXP]
"""
from __future__ import annotations

import sys

import numpy as np
from scipy.spatial import cKDTree

from common import local_plane_stats, rdir, save_json
from evaluate import TAU, residuals
from expt import EXP_DIR
from rigid_experiments import BSC, LAB, P, SETS, VALID
from scene import transform
from segment import BODIES

RNG = np.random.default_rng(0)
LAGS = np.array([0, 0.3, 0.6, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20])


def quad_rough(Pts, tree, ids, rad, min_nb=12):
    out = np.full(len(ids), np.nan)
    for k, i in enumerate(ids):
        nb = tree.query_ball_point(Pts[i], rad)
        if len(nb) < min_nb:
            continue
        X = Pts[nb] - Pts[nb].mean(0)
        _, v = np.linalg.eigh(X.T @ X)
        L = X @ v
        u, s, h = L[:, 2], L[:, 1], L[:, 0]
        A = np.c_[np.ones_like(u), u, s, u * u, u * s, s * s]
        c, *_ = np.linalg.lstsq(A, h, rcond=None)
        out[k] = np.std(h - A @ c)
    return out


def variogram(X, r, n_q=4000):
    tree = cKDTree(X)
    sel = RNG.choice(len(X), min(n_q, len(X)), replace=False)
    g = np.zeros(len(LAGS) - 1); c = np.zeros(len(LAGS) - 1)
    for i, nb in zip(sel, tree.query_ball_point(X[sel], LAGS[-1])):
        nb = np.asarray(nb)
        d = np.linalg.norm(X[nb] - X[i], axis=1)
        k = np.digitize(d, LAGS) - 1
        ok = (k >= 0) & (k < len(g))
        np.add.at(g, k[ok], 0.5 * (r[nb[ok]] - r[i]) ** 2); np.add.at(c, k[ok], 1)
    gam = g / np.maximum(c, 1)
    var = float(r.var())
    return dict(var=var, std=float(np.sqrt(var)), lag_lo_mm=LAGS[:-1].tolist(), sqrt_gamma=np.sqrt(gam).tolist(),
                rho=(1 - gam / var).tolist(), n_pairs=c.astype(int).tolist())


def binned(vals, r, inl, bins):
    k = np.digitize(vals, bins)
    out = []
    for i in range(1, len(bins)):
        m = k == i
        if m.sum() < 50:
            continue
        mi = m & inl
        out.append(dict(lo=float(bins[i - 1]), hi=float(bins[i]), n=int(m.sum()), ratio=float(mi.sum() / m.sum()),
                        rmse_corr=float(np.sqrt(np.mean(r[mi] ** 2))) if mi.any() else None,
                        mean_corr=float(np.mean(r[mi])) if mi.any() else None))
    return out


def main(rigid_exp):
    Tz = np.load(EXP_DIR / rigid_exp / "transforms.npz")
    bT = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
    R = residuals(P, SETS, bT, BSC, "product")
    idx, p2pl, p2s, body, X, Q, N = R["idx"], R["p2pl"], R["p2s"], R["body"], R["X"], R["q"], R["n"]
    inl = p2s <= TAU
    rep = dict(rigid_exp=rigid_exp, tau=TAU, definition_cad_smooth="CAD 최근접점 집합 반경 1 mm 2차곡면 잔차 std < 0.003 mm")
    # CAD 매끈 판정
    cad_rough1 = np.full(len(idx), np.nan)
    for b in BODIES:
        m = np.nonzero(body == b)[0]
        tq = cKDTree(Q[m])
        cad_rough1[m] = quad_rough(Q[m], tq, np.arange(len(m)), 1.0)
    smooth = cad_rough1 < 0.003
    # (a) variogram
    rep["variogram"] = {}
    for b, (nm, _) in BODIES.items():
        m = (body == b) & inl
        ms = m & smooth
        rep["variogram"][nm] = dict(all=variogram(X[m], p2pl[m]),
                                    cad_smooth=variogram(X[ms], p2pl[ms]) if ms.sum() > 500 else None,
                                    cad_smooth_fraction=float(smooth[body == b].mean()),
                                    rmse_corr_smooth=float(np.sqrt(np.mean(p2pl[ms] ** 2))) if ms.any() else None,
                                    rmse_corr_nonsmooth=float(np.sqrt(np.mean(p2pl[m & ~smooth] ** 2))) if (m & ~smooth).any() else None)
    # (b) 국소 2차곡면 거칠기
    rep["quadric_roughness"] = {}
    treeP = cKDTree(P)
    groups = [("jig", np.nonzero((LAB == 0) & VALID)[0], None)] + [(nm, idx[body == b], b) for b, (nm, _) in BODIES.items()]
    for nm, gidx, b in groups:
        ids = RNG.choice(len(gidx), min(1200, len(gidx)), replace=False)
        d = {}
        for rad in (0.6, 1.5, 3.0):
            rp = quad_rough(P, treeP, gidx[ids], rad)
            d[f"pcd_r{rad}"] = dict(median=float(np.nanmedian(rp)), p75=float(np.nanpercentile(rp, 75)), p90=float(np.nanpercentile(rp, 90)))
            if b is not None:
                mb = np.nonzero(body == b)[0]
                Qb = Q[mb]; tq = cKDTree(Qb)
                rq = quad_rough(Qb, tq, ids, rad)
                sm = smooth[mb][ids] & np.isfinite(rp)
                d[f"cad_closest_r{rad}"] = dict(median=float(np.nanmedian(rq)))
                d[f"pcd_r{rad}_at_cad_smooth"] = dict(n=int(sm.sum()), median=float(np.median(rp[sm])) if sm.any() else None,
                                                      p90=float(np.percentile(rp[sm], 90)) if sm.any() else None)
        rep["quadric_roughness"][nm] = d
    # (c) 입사각 / 경계거리 / 곡률
    inc = np.empty(len(idx))
    for b in BODIES:
        m = body == b
        c = bT[b][:3, 3]
        v = X[m] - c; v /= np.linalg.norm(v, axis=1, keepdims=True)
        inc[m] = np.degrees(np.arccos(np.clip(np.abs((v * N[m]).sum(1)), 0, 1)))
    tree_np = cKDTree(P[~(LAB >= 1)][:, :2])
    edge_d, _ = tree_np.query(P[idx][:, :2])
    _, _, curv, _ = local_plane_stats(P, 0.6, idx, min_nb=6)
    qb = np.nanpercentile(curv, [0, 50, 75, 90, 95, 100])
    rep["vs_incidence_deg"] = binned(inc, p2pl, inl, np.array([0, 10, 20, 30, 45, 60, 90]))
    rep["vs_edge_distance_mm"] = binned(edge_d, p2pl, inl, np.array([0, 0.3, 0.6, 1, 1.5, 2, 3, 5, 100]))
    rep["vs_pcd_curvature_quantile"] = binned(np.nan_to_num(curv, nan=qb[-1]), p2pl, inl, qb)
    # (d) 스케일
    rep["similarity_scale"] = {}
    for b in (2, 3):
        m = (body == b) & inl
        c = X[m].mean(0)
        A = np.c_[np.cross(X[m] - c, N[m]), N[m], ((X[m] - c) * N[m]).sum(1)]
        sol, *_ = np.linalg.lstsq(A, -p2pl[m], rcond=None)
        rep["similarity_scale"][BODIES[b][0]] = dict(scale_ppm=float(sol[6] * 1e6), rmse_before=float(np.sqrt(np.mean(p2pl[m] ** 2))),
                                                     rmse_after=float(np.sqrt(np.mean((p2pl[m] + A @ sol) ** 2))))
    # (e) 센서 필터 제거점
    Ru = residuals(P, SETS, bT, BSC, "unfiltered")
    v = VALID[Ru["idx"]]
    rim = SETS["rim"][Ru["idx"]]
    side = np.abs(Ru["n"][:, 1]) < 0.5
    tin = Ru["p2s"] <= TAU
    rep["sensor_filter"] = dict(
        removed=int((~v).sum()), kept=int(v.sum()),
        removed_p2s_pct=dict(zip(["p50", "p75", "p90"], np.percentile(Ru["p2s"][~v], [50, 75, 90]).round(4).tolist())),
        kept_p2s_pct=dict(zip(["p50", "p75", "p90"], np.percentile(Ru["p2s"][v], [50, 75, 90]).round(4).tolist())),
        removed_within_tau_fraction=float(tin[~v].mean()), kept_within_tau_fraction=float(tin[v].mean()),
        removed_in_rim_fraction=float(rim[~v].mean()), kept_in_rim_fraction=float(rim[v].mean()),
        removed_within_tau_sidewall_fraction=float(side[~v & tin].mean()), kept_within_tau_sidewall_fraction=float(side[v & tin].mean()),
        per_body_removed_fraction={BODIES[b][0]: float((~v[Ru["body"] == b]).mean()) for b in BODIES},
        per_body_rim_removed_fraction={BODIES[b][0]: float((~v[(Ru["body"] == b) & rim]).mean()) if ((Ru["body"] == b) & rim).any() else None for b in BODIES})
    out = rdir("f005") / f"residual_structure_{rigid_exp.split('_')[0]}.json"
    save_json(rep, out)
    print("saved", out)
    for nm, v_ in rep["variogram"].items():
        a = v_["all"]; print(nm, "std %.4f" % a["std"], "rho(1mm,2mm)=%.2f,%.2f" % (a["rho"][3], a["rho"][5]),
                            "smooth frac %.2f" % v_["cad_smooth_fraction"], "rmse smooth/non %.4f/%.4f" % (v_["rmse_corr_smooth"] or 0, v_["rmse_corr_nonsmooth"] or 0))
    for nm, d in rep["quadric_roughness"].items():
        print(nm, {k: round(v_["median"], 4) for k, v_ in d.items() if v_ and v_.get("median") is not None})
    print("scale", rep["similarity_scale"]); print("sensor_filter", {k: v_ for k, v_ in rep["sensor_filter"].items() if not k.startswith("per_body")})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "R12_piecewise_tukey_multistart")
