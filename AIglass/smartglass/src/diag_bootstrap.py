"""F007 진단 (key=bootstrap): H3 — 정합 정확도 vs 잔차 바닥(floor) 분리.

(1) 공간 블록 부트스트랩: body 별 강체 ICP(R12 설정: p2pl, Tukey 0.3, SCHED, R12 변환에서 시작)를 dev 점의
    10 mm 블록(분할 체커보드와 동일 격자, body 국소 CAD x,z) 복원추출 가중으로 재적합 -> 6 자세 파라미터 표준편차,
    본딩 테두리 CAD 점의 카메라 좌표 위치 표준편차. 비교: 5 mm 블록, 점 단위(iid) 부트스트랩, 무가중 재실행(수치 바닥).
(2) [SYNTHETIC] 바닥 시험: 실제 평가점의 CAD 최근접점(완전 표면, R12 자세 = 참값) + 합성 상관 잡음(법선 방향
    가우시안 랜덤장, random Fourier features) -> T_jig 에서 강체 재정합(dev) -> 고정 평가 정의로 RMSE/비율.
    잡음 RMS 대비 RMSE, 참 자세 대비 자세 오차를 보고. 합성 데이터이며 실데이터 검증이 아니다.
(3) N 회 촬영 평균 추정: 잔차의 σ<=s mm 성분이 촬영 간 독립 잡음이라면 그 성분만 1/sqrt(N) 로 감소한다고 가정.
    (a) 기존 분해(residual_decomposition.json) 해석식, (b) 점 단위 저역/고역 분해 시뮬레이션(비율 변화 포함).

원본 데이터/기존 결과는 읽기만 한다. expt.record() 를 호출하지 않는다.
출력: results/f007_diag/bootstrap/
사용: SG_SERIES=v2 python diag_bootstrap.py [part ...]   (part: 1 2 3 fig summary; 기본 전체)
"""
from __future__ import annotations

import json
import sys
import time

import matplotlib
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, save_json, verify_inputs  # noqa: E402
from evaluate import TAU, metrics, residuals  # noqa: E402
from expt import BODY_NAMES, EXP_DIR  # noqa: E402
from icp import MeshTarget, icp  # noqa: E402
from rigid_experiments import BSC, DEV, LAB, P, SCHED, SETS, T_JIG, VALID  # noqa: E402
from scene import inv, transform  # noqa: E402
from segment import BODIES, HOUSING_BODIES, SPLIT_BLOCK  # noqa: E402

OUT = RESULTS / "f007_diag" / "bootstrap"
OUT.mkdir(parents=True, exist_ok=True)
R12 = "R12_piecewise_tukey_multistart"
N10 = "N10_ffd3d_h5_b1_m100_mu0.05"
ICP_KW = dict(mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED)
T12 = {b: np.load(EXP_DIR / R12 / "transforms.npz")[f"T_WC_body{b}"] for b in BODIES}
PARAM_NAMES = ["rx_deg", "ry_deg", "rz_deg", "tx_mm", "ty_mm", "tz_mm"]
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# ---------------------------------------------------------------- 공통 기하 (실데이터, R12 자세)
R_REAL = residuals(P, SETS, T12, BSC, "product")          # product valid 평가점
RIM_REAL = SETS["rim"][R_REAL["idx"]]
CENT = {b: transform(T12[b], P[DEV[LAB[DEV] == b]]).mean(0) for b in BODIES}
RIM_Q = {b: R_REAL["q"][(R_REAL["body"] == b) & RIM_REAL] for b in HOUSING_BODIES}   # 테두리 CAD 점 (W)
RIM_N = {b: R_REAL["n"][(R_REAL["body"] == b) & RIM_REAL] for b in HOUSING_BODIES}
BODY_V = {b: np.vstack([p["vertices"] for p in BSC[b].parts]) for b in BODIES}        # body CAD 정점 (W)


def pose_params(T, T_ref, c):
    """W 좌표계 보정 D = T·T_ref⁻¹ 를 (회전벡터 deg, body 중심 c 에서의 이동 mm) 6 파라미터로."""
    D = T @ inv(T_ref)
    rv = Rotation.from_matrix(D[:3, :3]).as_rotvec()
    return np.r_[np.degrees(rv), D[:3, :3] @ c + D[:3, 3] - c]


def cam_positions(Ts, Q):
    """각 자세 T(camera->W) 에서 CAD 점 Q(W) 의 카메라 좌표 위치 (K, M, 3)."""
    return np.stack([transform(inv(T), Q) for T in Ts])


def spread(Y, n_cam=None):
    """부트스트랩 표본 간 점별 3D 위치 표준편차 (sqrt(trace Cov)), 법선 성분 표준편차."""
    dev = Y - Y.mean(0)
    sd3 = np.sqrt((dev ** 2).sum(2).mean(0))
    out = dict(sd3d_mean_mm=float(sd3.mean()), sd3d_p95_mm=float(np.percentile(sd3, 95)), sd3d_max_mm=float(sd3.max()))
    if n_cam is not None:
        sdn = np.sqrt(((dev * n_cam[None]).sum(2) ** 2).mean(0))
        out.update(sd_normal_mean_mm=float(sdn.mean()), sd_normal_max_mm=float(sdn.max()))
    return out, sd3


def disp_err(T_fit, T_true, Q, n_cam=None):
    """참 자세 대비 CAD 점 카메라 좌표 변위 (mm)."""
    d = transform(inv(T_fit), Q) - transform(inv(T_true), Q)
    a = np.linalg.norm(d, axis=1)
    out = dict(mean_mm=float(a.mean()), max_mm=float(a.max()))
    if n_cam is not None:
        dn = np.abs((d * n_cam).sum(1))
        out.update(normal_mean_mm=float(dn.mean()), normal_max_mm=float(dn.max()))
    return out


def pose_induced_p2pl(Ts, T_ref, b, X=None, N=None):
    """자세 변화 D 가 평가점(product valid, body b)에 유발하는 법선 방향 변위 RMS (mm) — RMSE 기여 상한."""
    m = R_REAL["body"] == b
    X = R_REAL["X"][m] if X is None else X
    N = R_REAL["n"][m] if N is None else N
    v = []
    for T in Ts:
        D = T @ inv(T_ref)
        v.append(np.sqrt(np.mean(((transform(D, X) - X) * N).sum(1) ** 2)))
    return np.array(v)


# ---------------------------------------------------------------- (1) 공간 블록 부트스트랩
def block_ids(b, idx, size):
    Xs = transform(SETS[f"T_body{b}"], P[idx])          # F002 분할과 동일 좌표(라벨링 자세의 body 국소 CAD x,z)
    k = np.c_[np.floor(Xs[:, 0] / size), np.floor(Xs[:, 2] / size)].astype(np.int64)
    _, g = np.unique(k, axis=0, return_inverse=True)
    return g.ravel()


def dev_obj(T, b, idx):
    """dev 전체(무가중) 절단 제곱 손실 mean(min(r², τ²)) — R12 선택 기준과 동일."""
    r = BSC[b].closest(transform(T, P[idx]))
    return float(np.mean(np.where(r["dist"] <= TAU, r["p2pl"] ** 2, TAU ** 2)))


def jackknife_body(b, size=SPLIT_BLOCK):
    """delete-1-block jackknife: 블록 하나씩 제외하고 재적합."""
    idx = DEV[LAB[DEV] == b]
    g = block_ids(b, idx, size)
    Ts = []
    for k in range(int(g.max() + 1)):
        s = g != k
        T, _ = icp(P[idx[s]], MeshTarget(BSC[b]), T12[b], **ICP_KW)
        Ts.append(T)
    return np.array(Ts)


def bootstrap_body(b, scheme, n_rep, rng, Pc=None, T0=None, scenes=None):
    Pc = P if Pc is None else Pc
    T0 = T12[b] if T0 is None else T0
    scenes = BSC if scenes is None else scenes
    idx = DEV[LAB[DEV] == b]
    if scheme.startswith("block"):
        size = float(scheme[5:])
        g = block_ids(b, idx, size)
        G = int(g.max() + 1)
    Ts, conv = [], []
    for _ in range(n_rep):
        if scheme.startswith("block"):
            w = np.bincount(rng.integers(0, G, G), minlength=G)[g].astype(float)
        else:
            w = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx)).astype(float)
        s = w > 0
        T, info = icp(Pc[idx[s]], MeshTarget(scenes[b]), T0, src_weights=w[s], **ICP_KW)
        Ts.append(T); conv.append(info["converged"])
    info = dict(n_dev=int(len(idx)), n_rep=n_rep, converged_frac=float(np.mean(conv)))
    if scheme.startswith("block"):
        cnt = np.bincount(g)
        info.update(n_blocks=G, block_pts_min=int(cnt.min()), block_pts_median=float(np.median(cnt)), block_pts_max=int(cnt.max()))
    return np.array(Ts), info


def part1(n_rep10=200, n_rep5=100, n_rep_iid=100, seed=11):
    rng = np.random.default_rng(seed)
    rep = dict(settings=dict(icp=dict(mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED, start="R12 transform"),
                             data="dev split points only (product valid, label==b)",
                             blocks="F002 분할 격자와 동일 (SETS T_body{b} 자세의 body 국소 CAD x,z 를 size mm 로 floor)",
                             schemes={"block10": n_rep10, "block5": n_rep5, "iid": n_rep_iid},
                             pose_params="D = T_boot·T_R12^-1 (W 좌표 보정): 회전벡터(deg), body dev 중심에서의 이동(mm)",
                             rim_points="R12 자세에서 본딩 테두리 평가점(product valid ∧ rim)의 CAD 최근접점, 카메라 좌표 위치 inv(T)·q"),
               per_body={}, pooled_rim={})
    poses = {}
    all_sd3 = {}
    for b, (nm, _) in BODIES.items():
        idx = DEV[LAB[DEV] == b]
        t0 = time.time()
        T_rerun, inf0 = icp(P[idx], MeshTarget(BSC[b]), T12[b], **ICP_KW)
        d = dict(rerun_from_R12=dict(params=pose_params(T_rerun, T12[b], CENT[b]).tolist(), converged=inf0["converged"],
                                     pose_induced_p2pl_rms_mm=float(pose_induced_p2pl([T_rerun], T12[b], b)[0])))
        if b in HOUSING_BODIES:
            ncam = RIM_N[b] @ T12[b][:3, :3]          # W 법선 -> 카메라 좌표 (R^T n)
            d["rerun_from_R12"]["rim_disp"] = disp_err(T_rerun, T12[b], RIM_Q[b], ncam)
        for scheme, nr in (("block10", n_rep10), ("block5", n_rep5), ("iid", n_rep_iid)):
            Ts, info = bootstrap_body(b, scheme, nr, rng)
            poses[f"{scheme}_body{b}"] = Ts
            prm = np.array([pose_params(T, T12[b], CENT[b]) for T in Ts])
            info.update(param_std=dict(zip(PARAM_NAMES, prm.std(0, ddof=1).tolist())),
                        param_mean_offset_vs_R12=dict(zip(PARAM_NAMES, prm.mean(0).tolist())),
                        rot_std_total_deg=float(np.sqrt((prm[:, :3].var(0, ddof=1)).sum())),
                        trans_std_total_mm=float(np.sqrt((prm[:, 3:].var(0, ddof=1)).sum())))
            obj0 = dev_obj(T12[b], b, idx)
            objs = np.array([dev_obj(T, b, idx) for T in Ts]) / obj0
            degen = objs > 1.10
            info["full_dev_obj_ratio_vs_R12"] = dict(median=float(np.median(objs)), p95=float(np.percentile(objs, 95)),
                                                     max=float(objs.max()), frac_gt_1p10=float(degen.mean()))
            mad = 1.4826 * np.median(np.abs(prm - np.median(prm, 0)), 0)
            info["param_robust_std_mad"] = dict(zip(PARAM_NAMES, mad.tolist()))
            info["param_p95_abs_vs_R12"] = dict(zip(PARAM_NAMES, np.percentile(np.abs(prm), 95, axis=0).tolist()))
            if (~degen).sum() >= 10:
                info["param_std_excl_degenerate"] = dict(zip(PARAM_NAMES, prm[~degen].std(0, ddof=1).tolist()))
            pip = pose_induced_p2pl(Ts, T12[b], b)
            info["pose_induced_p2pl_rms_mm"] = dict(mean=float(pip.mean()), p95=float(np.percentile(pip, 95)))
            Yv = cam_positions(Ts, BODY_V[b])
            info["body_cad_vertices"], _ = spread(Yv)
            if b in HOUSING_BODIES:
                ncam = RIM_N[b] @ T12[b][:3, :3]
                info["rim"], sd3 = spread(cam_positions(Ts, RIM_Q[b]), ncam)
                info["rim"]["n_rim_points"] = int(len(RIM_Q[b]))
                if (~degen).sum() >= 10:
                    info["rim_excl_degenerate"], _ = spread(cam_positions(Ts[~degen], RIM_Q[b]), ncam)
                dm = np.array([disp_err(T, T12[b], RIM_Q[b])["mean_mm"] for T in Ts])
                info["rim_mean_disp_vs_R12_per_replicate_mm"] = dict(median=float(np.median(dm)), p84=float(np.percentile(dm, 84)),
                                                                    p95=float(np.percentile(dm, 95)), max=float(dm.max()))
                all_sd3[(scheme, b)] = sd3
            d[scheme] = info
        Tj = jackknife_body(b)
        G = len(Tj)
        prm = np.array([pose_params(T, T12[b], CENT[b]) for T in Tj])
        jk = dict(n_blocks=G, param_std=dict(zip(PARAM_NAMES, np.sqrt((G - 1) / G * ((prm - prm.mean(0)) ** 2).sum(0)).tolist())))
        if b in HOUSING_BODIES:
            Y = cam_positions(Tj, RIM_Q[b])
            sdj = np.sqrt((G - 1) / G * ((Y - Y.mean(0)) ** 2).sum(2).sum(0))
            jk["rim_sd3d_mean_mm"], jk["rim_sd3d_max_mm"] = float(sdj.mean()), float(sdj.max())
            all_sd3[("jackknife10", b)] = sdj
        pip = pose_induced_p2pl(Tj, T12[b], b)
        jk["pose_induced_p2pl_rms_mm_max_delete1"] = float(pip.max())
        d["jackknife10"] = jk
        poses[f"jackknife10_body{b}"] = Tj
        rep["per_body"][nm] = d
        r = d["block10"]
        print(f"[1] {nm}: blocks={r['n_blocks']} rot_sd={r['rot_std_total_deg']:.4f}deg trans_sd={r['trans_std_total_mm']:.4f}mm "
              f"rim={r.get('rim', {}).get('sd3d_mean_mm', np.nan):.4f}/{r.get('rim', {}).get('sd3d_max_mm', np.nan):.4f}mm "
              f"pip={r['pose_induced_p2pl_rms_mm']['mean']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    for scheme in ("block10", "block5", "iid", "jackknife10"):
        sd = np.concatenate([all_sd3[(scheme, b)] for b in HOUSING_BODIES])
        rep["pooled_rim"][scheme] = dict(sd3d_mean_mm=float(sd.mean()), sd3d_p95_mm=float(np.percentile(sd, 95)),
                                         sd3d_max_mm=float(sd.max()), n=int(len(sd)))
    # R12 multi-start 해 퍼짐 (기록 재해석): dev 목적함수가 최선의 +1% 이내인 해들의 최선해 대비 변위
    r12 = json.loads((EXP_DIR / R12 / "record.json").read_text())["fit"]["per_body"]
    ms = {}
    for nm, v in r12.items():
        o = np.array(v["dev_obj"]); dsp = np.array(v["disp_from_best_mm"])
        near = o <= o.min() * 1.01
        ms[nm] = dict(n_starts=len(o), n_near_opt_1pct=int(near.sum()), disp_near_opt_max_mm=float(dsp[near].max()),
                      disp_near_opt_median_mm=float(np.median(dsp[near])))
    rep["r12_multistart_near_optimal_spread"] = ms
    np.savez_compressed(OUT / "bootstrap_poses.npz", **poses)
    np.savez_compressed(OUT / "bootstrap_rim_sd3d_block10.npz",
                        **{f"q_body{b}": RIM_Q[b] for b in HOUSING_BODIES},
                        **{f"sd3d_body{b}": all_sd3[("block10", b)] for b in HOUSING_BODIES})
    save_json(rep, OUT / "part1_bootstrap.json")
    return rep


# ---------------------------------------------------------------- (2) [SYNTHETIC] 바닥 시험
LAGS = np.array([0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 13, 16, 20.0])
ELLS = np.array([0.3, 0.6, 1.2, 2.4, 4.8, 9.6, 19.2, 40.0])


def emp_cov(X, r, rng, n_q=3000):
    rc = r - r.mean()
    tree = cKDTree(X)
    sel = rng.choice(len(X), min(n_q, len(X)), replace=False)
    nb = len(LAGS) - 1
    g = np.zeros(nb); c = np.zeros(nb); ds = np.zeros(nb)
    for i, lst in zip(sel, tree.query_ball_point(X[sel], LAGS[-1], workers=-1)):
        lst = np.asarray(lst)
        d = np.linalg.norm(X[lst] - X[i], axis=1)
        ok = d > 0
        k = np.searchsorted(LAGS, d[ok], side="right") - 1
        g += np.bincount(k, 0.5 * (rc[lst[ok]] - rc[i]) ** 2, nb); c += np.bincount(k, None, nb); ds += np.bincount(k, d[ok], nb)
    var = float(rc.var())
    lag = ds / np.maximum(c, 1)
    return dict(var=var, lag=lag, cov=var - g / np.maximum(c, 1), n=c)


def fit_cov(ec):
    """C(s) ≈ a0·δ(s) + Σ a_k exp(-s²/2ℓ_k²), a ≥ 0 (NNLS). 분산 식에 가중."""
    ok = ec["n"] > 200
    s = ec["lag"][ok]
    A = np.c_[np.zeros(ok.sum()), np.exp(-s[:, None] ** 2 / (2 * ELLS[None] ** 2))]
    wv = 5.0
    A = np.r_[A, wv * np.ones((1, len(ELLS) + 1))]
    y = np.r_[ec["cov"][ok], wv * ec["var"]]
    a, _ = nnls(A, y)
    return dict(nugget=float(a[0]), amps=a[1:].tolist(), ells=ELLS.tolist(), model_var=float(a.sum()), emp_var=ec["var"])


def rff_field(Q, ell, rng, M=1500, chunk=20000):
    """단위 분산 가우시안 공분산 exp(-d²/2ℓ²) 랜덤장 (random Fourier features)."""
    W = rng.normal(size=(M, 3)) / ell
    ph = rng.uniform(0, 2 * np.pi, M)
    out = np.empty(len(Q))
    for i in range(0, len(Q), chunk):
        out[i:i + chunk] = np.sqrt(2.0 / M) * np.cos(Q[i:i + chunk] @ W.T + ph).sum(1)
    return out


def n10_scenes():
    from nonrigid_experiments import bodies
    dv = np.load(EXP_DIR / N10 / "deformed_vertices.npz")
    sc = {}
    for b, db in bodies().items():
        db.V = np.vstack([dv[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        sc[b] = db.scene()
    return sc


def perfect_surface(scenes):
    """label>=1 의 모든 PCD 점(필터 미적용 포함)에 대해 R12 자세에서의 표면 최근접점·법선 (W)."""
    ia = np.nonzero(LAB >= 1)[0]
    Q = np.empty((len(ia), 3)); Nn = np.empty((len(ia), 3))
    for b in BODIES:
        m = LAB[ia] == b
        r = scenes[b].closest(transform(T12[b], P[ia[m]]))
        Q[m], Nn[m] = r["q"], r["n"]
    return ia, Q, Nn


def synth_cloud(ia, Q, Nn, e):
    Ps = P.copy()
    for b in BODIES:
        m = LAB[ia] == b
        Ps[ia[m]] = transform(inv(T12[b]), Q[m] + e[m, None] * Nn[m])
    return Ps


def run_synth(Ps, scenes, e_all, ia, label, n_boot=0, rng=None):
    t0 = time.time()
    Tf, conv = {}, True
    for b in BODIES:
        idx = DEV[LAB[DEV] == b]
        Tf[b], info = icp(Ps[idx], MeshTarget(scenes[b]), T_JIG, **ICP_KW)
        conv &= info["converged"]
    m_fit, R = metrics(Ps, SETS, Tf, scenes, BODY_NAMES)
    m_true, _ = metrics(Ps, SETS, T12, scenes, BODY_NAMES)
    # 주입 잡음 RMS: 평가 집합(product valid) 위 전체 / 대응점(같은 점 집합)
    pos = np.full(len(P), -1); pos[ia] = np.arange(len(ia))
    e_eval = e_all[pos[R["idx"]]]
    inl = R["p2s"] <= TAU
    rim = SETS["rim"][R["idx"]]; val = SETS["split"][R["idx"]] == 1
    inj = dict(product_all=float(np.sqrt(np.mean(e_eval ** 2))),
               product_all_corr=float(np.sqrt(np.mean(e_eval[inl] ** 2))),
               product_val_corr=float(np.sqrt(np.mean(e_eval[inl & val] ** 2))),
               rim_val_corr=float(np.sqrt(np.mean(e_eval[inl & val & rim] ** 2))))
    pose = {}
    for b, (nm, _) in BODIES.items():
        d = dict(params=pose_params(Tf[b], T12[b], CENT[b]).tolist(),
                 pose_induced_p2pl_rms_mm=float(pose_induced_p2pl([Tf[b]], T12[b], b)[0]),
                 body_vertices=disp_err(Tf[b], T12[b], BODY_V[b]))
        if b in HOUSING_BODIES:
            d["rim"] = disp_err(Tf[b], T12[b], RIM_Q[b], RIM_N[b] @ T12[b][:3, :3])
        pose[nm] = d
    rim_all = np.concatenate([np.linalg.norm(transform(inv(Tf[b]), RIM_Q[b]) - transform(inv(T12[b]), RIM_Q[b]), axis=1)
                              for b in HOUSING_BODIES])
    keys = ("product_all", "product_val", "rim_all", "rim_val", "product_val_unfiltered", "rim_val_unfiltered")
    pick = lambda m: {k: dict(rmse=m[k].get("rmse_p2pl"), ratio=m[k]["ratio"], n_corr=m[k]["n_corr"]) for k in keys}
    boot = None
    if n_boot:
        # 부트스트랩 보정(calibration): 합성 구름에서 block10 부트스트랩 퍼짐 vs 참값 대비 실제 오차
        boot = {}
        for b in HOUSING_BODIES:
            Ts, _ = bootstrap_body(b, "block10", n_boot, rng, Pc=Ps, T0=Tf[b], scenes=scenes)
            sp, _ = spread(cam_positions(Ts, RIM_Q[b]), RIM_N[b] @ T12[b][:3, :3])
            boot[BODIES[b][0]] = dict(boot_rim_sd3d_mean_mm=sp["sd3d_mean_mm"], boot_rim_sd_normal_mean_mm=sp["sd_normal_mean_mm"],
                                      actual_rim_err_mean_mm=pose[BODIES[b][0]]["rim"]["mean_mm"],
                                      actual_rim_err_normal_mean_mm=pose[BODIES[b][0]]["rim"]["normal_mean_mm"])
    out = dict(label=label, converged=bool(conv), injected_rms=inj, metrics_fitted_pose=pick(m_fit), bootstrap_calibration=boot,
               metrics_true_pose=pick(m_true), pose_error=pose,
               rim_pooled_disp_mm=dict(mean=float(rim_all.mean()), max=float(rim_all.max())),
               time_s=time.time() - t0)
    print(f"[2] {label}: inj(prod corr)={inj['product_all_corr']:.4f} RMSE prod val={m_fit['product_val']['rmse_p2pl']:.4f} "
          f"(true pose {m_true['product_val']['rmse_p2pl']:.4f}) ratio={m_fit['product_val']['ratio']:.3f} "
          f"rim disp mean/max={rim_all.mean():.4f}/{rim_all.max():.4f}mm", flush=True)
    return out


def part2(n_seed=4, n_seed_vm=8, n_boot=40, seed=23):
    rng = np.random.default_rng(seed)
    rep = dict(SYNTHETIC=True, note="합성 데이터 시험 (방법 검증용). 실데이터 검증 아님.",
               construction="x_syn = q + e(q)·n, q/n: 실제 PCD 점(label>=1)의 R12 자세 CAD 최근접점/법선 (참 자세 = R12). "
                            "e: 법선 방향 스칼라 가우시안 랜덤장 (RFF, 공분산 exp(-d²/2ℓ²)). 재정합: body 별 dev 점, T_jig 시작, R12 ICP 설정. "
                            "평가: evaluate.metrics (고정 정의) 에 합성 P' (같은 인덱싱) 투입.",
               variogram={}, scenarios={})
    # 측정 잔차 공분산 (R12 대응점) -> 혼합 모델
    inl = R_REAL["p2s"] <= TAU
    fits = {}
    for b, (nm, _) in BODIES.items():
        m = (R_REAL["body"] == b) & inl
        ec = emp_cov(R_REAL["X"][m], R_REAL["p2pl"][m], rng)
        f = fit_cov(ec)
        fits[b] = f
        rho = ec["cov"] / ec["var"]
        half = float(np.interp(0.5, rho[::-1], ec["lag"][::-1])) if (rho < 0.5).any() else None
        rep["variogram"][nm] = dict(emp_lag_mm=ec["lag"].tolist(), emp_cov=ec["cov"].tolist(), emp_n=ec["n"].tolist(),
                                    emp_std=float(np.sqrt(ec["var"])), rho_half_lag_mm=half, fit=f)
        print(f"[2] cov fit {nm}: std={np.sqrt(ec['var']):.4f} rho=0.5 at {half} mm amps="
              + " ".join(f"{l}:{np.sqrt(a):.3f}" for l, a in zip(ELLS, f["amps"]) if a > 1e-6) + f" nug={np.sqrt(f['nugget']):.3f}")
    # (이름, ℓ, seed 수, 부트스트랩 보정 반복 수)
    scen_rigid = [("S0_perfect", None, 1, 0), ("S1_white_rms0.12", 0.0, 3, 0), ("S2_gauss_l1_rms0.12", 1.0, n_seed, n_boot),
                  ("S3_gauss_l2_rms0.12", 2.0, n_seed, 0), ("S4_gauss_l8_rms0.12", 8.0, n_seed, 0),
                  ("S5_variogram_matched", "vm", n_seed_vm, n_boot)]
    for surf in ("R12_cad", "N10_deformed"):
        scenes = BSC if surf == "R12_cad" else n10_scenes()
        ia, Q, Nn = perfect_surface(scenes)
        lab_ia = LAB[ia]
        sl = scen_rigid if surf == "R12_cad" else [s for s in scen_rigid if s[0] in ("S0_perfect", "S2_gauss_l1_rms0.12", "S5_variogram_matched")]
        for name, ell, ns, nb in sl:
            runs = []
            for k in range(ns if surf == "R12_cad" else min(ns, 2)):
                if ell is None:
                    e = np.zeros(len(ia))
                elif ell == "vm":
                    e = np.zeros(len(ia))
                    for kk, l in enumerate(ELLS):
                        f = rff_field(Q, l, rng)
                        for b in BODIES:
                            e[lab_ia == b] += np.sqrt(fits[b]["amps"][kk]) * f[lab_ia == b]
                    z = rng.normal(size=len(ia))
                    for b in BODIES:
                        e[lab_ia == b] += np.sqrt(fits[b]["nugget"]) * z[lab_ia == b]
                elif ell == 0.0:
                    e = 0.12 * rng.normal(size=len(ia))
                else:
                    e = 0.12 * rff_field(Q, ell, rng)
                Ps = synth_cloud(ia, Q, Nn, e)
                runs.append(run_synth(Ps, scenes, e, ia, f"{surf}/{name}/seed{k}", n_boot=nb if surf == "R12_cad" else 0, rng=rng))
            rep["scenarios"][f"{surf}/{name}"] = dict(runs=runs, agg=agg_runs(runs))
        save_json(rep, OUT / "part2_synthetic_floor.json")
    return rep


def agg_runs(runs):
    f = lambda g: dict(mean=float(np.mean(g)), min=float(np.min(g)), max=float(np.max(g)))
    cal = None
    if runs[0].get("bootstrap_calibration"):
        cal = {}
        for nm in runs[0]["bootstrap_calibration"]:
            bs = [r["bootstrap_calibration"][nm]["boot_rim_sd3d_mean_mm"] for r in runs]
            ac = [r["bootstrap_calibration"][nm]["actual_rim_err_mean_mm"] for r in runs]
            cal[nm] = dict(mean_boot_rim_sd3d_mm=float(np.mean(bs)), rms_actual_rim_err_mm=float(np.sqrt(np.mean(np.square(ac)))),
                           ratio_actual_over_boot=float(np.sqrt(np.mean(np.square(ac))) / np.mean(bs)))
    return dict(n=len(runs), bootstrap_calibration=cal,
                injected_product_all_corr=f([r["injected_rms"]["product_all_corr"] for r in runs]),
                injected_product_val_corr=f([r["injected_rms"]["product_val_corr"] for r in runs]),
                rmse_product_val=f([r["metrics_fitted_pose"]["product_val"]["rmse"] for r in runs]),
                rmse_product_val_true_pose=f([r["metrics_true_pose"]["product_val"]["rmse"] for r in runs]),
                rmse_rim_val=f([r["metrics_fitted_pose"]["rim_val"]["rmse"] for r in runs]),
                ratio_product_val=f([r["metrics_fitted_pose"]["product_val"]["ratio"] for r in runs]),
                rim_disp_mean_mm=f([r["rim_pooled_disp_mm"]["mean"] for r in runs]),
                rim_disp_max_mm=f([r["rim_pooled_disp_mm"]["max"] for r in runs]),
                pose_induced_p2pl_max_body_mm=f([max(v["pose_induced_p2pl_rms_mm"] for v in r["pose_error"].values()) for r in runs]))


# ---------------------------------------------------------------- (3) N 회 촬영 평균 추정
NS = [1, 2, 4, 8, 16, 32, np.inf]


def lowpass_points(Xq, Xs, rs, s, rng, max_nb=800, chunk=4000):
    """Xq 위치에서 소스(Xs, rs) 의 가우시안(σ=s, 반경 2.5s) 가중 평균. 소스 과밀 시 무작위 부분표본."""
    ts = cKDTree(Xs)
    probe = rng.choice(len(Xq), min(300, len(Xq)), replace=False)
    expect = np.mean([len(l) for l in ts.query_ball_point(Xq[probe], 2.5 * s)])
    if expect > max_nb:
        keep = rng.choice(len(Xs), max(int(len(Xs) * max_nb / expect), 50), replace=False)
        Xs, rs = Xs[keep], rs[keep]
        ts = cKDTree(Xs)
    out = np.zeros(len(Xq))
    for i in range(0, len(Xq), chunk):
        tq = cKDTree(Xq[i:i + chunk])
        sd = tq.sparse_distance_matrix(ts, 2.5 * s, output_type="ndarray")
        w = np.exp(-sd["v"] ** 2 / (2 * s * s))
        n = len(Xq[i:i + chunk])
        num = np.bincount(sd["i"], w * rs[sd["j"]], n); den = np.bincount(sd["i"], w, n)
        out[i:i + chunk] = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
    return out


def part3(seed=31):
    rng = np.random.default_rng(seed)
    dec = json.loads((RESULTS / "f005_v2" / "residual_decomposition.json").read_text())
    rep = dict(assumption="잔차의 σ<=s mm 고역 성분이 촬영(또는 자세)마다 독립인 0-평균 잡음이고 나머지(저역)는 고정이라고 가정. "
                          "N 회 평균 시 고역 성분 RMS 가 1/sqrt(N) 로 감소. 이 가정 자체는 단일 촬영 데이터로 검증 불가 (가설).",
               analytic={}, pointwise={}, jig_level_only={})
    # (a) 해석식 (기존 분해, 대응점 집합 고정)
    for exp in (R12, N10):
        Rz = np.load(EXP_DIR / exp / "residuals.npz")
        inl = Rz["p2s"] <= TAU
        rim = SETS["rim"][Rz["idx"]]
        tot = dict(product=float(np.sqrt(np.mean(Rz["p2pl"][inl].astype(float) ** 2))),
                   rim=float(np.sqrt(np.mean(Rz["p2pl"][inl & rim].astype(float) ** 2))))
        a = {}
        for region in ("product", "rim"):
            a[region] = {"total_rmse_corr": tot[region]}
            for s, v in dec[exp][region].items():
                hi, lo = v["rmse_high"], v["rmse_low"]
                a[region][s] = {f"N{n}": dict(keep_total=float(np.sqrt(max(tot[region] ** 2 - hi ** 2 * (1 - 1 / n), 0))),
                                              low_plus_high=float(np.sqrt(lo ** 2 + hi ** 2 / n))) for n in NS}
        rep["analytic"][exp] = a
        # 지그 수준 고역(σ=3mm: 0.040 mm)만 독립 잡음일 때 (비관적)
        jh = dec["jig"]["jig"]["3.0mm"]["rmse_high"]
        rep["jig_level_only"][exp] = dict(jig_high_3mm=jh, **{f"N{n}": float(np.sqrt(tot["product"] ** 2 - jh ** 2 * (1 - 1 / n))) for n in NS})
    # (b) 점 단위 시뮬레이션 (비율 변화 포함, 낙관적: p2s<=1mm 점까지 고역 감소 적용)
    for exp in (R12, N10):
        Rz = np.load(EXP_DIR / exp / "residuals.npz")
        idx, r, p2s, body = Rz["idx"], Rz["p2pl"].astype(float), Rz["p2s"].astype(float), Rz["body"]
        X = np.empty((len(idx), 3))
        for b in BODIES:
            m = body == b
            X[m] = transform(T12[b], P[idx[m]])
        inl = p2s <= TAU
        rim = SETS["rim"][idx]; val = SETS["split"][idx] == 1
        tang2 = np.maximum(p2s ** 2 - r ** 2, 0)
        res = {}
        for s in (1.0, 2.0, 3.0):
            rL = np.zeros(len(idx))
            for b in BODIES:
                m = body == b
                rL[m] = lowpass_points(X[m], X[m & inl], r[m & inl], s, rng)
            hi_rms = float(np.sqrt(np.mean((r[inl] - rL[inl]) ** 2))); lo_rms = float(np.sqrt(np.mean(rL[inl] ** 2)))
            d = dict(check_rmse_high_corr=hi_rms, check_rmse_low_corr=lo_rms)
            for n in NS:
                cand = p2s <= 1.0
                rN = np.where(cand, rL + (r - rL) / np.sqrt(n), r)
                p2sN = np.where(cand, np.sqrt(tang2 + rN ** 2), p2s)
                iN = p2sN <= TAU
                row = {}
                for nm, msk in (("product_all", np.ones(len(idx), bool)), ("product_val", val), ("rim_all", rim), ("rim_val", rim & val)):
                    ii = iN & msk
                    fixed = inl & msk
                    row[nm] = dict(rmse_newcorr=float(np.sqrt(np.mean(rN[ii] ** 2))), ratio=float(ii.sum() / msk.sum()),
                                   rmse_fixedcorr=float(np.sqrt(np.mean(rN[fixed] ** 2))))
                d[f"N{n}"] = row
            res[f"{s}mm"] = d
            print(f"[3] {exp[:3]} s={s}: hi={hi_rms:.4f} lo={lo_rms:.4f} | N=4 prod val {d['N4']['product_val']['rmse_newcorr']:.4f}/"
                  f"{d['N4']['product_val']['ratio']:.3f} rim val {d['N4']['rim_val']['rmse_newcorr']:.4f}/{d['N4']['rim_val']['ratio']:.3f} | "
                  f"N=inf prod val {d['Ninf']['product_val']['rmse_newcorr']:.4f}", flush=True)
        rep["pointwise"][exp] = res
    save_json(rep, OUT / "part3_averaging.json")
    return rep


# ---------------------------------------------------------------- 그림
def _style(ax):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def figures():
    p1 = json.loads((OUT / "part1_bootstrap.json").read_text())
    p2 = json.loads((OUT / "part2_synthetic_floor.json").read_text())
    p3 = json.loads((OUT / "part3_averaging.json").read_text())
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "text.color": INK, "axes.labelcolor": INK})
    # Fig 1: 부트스트랩 (하우징 body; SPK 는 블록 3~4개로 부트스트랩 퇴화 -> 그림 제외, JSON 에만 기록)
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.4), gridspec_kw=dict(width_ratios=[1.05, 1.1, 1.2]))
    hn = [BODIES[b][0] for b in HOUSING_BODIES]
    cal = p2["scenarios"]["R12_cad/S5_variogram_matched"]["agg"]["bootstrap_calibration"]
    rows = [("real: iid points", [p1["per_body"][n]["iid"]["rim"]["sd3d_mean_mm"] for n in hn]),
            ("real: block 5 mm", [p1["per_body"][n]["block5"]["rim"]["sd3d_mean_mm"] for n in hn]),
            ("real: block 10 mm", [p1["per_body"][n]["block10"]["rim"]["sd3d_mean_mm"] for n in hn]),
            ("real: jackknife 10 mm", [p1["per_body"][n]["jackknife10"]["rim_sd3d_mean_mm"] for n in hn]),
            ("SYNTH vario-matched: block 10 mm", [cal[n]["mean_boot_rim_sd3d_mm"] for n in hn]),
            ("SYNTH vario-matched: actual error (RMS)", [cal[n]["rms_actual_rim_err_mm"] for n in hn])]
    x = np.arange(len(hn)); wd = 0.13
    for k, (lab, v) in enumerate(rows):
        ax[0].bar(x + (k - 2.5) * wd, v, wd * 0.9, color=COL[k], label=lab)
    ax[0].set_xticks(x, hn); ax[0].set_ylabel("mm"); _style(ax[0])
    ax[0].set_title("bonding-rim CAD point position std (3D, mean over rim)")
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    ax[0].set_ylim(0, 0.62)
    prm = ["rx_deg", "ry_deg", "rz_deg", "tx_mm", "ty_mm", "tz_mm"]
    x2 = np.arange(6); wd2 = 0.27
    for k, n in enumerate(hn):
        ax[1].bar(x2 + (k - 1) * wd2, [p1["per_body"][n]["block10"]["param_std"][q] for q in prm], wd2 * 0.9, color=COL[k], label=n)
    ax[1].set_xticks(x2, ["rx (deg)", "ry (deg)", "rz (deg)", "tx (mm)", "ty (mm)", "tz (mm)"])
    ax[1].set_title("block-10 mm bootstrap std of 6 pose parameters (W frame, about body centroid)")
    ax[1].legend(frameon=False, fontsize=8); _style(ax[1])
    rb = np.load(OUT / "bootstrap_rim_sd3d_block10.npz")
    vmax = max(float(rb[f"sd3d_body{b}"].max()) for b in HOUSING_BODIES)
    for b in HOUSING_BODIES:
        q = rb[f"q_body{b}"]; sd = rb[f"sd3d_body{b}"]
        sc_ = ax[2].scatter(q[:, 0], q[:, 2], c=sd * 1000, s=0.6, cmap="Blues", vmin=0, vmax=vmax * 1000)
    plt.colorbar(sc_, ax=ax[2], fraction=0.03, label="rim CAD point position std (µm)")
    ax[2].set_aspect("equal"); ax[2].set_xlabel("X_W (mm)"); ax[2].set_ylabel("Z_W (mm)")
    pr = p1["pooled_rim"]["block10"]
    ax[2].set_title(f"real data, block-10 bootstrap: rim position std\n(mean {pr['sd3d_mean_mm'] * 1000:.0f} µm, max {pr['sd3d_max_mm'] * 1000:.0f} µm)")
    _style(ax[2])
    plt.tight_layout(); plt.savefig(OUT / "fig1_bootstrap.png", dpi=110); plt.close()

    # Fig 2: 합성 바닥 시험
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw=dict(width_ratios=[1, 1.15]))
    groups = [("white", ["R12_cad/S1_white_rms0.12"]), ("Gauss l=1 mm", ["R12_cad/S2_gauss_l1_rms0.12", "N10_deformed/S2_gauss_l1_rms0.12"]),
              ("Gauss l=2 mm", ["R12_cad/S3_gauss_l2_rms0.12"]), ("Gauss l=8 mm", ["R12_cad/S4_gauss_l8_rms0.12"]),
              ("variogram-matched", ["R12_cad/S5_variogram_matched", "N10_deformed/S5_variogram_matched"])]
    for i, (g, keys) in enumerate(groups):
        for k in keys:
            runs = p2["scenarios"][k]["runs"]
            inj = [r["injected_rms"]["product_val_corr"] for r in runs]
            rm = [r["metrics_fitted_pose"]["product_val"]["rmse"] for r in runs]
            dm = [r["rim_pooled_disp_mm"]["mean"] for r in runs]
            mk = "o" if k.startswith("R12") else "s"
            ax[0].scatter(inj, rm, s=48, color=COL[i], marker=mk, edgecolor="white", lw=1.2, zorder=3,
                          label=f"{g} ({'CAD' if mk == 'o' else 'N10 mesh'})")
            xx = i + (0.12 if mk == "s" else -0.12) + np.linspace(-0.05, 0.05, len(dm))
            ax[1].scatter(xx, dm, s=48, color=COL[i], marker=mk, edgecolor="white", lw=1.2, zorder=3)
    lim = [0.07, 0.14]
    ax[0].plot(lim, lim, color=INK2, lw=1, ls="--"); ax[0].text(0.124, 0.127, "RMSE = injected", color=INK2, rotation=35, fontsize=8)
    ax[0].axhline(0.1307, color=COL[7], lw=1); ax[0].text(0.0705, 0.1318, "real R12 product val RMSE 0.1307", color=INK2, fontsize=8)
    ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel("injected noise RMS on the same correspondences, product val (mm)")
    ax[0].set_ylabel("RMSE product val after rigid re-registration (mm)")
    ax[0].set_title("[SYNTHETIC] evaluation RMSE ≈ injected surface noise"); _style(ax[0])
    ax[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    real10 = p1["pooled_rim"]["block10"]["sd3d_mean_mm"]; realiid = p1["pooled_rim"]["iid"]["sd3d_mean_mm"]
    ax[1].axhline(real10, color=INK2, lw=1, ls="--"); ax[1].text(4.45, real10 + 0.006, f"real block-10 bootstrap std {real10:.2f}", ha="right", color=INK2, fontsize=8)
    ax[1].axhline(realiid, color=INK2, lw=1, ls=":"); ax[1].text(4.45, realiid + 0.006, f"real iid bootstrap std {realiid:.2f}", ha="right", color=INK2, fontsize=8)
    ax[1].set_xticks(range(len(groups)), [g for g, _ in groups]); ax[1].set_ylim(0, 0.36)
    ax[1].set_ylabel("rim CAD point pose error vs truth, mean (mm)")
    ax[1].set_title("[SYNTHETIC] pose error grows with noise correlation length\n(o: CAD surface, □: N10 mesh; S0 perfect surface = 0.000)")
    _style(ax[1])
    plt.tight_layout(); plt.savefig(OUT / "fig2_synthetic_floor.png", dpi=110); plt.close()

    # Fig 3: 공분산(상관계수) 적합
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 5))
    for i, (nm, v) in enumerate(p2["variogram"].items()):
        lag = np.array(v["emp_lag_mm"]); cov = np.array(v["emp_cov"]); ok = np.array(v["emp_n"]) > 200
        f = v["fit"]; s_ = np.linspace(0, 20, 300); var = f["emp_var"]
        model = sum(a * np.exp(-s_ ** 2 / (2 * l ** 2)) for a, l in zip(f["amps"], f["ells"]))
        ax.plot(lag[ok], cov[ok] / var, "o", color=COL[i], ms=5, label=f"{nm} (std {np.sqrt(var):.3f} mm)")
        ax.plot(s_, model / var, "-", color=COL[i], lw=2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("lag (mm)"); ax.set_ylabel("correlation ρ(lag) of R12 residual")
    ax.set_title("measured residual correlation (dots) vs Gaussian-mixture model (lines)"); _style(ax); ax.legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "fig3_covariance_fit.png", dpi=110); plt.close()

    # Fig 4: N 회 평균
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ns = [1, 2, 4, 8, 16, 32]
    i = 0
    for exp, tag in ((R12, "R12"), (N10, "N10")):
        for s in ("1.0mm", "3.0mm"):
            for reg, ls in (("product_val", "-"), ("rim_val", "--")):
                d = p3["pointwise"][exp][s]
                ax[0].plot(ns, [d[f"N{n}"][reg]["rmse_newcorr"] for n in ns], ls, marker="o", ms=5, lw=2, color=COL[i % 8],
                           label=f"{tag} {reg} σ≤{s}")
                ax[1].plot(ns, [d[f"N{n}"][reg]["ratio"] for n in ns], ls, marker="o", ms=5, lw=2, color=COL[i % 8])
            i += 1
    ax[0].axhline(0.1, color=COL[7], lw=1); ax[1].axhline(0.9, color=COL[7], lw=1)
    for a, yl in ((ax[0], "RMSE p2pl (mm)"), (ax[1], "correspondence ratio")):
        a.set_xscale("log", base=2); a.set_xticks(ns, [str(n) for n in ns]); a.set_xlabel("captures averaged N (hypothetical)")
        a.set_ylabel(yl); _style(a)
    ax[0].set_title("IF the σ≤s component were independent noise: RMSE vs N"); ax[0].legend(frameon=False, fontsize=7, ncol=2)
    ax[1].set_title("ratio vs N (optimistic: points with p2s≤1 mm re-scored)")
    plt.tight_layout(); plt.savefig(OUT / "fig4_averaging.png", dpi=110); plt.close()


def summary():
    """part JSON 들에서 핵심 수치만 모아 summary.json 작성."""
    p1 = json.loads((OUT / "part1_bootstrap.json").read_text())
    p2 = json.loads((OUT / "part2_synthetic_floor.json").read_text())
    p3 = json.loads((OUT / "part3_averaging.json").read_text())
    r4 = lambda v: None if v is None else round(float(v), 4)
    hn = [BODIES[b][0] for b in HOUSING_BODIES]
    boot = {}
    for nm, v in p1["per_body"].items():
        d = {}
        for sc in ("block10", "block5", "iid"):
            x = v[sc]
            d[sc] = dict(n_blocks=x.get("n_blocks"), n_rep=x["n_rep"], converged_frac=r4(x["converged_frac"]),
                         param_std={k: r4(q) for k, q in x["param_std"].items()},
                         param_robust_std_mad={k: r4(q) for k, q in x["param_robust_std_mad"].items()},
                         frac_replicates_full_dev_obj_gt_1p10=r4(x["full_dev_obj_ratio_vs_R12"]["frac_gt_1p10"]),
                         pose_induced_p2pl_rms_mean_mm=r4(x["pose_induced_p2pl_rms_mm"]["mean"]))
            if "rim" in x:
                d[sc]["rim_sd3d_mean_max_mm"] = [r4(x["rim"]["sd3d_mean_mm"]), r4(x["rim"]["sd3d_max_mm"])]
                d[sc]["rim_sd_normal_mean_max_mm"] = [r4(x["rim"]["sd_normal_mean_mm"]), r4(x["rim"]["sd_normal_max_mm"])]
                if "rim_excl_degenerate" in x:
                    d[sc]["rim_sd3d_mean_max_excl_degenerate_mm"] = [r4(x["rim_excl_degenerate"]["sd3d_mean_mm"]),
                                                                     r4(x["rim_excl_degenerate"]["sd3d_max_mm"])]
        jk = v["jackknife10"]
        d["jackknife10"] = dict(n_blocks=jk["n_blocks"], param_std={k: r4(q) for k, q in jk["param_std"].items()},
                                rim_sd3d_mean_max_mm=[r4(jk.get("rim_sd3d_mean_mm")), r4(jk.get("rim_sd3d_max_mm"))])
        d["rerun_from_R12_numerical_floor"] = dict(params=[r4(q) for q in v["rerun_from_R12"]["params"]],
                                                   rim_disp_mean_max_mm=[r4(v["rerun_from_R12"]["rim_disp"]["mean_mm"]),
                                                                         r4(v["rerun_from_R12"]["rim_disp"]["max_mm"])]
                                                   if "rim_disp" in v["rerun_from_R12"] else None)
        d["reliable"] = nm in hn
        boot[nm] = d
    syn = {}
    for k, v in p2["scenarios"].items():
        a = v["agg"]
        syn[k] = dict(n_seeds=a["n"], injected_rms_product_val_corr=r4(a["injected_product_val_corr"]["mean"]),
                      rmse_product_val_fitted=r4(a["rmse_product_val"]["mean"]),
                      rmse_product_val_true_pose=r4(a["rmse_product_val_true_pose"]["mean"]),
                      rmse_rim_val_fitted=r4(a["rmse_rim_val"]["mean"]), ratio_product_val=r4(a["ratio_product_val"]["mean"]),
                      rim_pose_err_mean_mm=r4(a["rim_disp_mean_mm"]["mean"]), rim_pose_err_max_mm=r4(a["rim_disp_max_mm"]["max"]),
                      bootstrap_calibration=a["bootstrap_calibration"])
    cal = p2["scenarios"]["R12_cad/S5_variogram_matched"]["agg"]["bootstrap_calibration"]
    real_vs_syn = {n: dict(real_block10_rim_sd3d_mean=r4(p1["per_body"][n]["block10"]["rim"]["sd3d_mean_mm"]),
                           synth_vm_block10_rim_sd3d_mean=r4(cal[n]["mean_boot_rim_sd3d_mm"]),
                           synth_vm_actual_rim_err_rms=r4(cal[n]["rms_actual_rim_err_mm"]),
                           real_over_synth=r4(p1["per_body"][n]["block10"]["rim"]["sd3d_mean_mm"] / cal[n]["mean_boot_rim_sd3d_mm"]))
                   for n in hn}
    avg = {}
    for exp, tag in ((R12, "R12"), (N10, "N10")):
        for sc in ("1.0mm", "2.0mm", "3.0mm"):
            d = p3["pointwise"][exp][sc]
            avg[f"{tag}_sigma<={sc}"] = {reg: {f"N{n}": [r4(d[f'N{n}'][reg]["rmse_newcorr"]), r4(d[f'N{n}'][reg]["ratio"])]
                                               for n in ("1", "2", "4", "8", "16", "inf")} for reg in ("product_val", "rim_val")}
    out = dict(
        key="bootstrap", series="v2", synthetic_parts_labelled=True,
        part1_block_bootstrap_real=dict(
            settings=p1["settings"], per_body=boot,
            pooled_rim_sd3d_mm={k: dict(mean=r4(v["sd3d_mean_mm"]), p95=r4(v["sd3d_p95_mm"]), max=r4(v["sd3d_max_mm"]))
                                for k, v in p1["pooled_rim"].items()},
            r12_multistart_near_optimal_spread=p1["r12_multistart_near_optimal_spread"],
            note="SPK_R/SPK_L 은 dev 10mm 블록이 3~4개뿐이라 블록 부트스트랩이 퇴화(일부 반복 발산) — 신뢰 불가. 본딩 테두리는 하우징 3개만."),
        part2_synthetic_floor_SYNTHETIC=dict(scenarios=syn, real_vs_synthetic_bootstrap=real_vs_syn,
                                             covariance_model={nm: dict(std=r4(v["emp_std"]), rho_half_lag_mm=r4(v["rho_half_lag_mm"]))
                                                               for nm, v in p2["variogram"].items()}),
        part3_averaging_HYPOTHETICAL=dict(assumption=p3["assumption"], pointwise_val_rmse_ratio=avg,
                                          jig_level_only_product_all=p3["jig_level_only"]),
        files=sorted(str(f.relative_to(RESULTS.parent)) for f in OUT.iterdir() if f.is_file()))
    save_json(out, OUT / "summary.json")
    return out


if __name__ == "__main__":
    parts = sys.argv[1:] or ["1", "2", "3", "fig"]
    inputs_before = verify_inputs()
    t0 = time.time()
    if "1" in parts:
        part1()
    if "2" in parts:
        part2()
    if "3" in parts:
        part3()
    if "fig" in parts:
        figures()
    if "summary" in parts or "fig" in parts:
        summary()
    inputs_after = verify_inputs()
    save_json(dict(before=inputs_before, after=inputs_after, unchanged=inputs_before == inputs_after,
                   runtime_s=time.time() - t0, parts=parts), OUT / f"inputs_check_{'_'.join(parts)}.json")
    print("done", time.time() - t0)
