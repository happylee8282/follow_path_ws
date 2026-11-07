"""F009/F004: 강체 정합 알고리즘 비교 (Baseline A/B). 적합은 dev 분할 점만 사용, 평가는 고정 정의.

사용: python rigid_experiments.py [EXP_ID ...]   (인자 없으면 전체)
"""
from __future__ import annotations

import sys
import time

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from cad_io import load_cached
from common import load_pcd, load_points, local_plane_stats
from evaluate import load_sets
from expt import record
from icp import MeshTarget, PointTarget, icp
from scene import CAD_CACHE, CadScene, inv, transform
from segment import BODIES

P = load_points()  # v3: 필터 적용 PCD (SG_PCD_FILTER), 기본은 원본
SETS = load_sets()
PARTS = load_cached(CAD_CACHE)
FULL = CadScene(PARTS)
PROD = CadScene(PARTS, groups=("product",))
BSC = {b: CadScene(PARTS, groups=("product",), names=ns) for b, (_, ns) in BODIES.items()}
T_JIG = SETS["T_jig"]
LAB, VALID, SPLIT = SETS["label"], SETS["valid"], SETS["split"]
DEV = np.nonzero((LAB >= 1) & VALID & (SPLIT == 0))[0]
SCHED = [(3.0, 30), (1.5, 30), (0.75, 80), (0.5, 150)]


def same_T(T):
    return {b: T for b in BODIES}


def cad_visible_samples(T_WC, step_mm=0.25, bodies=None):
    """카메라 시점에서 CAD 제품 가시 표면 샘플 (W 좌표, 법선은 카메라 방향). 지그 가림 포함."""
    c = T_WC[:3, 3]
    Xp = transform(T_WC, P[(LAB >= 1) & VALID])
    dirs = Xp - c
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    # 카메라 광축 기준 각도 격자
    R = T_WC[:3, :3]
    zc, xc, yc = R[:, 2], R[:, 0], R[:, 1]
    a = np.arctan2(dirs @ xc, dirs @ zc); bb = np.arctan2(dirs @ yc, dirs @ zc)
    da = step_mm / 515.0
    A, B = np.meshgrid(np.arange(a.min() - 0.01, a.max() + 0.01, da), np.arange(bb.min() - 0.01, bb.max() + 0.01, da), indexing="ij")
    D = np.tan(A.ravel())[:, None] * xc + np.tan(B.ravel())[:, None] * yc + zc
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    r = FULL.raycast(np.tile(c, (len(D), 1)), D)
    hit = r["hit"] & (FULL.groups[np.clip(r["part"], 0, None)] == "product")
    X = c + D[hit] * r["t"][hit, None]
    N = r["n"][hit]
    N *= -np.sign((N * D[hit]).sum(1))[:, None]
    part = r["part"][hit]
    name2body = {n: b for b, (_, ns) in BODIES.items() for n in ns}
    body = np.array([name2body[FULL.names[k]] for k in part])
    if bodies is not None:
        m = np.isin(body, bodies)
        X, N, body = X[m], N[m], body[m]
    return X, N, body


def run_A(exp_id, mode="p2pl", kernel=None, kparam=0.1, trim=None, sched=SCHED, hypothesis="", src_idx=DEV, T0=T_JIG):
    T, info = icp(P[src_idx], MeshTarget(PROD), T0, mode=mode, kernel=kernel, kparam=kparam, trim=trim, d_schedule=sched)
    params = dict(baseline="A (CAD fixed, PCD moves)", mode=mode, kernel=kernel, kparam=kparam, trim=trim, schedule=sched,
                  n_src=int(len(src_idx)), init="T_jig (jig plane+heightmap NCC -> jig ICP)", target="CAD product mesh (exact closest)")
    return record(exp_id, "F004/F009", f"BaselineA rigid {mode} ICP kernel={kernel} trim={trim}", params, P, SETS,
                  same_T(T), BSC, info, hypothesis=hypothesis)


def exp_R00():
    info = dict(converged=True, time_s=0.0, note="jig ICP (F002 labeling) 결과를 그대로 사용, 제품점 미사용")
    return record("R00_jig_referenced", "F004/F009", "Jig-referenced rigid (no product fitting)",
                  dict(source="jig points only (F002)", T="T_jig"), P, SETS, same_T(T_JIG), BSC, info,
                  hypothesis="지그만으로 정합 시 제품의 지그 대비 배치/변형 편차가 그대로 잔차로 나타난다")


def exp_R06_gicp():
    t0 = time.time()
    Xc, Nc, _ = cad_visible_samples(T_JIG, step_mm=0.2)
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Xc)); tgt.normals = o3d.utility.Vector3dVector(Nc)
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[DEV]))
    reg = o3d.pipelines.registration
    T = T_JIG.copy()
    total_it = 0
    conv = False
    for dm, it in SCHED:
        r = reg.registration_generalized_icp(src, tgt, dm, T, reg.TransformationEstimationForGeneralizedICP(),
                                             reg.ICPConvergenceCriteria(1e-9, 1e-9, it))
        dT = np.linalg.inv(T) @ np.asarray(r.transformation)
        T = np.asarray(r.transformation).copy()
        total_it += it
    # 수렴 확인: 동일 설정 추가 반복에서의 이동량
    r = reg.registration_generalized_icp(src, tgt, SCHED[-1][0], T, reg.TransformationEstimationForGeneralizedICP(),
                                         reg.ICPConvergenceCriteria(1e-9, 1e-9, 5))
    T2 = np.asarray(r.transformation)
    Xs = transform(T, P[DEV]); disp = np.sqrt(np.mean(np.sum((transform(T2, P[DEV]) - Xs) ** 2, 1)))
    conv = disp < 5e-3
    info = dict(converged=bool(conv), disp_last5_rms=float(disp), time_s=time.time() - t0, fitness=r.fitness, inlier_rmse=r.inlier_rmse)
    return record("R06_A_gicp", "F004/F009", "BaselineA Generalized ICP (Open3D) vs CAD visible samples 0.2mm",
                  dict(baseline="A", schedule=SCHED, target="CAD visible samples 0.2mm from camera view", n_tgt=len(Xc)),
                  P, SETS, same_T(T), BSC, info, hypothesis="공분산 기반 GICP 가 경계/곡면에서 p2pl 대비 강건한지 확인")


def exp_R07_baselineB(exp_id="R07_B_p2pl", kernel=None, kparam=0.1):
    t0 = time.time()
    Xc, Nc, _ = cad_visible_samples(T_JIG, step_mm=0.3)
    # target: PCD dev 제품점 (camera frame) + PCA 법선 (카메라 방향)
    Pd = P[DEV]
    _, Nd, _, _ = local_plane_stats(Pd, 0.6, None, min_nb=6)
    bad = ~np.isfinite(Nd).all(1)
    Nd[bad] = [0, 0, -1.0]
    Nd *= -np.sign((Nd * Pd).sum(1))[:, None]
    tgt = PointTarget(Pd, Nd)
    T_CW0 = inv(T_JIG)
    T_CW, info = icp(Xc, tgt, T_CW0, mode="p2pl", kernel=kernel, kparam=kparam, d_schedule=SCHED)
    info["time_s"] = time.time() - t0
    T = inv(T_CW)
    return record(exp_id, "F004/F009", f"BaselineB rigid p2pl (PCD fixed, CAD visible samples move) kernel={kernel}",
                  dict(baseline="B (PCD fixed, CAD moves)", source="CAD visible samples 0.3mm from camera view",
                       n_src=int(len(Xc)), target="PCD dev product pts + PCA normals r=0.6", schedule=SCHED, kernel=kernel, kparam=kparam),
                  P, SETS, same_T(T), BSC, info, hypothesis="방향을 바꾼 정합이 동일 해로 수렴하는지(대칭성) 및 관측 누락 영향 확인")


def exp_R08_multiscale():
    t0 = time.time()
    T = T_JIG.copy()
    hist = []
    for vox, sched in [(2.0, [(3.0, 30)]), (1.0, [(1.5, 30)]), (0.5, [(0.75, 60)]), (None, [(0.5, 150)])]:
        if vox:
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[DEV])).voxel_down_sample(vox)
            S = np.asarray(pc.points)
        else:
            S = P[DEV]
        T, info = icp(S, MeshTarget(PROD), T, mode="p2pl", d_schedule=sched)
        hist += info["history"]
    info["time_s"] = time.time() - t0
    info["history"] = hist
    return record("R08_A_multiscale", "F004/F009", "BaselineA multi-resolution p2pl ICP (voxel 2/1/0.5/full)",
                  dict(baseline="A", voxels=[2.0, 1.0, 0.5, "full"], d=[3.0, 1.5, 0.75, 0.5]), P, SETS, same_T(T), BSC, info,
                  hypothesis="다중 해상도가 국소 최적해를 피해 단일 해상도 대비 개선되는지")


EXPS = {
    "R00": exp_R00,
    "R01": lambda: run_A("R01_A_p2pl", "p2pl", hypothesis="표준 point-to-plane ICP 기준선"),
    "R02": lambda: run_A("R02_A_p2p", "p2p", hypothesis="point-to-point 는 평면 미끄럼 방향 수렴이 느리고 잔차가 큼"),
    "R03": lambda: run_A("R03_A_p2pl_tukey", "p2pl", "tukey", 0.3, hypothesis="Tukey 로 경계/변형부 영향 감소"),
    "R04": lambda: run_A("R04_A_p2pl_huber", "p2pl", "huber", 0.1, hypothesis="Huber 로 큰 잔차 가중 완화"),
    "R05": lambda: run_A("R05_A_trimmed90", "p2pl", None, 0.1, 0.9, hypothesis="Trimmed ICP (상위 10% 잔차 제외)"),
    "R06": exp_R06_gicp,
    "R07": exp_R07_baselineB,
    "R08": exp_R08_multiscale,
}

if __name__ == "__main__":
    keys = sys.argv[1:] or list(EXPS)
    for k in keys:
        EXPS[k]()
