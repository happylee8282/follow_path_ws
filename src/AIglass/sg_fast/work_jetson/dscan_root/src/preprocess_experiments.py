"""F002: 전처리 설정이 정합 정확도에 미치는 영향 (적합 단계만 변경, 평가 집합은 고정).

기준 정합: Baseline A 전역 강체 p2pl ICP + Tukey(0.3) (R03 과 동일) / Baseline B (법선 반경 비교)
 P-vox : 소스 voxel 다운샘플 {0.3, 0.5, 1.0} mm (기준: 원해상도)
 P-sor : 적합용 이상점 필터 {없음, SOR σ=1.0, σ=3.0} (기준: 평가집합과 동일 σ=2.0)
 P-dmax: 최종 대응 거리 {0.3, 1.0} mm (기준 0.5)
 P-nrm : Baseline B 의 PCD 법선 추정 반경 {0.4, 1.0, 2.0} mm (기준 0.6)
"""
from __future__ import annotations

import sys

import numpy as np
import open3d as o3d

from expt import record
from icp import MeshTarget, PointTarget, icp
from rigid_experiments import BSC, DEV, LAB, P, PROD, SCHED, SETS, SPLIT, T_JIG, cad_visible_samples, same_T
from common import local_plane_stats
from scene import inv
from segment import sensor_valid


def run_A(exp_id, src, desc, sched=SCHED, hyp=""):
    T, info = icp(src, MeshTarget(PROD), T_JIG, mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=sched)
    return record(exp_id, "F002", f"Preproc: {desc} (BaselineA p2pl+Tukey)", dict(preproc=desc, schedule=sched, n_src=int(len(src))),
                  P, SETS, same_T(T), BSC, info, hypothesis=hyp, plot=False)


def vox(X, v):
    return np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)).voxel_down_sample(v).points)


def main(sel):
    if not sel or "vox" in sel:
        for v in (0.3, 0.5, 1.0):
            run_A(f"P_vox{v}", vox(P[DEV], v), f"voxel {v} mm", hyp="다운샘플링이 정확도에 미치는 영향 (속도-정확도)")
    if not sel or "sor" in sel:
        prod_dev_raw = np.nonzero((LAB >= 1) & (SPLIT == 0))[0]
        run_A("P_sor_none", P[prod_dev_raw], "no outlier filter for fitting", hyp="혼합 픽셀 포함 시 강체 해 변화")
        for sd in (1.0, 3.0):
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
            _, keep = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=sd)
            m = np.zeros(len(P), bool); m[keep] = True
            idx = np.nonzero((LAB >= 1) & (SPLIT == 0) & m)[0]
            run_A(f"P_sor{sd}", P[idx], f"SOR std_ratio={sd} for fitting", hyp="이상점 임계값 민감도")
    if not sel or "dmax" in sel:
        for d in (0.3, 1.0):
            sched = SCHED[:-1] + [(d, 150)]
            run_A(f"P_dmax{d}", P[DEV], f"final d_max {d} mm", sched=sched, hyp="대응 탐색 거리 민감도")
    if not sel or "nrm" in sel:
        Xc, Nc, _ = cad_visible_samples(T_JIG, step_mm=0.3)
        Pd = P[DEV]
        for rad in (0.4, 1.0, 2.0):
            _, Nd, _, _ = local_plane_stats(Pd, rad, None, min_nb=6)
            bad = ~np.isfinite(Nd).all(1); Nd[bad] = [0, 0, -1.0]
            Nd *= -np.sign((Nd * Pd).sum(1))[:, None]
            T_CW, info = icp(Xc, PointTarget(Pd, Nd), inv(T_JIG), mode="p2pl", d_schedule=SCHED)
            record(f"P_nrm{rad}", "F002", f"Preproc: PCD normal radius {rad} mm (BaselineB p2pl)",
                   dict(preproc=f"normal radius {rad}", schedule=SCHED, baseline="B"), P, SETS, same_T(inv(T_CW)), BSC, info,
                   hypothesis="법선 추정 반경(경계 평활 vs 노이즈) 민감도", plot=False)


if __name__ == "__main__":
    main(set(sys.argv[1:]))
