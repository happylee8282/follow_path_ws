"""F003/F009: 초기 정합 방법 비교 및 초기값 의존성 분석.

1) 방법 비교: (J) 지그 평면 + 상면 높이맵 masked NCC, (F) FPFH + RANSAC (voxel 1/2 mm)
2) 교란 강건성: 입력 PCD 에 무작위 강체 교란 G 를 가한 뒤 [초기정합 → 지그 ICP → 제품 전역 강체 ICP(R01 설정)]
   를 수행하고, 교란을 되돌린 최종 자세가 기준 해와 같은지 (제품점 RMS 변위) 확인.
3) ICP 수렴 영역: 기준 T_jig 에 크기별 교란을 가한 초기값에서 제품 ICP 가 같은 해로 수렴하는지.
출력: results/f003/init_report.json, *.png, T_init_*.npy
"""
from __future__ import annotations

import json
import time

import numpy as np
from scipy.spatial.transform import Rotation

from align_init import cad_top_surface_points, fpfh_ransac_init, jig_heightmap_init
from common import RESULTS, rdir, save_json
from icp import MeshTarget, icp, pose_diff
from rigid_experiments import DEV, FULL, LAB, P, PROD, SCHED, SETS, T_JIG, VALID
from scene import CadScene, transform

OUT = rdir("f003")
OUT.mkdir(parents=True, exist_ok=True)
TV = dict(np.load(rdir("f001") / "cad_topview_0.25.npz"))
SJ = CadScene(groups=("jig",))
rng = np.random.default_rng(42)
JIG_IDX = rng.choice(np.nonzero((LAB == 0) & VALID)[0], 60000, replace=False)
PROD_EVAL = P[(LAB >= 1) & VALID][::5]


def rand_G(max_rot_deg, max_trans, full_inplane=False):
    if full_inplane:  # 광축(카메라 z) 회전 360° + 기울기
        R = Rotation.from_euler("z", rng.uniform(0, 360), degrees=True) * Rotation.from_rotvec(
            rng.normal(size=3) / np.sqrt(3) * np.radians(max_rot_deg))
    else:
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
        R = Rotation.from_rotvec(ax * np.radians(rng.uniform(0, max_rot_deg)))
    G = np.eye(4)
    c = P.mean(0)
    G[:3, :3] = R.as_matrix()
    G[:3, 3] = c - R.as_matrix() @ c + rng.uniform(-max_trans, max_trans, 3)
    return G


def pipeline(Pin, init="J"):
    t0 = time.time()
    if init == "J":
        T0, info = jig_heightmap_init(Pin, TV, res=1.0)
    else:
        T0, info = fpfh_ransac_init(Pin, cad_top_surface_points(TV), voxel=float(init[1:]), seed=int(rng.integers(1e6)))
    t_init = time.time() - t0
    r0 = FULL.closest(transform(T0, Pin[JIG_IDX]))
    Tj, ij = icp(Pin[JIG_IDX], MeshTarget(SJ), T0, mode="p2pl", d_schedule=[(3.0, 20), (1.0, 40), (0.5, 60)],
                 kernel="tukey", kparam=0.3)
    Tp, ip = icp(Pin[DEV], MeshTarget(PROD), Tj, mode="p2pl", d_schedule=SCHED)
    return dict(T0=T0, Tj=Tj, Tp=Tp, info=info, t_init=t_init, init_median_dist=float(np.median(r0["dist"])),
                conv_j=ij["converged"], conv_p=ip["converged"], t_total=time.time() - t0)


def disp_rms(Ta, Tb, X=PROD_EVAL):
    return float(np.sqrt(np.mean(np.sum((transform(Ta, X) - transform(Tb, X)) ** 2, 1))))


def main():
    rep = {}
    ref = pipeline(P, "J")
    T_ref = ref["Tp"]
    np.save(OUT / "T_init_J.npy", ref["T0"])
    rep["reference"] = dict(init_info=ref["info"], init_median_dist=ref["init_median_dist"], conv_j=ref["conv_j"],
                            conv_p=ref["conv_p"], t_init=ref["t_init"],
                            disp_vs_R01_mm=disp_rms(T_ref, np.load(rdir("experiments") / "R01_A_p2pl/transforms.npz")["T_WC_body1"]))
    # 방법 비교 (무교란)
    rep["methods"] = {}
    for m in ["F1.0", "F2.0"]:
        out = []
        for k in range(3):
            r = pipeline(P, m)
            out.append(dict(init_info=r["info"], t_init=r["t_init"], init_median_dist=r["init_median_dist"],
                            init_vs_J=pose_diff(ref["T0"], r["T0"]), final_disp_vs_ref_mm=disp_rms(r["Tp"], T_ref),
                            conv_p=r["conv_p"]))
        rep["methods"][m] = out
        print(m, [(round(o["init_median_dist"], 3), round(o["final_disp_vs_ref_mm"], 5), round(o["t_init"], 1)) for o in out])
    # 교란 강건성
    rep["perturbation"] = {}
    for m, n_trial, kw in [("J", 12, dict(max_rot_deg=10, max_trans=30, full_inplane=True)),
                           ("F1.0", 6, dict(max_rot_deg=30, max_trans=30)),
                           ("F2.0", 6, dict(max_rot_deg=30, max_trans=30))]:
        out = []
        for k in range(n_trial):
            G = rand_G(**kw)
            r = pipeline(transform(G, P), m)
            Tback = r["Tp"] @ G  # 원 PCD 기준으로 환산
            rot = np.degrees(Rotation.from_matrix(G[:3, :3]).magnitude())
            out.append(dict(G_rot_deg=float(rot), G_trans=G[:3, 3].tolist(), final_disp_vs_ref_mm=disp_rms(Tback, T_ref),
                            success=disp_rms(Tback, T_ref) < 0.01, init_median_dist=r["init_median_dist"],
                            t_init=r["t_init"], conv_p=r["conv_p"]))
        rep["perturbation"][m] = dict(trials=out, success_rate=float(np.mean([o["success"] for o in out])))
        print("perturb", m, rep["perturbation"][m]["success_rate"], [round(o["final_disp_vs_ref_mm"], 4) for o in out])
    # ICP 수렴 영역 (초기 정합 없이 T_jig 교란에서 시작)
    rep["icp_basin"] = {}
    for rot_deg, trans in [(0.5, 0.5), (1, 1), (2, 2), (3, 3), (5, 5), (10, 10)]:
        out = []
        for k in range(6):
            ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
            D = np.eye(4); D[:3, :3] = Rotation.from_rotvec(ax * np.radians(rot_deg)).as_matrix()
            c = transform(T_JIG, P[DEV]).mean(0)
            dv = rng.normal(size=3); dv = dv / np.linalg.norm(dv) * trans
            D[:3, 3] = c - D[:3, :3] @ c + dv
            Tp, ip = icp(P[DEV], MeshTarget(PROD), D @ T_JIG, mode="p2pl", d_schedule=SCHED)
            out.append(disp_rms(Tp, T_ref))
        rep["icp_basin"][f"{rot_deg}deg_{trans}mm"] = dict(final_disp_mm=out, success_rate=float(np.mean(np.array(out) < 0.01)))
        print("basin", rot_deg, trans, np.round(out, 4))
    save_json(rep, OUT / "init_report.json")


if __name__ == "__main__":
    main()
