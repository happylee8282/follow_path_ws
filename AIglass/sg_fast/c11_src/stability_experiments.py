"""F009/F004: 알고리즘별 안정성(초기값 교란) 비교 (감사 #18).

강체: A-P2Plane(R01 설정), A-P2Plane+Tukey(R03), B-P2Plane(R07) — 기준 해 = T_jig 에서 시작한 해.
      교란 (0.5°,0.5mm), (1°,1mm), (2°,2mm) × 6회, 성공 = 제품 평가점 RMS 변위 < 0.01 mm.
비강체: N10/D02 설정을 다른 강체 초기값(R11 vs R12)에서 시작해 val 지표·변형 CAD 차이 비교 (별도 실험 ID).
출력: results/f009*/stability.json
"""
import json
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from common import local_plane_stats, rdir
from icp import MeshTarget, PointTarget, icp
from rigid_experiments import DEV, LAB, P, PROD, SCHED, T_JIG, VALID, cad_visible_samples
from scene import inv, transform

EVALP = P[(LAB >= 1) & VALID][::5]
rng = np.random.default_rng(11)


def disp(Ta, Tb):
    return float(np.sqrt(np.mean(np.sum((transform(Ta, EVALP) - transform(Tb, EVALP)) ** 2, 1))))


def perturb(rot, tr):
    ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
    D = np.eye(4); D[:3, :3] = Rotation.from_rotvec(ax * np.radians(rot)).as_matrix()
    c = transform(T_JIG, P[DEV]).mean(0)
    dv = rng.normal(size=3); dv = dv / np.linalg.norm(dv) * tr
    D[:3, 3] = c - D[:3, :3] @ c + dv
    return D @ T_JIG


def make_solvers():
    Xc, _, _ = cad_visible_samples(T_JIG, step_mm=0.3)
    Pd = P[DEV]
    _, Nd, _, _ = local_plane_stats(Pd, 0.6, None, min_nb=6)
    bad = ~np.isfinite(Nd).all(1); Nd[bad] = [0, 0, -1.0]
    Nd *= -np.sign((Nd * Pd).sum(1))[:, None]
    tgtB = PointTarget(Pd, Nd)
    return {
        "A_p2pl (R01)": lambda T0: icp(P[DEV], MeshTarget(PROD), T0, mode="p2pl", d_schedule=SCHED),
        "A_p2pl_tukey (R03)": lambda T0: icp(P[DEV], MeshTarget(PROD), T0, mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED),
        "B_p2pl (R07)": lambda T0: (lambda r: (inv(r[0]), r[1]))(icp(Xc, tgtB, inv(T0), mode="p2pl", d_schedule=SCHED)),
    }


def main():
    out = dict(rigid={}, success_threshold_mm=0.01, levels=[[0.5, 0.5], [1, 1], [2, 2]], trials_per_level=6)
    for name, solve in make_solvers().items():
        t0 = time.time()
        Tref, iref = solve(T_JIG)
        res = dict(ref_converged=iref["converged"], levels={})
        for rot, tr in out["levels"]:
            ds, conv = [], []
            for k in range(out["trials_per_level"]):
                T, info = solve(perturb(rot, tr))
                ds.append(disp(T, Tref)); conv.append(bool(info["converged"]))
            res["levels"][f"{rot}deg_{tr}mm"] = dict(disp_mm=ds, success_rate=float(np.mean(np.array(ds) < 0.01)),
                                                     max_disp_mm=float(max(ds)), converged=conv)
        res["time_s"] = time.time() - t0
        out["rigid"][name] = res
        print(name, {k: (v["success_rate"], round(v["max_disp_mm"], 3)) for k, v in res["levels"].items()})
    (rdir("f009") / "stability.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
    if "nonrigid" in sys.argv[1:]:
        from nonrigid_experiments import run
        S = [(0.75, 15), (0.5, 45)]
        run("D02_fromR11_dgraph_s10", 10, 1e3, lam_m=1, model="dg", mu_p2p=0.05, sched=S, rigid_exp="R11_piecewise_tukey",
            hypothesis="안정성: D02 설정을 다른 강체 초기값(R11)에서 시작")
        run("N10_fromR11_ffd3d_h5", 5, 1, lam_m=100, model="3d", mu_p2p=0.05, sched=S, rigid_exp="R11_piecewise_tukey",
            hypothesis="안정성: N10 설정을 다른 강체 초기값(R11)에서 시작")
