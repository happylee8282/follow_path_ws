"""F008/F007: 비강체 보정 실험 (body 별 FFD 변형장). 적합은 dev 분할만, 평가는 고정 정의(val 포함).

사용: python nonrigid_experiments.py EXP_ID h lam_b [lam_0] [rigid_init_exp]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from evaluate import metrics
from expt import BODY_NAMES, EXP_DIR, record
from nonrigid import DeformableBody, fit_dgraph, fit_ffd, fit_ffd3d, shape_metrics
from rigid_experiments import DEV, LAB, P, PARTS, SETS
from scene import transform
from segment import BODIES

MAX_DISP = 3.0      # mm: 예상 변형(≤2mm)+여유
STRAIN_P99 = 0.01   # 1%: 플라스틱 부품의 물리적 변형률 상한(보수적)
GEN_GAP = 1.2       # val RMSE / dev RMSE 상한 (과적합 판정)


def bodies():
    return {b: DeformableBody([p for p in PARTS if p["name"] in ns]) for b, (_, ns) in BODIES.items()}


RIGID_INIT = os.environ.get("SG_RIGID_INIT", "R11_piecewise_tukey")  # v2: R12 (dev 기준 multi-start 선택)


def run(exp_id, h, lam_b, lam_0=1e-6, rigid_exp=RIGID_INIT, sched=None, kernel="tukey", kparam=0.3,
        hypothesis="", body_params=None, lam_m=1e4, model="3d", mu_p2p=0.0, pins=None, lam_pin=0.0):
    Tz = np.load(EXP_DIR / rigid_exp / "transforms.npz")
    body_T = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
    B = bodies()
    infos, shapes = {}, {}
    sched = sched or [(0.75, 10), (0.5, 20)]
    conv = True
    t_fit = 0.0
    for b, db in B.items():
        hb, lb = (body_params or {}).get(b, (h, lam_b))
        idx = DEV[LAB[DEV] == b]
        X = transform(body_T[b], P[idx])
        if model == "dg":
            ffd, info = fit_dgraph(db, X, hb, lb, lam_m, lam_0, d_schedule=sched, kernel=kernel, kparam=kparam, mu_p2p=mu_p2p,
                                   pins=None if pins is None else pins.get(b), lam_pin=lam_pin)
        elif model == "3d":
            ffd, info = fit_ffd3d(db, X, hb, lb, lam_m, lam_0, d_schedule=sched, kernel=kernel, kparam=kparam, mu_p2p=mu_p2p)
        else:
            ffd, info = fit_ffd(db, X, hb, lb, lam_0, d_schedule=sched, kernel=kernel, kparam=kparam, lam_m=lam_m)
        conv &= info["converged"]
        t_fit += info["time_s"]
        infos[BODY_NAMES[b]] = {k: v for k, v in info.items() if k != "history"}
        shapes[BODY_NAMES[b]] = shape_metrics(db)
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    fit = dict(converged=bool(conv), time_s=t_fit, per_body=infos)
    extra = dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim,
                 shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP))
    title = (f"Rigid({rigid_exp}) + per-body DeformationGraph spacing={h} lam_rigid={lam_b} lam_rot={lam_m}" if model == "dg"
             else f"Rigid({rigid_exp}) + per-body FFD{model.upper()} h={h} lam_b={lam_b} lam_m={lam_m}")
    rec, R = record(exp_id, "F008/F007", title,
                    dict(model=("Linearized embedded deformation graph (node rot+trans), local rigidity + rotation smoothness" if model == "dg" else
                                "FFD3D cubic B-spline, 3D strain sym(grad u) + curvature reg" if model == "3d" else
                                "FFD2D (X_W,Z_W) cubic B-spline, 3D displacement, bending+membrane reg"),
                         h=h, lam_b=lam_b, lam_m=lam_m, lam_0=lam_0,
                         body_params=body_params, schedule=sched, kernel=kernel, kparam=kparam, rigid_init=rigid_exp, mu_p2p=mu_p2p,
                         pins={BODY_NAMES[b]: np.round(v, 3).tolist() for b, v in pins.items()} if pins else None, lam_pin=lam_pin,
                         fit_data="dev split only"),
                    P, SETS, body_T, scenes, fit, hypothesis=hypothesis, shape_ok=shape_ok, extra=extra,
                    deformed={b: db.deformed_parts() for b, db in B.items()})
    print("   gap prod %.3f rim %.3f | " % (gap, gap_rim) + " ".join(
        f"{k}:max{v['max_disp_mm']:.2f}/dy+{v['max_dy_up_mm']:.2f}/strain{v['strain_p99']:.4f}/flip{v['flipped_triangles']}"
        for k, v in shapes.items()))
    return rec


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], float(a[1]), float(a[2]), lam_m=float(a[3]) if len(a) > 3 else 1e4,
        model=a[4] if len(a) > 4 else "3d", hypothesis=a[5] if len(a) > 5 else "")
