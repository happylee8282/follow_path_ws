"""F007/F008: 하위 부품 강체 분리 (조립 공차) + 선택적 비강체.

근거 (results/f007_diag/errorbudget/summary_N10.json):
  스피커 드라이버(L01603F-001) 영역의 대응 비율은 0.53–0.54이고, 측정면이 CAD 보다 0.14–0.22 mm 낮다(중앙값).
  같은 모듈의 브래킷은 0.88–0.93으로 정상이다.
  → 드라이버가 브래킷 안에서 조립 공차만큼 어긋나 있다는 가설.
모델: body 강체(기준 실험) + 드라이버 부품만 추가 강체 보정(dev 점, Tukey ICP) → 메쉬 정점에 적용(변형 CAD로 저장, 원본 CAD 보존)
      → 선택적으로 FFD3D(N10 설정)를 그 위에 적용.
형상 일관성: 하위 부품 보정은 이동 ≤ 1.0 mm, 회전 ≤ 2°(조립 공차 범위). FFD 는 기존 기준을 그대로 적용.
사용: python subpart_experiments.py EXP_ID [nonrigid(0/1)] [base_rigid]
"""
from __future__ import annotations

import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from evaluate import metrics
from expt import BODY_NAMES, EXP_DIR, record
from icp import MeshTarget, icp
from nonrigid import fit_ffd3d, shape_metrics
from nonrigid_experiments import GEN_GAP, MAX_DISP, RIGID_INIT, STRAIN_P99, bodies
from rigid_experiments import DEV, LAB, P, PARTS, SETS
from scene import CadScene, inv, transform
from segment import BODIES

DRIVERS = {4: "L01603F-001:1", 5: "L01603F-001:2"}
SUB_MAX_T, SUB_MAX_R = 1.0, 2.0
S = [(0.75, 15), (0.5, 45)]


def run(exp_id, nonrigid=False, base_rigid=RIGID_INIT, hypothesis=""):
    t0 = time.time()
    Tz = np.load(EXP_DIR / base_rigid / "transforms.npz")
    body_T = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
    B = bodies()
    sub_info, infos, shapes = {}, {}, {}
    conv = True
    for b, db in B.items():
        idx = DEV[LAB[DEV] == b]
        X = transform(body_T[b], P[idx])
        V0_orig = db.V0.copy()
        if b in DRIVERS:
            names = [p["name"] for p in db.parts]
            k = names.index(DRIVERS[b])
            sl = slice(db.offs[k], db.offs[k + 1])
            full = CadScene(PARTS, groups=("product",), names=BODIES[b][1])
            r = full.closest(X)
            pn = np.array([full.names[i] for i in r["part"]])
            sel = (pn == DRIVERS[b]) & (r["dist"] < 1.5)
            drv = CadScene(PARTS, groups=("product",), names=(DRIVERS[b],))
            D, info = icp(X[sel], MeshTarget(drv), np.eye(4), mode="p2pl", kernel="tukey", kparam=0.3,
                          d_schedule=[(1.5, 30), (0.75, 60), (0.5, 120)])
            Di = inv(D)  # 점→CAD 보정 D 의 역 = CAD 드라이버를 측정 위치로 이동
            db.V0 = db.V0.copy()
            db.V0[sl] = transform(Di, db.V0[sl])
            db.V = db.V0.copy()
            c = V0_orig[sl].mean(0)
            mv = transform(Di, c[None])[0] - c
            rot = float(np.degrees(Rotation.from_matrix(Di[:3, :3]).magnitude()))
            sub_info[BODY_NAMES[b]] = dict(driver=DRIVERS[b], n_pts=int(sel.sum()), converged=info["converged"],
                                           centroid_shift_mm=mv.round(4).tolist(), shift_norm_mm=float(np.linalg.norm(mv)),
                                           rotation_deg=rot, ok=bool(np.linalg.norm(mv) <= SUB_MAX_T and rot <= SUB_MAX_R))
            conv &= info["converged"]
        if nonrigid:
            ffd, info = fit_ffd3d(db, X, 5, 1, 100, 1e-6, d_schedule=S, kernel="tukey", kparam=0.3, mu_p2p=0.05)
            conv &= info["converged"]
            infos[BODY_NAMES[b]] = {k: v for k, v in info.items() if k != "history"}
        V_fit = db.V.copy()
        db.V0 = V0_orig  # 형상 지표는 원본 CAD 기준으로 측정
        db.V = V_fit
        shapes[BODY_NAMES[b]] = shape_metrics(db)
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    # 하위 부품 강체 이동은 부품 내부 변형률 0 이므로 변형률/접힘은 FFD 부분만 의미. 최대 변위 한도는 원본 CAD 기준.
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP
                    and all(v["ok"] for v in sub_info.values()))
    fit = dict(converged=bool(conv), time_s=time.time() - t0, subparts=sub_info, per_body=infos)
    title = f"Rigid({base_rigid}) + speaker-driver sub-part rigid" + (" + FFD3D h5 μ0.05" if nonrigid else "")
    rec, _ = record(exp_id, "F007/F008", title,
                    dict(model="sub-part rigid (L01603F driver) " + ("+ FFD3D h=5 lam_b=1 lam_m=100 mu=0.05" if nonrigid else ""),
                         base_rigid=base_rigid, sub_limits=dict(shift_mm=SUB_MAX_T, rot_deg=SUB_MAX_R), fit_data="dev split only"),
                    P, SETS, body_T, scenes, fit, hypothesis=hypothesis, shape_ok=shape_ok,
                    extra=dict(shape=shapes, subparts=sub_info, generalization_gap_product=gap, generalization_gap_rim=gap_rim),
                    deformed={b: db.deformed_parts() for b, db in B.items()})
    print("   subparts:", {k: (round(v["shift_norm_mm"], 3), round(v["rotation_deg"], 2), v["n_pts"]) for k, v in sub_info.items()},
          "gap %.3f/%.3f" % (gap, gap_rim))
    return rec


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], nonrigid=bool(int(a[1])) if len(a) > 1 else False, base_rigid=a[2] if len(a) > 2 else RIGID_INIT,
        hypothesis="스피커 드라이버 조립 공차(브래킷 대비 이동)를 하위 부품 강체로 보정하면 SPK 대응 비율·RMSE 개선")
