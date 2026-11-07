"""F008: CPD (Coherent Point Drift, Myronenko & Song 2010, 공개 구현 pycpd 2.0) 비강체 보정 비교.

body 별: source Y = 카메라 시점 CAD 가시 표면 샘플(voxel 다운샘플), target X = PCD dev 점(W, body 강체 자세).
결과 변위장 v(y) = G(y, Y) W 를 CAD 메쉬 정점에 적용 → 변형 CAD 로 고정 평가.
사용: python cpd_experiments.py EXP_ID beta alpha [voxel]
"""
from __future__ import annotations

import sys
import time

import numpy as np
import open3d as o3d
from pycpd import DeformableRegistration

from evaluate import metrics
from expt import BODY_NAMES, EXP_DIR, record
from nonrigid import shape_metrics
from nonrigid_experiments import GEN_GAP, MAX_DISP, STRAIN_P99, bodies
from rigid_experiments import DEV, LAB, P, SETS, cad_visible_samples
from scene import transform
from segment import BODIES


def vox(X, v):
    return np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)).voxel_down_sample(v).points)


def kernel_disp(V, Y, W, beta, chunk=8000):
    out = np.empty_like(V)
    Yf, Wf = Y.astype(np.float32), W.astype(np.float32)
    for s in range(0, len(V), chunk):
        D2 = ((V[s:s + chunk, None, :].astype(np.float32) - Yf[None]) ** 2).sum(-1)
        out[s:s + chunk] = np.exp(-D2 / (2 * beta ** 2)) @ Wf
    return out


def run(exp_id, beta, alpha, voxel=1.0, rigid_exp=None, w_out=0.1, max_it=150):
    from nonrigid_experiments import RIGID_INIT
    rigid_exp = rigid_exp or RIGID_INIT
    Tz = np.load(EXP_DIR / rigid_exp / "transforms.npz")
    body_T = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
    B = bodies()
    infos, shapes, conv = {}, {}, True
    t_fit = 0.0
    for b, db in B.items():
        t0 = time.time()
        Yc, _, yb = cad_visible_samples(body_T[b], step_mm=0.3, bodies=[b])
        Y = vox(Yc, voxel)
        X = vox(transform(body_T[b], P[DEV[LAB[DEV] == b]]), voxel)
        reg = DeformableRegistration(X=X, Y=Y, alpha=alpha, beta=beta, w=w_out, max_iterations=max_it, tolerance=1e-6)
        reg.register()
        it = reg.iteration
        c = it < max_it
        conv &= c
        db.V = db.V0 + kernel_disp(db.V0, Y, reg.W, beta)
        t_fit += time.time() - t0
        infos[BODY_NAMES[b]] = dict(converged=bool(c), iterations=int(it), sigma2=float(reg.sigma2), n_X=len(X), n_Y=len(Y),
                                    time_s=time.time() - t0)
        shapes[BODY_NAMES[b]] = shape_metrics(db)
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    rec, _ = record(exp_id, "F008", f"Rigid({rigid_exp}) + per-body CPD beta={beta} alpha={alpha}",
                    dict(model="CPD non-rigid (pycpd 2.0), GMM outlier w", beta=beta, alpha=alpha, w=w_out, voxel=voxel,
                         max_iterations=max_it, tolerance=1e-6, rigid_init=rigid_exp, fit_data="dev split only"),
                    P, SETS, body_T, scenes, dict(converged=bool(conv), time_s=t_fit, per_body=infos),
                    hypothesis="GMM 기반 확률적 대응이 최근접 대응보다 경계/부분관측에 강건한지", shape_ok=shape_ok,
                    extra=dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim),
                    deformed={b: db.deformed_parts() for b, db in B.items()})
    print("   gap prod %.3f rim %.3f | " % (gap, gap_rim) + " ".join(
        f"{k}:max{v['max_disp_mm']:.2f}/strain{v['strain_p99']:.4f}/flip{v['flipped_triangles']}" for k, v in shapes.items()))
    return rec


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], float(a[1]), float(a[2]), float(a[3]) if len(a) > 3 else 1.0)
