"""F004/F007: 부품(body)별 독립 강체 정합 (piecewise rigid). 적합은 dev 분할만 사용.

가설: goal.md 의 '부품의 x,y 방향 이동(최대 ~2mm)' 때문에 전역 강체 잔차가 커진다 → body 별 강체로 감소.
사용: python piecewise_experiments.py [EXP ...]
"""
from __future__ import annotations

import sys
import time

import numpy as np

from icp import MeshTarget, icp, pose_diff
from rigid_experiments import BSC, DEV, LAB, P, SCHED, SETS, T_JIG
from expt import record
from scene import transform
from segment import BODIES


def conditioning(T, b, src_idx):
    """중심화 point-to-plane Hessian 고유값: 최소 고유값 방향이 약하게 구속된 자유도."""
    X = transform(T, P[src_idx])
    r = BSC[b].closest(X)
    m = r["dist"] < 0.5
    X, n = X[m], r["n"][m]
    c = X.mean(0)
    A = np.c_[np.cross(X - c, n), n]
    H = A.T @ A / len(A)
    ev, V = np.linalg.eigh(H)
    ext = np.linalg.norm(X - c, axis=1).max()
    return dict(eig=ev.tolist(), weakest_dir=V[:, 0].tolist(), cond=float(ev[-1] / ev[0]), radius_mm=float(ext))


def piecewise(exp_id, kernel=None, kparam=0.1, sched=SCHED, T0=None, hypothesis="", trim=None):
    t0 = time.time()
    body_T, infos = {}, {}
    conv = True
    for b, (nm, _) in BODIES.items():
        idx = DEV[LAB[DEV] == b]
        Tb, info = icp(P[idx], MeshTarget(BSC[b]), T_JIG if T0 is None else T0[b], mode="p2pl", kernel=kernel,
                       kparam=kparam, d_schedule=sched, trim=trim)
        body_T[b] = Tb
        conv &= info["converged"]
        rot, tr = pose_diff(T_JIG, Tb)
        infos[nm] = dict(converged=info["converged"], iterations=info["iterations"], final=info["final"], n_src=int(len(idx)),
                         conditioning=conditioning(Tb, b, idx), delta_vs_jig_rot_deg=rot,
                         delta_vs_jig_trans_mm_at_W_origin=tr,
                         body_centroid_shift_mm=(transform(Tb, P[idx]).mean(0) - transform(T_JIG, P[idx]).mean(0)).tolist())
    fit = dict(converged=bool(conv), time_s=time.time() - t0, per_body=infos)
    return record(exp_id, "F004/F007", f"Piecewise rigid (per body) p2pl kernel={kernel} trim={trim}",
                  dict(model="5 rigid bodies: COVER_REAR, TEMPLE_L, TEMPLE_R, SPK_R(asm), SPK_L(asm)", kernel=kernel,
                       kparam=kparam, trim=trim, schedule=sched, init="T_jig" if T0 is None else "given"),
                  P, SETS, body_T, BSC, fit, hypothesis=hypothesis)


EXPS = {
    "R10": lambda: piecewise("R10_piecewise_p2pl", hypothesis="부품별 배치 편차 보정으로 전역 강체 대비 RMSE/비율 개선"),
    "R11": lambda: piecewise("R11_piecewise_tukey", "tukey", 0.3, hypothesis="부품별 + Tukey 로 국소 형상 편차 영향 감소"),
}

def dev_objective(T, b, idx, tau=0.3):
    """dev 점만 사용한 절단 제곱 손실 mean(min(r², τ²)) — 대응 비율과 RMSE 를 함께 반영 (val 미사용)."""
    X = transform(T, P[idx])
    r = BSC[b].closest(X)
    e2 = np.where(r["dist"] <= tau, r["p2pl"] ** 2, tau ** 2)
    return float(np.mean(e2))


def perturb(T, c, rot_deg, trans_mm, rng):
    from scipy.spatial.transform import Rotation
    ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
    D = np.eye(4); D[:3, :3] = Rotation.from_rotvec(ax * np.radians(rot_deg)).as_matrix()
    dv = rng.normal(size=3); dv = dv / np.linalg.norm(dv) * trans_mm
    D[:3, 3] = c - D[:3, :3] @ c + dv
    return D @ T


def piecewise_multistart(exp_id, kernel="tukey", kparam=0.3, levels=((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)),
                         n_per_level=6, seed=7, hypothesis=""):
    """body 별 다중 시작점: T_jig + 크기별 무작위 교란. dev 목적함수 최소 해 선택. 해 퍼짐을 기록."""
    rng = np.random.default_rng(seed)
    t0 = time.time()
    body_T, infos = {}, {}
    conv = True
    for b, (nm, _) in BODIES.items():
        idx = DEV[LAB[DEV] == b]
        c = transform(T_JIG, P[idx]).mean(0)
        cands = []
        for rot, tr in levels:
            for k in range(1 if rot == 0 else n_per_level):
                T0 = T_JIG if rot == 0 else perturb(T_JIG, c, rot, tr, rng)
                Tb, info = icp(P[idx], MeshTarget(BSC[b]), T0, mode="p2pl", kernel=kernel, kparam=kparam, d_schedule=SCHED)
                cands.append(dict(T=Tb, obj=dev_objective(Tb, b, idx), conv=info["converged"], level=(rot, tr)))
        ok = [cd for cd in cands if cd["conv"]] or cands
        best = min(ok, key=lambda cd: cd["obj"])
        body_T[b] = best["T"]
        conv &= best["conv"]
        Xb = transform(best["T"], P[idx])
        disp = [float(np.sqrt(np.mean(np.sum((transform(cd["T"], P[idx]) - Xb) ** 2, 1)))) for cd in cands]
        infos[nm] = dict(n_starts=len(cands), best_level=best["level"], best_dev_obj=best["obj"],
                         jig_start_dev_obj=cands[0]["obj"], jig_start_disp_from_best_mm=disp[0],
                         n_within_0p01mm=int(sum(d < 0.01 for d in disp)), n_converged=int(sum(cd["conv"] for cd in cands)),
                         disp_from_best_mm=disp, dev_obj=[cd["obj"] for cd in cands], levels=[cd["level"] for cd in cands])
    fit = dict(converged=bool(conv), time_s=time.time() - t0, per_body=infos,
               selection="dev-only truncated quadratic loss mean(min(r^2, 0.3^2)); val 미사용")
    return record(exp_id, "F004/F003", f"Piecewise rigid multi-start (per body) p2pl kernel={kernel}",
                  dict(model="5 rigid bodies, multi-start", kernel=kernel, kparam=kparam, schedule=SCHED,
                       levels=[list(l) for l in levels], n_per_level=n_per_level, seed=seed, selection="dev objective"),
                  P, SETS, body_T, BSC, fit, hypothesis=hypothesis)


EXPS["R12"] = lambda: piecewise_multistart("R12_piecewise_tukey_multistart",
                                           hypothesis="부품별 강체의 국소해(초기값 의존성) 점검 및 dev 기준 최선 해 선택")


if __name__ == "__main__":
    for k in sys.argv[1:] or list(EXPS):
        rec, _ = EXPS[k]()
        for nm, v in rec["fit"]["per_body"].items():
            if "conditioning" in v:
                c = v["conditioning"]
                print(f"  {nm}: conv={v['converged']} it={v['iterations']} rmse_fit={v['final']['rmse']:.4f} "
                      f"shift={np.round(v['body_centroid_shift_mm'], 3)} rot={v['delta_vs_jig_rot_deg']:.3f}deg "
                      f"cond={c['cond']:.1f} eig_min={c['eig'][0]:.3g} weak={np.round(c['weakest_dir'], 2)}")
            else:
                print(f"  {nm}: best_level={v['best_level']} jig_start_disp={v['jig_start_disp_from_best_mm']:.4f}mm "
                      f"same_sol={v['n_within_0p01mm']}/{v['n_starts']} conv={v['n_converged']}/{v['n_starts']}")
