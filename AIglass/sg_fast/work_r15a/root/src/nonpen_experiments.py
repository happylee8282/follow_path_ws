"""지그 비침투 제약 강체 정합 R13 (사용자 요청 2026-10-29: 정합할 때 부품이 지그를 파고들지 않게).

배경: R12 결과를 지그 기준(M_b = T_jig·T_WC_b⁻¹)으로 놓으면 COVER_REAR 꼭짓점의 약 10 % 가 지그 판 속으로 최대 0.8–0.9 mm
들어간다(설계 위치는 0.6 %, 최대 0.14 mm). 실물은 지그를 파고들 수 없으므로, 그런 자세는 물리적으로 불가능하다.

방법: body 마다 R12 해에서 시작해 다음을 Gauss–Newton(IRLS)으로 최소화한다. 지그 자세 T_jig 는 고정.
  Σ_i w_i·e_i²  +  μ·Σ_j min(0, s_j + TOL)²
  - e_i: dev 점 p2pl 잔차 (R12 와 같은 Tukey c=0.3, d_max 스케줄)
  - s_j: body CAD 꼭짓점 v_j 를 지그 기준 실제 위치 y_j = T_jig·T⁻¹·v_j 로 옮겼을 때 지그 판 표면까지의 부호 거리
         (최근접 삼각형 바깥 법선 기준, 음수 = 지그 속, occupancy 판정과 99.8 % 일치).
  - 허용 침투 a_j = 설계 자세(y = v)에서의 그 꼭짓점 겹침 + TOL(0.15 mm). 설계 CAD 자체가 지그와 겹치는 곳
    (템플 고정부 최대 0.43 mm: 실물 템플은 고정 시 휘어 올라가지만 CAD 템플은 곧음)은 그만큼 허용하고, 그보다 더 파고드는 것만 막는다.
  - μ 는 단계적으로 키운다(10^k × Σw / 활성 침투 점 수). 초과 침투(−s − a)의 최대가 0.02 mm 이하가 되면 멈춘다.
  - 자세 갱신은 icp.py 와 같은 W 좌표 왼쪽 곱 T ← exp(ξ)·T, 반복당 회전 ≤ 0.1°·이동 ≤ 0.1 mm (발산 방지).
  - 판정: 마지막 단계 뒤에도 초과 침투 > 0.05 mm 이거나 dev 손실이 50 % 넘게 늘면 '강체로 충족 불가'로 기록하고 그 body 는
    시작 자세(R12)를 유지한다(2026-10-29 실행: 템플 두 개가 해당 — 실물 템플은 고정 시 휘므로 강체 CAD 로는 비침투 불가).
평가는 R12 와 같은 고정 집합·지표(expt.record). 결과에 body 별 침투 전후·자세 변화·dev 손실 변화를 기록한다.
사용 (src 에서): SG_SERIES=v7 ../.venv/bin/python nonpen_experiments.py [R13]
                 SG_SERIES=v8 SG_PCD_FILTER=guided1.0 ../.venv/bin/python nonpen_experiments.py
"""
from __future__ import annotations

import sys
import time

import numpy as np

from expt import EXP_DIR, record
from icp import _se3, kernel_weights, pose_diff
from rigid_experiments import BSC, DEV, LAB, P, PARTS, SETS, T_JIG
from scene import CadScene, transform
from segment import BODIES

TOL = 0.15            # mm: 허용 침투 (설계 CAD 겹침 최대 0.14 mm)
CAND_R = 3.0          # mm: 지그에서 이 거리 안의 body 꼭짓점만 침투 후보
SCHED = [(0.75, 40), (0.5, 80)]
KPARAM = 0.3
MU_STEPS = (0, 1, 2, 3)
CONV_DISP = 1e-3
STEP_ROT = np.radians(0.1)
STEP_TRANS = 0.1
JIG_FEASIBLE_EXCESS = 0.05
JIG_MAX_LOSS_RATIO = 1.5
JIG = CadScene(PARTS, groups=("jig",))


def signed_to_jig(Y):
    c = JIG.closest(Y)
    return ((Y - c["q"]) * c["n"]).sum(1), c["n"]


def penetration(T, Vb, T_jig=T_JIG):
    """body 자세 T(카메라→W) 일 때 body 꼭짓점의 지그 기준 위치 y 와 부호 거리."""
    G = T_jig @ np.linalg.inv(T)
    Y = transform(G, Vb)
    s, m = signed_to_jig(Y)
    return s, m, G


def allowance(Vb):
    """설계 자세에서의 꼭짓점별 겹침 + TOL."""
    s_des, _ = signed_to_jig(Vb)
    return np.maximum(0.0, -s_des) + TOL


def clip_step(xi):
    r, t = np.linalg.norm(xi[:3]), np.linalg.norm(xi[3:])
    out = xi.copy()
    if r > STEP_ROT:
        out[:3] *= STEP_ROT / r
    if t > STEP_TRANS:
        out[3:] *= STEP_TRANS / t
    return out


def vertex_disp(T0, T1, Vb):
    """지그 기준 body 꼭짓점 이동량 (RMS, max, mm)."""
    Y0 = transform(T_JIG @ np.linalg.inv(T0), Vb); Y1 = transform(T_JIG @ np.linalg.inv(T1), Vb)
    d = np.linalg.norm(Y1 - Y0, axis=1)
    return float(np.sqrt(np.mean(d ** 2))), float(d.max())


def dev_loss(T, b, idx, tau=0.3):
    r = BSC[b].closest(transform(T, P[idx]))
    return float(np.mean(np.where(r["dist"] <= tau, r["p2pl"] ** 2, tau ** 2)))


def refine(b, T0, Vb_all):
    idx = DEV[LAB[DEV] == b]
    src = P[idx]
    a_all = allowance(Vb_all)
    s0, _, _ = penetration(T0, Vb_all)
    T = T0.copy()
    hist = []
    small = 0
    for k in MU_STEPS:
        s_cur, _, _ = penetration(T, Vb_all)
        cand = np.abs(s_cur) < CAND_R
        Vb, a = Vb_all[cand], a_all[cand]
        small = 0
        for dm, iters in SCHED:
            for it in range(iters):
                X = transform(T, src)
                c = BSC[b].closest(X)
                valid = c["dist"] < dm
                r = ((X - c["q"]) * c["n"]).sum(1)
                ii = np.nonzero(valid)[0]
                w = kernel_weights(r[ii], "tukey", KPARAM)
                A = np.c_[np.cross(X[ii], c["n"][ii]), c["n"][ii]]
                H = (A * w[:, None]).T @ A
                g = (A * w[:, None]).T @ (-r[ii])
                s, m, G = penetration(T, Vb)
                act = s < -a
                mu = (10.0 ** k) * w.sum() / max(int(act.sum()), 1)
                if act.any():
                    At_m = m[act] @ G[:3, :3]                       # (Aᵀm)ᵀ 행 = mᵀA
                    J = np.c_[np.cross(At_m, Vb[act]), -At_m]        # ds/dω = (Aᵀm)×v, ds/dt = −Aᵀm
                    rp = s[act] + a[act]
                    H += mu * J.T @ J
                    g += mu * J.T @ (-rp)
                xi = clip_step(np.linalg.solve(H + 1e-9 * np.eye(6), g))
                dT = _se3(xi)
                T = dT @ T
                disp = float(np.sqrt(np.mean(np.sum((transform(dT, X) - X) ** 2, 1))))
                hist.append(dict(mu_step=k, d_max=dm, n_corr=int(len(ii)), n_pen=int(act.sum()),
                                 max_excess=float(max(0.0, (-s - a).max())) if len(s) else 0.0, disp_rms=disp))
                small = small + 1 if (dm == SCHED[-1][0] and disp < CONV_DISP) else 0
                if small >= 5:
                    break
        s_all, _, _ = penetration(T, Vb_all)
        if (-s_all - a_all).max() <= 0.02:
            break
    s1, _, _ = penetration(T, Vb_all)
    rot, _ = pose_diff(T0, T)
    rms_d, max_d = vertex_disp(T0, T, Vb_all)
    ex0, ex1 = np.maximum(0, -s0 - a_all), np.maximum(0, -s1 - a_all)
    l0, l1 = dev_loss(T0, b, idx), dev_loss(T, b, idx)
    feasible = bool(ex1.max() <= JIG_FEASIBLE_EXCESS and l1 <= JIG_MAX_LOSS_RATIO * l0)
    info = dict(n_dev=int(len(idx)), mu_step_final=int(hist[-1]["mu_step"]), iterations=len(hist),
                converged=bool(small >= 5), feasible=feasible,
                excess_before=dict(n_gt0=int((ex0 > 0).sum()), max=float(ex0.max())),
                excess_after=dict(n_gt0=int((ex1 > 0).sum()), max=float(ex1.max())),
                pen_abs_before=dict(n_gt_tol=int((s0 < -TOL).sum()), max=float(max(0.0, -s0.min()))),
                pen_abs_after=dict(n_gt_tol=int((s1 < -TOL).sum()), max=float(max(0.0, -s1.min()))),
                pose_change=dict(rot_deg=rot, vertex_disp_rms_mm=rms_d, vertex_disp_max_mm=max_d),
                dev_loss_before=l0, dev_loss_after=l1, final=hist[-1])
    return T, info


def run(exp_id="R13_nonpen_from_R12", init="R12_piecewise_tukey_multistart"):
    Tz = np.load(EXP_DIR / init / "transforms.npz")
    t0 = time.time()
    body_T, infos, conv = {}, {}, True
    for b, (nm, names) in BODIES.items():
        Vb = np.vstack([p["vertices"] for p in PARTS if p["name"] in names])
        T, info = refine(b, Tz[f"T_WC_body{b}"], Vb)
        if not info["feasible"]:   # 강체로 충족 불가(템플: 실물은 휘어 있음) → 시작 자세 유지, 비강체 단계에서 다룰 문제로 기록
            info["applied"] = False
            T = Tz[f"T_WC_body{b}"]
        else:
            info["applied"] = True
            conv &= info["converged"]
        body_T[b] = T; infos[nm] = info
        print(f"  {nm}: excess {info['excess_before']} -> {info['excess_after']} | abs pen max {info['pen_abs_before']['max']:.3f} -> "
              f"{info['pen_abs_after']['max']:.3f} | pose {info['pose_change']} | dev_loss {info['dev_loss_before']:.5f} -> "
              f"{info['dev_loss_after']:.5f} | mu_step {info['mu_step_final']} conv {info['converged']} feasible {info['feasible']}", flush=True)
    fit = dict(converged=bool(conv), applied_bodies=[k for k, v in infos.items() if v["applied"]],
               kept_init_bodies=[k for k, v in infos.items() if not v["applied"]], time_s=time.time() - t0, per_body=infos)
    params = dict(init=init, model="5 rigid bodies, jig non-penetration penalty (T_jig fixed)", kernel="tukey", kparam=KPARAM,
                  schedule=SCHED, tol_mm=TOL, cand_radius_mm=CAND_R, mu_steps=MU_STEPS, step_cap=dict(rot_deg=0.1, trans_mm=STEP_TRANS),
                  constraint="signed distance of body CAD vertices (at T_jig·T_WC_b⁻¹) to jig plate ≥ −(design-pose overlap + tol)",
                  feasibility=dict(max_excess_mm=JIG_FEASIBLE_EXCESS, max_dev_loss_ratio=JIG_MAX_LOSS_RATIO))
    return record(exp_id, "F004/F007", "Piecewise rigid + jig non-penetration (from R12)", params, P, SETS, body_T, BSC, fit,
                  hypothesis="R12 자세는 지그 기준으로 부품이 지그 판을 최대 0.8–0.9 mm 파고든다. 비침투 제약을 걸면 물리적으로 가능한 자세가 되고 "
                             "dev 적합은 크게 나빠지지 않는다(침투가 약하게 정해지는 방향에서 생겼다면).")




# ----------------------------------------------------------------------------- 지그 자세 보정 J13
# R13 + Y3 실행(2026-10-29) 결과: Y3 변형이 COVER_REAR 를 다시 지그 속으로 끌어당겼고, 측정된 제품 점 자체가 T_jig 기준으로
# 지그 CAD 속에 있었다(E1 9.0 %, 기존 PCD 4.2 %, 깊이 중앙값 0.4–0.5 mm). 따라서 지그 자세 T_jig 를 다음으로 다시 추정한다:
#   지그 측정점 p2pl(Tukey 0.3, segment 의 지그 ICP 와 같은 정의)  +  μ·Σ min(0, s_k + TOL)²
#   s_k = 측정된 제품 점(label ≥ 1, 유효) 을 T_jig 로 옮겼을 때 지그 판까지 부호 거리 (지그 속 = 음수)
# 제품 정합(T_WC_b, 변형)은 바꾸지 않는다. 지그 기준 부품 위치 M_b = T_jig·T_WC_b⁻¹ 만 달라진다.
JIG_SCHED = [(1.0, 40), (0.5, 80)]
JIG_N = 80000


def refine_jig(seed=0):
    rng = np.random.default_rng(seed)
    T0 = T_JIG.copy()
    jidx = np.nonzero((LAB == 0) & SETS["valid"])[0]
    jidx = rng.choice(jidx, min(JIG_N, len(jidx)), replace=False)
    pidx = np.nonzero((LAB >= 1) & SETS["valid"])[0]
    s_init, _ = signed_to_jig(transform(T0, P[pidx]))
    pidx = pidx[np.abs(s_init) < CAND_R]
    T = T0.copy()
    hist, small = [], 0

    def jig_fit(T_):
        X = transform(T_, P[jidx]); c = JIG.closest(X); r = ((X - c["q"]) * c["n"]).sum(1); ok = c["dist"] < 0.5
        return float(np.sqrt(np.mean(r[ok] ** 2))), float(ok.mean())
    for k in MU_STEPS:
        small = 0
        for dm, iters in JIG_SCHED:
            for it in range(iters):
                X = transform(T, P[jidx])
                c = JIG.closest(X)
                ii = np.nonzero(c["dist"] < dm)[0]
                r = ((X[ii] - c["q"][ii]) * c["n"][ii]).sum(1)
                w = kernel_weights(r, "tukey", KPARAM)
                A = np.c_[np.cross(X[ii], c["n"][ii]), c["n"][ii]]
                H = (A * w[:, None]).T @ A
                g = (A * w[:, None]).T @ (-r)
                Y = transform(T, P[pidx])
                cp = JIG.closest(Y)
                s = ((Y - cp["q"]) * cp["n"]).sum(1)
                act = s < -TOL
                if act.any():
                    mu = (10.0 ** k) * w.sum() / max(int(act.sum()), 1)
                    Jp = np.c_[np.cross(Y[act], cp["n"][act]), cp["n"][act]]
                    H += mu * Jp.T @ Jp
                    g += mu * Jp.T @ (-(s[act] + TOL))
                xi = clip_step(np.linalg.solve(H + 1e-9 * np.eye(6), g))
                dT = _se3(xi)
                T = dT @ T
                disp = float(np.sqrt(np.mean(np.sum((transform(dT, X) - X) ** 2, 1))))
                hist.append(dict(mu_step=k, d_max=dm, n_pen=int(act.sum()), max_pen=float(max(0, -s.min())), disp_rms=disp))
                small = small + 1 if (dm == JIG_SCHED[-1][0] and disp < CONV_DISP) else 0
                if small >= 5:
                    break
        Y = transform(T, P[pidx]); s, _ = signed_to_jig(Y)
        if (-s - TOL).max() <= 0.02 or (s < -TOL).mean() < 0.002:
            break
    rot, _ = pose_diff(T0, T)
    Vj = PARTS[0]["vertices"][::20]
    dj = np.linalg.norm(transform(T0 @ np.linalg.inv(T) , Vj) - Vj, axis=1)   # 같은 지그 CAD 위치의 W 기준 이동(지그 판 전체)
    s0, _ = signed_to_jig(transform(T0, P[pidx])); s1, _ = signed_to_jig(transform(T, P[pidx]))
    rms0, inl0 = jig_fit(T0); rms1, inl1 = jig_fit(T)
    info = dict(n_jig_pts=int(len(jidx)), n_prod_cand=int(len(pidx)), iterations=len(hist), converged=bool(small >= 5),
                mu_step_final=int(hist[-1]["mu_step"]),
                prod_inside_before=dict(n=int((s0 < -TOL).sum()), frac=float((s0 < -TOL).mean()), max=float(max(0, -s0.min()))),
                prod_inside_after=dict(n=int((s1 < -TOL).sum()), frac=float((s1 < -TOL).mean()), max=float(max(0, -s1.min()))),
                jig_fit_before=dict(rmse_p2pl=rms0, inlier_frac_0p5=inl0), jig_fit_after=dict(rmse_p2pl=rms1, inlier_frac_0p5=inl1),
                pose_change=dict(rot_deg=rot, plate_disp_rms_mm=float(np.sqrt(np.mean(dj ** 2))), plate_disp_max_mm=float(dj.max())))
    out = EXP_DIR / "J13_jig_nonpen"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "T_jig.npz", T_jig=T, T_jig_init=T0)
    import json
    (out / "record.json").write_text(json.dumps(dict(exp_id="J13_jig_nonpen", tol_mm=TOL, schedule=JIG_SCHED, info=info,
                                                     note="지그 자세 재추정: 지그 점 p2pl + 측정 제품 점 지그 비침투. 제품 정합은 그대로."),
                                                ensure_ascii=False, indent=1, default=float))
    print(json.dumps(info, ensure_ascii=False, indent=1, default=float))
    return T, info


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "jig":
        refine_jig()
    else:
        rec, _ = run()
        print({k: (round(v["rmse_p2pl"], 4), round(v["ratio"], 3), round(v["max_p2s_all"], 2)) for k, v in rec["metrics"].items()
               if k in ("product_all", "product_val", "rim_all", "rim_val")})
