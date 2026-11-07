"""휨(비강체) 적합 단계의 지그 비침투 제약 Y3NP (사용자 지시 2026-10-29: 강체 정합으로 먼저 맞추고, 휨을 맞출 때 부품이
지그 속으로 파고드는 것은 막는다. 지그도 실제로 약간 휘어 있다).

순서: R12(강체, 제약 없음) 고정 → body 별 FFD3D 휨 적합 + 비침투 벌점.
  - 경계: 휜 지그 = CAD 지그 + jig_warp.py 의 높이 다항식(지그 측정점 적합, 측정 제품 점의 지그 속 비율 9 % → 1 % 로 검증).
  - 제약: body CAD 꼭짓점의 변형 위치 v + d(v) 를 지그 기준 실제 위치 y = G·(v + d(v)), G = T_jig·T_WC_b⁻¹ 로 옮겼을 때
          휜 지그 표면까지 부호 거리 s ≥ −TOL (TOL = 0.1 mm, 테셀레이션 여유). 설계 겹침은 허용하지 않는다
          (실물 템플은 고정부에서 휘어 지그를 파고들지 않으므로 휨으로 풀어야 한다).
  - 벌점: fit_ffd3d 의 매 IRLS 반복 선형계에 μ·Σ_j (g_j·u − c_j)² 를 더한다. g_j = [(R_Gᵀm)_x B_j, (R_Gᵀm)_y B_j, (R_Gᵀm)_z B_j],
          c_j = g_j·u_cur − (s_j + TOL) (위반 꼭짓점을 경계로 미는 선형화). μ = 10^k × Σw / 위반 수,
          마지막 스케일에서 초과 침투가 남으면 MU_ESC 반복마다 k 를 올린다(최대 3).
  - 데이터 항·정규화·스케줄(15 + 45 반복)은 Y3 와 같다(선택된 body 별 설정). 수렴 = 변위 < 1 µm 5 회 연속 + 초과 침투 ≤ 0.02 mm.
평가는 고정 집합(expt.record), 변형 메시 저장. 침투 통계(휜 지그 기준)와 기존 Y3 대비 지표를 함께 기록.
사용 (src 에서): SG_SERIES=v7 ../.venv/bin/python nonpen_nonrigid.py <selection.json> <EXP_ID>
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

TOL = 0.1
CAND_R = 3.0
SCHED = ((0.75, 15), (0.5, 45))   # Y3 와 같은 반복 예산 (처음 판 200 회 × μ 4 단계는 TEMPLE_L 1 시간 이상이라 폐기)
MU = 0.05
LAM0 = 1e-6
CONV_DISP = 1e-3
MU_STEPS = (0, 1, 2, 3)
STIFF_STEPS = (1,)                # 정규화 배수 단계. 사용자 지시 2026-10-29: 실제 휨은 일어나며 지그를 파고들지만 않으면 됨 → 형상 검사로 강성을 올리지 않음(형상 지표는 보고만). 이전 시도 (1, 3, 10, 30)
MU_ESC = 10                       # 마지막 스케일에서 초과 침투(>0.02 mm)가 남으면 10 반복마다 μ 단계 +1
RIGID = os.environ.get("SG_RIGID_INIT", "R12_piecewise_tukey_multistart")
# 제약 모드 (SG_NP_MODE):
#   strict   — 모든 꼭짓점 s ≥ −TOL. 강체 단계의 침투까지 휨으로 밀어내야 함 → Y3NP_R12_selv4 에서 찌그러짐(형상 실패)
#   monotone — 사용자 지시 2026-10-29 "비강체 정합 시 지그를 관통하지 않는 선에서만 정합": 휨이 어떤 꼭짓점도
#              강체 정합 직후보다 지그 쪽으로 더 넣지 못하고 새 침투도 TOL 을 넘지 못함, s ≥ −max(TOL, 강체 직후 깊이).
#              시작점(휨 0)이 항상 허용 영역이라 침투를 밀어내려 찌그러뜨리지 않는다. 강체 단계 침투는 그대로 남아 따로 보고.
MODE = os.environ.get("SG_NP_MODE", "strict")
assert MODE in ("strict", "monotone"), MODE
_W = {}


def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from cad_io import load_cached
    from common import RESULTS, rdir
    from expt import EXP_DIR
    from jig_warp import warped_jig_scene
    from rigid_experiments import DEV, LAB, P, SETS
    wz = np.load(rdir("f002") / "jig_warp.npz")
    parts = load_cached(RESULTS / "f001_v4")
    Tz = np.load(EXP_DIR / RIGID / "transforms.npz")
    _W.update(P=P, DEV=DEV, LAB=LAB, SETS=SETS, T_jig=SETS["T_jig"], JW=warped_jig_scene(parts, wz["coef"], int(wz["degree"])),
              body_T={b: Tz[f"T_WC_body{b}"] for b in (1, 2, 3, 4, 5)})


def _sd(Y):
    from jig_warp import signed_distance
    return signed_distance(_W["JW"], Y)   # 모서리 오판 제거한 부호 거리 (2026-10-29 수정)


def _ffd_fit(db, X, G, RG, s_init, allow, cfg, stiff):
    """FFD3D 휨 적합 + 비침투 벌점 1 회. stiff = 정규화(굽힘·막) 배수. db.V 를 갱신하고 info 반환."""
    from icp import kernel_weights
    from nonrigid import FFD3D
    from scene import transform
    lam_b, lam_m = cfg["lam_b"] * stiff, cfg["lam_m"] * stiff
    db.V = db.V0.copy()
    ffd = FFD3D(db.V0.min(0), db.V0.max(0), cfg["h"])
    L = ffd.bending_operator(); Eop, nc = ffd.strain_operator()
    N = len(X)
    reg1 = lam_b * N / max(L.shape[0], 1) * (L.T @ L) + LAM0 * N / ffd.n * sp.eye(ffd.n)
    R3 = (sp.block_diag([reg1, reg1, reg1]) + lam_m * N / max(nc, 1) * (Eop.T @ Eop)).tocsc()
    cand = np.abs(s_init) < CAND_R
    allow_c = allow[cand]
    Bc = ffd.basis(db.V0[cand])
    B0 = ffd.basis(db.V0)                                    # 전체 꼭짓점 변형 갱신용 (매 반복)
    hist, small, k = [], 0, MU_STEPS[0]               # μ 단계는 마지막 스케일 안에서 올린다 (MU_ESC)
    for dm, its in SCHED:
        small = 0
        for it in range(its):
            sc = db.scene()
            q0, qd, nd = db.closest_with_origin(sc, X)
            dist = np.linalg.norm(X - qd, axis=1)
            r = ((X - qd) * nd).sum(1)
            m = dist < dm
            w = kernel_weights(r[m], "tukey", 0.3)
            Bm = ffd.basis(q0[m]); nm = nd[m]
            A = sp.hstack([Bm.multiply(nm[:, [0]]), Bm.multiply(nm[:, [1]]), Bm.multiply(nm[:, [2]])]).tocsr()
            bvec = ((X[m] - q0[m]) * nm).sum(1)
            Aw = A.multiply(w[:, None]).tocsr()
            lhs = A.T @ Aw + R3
            rhs = Aw.T @ bvec
            Bw = Bm.multiply(w[:, None]).tocsr(); BtB = MU * (Bm.T @ Bw)
            lhs = lhs + sp.block_diag([BtB, BtB, BtB])
            dX = X[m] - q0[m]
            rhs = rhs + MU * np.concatenate([Bw.T @ dX[:, a] for a in range(3)])
            # 비침투 벌점 (휜 지그, 지그 기준 실제 위치)
            Vc = db.V0[cand] + Bc @ ffd.u
            s, mj = _sd(transform(G, Vc))
            act = s < -allow_c
            n_act = int(act.sum())
            if n_act:
                mu_p = (10.0 ** k) * w.sum() / n_act
                gdir = mj[act] @ RG                       # 행 = (R_Gᵀ m)ᵀ
                Ba = Bc[np.nonzero(act)[0]]
                Gm = sp.hstack([Ba.multiply(gdir[:, [0]]), Ba.multiply(gdir[:, [1]]), Ba.multiply(gdir[:, [2]])]).tocsr()
                u_vec = ffd.u.T.ravel()
                cvec = Gm @ u_vec - (s[act] + allow_c[act])
                lhs = lhs + mu_p * (Gm.T @ Gm)
                rhs = rhs + mu_p * (Gm.T @ cvec)
            lu = splu(lhs.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
            u_new = lu.solve(np.asarray(rhs, float)).reshape(3, ffd.n).T
            du = u_new - ffd.u
            ffd.u = u_new
            db.V = db.V0 + B0 @ ffd.u
            disp = float(np.sqrt(np.mean(np.sum((Bm @ du) ** 2, 1))))
            exc = float(max(0.0, (-s - allow_c).max()))
            hist.append(dict(mu_step=k, d_max=dm, it=it, n_corr=int(m.sum()), n_pen=n_act, max_excess=exc, disp_rms=disp))
            if dm == SCHED[-1][0] and (it + 1) % MU_ESC == 0 and exc > 0.02 and k < MU_STEPS[-1]:
                k += 1
            small = small + 1 if disp < CONV_DISP else 0
            if small >= 5 and exc <= 0.02:
                break
    info = dict(model="ffd3d_nonpen", h=cfg["h"], lam_b=lam_b, lam_m=lam_m, stiffness=stiff, iterations=len(hist),
                mu_step_final=hist[-1]["mu_step"], converged_last_stage=bool(small >= 5), final=hist[-1], history=hist)
    return info


def fit_body_np(task):
    b, cfg = task
    from nonrigid import DeformableBody, shape_metrics
    from nonrigid_experiments import MAX_DISP, STRAIN_P99
    from scene import transform
    from segment import BODIES
    from cad_io import load_cached
    from scene import CAD_CACHE
    parts = [p for p in load_cached(CAD_CACHE) if p["name"] in BODIES[b][1]]
    db = DeformableBody(parts)
    P, DEV, LAB = _W["P"], _W["DEV"], _W["LAB"]
    Tb = _W["body_T"][b]
    X = transform(Tb, P[DEV[LAB[DEV] == b]])
    G = _W["T_jig"] @ np.linalg.inv(Tb)
    RG = G[:3, :3]
    t0 = time.time()
    s_init, _ = _sd(transform(G, db.V0))
    ex_init = np.maximum(0, -s_init - TOL)
    allow = np.maximum(TOL, -s_init) if MODE == "monotone" else np.full(len(s_init), TOL)   # 꼭짓점별 허용 깊이
    if cfg["model"] == "rigid":
        info = dict(model="rigid", iterations=0)
        sm = shape_metrics(db)
    else:
        tries = []
        for stiff in STIFF_STEPS:            # 형상 검사(변형률·변위·뒤집힘) 통과할 때까지 정규화 강화 — 물리적으로 가능한 휨만
            info = _ffd_fit(db, X, G, RG, s_init, allow, cfg, stiff)
            sm = shape_metrics(db)
            ok = bool(sm["max_disp_mm"] <= MAX_DISP and sm["strain_p99"] <= STRAIN_P99 and sm["flipped_triangles"] == 0)
            tries.append(dict(stiffness=stiff, strain_p99=sm["strain_p99"], max_disp_mm=sm["max_disp_mm"], flipped=sm["flipped_triangles"],
                              shape_ok=ok, iterations=info["iterations"]))
            if ok:
                break
        info["stiffness_tries"] = tries
    s_fin, _ = _sd(transform(G, db.V))
    ex_fin = np.maximum(0, -s_fin - TOL)
    new_pen = np.maximum(0, -s_fin - allow)                       # 휨이 만든(허용 넘는) 침투
    shape_ok = bool(sm["max_disp_mm"] <= MAX_DISP and sm["strain_p99"] <= STRAIN_P99 and sm["flipped_triangles"] == 0)
    sc = db.scene(); rr = sc.closest(X)
    dev_loss = float(np.mean(np.where(rr["dist"] <= 0.3, rr["p2pl"] ** 2, 0.09)))
    info.update(excess_before=dict(n=int((ex_init > 0.02).sum()), max=float(ex_init.max())),
                excess_after=dict(n=int((ex_fin > 0.02).sum()), max=float(ex_fin.max())),
                new_penetration_by_bending=dict(n=int((new_pen > 0.02).sum()), max=float(new_pen.max())), mode=MODE,
                shape=sm, shape_ok=shape_ok, dev_loss=dev_loss, time_s=time.time() - t0, cfg=cfg)
    return b, info, db.V.copy()


def run(sel_path, exp_id, nproc=5):
    from expt import BODY_NAMES, record
    from nonrigid_experiments import GEN_GAP, bodies
    from evaluate import metrics
    from rigid_experiments import P, SETS
    doc = json.loads(Path(sel_path).read_text())
    sel = {int(b): v for b, v in doc["selection"].items()}
    _init()
    tasks = [(b, sel[b]["cfg"]) for b in (2, 1, 3, 4, 5)]
    with mp.get_context("spawn").Pool(min(nproc, len(tasks)), initializer=_init) as pool:
        outs = pool.map(fit_body_np, tasks)
    B = bodies(); infos = {}
    for b, info, V in outs:
        B[b].V = V; infos[BODY_NAMES[b]] = info
        print(f"  {BODY_NAMES[b]}: excess {info['excess_before']} -> {info['excess_after']} | dev_loss {info['dev_loss']:.5f} | "
              f"shape_ok {info['shape_ok']} | it {info.get('iterations')} mu {info.get('mu_step_final')} | new_pen {info['new_penetration_by_bending']} | "
              f"strain_p99 {info['shape']['strain_p99']:.4f} max_disp {info['shape']['max_disp_mm']:.3f}", flush=True)
    body_T = _W["body_T"]
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    shape_ok = bool(all(v["shape_ok"] for v in infos.values()) and gap <= GEN_GAP)
    fit = dict(converged=bool(all(v.get("converged_last_stage", True) for v in infos.values())), per_body=infos,
               time_s=float(sum(v["time_s"] for v in infos.values())))
    params = dict(stiff_steps=STIFF_STEPS, rigid_init=RIGID, selection=str(sel_path), body_models={BODY_NAMES[b]: sel[b]["cfg"] for b in sel}, tol_mm=TOL, constraint_mode=MODE,
                  boundary="warped jig (jig_warp.npz, CAD jig + height polynomial fit to measured jig points)",
                  schedule=SCHED, mu_p2p=MU, mu_steps=MU_STEPS, mu_esc_every=MU_ESC)
    hyp = {"strict": "휨 적합에 휜 지그 비침투를 걸면 부품이 지그를 파고들지 않으면서 Y3 와 비슷한 적합을 유지한다.",
           "monotone": "휨이 지그 쪽으로 더 들어가지 못하게만 막으면(강체 단계 침투는 유지) 형상이 정상이면서 휨으로 새 침투가 생기지 않는다."}[MODE]
    return record(exp_id, "F008", f"Rigid(R12) + per-body FFD3D with warped-jig non-penetration ({MODE})", params, P, SETS, body_T, scenes, fit,
                  hypothesis=hyp,
                  shape_ok=shape_ok, extra=dict(generalization_gap_product=gap),
                  deformed={b: db.deformed_parts() for b, db in B.items()})


if __name__ == "__main__":
    rec, _ = run(sys.argv[1], sys.argv[2])
    print({k: (round(v["rmse_p2pl"], 4), round(v["ratio"], 3), round(v["max_p2s_all"], 2)) for k, v in rec["metrics"].items()
           if k in ("product_all", "product_val", "rim_all", "rim_val")})
