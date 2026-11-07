"""COVER_REAR 들뜸 휨 + 지그 비침투 정합 R15 (사용자 지시 2026-10-29: PCD 를 기준으로 CAD 가 움직여야 한다. 앞테 양옆 들뜸은
실제로 존재한다. 지그를 관통하지 않는 선에서 정합한다).

배경: R12(곧은 강체 CAD)는 앞테 양옆(|x| 20–60 mm)의 실제 들뜸(국소 지그 기준 설계 대비 v8 +0.7~+1.7, v7 +0.3~+0.76 mm)을
따라가지 못해 그 구간 잔차가 +0.2~+0.9 mm 로 남고, 끝 탭·코받침 팔에서 지그를 0.3–0.72 mm 파고든다(정확 판정).

모델 (body 1 = COVER_REAR 만, 템플·SPK 는 R14b 자세 그대로):
  - 강체 6 자유도 T(카메라→CAD) + 수직 휨장 w(x, z): CAD 좌표 x–z 평면 위 uniform cubic B-스플라인(nonrigid.FFD2D, 매듭 간격 H mm),
    변형 꼭짓점 v' = v + (0, w(v_x, v_z), 0). 같은 (x, z) 의 윗면·아랫면이 같은 양만큼 움직이므로 두께가 보존된다(국소 찌그러짐 불가).
  - 목적: dev 점 Tukey(0.3) p2pl(변형 CAD 대비) 합 + λ_b·N/행수·‖L c‖² (L = FFD2D 2차 차분, 곡률 단위) + 작은 Tikhonov.
  - 제약: 변형 CAD 꼭짓점 + 면 표본(절단평면)의 지그(휜 모델, 정확 부호거리) 침투 ≤ a_j = max(0.1, 평판 설계 겹침).
  - 풀이: contact_rigid 와 같은 재선형화 SQP(LDP/NNLS, LP 회복, merit 역추적, 신뢰영역 0.1°/0.1 mm/휨 계수 0.1 mm),
    다중 시작(R12, 설계, R12 교란), 가능해∧수렴 중 dev 절단 L2 최소.
평가: expt.record (고정 평가 집합, 변형 메시 저장), 관통 점검(꼭짓점·면, COVER_REAR 변형 메시), 형상 지표(보고만), 들뜸 단면(w(x)).
사용 (src 에서): SG_SERIES=v8 SG_PCD_FILTER=guided1.0 ../.venv/bin/python contact_lift.py      (v7: SG_SERIES=v7)
환경변수: SG_LIFT_H(기본 15 mm), SG_LIFT_LAMB(기본 1.0), SG_LIFT_EXP(실험 ID), SG_LIFT_BASE(템플·SPK 자세, 기본 R14b_contact_rigid_face)
  SG_LIFT_SPARSE=cov → R16(희소 구간 판 강성, lift_sparse.py; 사용자 결정 2026-10-30 '성긴 촬영에서만 켜지는 안전장치').
    점이 성긴 매듭(±h 창 물리 채움률 < 0.5) 둘레 굽힘 행만 묶는다(R16 = R15 + Lᵀ·diag(p)·L). 묶음 행이 0 이면(조밀 촬영)
    R 을 건드리지 않아 R15 와 같은 풀이가 된다. 기본 실험 ID R16b_lift_sparse_CR_h{H}_lb{λ}(b = 규칙 P1, 2026-10-30), 진단 sparse_prior.{npz,json,png}.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

import contact_rigid as cr

H_LIFT = float(os.environ.get("SG_LIFT_H", "15"))
LAM_B = float(os.environ.get("SG_LIFT_LAMB", "1.0"))
LAM_0 = 1e-6
LAM_AFF = 1e3               # 휨장의 아핀 성분(상수·x·z 기울기) 벌점: 강체(수직 이동·두 수평축 회전)와 겹치는 영공간 제거
CAP_C = 0.1                 # mm: 반복당 휨 계수 변화 상한
BASE_EXP = os.environ.get("SG_LIFT_BASE", "R14b_contact_rigid_face")
SPARSE = os.environ.get("SG_LIFT_SPARSE", "")
if SPARSE not in ("", "cov"):
    raise ValueError(f"SG_LIFT_SPARSE 는 비우거나 cov: {SPARSE!r}")
_SPARSE_SFX = "".join(f"_{k}{os.environ[e]}" for k, e in (("t", "SG_LIFT_SPARSE_TAU"), ("K", "SG_LIFT_SPARSE_K")) if os.environ.get(e))  # 기본값이 아니면 실험 ID 에 표시
_BODY_SFX = "" if os.environ.get("SG_LIFT_BODY", "1") == "1" else f"_b{os.environ['SG_LIFT_BODY']}"
EXP_ID = os.environ.get("SG_LIFT_EXP", f"R16b_lift_sparse_CR_h{H_LIFT:g}_lb{LAM_B:g}{_SPARSE_SFX}" if SPARSE else f"R15_lift_CR_h{H_LIFT:g}_lb{LAM_B:g}{_BODY_SFX}")
STARTS = ("R12", "design", "R12_pert1")
B_CR = int(os.environ.get("SG_LIFT_BODY", "1"))   # 휨을 줄 body (기본 1 = COVER_REAR). 2/3 = 템플 L/R (사용자 요청 2026-10-30: 안경다리에도 적용)
if B_CR not in (1, 2, 3):
    raise ValueError(f"SG_LIFT_BODY 는 1(COVER_REAR)·2(TEMPLE_L)·3(TEMPLE_R): {B_CR}")
if SPARSE and B_CR != 1:
    raise ValueError("SG_LIFT_SPARSE(R16) 채움률 창은 COVER_REAR 영역용이다 — 템플에는 쓰지 않는다")
_L = {}


class LiftBody:
    """COVER_REAR: 강체 T + 수직 휨 계수 c. 변형은 CAD(body) 좌표에서 v' = v + (0, B(v) c, 0)."""

    def __init__(self):
        from nonrigid import FFD2D
        from scene import transform
        from segment import BODIES
        W = cr._W
        self.tf = transform
        self.b, self.nm = B_CR, BODIES[B_CR][0]
        self.parts = [p for p in W["PARTS"] if p["name"] in BODIES[B_CR][1]]
        self.V0 = cr.body_vertices(B_CR)
        self.Tri, self.emax = cr.body_tris(B_CR)
        lo, hi = self.V0.min(0), self.V0.max(0)
        self.ffd = FFD2D((lo[0], hi[0]), (lo[2], hi[2]), H_LIFT)
        self.n = self.ffd.n
        self.Bv = self.ffd.basis(self.V0).tocsr()
        L = self.ffd.bending_operator()
        idx = cr._W["DEV"][cr._W["LAB"][cr._W["DEV"]] == B_CR]
        self.src = cr._W["P"][idx]
        N = len(self.src)
        # 아핀 성분 Q c = (꼭짓점 평균 w, x·w, z·w 의 정규화 모멘트) → 0 이 되도록 벌점 (강체가 그 몫을 맡는다)
        xc, zc = self.V0[:, 0] - self.V0[:, 0].mean(), self.V0[:, 2] - self.V0[:, 2].mean()
        Aff = np.c_[np.ones(len(self.V0)), xc / max(np.abs(xc).max(), 1e-9), zc / max(np.abs(zc).max(), 1e-9)]
        Q = (sp.csr_matrix(Aff.T) @ self.Bv).toarray() / len(self.V0)
        self.Q = Q
        self.R = (LAM_B * N / max(L.shape[0], 1) * (L.T @ L) + LAM_0 * N / self.n * sp.eye(self.n)).toarray() + LAM_AFF * N * (Q.T @ Q)
        self.T_jig = W["T_jig"]
        self.T12 = W["Tz"][f"T_WC_body{B_CR}"]
        self.sparse_info, self.sparse_diag = None, None
        if SPARSE:                                   # R16: 희소 구간 굽힘 행에만 강성 추가 (묶음 0 행이면 self.R 그대로)
            import lift_sparse
            self.R, self.sparse_info, self.sparse_diag = lift_sparse.build(self, L, LAM_B)
        self.a_v, self.design_overlap = cr.design_allowance(self.V0)
        self.reset_samples()

    # ---------- 변형
    def basis(self, X):
        return self.ffd.basis(X).tocsr()

    def deformed(self, c):
        V = self.V0.copy()
        V[:, 1] += self.Bv @ c
        return V

    def scene(self, c):
        from scene import CadScene
        return CadScene([dict(name="body", group="product", vertices=self.deformed(c), triangles=self.Tri, face_id=None, surf_type=None)],
                        groups=("product",))

    def G(self, T):
        return self.T_jig @ np.linalg.inv(T)

    # ---------- 제약 점 (꼭짓점 + 면 표본, 변형 전 좌표)
    def reset_samples(self):
        self.P_all, self.a_all, self.B_all = self.V0, self.a_v, self.Bv
        self.n_face_added = 0
        self.cand, self.key_cand = None, None

    def add_samples(self, S0, aS):
        self.P_all = np.vstack([self.P_all, S0])
        self.a_all = np.r_[self.a_all, aS]
        self.B_all = sp.vstack([self.B_all, self.basis(S0)]).tocsr()
        self.n_face_added += len(S0)
        self.cand = None

    def cons(self, T, c):
        Pd = self.P_all.copy()
        Pd[:, 1] += self.B_all @ c
        Gm = self.G(T)
        key = (T, c)
        if self.cand is None or np.abs(self.tf(Gm, Pd[::50]) - self.tf(self.G(self.key_cand[0]), self._pd_ref[::50])).max() > 1.0:
            _, _, inf = cr._W["SW"].query(self.tf(Gm, Pd), parity_max=0.0)
            self.cand = np.nonzero(inf["d"] < cr.CAND_R)[0]
            self.key_cand, self._pd_ref = key, Pd.copy()
        Pc = Pd[self.cand]
        s, g, _ = cr._W["SW"].query(self.tf(Gm, Pc))
        return s, g, Pc, Gm, self.a_all[self.cand], self.B_all[self.cand]

    def viol(self, T, c):
        s, _, _, _, a, _ = self.cons(T, c)
        return float(max(0.0, (-s - a).max())) if len(s) else 0.0

    # ---------- 데이터 항
    def objective(self, T, c, dmax, sc=None):
        sc = sc or self.scene(c)
        cc = sc.closest(self.tf(T, self.src))
        rho = np.where(cc["dist"] < dmax, cr.tukey_rho(cc["p2pl"]), cr.C_T ** 2 / 6)
        return float((rho.sum() + 0.5 * c @ self.R @ c) / len(self.src))

    def data_metrics(self, T, c):
        cc = self.scene(c).closest(self.tf(T, self.src))
        r, d = cc["p2pl"], cc["dist"]
        return dict(tukey=float(np.mean(np.where(d < 0.5, cr.tukey_rho(r), cr.C_T ** 2 / 6))),
                    trunc_l2=float(np.mean(np.where(d <= cr.TAU, r ** 2, cr.TAU ** 2))), ratio=float((d <= cr.TAU).mean()))

    def face_check(self, T, c):
        V = self.deformed(c)
        fc = cr.face_scan(V, self.Tri, self.emax, self.G(T))
        if len(fc["worst"]):
            S0 = fc["worst"].copy()
            S0[:, 1] -= self.basis(S0) @ c          # 수직 이동만 있으므로 (x, z) 가 같다 → 변형 전 좌표
            fc["worst0"] = S0
            fc["worst_a"] = cr.design_allowance(S0)[0]   # 허용은 변형 전(설계) 위치의 겹침 기준
        else:
            fc["worst0"] = np.zeros((0, 3))
        return fc


def _model_step(body, T, c, dmax, cap):
    from scipy.optimize import linprog
    from nonrigid import DeformableBody  # noqa: F401  (closest_with_origin 과 같은 방식)
    import open3d as o3d
    from nonrigid import surface_points_from_hits
    X = body.tf(T, body.src)
    sc = body.scene(c)
    r_ = sc.scene.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))
    prim = r_["primitive_ids"].numpy().astype(np.int64)
    uv = r_["primitive_uvs"].numpy().astype(np.float64)
    qd = r_["points"].numpy().astype(np.float64)
    nd = r_["primitive_normals"].numpy().astype(np.float64)
    q0 = surface_points_from_hits(body.V0, body.Tri, prim, uv)
    dist = np.linalg.norm(X - qd, axis=1)
    rr = ((X - qd) * nd).sum(1)
    ok = dist < dmax
    w = cr.tukey_w(rr[ok])
    Ar = np.c_[np.cross(X[ok], nd[ok]), nd[ok]]
    Ac = -(body.basis(q0[ok]).multiply(nd[ok, 1][:, None])).toarray()      # dr/dc = −n_y B(q0)
    A = np.c_[Ar, Ac]
    nv = 6 + body.n
    H = (A * w[:, None]).T @ A
    H[6:, 6:] += body.R
    H += 1e-9 * np.trace(H) / nv * np.eye(nv)
    g = (A * w[:, None]).T @ (-rr[ok])
    g[6:] -= body.R @ c
    rho = np.where(dist < dmax, cr.tukey_rho(rr), cr.C_T ** 2 / 6)
    F_old = float((rho.sum() + 0.5 * c @ body.R @ c) / len(body.src))
    s, gs, Pc, Gm, a, Bc = body.cons(T, c)
    v_old = float(max(0.0, (-s - a).max())) if len(s) else 0.0
    near = (s + a) < cr.NEAR_LIN
    m = gs[near] @ Gm[:3, :3]
    Jr = np.c_[np.cross(m, Pc[near]), -m]
    Jc = Bc[near].multiply(m[:, 1][:, None]).toarray()                      # ds/dc = (R_Gᵀ∇s)_y B(p)
    Jc_all = np.c_[Jr, Jc]
    dc = -a[near] - s[near]
    capv = np.r_[cap[:6], np.full(body.n, cap[6])]
    tau, lp, used_lp = 0.0, None, False
    if len(dc) and dc.max() > 0:
        used_lp = True
        lp = linprog(np.r_[np.zeros(nv), 1.0], A_ub=-np.c_[Jc_all, np.ones(len(Jc_all))], b_ub=-dc,
                     bounds=[(-capv[k], capv[k]) for k in range(nv)] + [(0, None)], method="highs")
        tau = float(lp.x[-1]) if lp.status == 0 else float(dc.max())
    Cm = np.vstack([Jc_all, np.eye(nv), -np.eye(nv)]) if len(Jc_all) else np.vstack([np.eye(nv), -np.eye(nv)])
    dm = np.r_[dc - tau - 1e-7, -capv, -capv] if len(Jc_all) else np.r_[-capv, -capv]
    x, feas = cr.ldp_qp(H, g, Cm, dm)
    if not feas:
        x = lp.x[:nv] if (lp is not None and lp.status == 0) else np.zeros(nv)
    pred = float((-g @ x + 0.5 * x @ H @ x) / len(body.src))
    return dict(x=x, pred=pred, F=F_old, v=v_old, tau=tau, feas=bool(feas), lp=used_lp, X=X)


def solve(body, T0, c0, sched):
    T, c = T0.copy(), c0.copy()
    hist, n_lp, reason = [], 0, "maxiter"
    cap0 = np.r_[[cr.CAP_R] * 3, [cr.CAP_T] * 3, CAP_C]
    for dmax, iters in sched:
        small, scale, reason = 0, 1.0, "maxiter"
        for it in range(iters):
            st = _model_step(body, T, c, dmax, cap0 * scale)
            n_lp += st["lp"]
            x = st["x"]
            phi_old = st["F"] + cr.NU * st["v"]
            acc, alpha, F_new, v_new = False, 0.0, st["F"], st["v"]
            for alpha in (1.0, 0.5, 0.25, 0.125):
                Tn = cr.se3(alpha * x[:6]) @ T
                cn = c + alpha * x[6:]
                v_new = body.viol(Tn, cn)
                F_new = body.objective(Tn, cn, dmax)
                if F_new + cr.NU * v_new < phi_old - 1e-10:
                    acc = True
                    break
            disp = 0.0
            if acc:
                Xn = body.tf(Tn, body.src[::10])
                disp = float(np.sqrt(np.mean(np.sum((Xn - st["X"][::10]) ** 2, 1)))) + float(np.abs(alpha * x[6:]).max())
                T, c = Tn, cn
                scale = min(1.0, scale * 2.0)
            hist.append(dict(dmax=dmax, it=it, F=F_new if acc else st["F"], viol=v_new if acc else st["v"], alpha=alpha if acc else 0.0,
                             tau=st["tau"], qp_feasible=st["feas"], disp=disp, pred=st["pred"], scale=scale))
            small = small + 1 if (acc and disp < 1e-4) else 0
            if small >= 4:
                reason = "small_steps"
                break
            if not acc:
                full = st if scale == 1.0 else _model_step(body, T, c, dmax, cap0)
                if -full["pred"] < cr.PRED_STAT * full["F"] and full["v"] <= cr.FEAS:
                    reason = "stationary"
                    break
                scale *= 0.25
                if scale < 1.0 / 256:
                    reason = "stalled"
                    break
    return T, c, hist, n_lp, reason


def lift_profile(body, c):
    """5 mm 구간별 실제 꼭짓점의 휨 w 중앙값·범위 (재료가 있는 곳만). COVER_REAR 는 x 축, 템플은 긴 축 z."""
    w = body.Bv @ c
    ax = 0 if body.b == 1 else 2
    lo, hi = (-75, 75) if ax == 0 else (int(np.floor(body.V0[:, 2].min() / 5) * 5), int(np.ceil(body.V0[:, 2].max() / 5) * 5))
    out = []
    for x0 in range(lo, hi, 5):
        m = (body.V0[:, ax] >= x0) & (body.V0[:, ax] < x0 + 5)
        if m.sum() > 50:
            out.append(dict(x=x0 + 2.5, axis="xz"[ax // 2], n=int(m.sum()), w_med=round(float(np.median(w[m])), 4),
                            w_p05=round(float(np.percentile(w[m], 5)), 4), w_p95=round(float(np.percentile(w[m], 95)), 4)))
    return out


def fit_start(tag):
    t0 = time.time()
    body = LiftBody()
    starts = cr.starts_for(body)                    # LiftBody 도 b·tf·T12·src·G·T_jig 를 가진다
    T0, sched = starts[tag]
    c0 = np.zeros(body.n)
    T, c, hist, n_lp, reason = solve(body, T0, c0, sched)
    rounds = 0
    for rounds in range(1, cr.CUT_ROUNDS + 1):
        fc = body.face_check(T, c)
        if fc["max_excess"] <= cr.FEAS_FACE or not len(fc["worst0"]):
            break
        body.add_samples(fc["worst0"][:cr.CUT_ADD], fc["worst_a"][:cr.CUT_ADD])
        T, c, h2, n2, reason = solve(body, T, c, ((sched[-1][0], sched[-1][1]),))
        hist += h2
        n_lp += n2
    fc = body.face_check(T, c)
    V = body.deformed(c)
    sv, _, _ = cr._W["SW"].query(body.tf(body.G(T), V))
    ex_v = -sv - body.a_v
    dm = body.data_metrics(T, c)
    from nonrigid import DeformableBody, shape_metrics
    db = DeformableBody(body.parts)
    db.V = V
    shp = shape_metrics(db)
    ev = dict(start=tag, stop_reason=reason, converged=bool(reason in ("small_steps", "stationary")), iterations=len(hist), n_lp=n_lp,
              cut_rounds=rounds, face_constraints_added=body.n_face_added,
              max_depth=float(max(0.0, -sv.min())), max_excess=float(max(0.0, ex_v.max())), n_over_tol=int((-sv - cr.TOL > cr.REPORT_EXCESS).sum()),
              face_max_depth=fc["max_depth"], face_max_excess=fc["max_excess"], face_n_over_tol=fc["n_over_tol"], face_hot_capped=fc.get("hot_capped"),
              feasible=bool(ex_v.max() <= cr.FEAS and fc["max_excess"] <= cr.FEAS_FACE), lift_max=float((body.Bv @ c).max()),
              lift_min=float((body.Bv @ c).min()), lift_affine_moments=(body.Q @ c).round(5).tolist(), rot_vs_R12_deg=cr.rot_deg(body.T12, T),
              shape=shp, lift_profile=lift_profile(body, c),
              time_s=time.time() - t0, **dm)
    print(f"  [{os.environ.get('SG_SERIES')}] {body.nm} {tag}: L2 {dm['trunc_l2']:.5f} Tukey {dm['tukey']:.5f} ratio {dm['ratio']:.3f} | "
          f"꼭짓점 {ev['max_depth']:.3f} 면 {ev['face_max_depth']:.3f} | 들뜸 {ev['lift_min']:+.2f}~{ev['lift_max']:+.2f} mm | "
          f"strain p99 {shp['strain_p99'] * 100:.2f}% | rot {ev['rot_vs_R12_deg']:.3f}° | {reason} it {len(hist)} {ev['time_s']:.0f}s", flush=True)
    return tag, T, c, ev


def run(nproc=3):
    from expt import BODY_NAMES, record
    from scene import CadScene
    from segment import BODIES
    cr._init()
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(nproc, len(STARTS)), initializer=cr._init) as pool:
        outs = pool.map(fit_start, STARTS)
    body = LiftBody()
    base = body.data_metrics(body.T12, np.zeros(body.n))
    runs = {tag: ev for tag, _, _, ev in outs}
    for ev in runs.values():
        ev.update(trunc_l2_rel=ev["trunc_l2"] / base["trunc_l2"] - 1, tukey_rel=ev["tukey"] / base["tukey"] - 1)
    feas = [t for t in runs if runs[t]["feasible"]]
    pool_ = [t for t in feas if runs[t]["converged"]] or feas
    best = min(pool_, key=lambda t: runs[t]["trunc_l2"]) if pool_ else None
    Tb = np.load(cr._W["EXP_DIR"] / BASE_EXP / "transforms.npz")
    body_T = {b: Tb[f"T_WC_body{b}"] for b in BODIES}
    scenes = {b: cr._W["BSC"][b] for b in BODIES}
    deformed = None
    if best:
        _, T, c, _ = [o for o in outs if o[0] == best][0]
        body_T[B_CR] = T
        V = body.deformed(c)
        scenes[B_CR] = CadScene(body.parts, groups=("product",), names=BODIES[B_CR][1], vertices_override=[V])
        deformed = {B_CR: [V]}
        np.savez(cr._W["EXP_DIR"] / f"{EXP_ID}_lift_coef.npz", c=c, h=H_LIFT, x0=body.ffd.x0, z0=body.ffd.z0, nx=body.ffd.nx, nz=body.ffd.nz)
    for tag in STARTS:
        r = runs[tag]
        print(f"{tag}: 가능 {r['feasible']} 수렴 {r['converged']} L2 {r['trunc_l2_rel'] * 100:+.1f}% 꼭짓점 {r['max_depth']:.3f} 면 {r['face_max_depth']:.3f}", flush=True)
    fit = dict(converged=bool(best and runs[best]["converged"]), best_start=best, n_feasible=len(feas), base_R12=base, runs=runs,
               time_s=time.time() - t0, templates_spk_from=BASE_EXP)
    params = dict(body=BODIES[B_CR][0], model=f"{BODIES[B_CR][0]} rigid 6 + vertical lift field w(x,z) (FFD2D uniform cubic B-spline), thickness-preserving, affine part penalized"
                  + (" + sparse-region plate stiffness R16 (lift_sparse.py)" if SPARSE else ""),
                  h_mm=H_LIFT, lam_b=LAM_B, lam_0=LAM_0, lam_affine=LAM_AFF, cap_coef_mm=CAP_C, starts=STARTS, base_for_other_bodies=BASE_EXP,
                  constraint="exact signed distance of deformed CAD vertices + face samples to warped jig ≥ −max(0.1, flat design overlap)",
                  solver="re-linearized SQP (LDP/NNLS, LP recovery, merit backtracking, trust region)",
                  selection="feasible ∧ converged → min dev truncated L2; fallback feasible", shape_metrics="report only (사용자 지시 2026-10-29)")
    if SPARSE:
        params["sparse_prior"] = {k: v for k, v in body.sparse_info.items() if k != "sparse_knots"}
        params["sparse_prior"]["sparse_knots"] = body.sparse_info["sparse_knots"]
    algo = ("COVER_REAR rigid + thickness-preserving lift bending + jig non-penetration (templates·SPK = R14b)" if B_CR == 1 else
            f"{BODIES[B_CR][0]} rigid + thickness-preserving lift bending + jig non-penetration (other bodies = {BASE_EXP})")
    hyp = "앞테 양옆의 실제 들뜸을 두께 보존 휨으로 표현하면, COVER_REAR 를 지그를 관통하지 않게 놓으면서 R12 보다 측정에 잘 맞출 수 있다."
    if SPARSE:
        algo += " + sparse-region plate stiffness (R16)"
        hyp = ("점이 성긴 촬영에서는 성긴 매듭 둘레 굽힘을 묶어 휨장이 성긴·뜬 점을 따라가지 않게 하고, 점이 충분한 촬영에서는 R15 와 같다"
               f" (이 촬영: 묶음 행 {body.sparse_info['n_rows_tied']}, R 이 R15 와 같음 = {body.sparse_info['R_identical_to_R15']}).")
    rec, _ = record(EXP_ID, "F008/F007", algo, params, cr._W["P"], cr._W["SETS"], body_T, scenes, fit, hypothesis=hyp,
                    notes="템플·SPK 는 R14b 자세. 형상 지표는 보고만.", deformed=deformed)
    if SPARSE:
        import lift_sparse
        lift_sparse.save_diagnostics(cr._W["EXP_DIR"] / EXP_ID, body.sparse_info, body.sparse_diag, title=f"{os.environ.get('SG_SERIES')}")
    print({k: (round(v["rmse_p2pl"], 4), round(v["ratio"], 3), round(v["max_p2s_all"], 2)) for k, v in rec["metrics"].items()
           if k in ("product_all", "product_val", "rim_all", "rim_val", f"body_{BODIES[B_CR][0]}", f"body_{BODIES[B_CR][0]}_rim")})
    return rec


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "run":
        run()
    elif mode == "smoke":
        cr._init()
        tag = sys.argv[2] if len(sys.argv) > 2 else "R12"
        _, _, _, ev = fit_start(tag)
        print(json.dumps({k: v for k, v in ev.items() if k not in ("shape",)}, ensure_ascii=False, default=float)[:2500])
