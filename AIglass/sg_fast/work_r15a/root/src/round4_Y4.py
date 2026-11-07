"""F007 round4 / Y4: 평가 일관 목적함수 (evaluation-consistent objective).

평가: 대응 = p2s <= 0.3 (절단), RMSE = 대응점 p2pl RMS, 비율 = 대응 수 / 고정 집합.
dev 절단 손실  L_dev = mean_{dev}( p2pl² if p2s<=0.3 else 0.3² )  (piecewise_experiments.dev_objective 와 동일 정의)
기존 적합: Tukey(0.3) IRLS on p2pl, gate p2s<0.5 (강체 R12 / 비강체 N10).
본 스크립트: 평가에 더 직접 맞춘 가중 방식을 dev 점만으로 적합·선정.
  (a) TLS: p2s<=c 이면 w=1, 아니면 0 (hard gate) — c 를 0.75→0.3 으로 단계적 축소 (GNC 경로), 또는
      Yang et al. 2020 GNC-TLS (μ 증가, 최종 μ→∞ 에서 hard TLS@0.3)
  (b) Geman-McClure / Welsch (GNC: 유효 스케일 c·sqrt(μ), μ 16→1)
  (c) symmetric point-to-plane: 법선 n_s = normalize(n_CAD + n_PCD) (PCD 법선은 dev 점만으로 PCA r=0.6)
강체: R12 body 별 변환에서 출발.  비강체: N10 과 같은 FFD3D 정규화(h5, λb1, λm100, μp2p 0.05)에 가중 방식만 교체.
선정 기준: dev 절단 손실 (val 미사용). val 은 보고 전용.

사용 (src 에서, env SG_SERIES=v3 SG_PCD_FILTER=guided1.0 SG_RIGID_INIT=R12_piecewise_tukey_multistart):
  python round4_Y4.py rigid_sweep
  python round4_Y4.py nr_fit VARIANT RIGID_SRC      (RIGID_SRC: R12 | Y4R)
  python round4_Y4.py record_rigid VARIANT EXP_ID
  python round4_Y4.py record_nr STATE_NAME EXP_ID
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from common import RESULTS, local_plane_stats
from expt import BODY_NAMES, EXP_DIR, record
from icp import _se3, kernel_weights, pose_diff
from nonrigid import FFD3D, shape_metrics
from nonrigid_experiments import GEN_GAP, MAX_DISP, STRAIN_P99, bodies
from rigid_experiments import BSC, DEV, LAB, P, SETS
from scene import transform
from segment import BODIES

OUT = RESULTS / "f007_round4" / "Y4"
OUT.mkdir(parents=True, exist_ok=True)
TAU = 0.3
R12 = "R12_piecewise_tukey_multistart"
N10 = "N10_ffd3d_h5_b1_m100_mu0.05"
CONV_DISP, CONV_WIN = 1e-3, 5


def load_T(exp):
    Tz = np.load(EXP_DIR / exp / "transforms.npz")
    return {b: Tz[f"T_WC_body{b}"] for b in BODIES}


def dev_idx(b):
    return DEV[LAB[DEV] == b]


# ---------------------------------------------------------------- PCD 법선 (dev 점만)
_NP = {}


def pcd_normals(b, radius=0.6):
    """body b 의 dev 점만으로 PCA 법선 (camera frame, 카메라 쪽으로 향함). NaN = 이웃 부족."""
    if b not in _NP:
        Pd = P[dev_idx(b)]
        _, Nd, _, _ = local_plane_stats(Pd, radius, None, min_nb=6)
        Nd *= -np.sign((Nd * Pd).sum(1))[:, None]
        _NP[b] = Nd
    return _NP[b]


def sym_normal(n_cad, n_pcd_W, min_dot=0.7):
    """symmetric p2pl 법선. PCD 법선을 CAD 법선 쪽으로 정렬, 각도 > ~45° 이거나 무효면 CAD 법선 사용."""
    ok = np.isfinite(n_pcd_W).all(1)
    npw = np.where(ok[:, None], n_pcd_W, n_cad)
    d = (npw * n_cad).sum(1)
    npw = npw * np.sign(np.where(d == 0, 1, d))[:, None]
    ns = npw + n_cad
    ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    use = ok & (np.abs(d) >= min_dot)
    return np.where(use[:, None], ns, n_cad)


# ---------------------------------------------------------------- 가중 함수
def wfun(st, r, s):
    k = st["kind"]
    if k == "tukey":
        return kernel_weights(r, "tukey", st["c"])
    if k == "tls":  # 평가 정의와 같은 p2s 절단
        return (s <= st["c"]).astype(float)
    if k == "gnctls":  # Yang et al. 2020 (잔차 e = p2s)
        c, mu = st["c"], st["mu"]
        e2, c2 = s * s, c * c
        w = np.where(e2 <= mu / (mu + 1) * c2, 1.0,
                     np.where(e2 >= (mu + 1) / mu * c2, 0.0, c / np.maximum(s, 1e-12) * np.sqrt(mu * (mu + 1)) - mu))
        return np.clip(w, 0.0, 1.0)
    if k == "gm":
        cm2 = st["c"] ** 2 * st.get("mu", 1.0)
        return (cm2 / (cm2 + r * r)) ** 2
    if k == "welsch":
        cm2 = st["c"] ** 2 * st.get("mu", 1.0)
        return np.exp(-r * r / cm2)
    raise ValueError(k)


def stages_for(v, nonrigid=False):
    """variant 이름 -> 단계 목록. 각 단계: gate(p2s 상한), iters, kind, c, mu, sym. 마지막 단계에서 수렴 판정."""
    sym = v.startswith("sym_")
    base = v[4:] if sym else v
    fin = 45 if nonrigid else 150
    if base == "tukey":  # 기준 (R12/N10 과 동일 가중)
        st = ([dict(gate=0.75, iters=15, kind="tukey", c=0.3)] if nonrigid else []) + \
             [dict(gate=0.5, iters=fin, kind="tukey", c=0.3)]
    elif base == "tls":  # hard TLS @0.3, GNC 경로 0.75 -> 0.3
        gs = [0.75, 0.6, 0.5, 0.4]
        st = [dict(gate=g, iters=8 if nonrigid else 15, kind="tls", c=g) for g in gs] + \
             [dict(gate=0.3, iters=fin, kind="tls", c=0.3)]
    elif base == "tlsdirect":
        st = [dict(gate=0.3, iters=fin, kind="tls", c=0.3)]
    elif base in ("gnctls", "gnctlss"):
        mus = [0.1 * 2 ** k for k in range(11)]  # 0.1 .. 102
        st = [dict(gate=0.75, iters=2 if nonrigid else 3, kind="gnctls", c=0.3, mu=m) for m in mus]
        if base == "gnctls":  # 최종 hard TLS@0.3
            st += [dict(gate=0.3, iters=fin, kind="tls", c=0.3)]
        else:  # 최종 smooth GNC-TLS μ=10 (전이대 p2s 0.286~0.315): hard gate 의 대응 전환 limit cycle 완화
            st += [dict(gate=0.5, iters=fin, kind="gnctls", c=0.3, mu=10.0)]
    elif base.startswith("gm") or base.startswith("welsch"):
        kind = "gm" if base.startswith("gm") else "welsch"
        c = float(base.split("_")[1])
        st = [dict(gate=0.5, iters=5, kind=kind, c=c, mu=m) for m in (16.0, 8.0, 4.0, 2.0)] + \
             [dict(gate=0.5, iters=fin, kind=kind, c=c, mu=1.0)]
    else:
        raise ValueError(v)
    for s in st:
        s["sym"] = sym
    return st


def trunc_loss(p2pl, p2s):
    return np.where(p2s <= TAU, p2pl ** 2, TAU ** 2)


# ---------------------------------------------------------------- 강체 (body 별)
def rigid_fit(b, T0, stages):
    idx = dev_idx(b)
    src = P[idx]
    Np = pcd_normals(b) if any(s["sym"] for s in stages) else None
    T = T0.copy()
    hist, converged = [], False
    for si, st in enumerate(stages):
        final = si == len(stages) - 1
        small = 0
        for it in range(st["iters"]):
            X = transform(T, src)
            c = BSC[b].closest(X)
            s, q, n = c["dist"], c["q"], c["n"]
            if st["sym"]:
                n = sym_normal(n, Np @ T[:3, :3].T)
            r = ((X - q) * n).sum(1)
            m = s < st["gate"]
            w = wfun(st, r[m], s[m])
            A = np.c_[np.cross(X[m], n[m]), n[m]]
            AtA = (A * w[:, None]).T @ A
            Atb = (A * w[:, None]).T @ (-r[m])
            xi = np.linalg.solve(AtA + 1e-12 * np.eye(6), Atb)
            dT = _se3(xi)
            T = dT @ T
            disp = float(np.sqrt(np.mean(np.sum((transform(dT, X) - X) ** 2, 1))))
            hist.append(dict(stage=si, it=it, kind=st["kind"], c=st.get("c"), mu=st.get("mu"), gate=st["gate"],
                             n_w=float(w.sum()), disp_rms=disp))
            small = small + 1 if disp < CONV_DISP else 0
            if small >= (CONV_WIN if final else 2):
                converged = final
                break
    X = transform(T, src)
    c = BSC[b].closest(X)
    L = trunc_loss(c["p2pl"], c["dist"])
    return T, dict(converged=converged, iterations=len(hist), final=hist[-1], history=hist,
                   dev_loss_sum=float(L.sum()), n_dev=int(len(idx)), dev_loss=float(L.mean()),
                   dev_rmse_corr=float(np.sqrt(np.mean(c["p2pl"][c["dist"] <= TAU] ** 2))),
                   dev_ratio=float(np.mean(c["dist"] <= TAU)))


RIGID_VARIANTS = ["tukey", "tls", "tlsdirect", "gnctls", "gm_0.1", "gm_0.15", "gm_0.2", "welsch_0.1", "welsch_0.15",
                  "welsch_0.2", "sym_tukey", "sym_tls", "sym_gnctls"]


def rigid_dev_loss(body_T):
    tot, n = 0.0, 0
    per = {}
    for b in BODIES:
        idx = dev_idx(b)
        c = BSC[b].closest(transform(body_T[b], P[idx]))
        L = trunc_loss(c["p2pl"], c["dist"])
        per[BODY_NAMES[b]] = float(L.mean())
        tot += L.sum(); n += len(idx)
    return tot / n, per


def rigid_sweep():
    T12 = load_T(R12)
    L12, per12 = rigid_dev_loss(T12)
    out = dict(R12=dict(dev_loss=L12, per_body=per12))
    print(f"R12 dev_loss={L12:.6f} {per12}")
    for v in RIGID_VARIANTS:
        t0 = time.time()
        body_T, infos = {}, {}
        for b in BODIES:
            Tb, info = rigid_fit(b, T12[b], stages_for(v))
            body_T[b] = Tb
            rot, tr = pose_diff(T12[b], Tb)
            infos[BODY_NAMES[b]] = dict({k: x for k, x in info.items() if k != "history"}, d_rot_vs_R12_deg=rot,
                                        d_trans_vs_R12_mm=tr)
        tot = sum(i["dev_loss_sum"] for i in infos.values()) / sum(i["n_dev"] for i in infos.values())
        conv = all(i["converged"] for i in infos.values())
        out[v] = dict(dev_loss=tot, converged=conv, per_body=infos, time_s=time.time() - t0)
        np.savez(OUT / f"rigid_{v}.npz", **{f"T_WC_body{b}": T for b, T in body_T.items()})
        print(f"{v:14s} dev_loss={tot:.6f} (R12 {L12:.6f}) conv={conv} t={time.time() - t0:.1f}s | " +
              " ".join(f"{k}:{i['dev_loss']:.5f}/{'C' if i['converged'] else 'x'}/{i['iterations']}" for k, i in infos.items()))
        (OUT / "rigid_sweep.json").write_text(json.dumps(out, indent=1, default=float))
    ok = {v: d for v, d in out.items() if v != "R12" and d["converged"]}
    best = min(ok, key=lambda v: ok[v]["dev_loss"])
    out["selected"] = dict(variant=best, rule="min dev truncated loss among converged variants (val 미사용)")
    (OUT / "rigid_sweep.json").write_text(json.dumps(out, indent=1, default=float))
    print("selected rigid:", best)


def ms_stages():
    """다중 시작용: R12 와 같은 Tukey 거친→세밀 스케줄 후 최종 단계만 hard TLS@0.3 (= tlsdirect)."""
    st = [dict(gate=g, iters=n, kind="tukey", c=0.3) for g, n in ((3.0, 30), (1.5, 30), (0.75, 80), (0.5, 150))]
    st += [dict(gate=0.3, iters=150, kind="tls", c=0.3)]
    for s in st:
        s["sym"] = False
    return st


def rigid_multistart(final_kind="tls", levels=((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)), n_per_level=6, seed=7):
    """body 별 다중 시작 (R12 해 + T_jig + T_jig 교란, R12 와 같은 seed/수준) → 최종 TLS@0.3. dev 절단손실 최소 해 선택."""
    from piecewise_experiments import perturb
    from rigid_experiments import T_JIG
    rng = np.random.default_rng(seed)
    T12 = load_T(R12)
    body_T, infos = {}, {}
    t0 = time.time()
    for b in BODIES:
        idx = dev_idx(b)
        c = transform(T_JIG, P[idx]).mean(0)
        cands = []
        Tb, info = rigid_fit(b, T12[b], [dict(gate=0.3, iters=150, kind="tls", c=0.3, sym=False)])
        cands.append(dict(T=Tb, info=info, start="R12"))
        for rot, tr in levels:
            for k in range(1 if rot == 0 else n_per_level):
                T0 = T_JIG if rot == 0 else perturb(T_JIG, c, rot, tr, rng)
                Tb, info = rigid_fit(b, T0, ms_stages())
                cands.append(dict(T=Tb, info=info, start=f"jig+{rot}deg/{tr}mm"))
        ok = [cd for cd in cands if cd["info"]["converged"]] or cands
        best = min(ok, key=lambda cd: cd["info"]["dev_loss"])
        body_T[b] = best["T"]
        Xb = transform(best["T"], P[idx])
        disp = [float(np.sqrt(np.mean(np.sum((transform(cd["T"], P[idx]) - Xb) ** 2, 1)))) for cd in cands]
        rot, trn = pose_diff(T12[b], best["T"])
        infos[BODY_NAMES[b]] = dict({k: x for k, x in best["info"].items() if k != "history"}, best_start=best["start"],
                                    n_starts=len(cands), n_converged=int(sum(cd["info"]["converged"] for cd in cands)),
                                    dev_loss_all=[cd["info"]["dev_loss"] for cd in cands],
                                    starts=[cd["start"] for cd in cands], conv_all=[cd["info"]["converged"] for cd in cands],
                                    disp_from_best_mm=disp, n_within_0p01mm=int(sum(d < 0.01 for d in disp)),
                                    d_rot_vs_R12_deg=rot, d_trans_vs_R12_mm=trn)
        print(f"  ms {BODY_NAMES[b]}: best={best['start']} loss={best['info']['dev_loss']:.5f} "
              f"(R12-start {cands[0]['info']['dev_loss']:.5f}) conv={infos[BODY_NAMES[b]]['n_converged']}/{len(cands)}", flush=True)
    tot = sum(i["dev_loss_sum"] for i in infos.values()) / sum(i["n_dev"] for i in infos.values())
    conv = all(i["converged"] for i in infos.values())
    return body_T, dict(dev_loss=tot, converged=conv, per_body=infos, time_s=time.time() - t0)


def rigid_sweep2():
    """추가 변형: GM/Welsch 큰 스케일, 다중 시작 TLS. 기존 rigid_sweep.json 에 추가 후 재선정."""
    out = json.loads((OUT / "rigid_sweep.json").read_text())
    for v in ["gm_0.25", "gm_0.3", "welsch_0.25", "welsch_0.3"]:
        t0 = time.time()
        T12 = load_T(R12)
        body_T, infos = {}, {}
        for b in BODIES:
            Tb, info = rigid_fit(b, T12[b], stages_for(v))
            body_T[b] = Tb
            rot, tr = pose_diff(T12[b], Tb)
            infos[BODY_NAMES[b]] = dict({k: x for k, x in info.items() if k != "history"}, d_rot_vs_R12_deg=rot,
                                        d_trans_vs_R12_mm=tr)
        tot = sum(i["dev_loss_sum"] for i in infos.values()) / sum(i["n_dev"] for i in infos.values())
        conv = all(i["converged"] for i in infos.values())
        out[v] = dict(dev_loss=tot, converged=conv, per_body=infos, time_s=time.time() - t0)
        np.savez(OUT / f"rigid_{v}.npz", **{f"T_WC_body{b}": T for b, T in body_T.items()})
        print(f"{v:14s} dev_loss={tot:.6f} conv={conv} | " +
              " ".join(f"{k}:{i['dev_loss']:.5f}/{'C' if i['converged'] else 'x'}/{i['iterations']}" for k, i in infos.items()),
              flush=True)
    body_T, d = rigid_multistart()
    out["ms_tls"] = d
    np.savez(OUT / "rigid_ms_tls.npz", **{f"T_WC_body{b}": T for b, T in body_T.items()})
    print(f"ms_tls         dev_loss={d['dev_loss']:.6f} conv={d['converged']}", flush=True)
    ok = {v: x for v, x in out.items() if v not in ("R12", "selected") and x["converged"]}
    best = min(ok, key=lambda v: ok[v]["dev_loss"])
    out["selected"] = dict(variant=best, rule="min dev truncated loss among converged variants (val 미사용)")
    (OUT / "rigid_sweep.json").write_text(json.dumps(out, indent=1, default=float))
    print("selected rigid:", best, ok[best]["dev_loss"])


def record_rigid(v, exp_id):
    sw = json.loads((OUT / "rigid_sweep.json").read_text())
    Tz = np.load(OUT / f"rigid_{v}.npz")
    body_T = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
    d = sw[v]
    fit = dict(converged=bool(d["converged"]), time_s=d["time_s"], per_body=d["per_body"], dev_truncated_loss=d["dev_loss"],
               dev_truncated_loss_R12=sw["R12"]["dev_loss"],
               selection="dev-only truncated loss mean(p2pl² if p2s<=0.3 else 0.09) over rigid objective variants")
    rec, _ = record(exp_id, "F007-round4-Y4", f"Piecewise rigid (per body) evaluation-consistent objective [{v}] from R12",
                    dict(model="5 rigid bodies", init=R12 if v != "ms_tls" else "multi-start: R12 sol + T_jig + T_jig perturbations (seed 7, levels 1-3deg/mm x6)", variant=v, stages=ms_stages() if v == "ms_tls" else stages_for(v), fit_data="dev split only",
                         pcd_normals="PCA r=0.6 on dev points of body (symmetric only)",
                         sweep={k: x["dev_loss"] for k, x in sw.items() if isinstance(x, dict) and "dev_loss" in x}),
                    P, SETS, body_T, BSC, fit,
                    hypothesis="Tukey IRLS 대신 평가 정의(p2s<=0.3 절단 제곱)와 일치하는 목적함수로 dev 절단손실·RMSE/비율 개선",
                    notes=f"Y4 rigid: variant chosen by dev truncated loss ({d['dev_loss']:.6f} vs R12 {sw['R12']['dev_loss']:.6f})")
    return rec


# ---------------------------------------------------------------- 비강체 FFD3D (가중 교체)
H, LAM_B, LAM_M, LAM_0, MU = 5.0, 1.0, 100.0, 1e-6, 0.05


def fit_ffd3d_w(body, X, Np_W, stages, h=H, lam_b=LAM_B, lam_m=LAM_M, lam_0=LAM_0, mu_p2p=MU):
    """nonrigid.fit_ffd3d 복사본 + 단계별 가중(stages) + symmetric 법선 옵션. 정규화 동일.
    수렴: 마지막 단계에서 갱신 변위 RMS < 1 µm (원 함수와 같은 판정, 단 마지막 단계에서만 인정)."""
    t0 = time.time()
    ffd = FFD3D(body.V0.min(0), body.V0.max(0), h)
    L = ffd.bending_operator()
    E, nc = ffd.strain_operator()
    N = len(X)
    reg1 = lam_b * N / max(L.shape[0], 1) * (L.T @ L) + lam_0 * N / ffd.n * sp.eye(ffd.n)
    R3 = (sp.block_diag([reg1, reg1, reg1]) + lam_m * N / max(nc, 1) * (E.T @ E)).tocsc()
    hist, converged = [], False
    for si, st in enumerate(stages):
        final = si == len(stages) - 1
        for it in range(st["iters"]):
            sc = body.scene()
            q0, qd, nd = body.closest_with_origin(sc, X)
            dist = np.linalg.norm(X - qd, axis=1)
            nu = sym_normal(nd, Np_W) if st["sym"] else nd
            r = ((X - qd) * nu).sum(1)
            m = dist < st["gate"]
            w = wfun(st, r[m], dist[m])
            Bm = ffd.basis(q0[m])
            nm = nu[m]
            A = sp.hstack([Bm.multiply(nm[:, [0]]), Bm.multiply(nm[:, [1]]), Bm.multiply(nm[:, [2]])]).tocsr()
            b = ((X[m] - q0[m]) * nm).sum(1)
            Aw = A.multiply(w[:, None]).tocsr()
            lhs = (A.T @ Aw + R3)
            rhs = Aw.T @ b
            if mu_p2p > 0:
                Bw = Bm.multiply(w[:, None]).tocsr()
                BtB = mu_p2p * (Bm.T @ Bw)
                lhs = lhs + sp.block_diag([BtB, BtB, BtB])
                dX = X[m] - q0[m]
                rhs = rhs + mu_p2p * np.concatenate([Bw.T @ dX[:, a] for a in range(3)])
            u_new = spsolve(lhs.tocsc(), rhs).reshape(3, ffd.n).T
            du = u_new - ffd.u
            ffd.u = u_new
            body.V = body.V0 + ffd.displace(body.V0)
            disp = float(np.sqrt(np.mean(np.sum((Bm @ du) ** 2, 1))))
            hist.append(dict(stage=si, it=it, kind=st["kind"], c=st.get("c"), mu=st.get("mu"), gate=st["gate"],
                             n_w=float(w.sum()), disp_rms=disp))
            if disp < CONV_DISP:
                converged = final
                break
    return ffd, dict(converged=converged, iterations=len(hist), final=hist[-1], history=hist, time_s=time.time() - t0,
                     h=h, lam_b=lam_b, lam_m=lam_m, lam_0=lam_0, n_ctrl=ffd.n, mu_p2p=mu_p2p)


def nr_fit(v, rigid_src, reg=1.0):
    if rigid_src == "R12":
        body_T = load_T(R12)
    else:  # Y4 선정 강체
        sel = json.loads((OUT / "rigid_sweep.json").read_text())["selected"]["variant"]
        Tz = np.load(OUT / f"rigid_{sel}.npz")
        body_T = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
        rigid_src = f"Y4R:{sel}"
    st = stages_for(v, nonrigid=True)
    B = bodies()
    infos, shapes, conv, t_fit = {}, {}, True, 0.0
    tot, ntot, per = 0.0, 0, {}
    for b, db in B.items():
        idx = dev_idx(b)
        X = transform(body_T[b], P[idx])
        Np_W = pcd_normals(b) @ body_T[b][:3, :3].T if st[0]["sym"] else None
        _, info = fit_ffd3d_w(db, X, Np_W, st, lam_b=LAM_B * reg, lam_m=LAM_M * reg)
        conv &= info["converged"]
        t_fit += info["time_s"]
        infos[BODY_NAMES[b]] = {k: x for k, x in info.items() if k != "history"}
        infos[BODY_NAMES[b]]["disp_history"] = [hh["disp_rms"] for hh in info["history"]]
        shapes[BODY_NAMES[b]] = shape_metrics(db)
        c = db.scene().closest(X)
        L = trunc_loss(c["p2pl"], c["dist"])
        per[BODY_NAMES[b]] = float(L.mean()); tot += L.sum(); ntot += len(idx)
        print(f"  [{v}] {BODY_NAMES[b]} conv={info['converged']} it={info['iterations']} t={info['time_s']:.0f}s dev_loss={L.mean():.5f}",
              flush=True)
    name = f"nr_{v}_{rigid_src.split(':')[0]}" + ("" if reg == 1.0 else f"_reg{reg:g}")
    shape_basic = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                           for s in shapes.values()))
    res = dict(variant=v, rigid_src=rigid_src, reg=reg, lam_b=LAM_B * reg, lam_m=LAM_M * reg, dev_loss=tot / ntot, per_body_dev_loss=per, converged=bool(conv),
               shape_basic_ok=shape_basic, shapes=shapes, per_body=infos, time_s=t_fit, stages=st)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(OUT / f"{name}_state.npz", **{f"T_WC_body{b}": body_T[b] for b in BODIES},
                        **{f"V_body{b}": db.V for b, db in B.items()})
    print(f"{name}: dev_loss={tot / ntot:.6f} conv={conv} shape_basic={shape_basic} t={t_fit:.0f}s", flush=True)


def record_nr(name, exp_id):
    from evaluate import metrics
    res = json.loads((OUT / f"{name}.json").read_text())
    S = np.load(OUT / f"{name}_state.npz")
    body_T = {b: S[f"T_WC_body{b}"] for b in BODIES}
    B = bodies()
    for b, db in B.items():
        db.V = S[f"V_body{b}"]
    scenes = {b: db.scene() for b, db in B.items()}
    shapes = {BODY_NAMES[b]: shape_metrics(db) for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    n10 = json.loads((EXP_DIR / N10 / "record.json").read_text())
    fit = dict(converged=bool(res["converged"]), time_s=res["time_s"], per_body=res["per_body"],
               dev_truncated_loss=res["dev_loss"], selection="dev-only truncated loss over weighting variants (val 미사용)")
    extra = dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim,
                 shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP),
                 n10_reference=dict(product_val=n10["metrics"]["product_val"]["rmse_p2pl"]))
    v = res["variant"]
    rec, _ = record(exp_id, "F007-round4-Y4",
                    f"Rigid({res['rigid_src']}) + per-body FFD3D h={H} lam_b={res.get('lam_b', LAM_B):g} lam_m={res.get('lam_m', LAM_M):g} mu={MU} weighting [{v}]",
                    dict(model="FFD3D cubic B-spline, 3D strain sym(grad u) + curvature reg (N10 정규화와 동일)", h=H, lam_b=res.get("lam_b", LAM_B),
                         lam_m=res.get("lam_m", LAM_M), reg_factor_vs_N10=res.get("reg", 1.0), lam_0=LAM_0, mu_p2p=MU, variant=v, stages=res["stages"], rigid_init=res["rigid_src"],
                         fit_data="dev split only", pcd_normals="PCA r=0.6 on dev points of body (symmetric only)"),
                    P, SETS, body_T, scenes, fit,
                    hypothesis="N10 의 Tukey IRLS 를 평가 정의(p2s<=0.3 절단)와 일치하는 가중으로 교체하면 dev 절단손실·RMSE/비율 개선",
                    notes=f"Y4 non-rigid weighting={v}; dev truncated loss {res['dev_loss']:.6f}; shape_ok={shape_ok} conv={res['converged']}"
                          + ("" if (shape_ok and res["converged"]) else " [INVALID: shape/convergence 미충족]"),
                    shape_ok=shape_ok, extra=extra, deformed={b: db.deformed_parts() for b, db in B.items()})
    print(f"   gap prod {gap:.3f} rim {gap_rim:.3f}")
    return rec


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "rigid_sweep":
        rigid_sweep()
    elif a[0] == "rigid_sweep2":
        rigid_sweep2()
    elif a[0] == "nr_fit":
        nr_fit(a[1], a[2], float(a[3]) if len(a) > 3 else 1.0)
    elif a[0] == "record_rigid":
        record_rigid(a[1], a[2])
    elif a[0] == "record_nr":
        record_nr(a[1], a[2])
