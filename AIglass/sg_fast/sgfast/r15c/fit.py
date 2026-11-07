"""r15c: AG-style initialisation of SG's R15 (rigid 6 + FFD2D lift) followed by SG's own SQP polish.

AG-style init (after AIglass scanreg.fit_bend: a smooth vertical displacement field fitted to the scan residuals by
regularised linear least squares, Tukey-reweighted), but in SG's own model and objective:
  * unknowns x = (omega, t, dc): body rigid increment + increment of SG's FFD2D lift coefficients (LiftBody.ffd, h = 15 mm)
  * data: SG's DEV p2pl residuals against the deformed CAD (same closest-point query, same Tukey C_T = 0.3, same dmax gate)
  * regulariser: SG's own R (bending lam_b, Tikhonov lam_0, affine penalty lam_aff), i.e. the same objective F as R15
  * constraints: SG's linearised jig non-penetration rows (LiftBody.cons, NEAR_LIN band, allowance a = max(0.1, design))
  * per outer iteration ONE correspondence query; inside it the Tukey weights are re-iterated on the linearised
    residuals (fixed correspondences) and the joint rigid+lift QP is solved without SG's 0.1 mm / 0.1 deg trust region
    (only a loose box, default 0.5 mm / 0.5 deg / 0.5 mm, to keep the linearisation meaningful).
Then SG's R15 SQP (contact_lift.solve with the Phase 1 exact flags; optional exact-in-theory constraint-generation QP/LP)
runs from that point with the final SG stage dmax = 0.5 until SG's own stop rule, or for at most k iterations, followed by
SG's cut rounds (face_check) and SG's per-start evaluation (fit_start's ev dict).
"""
from __future__ import annotations

import os
import time

import numpy as np

from . import sgenv

STAGES_NEAR = ((0.75, 3), (0.5, 12))
STAGES_FAR = ((1.5, 3), (0.75, 3), (0.5, 12))
BOX_INIT = (0.5, 0.5, 1.0)          # deg, mm, mm(lift coef) per outer init iteration
CONV_INIT = 2e-3                     # mm: stop the 0.5 stage when pose RMS move + max |dc| below this


def _cpu():
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


class Clock:
    def __init__(self):
        self.t, self.c = {}, {}

    def add(self, k, dt, dc=0.0):
        self.t[k] = self.t.get(k, 0.0) + dt
        self.c[k] = self.c.get(k, 0.0) + dc


# ----------------------------------------------------------------------------- linearisation (same algebra as contact_lift._model_step)
def data_lin(body, T, c, dmax):
    import open3d as o3d
    from nonrigid import surface_points_from_hits
    cr = sgenv.STATE["cr"]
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
    Ar = np.c_[np.cross(X[ok], nd[ok]), nd[ok]]
    Ac = -(body.basis(q0[ok]).multiply(nd[ok, 1][:, None])).tocsr()          # sparse (16 nnz per row)
    rho = np.where(dist < dmax, cr.tukey_rho(rr), cr.C_T ** 2 / 6)
    F = float((rho.sum() + 0.5 * c @ body.R @ c) / len(body.src))
    return dict(X=X, rr=rr[ok], Ar=Ar, Ac=Ac, F=F, ok=ok)


def _normal_eq(Ar, Ac, w, rr):
    """H = A'WA, b = A'W(-rr) for A = [Ar dense | Ac sparse] (same values as the dense product up to summation order)."""
    import scipy.sparse as sp
    Aw = Ar * w[:, None]
    Acw = Ac.multiply(w[:, None]).tocsr()
    n6, nc = Ar.shape[1], Ac.shape[1]
    H = np.empty((n6 + nc, n6 + nc))
    H[:n6, :n6] = Aw.T @ Ar
    Hrc = (Ac.T @ Aw).T                                  # (6, nc)
    H[:n6, n6:] = Hrc
    H[n6:, :n6] = Hrc.T
    H[n6:, n6:] = (Ac.T @ Acw).toarray()
    b = np.r_[Aw.T @ (-rr), Acw.T @ (-rr)]
    return H, b


def cons_lin(body, T, c, band=None):
    cr = sgenv.STATE["cr"]
    s, gs, Pc, Gm, a, Bc = body.cons(T, c)
    v = float(max(0.0, (-s - a).max())) if len(s) else 0.0
    near = (s + a) < (cr.NEAR_LIN if band is None else band)
    m = gs[near] @ Gm[:3, :3]
    Jr = np.c_[np.cross(m, Pc[near]), -m]
    Jc = Bc[near].multiply(m[:, 1][:, None]).toarray()
    return dict(J=np.c_[Jr, Jc], dc=-a[near] - s[near], v=v, n_near=int(near.sum()))


def qp_step(body, c, D, K, capv, irls=3, theta=None, margin=0.0, lo=None, hi=None, Hx=None, gx=None):
    """inner solve with fixed correspondences: IRLS Tukey weights on the linearised residuals + linearised jig rows.
    theta None : SG's rule  -- LP tau_min, then QP rows J x >= dc - tau_min (degenerate when tau_min > 0: x = LP vertex)
    theta float: composite step -- rows J x >= dc + margin - tau_allow with tau_allow = 0 if the box allows full
                 (margin-)feasibility, else tau_min + theta*(v0 - tau_min) (only a fraction of the achievable reduction is
                 demanded, so the QP keeps room to minimise F).
    lo/hi (optional): asymmetric bounds on x (default -capv/+capv); Hx/gx (optional): extra quadratic 0.5 x'Hx x - gx'x
    added to the model (rigid anchor penalty, in the same un-normalised units as H).
    Returns x, tau_min, feasible, pred (predicted change of F per data point; < 0 = decrease), tau_allow."""
    from scipy.optimize import linprog
    cr = sgenv.STATE["cr"]
    Ar, Ac, rr = D["Ar"], D["Ac"], D["rr"]
    nv = Ar.shape[1] + Ac.shape[1]
    lo = -capv if lo is None else lo
    hi = capv if hi is None else hi
    J, dc = K["J"], K["dc"]
    mg = 0.0 if theta is None else float(margin)
    tau, tau_allow = 0.0, 0.0
    if len(dc) and dc.max() + mg > 0:
        lp = linprog(np.r_[np.zeros(nv), 1.0], A_ub=-np.c_[J, np.ones(len(J))], b_ub=-(dc + mg),
                     bounds=[(lo[k], hi[k]) for k in range(nv)] + [(0, None)], method="highs")
        tau = float(lp.x[-1]) if lp.status == 0 else float(dc.max() + mg)
        if theta is None:
            tau_allow = tau
        else:
            v0 = float(dc.max() + mg)
            tau_allow = 0.0 if tau <= 1e-6 else tau + theta * max(0.0, v0 - tau)
    Cm = np.vstack([J, np.eye(nv), -np.eye(nv)]) if len(J) else np.vstack([np.eye(nv), -np.eye(nv)])
    dm = np.r_[dc + mg - tau_allow - 1e-7, lo, -hi] if len(J) else np.r_[lo, -hi]
    x = np.zeros(nv)
    feas, pred = True, 0.0
    for it in range(max(1, irls)):
        w = cr.tukey_w(rr + Ar @ x[:6] + Ac @ x[6:])
        H, g = _normal_eq(Ar, Ac, w, rr)
        H[6:, 6:] += body.R
        H += 1e-9 * np.trace(H) / nv * np.eye(nv)
        g[6:] -= body.R @ c
        if Hx is not None:
            H += Hx
            g += gx
        xn, feas = cr.ldp_qp(H, g, Cm, dm)
        if not feas:
            break
        dx = np.abs(xn - x).max()
        x = xn
        pred = float((-g @ x + 0.5 * x @ H @ x) / len(body.src))
        if dx < 1e-6:
            break
    if not feas:
        x = np.zeros(nv)
    return x, tau, feas, pred, tau_allow


def ag_init(body, T0, c0, stages, box=BOX_INIT, irls=3, conv=CONV_INIT, conv_pred=1e-4, clock=None, log=None,
            band=None, theta=None, margin=0.0, vfree=0.0, alphas=(1.0, 0.5, 0.25), shrink=0, shrink_f=0.3,
            stop_rel=0.0, fail_pred=0.0, band_feas=None, irls_feas=None, aa=0, aa_cap=4.0, aa_rot=50.0,
            anchor=0.0, anchor_lever=50.0, rigid_cap=None):
    """AG-style init: per outer iteration one correspondence query (data_lin) + one jig query (cons_lin) at the trial point,
    joint rigid+lift QP with fixed correspondences (IRLS) and linearised jig rows (band: rows with s + a < band),
    merit F + NU*max(0, viol - vfree) (SG's merit when vfree = 0) must decrease, else the step is cut (alphas); when all
    alphas fail the box is shrunk by shrink_f and only the QP is re-solved (same linearisation), at most `shrink` times,
    then the stage ends.  The final stage stops when the QP's predicted decrease < conv_pred*F and the accepted
    move < conv.
    Rigid anchor to the start pose T0 (ORCHESTRATOR_NOTES 16:45; the p2pl objective is flat for tangential sliding):
      anchor > 0   : penalty 0.5*anchor*|W xi|^2 per data point added to F (model and merit), xi = log(T T0^-1) (rotvec rad, mm),
                     W = (lever, lever, lever, 1, 1, 1): a rotation is priced as the displacement at `anchor_lever` mm.
      rigid_cap    : (deg, mm) cumulative box |xi| <= cap relative to T0 (0, 0 = lift-only init: rigid pose fixed at T0).
    Returns T, c, hist."""
    cr = sgenv.STATE["cr"]
    T, c = T0.copy(), c0.copy()
    capv0 = np.r_[[np.radians(box[0])] * 3, [box[1]] * 3, np.full(body.n, box[2])]
    hist = []

    from scipy.spatial.transform import Rotation as _Rot
    Tref = T0.copy()
    Trefi = np.linalg.inv(Tref)
    wz = np.r_[[aa_rot] * 3, [1.0] * 3, np.ones(body.n)]       # AA norm: rotation (rad) x lever arm (mm), mm, mm

    def zlog(T_, c_):
        Dm = T_ @ Trefi
        return np.r_[_Rot.from_matrix(Dm[:3, :3]).as_rotvec(), Dm[:3, 3], c_]

    def zexp(z):
        return cr.se3(z[:6]) @ Tref, z[6:].copy()

    aa_hist = []                                                # (z_i, g_i) of accepted iterates in the feasible valley
    n_aa_try, n_aa_acc = 0, 0

    nsrc = len(body.src)
    wanc = np.r_[[anchor_lever ** 2] * 3, [1.0] * 3]
    Hanc = np.zeros((6 + body.n, 6 + body.n))
    Hanc[np.arange(6), np.arange(6)] = anchor * nsrc * wanc
    cap_r = None if rigid_cap is None else np.r_[[np.radians(rigid_cap[0])] * 3, [rigid_cap[1]] * 3]

    def xi(T_):
        Dm = T_ @ Trefi
        return np.r_[_Rot.from_matrix(Dm[:3, :3]).as_rotvec(), Dm[:3, 3]]

    def pen(T_):
        if anchor <= 0:
            return 0.0
        z = xi(T_)
        return float(0.5 * anchor * (wanc * z * z).sum())

    def anchor_terms(T_, capv_):
        lo_, hi_, Hx_, gx_ = None, None, None, None
        z = xi(T_) if (anchor > 0 or cap_r is not None) else None
        if anchor > 0:
            Hx_ = Hanc
            gx_ = np.zeros(6 + body.n)
            gx_[:6] = -anchor * nsrc * wanc * z
        if cap_r is not None:
            lo_, hi_ = -capv_.copy(), capv_.copy()
            lo_[:6] = np.maximum(lo_[:6], -cap_r - z)
            hi_[:6] = np.minimum(hi_[:6], cap_r - z)
            bad = lo_[:6] > hi_[:6]
            lo_[:6][bad] = hi_[:6][bad] = 0.0
            hi_[:6] = np.maximum(hi_[:6], lo_[:6] + 1e-9)
        return lo_, hi_, Hx_, gx_

    def merit(D_, K_, T_=None):
        return D_["F"] + (pen(T_) if T_ is not None else 0.0) + cr.NU * max(0.0, K_["v"] - vfree)

    def lin(T_, c_, dmax):
        t0, c0_ = time.time(), _cpu()
        D = data_lin(body, T_, c_, dmax)
        t1, c1_ = time.time(), _cpu()
        K = cons_lin(body, T_, c_, band)
        if band_feas is not None and K["v"] <= max(vfree, cr.FEAS) and band_feas < (cr.NEAR_LIN if band is None else band):
            near = K["dc"] > -band_feas                  # rows with s + a < band_feas  (dc = -a - s)
            K = dict(J=K["J"][near], dc=K["dc"][near], v=K["v"], n_near=int(near.sum()))
        t2, c2_ = time.time(), _cpu()
        if clock is not None:
            clock.add("init_data", t1 - t0, c1_ - c0_)
            clock.add("init_cons", t2 - t1, c2_ - c1_)
        return D, K, merit(D, K, T_)

    for si, (dmax, nit) in enumerate(stages):
        last = si == len(stages) - 1
        D, K, phi = lin(T, c, dmax)
        for it in range(nit):
            ti = time.time()
            Xs = body.tf(T, body.src[::10])
            acc, alpha, nsh, capv = False, 1.0, 0, capv0
            while True:
                t2, c2_ = time.time(), _cpu()
                feas_now = K["v"] <= max(vfree, cr.FEAS)
                lo_, hi_, Hx_, gx_ = anchor_terms(T, capv)
                x, tau, feas, pred, tau_allow = qp_step(body, c, D, K, capv, irls=(irls_feas or irls) if feas_now else irls,
                                                        theta=theta, margin=margin, lo=lo_, hi=hi_, Hx=Hx_, gx=gx_)
                if clock is not None:
                    clock.add("init_qp", time.time() - t2, _cpu() - c2_)
                near_stat = False
                use_aa = aa > 0 and last and feas_now and nsh == 0
                if use_aa:
                    Tp = cr.se3(x[:6]) @ T
                    zk, gk = zlog(T, c), zlog(Tp, c + x[6:])
                    aa_hist.append((zk, gk))
                    del aa_hist[:-(aa + 1)]
                    if len(aa_hist) >= 2:
                        Zs = np.array([h[0] for h in aa_hist])
                        Gs = np.array([h[1] for h in aa_hist])
                        Fs = (Gs - Zs) * wz
                        dF_ = np.diff(Fs, axis=0).T
                        gam = np.linalg.lstsq(dF_, Fs[-1], rcond=1e-10)[0]
                        z_aa = gk - np.diff(Gs, axis=0).T @ gam
                        st_aa, st_k = np.linalg.norm((z_aa - zk) * wz), np.linalg.norm((gk - zk) * wz)
                        if st_aa > aa_cap * st_k:
                            z_aa = zk + (z_aa - zk) * (aa_cap * st_k / st_aa)
                        n_aa_try += 1
                        Ta, ca = zexp(z_aa)
                        Da, Ka, phia = lin(Ta, ca, dmax)
                        if phia < phi - 1e-12:
                            n_aa_acc += 1
                            acc, alpha, Tn, cn, Dn, Kn, phin = True, -1.0, Ta, ca, Da, Ka, phia
                            x = np.r_[zlog(Ta, ca)[:6] - zk[:6], ca - c]            # for logging only (approx. increment)
                        else:
                            aa_hist.clear()
                for alpha in (() if acc else alphas):
                    Tn = cr.se3(alpha * x[:6]) @ T
                    cn = c + alpha * x[6:]
                    Dn, Kn, phin = lin(Tn, cn, dmax)
                    if phin < phi - 1e-12:
                        acc = True
                        break
                    if last and -pred < fail_pred * D["F"] and K["v"] <= max(vfree, cr.FEAS):
                        near_stat = True                 # model predicts < fail_pred relative decrease: leave it to SG's polish
                        break
                if acc or near_stat or nsh >= shrink:
                    break
                nsh += 1
                capv = capv * shrink_f
            mv = float(np.sqrt(np.mean(np.sum((body.tf(Tn, body.src[::10]) - Xs) ** 2, 1)))) + float(np.abs(body.Bv @ (cn - c)).max())
            hist.append(dict(dmax=dmax, it=it, F=D["F"], viol=K["v"], n_near=K["n_near"], tau=tau, tau_allow=tau_allow, qp_feasible=bool(feas),
                             pred=pred, alpha=alpha if acc else 0.0, shrinks=nsh, F_new=Dn["F"], viol_new=Kn["v"], move=mv if acc else 0.0,
                             max_dc=float(np.abs(x[6:]).max()), n_ok=int(D["ok"].sum()), t=time.time() - ti, aa_try=n_aa_try, aa_acc=n_aa_acc,
                             xi_rot_deg=float(np.degrees(np.linalg.norm(xi(Tn)[:3]))), xi_t_mm=float(np.linalg.norm(xi(Tn)[3:])),
                             pen=pen(Tn)))
            if log:
                log(f"    init d{dmax} it{it}: F {D['F']:.7f} -> {Dn['F']:.7f} viol {K['v']:.4f}->{Kn['v']:.4f} near {K['n_near']} "
                    f"tau {tau:.4f}/{tau_allow:.4f} pred {pred:.2e} alpha {alpha if acc else 0} sh {nsh} move {mv:.4f} "
                    f"max|dc| {np.abs(x[6:]).max():.3f} {time.time() - ti:.1f}s")
            if not acc:
                break
            dF = D["F"] - Dn["F"]
            was_feas = K["v"] <= max(vfree, cr.FEAS)
            T, c, D, K, phi = Tn, cn, Dn, Kn, phin
            if last and K["v"] <= max(vfree, cr.FEAS) and ((-pred < conv_pred * D["F"] and mv < conv) or (was_feas and dF < stop_rel * D["F"])):
                break
    return T, c, hist


# ----------------------------------------------------------------------------- polish + SG per-start evaluation (fit_start's tail)
FC_SKIPPED = dict(max_depth=None, max_excess=None, n_over_tol=None, hot_capped=None)


def finalize(body, tag, T, c, hist, n_lp, reason, rounds, t_start, extra=None, clock=None, face=True):
    """the evaluation block of contact_lift.fit_start (same fields, same code).  face=False (lazy face check): the face scan
    is skipped, face fields are None and 'feasible' holds the vertex-only test (the parent face-checks the leading starts)."""
    cr = sgenv.STATE["cr"]
    cl = sgenv.STATE["cl"]
    t0, c0_ = time.time(), _cpu()
    fc = body.face_check(T, c) if face else FC_SKIPPED
    t1, c1_ = time.time(), _cpu()
    V = body.deformed(c)
    sv, _, _ = cr._W["SW"].query(body.tf(body.G(T), V))
    ex_v = -sv - body.a_v
    t2, c2_ = time.time(), _cpu()
    dm = body.data_metrics(T, c)
    from nonrigid import DeformableBody, shape_metrics
    db = DeformableBody(body.parts)
    db.V = V
    shp = shape_metrics(db)
    t3, c3_ = time.time(), _cpu()
    if clock is not None:
        clock.add("final_face_check", t1 - t0, c1_ - c0_)
        clock.add("final_vertex_sd", t2 - t1, c2_ - c1_)
        clock.add("final_metrics", t3 - t2, c3_ - c2_)
    ev = dict(start=tag, stop_reason=reason, converged=bool(reason in ("small_steps", "stationary")), iterations=len(hist), n_lp=n_lp,
              cut_rounds=rounds, face_constraints_added=body.n_face_added,
              max_depth=float(max(0.0, -sv.min())), max_excess=float(max(0.0, ex_v.max())), n_over_tol=int((-sv - cr.TOL > cr.REPORT_EXCESS).sum()),
              face_max_depth=fc["max_depth"], face_max_excess=fc["max_excess"], face_n_over_tol=fc["n_over_tol"], face_hot_capped=fc.get("hot_capped"),
              feasible=bool(ex_v.max() <= cr.FEAS and (not face or fc["max_excess"] <= cr.FEAS_FACE)), face_checked=bool(face),
              lift_max=float((body.Bv @ c).max()),
              lift_min=float((body.Bv @ c).min()), lift_affine_moments=(body.Q @ c).round(5).tolist(), rot_vs_R12_deg=cr.rot_deg(body.T12, T),
              shape=shp, lift_profile=cl.lift_profile(body, c), time_s=time.time() - t_start, **dm)
    if extra:
        ev.update(extra)
    return ev


def cut_rounds(body, T, c, n_iter, dmax=0.5, clock=None):
    """SG's cut loop of fit_start (face_check -> add the worst samples -> re-solve the last stage), from (T, c).
    Returns T, c, hist_added, n_lp_added, reason (None if no re-solve), rounds."""
    cr = sgenv.STATE["cr"]
    cl = sgenv.STATE["cl"]
    sched = ((dmax, n_iter),)
    hist, n_lp, reason, rounds = [], 0, None, 0
    for rounds in range(1, cr.CUT_ROUNDS + 1):
        ta, ca = time.time(), _cpu()
        fc = body.face_check(T, c)
        tb, cb = time.time(), _cpu()
        if clock is not None:
            clock.add("cut_face_check", tb - ta, cb - ca)
        if fc["max_excess"] <= cr.FEAS_FACE or not len(fc["worst0"]):
            break
        body.add_samples(fc["worst0"][:cr.CUT_ADD], fc["worst_a"][:cr.CUT_ADD])
        T, c, h2, n2, reason = cl.solve(body, T, c, sched)
        tc, cc = time.time(), _cpu()
        if clock is not None:
            clock.add("cut_solve", tc - tb, cc - cb)
        hist += h2
        n_lp += n2
    return T, c, hist, n_lp, reason, rounds


def polish(body, T, c, n_iter, dmax=0.5, clock=None, cut=True):
    """SG's solve + cut rounds (fit_start body) from (T, c) with the single stage (dmax, n_iter)."""
    cr = sgenv.STATE["cr"]
    cl = sgenv.STATE["cl"]
    sched = ((dmax, n_iter),)
    t0, c0_ = time.time(), _cpu()
    T, c, hist, n_lp, reason = cl.solve(body, T, c, sched)
    t1, c1_ = time.time(), _cpu()
    if clock is not None:
        clock.add("polish_solve", t1 - t0, c1_ - c0_)
    n_solve0 = len(hist)
    rounds = 0
    if cut:
        T, c, h2, n2, r2, rounds = cut_rounds(body, T, c, n_iter, dmax, clock)
        hist += h2
        n_lp += n2
        reason = r2 or reason
    return T, c, hist, n_lp, reason, rounds, n_solve0


def fit_from(tag, mode="init+polish", n_polish=80, stages=None, box=BOX_INIT, irls=3, log=print, body=None, init_opts=None, cut=True):
    """One start of body sgenv.STATE['body'].
    mode: 'sg'          SG's own start (contact_lift.solve with the SG schedule) - reference behaviour with the same flags
          'init'        AG-style init only (then SG's evaluation; no SG iterations)
          'init+polish' AG-style init, then SG's solve with (0.5, n_polish) + cut rounds
    Returns tag, T, c, ev (ev = SG fit_start fields + r15c fields)."""
    cr = sgenv.STATE["cr"]
    cl = sgenv.STATE["cl"]
    t_start, c_start = time.time(), _cpu()
    clock = Clock()
    if body is None:
        body = cl.LiftBody()
    tb = time.time()
    clock.add("liftbody", tb - t_start, _cpu() - c_start)
    starts = cr.starts_for(body)
    T0, sched = starts[tag]
    c0 = np.zeros(body.n)
    init_hist = []
    if mode == "sg":
        ta, ca = time.time(), _cpu()
        T, c, hist, n_lp, reason = cl.solve(body, T0, c0, sched)
        clock.add("polish_solve", time.time() - ta, _cpu() - ca)
        n_solve0 = len(hist)
        rounds = 0
        for rounds in range(1, cr.CUT_ROUNDS + 1):
            fc = body.face_check(T, c)
            if fc["max_excess"] <= cr.FEAS_FACE or not len(fc["worst0"]):
                break
            body.add_samples(fc["worst0"][:cr.CUT_ADD], fc["worst_a"][:cr.CUT_ADD])
            T, c, h2, n2, reason = cl.solve(body, T, c, ((sched[-1][0], sched[-1][1]),))
            hist += h2
            n_lp += n2
    else:
        if stages is None:
            stages = STAGES_FAR if tag == "design" else STAGES_NEAR
        ta, ca = time.time(), _cpu()
        T, c, init_hist = ag_init(body, T0, c0, stages, box=box, irls=irls, clock=clock, log=log, **(init_opts or {}))
        clock.add("init_total", time.time() - ta, _cpu() - ca)
        if mode == "init":
            hist, n_lp, reason, rounds, n_solve0 = [], 0, "init_only", 0, 0
        else:
            T, c, hist, n_lp, reason, rounds, n_solve0 = polish(body, T, c, n_polish, clock=clock, cut=cut)
    tf, cf = time.time(), _cpu()
    extra = dict(r15c_mode=mode, r15c_n_polish=n_polish if mode == "init+polish" else None, r15c_init_iters=len(init_hist),
                 r15c_init_opts={k: (list(v) if isinstance(v, tuple) else v) for k, v in (init_opts or {}).items()},
                 r15c_init_hist=init_hist, r15c_polish_iters_first_solve=n_solve0,
                 r15c_polish_hist=[{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in h.items()} for h in hist])
    ev = finalize(body, tag, T, c, hist, n_lp, reason, rounds, t_start, extra=extra, clock=clock, face=cut or mode == "sg")
    clock.add("finalize", time.time() - tf, _cpu() - cf)
    ev["r15c_time"] = {k: round(v, 3) for k, v in clock.t.items()}
    ev["r15c_cpu"] = {k: round(v, 3) for k, v in clock.c.items()}
    ev["r15c_cpu_total"] = _cpu() - c_start
    if log:
        log(f"  [{os.environ.get('SG_SERIES')}] {body.nm} {tag} {mode}: L2 {ev['trunc_l2']:.6f} Tukey {ev['tukey']:.6f} ratio {ev['ratio']:.4f} | "
            f"vtx {ev['max_depth']:.3f} face {ev['face_max_depth'] if ev['face_max_depth'] is None else round(ev['face_max_depth'], 3)} feas {ev['feasible']} | lift {ev['lift_min']:+.3f}~{ev['lift_max']:+.3f} | "
            f"rot {ev['rot_vs_R12_deg']:.3f} | {reason} init {len(init_hist)} sg_it {len(hist)} | {ev['time_s']:.1f}s cpu {ev['r15c_cpu_total']:.1f}s "
            f"{ev['r15c_time']}")
    return tag, T, c, ev
