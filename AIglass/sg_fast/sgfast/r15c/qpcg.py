"""Exact-in-theory replacements for the two dense subproblem solvers of SG's R15 SQP step, by constraint generation.

SG solves, per SQP iteration (contact_lift._model_step):
  LP  : tau = min t  s.t.  Jc x + t >= dc,  |x_k| <= cap_k,  t >= 0          (scipy linprog / HiGHS, all rows)
  LDP : min 1/2 x'Hx - g'x  s.t.  C x >= d                                      (contact_rigid.ldp_qp: Lawson-Hanson NNLS, all rows)
For COVER_REAR C has ~43k rows (jig candidates within NEAR_LIN) but only a few dozen are active at the optimum.

Both problems have a unique optimal value (LP: tau; strictly convex QP: x), so solving them on a working set of rows,
checking every row, adding the violated ones and repeating gives the same optimum as the full solve (a relaxation whose
optimum is feasible for all rows is optimal for all rows).  Results therefore agree with SG up to solver round-off
(not bit for bit).  When the QP is infeasible SG falls back to lp.x; the LP's x is not unique, so in that (rare) case
the fallback point can differ.

Usage: install() patches contact_rigid.ldp_qp and scipy.optimize.linprog (SG imports linprog inside _model_step, so the
patched module attribute is what it gets).  Small problems (rows <= SMALL) go to the original solvers unchanged.
"""
from __future__ import annotations

import numpy as np

SMALL = 600             # rows: below this the original full solve is used
ADD = 256               # rows added per round (most violated first)
TOL_QP = 1e-10          # normalized LDP rows: accepted violation
TOL_LP = 1e-9           # LP rows (mm): accepted violation
MAX_ROUNDS = 40
STATS = dict(qp_calls=0, qp_cg=0, qp_rounds=0, qp_rows=0, qp_ws=0, qp_full=0, lp_calls=0, lp_cg=0, lp_rounds=0, lp_rows=0,
             lp_ws=0, lp_full=0)
_ORIG = {}


def _nnls(M, e, maxiter):
    from scipy.optimize import nnls
    return nnls(M, e, maxiter=maxiter)


def ldp_cg(H, g, C, d):
    """== contact_rigid.ldp_qp(H, g, C, d) in exact arithmetic: min 1/2 x'Hx - g'x s.t. Cx >= d. Returns (x, feasible).
    v2: the transformed rows Ez = C L^-T are formed for the working set only; all-row checks use C x directly
    (row i violated when d_i - C_i x > TOL_QP * ||Ez_i||, with ||Ez_i|| = sqrt(C_i H^-1 C_i') computed once per call
    as ||L^-1 C_i'|| only for rows that are violated in the cheap test)."""
    STATS["qp_calls"] += 1
    m_all = len(C)
    if m_all <= SMALL:
        STATS["qp_full"] += 1
        return _ORIG["ldp_qp"](H, g, C, d)
    n = len(g)
    L = np.linalg.cholesky(H)
    xi0 = np.linalg.solve(H, g)
    Linv_T = np.linalg.inv(L).T

    def viol_rows(x):
        v = d - C @ x                                # > 0: violated (unnormalised)
        cand = np.nonzero(v > 0)[0]
        if not len(cand):
            return cand, v
        nz = np.linalg.norm(C[cand] @ Linv_T, axis=1)
        nz = np.where(nz > 0, nz, 1.0)
        vn = v[cand] / nz
        keep = vn > TOL_QP
        return cand[keep], v[cand[keep]] / nz[keep]

    bad0, vn0 = viol_rows(xi0)
    if not len(bad0):
        return xi0, True
    STATS["qp_cg"] += 1
    STATS["qp_rows"] += m_all
    ws = bad0[np.argsort(-vn0)[:ADD]]
    e = np.zeros(n + 1)
    e[-1] = 1.0
    for rnd in range(MAX_ROUNDS):
        STATS["qp_rounds"] += 1
        Ez = C[ws] @ Linv_T
        f = d[ws] - C[ws] @ xi0
        nr = np.linalg.norm(Ez, axis=1)
        nr = np.where(nr > 0, nr, 1.0)
        Ez, f = Ez / nr[:, None], f / nr
        M = np.vstack([Ez.T, f[None, :]])
        u, _ = _nnls(M, e, 50 * M.shape[1])
        res = M @ u - e
        if np.linalg.norm(res) < 1e-10 or abs(res[-1]) < 1e-12:
            return None, False                       # a subset of the rows is already infeasible -> all rows infeasible
        z = -res[:n] / res[-1]
        x = xi0 + Linv_T @ z
        bad, vn = viol_rows(x)
        if not len(bad):
            STATS["qp_ws"] += len(ws)
            return x, True
        add = bad[np.argsort(-vn)[:ADD]]
        ws = np.union1d(ws, add)
    STATS["qp_full"] += 1                             # did not settle: original solver
    return _ORIG["ldp_qp"](H, g, C, d)


class _LPRes:
    def __init__(self, x, status, fun):
        self.x, self.status, self.fun = x, status, fun


def linprog_cg(c, A_ub=None, b_ub=None, bounds=None, method="highs", **kw):
    """Cutting-plane wrapper of scipy.optimize.linprog for SG's tau-LP shape (min t, rows -[J 1][x;t] <= -dc).
    Any other call shape, or a small problem, goes to the original linprog."""
    lp = _ORIG["linprog"]
    STATS["lp_calls"] += 1
    if A_ub is None or kw or len(A_ub) <= SMALL or not (np.all(np.asarray(c)[:-1] == 0) and np.asarray(c)[-1] == 1.0):
        STATS["lp_full"] += 1
        return lp(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method=method, **kw)
    STATS["lp_cg"] += 1
    A_ub = np.asarray(A_ub)
    b_ub = np.asarray(b_ub)
    m = len(A_ub)
    STATS["lp_rows"] += m
    # start: the rows violated at x = 0 (b_ub < 0 means -dc < 0, i.e. dc > 0), most violated first
    v0 = -b_ub                                        # = dc ; violation at x=0,t=0
    ws = np.argsort(-v0)[:ADD]
    for rnd in range(MAX_ROUNDS):
        STATS["lp_rounds"] += 1
        r = lp(c, A_ub=A_ub[ws], b_ub=b_ub[ws], bounds=bounds, method=method)
        if r.status != 0:
            STATS["lp_full"] += 1
            return lp(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method=method)
        v = A_ub @ r.x - b_ub                         # > 0: row violated
        bad = np.nonzero(v > TOL_LP)[0]
        if not len(bad):
            STATS["lp_ws"] += len(ws)
            return r
        ws = np.union1d(ws, bad[np.argsort(-v[bad])[:ADD]])
    STATS["lp_full"] += 1
    return lp(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method=method)


def install(qp=True, lp=True):
    import scipy.optimize as so
    import contact_rigid as cr
    if "ldp_qp" not in _ORIG:
        _ORIG["ldp_qp"] = cr.ldp_qp                   # whatever is installed (r15fast prune or SG original)
        _ORIG["linprog"] = so.linprog
    if qp:
        cr.ldp_qp = ldp_cg
    if lp:
        so.linprog = linprog_cg
