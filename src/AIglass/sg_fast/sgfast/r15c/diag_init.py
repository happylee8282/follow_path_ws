"""Diagnostics of the AG-style init convergence (step components, box hits, Hessian conditioning)."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="t191648")
    ap.add_argument("--body", type=int, default=2)
    ap.add_argument("--tag", default="R12")
    ap.add_argument("--box", default="0.5,0.5,0.5")
    ap.add_argument("--iters", default="0.75:2,0.5:12")
    ap.add_argument("--irls", type=int, default=3)
    ap.add_argument("--qpcg", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from . import sgenv
    st = sgenv.setup(a.series, a.body)
    if a.qpcg:
        from . import qpcg
        qpcg.install()
    from . import fit
    cr, cl = st["cr"], st["cl"]
    body = cl.LiftBody()
    T0, _ = cr.starts_for(body)[a.tag]
    c = np.zeros(body.n)
    T = T0.copy()
    box = tuple(float(v) for v in a.box.split(","))
    capv = np.r_[[np.radians(box[0])] * 3, [box[1]] * 3, np.full(body.n, box[2])]
    stages = tuple((float(p.split(":")[0]), int(p.split(":")[1])) for p in a.iters.split(","))
    # vertex weight of each coefficient (how much each node moves real vertices)
    wv = np.asarray(abs(body.Bv).sum(0)).ravel()
    out = []
    print(f"body {body.nm} n_coef {body.n} (nx {body.ffd.nx} nz {body.ffd.nz}) N_dev {len(body.src)} vertex-weight per coef min {wv.min():.1f} "
          f"median {np.median(wv):.1f}", flush=True)
    for dmax, nit in stages:
        for it in range(nit):
            t0 = time.time()
            D = fit.data_lin(body, T, c, dmax)
            K = fit.cons_lin(body, T, c)
            x, tau, feas = fit.qp_step(body, c, D, K, capv, irls=a.irls)
            dt = time.time() - t0
            A = D["A"]
            w = cr.tukey_w(D["rr"])
            H = (A * w[:, None]).T @ A
            H[6:, 6:] += body.R
            ev = np.linalg.eigvalsh(H)
            dc = x[6:]
            Tn = cr.se3(x[:6]) @ T
            Xs = body.tf(T, body.src[::10])
            mv = float(np.sqrt(np.mean(np.sum((body.tf(Tn, body.src[::10]) - Xs) ** 2, 1))))
            dv = body.Bv @ dc
            at_box = int((np.abs(dc) >= box[2] - 1e-9).sum())
            k = int(np.argmax(np.abs(dc)))
            rec = dict(dmax=dmax, it=it, F=D["F"], viol=K["v"], n_near=K["n_near"], tau=tau, feas=bool(feas), rot_deg=float(np.degrees(np.linalg.norm(x[:3]))),
                       trans_mm=float(np.linalg.norm(x[3:6])), pose_rms=mv, max_dc=float(np.abs(dc).max()), argmax_dc=k, wv_argmax=float(wv[k]),
                       n_dc_at_box=at_box, max_vertex_dlift=float(np.abs(dv).max()), eig_min=float(ev[0]), eig_max=float(ev[-1]), dt=dt,
                       lift_rng=(float((body.Bv @ (c + dc)).min()), float((body.Bv @ (c + dc)).max())))
            out.append(rec)
            print({kk: (round(vv, 6) if isinstance(vv, float) else vv) for kk, vv in rec.items()}, flush=True)
            T, c = Tn, c + dc
    dm = body.data_metrics(T, c)
    print("final data metrics", dm, "viol", body.viol(T, c), flush=True)
    if a.out:
        json.dump(dict(hist=out, dm=dm), open(a.out, "w"), indent=1, default=float)
        np.savez(a.out.replace(".json", ".npz"), T=T, c=c)


if __name__ == "__main__":
    main()
