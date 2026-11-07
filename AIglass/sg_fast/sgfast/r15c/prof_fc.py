"""Profile SG's face_check (r15fast face_scan_fast) and the final vertex SD at a stored (T, c)."""
from __future__ import annotations

import argparse
import cProfile
import pstats
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="t191648")
    ap.add_argument("--body", type=int, default=2)
    ap.add_argument("--res", required=True, help="npz with T, c")
    ap.add_argument("--flags", default="exact")
    ap.add_argument("--prof", default=None)
    a = ap.parse_args()
    from . import sgenv
    flags = sgenv.EXACT_FLAGS if a.flags == "exact" else tuple(x for x in a.flags.split(",") if x)
    st = sgenv.setup(a.series, a.body, flags=flags)
    cr, cl = st["cr"], st["cl"]
    body = cl.LiftBody()
    z = np.load(a.res)
    T, c = z["T"], z["c"]
    V = body.deformed(c)
    G = body.G(T)
    t0 = time.time()
    pr = cProfile.Profile()
    pr.enable()
    fc = cr.face_scan(V, body.Tri, body.emax, G)
    pr.disable()
    t1 = time.time()
    sv, _, _ = cr._W["SW"].query(body.tf(G, V))
    t2 = time.time()
    print(f"face_scan {t1 - t0:.2f}s  vertex SD {t2 - t1:.2f}s  max_depth {fc['max_depth']:.5f} max_excess {fc['max_excess']:.6f} "
          f"n_samples {fc['n_samples']} n_hot {fc.get('n_hot')} n_over_tol {fc['n_over_tol']}", flush=True)
    print(dict(st["r15fast"].STATS))
    ps = pstats.Stats(pr)
    ps.sort_stats("cumulative").print_stats(25)
    if a.prof:
        pr.dump_stats(a.prof)


if __name__ == "__main__":
    main()
