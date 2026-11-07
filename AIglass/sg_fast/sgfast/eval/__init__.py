"""sgfast.eval — evaluation harness: judge a candidate SG-layout result against the SG reference (ACCURACY CRITERION).

CLI:  python -m sgfast.eval --series S --ref ROOT --cand ROOT [--exps E1,E2,E3] [--ref-exps ...] [--paths-ref DIR]
                            [--paths-cand DIR] [--noise FILE] --json OUT [--md OUT]
API:  from sgfast.eval import run_eval      # evaluate(ref_run, cand_run) -> result dict, verdict(result, noise) -> dict
See README.md in this folder for the result-root conventions.

Use it in its own process: it imports SG's unchanged modules (common, scene, evaluate, ...) from its private copy
sgroot/src and refuses to run if another SG copy is already imported in the process.
"""
import os as _os
import sys as _sys

if "numpy" not in _sys.modules:                      # rule: BLAS/OMP = 2 unless measuring threading
    _os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    _os.environ.setdefault("OMP_NUM_THREADS", "2")
_os.environ.setdefault("MPLBACKEND", "Agg")
_sys.dont_write_bytecode = True


def run_eval(series, ref, cand, exps=None, ref_exps=None, paths_ref=None, paths_cand=None, noise=None, **opts):
    """Convenience API: returns (result, verdict). noise: path of a noise JSON or None (default phase2/noise_<series>.json, else the transferred t191648 one)."""
    from .core import evaluate
    from .runs import make_run
    from .verdict import verdict
    r = make_run(ref, series, ref_exps, paths_ref, label="ref", f002=opts.pop("ref_f002", None))
    c = make_run(cand, series, exps, paths_cand, label="cand", f002=opts.pop("cand_f002", None))
    res = evaluate(r, c, opts)
    from .noise import load_noise
    nz = load_noise(series, noise)
    return res, verdict(res, nz, opts.get("path_floor_mm", 0.0), opts.get("path_floor_deg", 0.0))
