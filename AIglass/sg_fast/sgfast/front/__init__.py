"""sgfast.front: production front end of the smartglass (SG) chain.

PCD -> SG-layout outputs in one warm process with a fork pool (OPENBLAS_NUM_THREADS=2):
  results/f002_<series>/{eval_sets.npz, f002_report.json, jig_warp.npz}
  results/experiments_<series>/R12_piecewise_tukey_multistart/{transforms.npz, record.json}
and sgfast.front.paths (path_from_registration core for paths 1/4/5, in-process).

API:
  preload(workers=10)                      warm session (imports, CAD, scenes/BVHs, pool, CAD-only caches)
  run_front(pcd, series, out_root, opts)   -> dict(timings, outputs, info); opts = Options or dict
  python -m sgfast.front --pcd P --series S --out ROOT --init ag --jig-icp det --r12 lite
"""
from . import sgenv

sgenv.setup()

from .core import Options, Session, preload, run_front  # noqa: E402,F401
from .sgenv import make_sg_root, series_config  # noqa: E402,F401
