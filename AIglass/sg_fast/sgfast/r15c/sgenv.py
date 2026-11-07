"""Bootstrap of the SG R15 code for r15c (AG-style init + SG polish).

SG modules read their configuration from environment variables at import time (common.SERIES, contact_lift.B_CR /
EXP_ID / BASE_EXP ...), so `setup()` must run before anything imports numpy-heavy SG code.  It
  * points sys.path at an SG-layout root (<root>/src, results under <root>/results),
  * applies SG's own R15-Optimized patches (contact_lift_opt F1-F4, bit-identical to R15),
  * applies the Phase 1 exact flags of prof_r15 (vendored copy vendor/r15fast.py, sha1 recorded in FLAGS_INFO),
  * runs contact_rigid._init() (the per-capture world: PCD, eval sets, jig ExactSD with this capture's warp, R12 poses).

OPENBLAS_NUM_THREADS / OMP_NUM_THREADS must be set by the launcher (before numpy is imported); setup() only checks.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
DEFAULT_ROOT = Path("/home/jet/aiglass_ws/sg_fast/work_r15c/root")
DEFAULT_CACHE = Path("/home/jet/aiglass_ws/sg_fast/work_r15c/cache")      # CAD-only caches (jig weld, CAD-vertex design allowance)
EXACT_FLAGS = ("init", "avc", "sdq", "da", "fs", "cons", "lp0", "prune", "skipfull", "lsskip")
STATE = {}


def _sha1(p):
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()


def setup(series, body, root=DEFAULT_ROOT, flags=EXACT_FLAGS, base="R12_piecewise_tukey_multistart", init_world=True,
          cache=DEFAULT_CACHE, lift_exp=None):
    """Import SG R15 for (series, body) with the given r15fast flags. Returns dict(cl, cr, clo, r15fast, t_import, t_init)."""
    if STATE.get("key") is not None:
        if STATE["key"] != (series, int(body), str(root), tuple(flags), base):
            raise RuntimeError(f"sgenv already set up for {STATE['key']}")
        return STATE
    t0 = time.time()
    os.environ["SG_SERIES"] = series
    os.environ["SG_LIFT_BODY"] = str(int(body))
    os.environ["SG_LIFT_BASE"] = base
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ["R15_FAST"] = ",".join(flags)
    os.environ["R15_CACHE"] = str(cache)
    if lift_exp:
        os.environ["SG_LIFT_EXP"] = lift_exp
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        if os.environ.get(k) is None:
            print(f"[sgenv] warning: {k} not set by the launcher", flush=True)
    src = str(Path(root) / "src")
    for p in (str(VENDOR), src):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    import contact_lift_opt as clo           # noqa: F401  (applies F1-F4; EXP_ID -> R15opt_...)
    import contact_lift as cl
    import contact_rigid as cr
    import r15fast
    r15fast.apply()
    t1 = time.time()
    if init_world:
        cr._init()
    t2 = time.time()
    STATE.update(key=(series, int(body), str(root), tuple(flags), base), cl=cl, cr=cr, clo=clo, r15fast=r15fast,
                 t_import=t1 - t0, t_init=t2 - t1, root=Path(root), series=series, body=int(body), flags=tuple(flags),
                 vendor_sha1={p.name: _sha1(p) for p in sorted(VENDOR.glob("*.py"))})
    return STATE
