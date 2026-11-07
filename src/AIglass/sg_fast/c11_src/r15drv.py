"""R15 profiling driver (prof_r15 copy only).

  SG_SERIES=t191648 SG_LIFT_BODY=<b> SG_LIFT_BASE=R12_piecewise_tukey_multistart R15_OUT=<dir> python r15drv.py smoke <tag>
      = `contact_lift_opt.py smoke <tag>` (same code path: cr._init(); cl.fit_start(tag)) + instrumentation + saves T, c, ev, hist
  ... python r15drv.py run      = `contact_lift_opt.py run` + instrumentation (each worker dumps its events/T/c to R15_OUT)
  R15_INSTR=0 disables the instrumentation (plain timing); R15_ORIG=1 uses contact_lift.py without the F1-F4 memo patches.
"""
from __future__ import annotations

import json
import os
import sys
import time

T_IMPORT0 = time.time()
if os.environ.get("R15_ORIG", "0") != "1":
    import contact_lift_opt  # noqa: F401  (applies F1-F4, renames EXP_ID to R15opt_...)
import contact_lift as cl  # noqa: E402
import contact_rigid as cr  # noqa: E402
import r15fast  # noqa: E402
import r15_instr  # noqa: E402

r15fast.apply()          # no-op unless R15_FAST is set; must precede the instrumentation wrappers
r15_instr.install()
T_IMPORT1 = time.time()

if __name__ == "__main__":
    out = os.environ.get("R15_OUT", ".")
    os.makedirs(out, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    print(f"[r15drv] {cl.EXP_ID} mode={mode} body={cl.B_CR} pid={os.getpid()} import {T_IMPORT1 - T_IMPORT0:.1f}s", flush=True)
    t0 = time.time()
    if mode == "run":
        cl.run()
    elif mode == "smoke":
        cr._init()
        tag = sys.argv[2] if len(sys.argv) > 2 else "R12"
        _, _, _, ev = cl.fit_start(tag)
        print(json.dumps({k: v for k, v in ev.items() if k not in ("shape",)}, ensure_ascii=False, default=float)[:2500])
    t1 = time.time()
    r15_instr.dump("main", extra=dict(mode=mode, pid=os.getpid(), t_import0=T_IMPORT0, t_import1=T_IMPORT1, t_main0=t0, t_main1=t1))
    print(f"[r15drv] done main {t1 - t0:.1f}s (+import {T_IMPORT1 - T_IMPORT0:.1f}s)", flush=True)
