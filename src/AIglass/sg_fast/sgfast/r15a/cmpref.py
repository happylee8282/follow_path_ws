"""compare r15a start results with the ref_base best-start outputs (T_WC_body<b>, lift coef) of one series.
usage: python -m sgfast.r15a.cmpref <run_dir with b<k>/start_<tag>.npz> <series> [ref_root]"""
import json, sys
from pathlib import Path
import numpy as np
run, series = Path(sys.argv[1]), sys.argv[2]
ref = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/home/jet/aiglass_ws/sg_fast/ref_base/results")
for b in (1, 2, 3):
    exp = "R15opt_lift_CR_h15_lb1" + ("" if b == 1 else f"_b{b}")
    rj = ref / f"experiments_{series}" / exp / "record.json"
    if not rj.exists():
        continue
    rec = json.loads(rj.read_text())
    best = rec["fit"]["best_start"]
    T = np.load(ref / f"experiments_{series}" / exp / "transforms.npz")[f"T_WC_body{b}"]
    c = np.load(ref / f"experiments_{series}" / f"{exp}_lift_coef.npz")["c"]
    for f in sorted((run / f"b{b}").glob("start_*.npz")):
        tag = f.stem[6:]
        z = np.load(f)
        j = json.loads(f.with_suffix(".json").read_text())
        r = rec["fit"]["runs"].get(tag, {})
        line = f"b{b} {tag:10s} L2 {j['ev']['trunc_l2']:.6f} (ref {r.get('trunc_l2', float('nan')):.6f}) it {j['ev']['iterations']} (ref {r.get('iterations')})"
        if tag == best:
            line += f" | ref best: T bit-eq {np.array_equal(z['T'], T)} c bit-eq {np.array_equal(z['c'], c)} dT {np.abs(z['T'] - T).max():.2e} dc {np.abs(z['c'] - c).max():.2e}"
        print(line)
