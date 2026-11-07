"""Re-judge an existing sgfast.eval result JSON with another noise file / floors (no recomputation, ~1 s).

python -m sgfast.eval.reverdict RESULT.json [--noise FILE | --no-noise] [--path-floor-mm X] [--path-floor-deg Y] [--json OUT] [--md OUT]
Prints the overall verdict and the failing items; --json writes the result with the new verdict."""
import argparse
import json
import sys
from pathlib import Path

from .noise import load_noise
from .verdict import markdown, verdict


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sgfast.eval.reverdict", description=__doc__)
    ap.add_argument("result")
    ap.add_argument("--noise")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--path-floor-mm", type=float, default=0.0)
    ap.add_argument("--path-floor-deg", type=float, default=0.0)
    ap.add_argument("--json")
    ap.add_argument("--md")
    a = ap.parse_args(argv)
    res = json.loads(Path(a.result).read_text())
    nz = None if a.no_noise else load_noise(res["series"], a.noise)
    v = verdict(res, nz, a.path_floor_mm, a.path_floor_deg)
    res["verdict"] = v
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    if a.md:
        Path(a.md).write_text(markdown(res, v))
    w = v.get("worst_path_ratio") or {}
    print(f"[reverdict] {Path(a.result).name}: {v['overall']} {v['sections']} noise={v['noise_file']} "
          f"worst={w.get('path')}/{w.get('label')}/{w.get('metric')} ratio={w.get('ratio', float('nan')):.3f} n_fail={len(v['failed'])}")
    for i in v["failed"][:8]:
        print("   FAIL", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in i.items()})
    return {"PASS": 0, "PASS*": 0, "FAIL": 1, "INCOMPLETE": 3}.get(v["overall"], 2)


if __name__ == "__main__":
    sys.exit(main())
