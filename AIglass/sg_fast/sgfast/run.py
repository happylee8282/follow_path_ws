"""python -m sgfast.run --pcd P --series S --combo C --out ROOT [--warm] [--front-from ROOT0] [--r15-recipe R] [--r15-flags F]
                      [--exp E] [--workers N] [--json F]
Runs the whole chain for one capture with one combination of stage options (sgfast.pipeline.COMBOS: C1 C1t C2 C3 C3n C6 C8).
--pcd defaults to SG's data/PCD file of the series. Outputs in SG layout under ROOT (see sgfast.pipeline)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    from sgfast.pipeline import COMBOS, default_pcd, run
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcd")
    ap.add_argument("--series", required=True)
    ap.add_argument("--combo", required=True, choices=sorted(COMBOS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--warm", action="store_true", help="front runs twice in one process; the summary holds both runs")
    ap.add_argument("--front-from", help="skip the front: link f002 + R12 from this SG root")
    ap.add_argument("--r15-recipe", help="r15c recipe for the 'fast' R15 (default pipeline.FAST_RECIPE)")
    ap.add_argument("--r15-flags", default=None, help="r15a flags for the 'exact' R15 (default per combo: qpcg,lpcg[,ctie]; "
                                                      "add gjig,gdata on the Jetson)")
    ap.add_argument("--exp")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--abandon", action="store_true", help="exact R15: stop starts that can no longer be selected")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    pcd = a.pcd or str(default_pcd(a.series))
    run(pcd, a.series, a.combo, a.out, warm=a.warm, front_from=a.front_from, r15_recipe=a.r15_recipe, r15_flags=a.r15_flags,
        exp=a.exp, workers=a.workers, json_out=a.json, abandon=a.abandon)


if __name__ == "__main__":
    main()
