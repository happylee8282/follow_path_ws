"""F007/F006: (1) 접선 구속(μ) FFD3D 수렴 확인, (2) 최선 설정 재실행 재현성 확인."""
import json
import sys

import numpy as np

from expt import EXP_DIR
from nonrigid_experiments import run
from piecewise_experiments import piecewise, piecewise_multistart

S = [(0.75, 15), (0.5, 45)]


def compare(a, b):
    ra = json.loads((EXP_DIR / a / "record.json").read_text())["metrics"]
    rb = json.loads((EXP_DIR / b / "record.json").read_text())["metrics"]
    d = {k: abs(ra[k]["rmse_p2pl"] - rb[k]["rmse_p2pl"]) for k in ("product_all", "product_val", "rim_all", "rim_val")}
    dr = {k: abs(ra[k]["ratio"] - rb[k]["ratio"]) for k in d}
    Ta, Tb = np.load(EXP_DIR / a / "transforms.npz"), np.load(EXP_DIR / b / "transforms.npz")
    dT = max(float(np.abs(Ta[k] - Tb[k]).max()) for k in Ta.files)
    print(f"REPRO {a} vs {b}: max|dRMSE|={max(d.values()):.2e} max|dratio|={max(dr.values()):.2e} max|dT|={dT:.2e}")
    return dict(d_rmse=d, d_ratio=dr, max_abs_dT=dT)


if __name__ == "__main__":
    what = set(sys.argv[1:])
    if not what or "ffd" in what:
        run("N09_ffd3d_h10_b1_m100_mu0.05", 10, 1, lam_m=100, model="3d", mu_p2p=0.05, sched=S,
            hypothesis="FFD3D 미수렴 원인(접선 미끄럼)을 μ 로 해소하면 수렴·형상 일관성 충족 여부")
        run("N10_ffd3d_h5_b1_m100_mu0.05", 5, 1, lam_m=100, model="3d", mu_p2p=0.05, sched=S,
            hypothesis="동일, 5mm 스케일")
    if not what or "repro" in what:
        f = EXP_DIR / "repro_check.json"
        out = json.loads(f.read_text()) if f.exists() else {}
        piecewise("REPRO_R11_piecewise_tukey", "tukey", 0.3, hypothesis="재현성: R11 동일 설정 재실행")
        out["R11"] = compare("R11_piecewise_tukey", "REPRO_R11_piecewise_tukey")
        if (EXP_DIR / "R12_piecewise_tukey_multistart").exists():
            piecewise_multistart("REPRO_R12_piecewise_tukey_multistart", hypothesis="재현성: R12 동일 설정(seed 7) 재실행")
            out["R12"] = compare("R12_piecewise_tukey_multistart", "REPRO_R12_piecewise_tukey_multistart")
        run("REPRO_D02_dgraph_s10", 10, 1e3, lam_m=1, model="dg", mu_p2p=0.05, sched=S, hypothesis="재현성: D02 동일 설정 재실행")
        out["D02"] = compare("D02_dgraph_s10_rig1e3_rot1_mu0.05", "REPRO_D02_dgraph_s10")
        run("REPRO_N10_ffd3d_h5", 5, 1, lam_m=100, model="3d", mu_p2p=0.05, sched=S, hypothesis="재현성: N10 동일 설정 재실행")
        out["N10"] = compare("N10_ffd3d_h5_b1_m100_mu0.05", "REPRO_N10_ffd3d_h5")
        f.write_text(json.dumps(out, indent=1, default=float))
