"""Write AG registrations of a capture as SG-layout experiments (results/experiments_<series>/<EXP>/) so SG's own path step and
sgfast.eval can consume them.

Variants (G_b = design -> actual in W, T_b = camera -> W pose used by SG metrics):
  AGx_*  G_b = G_exact = C^T M_k C (AG's own relative pose, AG scale kept); T_b = G_b^-1 T_jig_ref  (on SG's reference front)
  AGw_*  G_b = T_jig_AGrigid T_WC_cam^-1 (AG jig and body both rigidized, 1028_1 plate fix: "AG in SG's rigid world"); T_b = G_b^-1 T_jig_ref
  AGc_*  T_b = T_WC_cam (AG's camera-frame body pose, rigid Kabsch fit of the similarity over the body's scan points) = the R12
         replacement of sgfast.ag.body_poses; G_b = T_jig_ref T_b^-1
  AGs_rigid  T_b = A_b (exact AG similarity camera -> W, scale s) -- metrics only, no paths (G would not be rigid)
  *_rigid = no deformation, *_bend = AG bend field (production fit_bend options) as deformed vertices of bodies 1-3.
usage: python -m sgfast.ag.sglayout <series> [--root ROOT] [--no-paths]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .core import AGSession, SG_NAMES, live_code_check

SG_SSD = Path("/home/jet/aiglass_ws/smartglass")
REF = Path("/home/jet/aiglass_ws/sg_fast/ref_base/results")
ROOT = Path("/home/jet/aiglass_ws/sg_fast/work_ag/sgroot")
PY = "/home/jet/aiglass_ws/sg_fast/venv/bin/python"
SERIES_PCD = {"t191648": "zivid_20261030_191648.pcd", "s1101_170235": "zivid_20261101_170235.pcd", "s1101_154957": "zivid_20261101_154957.pcd"}
CAD_REL, CAD_SHA = "data/CAD/BONDING_FIXING_JIG_1028_1.step", "437b5009f9d65f715c12ce1553a7173a46ac89589185a340a409874e8d18906f"
BODY_PARTS = {1: ("AG_COVER_REAR:1",), 2: ("AG_TEMPLE_LOWER_LEFT:1",), 3: ("AG_TEMPLE_LOWER_RIGHT:1",)}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_sg_parts(cache):
    meta = json.loads((cache / "cad_parts.json").read_text())
    d = np.load(cache / "cad_parts.npz")
    return [dict(name=m["name"], group=m["group"], vertices=d[f"v{m['idx']}"], triangles=d[f"t{m['idx']}"]) for m in meta["parts"]]


def prepare_front(series, root=ROOT):
    """Reference front (eval sets, jig warp, report) copied into the root, so SG's path step can run there."""
    d = root / "results" / f"f002_{series}"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("eval_sets.npz", "jig_warp.npz", "f002_report.json", "rim_bands.npz"):
        s = REF / f"f002_{series}" / f
        if s.exists() and not (d / f).exists():
            shutil.copy2(s, d / f)
    return np.load(d / "eval_sets.npz")["T_jig"]


def write_exp(root, series, exp, T, deformed=None, record_extra=None, pcd=None):
    d = root / "results" / f"experiments_{series}" / exp
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "transforms.npz", **{f"T_WC_body{b}": np.asarray(T[b], np.float64) for b in sorted(T)})
    if deformed:
        np.savez_compressed(d / "deformed_vertices.npz", **{f"V_body{b}_part{k}": v for b, vs in deformed.items() for k, v in enumerate(vs)})
    elif (d / "deformed_vertices.npz").exists():
        (d / "deformed_vertices.npz").unlink()
    rec = dict(exp_id=exp, series=series, algorithm="AG (AIglass scanreg) registration via sgfast.ag", pcd_filter=None,
               inputs=dict(cad=CAD_REL, cad_sha256=CAD_SHA, pcd=f"data/PCD/{SERIES_PCD[series]}", pcd_sha256=sha256(pcd)),
               extra=record_extra or {}, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
    (d / "record.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=float))
    return d


def run_paths(root, series, exp, paths="1,4,5", log=None):
    env = dict(os.environ, SG_SERIES=series, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
    env.pop("PYTHONPATH", None)
    cmd = [PY, "path_from_registration.py", "--exp", exp, "--paths", paths, "--src", "../data/bonding_path/aiglass_ws_bonding_path1030"]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=root / "src", env=env, capture_output=True, text=True)
    if log:
        Path(log).write_text(p.stdout + "\n" + p.stderr)
    return dict(rc=p.returncode, wall_s=round(time.time() - t0, 2))


def build(series, root=ROOT, do_paths=True, per_zone=True):
    t0 = time.time()
    pcd = SG_SSD / "data/PCD" / SERIES_PCD[series]
    T_jig_ref = prepare_front(series, root)
    sg_parts = load_sg_parts(root / "results" / "f001_v4")
    ses = AGSession()
    t1 = time.time()
    r = ses.register(pcd, bodies=(1, 2, 3), per_zone=per_zone)
    t_reg = time.time() - t1
    conv = ses.to_sg(r, plate_fix=True, sg_parts=sg_parts, bend=True)
    conv_np = ses.to_sg(r, plate_fix=False, sg_parts=None, bend=False)        # G_exact without the plate fix
    info = dict(series=series, scale=conv["scale"], status=conv["status"], code=live_code_check(), timings=r["timings"],
                t_register=t_reg, n_plate_pts=conv["n_plate_pts"], bend_fit={b: f for b, f in conv["bend_fit"].items()},
                zres={SG_NAMES[b]: {k: v for k, v in r["zres"][ses.zk[b]].items() if k != "T_cad_to_actual"} for b in (1, 2, 3)})
    G_exact = conv_np["G_exact"]
    T_WC_cam = conv["T_WC"]
    T_jig_ag = conv["T_jig_rigid"]
    G_world = {b: T_jig_ag @ np.linalg.inv(T_WC_cam[b]) for b in range(1, 6)}
    variants = {
        "AGx": {b: np.linalg.inv(G_exact[b]) @ T_jig_ref for b in range(1, 6)},
        "AGw": {b: np.linalg.inv(G_world[b]) @ T_jig_ref for b in range(1, 6)},
        "AGc": {b: T_WC_cam[b] for b in range(1, 6)},
    }
    deformed = {b: conv["deformed"][b] for b in (1, 2, 3) if b in conv["deformed"]}
    # bend displacement range on the body vertices (design frame, mm)
    info["bend_disp_mm"] = {}
    for b, vs in deformed.items():
        V0 = np.vstack([p["vertices"] for p in sg_parts if p["name"] in BODY_PARTS[b]]).astype(np.float64)
        dV = np.vstack(vs) - V0
        info["bend_disp_mm"][SG_NAMES[b]] = dict(y_min=float(dV[:, 1].min()), y_max=float(dV[:, 1].max()),
                                                  max_norm=float(np.linalg.norm(dV, axis=1).max()),
                                                  max_inplane=float(np.linalg.norm(dV[:, [0, 2]], axis=1).max()))
    exps = {}
    for v, T in variants.items():
        for kind in ("rigid", "bend"):
            exp = f"{v}_{kind}"
            write_exp(root, series, exp, T, deformed if kind == "bend" else None, record_extra=dict(variant=v, kind=kind), pcd=pcd)
            exps[exp] = None
    write_exp(root, series, "AGs_rigid", conv["A"], None, record_extra=dict(variant="AGs", kind="rigid", note="similarity transforms"), pcd=pcd)
    # pose summaries vs the SG reference R12 / R15opt (camera frame, max vertex shift)
    np.savez_compressed(root / "results" / f"experiments_{series}" / "AG_raw.npz", T_AG=conv["T_AG"], T_jig_ag=T_jig_ag, T_jig_ref=T_jig_ref,
                        **{f"G_exact_{b}": G_exact[b] for b in range(1, 6)}, **{f"G_world_{b}": G_world[b] for b in range(1, 6)},
                        **{f"T_WC_cam_{b}": T_WC_cam[b] for b in range(1, 6)}, **{f"A_{b}": conv["A"][b] for b in range(1, 6)},
                        **{f"M_Z_{b}": conv["M_Z"][b] for b in range(1, 6)})
    if do_paths:
        logd = Path("/home/jet/aiglass_ws/sg_fast/work_ag/logs")
        for exp in exps:
            exps[exp] = run_paths(root, series, exp, log=logd / f"paths_{series}_{exp}.log")
            print(series, exp, exps[exp], flush=True)
    info["paths"] = exps
    info["wall_s"] = round(time.time() - t0, 1)
    (root / "results" / f"experiments_{series}" / "AG_build.json").write_text(json.dumps(info, indent=1, default=float))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--no-paths", action="store_true")
    a = ap.parse_args()
    info = build(a.series, Path(a.root), not a.no_paths)
    print(json.dumps({k: v for k, v in info.items() if k in ("series", "scale", "status", "t_register", "bend_disp_mm", "paths", "wall_s")},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
