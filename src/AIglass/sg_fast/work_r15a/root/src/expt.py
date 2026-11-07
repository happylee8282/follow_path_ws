"""실험 러너: 설정·지표·변환·잔차·시각화 저장 및 index.jsonl 누적 (F004~F007 공통)."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, SERIES, rdir, verify_inputs  # noqa: E402
from evaluate import TAU, eval_sets_hash, metrics, summary_line, verdict  # noqa: E402
from segment import BODIES  # noqa: E402

EXP_DIR = rdir("experiments")
EXP_DIR.mkdir(parents=True, exist_ok=True)
BODY_NAMES = {b: n for b, (n, _) in BODIES.items()}


def _versions():
    import open3d, scipy
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, open3d=open3d.__version__)


def plot_residuals(R, sets, path, title, vlim=0.3):
    X, p2pl, p2s = R["X"], R["p2pl"], R["p2s"]
    rim = sets["rim"][R["idx"]]
    fig, ax = plt.subplots(1, 3, figsize=(27, 10), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    inl = p2s <= TAU
    s = ax[0].scatter(X[:, 0], X[:, 2], c=np.where(inl, p2pl, np.nan), s=0.15, cmap="seismic", vmin=-vlim, vmax=vlim)
    ax[0].scatter(X[~inl, 0], X[~inl, 2], s=0.3, c="k")
    plt.colorbar(s, ax=ax[0], fraction=0.03, label="signed p2pl (mm)")
    ax[0].set_title(f"{title}\nproduct residual (black = no corr, p2s>{TAU})")
    s = ax[1].scatter(X[rim, 0], X[rim, 2], c=np.where(inl[rim], p2pl[rim], np.nan), s=0.3, cmap="seismic", vmin=-vlim, vmax=vlim)
    ax[1].scatter(X[rim & ~inl, 0], X[rim & ~inl, 2], s=0.5, c="k")
    plt.colorbar(s, ax=ax[1], fraction=0.03); ax[1].set_title("bonding rim residual")
    for a in ax[:2]:
        a.set_aspect("equal"); a.set_xlabel("X_W (mm)"); a.set_ylabel("Z_W (mm)")
    for b, nm in BODY_NAMES.items():
        m = (R["body"] == b) & inl
        if m.any():
            ax[2].hist(p2pl[m], bins=120, range=(-TAU, TAU), histtype="step", label=nm, density=True)
    ax[2].legend(); ax[2].set_title("p2pl histogram per body (corr only)"); ax[2].set_xlabel("mm")
    plt.tight_layout(); plt.savefig(path, dpi=70); plt.close()


def record(exp_id, feature, algorithm, params, P, sets, body_T, body_scene, fit_info, hypothesis="", notes="",
           shape_ok=True, extra=None, deformed=None, plot=True):
    t0 = time.time()
    d = EXP_DIR / exp_id
    d.mkdir(parents=True, exist_ok=True)
    m, R = metrics(P, sets, body_T, body_scene, BODY_NAMES)
    from common import PCD_FILTER, load_pcd
    raw_m = None
    if PCD_FILTER:  # v3: 같은 변환·변형으로 원본 PCD 기준 지표도 함께 기록 (투명성)
        raw_m, _ = metrics(load_pcd(), sets, body_T, body_scene, BODY_NAMES)
    converged = bool(fit_info.get("converged", False))
    ok, checks = verdict(m, converged, shape_ok)
    from scene import CAD_CACHE
    import hashlib
    cad_hash = hashlib.sha256((CAD_CACHE / "cad_parts.npz").read_bytes()).hexdigest()
    rec = dict(exp_id=exp_id, feature=feature, algorithm=algorithm, params=params, hypothesis=hypothesis, notes=notes,
               series=SERIES, cad_cache_sha256=cad_hash, pcd_filter=PCD_FILTER or None, metrics_rawpcd=raw_m,
               inputs=verify_inputs(), eval_sets_sha256=eval_sets_hash(), versions=_versions(),
               fit=dict({k: v for k, v in fit_info.items() if k != "history"}), converged=converged,
               shape_consistency=shape_ok, pass_all=ok, checks=checks, metrics=m, extra=extra or {},
               runtime_fit_s=fit_info.get("time_s"), timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
               result_path=str(d.relative_to(RESULTS.parent)))
    (d / "record.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=float))
    np.savez_compressed(d / "transforms.npz", **{f"T_WC_body{b}": T for b, T in body_T.items()})
    np.savez_compressed(d / "residuals.npz", idx=R["idx"], p2pl=R["p2pl"].astype(np.float32), p2s=R["p2s"].astype(np.float32),
                        body=R["body"].astype(np.int8))
    if deformed is not None:
        np.savez_compressed(d / "deformed_vertices.npz", **{f"V_body{b}_part{k}": v for b, vs in deformed.items() for k, v in enumerate(vs)})
    if "history" in fit_info:
        (d / "history.json").write_text(json.dumps(fit_info["history"], default=float))
    if plot:
        plot_residuals(R, sets, d / "residual_map.png", f"{exp_id}: {algorithm}")
    with open(EXP_DIR / "index.jsonl", "a") as f:
        f.write(json.dumps(dict(exp_id=exp_id, series=SERIES, feature=feature, algorithm=algorithm, params=params, converged=converged,
                                shape_consistency=shape_ok, pass_all=ok,
                                product_all=m["product_all"], product_val=m["product_val"], rim_all=m["rim_all"],
                                rim_val=m["rim_val"], product_all_unfiltered=m["product_all_unfiltered"],
                                rim_all_unfiltered=m["rim_all_unfiltered"], product_val_unfiltered=m["product_val_unfiltered"],
                                rim_val_unfiltered=m["rim_val_unfiltered"], runtime_fit_s=fit_info.get("time_s"),
                                timestamp=rec["timestamp"], result_path=rec["result_path"], notes=notes),
                           ensure_ascii=False, default=float) + "\n")
    try:
        from viz_topview import save_topview
        save_topview(d, force=True)
    except Exception as e:
        print(f"[topview] warning: {e}")
    try:
        from metrics_table import write_table
        write_table(EXP_DIR)
    except Exception as e:
        print(f"[metrics_table] warning: {e}")
    print(f"[{exp_id}] {algorithm} conv={converged} pass={ok} | {summary_line(m)} | t_fit={fit_info.get('time_s', 0):.1f}s")
    return rec, R
