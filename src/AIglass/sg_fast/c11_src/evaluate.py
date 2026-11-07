"""F005: 고정 평가 정의 (모든 실험 공통).

평가 대상 점 집합 (F002 eval_sets.npz, 동결):
  product = label∈{1..5} ∧ valid,  rim = product ∧ rim,  split: all / dev(0) / val(1)
  보조: product_unfiltered = label∈{1..5} (센서 이상점 필터 미적용)
잔차: 각 PCD 점을 자신이 속한 body 의 변환 T_b (camera→W) 로 옮긴 뒤 해당 body CAD 메쉬
      (강체: 원본 CAD, 비강체: 보정 메쉬) 위 최근접점 q, 면 법선 n 에 대해
      p2pl = (x - q)·n  (point-to-plane),  p2s = |x - q| (point-to-surface, Euclidean)
대응점: p2s <= TAU (0.3 mm = 목표 RMSE 의 3배, 고정).  비율 = 대응점 수 / 고정 평가 집합 크기.
RMSE/MAE/최대편차는 대응점에 대해 계산, rmse_all 은 임계값 없이 전체 점에 대해 계산(진단용).
합격: product, rim 각각 (all, val) 에서 rmse_p2pl<=0.1, ratio>=0.9, n_corr>=500, 그리고 수렴·형상 일관성.
      v2 부터: 센서 필터 적용 집합과 미적용(unfiltered) 집합 **모두** 에서 위 조건을 충족해야 합격 (필터가 비율을 부풀리는 것 방지).
"""
from __future__ import annotations

import hashlib

import numpy as np

from common import RESULTS, rdir
from scene import CadScene, transform

TAU = 0.3
RMSE_TARGET = 0.1
RATIO_TARGET = 0.9
NCORR_TARGET = 500
EVAL_SETS = rdir("f002") / "eval_sets.npz"


def eval_sets_hash():
    return hashlib.sha256(EVAL_SETS.read_bytes()).hexdigest()


def load_sets():
    E = np.load(EVAL_SETS)
    return {k: E[k] for k in E.files}


def _stats(p2pl, p2s, n_eval):
    inl = p2s <= TAU
    n = int(inl.sum())
    a = p2pl[inl]
    out = dict(n_eval=int(n_eval), n_corr=n, ratio=float(n / n_eval) if n_eval else np.nan)
    if n:
        out.update(rmse_p2pl=float(np.sqrt(np.mean(a ** 2))), mae_p2pl=float(np.mean(np.abs(a))),
                   rmse_p2s=float(np.sqrt(np.mean(p2s[inl] ** 2))), max_abs_p2pl=float(np.max(np.abs(a))),
                   p95_abs_p2pl=float(np.percentile(np.abs(a), 95)), mean_signed_p2pl=float(np.mean(a)))
    out.update(rmse_p2pl_all=float(np.sqrt(np.mean(p2pl ** 2))) if len(p2pl) else np.nan,
               max_p2s_all=float(np.max(p2s)) if len(p2s) else np.nan)
    return out


def residuals(P, sets, body_T: dict, body_scene: dict, which="product"):
    """반환: idx(평가 점 인덱스), p2pl, p2s, X(W), q, n, body"""
    lab = sets["label"]
    base = lab >= 1
    if which == "product":
        base &= sets["valid"]
    idx = np.nonzero(base)[0]
    p2pl = np.empty(len(idx)); p2s = np.empty(len(idx))
    X = np.empty((len(idx), 3)); Q = np.empty((len(idx), 3)); N = np.empty((len(idx), 3))
    for b in body_T:
        m = lab[idx] == b
        if not m.any():
            continue
        Xb = transform(body_T[b], P[idx[m]])
        r = body_scene[b].closest(Xb)
        p2pl[m], p2s[m], X[m], Q[m], N[m] = r["p2pl"], r["dist"], Xb, r["q"], r["n"]
    return dict(idx=idx, p2pl=p2pl, p2s=p2s, X=X, q=Q, n=N, body=lab[idx])


def metrics(P, sets, body_T, body_scene, body_names=None):
    out = {}
    for which in ("product", "product_unfiltered"):
        R = residuals(P, sets, body_T, body_scene, "product" if which == "product" else "unfiltered")
        rim = sets["rim"][R["idx"]]
        split = sets["split"][R["idx"]]
        regions = {"product": np.ones(len(R["idx"]), bool), "rim": rim}
        for rn, rm in regions.items():
            for sn, sm in (("all", np.ones_like(rm)), ("dev", split == 0), ("val", split == 1)):
                m = rm & sm
                key = f"{rn}_{sn}" if which == "product" else f"{rn}_{sn}_unfiltered"
                out[key] = _stats(R["p2pl"][m], R["p2s"][m], m.sum())
        if which == "product":
            res_main = R
            inl = R["p2s"] <= TAU
            d = (R["X"] - R["q"])[inl]
            out["directional_mean_xyz_W"] = d.mean(0).tolist()
            out["directional_rms_xyz_W"] = np.sqrt((d ** 2).mean(0)).tolist()
            for b in body_T:
                m = R["body"] == b
                nm = body_names[b] if body_names else str(b)
                out[f"body_{nm}"] = _stats(R["p2pl"][m], R["p2s"][m], m.sum())
                out[f"body_{nm}_rim"] = _stats(R["p2pl"][m & rim], R["p2s"][m & rim], (m & rim).sum())
    return out, res_main


def verdict(m, converged: bool, shape_ok: bool | None):
    checks = {}
    for k in ("product_all", "product_val", "rim_all", "rim_val", "product_all_unfiltered", "product_val_unfiltered",
              "rim_all_unfiltered", "rim_val_unfiltered"):
        s = m[k]
        checks[k] = dict(rmse=s.get("rmse_p2pl", np.inf) <= RMSE_TARGET, ratio=s["ratio"] >= RATIO_TARGET,
                         n_corr=s["n_corr"] >= NCORR_TARGET)
    checks["converged"] = bool(converged)
    checks["shape_consistency"] = shape_ok
    ok = all(all(v.values()) for k, v in checks.items() if isinstance(v, dict)) and converged and bool(shape_ok)
    return ok, checks


def summary_line(m):
    f = lambda s: f"rmse={s.get('rmse_p2pl', np.nan):.4f} ratio={s['ratio']:.3f} n={s['n_corr']}"
    return (f"PROD all[{f(m['product_all'])}] val[{f(m['product_val'])}] | "
            f"RIM all[{f(m['rim_all'])}] val[{f(m['rim_val'])}]")
