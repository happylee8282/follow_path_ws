"""F005/F007: 잔차 공간 스케일 분해 — 목표 미달 원인의 정량화.

각 점 잔차 r 을 같은 body 내 가우시안(σ=s) 가중 평균 r_L(s) 로 저역통과하여
  RMSE_high(s) = rms(r - r_L(s))  : s 보다 짧은 스케일 성분 (해상도 s 의 평활 변형 모델로 설명 불가)
  RMSE_low(s)  = rms(r_L(s))      : s 이상 스케일 성분 (평활 비강체 보정으로 흡수 가능)
비교 기준으로 지그(밝은 가공면)의 지그-ICP 잔차에도 동일 분해를 적용한다 (센서/재질 의존성 확인).
사용: python residual_decomposition.py EXP_ID [EXP_ID ...]
"""
from __future__ import annotations

import sys

import numpy as np
from scipy.spatial import cKDTree

from common import RESULTS, rdir, save_json
from evaluate import TAU
from expt import BODY_NAMES, EXP_DIR
from rigid_experiments import LAB, P, T_JIG, VALID
from scene import CadScene, transform

SCALES = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)


def lowpass(X, r, s, max_pts=6000, seed=0, max_nb=400):
    """가우시안 가중 평균. 이웃이 많으면(큰 s) 무작위 부분표본(max_nb)으로 근사 — 평균 추정 오차는 무시 가능."""
    rng = np.random.default_rng(seed)
    q = np.arange(len(X)) if len(X) <= max_pts else rng.choice(len(X), max_pts, replace=False)
    # 이웃 후보 집합 축소: 평균 이웃 수가 max_nb 를 넘지 않도록 전체 점 부분표본
    dens = len(X) / max(np.prod(np.ptp(X, 0)[[0, 2]]), 1.0)  # 점/mm² (상면 투영 근사)
    expect = dens * np.pi * (2.5 * s) ** 2
    keep = np.arange(len(X)) if expect <= max_nb else rng.choice(len(X), max(int(len(X) * max_nb / expect), 50), replace=False)
    tree = cKDTree(X[keep])
    rl = np.empty(len(q))
    nbs = tree.query_ball_point(X[q], 2.5 * s, workers=-1)
    Xk, rk = X[keep], r[keep]
    for k, nb in enumerate(nbs):
        if not nb:
            rl[k] = r[q[k]]; continue
        d2 = np.sum((Xk[nb] - X[q[k]]) ** 2, 1)
        w = np.exp(-d2 / (2 * s * s))
        rl[k] = (w @ rk[nb]) / w.sum()
    return q, rl


def decompose(X, r, body):
    """body 별 표본 평균제곱을 body 점 수 n_b 로 가중 집계 (v1 은 표본 수 min(n_b,6000) 가중 — 감사 지적으로 수정)."""
    out = {}
    for s in SCALES:
        num_hi = num_lo = den = 0.0
        for b in np.unique(body):
            m = body == b
            q, rl = lowpass(X[m], r[m], s)
            n_b = float(m.sum())
            num_hi += n_b * np.mean((r[m][q] - rl) ** 2); num_lo += n_b * np.mean(rl ** 2); den += n_b
        out[f"{s}mm"] = dict(rmse_high=float(np.sqrt(num_hi / den)), rmse_low=float(np.sqrt(num_lo / den)))
    return out


def for_experiment(exp_id):
    R = np.load(EXP_DIR / exp_id / "residuals.npz")
    Tz = np.load(EXP_DIR / exp_id / "transforms.npz")
    idx, p2pl, p2s, body = R["idx"], R["p2pl"].astype(float), R["p2s"], R["body"]
    inl = p2s <= TAU
    X = np.empty((len(idx), 3))
    for b in np.unique(body):
        m = body == b
        X[m] = transform(Tz[f"T_WC_body{b}"], P[idx[m]])
    rim = np.load(rdir("f002") / "eval_sets.npz")["rim"][idx]
    res = dict(exp=exp_id, total_rmse_corr=float(np.sqrt(np.mean(p2pl[inl] ** 2))),
               product=decompose(X[inl], p2pl[inl], body[inl]),
               rim=decompose(X[inl & rim], p2pl[inl & rim], body[inl & rim]),
               per_body={BODY_NAMES[b]: decompose(X[inl & (body == b)], p2pl[inl & (body == b)], body[inl & (body == b)])
                         for b in np.unique(body)})
    return res


def for_jig():
    SJ = CadScene(groups=("jig",))
    m = np.nonzero((LAB == 0) & VALID)[0][::4]
    X = transform(T_JIG, P[m])
    r = SJ.closest(X)
    inl = r["dist"] <= TAU
    return dict(exp="jig (T_jig)", total_rmse_corr=float(np.sqrt(np.mean(r["p2pl"][inl] ** 2))),
                jig=decompose(X[inl], r["p2pl"][inl], np.zeros(inl.sum(), int)))


if __name__ == "__main__":
    out = dict(jig=for_jig())
    print("jig", out["jig"]["total_rmse_corr"], {k: round(v["rmse_high"], 4) for k, v in out["jig"]["jig"].items()})
    for e in sys.argv[1:]:
        out[e] = for_experiment(e)
        print(e, round(out[e]["total_rmse_corr"], 4), "product high:", {k: round(v["rmse_high"], 4) for k, v in out[e]["product"].items()})
        print("   rim high:", {k: round(v["rmse_high"], 4) for k, v in out[e]["rim"].items()})
    save_json(out, rdir("f005") / "residual_decomposition.json")
