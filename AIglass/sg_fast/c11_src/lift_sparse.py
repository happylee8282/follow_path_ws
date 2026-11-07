"""COVER_REAR 휨장 희소 구간 판 강성 R16 — 성긴 촬영에서만 켜지는 안전장치 (사용자 결정 2026-10-30: 구현·검증).

설계 검토: results/lift_sparse_review/report.md (D2-H 수정판, 사실 3 + 설계 3 + 비판 6 + 종합).
점이 성긴 촬영(예: v8 10-27, COVER_REAR 채움률 0.45)에서 R15 휨장이 성긴·뜬 점을 따라가는 것을 막는다.
점이 충분한 촬영(v7·v10·v11·v12)에서는 묶음 행이 0 이라 R 을 건드리지 않는다(R15 와 같은 객체 → 같은 풀이).

  R16 = R15 + Lᵀ·diag(p)·L,  p_r = K·rb·d̄_r,  rb = LAM_B·N/행수 (N = dev COVER_REAR 점 수, L = FFD2D 2차 차분)
  - 매듭 k 의 ±h 창(30×30 mm) 물리 채움률 f_k = n_k / N_exp,k
      n_k     = 창 안 dev COVER_REAR 점 수 (R12 자세 T12 로 CAD 틀에 옮김)
      N_exp,k = Σ top·dev·a_sub/(pitch·depth)² — 위에서 본 맨 위 제품 면이 COVER_REAR 인 0.5 mm 칸(칸당 4×4 부표본, 설계 자세),
                dev 체커 칸만, depth = 카메라 광축 거리(T12 기준), pitch = 화소 각 간격
  - 무자료: N_exp,k < 0.05·(재료 매듭 N_exp 중앙값). 지지 부족: 무자료가 아니고 dev 재료 면적 A_dev,k < 12 mm².
    둘 다 판정하지 않고, 8-이웃 중 [판정 ∧ 비제외 ∧ d>0] 매듭의 최대 d 를 물려받는다.
  - 희소 = 판정 매듭 ∧ f_k < τ(0.5). 부족도 d_k = clip(1 − f_k/τ, 0, 1). 바깥 두 제어 열(끝·귀)은 d = 0.
  - 규칙 P1 (사용자 승인 2026-10-30, v13 오탐 수정): 창의 dev 재료가 99 % 이상 안쪽 열 영역 [x_{i=2}, x_{nx−3}] 밖(=끝·귀 영역)에
    있으면 그 매듭도 판정하지 않는다(지지 부족처럼 이웃 값만 물려받음). 끝 영역 자료가 안쪽 매듭을 통해 묶음을 만드는 우회를 막는다.
  - 행 사상: x·z 2차 차분 행 = 스텐실 가운데 매듭의 d, 교차 행 = 네 모서리 평균. 스텐실에 바깥 열 매듭이 있으면 0.
val 점은 쓰지 않는다(dev 점·CAD·카메라 상수만). 풀이 전에 한 번 계산해 고정한다(자세·잔차와 무관 — 순환 없음).
τ·K 는 설계 검토에서 정한 값이며, 결과에 맞춰 바꾸지 않는다(환경변수는 민감도 보고용).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp

TAU = float(os.environ.get("SG_LIFT_SPARSE_TAU", "0.5"))
K = float(os.environ.get("SG_LIFT_SPARSE_K", "2e4"))
A_MIN = 12.0            # mm²: 지지 부족 판정 dev 재료 면적
NODATA_FRAC = 0.05      # 무자료 판정: 재료 매듭 기대 화소 중앙값 대비
N_EXCL_COLS = 2         # 바깥 제어 열 수(양쪽) — 끝·귀는 R15 와 같은 자유도
OUTER_FRAC = 0.99       # 규칙 P1: 창 dev 재료 중 바깥 열 영역 몫이 이 이상이면 판정하지 않음
RULE = "R16b (P1)"
CELL, SUB = 0.5, 4      # 위에서 본 footprint 칸 (mm), 칸당 부표본
X_RANGE, Z_RANGE = (-77.0, 77.0), (-87.0, -37.0)
PITCH_SOURCE = {"src": None}


def pixel_pitch(pcd_path=None) -> float:
    """현재 시리즈 PCD 의 화소 각 간격 (rad). results/pcd2d/<pcd>_2d.json 또는 f000_v5 해상도 비교표에서 읽는다.
    두 출처가 0.5 % 넘게 다르거나 어디에도 없으면 멈춘다(SG_LIFT_SPARSE_PITCH_MRAD 로 직접 줄 수 있다)."""
    from common import PCD_PATH, RESULTS
    path = Path(pcd_path or PCD_PATH)
    if os.environ.get("SG_LIFT_SPARSE_PITCH_MRAD"):
        v = float(os.environ["SG_LIFT_SPARSE_PITCH_MRAD"])
        if not 0.1 < v < 5.0:
            raise RuntimeError(f"SG_LIFT_SPARSE_PITCH_MRAD 는 mrad 단위다: {v}")
        PITCH_SOURCE["src"] = "env SG_LIFT_SPARSE_PITCH_MRAD"
        return v * 1e-3
    vals = {}
    f2d = RESULTS / "pcd2d" / f"{path.stem}_2d.json"
    if f2d.exists():
        vals["pcd2d"] = float(json.loads(f2d.read_text())["pitch_mrad"])
    fcmp = RESULTS / "f000_v5" / "projection" / "pcd_resolution_compare.json"
    if fcmp.exists():
        for v in json.loads(fcmp.read_text()).values():
            if isinstance(v, dict) and v.get("file") == path.name and "pitch_mrad" in v:
                vals["f000_v5"] = float(v["pitch_mrad"])
    if not vals:
        raise RuntimeError(f"화소 간격을 모르는 PCD: {path.name} (results/pcd2d 에 2D 분석이 없음) — SG_LIFT_SPARSE_PITCH_MRAD 로 지정")
    v = list(vals.values())
    if max(v) / min(v) - 1 > 0.005:
        raise RuntimeError(f"화소 간격 출처가 0.5 % 넘게 다름: {vals}")
    PITCH_SOURCE["src"] = ", ".join(f"{k}={x}" for k, x in vals.items())
    return float(np.mean(v)) * 1e-3


def coverage_table(body) -> dict:
    """매듭별 ±h 창의 기대 화소 N_exp, dev 재료 면적 A_dev, dev 점 수 n, 채움률 fill."""
    import contact_rigid as cr
    from scene import CadScene
    W = cr._W
    names_cr = {p["name"] for p in body.parts}
    prod = [p for p in W["PARTS"] if p["group"] == "product"]
    SP = CadScene(prod, groups=("product",))
    xe = np.arange(X_RANGE[0], X_RANGE[1] + 1e-9, CELL)
    ze = np.arange(Z_RANGE[0], Z_RANGE[1] + 1e-9, CELL)
    xc, zc = xe[:-1] + CELL / 2, ze[:-1] + CELL / 2
    off = (np.arange(SUB) + 0.5) / SUB * CELL - CELL / 2
    XX, ZZ = np.meshgrid((xc[:, None] + off).ravel(), (zc[:, None] + off).ravel(), indexing="ij")
    o = np.c_[XX.ravel(), np.full(XX.size, 100.0), ZZ.ravel()]
    r = SP.raycast(o, np.tile([0, -1.0, 0], (len(o), 1)))
    lut = np.array([p["name"] in names_cr for p in prod])
    hit = r["hit"]
    is_cr = np.zeros(len(o), bool)
    is_cr[hit] = lut[r["part"][hit]]
    P = o.copy()
    P[:, 1] = 100.0 - np.where(hit, r["t"], np.nan)
    T12 = body.T12
    cam, axis = T12[:3, 3], T12[:3, :3] @ np.array([0, 0, 1.0])
    depth = (P - cam) @ axis
    pitch = pixel_pitch()
    rho = np.where(is_cr, 1.0 / (pitch * np.nan_to_num(depth, nan=1e9)) ** 2, 0.0)
    dev_sub = ((np.floor(o[:, 0] / 10) + np.floor(o[:, 2] / 10)).astype(int) % 2) == 0
    a_sub = (CELL / SUB) ** 2
    nexp_sub = rho * dev_sub * a_sub
    adev_sub = (is_cr & dev_sub) * a_sub
    X12 = body.tf(T12, body.src)
    f = body.ffd
    h = f.h
    ij = np.c_[np.arange(f.n) // f.nz, np.arange(f.n) % f.nz]
    xk, zk = f.x0 + ij[:, 0] * h, f.z0 + ij[:, 1] * h
    x_in = (f.x0 + N_EXCL_COLS * h, f.x0 + (f.nx - 1 - N_EXCL_COLS) * h)    # 안쪽 열 영역 [x_{i=2}, x_{nx−3}]
    inner_sub = (o[:, 0] >= x_in[0]) & (o[:, 0] <= x_in[1])
    Ne, Ad, Ad_in, n = np.zeros(f.n), np.zeros(f.n), np.zeros(f.n), np.zeros(f.n)
    for k in range(f.n):
        m = (o[:, 0] >= xk[k] - h) & (o[:, 0] < xk[k] + h) & (o[:, 2] >= zk[k] - h) & (o[:, 2] < zk[k] + h)
        Ne[k] = nexp_sub[m].sum()
        Ad[k] = adev_sub[m].sum()
        Ad_in[k] = adev_sub[m & inner_sub].sum()
        n[k] = ((X12[:, 0] >= xk[k] - h) & (X12[:, 0] < xk[k] + h) & (X12[:, 2] >= zk[k] - h) & (X12[:, 2] < zk[k] + h)).sum()
    fill = np.where(Ne > 0, n / np.maximum(Ne, 1e-12), np.nan)
    return dict(ij=ij, xk=xk, zk=zk, Ne=Ne, A_dev=Ad, A_dev_inner=Ad_in, x_inner=x_in, n=n, fill=fill, pitch=pitch, n_dev=int(len(body.src)),
                footprint_mm2=float(is_cr.sum() * a_sub), dev_footprint_mm2=float(adev_sub.sum()))


def sparse_prior(body, tab, L, lam_b, tau=TAU, k_mult=K, a_min=A_MIN, nodata_frac=NODATA_FRAC, n_excl_cols=N_EXCL_COLS):
    """행별 강성 p 와 진단. L = FFD2D.bending_operator() (csr)."""
    f = body.ffd
    ij, Ne, Ad, fill = tab["ij"], tab["Ne"], tab["A_dev"], tab["fill"]
    pos = Ne > 0
    mat0 = Ne >= nodata_frac * np.median(Ne[pos])
    med = float(np.median(Ne[mat0]))
    nodata = Ne < nodata_frac * med
    insuff = (~nodata) & (Ad < a_min)
    outer = (~nodata) & (~insuff) & (1.0 - tab["A_dev_inner"] / np.maximum(Ad, 1e-12) >= OUTER_FRAC)   # 규칙 P1
    insuff = insuff | outer
    judged = (~nodata) & (~insuff)
    excl = np.isin(ij[:, 0], sorted(set(range(n_excl_cols)) | set(range(f.nx - n_excl_cols, f.nx))))
    d = np.zeros(f.n)
    d[judged] = np.clip(1.0 - fill[judged] / tau, 0.0, 1.0)
    d[excl] = 0.0
    dn = d.copy()
    for k in np.nonzero(~judged & ~excl)[0]:                 # 무자료·지지 부족: 8-이웃(판정·비제외·d>0) 최대 d 물려받기
        nb = (np.abs(ij - ij[k]).max(1) == 1) & judged & ~excl & (d > 0)
        if nb.any():
            dn[k] = d[nb].max()
    Ld = L.toarray()
    dbar = np.zeros(L.shape[0])
    st_excl = np.zeros(L.shape[0], bool)
    for r in range(L.shape[0]):
        st = np.nonzero(np.abs(Ld[r]) > 0)[0]
        dbar[r] = dn[st[np.argmax(np.abs(Ld[r, st]))]] if len(st) == 3 else dn[st].mean()
        st_excl[r] = excl[st].any()
    dbar[st_excl] = 0.0
    rb = lam_b * len(body.src) / L.shape[0]
    p = k_mult * rb * dbar
    cls = np.where(nodata, "nodata", np.where(insuff, "insufficient", np.where(fill < tau, "sparse", "keep")))
    cls = np.where(excl, np.char.add(cls.astype("U16"), "|excl"), cls)       # 바깥 열(묶지 않음) 표시
    sparse_judged = judged & ~excl & (fill < tau)
    info = dict(mode="cov", rule=RULE, outer_frac=OUTER_FRAC, n_outer_material=int(outer.sum()),
                outer_material_knots=[(round(float(tab["xk"][k]), 1), round(float(tab["zk"][k]), 1)) for k in np.nonzero(outer)[0]],
                tau=tau, K=k_mult, a_min_mm2=a_min, nodata_frac=nodata_frac, n_excl_cols=n_excl_cols, rb=float(rb),
                pitch_mrad=round(tab["pitch"] * 1e3, 5), pitch_source=PITCH_SOURCE["src"], n_dev=tab["n_dev"], footprint_mm2=round(tab["footprint_mm2"], 1),
                dev_footprint_mm2=round(tab["dev_footprint_mm2"], 1), med_Nexp_material=round(med, 1),
                n_rows=int(L.shape[0]), n_rows_tied=int((p > 0).sum()), p_over_rb_max=float(p.max() / rb) if len(p) else 0.0,
                n_judged=int(judged.sum()), n_nodata=int(nodata.sum()), n_insufficient=int(insuff.sum()),
                n_sparse_judged=int(sparse_judged.sum()), n_knots_d=int((dn > 0).sum()),
                min_fill_judged_nonexcl=float(np.nanmin(np.where(judged & ~excl, fill, np.nan))) if (judged & ~excl).any() else None,
                sparse_knots=[(round(float(tab["xk"][k]), 1), round(float(tab["zk"][k]), 1), round(float(fill[k]), 3))
                              for k in np.nonzero(sparse_judged)[0]])
    diag = dict(d=d, d_inherited=dn, dbar=dbar, p=p, cls=cls.astype("U24"), nodata=nodata, insufficient=insuff, judged=judged, excl=excl,
                stencil_excl=st_excl)
    return p, info, diag


def apply_prior(R, L, p):
    """묶음 행이 없으면 R 을 그대로(같은 객체) 돌려준다 → R15 와 비트 동일한 풀이. 있으면 dense ndarray 로 더한다."""
    if not (p > 0).any():
        return R
    Rn = R + (L.T @ sp.diags(p) @ L).toarray()
    assert isinstance(Rn, np.ndarray) and Rn.shape == R.shape
    return Rn


def build(body, L, lam_b):
    """LiftBody 용: (새 R, 정보 dict, 진단 dict). info['R_identical_to_R15'] 로 R 을 바꿨는지 남긴다."""
    tab = coverage_table(body)
    p, info, diag = sparse_prior(body, tab, L, lam_b)
    Rn = apply_prior(body.R, L, p)
    info["R_identical_to_R15"] = bool(Rn is body.R)
    diag.update({k: tab[k] for k in ("ij", "xk", "zk", "Ne", "A_dev", "A_dev_inner", "n", "fill")})
    return Rn, info, diag


def save_diagnostics(out_dir, info, diag, title=""):
    """희소 판정 지도(npz·json·png)를 실험 폴더에 남긴다."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "sparse_prior.npz", **{k: np.asarray(v) for k, v in diag.items()})
    (out / "sparse_prior.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = "AppleGothic"
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
        xk, zk, fill, cls = diag["xk"], diag["zk"], diag["fill"], diag["cls"]
        sc = ax[0].scatter(xk, zk, c=np.nan_to_num(fill, nan=-0.1), cmap="RdYlGn", vmin=0, vmax=1, s=120, edgecolors="k")
        for k in range(len(xk)):
            ax[0].annotate("" if not np.isfinite(fill[k]) else f"{fill[k]:.2f}", (xk[k], zk[k]), fontsize=6, ha="center", va="bottom",
                           xytext=(0, 7), textcoords="offset points")
        plt.colorbar(sc, ax=ax[0], label="±h 창 물리 채움률")
        ax[0].set_title(f"매듭 채움률 (τ={info['tau']}) {title}")
        col = {"keep": "#2a9d8f", "sparse": "#e76f51", "nodata": "#bbbbbb", "insufficient": "#e9c46a"}
        base_cls = np.array([s.split("|")[0] for s in cls])
        for c_, cc in col.items():
            m = base_cls == c_
            ax[1].scatter(xk[m], zk[m], s=120, c=cc, edgecolors=np.where(diag["excl"][m], "k", "none"), label=c_)
        dn = diag["d_inherited"]
        for k in np.nonzero(dn > 0)[0]:
            ax[1].annotate(f"d{dn[k]:.2f}", (xk[k], zk[k]), fontsize=6, ha="center", va="top", xytext=(0, -8), textcoords="offset points")
        ax[1].legend(fontsize=8, loc="upper right")
        ax[1].set_title(f"분류 · 묶음 행 {info['n_rows_tied']}/{info['n_rows']} (검은 테 = 바깥 열, 묶지 않음)")
        for a in ax:
            a.set_xlabel("x (mm, CAD)")
            a.set_ylabel("z (mm)")
            a.set_aspect("equal")
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "sparse_prior.png", dpi=100)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001  (그림은 진단 보조)
        print(f"[lift_sparse] 그림 생략: {e}")
