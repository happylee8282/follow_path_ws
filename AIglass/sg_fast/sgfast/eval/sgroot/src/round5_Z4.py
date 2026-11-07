"""F007 round5 / Z4: 관측되지 않은 본딩 테두리(rim) 위치 추정 정확도 — 합성 가림(hold-out) 마스크 진단.

질문: 정합된 CAD(강체 + 비강체)가 카메라가 보지 못한 rim(CAD rim band 의 약 23 %)을 얼마나 정확히 예측하는가?
방법 (실데이터 + **합성 가림 마스크**; 합성 '데이터'는 만들지 않는다):
  1. gaps   : 하우징 body(COVER_REAR, TEMPLE_L, TEMPLE_R) 의 CAD 상면 외곽 윤곽선을 호 길이로 매개화하고
              rim band 의 실제 관측/미관측 구간(길이 분포, 안쪽 깊이 = 그림자 깊이)을 측정한다.
  2. masks  : 관측된 rim 위에 실제 그림자와 같은 형태의 가림 마스크를 만든다.
              (S) 연속 호 구간 L ∈ {5,10,20,40} mm, 윤곽선에서 안쪽 D_HIDE mm 까지 body 의 모든 점을 숨김
                  (fold 2개, 구간 간격 Λ=max(L+30, 4L) → 숨김 비율 ≤ 25 %, 구간 대부분(≥80 %)이 관측된 곳만)
              (F) 실제 미관측 패턴(+그림자 깊이)을 좌우 반전해 관측된 반대쪽에 적용 (TEMPLE_L↔TEMPLE_R, COVER_REAR 자기 대칭)
  3. fit    : 숨긴 점을 제외한 dev 점(SPLIT==0)만으로 body 별 강체(R12 절차 재현: Tukey 0.3 p2pl, 19-start, 같은 seed,
              dev 절단 손실 선택) + 비강체(Y3 body 별 선택 설정 / N10 전역 설정) 를 처음부터 재적합.
  4. analyze: 숨겨진 관측 rim 점(고정 평가 집합의 rim∧valid, dev+val)의 p2pl/p2s 오차(RMSE, p95, 비율)를
              같은 점의 전체 데이터 적합(R12 / Y3 / N10 재현)과 비교하고, 모델 예측 위치 이동(3D, 법선, 접선)을
              숨김 구간 길이와 '가장 가까운 적합 점까지 거리' 의 함수로 정리 → 실제 미관측 23 % 에 전이.
규칙: 원본 PCD/CAD·고정 평가 집합 불변. hold-out 적합은 주 실험으로 기록하지 않는다(요약만 Z4_ 접두 가능).
      비강체 적합은 엄격 수렴(마지막 스케일 d_max=0.5 에서 disp_rms<1e-3) ∧ body 형상 일관성(max disp<=3 mm,
      strain p99<=1 %, 정상 삼각형 반전 0) 을 검사하고 위반 시 invalid 로 표시(집계에서 분리).
출력: results/f007_round5/Z4/

사용: cd src && SG_SERIES=v3 SG_PCD_FILTER=guided1.0 SG_RIGID_INIT=R12_piecewise_tukey_multistart \
      ../.venv/bin/python round5_Z4.py [gaps|masks|fit|analyze|all]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

assert os.environ.get("SG_SERIES") == "v3" and os.environ.get("SG_PCD_FILTER") == "guided1.0", "v3/guided1.0 환경 필요"
RIGID = os.environ.get("SG_RIGID_INIT", "R12_piecewise_tukey_multistart")
assert RIGID == "R12_piecewise_tukey_multistart"

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "f007_round5" / "Z4"
FITS = OUT / "fits"
HOUSING = (1, 2, 3)
RES = 0.1            # rim_bands 격자 (mm)
DS = 0.25            # 윤곽선 재표본 간격 (mm)
RIM_W = 2.0          # segment.RIM_WIDTH
COV_R = 0.3          # 셀 관측 판정: 관측점까지 상면 거리 (mm, 픽셀 ~0.2 mm)
UNOBS_COV = 0.5      # 윤곽 표본의 band 단면 관측 비율 < 0.5 → 미관측
L_SET = (5.0, 10.0, 20.0, 40.0)
SEP = 30.0
W_L = (5.0, 10.0, 20.0)  # 깊은 가림(W) 구간 길이 (COVER_REAR)
W_D = 4.0                # 깊은 가림 반경 (mm) — COVER_REAR 프레임 폭 전체 결측 모사 (실제 그림자 깊이 p75 ≥ 6 mm 구간 존재)
D_HIDE = None        # gaps 단계에서 실제 그림자 깊이로 결정 (results/f007_round5/Z4/gaps.json)
TAU = 0.3
SCHED_NR = ((0.75, 15), (0.5, 45))
MU = 0.05
LAM0 = 1e-6
CONV_DISP = 1e-3
CFG_Y3 = {1: dict(model="ffd3d", h=3, lam_b=0.3, lam_m=100), 2: dict(model="ffd3d", h=3, lam_b=0.3, lam_m=30),
          3: dict(model="ffd3d", h=3, lam_b=0.3, lam_m=30)}
CFG_N10 = dict(model="ffd3d", h=5, lam_b=1, lam_m=100)


# ----------------------------------------------------------------------------- 기하: 윤곽선, 호 길이
def _load_bands():
    from common import rdir
    z = np.load(rdir("f002") / "rim_bands.npz")
    return {b: {k: z[f"{k}_{b}"] for k in ("xs", "zs", "band", "band_visible", "foot", "outer")} for b in HOUSING}


def outer_contour(info):
    """outer(구멍 채운 상면 footprint) 의 가장 긴 등고선 → DS 간격 재표본 (x_W, z_W), 닫힌 곡선."""
    import contourpy
    xs, zs, outer = info["xs"], info["zs"], info["outer"]
    cg = contourpy.contour_generator(x=xs, y=zs, z=outer.T.astype(float))
    lines = cg.lines(0.5)
    C = max(lines, key=len)
    if np.linalg.norm(C[0] - C[-1]) > 1e-6:
        C = np.vstack([C, C[:1]])
    seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    per = s[-1]
    n = int(np.floor(per / DS))
    t = np.arange(n) * per / n
    Cx = np.interp(t, s, C[:, 0]); Cz = np.interp(t, s, C[:, 1])
    # 반시계(+) 방향 통일 (signed area)
    A = 0.5 * np.sum(Cx * np.roll(Cz, -1) - np.roll(Cx, -1) * Cz)
    if A < 0:
        Cx, Cz = Cx[::-1].copy(), Cz[::-1].copy()
    return np.c_[Cx, Cz], per, len(lines)


def grid_lookup(xs, zs, M, XZ, fill=0.0):
    i = np.round((XZ[:, 0] - xs[0]) / RES).astype(int)
    j = np.round((XZ[:, 1] - zs[0]) / RES).astype(int)
    ok = (i >= 0) & (i < len(xs)) & (j >= 0) & (j < len(zs))
    out = np.full(len(XZ), fill, dtype=float if M.dtype != bool else bool)
    out[ok] = M[i[ok], j[ok]]
    return out


class BodyGeom:
    """body b 의 상면 기하: 윤곽선 표본, 안쪽 거리장, band 셀."""

    def __init__(self, b, info):
        from scipy import ndimage
        from scipy.spatial import cKDTree
        self.b = b
        self.info = info
        self.C, self.per, self.n_lines = outer_contour(info)
        self.nC = len(self.C)
        self.tree = cKDTree(self.C)
        self.dist_in = ndimage.distance_transform_edt(info["outer"]) * RES  # 바깥=0
        I, J = np.nonzero(info["band"])
        self.band_xz = np.c_[info["xs"][I], info["zs"][J]]
        _, self.band_k = self.tree.query(self.band_xz)
        self.band_din = self.dist_in[I, J]
        # 안쪽 6 mm 이내 footprint 셀 (그림자 깊이 프로파일용)
        I2, J2 = np.nonzero(info["outer"] & info["foot"] & (self.dist_in <= 6.0))
        self.foot_xz = np.c_[info["xs"][I2], info["zs"][J2]]
        _, self.foot_k = self.tree.query(self.foot_xz)
        self.foot_din = self.dist_in[I2, J2]

    def arc_of(self, XZ):
        """점의 (최근접 윤곽 표본 index, 안쪽 거리 mm). footprint 밖(측벽 등)은 안쪽 거리 0."""
        _, k = self.tree.query(XZ)
        din = grid_lookup(self.info["xs"], self.info["zs"], self.dist_in, XZ, fill=0.0)
        return k, din


def circ_runs(mask):
    """원형 bool 배열의 True 연속 구간 [(start, length)]."""
    n = len(mask)
    if mask.all():
        return [(0, n)]
    if not mask.any():
        return []
    k0 = int(np.argmin(mask))  # False 위치에서 시작
    m = np.roll(mask, -k0)
    runs, i = [], 0
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            runs.append(((i + k0) % n, j - i))
            i = j
        else:
            i += 1
    return runs


def _plt():
    import logging
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


# ----------------------------------------------------------------------------- 공통 데이터
def _base():
    from common import load_pcd
    from evaluate import load_sets
    S = load_sets()
    P_raw = load_pcd()
    T_lab = {b: S[f"T_body{b}"] for b in HOUSING}
    return S, P_raw, T_lab


def gaps():
    """실제 rim 관측/미관측 구조 측정 (라벨링 자세 T_body, 원본 PCD 좌표 — 집합 정의와 같은 기준)."""
    from scipy.spatial import cKDTree
    from scene import transform
    from segment import BODIES
    plt = _plt()
    S, P_raw, T_lab = _base()
    bands = _load_bands()
    lab, rim, valid = S["label"], S["rim"], S["valid"]
    rep, geo = {}, {}
    fig, axs = plt.subplots(1, 3, figsize=(30, 12), gridspec_kw=dict(width_ratios=[2.2, 1, 1]))
    for ax, b in zip(axs, HOUSING):
        g = BodyGeom(b, bands[b])
        Xb = transform(T_lab[b], P_raw[lab == b])
        XZ = Xb[:, [0, 2]]
        tr = cKDTree(XZ)
        d_band, _ = tr.query(g.band_xz, distance_upper_bound=COV_R + 1e-9)
        cov_cell = np.isfinite(d_band)
        cnt = np.bincount(g.band_k, minlength=g.nC)
        covc = np.bincount(g.band_k, weights=cov_cell, minlength=g.nC)
        cov_s = np.where(cnt > 0, covc / np.maximum(cnt, 1), np.nan)
        # 윤곽 표본 중 band 셀이 없는 곳(오목 모서리 등) → 이웃 값 보간
        bad = ~np.isfinite(cov_s)
        if bad.any():
            idx = np.arange(g.nC)
            cov_s[bad] = np.interp(idx[bad], idx[~bad], cov_s[~bad], period=g.nC)
        unobs = cov_s < UNOBS_COV
        runs = circ_runs(unobs)
        lens = np.array([n * g.per / g.nC for _, n in runs])
        # 그림자 깊이 프로파일: 미관측/관측 윤곽 표본별 안쪽 거리 구간의 관측 비율
        d_foot, _ = tr.query(g.foot_xz, distance_upper_bound=COV_R + 1e-9)
        cov_foot = np.isfinite(d_foot)
        bins = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 5, 6.0001])
        prof = {}
        for nm, sm in (("unobserved_samples", unobs), ("observed_samples", ~unobs)):
            sel = sm[g.foot_k]
            prof[nm] = [float(cov_foot[sel & (g.foot_din >= lo) & (g.foot_din < hi)].mean())
                        if (sel & (g.foot_din >= lo) & (g.foot_din < hi)).any() else None
                        for lo, hi in zip(bins[:-1], bins[1:])]
        # 미관측 표본별 그림자 깊이: 안쪽으로 처음 관측 셀이 나오는 안쪽 거리 (6 mm 상한)
        depth = np.full(g.nC, np.nan)
        order = np.argsort(g.foot_din)
        kk, dd, cc = g.foot_k[order], g.foot_din[order], cov_foot[order]
        first = np.full(g.nC, 6.0)
        seen = np.zeros(g.nC, bool)
        for k, d, c in zip(kk, dd, cc):
            if c and not seen[k]:
                first[k] = d; seen[k] = True
        depth[unobs] = first[unobs]
        rep[BODIES[b][0]] = dict(
            perimeter_mm=float(g.per), n_contour_lines=int(g.n_lines), n_samples=int(g.nC),
            band_cells=int(len(g.band_k)), band_cell_observed_fraction=float(cov_cell.mean()),
            band_cell_observed_fraction_valid_only=float(np.isfinite(cKDTree(transform(T_lab[b], P_raw[(lab == b) & valid])[:, [0, 2]])
                                                                      .query(g.band_xz, distance_upper_bound=COV_R + 1e-9)[0]).mean()),
            contour_unobserved_fraction=float(unobs.mean()), n_gaps=int(len(runs)),
            gap_lengths_mm=sorted(np.round(lens, 2).tolist(), reverse=True),
            gap_length_weighted_median_mm=float(np.median(np.repeat(lens, np.maximum(1, np.round(lens / DS).astype(int))))) if len(lens) else None,
            unobserved_length_in_gaps_ge={str(t): float(lens[lens >= t].sum() / max(lens.sum(), 1e-9)) for t in (2, 5, 10, 20, 40)},
            shadow_depth_unobserved_mm=dict(p25=float(np.nanpercentile(depth, 25)) if unobs.any() else None,
                                            p50=float(np.nanpercentile(depth, 50)) if unobs.any() else None,
                                            p75=float(np.nanpercentile(depth, 75)) if unobs.any() else None),
            coverage_profile_vs_inward_mm=dict(bins=bins.tolist(), **prof),
            n_rim_points=int(((lab == b) & rim).sum()), n_rim_points_valid=int(((lab == b) & rim & valid).sum()))
        geo[b] = dict(C=g.C, cov_s=cov_s, unobs=unobs, depth=depth)
        # 그림
        ax.scatter(XZ[::3, 0], XZ[::3, 1], s=0.05, c="0.75")
        I, J = np.nonzero(bands[b]["band"])
        ax.scatter(g.band_xz[~cov_cell, 0], g.band_xz[~cov_cell, 1], s=0.3, c="r")
        ax.scatter(g.C[:, 0], g.C[:, 1], s=1.5, c=np.where(unobs, 1.0, 0.0), cmap="coolwarm", vmin=0, vmax=1)
        ax.set_aspect("equal"); ax.invert_yaxis()
        ax.set_title(f"{BODIES[b][0]}: 윤곽 미관측 {unobs.mean():.1%} (빨강 윤곽), band 셀 관측 {cov_cell.mean():.1%}\n"
                     f"빨간 점 = 관측점 없는 rim band 셀, 회색 = body 관측점 (라벨링 자세)", fontsize=11)
        ax.set_xlabel("X_W (mm)"); ax.set_ylabel("Z_W (mm)")
    plt.tight_layout(); plt.savefig(OUT / "gaps_real.png", dpi=70); plt.close()
    tot_cells = sum(rep[BODIES[b][0]]["band_cells"] for b in HOUSING)
    rep["all_housing"] = dict(band_cell_observed_fraction=float(sum(rep[BODIES[b][0]]["band_cell_observed_fraction"] *
                                                                   rep[BODIES[b][0]]["band_cells"] for b in HOUSING) / tot_cells))
    (OUT / "gaps.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    np.savez_compressed(OUT / "gaps_geom.npz", **{f"{k}_{b}": v for b, d in geo.items() for k, v in d.items()})
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:6000])
    return rep


# ----------------------------------------------------------------------------- 합성 가림 마스크 (실데이터에 적용)
def _seg_obs_frac(obs, i0, n):
    nC = len(obs)
    return float(obs[(i0 + np.arange(n)) % nC].mean())


def build_masks():
    """(S) 호 구간 마스크, (R) 실제 미관측 패턴 이동 마스크(COVER_REAR). 숨김 = 해당 body 의 모든 점(유효/무효, dev/val)."""
    from scipy.spatial import cKDTree
    from scene import transform
    from segment import BODIES
    S, P_raw, T_lab = _base()
    bands = _load_bands()
    G = np.load(OUT / "gaps_geom.npz")
    lab, rim, valid, split = S["label"], S["rim"], S["valid"], S["split"]
    masks, meta = {}, {}
    for b in HOUSING:
        g = BodyGeom(b, bands[b])
        idx_b = np.nonzero(lab == b)[0]
        XZ = transform(T_lab[b], P_raw[idx_b])[:, [0, 2]]
        k, din = g.arc_of(XZ)
        unobs, depth = G[f"unobs_{b}"], G[f"depth_{b}"]
        obs = ~unobs
        ds = g.per / g.nC
        nSEP = int(round(SEP / ds))
        folds = (0, 1) if b == 1 else (0,)
        for L in L_SET:
            nL = int(round(L / ds))
            nLam = int(round(max(L + SEP, 4 * L) / ds))
            for f in folds:
                off = int(round(f * nLam / 2))
                chosen, cur = [], off
                while cur + nL <= off + g.nC:
                    found = None
                    for i in range(cur, cur + max(1, (nLam - nL) // 2) + 1, 2):
                        if i + nL > off + g.nC - (nSEP if chosen else 0):
                            break
                        if _seg_obs_frac(obs, i, nL) >= 0.8:
                            found = i
                            break
                    if found is not None and chosen and (found - (chosen[-1] + nL)) < nSEP:
                        found = None
                    if found is not None:
                        chosen.append(found)
                        cur = found + nLam
                    else:
                        cur += nLam
                if chosen and (chosen[0] + g.nC) - (chosen[-1] + nL) < nSEP and len(chosen) > 1:
                    chosen = chosen[:-1]
                segk = np.zeros(g.nC, bool)
                for i in chosen:
                    segk[(i + np.arange(nL)) % g.nC] = True
                hid = segk[k] & (din <= RIM_W)
                mid = f"S_{BODIES[b][0]}_L{int(L)}_f{f}"
                masks[mid] = idx_b[hid]
                segs = [dict(start_mm=round(i * ds, 2), obs_frac=round(_seg_obs_frac(obs, i, nL), 3)) for i in chosen]
                meta[mid] = dict(body=b, family="S", L=L, fold=f, d_hide=RIM_W, segments=segs,
                                 n_segments=len(chosen), hidden_contour_fraction=float(segk.mean()))
                if b == 1 and f == 0 and L in W_L:  # (W) 깊은 가림: 구간 윤곽선에서 상면 거리 W_D 이내 body 전부 (폭 전체 결측 모사)
                    segw = np.zeros(g.nC, bool)
                    for i in chosen[::2]:  # 구간 하나 건너 하나 (적합점 제거 비율을 현실 수준으로)
                        segw[(i + np.arange(nL)) % g.nC] = True
                    dW, _ = cKDTree(g.C[segw]).query(XZ)
                    mid = f"W_{BODIES[b][0]}_L{int(L)}_f{f}"
                    masks[mid] = idx_b[dW <= W_D]
                    meta[mid] = dict(body=b, family="W", L=L, fold=f, d_hide=f"top-view distance <= {W_D} mm from segment contour",
                                     segments=segs[::2], n_segments=len(chosen[::2]), hidden_contour_fraction=float(segw.mean()))
        if b == 1:  # 실제 미관측 패턴(+그림자 깊이)을 호 방향으로 이동 → 관측된 곳에 같은 모양의 가림
            shifts = np.arange(0, g.nC, 4)
            ov = np.array([(np.roll(unobs, s) & unobs).sum() / unobs.sum() for s in shifts])
            okm = (np.minimum(shifts, g.nC - shifts) >= g.nC // 10)
            order = shifts[okm][np.argsort(ov[okm])]
            pick = []
            for s_ in order:
                if all(min(abs(s_ - p), g.nC - abs(s_ - p)) >= g.nC // 6 for p in pick):
                    pick.append(int(s_))
                if len(pick) == 2:
                    break
            for r_i, s_ in enumerate(pick):
                us, dp = np.roll(unobs, s_), np.roll(np.nan_to_num(depth, nan=0.0), s_)
                hid = us[k] & (din <= np.minimum(dp[k], 6.0))
                mid = f"R_{BODIES[b][0]}_shift{r_i}"
                masks[mid] = idx_b[hid]
                meta[mid] = dict(body=b, family="R", shift_mm=round(s_ * ds, 2), overlap_with_real_unobs=float(ov[shifts == s_][0]),
                                 hidden_contour_fraction=float(us.mean()), d_hide="real per-sample shadow depth (<=6 mm)")
    # 공통 통계 + 숨김 rim 점의 '가장 가까운 남은 dev 적합점' 상면 거리
    dist = {}
    for mid, H in masks.items():
        b = meta[mid]["body"]
        fit_all = np.nonzero((lab == b) & valid & (split == 0))[0]
        keep = np.setdiff1d(fit_all, H)
        Hr = H[rim[H]]
        tr = cKDTree(transform(T_lab[b], P_raw[keep])[:, [0, 2]])
        d, _ = tr.query(transform(T_lab[b], P_raw[Hr])[:, [0, 2]])
        dist[mid] = d
        meta[mid].update(n_hidden=int(len(H)), n_hidden_fit_dev=int(len(fit_all) - len(keep)),
                         hidden_fit_fraction=float(1 - len(keep) / len(fit_all)), n_hidden_rim=int(len(Hr)),
                         n_hidden_rim_valid=int(valid[Hr].sum()),
                         hidden_rim_fraction_of_body_rim=float(len(Hr) / ((lab == b) & rim).sum()),
                         d_fit_top_mm=dict(p50=float(np.median(d)) if len(d) else None, p95=float(np.percentile(d, 95)) if len(d) else None,
                                           max=float(d.max()) if len(d) else None))
    np.savez_compressed(OUT / "masks.npz", **{f"H_{m}": v for m, v in masks.items()}, **{f"D_{m}": v for m, v in dist.items()})
    (OUT / "masks.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))
    for m, v in meta.items():
        print(m, {k: v[k] for k in ("n_segments", "hidden_contour_fraction", "n_hidden_rim_valid", "hidden_fit_fraction", "d_fit_top_mm") if k in v})
    _plot_masks(masks, meta, S, P_raw, T_lab)
    return masks, meta


def _plot_masks(masks, meta, S, P_raw, T_lab):
    from scene import transform
    plt = _plt()
    lab, rim = S["label"], S["rim"]
    ids = list(masks)
    nc = 4
    nr = int(np.ceil(len(ids) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(7 * nc, 3.6 * nr))
    for ax, mid in zip(axs.ravel(), ids):
        b = meta[mid]["body"]
        ib = np.nonzero(lab == b)[0]
        XZ = transform(T_lab[b], P_raw[ib])[:, [0, 2]]
        h = np.isin(ib, masks[mid])
        ax.scatter(XZ[~h, 0][::4], XZ[~h, 1][::4], s=0.05, c="0.75")
        ax.scatter(XZ[h & rim[ib], 0], XZ[h & rim[ib], 1], s=0.2, c="r")
        ax.scatter(XZ[h & ~rim[ib], 0], XZ[h & ~rim[ib], 1], s=0.2, c="orange")
        ax.set_aspect("equal"); ax.invert_yaxis()
        ax.set_title(f"{mid}: 숨김 rim {meta[mid]['n_hidden_rim']}점, 적합점 {meta[mid]['hidden_fit_fraction']:.1%} 제거", fontsize=9)
    for ax in axs.ravel()[len(ids):]:
        ax.axis("off")
    plt.tight_layout(); plt.savefig(OUT / "masks.png", dpi=60); plt.close()


# ----------------------------------------------------------------------------- 적합 (작업자)
_W = {}


def _init_worker():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import round4_Y3
    round4_Y3._patch()  # 동일 수학 속도 패치(SPD SuperLU, V0 basis 캐시)
    from expt import EXP_DIR
    from rigid_experiments import P, PARTS, SETS
    from common import load_pcd
    _W.update(P=P, PARTS=PARTS, SETS=SETS, EXP_DIR=EXP_DIR, P_raw=load_pcd())
    Z = np.load(OUT / "masks.npz")
    _W["masks"] = {k[2:]: Z[k] for k in Z.files if k.startswith("H_")}
    _W["dist"] = {k[2:]: Z[k] for k in Z.files if k.startswith("D_")}
    _W["meta"] = json.loads((OUT / "masks.json").read_text())


def _body(b):
    from nonrigid import DeformableBody
    from segment import BODIES
    return DeformableBody([p for p in _W["PARTS"] if p["name"] in BODIES[b][1]])


def ref_models():
    """전체 dev 데이터 적합(기록된 v3 결과): R12 강체, Y3, N10. {name: (T_b dict, V_b dict | None)}"""
    from expt import EXP_DIR
    out = {}
    for nm, exp in (("rigid", RIGID), ("y3", "Y3_perbody_devsel_trunc"), ("n10", "N10_ffd3d_h5_b1_m100_mu0.05")):
        Tz = np.load(EXP_DIR / exp / "transforms.npz")
        Tb = {b: Tz[f"T_WC_body{b}"] for b in HOUSING}
        Vb = None
        if nm != "rigid":
            Dz = np.load(EXP_DIR / exp / "deformed_vertices.npz")
            Vb = {b: Dz[f"V_body{b}_part0"] for b in HOUSING}  # 하우징 body 는 부품 1개
        out[nm] = (Tb, Vb)
    return out


def rigid_multistart(b, idx):
    """R12 절차 재현 (piecewise_experiments.piecewise_multistart 와 동일 seed·수준·선택), 적합점 idx 만 사용."""
    from icp import MeshTarget, icp
    from piecewise_experiments import dev_objective, perturb
    from rigid_experiments import BSC, P, SCHED, T_JIG
    from scene import transform
    rng = np.random.default_rng(7)
    for _ in range(36 * (b - 1)):  # 앞 body 들의 난수 소비 재현 (18 교란 × normal(3) 2회)
        rng.normal(size=3)
    c = transform(T_JIG, P[idx]).mean(0)
    cands = []
    for rot, tr in ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)):
        for _k in range(1 if rot == 0 else 6):
            T0 = T_JIG if rot == 0 else perturb(T_JIG, c, rot, tr, rng)
            Tb, info = icp(P[idx], MeshTarget(BSC[b]), T0, mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED)
            cands.append(dict(T=Tb, obj=dev_objective(Tb, b, idx), conv=info["converged"], level=(rot, tr)))
    ok = [cd for cd in cands if cd["conv"]] or cands
    best = min(ok, key=lambda cd: cd["obj"])
    return best["T"], dict(converged=bool(best["conv"]), dev_obj=best["obj"], level=best["level"],
                           n_conv=int(sum(cd["conv"] for cd in cands)), n_starts=len(cands))


def _closest_uv(V, T, X):
    import open3d as o3d
    from scene import CadScene
    sc = CadScene([dict(name="body", group="product", vertices=V, triangles=T, face_id=None, surf_type=None)], groups=("product",))
    r = sc.scene.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))
    q = r["points"].numpy().astype(np.float64)
    n = r["primitive_normals"].numpy().astype(np.float64)
    prim = r["primitive_ids"].numpy().astype(np.int64)
    uv = r["primitive_uvs"].numpy().astype(np.float64)
    d = X - q
    return dict(q=q, n=n, prim=prim, uv=uv, p2s=np.linalg.norm(d, axis=1), p2pl=(d * n).sum(1))


def _pred_cam(T_b, V, Tri, prim, uv):
    """재질점(prim, uv)의 변형 위치를 카메라 좌표로: T_b^-1 (Σ bary V)."""
    from nonrigid import surface_points_from_hits
    from scene import inv, transform
    return transform(inv(T_b), surface_points_from_hits(V, Tri, prim, uv))


def eval_holdout(b, T_ho, V_ho, T_ref, V_ref, Tri, V0, H):
    """숨김 점 H: ho/ref 잔차 + 재질점(ref 최근접) 예측 위치 이동(카메라 좌표)."""
    from scene import transform
    P = _W["P"]
    Vr = V0 if V_ref is None else V_ref
    Vh = V0 if V_ho is None else V_ho
    rr = _closest_uv(Vr, Tri, transform(T_ref, P[H]))
    rh = _closest_uv(Vh, Tri, transform(T_ho, P[H]))
    pr = _pred_cam(T_ref, Vr, Tri, rr["prim"], rr["uv"])
    ph = _pred_cam(T_ho, Vh, Tri, rr["prim"], rr["uv"])
    n_cam = rr["n"] @ T_ref[:3, :3]  # R^T n (행벡터)
    D = ph - pr
    out = dict(p2pl_ref=rr["p2pl"], p2s_ref=rr["p2s"], p2pl_ho=rh["p2pl"], p2s_ho=rh["p2s"], dvec=D, dn=(D * n_cam).sum(1))
    if "P_raw" in _W:  # 같은 변환·변형으로 원본(raw) PCD 기준 잔차
        Pr = _W["P_raw"]
        a = _closest_uv(Vr, Tri, transform(T_ref, Pr[H])); c = _closest_uv(Vh, Tri, transform(T_ho, Pr[H]))
        out.update(p2pl_ref_raw=a["p2pl"], p2s_ref_raw=a["p2s"], p2pl_ho_raw=c["p2pl"], p2s_ho_raw=c["p2s"])
    return out


def _stats_pts(p2pl, p2s):
    inl = p2s <= TAU
    a = p2pl[inl]
    return dict(n=int(len(p2pl)), ratio=float(inl.mean()) if len(p2pl) else None,
                rmse_p2pl=float(np.sqrt(np.mean(a ** 2))) if len(a) else None,
                rmse_p2pl_all=float(np.sqrt(np.mean(p2pl ** 2))) if len(p2pl) else None,
                p95_abs_p2pl_all=float(np.percentile(np.abs(p2pl), 95)) if len(p2pl) else None,
                p95_p2s_all=float(np.percentile(p2s, 95)) if len(p2s) else None,
                max_abs_p2pl_all=float(np.abs(p2pl).max()) if len(p2pl) else None,
                max_p2s_all=float(p2s.max()) if len(p2s) else None,
                mean_signed_p2pl_corr=float(a.mean()) if len(a) else None)


def fit_task(task):
    """task = (mask_id, cfg_name). 강체 다중시작 → (cfg 가 y3/n10 이면) FFD3D 비강체 → 평가 저장."""
    mid, cfg_name = task
    f_out = FITS / f"{mid}__{cfg_name}.npz"
    if f_out.exists():
        return mid, cfg_name, "cached"
    from nonrigid import fit_ffd3d, shape_metrics
    from nonrigid_experiments import MAX_DISP, STRAIN_P99
    from scene import transform
    t0 = time.time()
    P, S = _W["P"], _W["SETS"]
    lab, valid, split, rim = S["label"], S["valid"], S["split"], S["rim"]
    meta = _W["meta"][mid] if mid != "NULL" else None
    b = meta["body"] if meta else int(cfg_name.split("_b")[-1])
    H = _W["masks"][mid] if meta else np.zeros(0, int)
    hid = np.zeros(len(P), bool); hid[H] = True
    fit_idx = np.nonzero((lab == b) & valid & (split == 0) & ~hid)[0]
    refs = ref_models()
    base = cfg_name[:-1] if cfg_name in ("y3w", "n10w") else cfg_name
    f_rig = FITS / f"{mid}__rigidcache.json"  # 같은 마스크의 강체 다중시작은 결정적 → 작업 간 공유
    if cfg_name in ("y3w", "n10w"):
        # 'warm' 변형: R12 전체 적합 자세에서 시작한 단일 강체 ICP(같은 basin 유지) 후 비강체 — basin 전환을 배제한 국소 외삽 오차
        from icp import MeshTarget, icp
        from piecewise_experiments import dev_objective
        from rigid_experiments import BSC, SCHED
        T_ho, iw = icp(P[fit_idx], MeshTarget(BSC[b]), refs["rigid"][0][b], mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED)
        rinfo = dict(converged=bool(iw["converged"]), dev_obj=dev_objective(T_ho, b, fit_idx), level="warm_from_R12_full")
    elif f_rig.exists():
        rc = json.loads(f_rig.read_text())
        T_ho, rinfo = np.array(rc["T"]), rc["info"]
    else:
        T_ho, rinfo = rigid_multistart(b, fit_idx)
        if mid != "NULL":
            f_rig.write_text(json.dumps(dict(T=T_ho.tolist(), info=rinfo), default=float))
    db = _body(b)
    Tri, V0 = db.T, db.V0
    out = dict(mask=mid, cfg=cfg_name, body=b, rigid=rinfo, n_fit=int(len(fit_idx)), T_ho=T_ho.tolist())
    if mid == "NULL":
        from icp import pose_diff
        out["null_vs_R12"] = pose_diff(refs["rigid"][0][b], T_ho)
        X = transform(T_ho, P[fit_idx])
        out["null_disp_vs_R12_mm"] = float(np.sqrt(np.mean(np.sum((X - transform(refs["rigid"][0][b], P[fit_idx])) ** 2, 1))))
        (FITS / f"{mid}__{cfg_name}.json").write_text(json.dumps(out, indent=1, default=float))
        return mid, cfg_name, out["null_disp_vs_R12_mm"]
    Hr = H[rim[H]]  # 숨김 rim 점 (유효/무효 모두; 유효 플래그 따로 저장)
    arrays = dict(H=Hr, valid=valid[Hr], split=split[Hr], d_fit=_W["dist"][mid])
    ev = eval_holdout(b, T_ho, None, refs["rigid"][0][b], None, Tri, V0, Hr)
    arrays.update({f"rig_{k}": v for k, v in ev.items()})
    V_ho = None
    if base in ("y3", "n10"):
        cfg = CFG_Y3[b] if base == "y3" else CFG_N10
        X = transform(T_ho, P[fit_idx])
        _, info = fit_ffd3d(db, X, cfg["h"], cfg["lam_b"], cfg["lam_m"], LAM0, d_schedule=SCHED_NR, kernel="tukey", kparam=0.3,
                            conv_disp=CONV_DISP, mu_p2p=MU)
        sm = shape_metrics(db)
        fl = info["history"][-1]
        conv = bool(fl["d_max"] == SCHED_NR[-1][0] and fl["disp_rms"] < CONV_DISP)
        V_ho = db.V.copy()
        # 일반화 간격: body 의 숨기지 않은 val / 적합 dev (product, rim)
        sc = db.scene()
        def _r(idx):
            r = sc.closest(transform(T_ho, P[idx]))
            return _stats_pts(r["p2pl"], r["dist"])
        vi = np.nonzero((lab == b) & valid & (split == 1) & ~hid)[0]
        st_dev, st_val = _r(fit_idx), _r(vi)
        st_dev_rim, st_val_rim = _r(fit_idx[rim[fit_idx]]), _r(vi[rim[vi]])
        gap = st_val["rmse_p2pl"] / st_dev["rmse_p2pl"]
        gap_rim = st_val_rim["rmse_p2pl"] / st_dev_rim["rmse_p2pl"]
        shape_ok = bool(sm["max_disp_mm"] <= MAX_DISP and sm["strain_p99"] <= STRAIN_P99 and sm["flipped_triangles"] == 0)
        out.update(cfg_params=cfg, converged_strict=conv, iterations=info["iterations"], final=fl, shape=sm, shape_ok=shape_ok,
                   gap_val_dev=gap, gap_val_dev_rim=gap_rim, gap_ok=bool(gap <= 1.2 and gap_rim <= 1.2),
                   valid_fit=bool(conv and shape_ok and gap <= 1.2 and gap_rim <= 1.2),
                   retained=dict(dev=st_dev, val=st_val, dev_rim=st_dev_rim, val_rim=st_val_rim))
        ev = eval_holdout(b, T_ho, V_ho, refs[base][0][b], refs[base][1][b], Tri, V0, Hr)
        arrays.update({f"nr_{k}": v for k, v in ev.items()})
    out["time_s"] = time.time() - t0
    np.savez_compressed(f_out, **arrays)
    (FITS / f"{mid}__{cfg_name}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[fit] {mid} {cfg_name} b{b} n_fit={len(fit_idx)} rig_obj={rinfo['dev_obj']:.5f} "
          f"conv={out.get('converged_strict')} shape={out.get('shape_ok')} gap={out.get('gap_val_dev', float('nan')):.3f} "
          f"t={out['time_s']:.0f}s", flush=True)
    return mid, cfg_name, out["time_s"]


def task_list():
    meta = json.loads((OUT / "masks.json").read_text())
    tasks = []
    for mid, m in meta.items():
        b, L = m["body"], m.get("L")
        if b == 1:
            cfgs = ("y3", "n10")
        else:  # 템플: 실제 공백 ≤3.3 mm → N10 은 전 L, Y3(고비용 h=3) 은 L=5 만
            cfgs = ("n10", "y3") if L == 5.0 else ("n10",)
        tasks += [(mid, c) for c in cfgs]
    cost = lambda t: ({"y3": {1: 3, 2: 9, 3: 5}, "n10": {1: 1.2, 2: 0.6, 3: 0.4}}[t[1]][meta[t[0]]["body"]])
    tasks.sort(key=cost, reverse=True)
    return tasks


def task_list_warm():
    """basin 전환이 일어난 마스크(다중시작 강체 vs R12 RMS 이동 > SWITCH_MM)에 대해 warm 비강체 (n10w)."""
    from scene import transform
    from rigid_experiments import DEV, LAB, P
    meta = json.loads((OUT / "masks.json").read_text())
    refs = ref_models()
    tasks = []
    for f in sorted(FITS.glob("*__rigidcache.json")):
        mid = f.name.split("__")[0]
        b = meta[mid]["body"]
        T = np.array(json.loads(f.read_text())["T"])
        idx = DEV[LAB[DEV] == b]
        d = float(np.sqrt(np.mean(np.sum((transform(T, P[idx]) - transform(refs["rigid"][0][b], P[idx])) ** 2, 1))))
        if d > SWITCH_MM:
            tasks += [(mid, "n10w")]  # 시간 제한: N10 만 (전체 적합에서 Y3 와 N10 의 미관측 COVER 예측 차이는 0.015 mm RMS)
    return tasks


def task_list_resume():
    """재개 실행(이전 실행이 네트워크 오류로 중단): 시간 예산 안에서 정보량 순 우선순위. 'rigid' = 강체 다중시작 hold-out 만."""
    C, TL, TR = "COVER_REAR", "TEMPLE_L", "TEMPLE_R"
    t = [(f"R_{C}_shift0", "y3"), (f"R_{C}_shift1", "y3"), (f"R_{C}_shift0", "n10"), (f"R_{C}_shift1", "n10"),
         (f"S_{C}_L40_f0", "y3"), (f"S_{C}_L40_f1", "y3")]
    t += [(f"S_{s}_L{L}_f0", "rigid") for L in (5, 10, 20, 40) for s in (TL, TR)]
    t += [(f"S_{C}_L{L}_f0", "n10") for L in (5, 10, 20, 40)] + [(f"W_{C}_L10_f0", "n10"), (f"W_{C}_L20_f0", "n10")]
    t += [(f"S_{s}_L{L}_f0", "n10") for L in (5, 10) for s in (TL, TR)]
    t += [(f"S_{C}_L{L}_f1", "n10") for L in (5, 10, 20, 40)]
    return [x for x in t if not (FITS / f"{x[0]}__{x[1]}.json").exists()]


def run_fits(nproc, warm=False, resume=False):
    FITS.mkdir(parents=True, exist_ok=True)
    if resume:
        # 중단된 작업이 남긴 json 없는 npz(불완전) 제거 → 재계산
        for f in FITS.glob("*__*.npz"):
            if not f.name.endswith("__rigidwarm.npz") and not f.with_suffix(".json").exists():
                print("remove incomplete", f.name, flush=True); f.unlink()
        tasks = task_list_resume()
    else:
        tasks = task_list_warm() if warm else [("NULL", f"rigid_b{b}") for b in HOUSING] + task_list()
    print("tasks:", tasks, flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(nproc, initializer=_init_worker) as pool:
        for r in pool.imap_unordered(fit_task, tasks):
            print(f"[done {time.time() - t0:.0f}s] {r}", flush=True)


# ----------------------------------------------------------------------------- 분석
DBINS = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 30.0])


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else None


def _shift_stats(D, dn):
    if not len(D):
        return dict(n=0)
    a = np.linalg.norm(D, axis=1)
    t = np.sqrt(np.maximum(a ** 2 - dn ** 2, 0))
    return dict(n=int(len(a)), rms_3d=_rms(a), rms_normal=_rms(dn), rms_tangential=_rms(t), p95_3d=float(np.percentile(a, 95)),
                max_3d=float(a.max()), mean_normal=float(dn.mean()))


def _pt_block(z, pre, sel):
    """pre ∈ {rig_, nr_}: 숨김 점 sel 의 ref/ho 잔차 통계 + 예측 이동."""
    ref = _stats_pts(z[pre + "p2pl_ref"][sel], z[pre + "p2s_ref"][sel])
    ho = _stats_pts(z[pre + "p2pl_ho"][sel], z[pre + "p2s_ho"][sel])
    ex = None
    if ref["rmse_p2pl_all"] is not None:
        ex = float(np.sqrt(max(ho["rmse_p2pl_all"] ** 2 - ref["rmse_p2pl_all"] ** 2, 0.0)))
    out = dict(ref_full=ref, holdout=ho, excess_rmse_all_quadrature=ex, shift=_shift_stats(z[pre + "dvec"][sel], z[pre + "dn"][sel]))
    if pre + "p2pl_ho_raw" in z:  # 같은 변환·변형, 원본 PCD 좌표
        out.update(ref_full_rawpcd=_stats_pts(z[pre + "p2pl_ref_raw"][sel], z[pre + "p2s_ref_raw"][sel]),
                   holdout_rawpcd=_stats_pts(z[pre + "p2pl_ho_raw"][sel], z[pre + "p2s_ho_raw"][sel]))
    return out


def load_fits():
    meta = json.loads((OUT / "masks.json").read_text())
    rows = {}
    for f in sorted(FITS.glob("*.json")):
        if f.name.startswith("NULL") or f.name.endswith("__rigidcache.json"):
            continue
        info = json.loads(f.read_text())
        z = dict(np.load(f.with_suffix(".npz")))
        rows[(info["mask"], info["cfg"])] = (info, z)
    return meta, rows


def _binned(Dfit, D, dn, p2pl_ho, p2s_ho, p2pl_ref, p2s_ref):
    out = []
    for lo, hi in zip(DBINS[:-1], DBINS[1:]):
        m = (Dfit >= lo) & (Dfit < hi)
        if m.sum() < 30:
            out.append(dict(lo=float(lo), hi=float(hi), n=int(m.sum())))
            continue
        out.append(dict(lo=float(lo), hi=float(hi), n=int(m.sum()), **{f"shift_{k}": v for k, v in _shift_stats(D[m], dn[m]).items() if k != "n"},
                        ho=_stats_pts(p2pl_ho[m], p2s_ho[m]), ref=_stats_pts(p2pl_ref[m], p2s_ref[m])))
    return out


def real_unobserved():
    """실제 미관측 rim band 셀: 재질점(상면 raycast), 가장 가까운 관측/적합 점 거리, 전체 적합 모델 간 예측 차이."""
    from scipy.spatial import cKDTree
    from rigid_experiments import P, PARTS, SETS
    from scene import transform
    from segment import BODIES
    _W.update(P=P, PARTS=PARTS, SETS=SETS)
    S_lab = SETS
    from common import load_pcd
    P_raw = load_pcd()
    bands = _load_bands()
    refs = ref_models()
    lab, valid, split = S_lab["label"], S_lab["valid"], S_lab["split"]
    out, arrs = {}, {}
    for b in HOUSING:
        T_lab = S_lab[f"T_body{b}"]
        g = BodyGeom(b, bands[b])
        XZ_all = transform(T_lab, P_raw[lab == b])[:, [0, 2]]
        d_any, _ = cKDTree(XZ_all).query(g.band_xz, distance_upper_bound=COV_R + 1e-9)
        un = ~np.isfinite(d_any)
        cells = g.band_xz[un]
        d_val, _ = cKDTree(transform(T_lab, P_raw[(lab == b) & valid])[:, [0, 2]]).query(cells)
        d_dev, _ = cKDTree(transform(T_lab, P_raw[(lab == b) & valid & (split == 0)])[:, [0, 2]]).query(cells)
        db = _body(b)
        sc = db.scene()
        o = np.c_[cells[:, 0], np.full(len(cells), 100.0), cells[:, 1]]
        r = sc.raycast(o, np.tile([0, -1.0, 0], (len(cells), 1)))
        hit = r["hit"]
        Xm = o[hit] + r["t"][hit, None] * np.array([0, -1.0, 0])
        cu = _closest_uv(db.V0, db.T, Xm)
        pred = {}
        for nm, (Tb, Vb) in refs.items():
            pred[nm] = _pred_cam(Tb[b], db.V0 if Vb is None else Vb[b], db.T, cu["prim"], cu["uv"])
        n_cam = {nm: cu["n"] @ refs[nm][0][b][:3, :3] for nm in refs}  # 강체 자세 기준 법선 (모든 ref 가 R12 자세)
        sp = {}
        for a_, b_ in (("y3", "rigid"), ("n10", "rigid"), ("y3", "n10")):
            D = pred[a_] - pred[b_]
            sp[f"{a_}_vs_{b_}"] = _shift_stats(D, (D * n_cam["rigid"]).sum(1))
        hist = lambda d: [int(((d >= lo) & (d < hi)).sum()) for lo, hi in zip(DBINS[:-1], DBINS[1:])]
        out[BODIES[b][0]] = dict(n_unobserved_cells=int(un.sum()), unobserved_area_mm2=float(un.sum() * RES * RES),
                                 band_area_mm2=float(len(un) * RES * RES), raycast_hit_fraction=float(hit.mean()),
                                 d_nearest_observed_valid_mm=dict(p50=float(np.median(d_val)), p90=float(np.percentile(d_val, 90)),
                                                                  max=float(d_val.max()), hist=hist(d_val)),
                                 d_nearest_dev_fit_mm=dict(p50=float(np.median(d_dev)), p90=float(np.percentile(d_dev, 90)),
                                                           max=float(d_dev.max()), hist=hist(d_dev)),
                                 full_model_spread_at_unobserved=sp)
        arrs[b] = dict(cells=cells, d_val=d_val, d_dev=d_dev, hit=hit,
                       d_y3_rigid=np.linalg.norm(pred["y3"] - pred["rigid"], axis=1))
    return out, arrs


SWITCH_MM = 0.3  # 다중시작 강체 해가 전체 적합(R12)과 body dev 점 RMS 이동 > 0.3 mm 이면 '다른 국소해(basin) 선택'으로 분류


def rigid_switch_and_warm(meta, rows):
    """(a) 마스크별 다중시작 강체 해 vs R12: body dev 점 RMS 이동·자세 차, (b) R12 에서 시작한 단일 ICP(같은 basin 유지) hold-out."""
    from icp import MeshTarget, icp, pose_diff
    from rigid_experiments import BSC, P, PARTS, SCHED, SETS
    from common import load_pcd
    from scene import transform
    _W.update(P=P, PARTS=PARTS, SETS=SETS)
    _W.setdefault("P_raw", load_pcd())
    lab, valid, split, rim = SETS["label"], SETS["valid"], SETS["split"], SETS["rim"]
    refs = ref_models()
    Z = np.load(OUT / "masks.npz")
    out = {}
    for mid in sorted({m for m, c in rows if c in ("y3", "n10", "rigid")}):
        b = meta[mid]["body"]
        info = next(rows[(mid, c)][0] for c in ("y3", "n10", "rigid") if (mid, c) in rows)
        T_ms, T_r = np.array(info["T_ho"]), refs["rigid"][0][b]
        H = Z[f"H_{mid}"]
        hid = np.zeros(len(P), bool); hid[H] = True
        fit_idx = np.nonzero((lab == b) & valid & (split == 0) & ~hid)[0]
        alld = np.nonzero((lab == b) & valid & (split == 0))[0]
        disp = float(np.sqrt(np.mean(np.sum((transform(T_ms, P[alld]) - transform(T_r, P[alld])) ** 2, 1))))
        rot, tr = pose_diff(T_r, T_ms)
        f = FITS / f"{mid}__rigidwarm.npz"
        if f.exists():
            zz = dict(np.load(f))
        else:
            T_w, iw = icp(P[fit_idx], MeshTarget(BSC[b]), T_r, mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED)
            db = _body(b)
            Hr = H[rim[H]]
            ev = eval_holdout(b, T_w, None, T_r, None, db.T, db.V0, Hr)
            zz = dict(T=T_w, conv=np.array(iw["converged"]), valid=valid[Hr], d_fit=Z[f"D_{mid}"], **{f"rigw_{k}": v for k, v in ev.items()})
            np.savez_compressed(f, **zz)
        dw = float(np.sqrt(np.mean(np.sum((transform(zz["T"], P[alld]) - transform(T_r, P[alld])) ** 2, 1))))
        from piecewise_experiments import dev_objective
        warm_obj = dev_objective(zz["T"], b, fit_idx)  # 같은 남은 dev 점 기준 절단 손실 → 다중시작 선택 해와 비교
        out[mid] = dict(multistart_disp_rms_vs_R12_mm=disp, multistart_rot_deg=rot, multistart_trans_mm=tr,
                        multistart_level=info["rigid"]["level"], multistart_dev_obj=info["rigid"]["dev_obj"],
                        switched_basin=bool(disp > SWITCH_MM), warm_disp_rms_vs_R12_mm=dw, warm_converged=bool(zz["conv"]),
                        warm_dev_obj=warm_obj, warm_minus_multistart_obj=float(warm_obj - info["rigid"]["dev_obj"]),
                        # 숨긴 점 포함 전체 dev 점 기준 같은 절단 손실: 전환된 basin 이 전체 데이터에서도 경쟁적인지
                        full_dev_obj_multistart=dev_objective(T_ms, b, alld), full_dev_obj_R12=dev_objective(T_r, b, alld),
                        full_dev_obj_warm=dev_objective(zz["T"], b, alld))
        out[mid]["_warm"] = zz
    return out


def analyze():
    from segment import BODIES
    meta, rows = load_fits()
    sw = rigid_switch_and_warm(meta, rows)
    nulls = {f.stem: json.loads(f.read_text()) for f in FITS.glob("NULL*.json")}
    per_fit, pooled = {}, {}
    valid_tbl = {}
    for (mid, cfg), (info, z) in sorted(rows.items()):
        sel = z["valid"].astype(bool)  # 고정 평가 rim 집합(필터 적용 = valid) 의 숨김 점
        rec = dict(mask=mid, cfg=cfg, body=BODIES[info["body"]][0], family=meta[mid]["family"], L=meta[mid].get("L"),
                   n_fit=info["n_fit"], hidden_fit_fraction=meta[mid]["hidden_fit_fraction"],
                   rigid_converged=info["rigid"]["converged"],
                   rigid=_pt_block(z, "rig_", sel), rigid_unfiltered=_pt_block(z, "rig_", np.ones_like(sel)))
        if cfg in ("y3", "n10", "y3w", "n10w"):
            rec.update(converged_strict=info["converged_strict"], shape_ok=info["shape_ok"], gap_val_dev=info["gap_val_dev"],
                       gap_val_dev_rim=info["gap_val_dev_rim"], valid_fit=info["valid_fit"], shape=info["shape"],
                       nonrigid=_pt_block(z, "nr_", sel), nonrigid_unfiltered=_pt_block(z, "nr_", np.ones_like(sel)),
                       retained=info["retained"])
            valid_tbl[f"{mid}__{cfg}"] = dict(conv=info["converged_strict"], shape_ok=info["shape_ok"],
                                              gap=round(info["gap_val_dev"], 3), gap_rim=round(info["gap_val_dev_rim"], 3),
                                              max_disp=round(info["shape"]["max_disp_mm"], 3), strain_p99=round(info["shape"]["strain_p99"], 4),
                                              flips=info["shape"]["flipped_triangles"], valid=info["valid_fit"])
        rec["rigid_basin_switched"] = sw.get(mid, {}).get("switched_basin")
        per_fit[f"{mid}__{cfg}"] = rec
    # 풀링: (body 그룹, family, L, model) — 유효(수렴·형상) 적합만
    def pool(keyfn, model, noswitch=False):
        acc = {}
        items = list(rows.items())
        if model == "rigid_warm":
            items = [((m, "warm"), (None, sw[m]["_warm"])) for m in sw]
        for (mid, cfg), (info, z) in items:
            if noswitch and sw.get(mid, {}).get("switched_basin", False):
                continue
            if model == "rigid_warm":
                pre = "rigw_"
            elif model == "rigid":
                if cfg != next(c for c in ("y3", "n10", "rigid") if (mid, c) in rows):  # 강체 다중시작 결과는 cfg 무관(같은 캐시)
                    continue
                pre = "rig_"
            else:
                if cfg != model or not info["valid_fit"]:
                    continue
                pre = "nr_"
            k = keyfn(mid)
            if k is None:
                continue
            sel = z["valid"].astype(bool)
            NM = ("dvec", "dn", "p2pl_ho", "p2s_ho", "p2pl_ref", "p2s_ref", "p2pl_ho_raw", "p2s_ho_raw", "p2pl_ref_raw", "p2s_ref_raw")
            a = acc.setdefault(k, {n: [] for n in NM + ("d_fit",)})
            for n in NM:
                a[n].append(z[pre + n][sel])
            a["d_fit"].append(z["d_fit"][sel])
        res = {}
        for k, a in acc.items():
            a = {n: np.concatenate(v) for n, v in a.items()}
            res[k] = dict(ref_full=_stats_pts(a["p2pl_ref"], a["p2s_ref"]), holdout=_stats_pts(a["p2pl_ho"], a["p2s_ho"]),
                          ref_full_rawpcd=_stats_pts(a["p2pl_ref_raw"], a["p2s_ref_raw"]),
                          holdout_rawpcd=_stats_pts(a["p2pl_ho_raw"], a["p2s_ho_raw"]), n_masks=None,
                          shift=_shift_stats(a["dvec"], a["dn"]),
                          binned=_binned(a["d_fit"], a["dvec"], a["dn"], a["p2pl_ho"], a["p2s_ho"], a["p2pl_ref"], a["p2s_ref"]))
            r_, h_ = res[k]["ref_full"]["rmse_p2pl_all"], res[k]["holdout"]["rmse_p2pl_all"]
            res[k]["excess_rmse_all_quadrature"] = float(np.sqrt(max(h_ ** 2 - r_ ** 2, 0))) if r_ is not None else None
        return res
    grp = lambda mid: "COVER_REAR" if meta[mid]["body"] == 1 else "TEMPLES"
    for model in ("rigid", "rigid_warm", "y3", "n10", "y3w", "n10w"):
        pooled[model] = {}
        for sfx, ns in (("", False), ("_noswitch", True)):
            pooled[model]["by_family_L" + sfx] = {"|".join(map(str, k)): v for k, v in
                                                  pool(lambda m: (grp(m), meta[m]["family"], meta[m].get("L") or "real-shift"), model, ns).items()}
            pooled[model]["by_group" + sfx] = pool(lambda m: grp(m), model, ns)
            pooled[model]["by_group_family" + sfx] = {"|".join(k): v for k, v in pool(lambda m: (grp(m), meta[m]["family"]), model, ns).items()}
    # 실제 미관측 rim 과 전이
    real, real_arr = real_unobserved()
    transfer = {}
    for b in HOUSING:
        nm = BODIES[b][0]
        gname = "COVER_REAR" if b == 1 else "TEMPLES"
        for model, gkey in [(m, k) for m in ("rigid", "rigid_warm", "y3", "n10", "y3w", "n10w") for k in ("by_group", "by_group_noswitch")]:
            pg = pooled[model][gkey].get(gname)
            if pg is None:
                continue
            bins = pg["binned"]
            for dkey, darr in (("to_observed", real_arr[b]["d_val"]), ("to_dev_fit", real_arr[b]["d_dev"])):
                w, s3, sn, rh, rr, cov = [], [], [], [], [], 0
                for bi, (lo, hi) in enumerate(zip(DBINS[:-1], DBINS[1:])):
                    n = int(((darr >= lo) & (darr < hi)).sum())
                    if n == 0:
                        continue
                    # 해당 거리 구간 hold-out 통계가 없으면(표본<30) 가장 가까운 더 먼 구간 사용 (보수적)
                    j = bi
                    while j < len(bins) and "shift_rms_3d" not in bins[j]:
                        j += 1
                    if j >= len(bins):
                        j = max(i for i in range(len(bins)) if "shift_rms_3d" in bins[i])
                    else:
                        cov += n
                    w.append(n); s3.append(bins[j]["shift_rms_3d"]); sn.append(bins[j]["shift_rms_normal"])
                    rh.append(bins[j]["ho"]["rmse_p2pl_all"]); rr.append(bins[j]["ref"]["rmse_p2pl_all"])
                w = np.array(w, float) / np.sum(w)
                q = lambda v: float(np.sqrt(np.sum(w * np.square(v))))
                transfer[f"{nm}|{model}{'' if gkey == 'by_group' else '|noswitch'}|{dkey}"] = dict(expected_shift_rms_3d=q(s3), expected_shift_rms_normal=q(sn),
                                                        expected_residual_rms_all_holdout=q(rh), expected_residual_rms_all_if_observed=q(rr),
                                                        fraction_cells_with_direct_bin=float(cov / len(darr)),
                                                        n_cells=int(len(darr)))
    # 자연 hold-out: 전체 적합(Y3/N10/R12)의 val rim 점, 가장 가까운 dev 점 거리별
    natural = natural_holdout()
    summ = dict(note="합성 가림 마스크(실데이터) hold-out 진단. 주 실험 아님(expt.record 미사용). 평가점(고정 평가 집합) 수정 없음, "
                     "숨김 점은 적합에서만 제외. 지표: holdout = 숨긴 관측 rim 점(필터 적용 rim∧valid, dev+val)의 잔차 / ref_full = "
                     "같은 점의 전체 dev 적합(R12/Y3/N10 기록값) 잔차 / shift = 재질점 예측 위치 이동(카메라 좌표, ho − full).",
                null_rigid_reproduction={k: v.get("null_disp_vs_R12_mm") for k, v in nulls.items()},
                rigid_basin={m: {k: v for k, v in d.items() if k != "_warm"} for m, d in sw.items()},
                validity=valid_tbl, pooled=pooled, real_unobserved=real, transfer_to_real_unobserved=transfer,
                natural_holdout_val=natural, per_fit=per_fit)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=float))
    _plots(summ, meta, rows, real_arr)
    return summ


def natural_holdout():
    """기록된 전체 적합의 val rim(valid) 점 잔차를 '가장 가까운 dev 점까지 상면 거리' 별로 (체커보드 분할 = 자연 hold-out)."""
    from scipy.spatial import cKDTree
    from common import load_pcd
    from evaluate import load_sets
    from expt import EXP_DIR
    from scene import transform
    S = load_sets(); P_raw = load_pcd()
    lab, valid, split, rim = S["label"], S["valid"], S["split"], S["rim"]
    out = {}
    for nm, exp in (("rigid", RIGID), ("y3", "Y3_perbody_devsel_trunc"), ("n10", "N10_ffd3d_h5_b1_m100_mu0.05")):
        Z = np.load(EXP_DIR / exp / "residuals.npz")
        idx, p2pl, p2s = Z["idx"], Z["p2pl"].astype(float), Z["p2s"].astype(float)
        pos = np.full(len(lab), -1); pos[idx] = np.arange(len(idx))
        for grpn, bs in (("COVER_REAR", (1,)), ("TEMPLES", (2, 3))):
            D, A, B = [], [], []
            for b in bs:
                T = S[f"T_body{b}"]
                dv = np.nonzero((lab == b) & valid & (split == 0))[0]
                vv = np.nonzero((lab == b) & valid & (split == 1) & rim)[0]
                d, _ = cKDTree(transform(T, P_raw[dv])[:, [0, 2]]).query(transform(T, P_raw[vv])[:, [0, 2]])
                D.append(d); A.append(p2pl[pos[vv]]); B.append(p2s[pos[vv]])
            D, A, B = map(np.concatenate, (D, A, B))
            rows = []
            for lo, hi in zip(DBINS[:-1], DBINS[1:]):
                m = (D >= lo) & (D < hi)
                if m.sum() >= 30:
                    rows.append(dict(lo=float(lo), hi=float(hi), **_stats_pts(A[m], B[m])))
            out[f"{nm}|{grpn}"] = rows
    return out


def _plots(summ, meta, rows, real_arr):
    plt = _plt()
    from segment import BODIES
    cols = {"rigid": "#7f7f7f", "rigid_warm": "#2ca02c", "y3": "#d62728", "n10": "#1f77b4", "n10w": "#9467bd"}
    # (1) 구간 길이별
    fig, axs = plt.subplots(2, 3, figsize=(21, 10))
    for ci, (gname, fams) in enumerate((("COVER_REAR", ("S", "W")), ("TEMPLES", ("S",)))):
        for fam in fams:
            ax_r, ax_s = axs[0, ci if fam == "S" else 2], axs[1, ci if fam == "S" else 2]
            for model in ("rigid", "rigid_warm", "y3", "n10", "n10w"):
                bf = summ["pooled"][model]["by_family_L"]
                bfn = summ["pooled"][model].get("by_family_L_noswitch", {})
                Ls = sorted({meta[m]["L"] for m in meta if meta[m]["family"] == fam and (meta[m]["body"] == 1) == (gname == "COVER_REAR")})
                xs, yh, yr, ys, yp = [], [], [], [], []
                for L in Ls:
                    k = f"{gname}|{fam}|{L}"
                    if k in bf:
                        xs.append(L); yh.append(bf[k]["holdout"]["rmse_p2pl_all"]); yr.append(bf[k]["ref_full"]["rmse_p2pl_all"])
                        ys.append(bf[k]["shift"]["rms_3d"]); yp.append(bf[k]["shift"]["p95_3d"])
                if not xs:
                    continue
                ax_r.plot(xs, yh, "o-", color=cols[model], label=f"{model} hold-out")
                ax_r.plot(xs, yr, "s--", color=cols[model], alpha=0.6, label=f"{model} 전체 적합(관측 시)")
                ax_s.plot(xs, ys, "o-", color=cols[model], label=f"{model} RMS |Δ|")
                ax_s.plot(xs, yp, "^:", color=cols[model], alpha=0.7, label=f"{model} p95 |Δ|")
                xn = [L for L in Ls if f"{gname}|{fam}|{L}" in bfn]
                if model in ("rigid", "y3", "n10") and xn:
                    ax_s.plot(xn, [bfn[f"{gname}|{fam}|{L}"]["shift"]["rms_3d"] for L in xn], "x-.", color=cols[model], alpha=0.8,
                              label=f"{model} RMS |Δ| (basin 전환 마스크 제외)")
            ax_r.set_title(f"{gname} {fam}-마스크: 숨긴 rim 점 p2pl RMSE (임계 없음)"); ax_r.set_xlabel("숨김 구간 길이 L (mm)")
            ax_s.set_title(f"{gname} {fam}-마스크: 예측 위치 이동 (hold-out − 전체)"); ax_s.set_xlabel("숨김 구간 길이 L (mm)")
            ax_r.set_ylabel("mm"); ax_s.set_ylabel("mm"); ax_r.legend(fontsize=8); ax_s.legend(fontsize=8)
            ax_r.grid(alpha=0.3); ax_s.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "fig1_error_vs_L.png", dpi=70); plt.close()
    # (2) 거리별
    fig, axs = plt.subplots(1, 3, figsize=(22, 6.5))
    for gi, gname in enumerate(("COVER_REAR", "TEMPLES")):
        ax = axs[gi]
        for model in ("rigid", "rigid_warm", "y3", "n10"):
            pg = summ["pooled"][model]["by_group"].get(gname)
            if not pg:
                continue
            bb = [x for x in pg["binned"] if "shift_rms_3d" in x]
            xc = [(x["lo"] + x["hi"]) / 2 for x in bb]
            ax.plot(xc, [x["shift_rms_3d"] for x in bb], "o-", color=cols[model], label=f"{model} 예측 이동 RMS |Δ|")
            ax.plot(xc, [x["ho"]["rmse_p2pl_all"] for x in bb], "s--", color=cols[model], alpha=0.6, label=f"{model} hold-out 잔차 RMSE")
            nat = summ["natural_holdout_val"].get(f"{model}|{gname}", [])
            ax.plot([(x["lo"] + x["hi"]) / 2 for x in nat], [x["rmse_p2pl_all"] for x in nat], "x:", color=cols[model], alpha=0.6,
                    label=f"{model} 자연 hold-out(val, 전체 적합)")
        ax.set_xscale("symlog", linthresh=1); ax.set_xlabel("가장 가까운 적합(dev) 점까지 상면 거리 (mm)"); ax.set_ylabel("mm")
        ax.set_title(f"{gname}: 오차 vs 적합 데이터까지 거리 (모든 마스크 풀링)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    ax = axs[2]
    for b in HOUSING:
        d = real_arr[b]["d_val"]
        ax.hist(np.clip(d, 0, 29.9), bins=DBINS, histtype="step", lw=2, label=f"{BODIES[b][0]} ({len(d)} 셀)", density=True)
    ax.set_xscale("symlog", linthresh=1); ax.set_title("실제 미관측 rim band 셀: 가장 가까운 관측(valid) 점까지 상면 거리")
    ax.legend(); ax.set_xlabel("mm")
    plt.tight_layout(); plt.savefig(OUT / "fig2_error_vs_distance.png", dpi=70); plt.close()
    # (3) COVER_REAR 실제 미관측 셀의 Y3−R12 예측 차이 + R 마스크 예측 이동 지도
    fig, axs = plt.subplots(3, 1, figsize=(18, 15))
    ra = real_arr[1]
    c = ra["cells"][ra["hit"]]
    s = axs[0].scatter(c[:, 0], c[:, 1], c=ra["d_y3_rigid"], s=0.5, cmap="viridis", vmin=0, vmax=0.3)
    plt.colorbar(s, ax=axs[0], label="|Y3 − R12| 예측 위치 차이 (mm)")
    axs[0].set_title("COVER_REAR 실제 미관측 rim band: 전체 적합 Y3 vs 강체 R12 예측 위치 차이"); axs[0].set_aspect("equal"); axs[0].invert_yaxis()
    from common import load_pcd
    from evaluate import load_sets
    from scene import transform
    S = load_sets(); P_raw = load_pcd()
    pan2 = next(((m, c) for m, c in (("R_COVER_REAR_shift1", "y3w"), ("R_COVER_REAR_shift1", "n10w")) if (m, c) in rows), ("R_COVER_REAR_shift1", "y3"))
    for ax, (mid, cfg) in zip(axs[1:], (("R_COVER_REAR_shift0", "y3"), pan2)):
        if (mid, cfg) not in rows:
            ax.axis("off"); continue
        info, z = rows[(mid, cfg)]
        X = transform(S["T_body1"], P_raw[z["H"]])
        a = np.linalg.norm(z["nr_dvec"], axis=1)
        s = ax.scatter(X[:, 0], X[:, 2], c=a, s=0.6, cmap="magma", vmin=0, vmax=0.3)
        plt.colorbar(s, ax=ax, label="|Δ| (mm)")
        ax.set_title(f"{mid} / {cfg}: 숨긴 rim 재질점 예측 이동 |hold-out − 전체| (RMS {_rms(a):.3f} mm, valid_fit={info.get('valid_fit')})")
        ax.set_aspect("equal"); ax.invert_yaxis()
    plt.tight_layout(); plt.savefig(OUT / "fig3_cover_maps.png", dpi=70); plt.close()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("gaps", "all"):
        gaps()
    if cmd in ("masks", "all"):
        build_masks()
    if cmd in ("fit", "all"):
        run_fits(int(os.environ.get("Z4_NPROC", "6")))
    if cmd in ("analyze", "all"):
        analyze()
    if cmd == "fitwarm":
        run_fits(int(os.environ.get("Z4_NPROC", "6")), warm=True)
    if cmd == "fitresume":
        run_fits(int(os.environ.get("Z4_NPROC", "4")), resume=True)
    if cmd == "one":  # 단일 작업 시험: one <mask_id> <cfg>
        _init_worker(); print(fit_task((sys.argv[2], sys.argv[3])))
