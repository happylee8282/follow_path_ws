"""diag_projector_shadow — CAD + 프로젝터 기하로 '빛이 닿지 않는 표면'을 예측해, 그림자 경계 부유점·스커트 점이
프로젝터 그림자 안에서 만들어진 점인지 확인한다 (1단계 타당성 확인, 진단 전용).

가설 (2026-10-28 검토): 프로젝터 빛이 닿지 않은 픽셀을 카메라 처리(Hole Repair 등)가 옆 제품 면을 연장해 채웠다.
  그렇다면 부유점·스커트 점은 'CAD 표면에 프로젝터 빛이 닿지 않는 픽셀'(또는 그 1 px 이웃)에 있어야 한다.

방법
  1. 카메라 렌더: 픽셀 → 광선 4차 다항식(측정 점에서 적합)으로 모든 픽셀(빈 픽셀 포함)의 광선을 만들고, 지그·자석(T_jig)과
     제품 body 1–5(R12 자세)를 카메라 좌표로 옮긴 한 장면에 raycast → 표면점 X, 법선 N, 렌더 라벨.
  2. 프로젝터 가시성: 표면점에서 프로젝터 중심 p_C(카메라 좌표)로 광선을 쏴서 가려지거나(occluded), 표면이 프로젝터를
     등지면(N·L ≤ 0) '빛이 닿지 않음(unlit)'.
  3. 프로젝터 위치 p_C 추정: 관측된 빈 픽셀 지도와 예측 unlit 지도의 F1 을 최대화하는 좌표 하강(시작 (112, 0, 0) mm,
     Zivid 2+ M60 기선 추정치). 잔차는 쓰지 않는다. v4 에서 맞춘 p_C 를 v6 에 그대로 적용(같은 카메라 가정, 이전 검증).
  4. 대상 점(공식 R12 잔차, 위치 추정에는 쓰지 않음): 제품 평가점(LAB≥1·VALID) 중 비대응(p2s > 0.3) 이면서
     - 스커트: 그 픽셀의 CAD 렌더가 자기 body 가 아님 (광선이 제품 CAD 를 지나지 않음)
     - 그림자 경계 부유점: 렌더가 자기 body, 측정이 CAD 보다 카메라 쪽, 빈 픽셀에서 3 px 이내 (edge_analysis_v4 정의)
  5. 채움 확인: 예측 unlit 픽셀 중 측정값이 있는 비율과, 그 측정값이 CAD 와 맞지 않는(광선 방향 > 0.3 mm) 비율.

사전 고정 판정 기준 (결과를 보기 전에 고정, 임계값은 사용자가 정하지 않아 제안값 0.70 을 잠정 적용 — 최종 판단은 사용자)
  G1: v4·v6 모두에서 대상 점의 ≥ 70 % 가 예측 unlit 픽셀(1 px 허용)에 있다. v6 는 v4 에서 맞춘 p_C 로 판정.
  G2: v4·v6 모두에서 예측 unlit(1 px 허용)으로 표시되는 제품 평가점의 비대응률 ≥ 50 % (W1 CAD-free 무효 영역은 23 %).
  보고 전용: 프로젝터 −x 가정과의 F1 비교, v4·v6 각각 맞춘 p_C 차이, CAD-free 띠(빈 픽셀 3 px) 대비 비교, body·val 분해.

원칙: 읽기 전용(원본·기존 결과 수정 없음, expt.record 미호출). 출력은 results/f007_diag/projector_shadow/ 에만 쓴다.
사용 (src 에서):
  SG_SERIES=v4 ../.venv/bin/python diag_projector_shadow.py prep
  SG_SERIES=v6 ../.venv/bin/python diag_projector_shadow.py prep
  SG_SERIES=v4 ../.venv/bin/python diag_projector_shadow.py run      # CAD 메쉬 캐시는 f001_v4 (v6 공유)
  SG_SERIES=v4 ../.venv/bin/python diag_projector_shadow.py plot
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import open3d as o3d
from scipy import ndimage

from common import RESULTS, SERIES, save_json

OUT = RESULTS / "f007_diag" / "projector_shadow"
R12 = "R12_piecewise_tukey_multistart"
TAU = 0.3
P0 = np.array([112.0, 0.0, 0.0])        # 프로젝터 중심 초기값 (카메라 좌표, mm)
ROI_PX = 60                              # 제품 렌더 실루엣에서 이 거리(px) 안을 위치 추정 ROI 로 쓴다
FIT_SAMPLES = 250_000
EPS = 0.03                               # 그림자 광선 시작 오프셋 (mm)
GRAZE_COS = 0.2                          # 보고 전용: 프로젝터 입사각 cos < 0.2 (> 78°)
CRIT = dict(tolerance_px=1, G1_target_recall_min=0.70, G2_flagged_noncorr_rate_min=0.50,
            projector_for_gate="v4 에서 맞춘 p_C 를 두 촬영에 모두 적용",
            note="임계값은 사용자가 정하지 않아 제안값을 잠정 적용. 최종 판단은 사용자")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def _poly(r, c, H, W, deg=4):
    rn = (np.asarray(r, float) - H / 2) / (H / 2)
    cn = (np.asarray(c, float) - W / 2) / (W / 2)
    return np.stack([rn ** p * cn ** q for p in range(deg + 1) for q in range(deg + 1 - p)], 1)


# ============================================================================ prep (시리즈별)
def prep():
    from common import load_pcd, verify_inputs
    from evaluate import load_sets
    from expt import EXP_DIR
    from pixgrid import pixel_grid
    assert SERIES in ("v4", "v6")
    vin = verify_inputs()
    P = load_pcd()
    row, col, gi = pixel_grid(P)
    H, W = gi["n_rows"], gi["n_cols"]
    S = load_sets()
    Rz = np.load(EXP_DIR / R12 / "residuals.npz")
    Tz = np.load(EXP_DIR / R12 / "transforms.npz")
    u, v = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
    A = _poly(row, col, H, W)
    cu = np.linalg.lstsq(A, u, rcond=None)[0]
    cv = np.linalg.lstsq(A, v, rcond=None)[0]
    ray_resid = dict(u_px_rms=float(np.sqrt(np.mean(((A @ cu - u) / gi["pitch_u_rad"]) ** 2))),
                     u_px_max=float(np.abs((A @ cu - u) / gi["pitch_u_rad"]).max()),
                     v_px_rms=float(np.sqrt(np.mean(((A @ cv - v) / gi["pitch_v_rad"]) ** 2))),
                     v_px_max=float(np.abs((A @ cv - v) / gi["pitch_v_rad"]).max()))
    rr, cc = np.mgrid[0:H, 0:W]
    B = _poly(rr.ravel(), cc.ravel(), H, W)
    D = np.c_[B @ cu, B @ cv, np.ones(H * W)]
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    out = OUT / SERIES
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "prep.npz", H=H, W=W, row=row, col=col, P=P.astype(np.float32), D=D.astype(np.float32),
                        label=S["label"], valid=S["valid"], split=S["split"], rim=S["rim"], T_jig=S["T_jig"],
                        **{f"T_body{b}": Tz[f"T_WC_body{b}"] for b in range(1, 6)},
                        r_idx=Rz["idx"], r_p2s=Rz["p2s"], r_p2pl=Rz["p2pl"],
                        info=json.dumps(dict(series=SERIES, inputs=vin, pixel_grid=gi, ray_fit=ray_resid,
                                             pose=R12, residuals=f"experiments_{SERIES}/{R12}/residuals.npz")))
    log(SERIES, "prep", H, W, ray_resid)


# ============================================================================ 장면·렌더
class CamScene:
    """한 촬영의 카메라 좌표계로 옮긴 CAD 장면 (지그·자석 = T_jig, 제품 body = R12)."""

    def __init__(self, parts, Z):
        from scene import _tmesh, inv
        from segment import BODIES
        name2b = {n: b for b, (_, ns) in BODIES.items() for n in ns}
        self.scene = o3d.t.geometry.RaycastingScene()
        lut = {}
        for p in parts:
            if p["group"] in ("jig", "magnet"):
                code, T = (0 if p["group"] == "jig" else 6), Z["T_jig"]
            elif p["name"] in name2b:
                code = name2b[p["name"]]
                T = Z[f"T_body{code}"]
            else:
                continue
            Ti = inv(T)
            V = p["vertices"] @ Ti[:3, :3].T + Ti[:3, 3]
            lut[self.scene.add_triangles(_tmesh(V, p["triangles"]))] = code
        self.lut = np.full(max(lut) + 2, -1)
        for g, c in lut.items():
            self.lut[g] = c

    def cast(self, o, d):
        r = self.scene.cast_rays(o3d.core.Tensor(np.c_[o, d].astype(np.float32)))
        t = r["t_hit"].numpy().astype(np.float64)
        g = r["geometry_ids"].numpy().astype(np.int64)
        code = np.where(np.isfinite(t), self.lut[np.clip(g, 0, len(self.lut) - 1)], -1)
        return t, code, r["primitive_normals"].numpy().astype(np.float64)


def load_series(s, parts):
    Z = dict(np.load(OUT / s / "prep.npz"))
    H, W = int(Z["H"]), int(Z["W"])
    row, col, P = Z["row"], Z["col"], Z["P"].astype(np.float64)

    def img(v, fill, dt):
        A = np.full((H, W), fill, dt)
        A[row, col] = v
        return A
    cs = CamScene(parts, Z)
    D = Z["D"].astype(np.float64)
    t, code, N = cs.cast(np.zeros_like(D), D)
    N *= -np.sign((N * D).sum(1))[:, None]           # 카메라 쪽을 향하게
    X = t[:, None] * D
    MEAS = img(True, False, bool)
    Zm = img(P[:, 2], np.nan, float)
    INSET = np.zeros((H, W), bool)
    P2S = np.full((H, W), np.nan)
    ri = Z["r_idx"]
    INSET[row[ri], col[ri]] = True
    P2S[row[ri], col[ri]] = Z["r_p2s"]
    d = dict(s=s, H=H, W=W, cs=cs, D=D, t=t, code=code.reshape(H, W), N=N, X=X, MEAS=MEAS, Zm=Zm, INSET=INSET, P2S=P2S,
             LAB=img(Z["label"], -3, np.int64), SPL=img(Z["split"], -1, np.int64), RIM=img(Z["rim"], False, bool),
             ZC=np.where(np.isfinite(t), t * D[:, 2], np.nan).reshape(H, W),
             RAYN=(1.0 / D[:, 2]).reshape(H, W), info=json.loads(str(Z["info"])))
    hit = np.isfinite(t).reshape(H, W)
    prod = np.isin(d["code"], (1, 2, 3, 4, 5))
    d["HIT"] = hit
    d["ROI"] = ndimage.binary_dilation(prod, iterations=ROI_PX) & hit
    log(s, "render", dict(H=H, W=W, hit=int(hit.sum()), roi=int(d["ROI"].sum()),
                          render_label_agree_inset=float(np.mean(d["code"][INSET] == d["LAB"][INSET]))))
    return d


def unlit(d, pC, flat_idx):
    """flat_idx 픽셀(렌더 적중)의 프로젝터 가시성: (unlit, cos_proj)."""
    X, N = d["X"][flat_idx], d["N"][flat_idx]
    L = pC[None, :] - X
    dist = np.linalg.norm(L, axis=1)
    Lh = L / dist[:, None]
    cosp = (N * Lh).sum(1)
    th, _, _ = d["cs"].cast(X + EPS * Lh + 0.01 * N, Lh)
    occ = th < dist - 2 * EPS
    return (cosp <= 0) | occ, cosp, occ


def f1_score(pred, obs):
    tp = np.sum(pred & obs)
    return float(2 * tp / max(pred.sum() + obs.sum(), 1)), dict(tp=int(tp), pred=int(pred.sum()), obs=int(obs.sum()))


def fit_projector(d, rng):
    roi = np.flatnonzero(d["ROI"].ravel())
    if len(roi) > FIT_SAMPLES:
        roi = np.sort(rng.choice(roi, FIT_SAMPLES, replace=False))
    obs = ~d["MEAS"].ravel()[roi]
    cache = {}

    def f(p):
        k = tuple(np.round(p, 3))
        if k not in cache:
            cache[k] = f1_score(unlit(d, np.asarray(p, float), roi)[0], obs)[0]
        return cache[k]

    side = {f"x={x:+g}": f(np.array([x, 0.0, 0.0])) for x in (-112.0, 40.0, 70.0, 112.0, 150.0, 200.0)}
    p = P0.copy()
    best = f(p)
    for step in (16.0, 8.0, 4.0, 2.0, 1.0):
        improved = True
        while improved:
            improved = False
            for ax in range(3):
                for sg in (1, -1):
                    q = p.copy()
                    q[ax] += sg * step
                    fq = f(q)
                    if fq > best + 1e-6:
                        p, best, improved = q, fq, True
    # 국소 민감도: 최적점에서 축별 ±5 mm
    sens = {f"{'xyz'[ax]}{sg * 5:+d}": f(p + sg * 5.0 * np.eye(3)[ax]) - best for ax in range(3) for sg in (1, -1)}
    log(d["s"], "projector fit", p.tolist(), round(best, 4), "evals", len(cache))
    return dict(p_C=p.tolist(), f1_fit_sample=best, n_evals=len(cache), side_scan_f1=side, local_sensitivity_df1=sens,
                n_fit_pixels=int(len(roi)), obs_empty_frac=float(obs.mean()))


# ============================================================================ 평가
def frac(m, sel):
    n = int(sel.sum())
    return dict(n=n, frac=float(m[sel].mean()) if n else float("nan"))


def evaluate(d, pC):
    H, W = d["H"], d["W"]
    idx = np.flatnonzero(d["HIT"].ravel())
    ul, cosp, occ = unlit(d, pC, idx)
    UL = np.zeros(H * W, bool)
    UL[idx] = ul
    UL = UL.reshape(H, W)
    COSP = np.full(H * W, np.nan)
    COSP[idx] = cosp
    COSP = COSP.reshape(H, W)
    OCC = np.zeros(H * W, bool)
    OCC[idx] = occ
    OCC = OCC.reshape(H, W)
    GR = UL | (COSP < GRAZE_COS)
    k8 = np.ones((3, 3), bool)
    ULd = {0: UL, 1: ndimage.binary_dilation(UL, k8), 2: ndimage.binary_dilation(UL, k8, iterations=2)}
    MEAS, INSET, P2S, LAB, LR = d["MEAS"], d["INSET"], d["P2S"], d["LAB"], d["code"]
    NC = INSET & (P2S > TAU)
    CORR = INSET & ~NC
    d_miss = ndimage.distance_transform_edt(MEAS)        # 측정 픽셀 → 최근접 빈 픽셀 (인접 = 1)
    above = d["Zm"] < d["ZC"]                             # 측정이 CAD 보다 카메라 쪽
    SKIRT = INSET & (LR != LAB)
    FLOAT = NC & (LR == LAB) & above & (d_miss <= 3.5)
    TARGET = (SKIRT & NC) | FLOAT
    BAND = INSET & (d_miss <= 3.5)                        # CAD-free 비교 띠
    res = dict(p_C=list(map(float, pC)))
    # 관측 빈 픽셀 지도와 일치 (ROI 전체)
    roi = d["ROI"]
    res["empty_map_f1_roi"], res["empty_map_counts"] = f1_score(UL[roi], ~MEAS[roi])
    res["empty_map_f1_roi_graze"], _ = f1_score(GR[roi], ~MEAS[roi])
    res["empty_frac"] = dict(unlit=frac(~MEAS, roi & UL), lit=frac(~MEAS, roi & ~UL))
    for sub, m in (("all", np.ones((H, W), bool)), ("val", d["SPL"] == 1)):
        r = {}
        for k in (0, 1, 2):
            U = ULd[k]
            r[f"tol{k}px"] = dict(
                recall_target=frac(U, TARGET & m), recall_skirt_nc=frac(U, SKIRT & NC & m), recall_float=frac(U, FLOAT & m),
                share_of_all_noncorr=frac(U, NC & m), corr_flagged_frac=frac(U, CORR & m),
                flagged_noncorr_rate=frac(NC, INSET & U & m))
        r["graze_tol1px"] = dict(recall_target=frac(ndimage.binary_dilation(GR, k8), TARGET & m),
                                 flagged_noncorr_rate=frac(NC, INSET & ndimage.binary_dilation(GR, k8) & m))
        r["cadfree_band_3px"] = dict(n=int((BAND & m).sum()), noncorr_rate=frac(NC, BAND & m),
                                     share_of_all_noncorr=frac(BAND, NC & m), recall_skirt_nc=frac(BAND, SKIRT & NC & m))
        r["counts"] = dict(inset=int((INSET & m).sum()), noncorr=int((NC & m).sum()), target=int((TARGET & m).sum()),
                           skirt_nc=int((SKIRT & NC & m).sum()), float=int((FLOAT & m).sum()),
                           skirt_all=int((SKIRT & m).sum()))
        res[sub] = r
    # body 별 (all, 1 px)
    res["by_body_tol1px"] = {str(b): dict(target=frac(ULd[1], TARGET & (LAB == b)),
                                          flagged_noncorr_rate=frac(NC, INSET & ULd[1] & (LAB == b)))
                             for b in range(1, 6)}
    # 채움 확인: 예측 unlit 픽셀 안쪽 깊이(px)별 측정 비율·CAD 불일치 비율
    depth_in = ndimage.distance_transform_edt(UL)        # unlit 픽셀 → 최근접 lit 픽셀 거리 (경계 = 1)
    incons = MEAS & (np.abs(d["Zm"] - d["ZC"]) * d["RAYN"] > TAU)
    fill = {}
    for name, lo, hi in (("1", 0.5, 1.5), ("2", 1.5, 2.5), ("3", 2.5, 3.5), ("4-6", 3.5, 6.5), ("7+", 6.5, 1e9)):
        sel = roi & UL & (depth_in > lo) & (depth_in <= hi)
        fill[name] = dict(n=int(sel.sum()), measured_frac=frac(MEAS, sel)["frac"],
                          inconsistent_frac_of_measured=frac(incons, sel & MEAS)["frac"],
                          above_frac_of_inconsistent=frac(above, sel & incons)["frac"])
    lit = roi & ~UL
    fill["lit_reference"] = dict(n=int(lit.sum()), measured_frac=frac(MEAS, lit)["frac"],
                                 inconsistent_frac_of_measured=frac(incons, lit & MEAS)["frac"])
    res["fill_check_roi"] = fill
    res["unlit_cause_roi"] = dict(occluded=int((roi & OCC).sum()), backfacing=int((roi & UL & ~OCC).sum()))
    maps = dict(UL=UL, COSP=COSP.astype(np.float32), TARGET=TARGET, NC=NC, MEAS=MEAS, INSET=INSET, SKIRT=SKIRT, FLOAT=FLOAT)
    return res, maps


def run():
    from cad_io import load_cached
    from scene import CAD_CACHE
    assert CAD_CACHE.name == "f001_v4", CAD_CACHE
    parts = load_cached(CAD_CACHE)
    rng = np.random.default_rng(20261028)
    S = {s: load_series(s, parts) for s in ("v4", "v6")}
    fits = {s: fit_projector(S[s], rng) for s in ("v4", "v6")}
    pv4 = np.array(fits["v4"]["p_C"])
    pv6 = np.array(fits["v6"]["p_C"])
    out = dict(crit=CRIT, method=__doc__.split("사전 고정")[0].strip(), fits=fits,
               p_C_difference_mm=float(np.linalg.norm(pv4 - pv6)),
               inputs={s: S[s]["info"] for s in S}, eval={})
    for s in ("v4", "v6"):
        r_gate, maps = evaluate(S[s], pv4)
        out["eval"][f"{s}@p_v4"] = r_gate
        np.savez_compressed(OUT / s / "maps_p_v4.npz", **maps)
        if s == "v6":
            out["eval"]["v6@p_v6"] = evaluate(S[s], pv6)[0]
        out["eval"][f"{s}@p0_112"] = {k: v for k, v in evaluate(S[s], P0)[0].items() if k in ("empty_map_f1_roi", "all", "p_C")}
        log(s, "eval done")
    g1 = {s: out["eval"][f"{s}@p_v4"]["all"]["tol1px"]["recall_target"]["frac"] for s in ("v4", "v6")}
    g2 = {s: out["eval"][f"{s}@p_v4"]["all"]["tol1px"]["flagged_noncorr_rate"]["frac"] for s in ("v4", "v6")}
    out["gate"] = dict(G1_target_recall=g1, G1_pass=bool(all(v >= CRIT["G1_target_recall_min"] for v in g1.values())),
                       G2_flagged_noncorr_rate=g2, G2_pass=bool(all(v >= CRIT["G2_flagged_noncorr_rate_min"] for v in g2.values())))
    out["gate"]["proceed_to_step2"] = bool(out["gate"]["G1_pass"] and out["gate"]["G2_pass"])
    save_json(out, OUT / "summary.json")
    log("gate", json.dumps(out["gate"], ensure_ascii=False))


# ============================================================================ 그림
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    R = json.load(open(OUT / "summary.json"))
    fig, axes = plt.subplots(2, 2, figsize=(17, 15))
    for i, s in enumerate(("v4", "v6")):
        M = dict(np.load(OUT / s / "maps_p_v4.npz"))
        H, W = M["UL"].shape
        base = np.ones((H, W, 3)) * 0.93
        base[~M["MEAS"]] = (0.15, 0.15, 0.15)
        base[M["INSET"]] = (0.78, 0.84, 0.93)
        base[M["UL"] & M["MEAS"]] = (0.55, 0.85, 0.95)
        base[M["UL"] & ~M["MEAS"]] = (0.05, 0.35, 0.55)
        base[M["NC"]] = (1.0, 0.65, 0.2)
        base[M["TARGET"]] = (0.85, 0.0, 0.0)
        # 대상 점이 가장 많은 창 (자동)
        wh, ww = (140, 200) if s == "v4" else (170, 240)
        cnt = ndimage.uniform_filter(M["TARGET"].astype(float), size=(wh, ww), mode="constant")
        r0, c0 = np.unravel_index(np.argmax(cnt), cnt.shape)
        r0, c0 = int(np.clip(r0 - wh // 2, 0, H - wh)), int(np.clip(c0 - ww // 2, 0, W - ww))
        ax = axes[i, 0]
        ax.imshow(base, interpolation="nearest")
        ax.add_patch(plt.Rectangle((c0, r0), ww, wh, fill=False, ec="m", lw=2))
        e = R["eval"][f"{s}@p_v4"]
        t1 = e["all"]["tol1px"]
        ax.set_title(f"{s}: 대상 점(빨강) {t1['recall_target']['n']}개 중 예측 그림자(1 px) 안 {t1['recall_target']['frac']:.0%}\n"
                     f"예측 그림자로 표시된 제품 점의 비대응률 {t1['flagged_noncorr_rate']['frac']:.0%}, "
                     f"빈 픽셀 지도 F1 {e['empty_map_f1_roi']:.2f}", fontsize=12)
        ax.axis("off")
        ax2 = axes[i, 1]
        ax2.imshow(base[r0:r0 + wh, c0:c0 + ww], interpolation="nearest", extent=(c0 - .5, c0 + ww - .5, r0 + wh - .5, r0 - .5))
        ax2.contour(np.arange(c0, c0 + ww), np.arange(r0, r0 + wh), M["UL"][r0:r0 + wh, c0:c0 + ww].astype(float), [0.5],
                    colors="c", linewidths=1.2)
        ax2.set_title(f"{s} 확대 (자홍 상자): 하늘색 선 = CAD 로 예측한 프로젝터 그림자 경계", fontsize=12)
        ax2.set_xlabel("열 u (px)")
        ax2.set_ylabel("행 v (px)")
    from matplotlib.patches import Patch
    leg = [Patch(color=(0.15, 0.15, 0.15), label="빈 픽셀 (예측 그림자 밖)"), Patch(color=(0.05, 0.35, 0.55), label="빈 픽셀 (예측 그림자 안)"),
           Patch(color=(0.55, 0.85, 0.95), label="측정 있음, 예측 그림자 안"), Patch(color=(0.78, 0.84, 0.93), label="제품 평가점"),
           Patch(color=(1.0, 0.65, 0.2), label="비대응 제품점 (기타)"), Patch(color=(0.85, 0.0, 0.0), label="대상: 스커트·그림자 경계 부유점")]
    fig.legend(handles=leg, loc="lower center", ncol=3, fontsize=12, frameon=False)
    p = R["fits"]["v4"]["p_C"]
    fig.suptitle(f"CAD + 프로젝터 그림자 예측 (프로젝터 p_C = ({p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f}) mm, v4 빈 픽셀 지도로 추정, v6 에 그대로 적용)",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(OUT / "fig1_shadow_maps.png", dpi=110)
    # 그림 2: 채움 확인
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for s, c in (("v4", "C0"), ("v6", "C3")):
        F = R["eval"][f"{s}@p_v4"]["fill_check_roi"]
        ks = ["1", "2", "3", "4-6", "7+"]
        ax[0].plot(ks, [F[k]["measured_frac"] for k in ks], "o-", c=c, label=s)
        ax[0].axhline(F["lit_reference"]["measured_frac"], c=c, ls=":", lw=1)
        ax[1].plot(ks, [F[k]["inconsistent_frac_of_measured"] for k in ks], "o-", c=c, label=s)
        ax[1].axhline(F["lit_reference"]["inconsistent_frac_of_measured"], c=c, ls=":", lw=1)
    ax[0].set_title("예측 그림자 안 픽셀 중 측정값이 있는 비율\n(점선 = 빛이 닿는 영역)")
    ax[1].set_title("그중 CAD 와 맞지 않는(광선 방향 > 0.3 mm) 비율\n(점선 = 빛이 닿는 영역)")
    for a in ax:
        a.set_xlabel("예측 그림자 경계에서 안쪽 깊이 (px)")
        a.set_ylim(0, 1)
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_fill_check.png", dpi=110)
    log("plot ok")


# ============================================================================ 사후 진단 (판정 후 추가, 판정에는 쓰지 않음)
def posthoc():
    """설명되지 않은 대상 점의 위치, 예측 그림자로 설명되지 않는 빈 픽셀의 분포."""
    from cad_io import load_cached
    from scene import CAD_CACHE
    parts = load_cached(CAD_CACHE)
    k8 = np.ones((3, 3), bool)
    out = {}
    for s in ("v4", "v6"):
        d = load_series(s, parts)
        M = dict(np.load(OUT / s / "maps_p_v4.npz"))
        UL, MEAS, NC = M["UL"], M["MEAS"], M["NC"]
        ULd = ndimage.binary_dilation(UL, k8)
        _, (ir, ic) = ndimage.distance_transform_edt(MEAS, return_indices=True)
        dUL = ndimage.distance_transform_edt(~UL)
        lab, n = ndimage.label(~MEAS)
        ulfrac = np.r_[0.0, ndimage.mean(UL.astype(float), lab, np.arange(1, n + 1))]

        def where(mk):
            r, c = np.nonzero(mk)
            nr, nc = ir[r, c], ic[r, c]
            du, dv = nc - c, nr - r
            dirn = np.where(np.abs(du) >= np.abs(dv), np.where(du < 0, "-u", "+u"), np.where(dv < 0, "-v", "+v"))
            return dict(n=int(len(r)),
                        nearest_empty_component_unlit_frac0=float(np.mean(ulfrac[lab[nr, nc]] == 0)),
                        nearest_empty_component_mostly_unlit=float(np.mean(ulfrac[lab[nr, nc]] > 0.5)),
                        dist_to_unlit_px={f"<={k}": float(np.mean(dUL[r, c] <= k)) for k in (2, 3, 5, 10)},
                        dir_to_nearest_empty={k: float(np.mean(dirn == k)) for k in ("+u", "-u", "+v", "-v")})
        o = dict(float_unexplained=where(M["FLOAT"] & ~ULd), float_explained=where(M["FLOAT"] & ULd),
                 skirt_nc_unexplained=where(M["SKIRT"] & NC & ~ULd), skirt_nc_explained=where(M["SKIRT"] & NC & ULd))
        code, roi = d["code"], d["ROI"]
        prod = np.isin(code, (1, 2, 3, 4, 5))
        dprod, (pr, pc) = ndimage.distance_transform_edt(~prod, return_indices=True)
        for name, mk in (("empty_pred_lit", roi & ~UL & ~MEAS), ("empty_pred_unlit", roi & UL & ~MEAS)):
            r, c = np.nonzero(mk & ~prod)
            du, dv = pc[r, c] - c, pr[r, c] - r
            side = np.where(np.abs(du) >= np.abs(dv), np.where(du > 0, "pixel_on_-u_of_product", "pixel_on_+u_of_product"), "pixel_on_v_side")
            o[name] = dict(n=int(mk.sum()), render={k: float(np.mean(np.isin(code[mk], v))) for k, v in
                                                     (("jig", (0,)), ("magnet", (6,)), ("product", (1, 2, 3, 4, 5)))},
                           nonproduct_dist_to_product_px_median=float(np.median(dprod[r, c])) if len(r) else float("nan"),
                           nonproduct_side={k: float(np.mean(side == k)) for k in
                                            ("pixel_on_-u_of_product", "pixel_on_+u_of_product", "pixel_on_v_side")})
        out[s] = o
    save_json(dict(note="사후 진단(판정 후 추가). 판정 기준·결과에는 쓰지 않는다.", **out), OUT / "posthoc.json")
    log(json.dumps(out, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    {"prep": prep, "run": run, "plot": plot, "posthoc": posthoc}[sys.argv[1]]()
