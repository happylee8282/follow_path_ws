"""F007 경계(모서리) 전처리 공통 평가 틀 — v4(1028_1 CAD + 기존 PCD), v5(1028_1 CAD + median7 PCD).

원칙 (사전 고정)
  - 후보 알고리즘은 **CAD·라벨·정합 자세를 쓰지 않는다.** 쓸 수 있는 입력은 get_inputs() 가 주는 PCD 좌표·카메라 픽셀 격자·
    센서 유효 마스크(PCD 만으로 결정)뿐이다. 평가 전용 배열(라벨, 분할, 렌더 참값)은 prep() 의 eval_* 키로만 접근한다.
  - 점을 지우지 않는다. 고정 평가 집합(점 인덱스)은 그대로이며, 후보는 각 점 좌표를 (보통 카메라 광선 방향으로) 옮길 수만 있다.
    새로 채운 점(빈 픽셀 추정)은 별도 배열(P_add)로만 저장하고 정합 적합 구속에만 쓸 수 있으며 고정 지표에는 들어가지 않는다.
  - 채택 판정은 CRIT(아래) 로 한다. val 은 선택에 쓰지 않는다(dev 로 선택, val 은 보고).
평가
  eval_synth  : [SYNTHETIC] CAD 를 같은 픽셀 격자에 렌더한 참 깊이 + 센서 순방향 모델(잡음·분리형 평활 커널·깊이 단차 혼합,
                실측과 같은 빈 픽셀) → 후보 적용 → 참 표면 대비 법선 오차 (경계 거리 구간별). 후보가 CAD 를 모르므로 누설 없음.
  eval_fixed  : 실측, 기준 자세(R12 강체 / Y3 비강체) 고정 → 고정 평가 집합 지표 (제품·테두리 × all/dev/val, 경계 구간)
  eval_jig    : 실측 지그 (지그 CAD 의 카운터보어·홀·각인 단차 에지) — 에지 보존(상단 높이 손실·하단 메움), 잔차
  refit       : 후보 PCD 로 실제 재정합 (R12 설정 다중 시작 강체 → 시리즈 Y3 선택 설정 비강체) → expt.record (E_<name>_*)
사용 (src 에서): SG_SERIES=v4|v5 [SG_PCD_FILTER=guided1.0 (v4 기준 입력)] ../.venv/bin/python edge_harness.py prep|baseline
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from common import PCD_SHA256, RESULTS, ROOT, SERIES, load_pcd, rdir, save_json
from pixgrid import pixel_grid

assert SERIES in ("v4", "v5"), "edge_harness: SG_SERIES=v4|v5"
OUTROOT = RESULTS / "edge_prep" / SERIES
OUTROOT.mkdir(parents=True, exist_ok=True)
INPUT_FILTER = {"v4": "guided1.0", "v5": ""}[SERIES]  # 각 시리즈의 기준 입력 (v4: v3 사용자 결정 guided1.0, v5: 원본)
R12 = "R12_piecewise_tukey_multistart"
Y3 = "Y3_perbody_devsel_trunc"
TAU = 0.3
# 경계 거리 구간 (mm): v5 는 점 간격 0.73 mm(기존의 3.5배)
DBINS = {"v4": (0.0, 0.5, 1.0, 2.0, 4.0, np.inf), "v5": (0.0, 0.75, 1.5, 3.0, 6.0, np.inf)}[SERIES]
BAND_MM = {"v4": 2.0, "v5": 3.0}[SERIES]
KERN5_V4 = np.array([0.18, 0.21, 0.22, 0.21, 0.18])  # diag_spectral 지문 (기존 PCD)
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# 사전 선언 채택 기준 (결과를 보기 전에 고정)
CRIT = dict(
    synth_band_rms_ratio_max=0.90,         # 합성: 경계 band(< BAND_MM) 참 대비 법선 RMS 가 입력의 90 % 이하 (제품, 측정조건 SBN)
    synth_any_bin_worse_max=0.002,         # 합성: 어떤 경계 거리 구간도 입력보다 +0.002 mm 초과 악화 금지 (제품·지그)
    synth_interior_worse_max=0.001,        # 합성: 내부(≥ 마지막 구간) 악화 ≤ +0.001 mm
    synth_clean_band_bias_max=0.010,       # 합성 S0(잡음·블러 없음): 후보 적용 후 band RMS ≤ 0.010 mm (형상 편향 없음)
    jig_edge_change_max=0.02,              # 실측 지그: CAD 단차 에지 상단 높이 손실·하단 메움 변화 ≤ 0.02 mm
    jig_band_rms_worse_max=0.002,          # 실측 지그: 단차 에지 band 잔차 RMS 악화 ≤ +0.002 mm
    select_on="dev",                       # 실측: 후보 간 선택은 product dev 절단 손실, val 은 보고 전용
)
# 2026-10-28 개정 (후보 결과를 보기 전에 고정; 근거 results/edge_prep/v4/analysis/{README,design}.md):
#   - 합성 순방향을 에지 보존 KERN5 로 교체(SE/SEN), 그림자측 인공물 생성 조건 SENA 추가.
#   - 무결함 합성에 없는 결함을 겨냥하는 후보는 '개선'을 그 결함이 있는 조건에서, '무해'를 나머지 조건에서 판정한다.
#   - 후보 유형별 적용 (cand_class):
CRIT_V2 = dict(
    common=dict(band_ratio_max=0.90, bin_worse_max=0.002, interior_worse_max=0.001,
                real_dev_loss_must_decrease=True, jig_edge_change_max=0.02, jig_band_rms_worse_max=0.002),
    # 일반 좌표 보정: S0 무편향, SEN 개선, SEN·SENA 무해
    nondeblur=dict(target="SEN", clean_cond="S0", clean_band_max=0.010, nonharm_conds=("SEN", "SENA"), jig_one_sided=False),
    # 면내 디블러(E2/E3): SE 복원(≤0.010 & ≤0.8×입력), S0 가드 ≤0.015, SEN 개선·무해, 지그는 악화 방향만
    deblur=dict(target="SEN", clean_cond="SE", clean_band_max=0.010, clean_ratio_max=0.8, s0_guard=0.015,
                nonharm_conds=("SEN",), jig_one_sided=True),
    # 그림자측 경험 보정(E4): S0 이동 0, SENA 개선·무해, body 그룹 교차검증(후보 스크립트)
    empirical_shadow=dict(target="SENA", s0_moves_zero=True, nonharm_conds=("SENA",), jig_one_sided=False),
    # 단차 외곽 융기 경험 보정(E1): 합성 판정 면제(원인 미확인 편향은 합성에 없음), S0 이동 0, 4 mm 밖 이동 0,
    # body 그룹 교차검증·지그·dev 개선 필요, 채택은 사용자 결정 (실제 형상 편차를 가릴 위험)
    empirical_lift=dict(target=None, s0_moves_zero=True, nonharm_conds=(), max_reach_mm=4.0, needs_user_decision=True,
                        jig_one_sided=False),
)


# ============================================================================ 입력 (후보 알고리즘용: CAD-free)
def _filter_path(name):
    for d in (RESULTS / f"f002_{SERIES}", RESULTS / "f002_v3"):
        f = d / f"pcd_{name}.npz"
        if f.exists():
            return f
    raise FileNotFoundError(name)


def load_input_points():
    if not INPUT_FILTER:
        return load_pcd()
    d = np.load(_filter_path(INPUT_FILTER))
    assert str(d["source_sha256"]) == PCD_SHA256
    return d["P"].astype(np.float64)


def get_inputs():
    """후보 알고리즘이 쓸 수 있는 전부: PCD(원본·기준 입력), 픽셀 격자, 센서 유효 마스크(PCD-only, SOR+radius)."""
    D = _prep_load()
    return {k: D[k] for k in ("P_raw", "P_in", "row", "col", "H", "W", "IDX", "Zraw", "Zin", "VALID", "pitch_u", "pitch_v",
                              "RAYN", "pixel_mm")}


# ============================================================================ prep (캐시)
def prep():
    from cad_io import load_cached
    from evaluate import load_sets
    from expt import EXP_DIR
    from scene import CAD_CACHE, CadScene
    from segment import BODIES
    P_raw = load_pcd()
    P_in = load_input_points()
    S = load_sets()
    row, col, ginfo = pixel_grid(P_raw)
    H, W = ginfo["n_rows"], ginfo["n_cols"]
    IDX = np.full((H, W), -1, np.int64)
    IDX[row, col] = np.arange(len(P_raw))
    img = lambda v, fill=np.nan, dt=float: _img(H, W, row, col, v, fill, dt)
    Zraw, Zin = img(P_raw[:, 2]), img(P_in[:, 2])
    VALID = img(S["valid"], False, bool)
    LAB = img(S["label"], -3, np.int64)
    SPL = img(S["split"], -1, np.int64)
    RIM = img(S["rim"], False, bool)
    RAYN = img(np.linalg.norm(P_raw, axis=1) / P_raw[:, 2], 1.0)
    pixel_mm = float(np.median(P_raw[:, 2]) * ginfo["pitch_u_rad"])
    # 평가용 경계 거리 (Z1 정의: 빈 픽셀 ∪ 라벨 경계 픽셀(양쪽)), mm
    miss = IDX < 0
    bnd = miss.copy()
    for ax in (0, 1):
        a = [slice(None)] * 2; b = [slice(None)] * 2
        a[ax] = slice(0, -1); b[ax] = slice(1, None)
        la, lb = LAB[tuple(a)], LAB[tuple(b)]
        dd = (la != lb) & (la != -3) & (lb != -3)
        bnd[tuple(a)] |= dd
        bnd[tuple(b)] |= dd
    samp = (ginfo["pitch_v_rad"], ginfo["pitch_u_rad"])
    DB = ndimage.distance_transform_edt(~bnd, sampling=samp) * np.where(np.isfinite(Zraw), Zraw, np.nanmedian(Zraw))
    # CAD 렌더 참값 (같은 픽셀 광선; 지그·마그넷 = T_jig, body = R12) — [SYNTHETIC]·지그 평가 전용
    parts = load_cached(CAD_CACHE)
    Tz = np.load(EXP_DIR / R12 / "transforms.npz")
    pm = IDX >= 0
    Dr = P_raw[IDX[pm]] / np.linalg.norm(P_raw[IDX[pm]], axis=1, keepdims=True)
    scenes = [(0, CadScene(parts, groups=("jig",)), S["T_jig"]), (6, CadScene(parts, groups=("magnet",)), S["T_jig"])]
    scenes += [(b, CadScene(parts, groups=("product",), names=ns), Tz[f"T_WC_body{b}"]) for b, (_, ns) in BODIES.items()]
    t = np.full(len(Dr), np.inf); labr = np.full(len(Dr), -1); Nc = np.zeros((len(Dr), 3))
    for code, sc, T in scenes:
        R = T[:3, :3]
        r = sc.raycast(np.tile(T[:3, 3], (len(Dr), 1)), Dr @ R.T)
        bt = r["hit"] & (r["t"] < t)
        t[bt] = r["t"][bt]; labr[bt] = code; Nc[bt] = r["n"][bt] @ R
    Nc *= -np.sign((Nc * Dr).sum(1))[:, None]
    ZC = np.full((H, W), np.nan); ZC[pm] = np.where(np.isfinite(t), t * Dr[:, 2], np.nan)
    LR = np.full((H, W), -1); LR[pm] = labr
    COS = np.zeros((H, W)); COS[pm] = np.abs((Nc * Dr).sum(1))
    # 지그 CAD 단차 에지 지도 (렌더 깊이에서 이웃 간 |Δz| > 0.3 mm 인 지그 픽셀) — 에지 보존 평가용
    jig = LR == 0
    step = np.zeros((H, W), bool)
    for di, dj in NB8:
        Zn = _shift(ZC, di, dj, np.nan)
        step |= jig & np.isfinite(Zn) & (np.abs(Zn - ZC) > 0.3)
    Edist = ndimage.distance_transform_edt(~step, sampling=samp) * np.where(np.isfinite(ZC), ZC, np.nanmedian(ZC))
    # 에지 주변 상/하: 3 px 안 렌더 깊이 최솟값보다 0.3 mm 이상 깊으면 하단
    zmin3 = ndimage.minimum_filter(np.where(np.isfinite(ZC), ZC, np.inf), size=7)
    top_cad = (ZC - zmin3) < 0.3
    np.savez_compressed(OUTROOT / "prep.npz", P_raw=P_raw, P_in=P_in, row=row, col=col, H=H, W=W, IDX=IDX, Zraw=Zraw, Zin=Zin,
                        VALID=VALID, pitch_u=ginfo["pitch_u_rad"], pitch_v=ginfo["pitch_v_rad"], RAYN=RAYN, pixel_mm=pixel_mm,
                        eval_LAB=LAB, eval_SPL=SPL, eval_RIM=RIM, eval_DB=DB, eval_ZC=ZC, eval_LR=LR, eval_COS=COS,
                        eval_Edist=Edist, eval_top_cad=top_cad)
    rep = dict(series=SERIES, input_filter=INPUT_FILTER or "raw", pixel_grid=ginfo, pixel_mm=pixel_mm,
               render_label_agreement_product=float(np.mean(LR[pm & (LAB >= 1)] == LAB[pm & (LAB >= 1)])),
               jig_step_pixels=int(step.sum()), boundary_band_mm=BAND_MM, dbins=list(DBINS[:-1]))
    save_json(rep, OUTROOT / "prep.json")
    print(json.dumps(rep, indent=1, default=float))


_CACHE = {}


def _prep_load():
    if "D" not in _CACHE:
        z = np.load(OUTROOT / "prep.npz")
        _CACHE["D"] = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    return _CACHE["D"]


def _img(H, W, row, col, v, fill=np.nan, dt=float):
    A = np.full((H, W), fill, dt)
    A[row, col] = v
    return A


def _shift(A, di, dj, fill):
    out = np.full_like(A, fill)
    H, W = A.shape[:2]
    out[max(0, -di):H - max(0, di), max(0, -dj):W - max(0, dj)] = A[max(0, di):H - max(0, -di), max(0, dj):W - max(0, -dj)]
    return out


def points_from_depth(Z_new, P_base=None):
    """깊이 영상 → 점 (같은 인덱스, 카메라 광선 방향 이동): P' = P · z'/z. NaN 이면 원래 점 유지."""
    D = _prep_load()
    P = (D["P_in"] if P_base is None else P_base).copy()
    pm = D["IDX"] >= 0
    ii = D["IDX"][pm]
    zn, zo = Z_new[pm], P[ii, 2]
    ok = np.isfinite(zn)
    P[ii[ok]] = P[ii[ok]] * (zn[ok] / zo[ok])[:, None]
    return P


# ============================================================================ 합성 순방향 모델
def kernel():
    f = OUTROOT / "kernel.json"
    if f.exists():
        k = np.array(json.loads(f.read_text())["kernel"], float)
    else:
        k = KERN5_V4.copy()
    return k / k.sum()


def blur_sep(Z, M, k):
    """[SYNTHETIC] 분리형 선형 평활 (유효 픽셀 정규화). 깊이 단차를 넘어 섞임(혼합 픽셀), 빈 픽셀은 제외."""
    zr = np.nanmedian(Z[M])
    A = np.where(M, Z - zr, 0.0)
    g = M.astype(float)
    for ax in (0, 1):
        A = ndimage.convolve1d(A, k, axis=ax, mode="constant")
        g = ndimage.convolve1d(g, k, axis=ax, mode="constant")
    return np.where(M, A / np.maximum(g, 1e-12) + zr, np.nan)


def blur_ea(Z, M, k, thr=0.5):
    """[SYNTHETIC] 에지 보존 분리형 평활 (edge_analysis_v4.blur_ea 와 동일): 커널 k, 중심과 |Δz| ≥ thr 인 이웃 제외.
    실측 검증(results/edge_prep/v4/analysis/README.md 3): 카메라 평활은 1 mm 이상 단차를 넘어 섞지 않는다 — 혼합 폭 실측 0.78 px,
    무블러+잡음 0.79 px, 선형 KERN5 3.23 px, 에지 보존 KERN5+잡음 0.59 px. 재정렬 ESF RMS: 선형 KERN5 0.146, 에지 보존 0.049."""
    A = np.where(M, Z, np.nan)
    H, W = A.shape
    r = len(k) // 2
    for ax in (0, 1):
        num = np.zeros((H, W))
        den = np.zeros((H, W))
        for j, w in zip(range(-r, r + 1), k):
            Zs = _shift(A, j if ax == 0 else 0, j if ax == 1 else 0, np.nan)
            ok = np.isfinite(Zs) & np.isfinite(A) & (np.abs(Zs - A) < thr)
            num += w * np.where(ok, Zs, 0.0)
            den += w * ok
        A = np.where(M & (den > 0), num / np.maximum(den, 1e-12), np.nan)
    return A


def masked_gauss(A, M, sig_px):
    num = ndimage.gaussian_filter(np.where(M, A, 0.0), sig_px, mode="constant")
    den = ndimage.gaussian_filter(M.astype(float), sig_px, mode="constant")
    return np.where(M, num / np.maximum(den, 1e-9), np.nan)


class Synth:
    """[SYNTHETIC] 참 = CAD 가시 표면 렌더 깊이 (실측과 같은 빈 픽셀). 측정 = 참 (+ 잡음) → 분리형 평활 커널.
    잡음 크기는 실측 잔차의 고역(σ=3 mm) 법선 RMS 와 같도록 맞춘다 (제품·지그 별)."""

    def __init__(self, seed=5):
        D = _prep_load()
        rng = np.random.default_rng(seed)
        ZC, LR, LAB = D["eval_ZC"], D["eval_LR"], D["eval_LAB"]
        self.D = D
        self.M = np.isfinite(D["Zraw"]) & np.isfinite(ZC)
        self.Ztrue = np.where(self.M, ZC, np.nan)
        self.k = kernel()
        cos = np.maximum(D["eval_COS"], 0.3)
        sig = 3.0 / D["pixel_mm"]
        rt = (D["Zraw"] - ZC) * D["RAYN"]
        stats, hp = {}, np.full(ZC.shape, np.nan)
        for nm, codes in (("product", (1, 2, 3, 4, 5)), ("jig", (0,))):
            Mm = self.M & np.isin(LR, codes) & (LR == LAB) & D["VALID"] & (np.abs(rt * D["eval_COS"]) <= TAU)
            for c in codes:
                Mb = Mm & (LR == c)
                if Mb.any():
                    hp[Mb] = (rt - masked_gauss(np.nan_to_num(rt), Mb, sig))[Mb]
            stats[nm] = float(np.sqrt(np.nanmean((hp[Mm] * D["eval_COS"][Mm]) ** 2)))
        wn = ndimage.gaussian_filter(rng.normal(size=ZC.shape), 1.0)
        nb = blur_ea(wn, self.M, self.k, thr=np.inf)  # 잡음 자체는 단차 없음 → 면내 평활과 같음
        noise_n = np.zeros(ZC.shape)
        for nm, codes in (("product", (1, 2, 3, 4, 5)), ("jig", (0,))):
            Mm = self.M & np.isin(LR, codes)
            hpn = np.full(ZC.shape, np.nan)
            for c in codes:
                Mb = Mm & (LR == c)
                if Mb.any():
                    hpn[Mb] = (nb - masked_gauss(np.nan_to_num(nb), Mb, sig))[Mb]
            noise_n[Mm] = wn[Mm] * stats[nm] / np.sqrt(np.nanmean(hpn[Mm] ** 2))
        self.noise_z = noise_n / cos / D["RAYN"]
        self.info = dict(real_hp3mm_normal_rms=stats, kernel=self.k.tolist(), seed=seed)

    def measure(self, cond="SEN"):
        """측정 조건 (2026-10-28 실측 분석·설계로 확정, results/edge_prep/v4/analysis/{README,design}.md):
          S0  : 참 그대로 (형상 무편향 귀무 시험)
          SE  : 에지 보존 KERN5 평활, 무잡음 (= 이전 SB) — 디블러 후보의 귀무·복원 시험
          SEN : 잡음 + 에지 보존 KERN5 (= 이전 SBN, 기본) — 실측과 같은 혼합 폭(0.59–0.79 px)
          SENA: SEN + 그림자측 인공물 생성 모델 (sena_model.npz 가 있을 때; senamodel 모듈이 만든다)
          SBlin / SBNlin: 이전 선형 평활(단차를 넘어 섞음, 실측보다 혼합 약 4배 과대) — 스트레스 보고 전용, 판정 제외
        반환: 깊이 영상(빈 픽셀 NaN)."""
        cond = {"SB": "SE", "SBN": "SEN", "SB_lin": "SBlin", "SBN_lin": "SBNlin"}.get(cond, cond)
        if cond == "S0":
            return self.Ztrue.copy()
        if cond == "SE":
            return blur_ea(self.Ztrue, self.M, self.k)
        if cond == "SEN":
            return blur_ea(self.Ztrue + self.noise_z, self.M, self.k)
        if cond == "SENA":
            f = OUTROOT / "sena_model.npz"
            if not f.exists():
                raise FileNotFoundError("SENA 생성 모델 없음: results/edge_prep/<series>/sena_model.npz")
            A = np.load(f)["A_add"]  # 참 깊이에 더할 인공물 (깊이 mm, 빈 픽셀·대상 밖 0) — 생성 모델 산출물
            return blur_ea(self.Ztrue + self.noise_z + A, self.M, self.k)
        if cond == "SBlin":
            return blur_sep(self.Ztrue, self.M, self.k)
        if cond == "SBNlin":
            return blur_sep(self.Ztrue + self.noise_z, self.M, self.k)
        raise ValueError(cond)


def _rstat(x):
    x = x[np.isfinite(x)]
    return dict(n=int(len(x)), rms=float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan,
                mean=float(np.mean(x)) if len(x) else np.nan, p99=float(np.percentile(np.abs(x), 99)) if len(x) else np.nan)


def eval_synth(algorithm, conds=("S0", "SE", "SEN"), seed=5, algo_kwargs=None, cand_class=None):
    """algorithm(Zmeas, inputs_like) -> Zest (깊이 영상). inputs_like 는 get_inputs() 와 같은 키(합성 측정으로 대체).
    반환: 조건별 {region: {bin: {input, cand}}} 참 대비 법선 오차 통계 + CRIT 판정."""
    D = _prep_load()
    syn = Synth(seed)
    algo_kwargs = algo_kwargs or {}
    out = dict(info=syn.info)
    for cond in conds:
        Zm = syn.measure(cond)
        inp = get_inputs()
        inp = dict(inp, Zraw=Zm, Zin=Zm, VALID=syn.M.copy(), P_raw=None, P_in=None)  # 합성: 깊이 영상만 사용
        Ze = algorithm(Zm, inp, **algo_kwargs)
        cosn = D["eval_COS"]
        e_in = (Zm - syn.Ztrue) * D["RAYN"] * cosn
        e_ca = (Ze - syn.Ztrue) * D["RAYN"] * cosn
        LAB, LR = D["eval_LAB"], D["eval_LR"]
        prod = syn.M & (LAB >= 1) & (LR == LAB) & D["VALID"]
        regs = dict(product=prod, rim=prod & D["eval_RIM"], jig=syn.M & (LAB == 0) & (LR == 0) & D["VALID"])
        o = {}
        for rn, Mr in regs.items():
            rr = {}
            for lo, hi in zip(DBINS[:-1], DBINS[1:]):
                m = Mr & (D["eval_DB"] >= lo) & (D["eval_DB"] < hi)
                rr[f"{lo:g}-{hi:g}"] = dict(input=_rstat(e_in[m]), cand=_rstat(e_ca[m]))
            band = Mr & (D["eval_DB"] < BAND_MM)
            rr["band"] = dict(input=_rstat(e_in[band]), cand=_rstat(e_ca[band]))
            o[rn] = rr
        dz = np.abs(Ze - Zm)
        o["moves"] = dict(max_abs_mm=float(np.nanmax(dz)) if np.isfinite(dz).any() else 0.0,
                          frac_moved_gt_1um=float(np.nanmean(dz > 1e-3)))
        out[cond] = o
    out["verdict"] = synth_verdict(out, cand_class) if cand_class else synth_verdict_legacy(out)
    return out


def _nonharm(o, cond, cm):
    worst = -np.inf
    for rn in ("product", "jig"):
        for k, r in o[cond][rn].items():
            if k != "band" and r["input"]["n"] > 50:
                worst = max(worst, r["cand"]["rms"] - r["input"]["rms"])
    last = list(o[cond]["product"].keys())[len(DBINS) - 2]
    r = o[cond]["product"][last]
    idelta = r["cand"]["rms"] - r["input"]["rms"]
    return dict(worst_bin_delta=float(worst), interior_delta=float(idelta),
                ok=bool(worst <= cm["bin_worse_max"] and idelta <= cm["interior_worse_max"]))


def synth_verdict(o, cand_class):
    """CRIT_V2 (2026-10-28 개정) 후보 유형별 합성 판정. 필요한 조건이 eval_synth 에서 계산되지 않았으면 KeyError."""
    cm, cc = CRIT_V2["common"], CRIT_V2[cand_class]
    v = dict(cand_class=cand_class)
    ok = True
    if cc.get("target"):
        b = o[cc["target"]]["product"]["band"]
        v["band_ratio"] = b["cand"]["rms"] / b["input"]["rms"]
        v["band_ok"] = bool(v["band_ratio"] <= cm["band_ratio_max"])
        ok &= v["band_ok"]
    for c in cc.get("nonharm_conds", ()):
        if c in o:
            v[f"nonharm_{c}"] = _nonharm(o, c, cm)
            ok &= v[f"nonharm_{c}"]["ok"]
        else:
            v[f"nonharm_{c}"] = "not_run"
            ok = False
    if cc.get("clean_cond"):
        b = o[cc["clean_cond"]]["product"]["band"]
        v["clean_band_rms"] = b["cand"]["rms"]
        v["clean_ok"] = bool(b["cand"]["rms"] <= cc["clean_band_max"])
        if cc.get("clean_ratio_max"):
            v["clean_ratio"] = b["cand"]["rms"] / max(b["input"]["rms"], 1e-12)
            v["clean_ok"] &= bool(v["clean_ratio"] <= cc["clean_ratio_max"])
        ok &= v["clean_ok"]
    if cc.get("s0_guard"):
        v["s0_band_rms"] = o["S0"]["product"]["band"]["cand"]["rms"]
        v["s0_guard_ok"] = bool(v["s0_band_rms"] <= cc["s0_guard"])
        ok &= v["s0_guard_ok"]
    if cc.get("s0_moves_zero"):
        v["s0_max_move"] = o["S0"]["moves"]["max_abs_mm"]
        v["s0_moves_zero_ok"] = bool(v["s0_max_move"] <= 1e-6)
        ok &= v["s0_moves_zero_ok"]
    if cc.get("needs_user_decision"):
        v["note"] = "합성 판정 면제 유형: 교차검증·지그·dev 개선 + 사용자 결정 필요"
    v["pass_synthetic"] = bool(ok)
    return v


def synth_verdict_legacy(o):
    o = dict(o, SBN=o.get("SBN", o.get("SEN")))
    v = {}
    sbn = o["SBN"]["product"]["band"]
    v["band_ratio"] = sbn["cand"]["rms"] / sbn["input"]["rms"]
    v["band_ok"] = v["band_ratio"] <= CRIT["synth_band_rms_ratio_max"]
    worst = -np.inf
    for rn in ("product", "jig"):
        for k, r in o["SBN"][rn].items():
            if k != "band" and r["input"]["n"] > 50:
                worst = max(worst, r["cand"]["rms"] - r["input"]["rms"])
    v["worst_bin_delta"] = float(worst)
    v["bins_ok"] = worst <= CRIT["synth_any_bin_worse_max"]
    last = list(o["SBN"]["product"].keys())[len(DBINS) - 2]
    r = o["SBN"]["product"][last]
    v["interior_delta"] = r["cand"]["rms"] - r["input"]["rms"]
    v["interior_ok"] = v["interior_delta"] <= CRIT["synth_interior_worse_max"]
    s0 = o["S0"]["product"]["band"]["cand"]["rms"]
    v["clean_band_rms"] = s0
    v["clean_ok"] = s0 <= CRIT["synth_clean_band_bias_max"]
    v["pass"] = bool(v["band_ok"] and v["bins_ok"] and v["interior_ok"] and v["clean_ok"])
    return v


# ============================================================================ 실측 평가
def _scenes(model):
    from cad_io import load_cached
    from expt import EXP_DIR
    from scene import CAD_CACHE, CadScene
    from segment import BODIES
    parts = load_cached(CAD_CACHE)
    d = EXP_DIR / {"R12": R12, "Y3": Y3}.get(model, model)
    Tz = np.load(d / "transforms.npz")
    Dv = np.load(d / "deformed_vertices.npz") if (d / "deformed_vertices.npz").exists() else None
    sc, T = {}, {}
    for b, (_, ns) in BODIES.items():
        bp = [p for p in parts if p["group"] == "product" and p["name"] in ns]
        V = None if Dv is None else [Dv[f"V_body{b}_part{k}"] for k in range(len(bp))]
        sc[b] = CadScene(parts, groups=("product",), names=ns, vertices_override=V)
        T[b] = Tz[f"T_WC_body{b}"]
    return sc, T


def eval_fixed(P_new, model="R12"):
    """기준 자세·변형 고정. 고정 평가 집합 지표 + 경계 구간. 비교용으로 기준 입력(P_in) 값도 함께."""
    from evaluate import load_sets, residuals
    from segment import BODIES
    D = _prep_load()
    S = load_sets()
    sc, T = _scenes(model)
    names = {b: n for b, (n, _) in BODIES.items()}
    out = {}
    for tag, PP in (("input", D["P_in"]), ("cand", P_new)):
        R = residuals(PP, S, T, sc, "product")
        idx = R["idx"]
        db = D["eval_DB"][D["row"][idx], D["col"][idx]]
        sp, rim = S["split"][idx], S["rim"][idx]
        o = {}
        for rn, rm in (("product", np.ones(len(idx), bool)), ("rim", rim)):
            for sn, sm in (("all", np.ones(len(idx), bool)), ("dev", sp == 0), ("val", sp == 1)):
                o[f"{rn}_{sn}"] = _fstats(R["p2pl"], R["p2s"], rm & sm)
        for lo, hi in zip(DBINS[:-1], DBINS[1:]):
            o[f"product_val|d{lo:g}-{hi:g}"] = _fstats(R["p2pl"], R["p2s"], (sp == 1) & (db >= lo) & (db < hi))
        for b, nm in names.items():
            o[f"body_{nm}_val"] = _fstats(R["p2pl"], R["p2s"], (R["body"] == b) & (sp == 1))
        out[tag] = o
    out["model"] = model
    return out


def _fstats(p2pl, p2s, m):
    n = int(m.sum())
    if n == 0:
        return dict(n=0)
    inl = m & (p2s <= TAU)
    a = p2pl[inl]
    loss = np.where(p2s[m] <= TAU, np.minimum(p2pl[m] ** 2, TAU ** 2), TAU ** 2)
    return dict(n=n, ratio=float(inl.sum() / n), rmse=float(np.sqrt(np.mean(a ** 2))) if len(a) else np.nan,
                mean=float(a.mean()) if len(a) else np.nan, loss_trunc=float(loss.mean()))


def eval_jig(P_new, one_sided=False):
    """실측 지그: T_jig 기준 지그 CAD 잔차 — 단차 에지 band(< BAND_MM) RMS·비율, 에지 상단 높이 손실·하단 메움."""
    from cad_io import load_cached
    from evaluate import load_sets
    from scene import CAD_CACHE, CadScene, transform
    D = _prep_load()
    S = load_sets()
    SJ = CadScene(load_cached(CAD_CACHE), groups=("jig",))
    jig_idx = np.nonzero((S["label"] == 0) & S["valid"])[0]
    r, c = D["row"][jig_idx], D["col"][jig_idx]
    Ed, top = D["eval_Edist"][r, c], D["eval_top_cad"][r, c]
    zc = D["eval_ZC"][r, c]
    out = {}
    for tag, PP in (("input", D["P_in"]), ("cand", P_new)):
        q = SJ.closest(transform(S["T_jig"], PP[jig_idx]))
        inl = q["dist"] <= TAU
        band = Ed < BAND_MM
        dz = PP[jig_idx, 2] - zc
        near = (Ed <= 1.5 * D["pixel_mm"] + 0.1) & np.isfinite(dz) & (np.abs(dz) <= 0.5)
        out[tag] = dict(band_rms=float(np.sqrt(np.mean(q["p2pl"][band & inl] ** 2))), band_ratio=float(inl[band].mean()),
                        far_rms=float(np.sqrt(np.mean(q["p2pl"][~band & inl] ** 2))),
                        edge_top_height_loss=float(np.mean(dz[near & top])), edge_bottom_fill=float(-np.mean(dz[near & ~top])),
                        n_band=int(band.sum()), n_edge=int(near.sum()))
    i, c_ = out["input"], out["cand"]
    out["verdict"] = dict(
        top_change=c_["edge_top_height_loss"] - i["edge_top_height_loss"],
        bottom_change=c_["edge_bottom_fill"] - i["edge_bottom_fill"],
        band_rms_delta=c_["band_rms"] - i["band_rms"])
    v = out["verdict"]
    lim = CRIT["jig_edge_change_max"]
    if one_sided:  # 디블러: 악화 방향(상단 높이 손실 증가·하단 메움 증가)만 제한, 선명화로 좋아지는 것은 허용
        edge_ok = v["top_change"] <= lim and v["bottom_change"] <= lim
    else:
        edge_ok = abs(v["top_change"]) <= lim and abs(v["bottom_change"]) <= lim
    v["one_sided"] = bool(one_sided)
    v["pass"] = bool(edge_ok and v["band_rms_delta"] <= CRIT["jig_band_rms_worse_max"])
    return out


# ============================================================================ 저장·재정합
def save_candidate(name, P_new, meta, P_add=None):
    assert name.startswith("edge_"), "후보 이름은 edge_ 로 시작"
    D = _prep_load()
    assert P_new.shape == D["P_in"].shape and np.isfinite(P_new).all(), "점을 지우거나 NaN 을 만들 수 없다"
    meta = dict(meta, series=SERIES, input_filter=INPUT_FILTER or "raw", cad_free=True,
                max_move_mm=float(np.max(np.linalg.norm(P_new - D["P_in"], axis=1))),
                n_moved_gt_1um=int((np.linalg.norm(P_new - D["P_in"], axis=1) > 1e-3).sum()))
    d = RESULTS / f"f002_{SERIES}"
    kw = dict(P=P_new.astype(np.float64), source_sha256=PCD_SHA256, filter=name, note=json.dumps(meta, ensure_ascii=False))
    if P_add is not None:
        kw["P_add"] = P_add.astype(np.float64)
    np.savez_compressed(d / f"pcd_{name}.npz", **kw)
    return d / f"pcd_{name}.npz"


def refit(name, nproc=5):
    """후보 PCD 로 실제 재정합: R12 설정 다중 시작 강체(E_<name>_R12) → 시리즈 Y3 선택 설정 비강체(E_<name>_Y3)."""
    env = dict(os.environ, SG_SERIES=SERIES, SG_PCD_FILTER=name, OMP_NUM_THREADS="2")
    src = Path(__file__).resolve().parent
    log = OUTROOT / name
    log.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / ".venv/bin/python")
    t0 = time.time()
    r1 = subprocess.run([py, "-c", "import piecewise_experiments as pe; pe.piecewise_multistart("
                         f"'E_{name}_R12', hypothesis='경계 전처리 후보 {name} 입력으로 R12 설정 재적합')"],
                        cwd=src, env=env, capture_output=True, text=True)
    (log / "refit_R12.log").write_text(r1.stdout + r1.stderr)
    if r1.returncode:
        raise RuntimeError(r1.stderr[-2000:])
    env2 = dict(env, SG_Y3_CANDIDATE="1", SG_RIGID_INIT=f"E_{name}_R12", SG_Y3_REFIT_CACHE=str(log / "refit_cache"))
    r2 = subprocess.run([py, "round4_Y3.py", "assemble_as", f"E_{name}_Y3", f"경계 전처리 후보 {name}, 기준 Y3 selection 고정"],
                        cwd=src, env=env2, capture_output=True, text=True)
    (log / "refit_Y3.log").write_text(r2.stdout + r2.stderr)
    if r2.returncode:
        raise RuntimeError(r2.stderr[-2000:])
    print(f"[refit] {name} done {time.time() - t0:.0f}s")
    return refit_summary(name)


def refit_summary(name):
    from expt import EXP_DIR
    out = {}
    for tag in ("R12", "Y3"):
        f = EXP_DIR / f"E_{name}_{tag}" / "record.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        m, mr = r["metrics"], r.get("metrics_rawpcd") or {}
        out[tag] = {k: dict(rmse=m[k].get("rmse_p2pl"), ratio=m[k]["ratio"],
                            raw_rmse=(mr.get(k) or {}).get("rmse_p2pl"), raw_ratio=(mr.get(k) or {}).get("ratio"))
                    for k in ("product_all", "product_dev", "product_val", "rim_all", "rim_val", "product_val_unfiltered")}
        out[tag]["converged"] = r["converged"]
        out[tag]["shape_consistency"] = r["shape_consistency"]
    return out


def baseline():
    """기준 입력(P_in) 자체를 후보로 넣은 항등 검사: eval_fixed 의 input==cand, 기록 지표와 일치 확인."""
    D = _prep_load()
    res = {}
    for model in ("R12", "Y3"):
        from expt import EXP_DIR
        if not (EXP_DIR / {"R12": R12, "Y3": Y3}[model] / "record.json").exists():
            continue
        o = eval_fixed(D["P_in"], model)
        rec = json.loads((EXP_DIR / {"R12": R12, "Y3": Y3}[model] / "record.json").read_text())["metrics"]
        res[model] = dict(harness_product_val=o["cand"]["product_val"], record_product_val=rec["product_val"]["rmse_p2pl"],
                          harness_rim_val=o["cand"]["rim_val"], record_rim_val=rec["rim_val"]["rmse_p2pl"],
                          bins={k: v for k, v in o["cand"].items() if "|d" in k})
    res["jig"] = eval_jig(D["P_in"])
    save_json(res, OUTROOT / "baseline.json")
    print(json.dumps(res, indent=1, default=float)[:4000])


if __name__ == "__main__":
    {"prep": prep, "baseline": baseline}[sys.argv[1]]()
