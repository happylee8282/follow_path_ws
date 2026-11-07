"""edge_analysis_v4 — 기존 PCD(v4) 모서리/경계 오차 메커니즘의 픽셀 수준 정량 분석 (분석 전용).

입력 (읽기 전용)
  - results/edge_prep/v4/prep.npz (edge_harness 캐시): 측정 깊이 Zraw(원본 PCD)·Zin(guided1.0), CAD 렌더 참 깊이 eval_ZC
    (R12 자세), 렌더 라벨 eval_LR, 평가 라벨 eval_LAB, split, 경계 거리 eval_DB, 입사각 cos eval_COS
  - results/experiments_v4/R12_piecewise_tukey_multistart/residuals.npz (idx, p2pl, p2s)
  - 빈 픽셀(측정 없음)의 CAD 렌더는 prep 에 없으므로, 점 좌표에서 픽셀→광선(u=x/z, v=y/z) 4차 다항식을 적합해
    빈 픽셀 광선을 만들고 prep 과 같은 장면·자세(지그·마그넷 T_jig, body R12)로 raycast 한다 (render_full.npz 캐시).
원칙
  - CAD·라벨·자세를 쓰는 **분석/진단 전용** 스크립트다. 후보 알고리즘이 아니며 expt.record 를 호출하지 않는다.
  - 기존 파일을 수정하지 않는다. 출력은 results/edge_prep/v4/analysis/ 에만 쓴다. kernel.json 은 만들지 않는다.
두 가지 경계 기준틀
  - C틀(CAD 실루엣): 렌더 라벨·렌더 깊이로 정한 경계. 블러 커널·발자국 위치 불일치 분석용.
  - M틀(측정 실루엣): 평가 라벨(LAB)·측정 깊이(Zraw)·빈 픽셀로 정한 경계. 평가 집합(LAB>=1&VALID) 기준 편향 분석용.
부호 규약
  - e = Z_meas − Z_CAD (깊이, mm): + = 카메라에서 더 멂(표면 아래), − = 카메라 쪽(표면 위로 뜸).
  - h = −e·RAYN·COS ≈ p2pl 부호 (+ = 표면 밖/위). up = −e·RAYN (광선 방향, + = 카메라 쪽).
  - 경계로부터의 부호 있는 거리 s (px): 제품(앞) 쪽 +, 배경(뒤)/빈 쪽 −. 경계 인접 픽셀 중심이 ±0.5.
실행: cd src && SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python edge_analysis_v4.py [plot]   (약 10 초, render_full 캐시 사용)
보완 (2차 실행): C틀 그림자·M틀 평탄 프로파일, 에지 보존 KERN5(blur_ea)·S0N·SBN 모델, 단차 높이별 혼합 폭, 그림자 폭·법선 투영,
  eval_DB 구간 × 경계 유형 편향표와 블러 예측 비교(step_bias_db: 배경·방향·CAD 평탄도·높이·body 층화, 평탄 경계 대조군),
  겹침 허용 메커니즘 분해(decomposition.nonexclusive). 결과 해설: results/edge_prep/v4/analysis/README.md
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
from scipy import ndimage

import edge_harness as eh
from common import save_json

warnings.filterwarnings("ignore", category=RuntimeWarning)
assert eh.SERIES == "v4" and eh.INPUT_FILTER == "guided1.0", "SG_SERIES=v4 SG_PCD_FILTER=guided1.0 로 실행"
OUT = eh.OUTROOT / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


D = eh._prep_load()
H, W = int(D["H"]), int(D["W"])
PIX = float(D["pixel_mm"])
IDX = D["IDX"]
MEAS = IDX >= 0
Zraw, Zin, ZC = D["Zraw"], D["Zin"], D["eval_ZC"]
LR, LAB, VALID = D["eval_LR"], D["eval_LAB"], D["VALID"]
RAYN, COS, DB, SPL, RIM = D["RAYN"], D["eval_COS"], D["eval_DB"], D["eval_SPL"], D["eval_RIM"]
PRODC = (1, 2, 3, 4, 5)
STEP = 0.5          # 단차 판정 (mm, 인접 픽셀 깊이 차)
NB4 = ((0, 1), (0, -1), (1, 0), (-1, 0))
DIRN = {(0, 1): "+u", (0, -1): "-u", (1, 0): "+v", (-1, 0): "-v"}
DIRS = ("+u", "-u", "+v", "-v")
TAU = eh.TAU
shift = eh._shift
NSEED = 6000        # 유형별 단면 표본 수 (상한)
RSTRIP = 12         # 단면 반폭 (px)
TAU_MIX = 0.15      # 혼합 픽셀: 전경·배경 양쪽에서 이만큼(mm) 이상 떨어진 사이 값
MID = (0.5 / PIX, 1.0 / PIX)   # 0.5–1 mm (px)
KERNELS = {
    "none": [1.0],
    "KERN5": eh.KERN5_V4.tolist(),
    "box3": [1.0] * 3, "box5": [1.0] * 5, "box7": [1.0] * 7, "box9": [1.0] * 9,
}
for _s in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5):
    _r = int(np.ceil(3.5 * _s))
    _x = np.arange(-_r, _r + 1)
    KERNELS[f"gauss{_s:g}"] = np.exp(-0.5 * (_x / _s) ** 2).tolist()
KERNELS = {k: (np.array(v) / np.sum(v)) for k, v in KERNELS.items()}


def rng():
    return np.random.default_rng(20261028)


# ============================================================================ 0. 빈 픽셀 포함 전체 렌더
def _poly(r, c, deg=4):
    rn = (np.asarray(r, float) - H / 2) / (H / 2)
    cn = (np.asarray(c, float) - W / 2) / (W / 2)
    return np.stack([rn ** p * cn ** q for p in range(deg + 1) for q in range(deg + 1 - p)], 1)


def render_full():
    f = OUT / "render_full.npz"
    if f.exists():
        z = np.load(f)
        return z["ZCf"], z["LRf"], json.loads(str(z["info"]))
    from cad_io import load_cached
    from evaluate import load_sets
    from expt import EXP_DIR
    from scene import CAD_CACHE, CadScene
    from segment import BODIES
    P = D["P_raw"]
    row, col = D["row"], D["col"]
    u, v = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
    A = _poly(row, col)
    cu = np.linalg.lstsq(A, u, rcond=None)[0]
    cv = np.linalg.lstsq(A, v, rcond=None)[0]
    eu = (A @ cu - u) / D["pitch_u"]
    ev = (A @ cv - v) / D["pitch_v"]
    mr, mc = np.nonzero(~MEAS)
    vs = rng().choice(len(row), 30000, replace=False)
    R_ = np.r_[mr, row[vs]]
    C_ = np.r_[mc, col[vs]]
    B = _poly(R_, C_)
    Dr = np.c_[B @ cu, B @ cv, np.ones(len(R_))]
    Dr /= np.linalg.norm(Dr, axis=1, keepdims=True)
    parts = load_cached(CAD_CACHE)
    S = load_sets()
    Tz = np.load(EXP_DIR / eh.R12 / "transforms.npz")
    scenes = [(0, CadScene(parts, groups=("jig",)), S["T_jig"]), (6, CadScene(parts, groups=("magnet",)), S["T_jig"])]
    scenes += [(b, CadScene(parts, groups=("product",), names=ns), Tz[f"T_WC_body{b}"]) for b, (_, ns) in BODIES.items()]
    t = np.full(len(Dr), np.inf)
    lab = np.full(len(Dr), -1)
    for code, sc, T in scenes:
        Rm = T[:3, :3]
        r = sc.raycast(np.tile(T[:3, 3], (len(Dr), 1)), Dr @ Rm.T)
        bt = r["hit"] & (r["t"] < t)
        t[bt] = r["t"][bt]
        lab[bt] = code
    z = np.where(np.isfinite(t), t * Dr[:, 2], np.nan)
    nm = len(mr)
    ZCf = ZC.copy()
    LRf = LR.copy()
    ZCf[mr, mc] = z[:nm]
    LRf[mr, mc] = lab[:nm]
    zc_ref = ZC[row[vs], col[vs]]
    ok = np.isfinite(zc_ref) & np.isfinite(z[nm:])
    info = dict(ray_fit_resid_px=dict(u_rms=float(np.sqrt(np.mean(eu ** 2))), u_max=float(np.abs(eu).max()),
                                      v_rms=float(np.sqrt(np.mean(ev ** 2))), v_max=float(np.abs(ev).max())),
                check_measured_pixels=dict(n=int(ok.sum()), label_agree=float(np.mean(lab[nm:][ok] == LR[row[vs], col[vs]][ok])),
                                           dz_median_abs=float(np.median(np.abs(z[nm:][ok] - zc_ref[ok]))),
                                           dz_p99_abs=float(np.percentile(np.abs(z[nm:][ok] - zc_ref[ok]), 99))),
                missing_pixels=int(nm),
                missing_render_label_counts={str(k): int(v) for k, v in zip(*np.unique(lab[:nm], return_counts=True))})
    np.savez_compressed(f, ZCf=ZCf, LRf=LRf, info=json.dumps(info))
    return ZCf, LRf, info


# ============================================================================ 1. 경계 분류
def classify(front, Zd, Ld):
    """front: 앞(제품) 후보 픽셀, Zd: 깊이(이웃 비교), Ld: 라벨. 반환 {유형: (앞 경계 픽셀, 뒤 경계 픽셀)}, 인터페이스 방향 수.
    step: 이웃이 STEP 이상 깊음(측정됨), shadow: 이웃이 빈 픽셀, flush: 라벨만 다르고 |Δz|<STEP, occl: 이웃이 STEP 이상 가까움."""
    T = {k: (np.zeros((H, W), bool), np.zeros((H, W), bool)) for k in ("step", "shadow", "flush", "occl")}
    selfstep = np.zeros((H, W), bool)
    iface = {k: {} for k in T}
    ones = np.ones((H, W), bool)
    for di, dj in NB4:
        qIn = shift(ones, di, dj, False)
        qM = shift(MEAS, di, dj, False)
        qZ = shift(Zd, di, dj, np.nan)
        qL = shift(Ld, di, dj, -9)
        dz = qZ - Zd
        m = dict(shadow=front & qIn & ~qM, step=front & qM & (dz >= STEP), occl=front & qM & (dz <= -STEP),
                 flush=front & qM & (np.abs(dz) < STEP) & (qL != Ld))
        selfstep |= m["step"] & (qL == Ld)
        for k, mk in m.items():
            T[k][0][...] |= mk
            T[k][1][...] |= shift(mk, -di, -dj, False)
            iface[k][DIRN[(di, dj)]] = int(mk.sum())
    return T, selfstep, iface


def sdist(Bf, Bb):
    """부호 있는 거리 (px): 앞 경계 픽셀 집합 Bf 쪽 +, 뒤 경계 픽셀 Bb 쪽 −. 인접 픽셀 ±0.5."""
    df, fi = ndimage.distance_transform_edt(~Bf, return_indices=True)
    db, bi = ndimage.distance_transform_edt(~Bb, return_indices=True)
    s = np.where(df <= db, df + 0.5, -(db + 0.5))
    return dict(s=s, df=df, db=db, fi=fi, bi=bi)


# ============================================================================ 공통 통계
def qstats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0)
    q = np.percentile(x, [5, 10, 25, 50, 75, 90, 95])
    t = x[np.abs(x) <= 1.0]
    return dict(n=int(len(x)), mean=float(x.mean()), trim1_mean=float(t.mean()) if len(t) else np.nan,
                frac_abs_gt1=float(np.mean(np.abs(x) > 1.0)), std=float(x.std()),
                p05=q[0], p10=q[1], p25=q[2], median=q[3], p75=q[4], p90=q[5], p95=q[6])


def offset_map(Zm, LRf, dany, excl=12, sig=12.0):
    """저주파 자세/형상 오프셋 O = Zm − ZC 의 영역별 정규화 가우시안 (경계에서 excl px 이상 떨어진 깨끗한 점으로만).
    경계 band 안의 값은 바깥에서 외삽된 값이다 (경계 구조는 들어가지 않음)."""
    r = Zm - ZC
    clean = MEAS & VALID & np.isfinite(r) & (np.abs(r * RAYN * COS) < TAU) & (dany >= excl)
    O = np.zeros((H, W))
    for c in (0, 1, 2, 3, 4, 5, 6):
        reg = LRf == c
        Mc = clean & reg & ((LAB == c) if c in PRODC else (LAB <= 0))
        if Mc.sum() < 50:
            continue
        num = ndimage.gaussian_filter(np.where(Mc, r, 0.0), sig, mode="constant")
        den = ndimage.gaussian_filter(Mc.astype(float), sig, mode="constant")
        med = float(np.median(r[Mc]))
        O[reg] = np.where(den[reg] > 1e-3, num[reg] / np.maximum(den[reg], 1e-12), med)
    return O


def fill_nan(Z):
    bad = ~np.isfinite(Z)
    if not bad.any():
        return Z
    _, (ir, ic) = ndimage.distance_transform_edt(bad, return_indices=True)
    return Z[ir, ic]


def grad_dir(G, sign=1.0):
    gr, gc = np.gradient(ndimage.gaussian_filter(G, 1.5))
    return sign * gr, sign * gc


def flush_normals(LRf):
    """라벨 영상(렌더 LRf 또는 평가 LAB)의 body 별 안쪽(+) 법선장."""
    gr = np.zeros((H, W))
    gc = np.zeros((H, W))
    for c in PRODC:
        a, b = grad_dir((LRf == c).astype(float))
        m = LRf == c
        gr[m], gc[m] = a[m], b[m]
    return gr, gc


def blur_ea(Z, M, k, thr=STEP):
    """[예측 모델] 에지 보존 분리형 평활: 커널 k 를 쓰되 중심과 |Δz| ≥ thr 인 이웃은 제외 (깊이 단차를 넘어 섞지 않음).
    축마다 순차 적용(두 번째 축은 첫 축 결과 기준 비교). 빈 픽셀 제외, 유효 이웃 가중치로 정규화."""
    A = np.where(M, Z, np.nan)
    r = len(k) // 2
    for ax in (0, 1):
        num = np.zeros((H, W))
        den = np.zeros((H, W))
        for j, w in zip(range(-r, r + 1), k):
            Zs = shift(A, j if ax == 0 else 0, j if ax == 1 else 0, np.nan)
            ok = np.isfinite(Zs) & np.isfinite(A) & (np.abs(Zs - A) < thr)
            num += w * np.where(ok, Zs, 0.0)
            den += w * ok
        A = np.where(M & (den > 0), num / np.maximum(den, 1e-12), np.nan)
    return A


def cad_flatness(ZCf, LRf, win=9):
    """CAD 렌더 깊이의 국소 평면 적합 잔차 RMS (mm): win×win 창, 같은 렌더 라벨 픽셀만. NaN = 표본 부족(<60 %).
    CAD 모서리 필렛·챔퍼·곡면이 창 안에 있으면 커진다 (단차 건너편은 다른 라벨이거나 깊이가 달라 큰 값)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    xx = (xx - W / 2) / 100.0
    yy = (yy - H / 2) / 100.0
    out = np.full((H, W), np.nan)
    uf = lambda a: ndimage.uniform_filter(a, win, mode="constant") * win * win
    for c in PRODC:
        m = (LRf == c) & np.isfinite(ZCf)
        if not m.any():
            continue
        z = np.where(m, ZCf - np.nanmedian(ZCf[m]), 0.0)
        mf = m.astype(float)
        S = {k: uf(v * mf) for k, v in dict(n=np.ones_like(xx), x=xx, y=yy, xx=xx * xx, xy=xx * yy, yy=yy * yy,
                                               z=z, xz=xx * z, yz=yy * z, zz=z * z).items()}
        sel = m & (S["n"] >= 0.6 * win * win)
        A = np.stack([np.stack([S["n"][sel], S["x"][sel], S["y"][sel]], -1),
                      np.stack([S["x"][sel], S["xx"][sel], S["xy"][sel]], -1),
                      np.stack([S["y"][sel], S["xy"][sel], S["yy"][sel]], -1)], 1)
        b = np.stack([S["z"][sel], S["xz"][sel], S["yz"][sel]], -1)
        coef = np.linalg.solve(A + 1e-9 * np.eye(3)[None], b[..., None])[..., 0]
        sse = S["zz"][sel] - (coef * b).sum(1)
        out[sel] = np.sqrt(np.maximum(sse, 0) / S["n"][sel])
    return out


# ============================================================================ 단면 (에지 수직 1D) 표본
def outward_dir(nr, nc):
    """바깥(제품→배경) 방향 −n 의 이미지 4방향 bin."""
    orr, occ = -nr, -nc
    return np.where(np.abs(occ) >= np.abs(orr), np.where(occ > 0, "+u", "-u"), np.where(orr > 0, "+v", "-v"))


def build_strips(Bf, gr, gc, back_ok, nseed=NSEED):
    """Bf: 앞쪽 경계 픽셀(시드 후보), (gr, gc): 앞(+) 방향 법선장, back_ok(sr, sc, br, bc): −n 방향 1 px 이웃이 '뒤'인지."""
    sr, sc = np.nonzero(Bf)
    nr, nc = gr[sr, sc], gc[sr, sc]
    nn = np.hypot(nr, nc)
    ok = nn > 1e-6
    nr, nc = np.where(ok, nr / np.maximum(nn, 1e-12), 0), np.where(ok, nc / np.maximum(nn, 1e-12), 0)
    br = np.clip(np.rint(sr - nr).astype(int), 0, H - 1)
    bc = np.clip(np.rint(sc - nc).astype(int), 0, W - 1)
    ok &= back_ok(sr, sc, br, bc)
    n_all, n_ok = len(sr), int(ok.sum())
    sel = np.nonzero(ok)[0]
    if len(sel) > nseed:
        sel = np.sort(rng().choice(sel, nseed, replace=False))
    sr, sc, nr, nc = sr[sel], sc[sel], nr[sel], nc[sel]
    off = np.arange(-RSTRIP, RSTRIP + 1)
    dr, dc = np.meshgrid(off, off, indexing="ij")
    dr, dc = dr.ravel(), dc.ravel()
    s0 = dr[None] * nr[:, None] + dc[None] * nc[:, None]
    a = -dr[None] * nc[:, None] + dc[None] * nr[:, None]
    rr, cc = sr[:, None] + dr[None], sc[:, None] + dc[None]
    keep = (np.abs(a) <= 0.75) & (np.abs(s0) <= RSTRIP) & (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    sid = np.broadcast_to(np.arange(len(sr))[:, None], keep.shape)[keep]
    s = s0[keep] + 0.5
    o = np.lexsort((s, sid))
    st = dict(sid=sid[o], s=s[o], r=rr[keep][o], c=cc[keep][o], seed_r=sr, seed_c=sc, nr=nr, nc=nc,
              n_seed_all=n_all, n_seed_normal_ok=n_ok, n_strips=len(sr))
    st["bounds"] = np.searchsorted(st["sid"], np.arange(st["n_strips"] + 1))
    st["outdir"] = outward_dir(nr, nc)
    return st


SB = np.arange(-RSTRIP, RSTRIP + 1)          # 단면 bin 왼쪽 경계 (px): [k, k+1)
SBC = SB[:-1] + 0.5
RB = np.arange(-6, 6.01, 0.5)                # 재정렬 단면 bin (px)
RBC = RB[:-1] + 0.25


def strip_matrix(st, vals, s=None, edges=SB):
    """단면별·bin 별 평균 → (n_strips, n_bins) 행렬 (NaN = 해당 bin 값 없음). vals: 이미지 또는 단면 픽셀 배열."""
    v = vals[st["r"], st["c"]] if vals.ndim == 2 else vals
    s = st["s"] if s is None else s
    nb = len(edges) - 1
    b = np.searchsorted(edges, s, side="right") - 1
    ok = np.isfinite(v) & (b >= 0) & (b < nb)
    key = st["sid"][ok] * nb + b[ok]
    n = np.bincount(key, minlength=st["n_strips"] * nb).astype(float)
    sm = np.bincount(key, weights=v[ok], minlength=st["n_strips"] * nb)
    return (sm / n).reshape(st["n_strips"], nb)


def prof(Mx, centers=SBC):
    out = dict(s_px=list(map(float, centers)), n=np.isfinite(Mx).sum(0).tolist(), mean=np.nanmean(Mx, 0).tolist())
    q = np.nanpercentile(Mx, [10, 25, 50, 75, 90], axis=0)
    t = np.where(np.abs(Mx) <= 1.0, Mx, np.nan)
    out.update(p10=q[0].tolist(), p25=q[1].tolist(), median=q[2].tolist(), p75=q[3].tolist(), p90=q[4].tolist(),
               trim1_mean=np.nanmean(t, 0).tolist(),
               frac_abs_gt1=(np.nansum(np.abs(Mx) > 1, 0) / np.maximum(np.isfinite(Mx).sum(0), 1)).tolist())
    return out


def pix_profile(s, val, mask, lo=-RSTRIP, hi=RSTRIP):
    """픽셀 단위 부호 거리 프로파일 (EDT 거리, bin 1 px)."""
    o = []
    for k in range(lo, hi):
        m = mask & (s >= k) & (s < k + 1) & np.isfinite(val)
        x = val[m]
        if len(x) < 20:
            o.append(dict(s_px=k + 0.5, n=int(len(x))))
            continue
        q = np.percentile(x, [10, 25, 50, 75, 90])
        t = x[np.abs(x) <= 1.0]
        o.append(dict(s_px=k + 0.5, n=int(len(x)), mean=float(x.mean()), trim1_mean=float(t.mean()) if len(t) else np.nan,
                      frac_abs_gt1=float(np.mean(np.abs(x) > 1)), p10=q[0], p25=q[1], median=q[2], p75=q[3], p90=q[4]))
    return o


def loss_of(p2pl, p2s):
    return np.where(p2s <= TAU, np.minimum(p2pl ** 2, TAU ** 2), TAU ** 2)


# ============================================================================ C틀 단차 단면: 전경/배경 수준·α·에지 위치
def strip_levels(st, ZCf, LRf):
    """단면별 전경(앞)·배경(뒤) 렌더 깊이 선형 모델: 앞 0<s≤4.5 (시드와 같은 렌더 라벨, 깊이 연속), 뒤 −4.5≤s<0 (시드보다 STEP 이상 깊음).
    먼 쪽 오프셋 구간: 앞 4..10, 뒤 −10..−4."""
    sid, s, r, c = st["sid"], st["s"], st["r"], st["c"]
    zc = ZCf[r, c]
    seedz = ZC[st["seed_r"], st["seed_c"]][sid]
    lab_seed = LR[st["seed_r"], st["seed_c"]][sid]
    fgm = (s > 0) & (LRf[r, c] == lab_seed) & (np.abs(zc - seedz) < STEP + 0.2 * s) & np.isfinite(zc)
    bgm = (s < 0) & (zc - seedz >= STEP) & np.isfinite(zc)
    n = st["n_strips"]

    def linfit(m):
        w = m.astype(float)
        z0 = np.nan_to_num(zc)
        S0 = np.bincount(sid, w, n)
        S1 = np.bincount(sid, w * s, n)
        S2 = np.bincount(sid, w * s * s, n)
        Z0 = np.bincount(sid, w * z0, n)
        Z1 = np.bincount(sid, w * z0 * s, n)
        den = S0 * S2 - S1 ** 2
        good = np.abs(den) > 1e-9
        slope = np.where(good, (S0 * Z1 - S1 * Z0) / np.where(good, den, 1), 0.0)
        icpt = np.where(S0 > 0, (Z0 - slope * S1) / np.maximum(S0, 1), np.nan)
        return slope, icpt, S0
    sf, cf, nf = linfit(fgm & (s <= 4.5))
    sbk, cb, nb = linfit(bgm & (s >= -4.5))
    hgt = cb - cf
    ok = (nf >= 2) & (nb >= 2) & (hgt >= STEP)
    return dict(zfg=sf[sid] * s + cf[sid], zbg=sbk[sid] * s + cb[sid], far_f=fgm & (s >= 4) & (s <= 10),
                far_b=bgm & (s <= -4) & (s >= -10), ok=ok, h=hgt, zc=zc)


def strip_alpha(st, L, v):
    """α = (v − Z_fg)/(Z_bg − Z_fg), 오프셋 = 먼 쪽 (v − zc) 절사 평균 (|.|<1 mm). v: 단면 픽셀 값."""
    sid, n = st["sid"], st["n_strips"]
    d = v - L["zc"]
    out = []
    for far in (L["far_f"], L["far_b"]):
        m = far & np.isfinite(d) & (np.abs(d) < 1.0)
        cnt = np.bincount(sid[m], minlength=n)
        sm = np.bincount(sid[m], d[m], minlength=n)
        out.append(np.where(cnt >= 2, sm / np.maximum(cnt, 1), np.nan))
    of, ob = out
    zf = L["zfg"] + of[sid]
    zb = L["zbg"] + ob[sid]
    a = (v - zf) / (zb - zf)
    okst = L["ok"] & np.isfinite(of) & np.isfinite(ob)
    a = np.where(okst[sid], a, np.nan)
    btw = okst[sid] & (v > zf + TAU_MIX) & (v < zb - TAU_MIX)
    return a, btw, okst


def fit_edge(st, a, lim=5.0):
    """단면별 계단 함수 적합: s<δ → α=1(배경), s>δ → α=0(전경). |s|≤6, α 를 [−0.5,1.5] 로 자름. δ 후보 = 인접 s 중점."""
    s = st["s"]
    dl = np.full(st["n_strips"], np.nan)
    ac = np.clip(a, -0.5, 1.5)
    for i in range(st["n_strips"]):
        j0, j1 = st["bounds"][i], st["bounds"][i + 1]
        sj, aj = s[j0:j1], ac[j0:j1]
        m = np.isfinite(aj) & (np.abs(sj) <= 6)
        if m.sum() < 4:
            continue
        sj, aj = sj[m], aj[m]
        c1 = np.r_[0, np.cumsum((aj - 1) ** 2)]       # 앞 k 개를 배경으로
        c0 = np.r_[0, np.cumsum(aj ** 2)]
        cost = c1 + (c0[-1] - c0)
        t = np.r_[sj[0] - 0.5, (sj[:-1] + sj[1:]) / 2, sj[-1] + 0.5]
        okt = np.abs(t) <= lim
        if not okt.any():
            continue
        cost = np.where(okt, cost, np.inf)
        cand = np.nonzero(cost <= cost.min() + 1e-9)[0]
        dl[i] = t[cand[np.argmin(np.abs(t[cand]))]]
    return dl


# ============================================================================ main
def main():
    res = dict(inputs=dict(series="v4", input_filter="guided1.0", cad="data/CAD/BONDING_FIXING_JIG_1028_1.step",
                           pcd="data/PCD/zivid_20261027_115940.pcd", pose="R12_piecewise_tukey_multistart",
                           pixel_mm=PIX, H=H, W=W),
               conventions=dict(e="Z_meas - Z_CAD (depth mm, + = farther from camera / below surface)",
                                h="-e*RAYN*COS ~ p2pl sign (+ = above surface)", up="-e*RAYN (ray displacement, + = toward camera)",
                                s="signed px distance from boundary, product(front) side +, background/empty side -, adjacent pixel centre = +-0.5",
                                frames="C = CAD render silhouette (eval_LR/eval_ZC), M = measured silhouette (eval_LAB/Zraw/missing)"))
    ZCf, LRf, rinfo = render_full()
    res["render_full"] = rinfo
    log("render_full ok")
    kinds = ("step", "shadow", "flush", "occl")
    # ---- C틀
    PMc = MEAS & np.isin(LRf, PRODC) & np.isfinite(ZC)
    Tc, selfc, ifc = classify(PMc, ZC, LR)
    Sc = {k: sdist(*Tc[k]) for k in kinds}
    nearc = np.argmin(np.stack([Sc[k]["df"] for k in kinds]), 0)
    dnearc = np.min(np.stack([Sc[k]["df"] for k in kinds]), 0)
    # ---- M틀
    PMm = MEAS & (LAB >= 1) & np.isfinite(Zraw)
    Tm, selfm, ifm = classify(PMm, Zraw, LAB)
    Sm = {k: sdist(*Tm[k]) for k in kinds}
    nearm = np.argmin(np.stack([Sm[k]["df"] for k in kinds]), 0)
    dnearm = np.min(np.stack([Sm[k]["df"] for k in kinds]), 0)
    res["boundary_pixels"] = dict(
        C={k: dict(front=int(Tc[k][0].sum()), back=int(Tc[k][1].sum()), interfaces_by_neighbor_dir=ifc[k]) for k in kinds},
        M={k: dict(front=int(Tm[k][0].sum()), back=int(Tm[k][1].sum()), interfaces_by_neighbor_dir=ifm[k]) for k in kinds})
    res["boundary_pixels"]["C"]["step"]["front_self_step_same_body"] = int(selfc.sum())
    res["boundary_pixels"]["M"]["step"]["front_self_step_same_label"] = int(selfm.sum())
    anyb = ~MEAS.copy()
    for k in kinds:
        anyb |= Tc[k][0] | Tc[k][1] | Tm[k][0] | Tm[k][1]
    dany = ndimage.distance_transform_edt(~anyb)
    d_miss, (mir, mic) = ndimage.distance_transform_edt(MEAS, return_indices=True)   # 측정 픽셀 → 최근접 빈 픽셀 (인접 = 1)
    log("classified")

    # ---------- R12 잔차 → 이미지
    from expt import EXP_DIR
    Rz = np.load(EXP_DIR / eh.R12 / "residuals.npz")
    ridx = Rz["idx"]
    rr_, rc_ = D["row"][ridx], D["col"][ridx]
    P2PL = np.full((H, W), np.nan)
    P2S = np.full((H, W), np.nan)
    P2PL[rr_, rc_] = Rz["p2pl"]
    P2S[rr_, rc_] = Rz["p2s"]
    INSET = np.zeros((H, W), bool)
    INSET[rr_, rc_] = True
    NONC = INSET & (P2S > TAU)
    LOSS = np.where(INSET, loss_of(np.nan_to_num(P2PL), np.nan_to_num(P2S, nan=1.0)), np.nan)
    hin = -(Zin - ZC) * RAYN * COS
    cm = INSET & (P2S <= TAU) & np.isfinite(hin) & (LR == LAB)
    res["sanity"] = dict(inset_equals_LAB_ge1_VALID=bool(np.array_equal(INSET, MEAS & (LAB >= 1) & VALID)),
                         p2pl_minus_h_in_median_abs=float(np.median(np.abs(P2PL[cm] - hin[cm]))),
                         p2pl_minus_h_in_p90_abs=float(np.percentile(np.abs(P2PL[cm] - hin[cm]), 90)),
                         n_inset=int(INSET.sum()), n_noncorr=int(NONC.sum()),
                         guided_minus_raw_abs_p99_inset=float(np.percentile(np.abs(Zin - Zraw)[INSET], 99)),
                         guided_minus_raw_abs_median_inset=float(np.median(np.abs(Zin - Zraw)[INSET])))
    fp = {}
    for b in PRODC:
        cadb = LRf == b
        labb = MEAS & (LAB == b)
        fp[str(b)] = dict(cad_px=int(cadb.sum()), cad_px_measured=int((cadb & MEAS).sum()), lab_px=int(labb.sum()),
                          cad_measured_not_lab=int((cadb & MEAS & (LAB != b)).sum()), lab_not_cad=int((labb & ~cadb).sum()),
                          lab_not_cad_inset=int((labb & ~cadb & INSET).sum()))
    res["footprint_mismatch_pixels"] = fp
    log("sanity", res["sanity"])

    O_raw = offset_map(Zraw, LRf, dany)
    Zref = ZCf + O_raw
    e_raw, e_in = Zraw - ZC, Zin - ZC
    e_rawO = Zraw - Zref

    # ================================================================ (1) 유형별 부호 거리 프로파일 (C틀·M틀)
    log("profiles")
    strips = {}
    strips["C_step"] = build_strips(Tc["step"][0], *grad_dir(fill_nan(ZCf), -1.0),
                                    lambda sr, sc, br, bc: (ZCf[br, bc] - ZC[sr, sc]) >= STEP)
    strips["C_flush"] = build_strips(Tc["flush"][0], *flush_normals(LRf),
                                     lambda sr, sc, br, bc: (LRf[br, bc] != LR[sr, sc]) & (np.abs(ZCf[br, bc] - ZC[sr, sc]) < STEP))
    strips["M_step"] = build_strips(Tm["step"][0], *grad_dir(fill_nan(Zraw), -1.0),
                                    lambda sr, sc, br, bc: MEAS[br, bc] & ((Zraw[br, bc] - Zraw[sr, sc]) >= STEP))
    strips["M_shadow"] = build_strips(Tm["shadow"][0], *grad_dir(MEAS.astype(float)),
                                      lambda sr, sc, br, bc: ~MEAS[br, bc])
    # 보완(재실행): 두 기준틀 × 세 유형 완비 — C틀 그림자, M틀 평탄 라벨
    strips["C_shadow"] = build_strips(Tc["shadow"][0], *grad_dir(MEAS.astype(float)),
                                      lambda sr, sc, br, bc: ~MEAS[br, bc])
    strips["M_flush"] = build_strips(Tm["flush"][0], *flush_normals(np.where(MEAS, LAB, -3)),
                                     lambda sr, sc, br, bc: MEAS[br, bc] & (LAB[br, bc] != LAB[sr, sc])
                                     & (np.abs(Zraw[br, bc] - Zraw[sr, sc]) < STEP))
    prof_out = {}
    for name, st in strips.items():
        fr, k = name.split("_")
        S_ = (Sc if fr == "C" else Sm)[k]
        near, dnear, PM = (nearc, dnearc, PMc) if fr == "C" else (nearm, dnearm, PMm)
        front = PM & (near == kinds.index(k)) & (S_["s"] > 0)
        if k != "shadow":
            back = MEAS & (S_["s"] < 0) & (S_["db"] < dnear) & (d_miss > -S_["s"] - 0.5)
        else:
            back = np.zeros((H, W), bool)
        msk = front | back
        o = dict(pixel=dict(e_raw=pix_profile(S_["s"], e_raw, msk), e_in=pix_profile(S_["s"], e_in, msk),
                            e_raw_offsetcorr=pix_profile(S_["s"], e_rawO, msk), n_front=int(front.sum()), n_back=int(back.sum())),
                 xsec=dict(n_seed_all=st["n_seed_all"], n_seed_normal_ok=st["n_seed_normal_ok"], n_strips=st["n_strips"],
                           outward_dir_counts={d: int((st["outdir"] == d).sum()) for d in DIRS},
                           e_raw=prof(strip_matrix(st, e_raw)), e_in=prof(strip_matrix(st, e_in)),
                           e_raw_offsetcorr=prof(strip_matrix(st, e_rawO)),
                           zc_rel_seed=prof(strip_matrix(st, ZCf) - ZC[st["seed_r"], st["seed_c"]][:, None]),
                           missing_frac=(1 - np.isfinite(strip_matrix(st, np.where(MEAS, 1.0, np.nan))).mean(0)).tolist()))
        if fr == "M":
            o["xsec"]["p2pl_R12_corr"] = prof(strip_matrix(st, np.where(INSET & ~NONC, P2PL, np.nan)))
            o["xsec"]["noncorr_rate"] = np.nanmean(strip_matrix(st, np.where(INSET, NONC.astype(float), np.nan)), 0).tolist()
            o["xsec"]["render_label_disagree_frac"] = np.nanmean(
                strip_matrix(st, np.where(INSET, (LR != LAB).astype(float), np.nan)), 0).tolist()
        prof_out[name] = o
        log(name, "strips", st["n_strips"], "of", st["n_seed_all"])
    res["profiles"] = prof_out

    # ================================================================ (3) 블러 커널 검증 + C틀 에지 위치 (발자국 불일치)
    log("kernels")
    st = strips["C_step"]
    L = strip_levels(st, ZCf, LRf)
    Mpost = MEAS & np.isfinite(ZCf)
    Mpre = np.isfinite(ZCf)
    a_m, btw_m, ok_m = strip_alpha(st, L, Zraw[st["r"], st["c"]])
    dl_m = fit_edge(st, a_m)
    hst = L["h"]
    use = ok_m & np.isfinite(dl_m) & (hst >= 1.0) & (np.abs(dl_m) <= 4.5)
    a_m = np.clip(a_m, -0.5, 1.5)
    bkr = np.clip(st["seed_r"] - np.rint(st["nr"]).astype(int), 0, H - 1)
    bkc = np.clip(st["seed_c"] - np.rint(st["nc"]).astype(int), 0, W - 1)
    objstep = LRf[bkr, bkc] != LR[st["seed_r"], st["seed_c"]]
    Am_re = strip_matrix(st, a_m, st["s"] - np.nan_to_num(dl_m)[st["sid"]], RB)
    Am_c = strip_matrix(st, a_m, st["s"], RB)
    meas_re = np.nanmean(Am_re[use], 0)
    meas_c = np.nanmean(Am_c[use], 0)
    w2 = np.abs(RBC) <= 4
    w6 = np.abs(SBC) <= 6
    Em = strip_matrix(st, np.where(MEAS, Zraw - Zref, np.nan))
    ktab = []
    kdetail = {}
    preds = {}
    # 하네스 합성 잡음 (Synth: 실측 고역 법선 RMS 에 맞춘 공간상관 잡음) — 잡음만으로 생기는 사이값 바닥 보정용
    syn = eh.Synth(5)
    NZ = np.nan_to_num(syn.noise_z)
    specs = {name: (lambda Mk, k=k: eh.blur_sep(Zref, Mk, k) if len(k) > 1 else np.where(Mk, Zref, np.nan))
             for name, k in KERNELS.items()}
    # 비선형/잡음 모델 (선형 커널 선택 대상 아님): 에지 보존 KERN5, S0+잡음(S0N), 하네스 SBN(잡음+KERN5 단차 혼합)
    specs["KERN5_ea"] = lambda Mk: blur_ea(Zref, Mk, KERNELS["KERN5"])
    specs["S0N"] = lambda Mk: np.where(Mk, Zref + NZ, np.nan)
    specs["SBN_KERN5"] = lambda Mk: eh.blur_sep(Zref + NZ, Mk, KERNELS["KERN5"])
    specs["SBN_KERN5_ea"] = lambda Mk: blur_ea(Zref + NZ, Mk, KERNELS["KERN5"])
    for name, fn in specs.items():
        k = KERNELS.get(name, KERNELS["KERN5"] if "KERN5" in name else np.array([1.0]))
        for var, Mk in (("post_dropout", Mpost), ("pre_dropout", Mpre)):
            if var == "pre_dropout" and name not in ("none", "KERN5", "box5", "box7", "gauss1", "gauss1.5", "gauss2"):
                continue
            pr = fn(Mk)
            pr = np.where(MEAS, pr, np.nan)
            a_p, btw_p, ok_p = strip_alpha(st, L, pr[st["r"], st["c"]])
            dl_p = fit_edge(st, a_p)
            a_p = np.clip(a_p, -0.5, 1.5)
            u2 = use & ok_p & np.isfinite(dl_p) & (np.abs(dl_p) <= 4.5)
            p_re = np.nanmean(strip_matrix(st, a_p, st["s"] - np.nan_to_num(dl_p)[st["sid"]], RB)[u2], 0)
            p_c = np.nanmean(strip_matrix(st, a_p, st["s"], RB)[u2], 0)
            nb_m = np.bincount(st["sid"][btw_m & (np.abs(st["s"]) <= 4)], minlength=st["n_strips"])[u2]
            nb_p = np.bincount(st["sid"][btw_p & (np.abs(st["s"]) <= 4)], minlength=st["n_strips"])[u2]
            Ep = strip_matrix(st, np.where(MEAS, pr - Zref, np.nan))
            okb = np.isfinite(Ep) & np.isfinite(Em) & (np.abs(Em) <= 1)
            tm_m = np.sum(np.where(okb, Em, 0), 0) / np.maximum(okb.sum(0), 1)
            tm_p = np.sum(np.where(okb, Ep, 0), 0) / np.maximum(okb.sum(0), 1)
            row = dict(kernel=name, taps=len(k), variant=var,
                       realigned_alpha_rms=float(np.sqrt(np.nanmean((meas_re - p_re)[w2] ** 2))),
                       cad_aligned_alpha_rms=float(np.sqrt(np.nanmean((meas_c - p_c)[w2] ** 2))),
                       cad_aligned_depth_trim1_rms_mm=float(np.sqrt(np.nanmean((tm_m - tm_p)[w6] ** 2))),
                       between_px_per_xsec_meas=float(nb_m.mean()), between_px_per_xsec_pred=float(nb_p.mean()),
                       n_strips=int(u2.sum()))
            ktab.append(row)
            if var == "post_dropout":
                preds[name] = pr
                kdetail[name] = dict(realigned_alpha=p_re.tolist(), cad_aligned_alpha=p_c.tolist(), depth_trim1=tm_p.tolist(),
                                     edge_shift_px=qstats(dl_p[u2]))
                if name == "none":
                    dl_none = dl_p
                    depth_meas_trim1 = tm_m
    post = [r for r in ktab if r["variant"] == "post_dropout"]
    # 커널 선택은 선형(단차를 넘어 섞는) 커널 후보 안에서만 (KERNELS). 비선형/잡음 모델은 따로 보고
    bestk = min([r for r in post if r["kernel"] in KERNELS], key=lambda r: r["realigned_alpha_rms"])
    nonlin = {r["kernel"]: r for r in post if r["kernel"] not in KERNELS}
    k5 = [r for r in post if r["kernel"] == "KERN5"][0]
    kn = [r for r in post if r["kernel"] == "none"][0]
    # 발자국 위치 불일치: 측정 에지 δ − 블러 없는 렌더 에지 δ (px, + = 실측 에지가 CAD 발자국 안쪽 = 실측 제품이 작음)
    dd = dl_m - dl_none
    okd = use & np.isfinite(dd)
    foot = dict(n=int(okd.sum()), delta_px=qstats(dd[okd]), frac_abs_ge1=float(np.mean(np.abs(dd[okd]) >= 1)),
                frac_ge1_inside=float(np.mean(dd[okd] >= 1)), frac_le_m1_outside=float(np.mean(dd[okd] <= -1)),
                by_outward_dir={d: qstats(dd[okd & (st["outdir"] == d)]) for d in DIRS},
                by_body={str(b): qstats(dd[okd & (LR[st["seed_r"], st["seed_c"]] == b)]) for b in PRODC},
                object_step=qstats(dd[okd & objstep]), self_step=qstats(dd[okd & ~objstep]),
                hist={f"{x:g}": int(np.sum(np.abs(dd[okd] - x) < 0.25)) for x in np.arange(-4, 4.5, 0.5)},
                note="δ = (측정 α 계단 적합 에지) − (블러 없는 렌더 α 계단 적합 에지), px. + = 측정 실루엣이 CAD 발자국 안쪽")
    res["kernel"] = dict(table=ktab, best=bestk, KERN5=k5, none=kn, detail=kdetail,
                         measured=dict(realigned_alpha=meas_re.tolist(), cad_aligned_alpha=meas_c.tolist(),
                                       depth_trim1=depth_meas_trim1.tolist(), edge_shift_px=qstats(dl_m[use])),
                         rb_centers=RBC.tolist(), s_px=SBC.tolist(), n_strips_used=int(use.sum()),
                         step_height=qstats(hst[use]), object_step_strips=int((use & objstep).sum()),
                         note="재정렬: 각 단면에서 α 계단 적합으로 찾은 에지 위치로 s 를 옮긴 뒤 평균 (측정·예측 각자 같은 절차)")
    res["footprint_offset"] = foot
    res["silhouette_shift_probe"] = silhouette_shift_probe(ZCf, LRf)
    log("silhouette shift probe done")
    sub = {}
    for nm_, sm in (("object_step", use & objstep), ("self_step", use & ~objstep)):
        if sm.sum() < 50:
            continue
        mre = np.nanmean(Am_re[sm], 0)
        o = dict(n=int(sm.sum()), meas=mre.tolist())
        for name in dict.fromkeys(("none", "KERN5", "box3", "box5", "box7", "gauss1", "gauss1.5", bestk["kernel"], "KERN5_ea", "S0N",
                                   "SBN_KERN5")):
            a_p, _, ok_p = strip_alpha(st, L, preds[name][st["r"], st["c"]])
            dl_p = fit_edge(st, a_p)
            a_p = np.clip(a_p, -0.5, 1.5)
            pre = np.nanmean(strip_matrix(st, a_p, st["s"] - np.nan_to_num(dl_p)[st["sid"]], RB)[sm & ok_p & np.isfinite(dl_p)], 0)
            o[f"rms_{name}"] = float(np.sqrt(np.nanmean((mre - pre)[w2] ** 2)))
        sub[nm_] = o
    res["kernel"]["by_step_class"] = sub
    kest = dict(series="v4",
                method=("C틀(CAD 렌더 실루엣) 단차 경계 단면 표본(에지 수직, |a|≤0.75 px, 단차 높이 ≥1 mm)에서 정규화 혼합 비율 "
                        "α=(Z−Z_fg)/(Z_bg−Z_fg) 를 계산하고, 단면마다 α 계단 적합으로 에지 위치 δ 를 찾아 재정렬한 평균 ESF 를 "
                        "실측(Zraw, 원본 PCD)과 예측(blur_sep(ZC+O, 측정 유효 픽셀 정규화, 커널 k), 같은 절차)끼리 비교, |s'|≤4 px RMS 최소 커널"),
                kernel=KERNELS[bestk["kernel"]].tolist(), kernel_name=bestk["kernel"],
                fits_better_than_KERN5=bool(bestk["kernel"] != "KERN5" and bestk["realigned_alpha_rms"] < k5["realigned_alpha_rms"]),
                best_realigned_alpha_rms=bestk["realigned_alpha_rms"], KERN5_realigned_alpha_rms=k5["realigned_alpha_rms"],
                none_realigned_alpha_rms=kn["realigned_alpha_rms"],
                between_px_per_xsec=dict(measured=k5["between_px_per_xsec_meas"], **{r["kernel"]: r["between_px_per_xsec_pred"] for r in post}),
                nonlinear_or_noise_models={k: dict(realigned_alpha_rms=v["realigned_alpha_rms"],
                                                    between_px_per_xsec_pred=v["between_px_per_xsec_pred"],
                                                    cad_aligned_depth_trim1_rms_mm=v["cad_aligned_depth_trim1_rms_mm"]) for k, v in nonlin.items()},
                nonlinear_note=("KERN5_ea: 같은 KERN5 를 |Δz|<0.5 mm 이웃에만 적용(에지 보존). S0N: 무블러 렌더+하네스 Synth 잡음. "
                                "SBN_KERN5: 하네스 SBN 과 같은 순방향(잡음 후 KERN5 단차 혼합). SBN_KERN5_ea: 잡음 후 에지 보존 KERN5. "
                                "선형 커널 선택(kernel 필드)에는 넣지 않음"),
                table=ktab, by_step_class={k: {kk: vv for kk, vv in v.items() if kk != "meas"} for k, v in sub.items()},
                footprint_offset_px=dict(median=foot["delta_px"].get("median"), p10=foot["delta_px"].get("p10"),
                                         p90=foot["delta_px"].get("p90"), frac_abs_ge1=foot["frac_abs_ge1"]),
                note="kernel.json 은 만들지 않음 (하네스 기본값 변경은 오케스트레이터 결정). CAD 정렬(재정렬 없음) 지표는 발자국 위치 불일치가 지배하므로 커널 선택에 쓰지 않음.")
    save_json(kest, OUT / "kernel_estimate.json")
    log("best kernel", bestk["kernel"], bestk["realigned_alpha_rms"], "KERN5", k5["realigned_alpha_rms"], "none", kn["realigned_alpha_rms"])

    # ================================================================ (2) 혼합 픽셀 / 스커트
    log("mixed")
    use_all = ok_m & np.isfinite(dl_m) & (hst >= STEP) & (np.abs(dl_m) <= 4.5)
    res["mixed"], between_img, between_h1 = mixed_pixels(Sc["step"], PMc, nearc, dnearc, Zref, st, INSET, NONC, P2PL, preds, use,
                                                         use_all, hst)
    kest["mixing_verdict"] = res["mixed"]["mixing_verdict"]
    save_json(kest, OUT / "kernel_estimate.json")

    # ================================================================ (4) 그림자 경계
    log("shadow")
    res["shadow"] = shadow_analysis(PMm, dnearm, d_miss, mir, mic, Zref, ZCf, LRf, INSET, NONC, P2PL, strips["M_shadow"], ifm)
    res["shadow"]["width_and_normal"] = shadow_width(PMm, dnearm, d_miss, mir, mic, Zref, INSET, NONC, Sm)

    # ================================================================ (5) +0.07 mm 계통 편향 (M틀)
    log("bias")
    res["step_bias"] = step_bias(strips["M_step"], Sm["step"], PMm, nearm, ZCf, LRf, preds, bestk["kernel"], P2PL, INSET, NONC, Zref)
    res["step_bias_db"] = step_bias_db(Sm, nearm, kinds, preds, P2PL, INSET, NONC, Zref, ZCf, LRf)

    # ================================================================ (6) R12 제품 val 경계 band 분해
    log("decomp")
    res["decomposition"] = decomposition(Sm, d_miss, INSET, NONC, P2PL, LOSS, between_img, Zref)
    res["decomposition"]["nonexclusive"] = decomposition_nonexclusive(Sm, d_miss, INSET, NONC, P2PL, LOSS, between_h1)
    save_json(res, OUT / "analysis.json")
    np.savez_compressed(OUT / "plotcache.npz", SBC=SBC, RBC=RBC, delta_fp=dd[okd], delta_dir=st["outdir"][okd])
    log("done")


def silhouette_shift_probe(ZCf, LRf, R=6):
    """실루엣 위치 불일치의 성격 판별 (분석 전용):
    (1) body 별 평가 라벨 발자국(MEAS&LAB==b) 과 CAD 렌더 발자국(LRf==b) 의 IoU 최대 이미지 이동 (du, dv),
    (2) 같은 이동을 깊이 표면에 적용했을 때 (Zraw − ZC_shift) 의 대응 비율·RMS 가 좋아지는지 (자세 측방 오차라면 좋아져야 함),
    (3) 지그 자체 단차 에지(지그 앞, 지그 뒤)의 측정 에지 − CAD 에지 δ (지그 자세 T_jig, 밝은 금속)."""
    out = {}
    for b in (0, 1, 2, 3, 4, 5):
        mc = LRf == b
        mm = MEAS & (LAB == b)
        best_iou, rows = None, []
        for du in range(-R, R + 1):
            for dv in range(-2, 3):
                sm_ = shift(mc, -dv, -du, False)
                iou = float((sm_ & mm).sum() / max((sm_ | mm).sum(), 1))
                Zs = shift(ZCf, -dv, -du, np.nan)
                Ls = shift(LRf, -dv, -du, -9)
                m = MEAS & VALID & (LAB == b) & (Ls == b)
                e = ((Zraw - Zs) * RAYN * np.maximum(COS, 0.3))[m]
                e = e[np.isfinite(e)]
                med = float(np.median(e))
                inl = np.abs(e - med) <= TAU
                rows.append(dict(du=du, dv=dv, iou=iou, depth_ratio=float(inl.mean()), depth_rms=float(np.sqrt(np.mean((e[inl] - med) ** 2))), n=int(len(e))))
        r0 = [r for r in rows if r["du"] == 0 and r["dv"] == 0][0]
        bi = max(rows, key=lambda r: r["iou"])
        bd = max(rows, key=lambda r: r["depth_ratio"])
        out[f"label{b}"] = dict(no_shift=r0, best_iou_shift=bi, best_depth_ratio_shift=bd,
                                depth_at_best_iou_shift=dict(depth_ratio=bi["depth_ratio"], depth_rms=bi["depth_rms"]))
    # 지그 자체 단차
    J = MEAS & (LRf == 0) & np.isfinite(ZC)
    T, _, _ = classify(J, ZC, LR)
    st = build_strips(T["step"][0], *grad_dir(fill_nan(ZCf), -1.0), lambda sr, sc, br, bc: (ZCf[br, bc] - ZC[sr, sc]) >= STEP)
    L = strip_levels(st, ZCf, LRf)
    a_m, _, ok = strip_alpha(st, L, Zraw[st["r"], st["c"]])
    dl = fit_edge(st, a_m)
    a_p, _, okp = strip_alpha(st, L, np.where(MEAS, ZCf, np.nan)[st["r"], st["c"]])
    dlp = fit_edge(st, a_p)
    use = ok & okp & np.isfinite(dl) & np.isfinite(dlp) & (L["h"] >= 1)
    dd = (dl - dlp)[use]
    out["jig_self_step_delta_px"] = dict(all=qstats(dd), by_outward_dir={d: qstats(dd[st["outdir"][use] == d]) for d in DIRS})
    out["note"] = ("IoU 이동: 측정 라벨 발자국에 맞추려면 CAD 렌더 발자국을 (du, dv) px 옮겨야 함 (− = CAD 를 −u 쪽으로). "
                   "깊이 비율이 이동 없이 최대면 표면 자세는 맞고 실루엣만 어긋난 것 (자세 측방 오차 아님)")
    return out


def mixed_pixels(Sst, PM, near, dnear, Zref, st, INSET, NONC, P2PL, preds, use, use_all, hst):
    """C틀 단차 경계 근처 측정 픽셀의 전경/배경 사이 값(혼합) 분류. 전경·배경 깊이 = 가장 가까운 앞/뒤 경계 픽셀의 (ZC+O)."""
    s, df, db = Sst["s"], Sst["df"], Sst["db"]
    fr, fc = Sst["fi"]
    br, bc = Sst["bi"]
    zone = MEAS & np.isfinite(Zraw) & (np.abs(s) <= 4.5) & (((s > 0) & PM & (near == 0)) | ((s < 0) & (db < dnear)))
    Zfg = np.where(s > 0, Zref, Zref[fr, fc])
    Zbg = np.where(s > 0, Zref[br, bc], Zref)
    hh = Zbg - Zfg
    zone &= hh >= STEP
    out = {}
    btw_main = None
    for tm in (0.10, TAU_MIX, 0.25):
        btw = zone & (Zraw > Zfg + tm) & (Zraw < Zbg - tm)
        out[f"tau{tm:g}"] = dict(
            n_between=int(btw.sum()), n_front_inside_cad_footprint=int((btw & (s > 0)).sum()),
            n_back_outside_cad_footprint=int((btw & (s < 0)).sum()),
            by_s_px={f"{k + 0.5:g}": int((btw & (s >= k) & (s < k + 1)).sum()) for k in range(-5, 5)},
            n_in_fixed_eval_set=int((btw & INSET).sum()), n_in_fixed_eval_set_val=int((btw & INSET & (SPL == 1)).sum()),
            n_in_eval_outside_cad_footprint=int((btw & INSET & (s < 0)).sum()),
            n_noncorr_R12=int((btw & NONC).sum()), n_noncorr_R12_val=int((btw & NONC & (SPL == 1)).sum()),
            share_of_all_noncorr_R12=float((btw & NONC).sum() / max(NONC.sum(), 1)),
            share_of_val_noncorr_R12=float((btw & NONC & (SPL == 1)).sum() / max((NONC & (SPL == 1)).sum(), 1)),
            noncorr_rate_among_eval=float((btw & NONC).sum() / max((btw & INSET).sum(), 1)),
            alpha=qstats(((Zraw - Zfg) / hh)[btw]))
        if tm == TAU_MIX:
            btw_main = btw
    out["zone_pixels"] = int(zone.sum())
    out["zone_pixels_by_s_px"] = {f"{k + 0.5:g}": int((zone & (s >= k) & (s < k + 1)).sum()) for k in range(-5, 5)}
    out["step_height_zone"] = qstats(hh[zone])
    al = (Zraw - Zfg) / hh
    st_frac = {}
    for k in range(-5, 5):
        m = zone & (s >= k) & (s < k + 1) & np.isfinite(al)
        x = al[m]
        if len(x) == 0:
            continue
        st_frac[f"{k + 0.5:g}"] = dict(n=int(len(x)), fg=float(np.mean(np.abs(x) <= 0.15)), bg=float(np.mean(np.abs(x - 1) <= 0.15)),
                                       between=float(np.mean((x > 0.15) & (x < 0.85))), nearer=float(np.mean(x < -0.15)),
                                       beyond=float(np.mean(x > 1.15)), in_eval_set=float(INSET[m].mean()))
    out["alpha_state_by_s_px"] = st_frac
    out["alpha_state_note"] = "C틀 s 기준, α 상태 비율: fg |α|≤0.15, bg |α−1|≤0.15, between 0.15<α<0.85, nearer α<−0.15, beyond α>1.15"
    # 단면 선(정수 간격 최근접 픽셀) 위 사이값 픽셀 폭: 측정 vs 커널 예측 (같은 사이값 정의)
    ts = np.arange(-4, 5)
    lr_ = np.clip(np.rint(st["seed_r"][:, None] + (ts[None] - 0.5) * st["nr"][:, None]).astype(int), 0, H - 1)
    lc_ = np.clip(np.rint(st["seed_c"][:, None] + (ts[None] - 0.5) * st["nc"][:, None]).astype(int), 0, W - 1)
    lin = lr_ * W + lc_
    dup = np.zeros(lin.shape, bool)
    dup[:, 1:] = lin[:, 1:] == lin[:, :-1]

    def width(img_btw):
        return (img_btw[lr_, lc_] & ~dup).sum(1)
    w_m = width(btw_main)[use]
    miss_line = (~MEAS[lr_, lc_] & ~dup)[:, 2:7].sum(1)[use]
    out["width_px_per_xsec"] = dict(measured=dict(hist={str(k): int((w_m == k).sum()) for k in range(0, 6)}, mean=float(w_m.mean()),
                                                  frac_with_any=float((w_m > 0).mean())),
                                    n_xsec=int(len(w_m)), missing_px_within_2px_of_edge_per_xsec_mean=float(miss_line.mean()),
                                    frac_xsec_with_missing_within_2px=float((miss_line > 0).mean()))
    for name in ("none", "KERN5", "box3", "box5", "box7", "gauss1", "gauss1.5", "gauss2", "KERN5_ea", "S0N", "SBN_KERN5", "SBN_KERN5_ea"):
        pr = preds[name]
        bp = zone & (pr > Zfg + TAU_MIX) & (pr < Zbg - TAU_MIX)
        wp = width(bp)[use]
        out["width_px_per_xsec"][name] = dict(mean=float(wp.mean()), frac_with_any=float((wp > 0).mean()), n_between_pixels=int(bp.sum()))
    out["width_px_per_xsec"]["measured_by_outward_dir"] = {d: dict(n=int((st["outdir"][use] == d).sum()),
                                                                   mean=float(w_m[st["outdir"][use] == d].mean()),
                                                                   frac_with_any=float((w_m[st["outdir"][use] == d] > 0).mean()))
                                                           for d in DIRS if (st["outdir"][use] == d).sum() > 0}
    out["width_note"] = ("단면 선(시드에서 법선 방향 정수 간격 s=−4.5..+3.5 px 최근접 픽셀, 중복 제외) 위 사이값 픽셀 수. "
                         "measured=Zraw, none=하네스 S0(무블러 렌더+O), S0N=S0+하네스 Synth 잡음, KERN5=하네스 SB(선형 KERN5, 단차 넘어 혼합), "
                         "SBN_KERN5=하네스 SBN, KERN5_ea=에지 보존 KERN5. 사이값: Z_fg+0.15 < Z < Z_bg−0.15 mm")
    # ---- 보완: 단차 높이 ≥1 mm 로 제한한 혼합 픽셀 수 — 실측 vs S0/S0N/SB/SBN/에지보존 (같은 zone, 같은 정의)
    h1 = zone & (hh >= 1.0)
    models = (("measured", Zraw), ("S0_none", preds["none"]), ("S0N", preds["S0N"]), ("SB_KERN5", preds["KERN5"]),
              ("SBN_KERN5", preds["SBN_KERN5"]), ("KERN5_ea", preds["KERN5_ea"]), ("SBN_KERN5_ea", preds["SBN_KERN5_ea"]))
    cmp = {}
    btw_h1 = None
    for nm_, img in models:
        b = h1 & (img > Zfg + TAU_MIX) & (img < Zbg - TAU_MIX)
        if nm_ == "measured":
            btw_h1 = b
        cmp[nm_] = dict(n_between=int(b.sum()), frac_of_zone=float(b.sum() / max(h1.sum(), 1)),
                        frac_by_s_px={f"{k + 0.5:g}": float((b & (s >= k) & (s < k + 1)).sum() / max((h1 & (s >= k) & (s < k + 1)).sum(), 1))
                                      for k in range(-4, 4)},
                        n_in_fixed_eval_set=int((b & INSET).sum()), n_noncorr_R12=int((b & NONC).sum()))
    cmp["zone_h_ge1_pixels"] = int(h1.sum())
    out["h_ge1_model_compare"] = cmp
    # ---- 보완: 단차 높이별 단면 선 사이값 폭 (α 계단 적합 성공 단면, h ≥ 0.5 mm)
    hb = {}
    for lo_, hi_ in ((0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, np.inf)):
        sel = use_all & (hst >= lo_) & (hst < hi_)
        if sel.sum() < 20:
            continue
        o = dict(n_xsec=int(sel.sum()))
        for nm_, img in models:
            bp = zone & (img > Zfg + TAU_MIX) & (img < Zbg - TAU_MIX)
            wp = width(bp)[sel]
            o[nm_] = dict(mean=float(wp.mean()), frac_with_any=float((wp > 0).mean()))
        hb[f"{lo_:g}-{hi_:g}"] = o
    out["width_by_step_height_mm"] = hb
    wm = out["width_px_per_xsec"]
    v = dict(measured_px_per_line=wm["measured"]["mean"], S0_none=wm["none"]["mean"], S0N=wm["S0N"]["mean"],
             SB_KERN5=wm["KERN5"]["mean"], SBN_KERN5=wm["SBN_KERN5"]["mean"], KERN5_edge_aware=wm["KERN5_ea"]["mean"],
             SBN_KERN5_edge_aware=wm["SBN_KERN5_ea"]["mean"],
             frac_zone_h1=dict(measured=cmp["measured"]["frac_of_zone"], S0N=cmp["S0N"]["frac_of_zone"], SBN_KERN5=cmp["SBN_KERN5"]["frac_of_zone"],
                               SB_KERN5=cmp["SB_KERN5"]["frac_of_zone"], S0_none=cmp["S0_none"]["frac_of_zone"]))
    v["closer_to"] = "S0(무블러)" if abs(v["measured_px_per_line"] - v["S0N"]) < abs(v["measured_px_per_line"] - v["SBN_KERN5"]) else "SB(KERN5 블러)"
    v["excess_over_S0N_px_per_line"] = v["measured_px_per_line"] - v["S0N"]
    v["note"] = "단차 ≥1 mm C틀 단면 선 기준. 실측 사이값 폭이 S0N(잡음만)에 가까우면 카메라 평활은 깊이 단차를 넘어 섞지 않는다"
    out["mixing_verdict"] = v
    skirt = INSET & ~np.isin(LR, PRODC)
    mism = INSET & np.isin(LR, PRODC) & (LR != LAB)
    out["label_outside_cad_footprint"] = dict(
        n=int(skirt.sum()), n_val=int((skirt & (SPL == 1)).sum()), n_noncorr=int((skirt & NONC).sum()),
        n_noncorr_val=int((skirt & NONC & (SPL == 1)).sum()),
        share_of_all_noncorr=float((skirt & NONC).sum() / max(NONC.sum(), 1)),
        share_of_val_noncorr=float((skirt & NONC & (SPL == 1)).sum() / max((NONC & (SPL == 1)).sum(), 1)),
        render_label_counts={str(k): int(v) for k, v in zip(*np.unique(LR[skirt], return_counts=True))},
        overlap_with_between=int((skirt & btw_main).sum()),
        dist_to_cad_step_front_px=qstats(df[skirt]), p2pl_corr=qstats(P2PL[skirt & ~NONC]),
        e_raw=qstats((Zraw - ZC)[skirt]))
    out["label_other_body_in_render"] = dict(n=int(mism.sum()), n_noncorr=int((mism & NONC).sum()))
    return out, btw_main, btw_h1


def shadow_analysis(PM, dnear, d_miss, mir, mic, Zref, ZCf, LRf, INSET, NONC, P2PL, st, iface):
    """M틀: 평가 라벨 제품 측정 픽셀 중 빈 픽셀 근처. 렌더 라벨이 평가 라벨과 같은 점만 (발자국 불일치 제외)."""
    up = -(Zraw - Zref) * RAYN
    up_in = -(Zin - Zref) * RAYN
    upC = -(Zraw - ZC) * RAYN
    dr, dc = mir - np.arange(H)[:, None], mic - np.arange(W)[None, :]
    dirb = np.where(np.abs(dc) >= np.abs(dr), np.where(dc > 0, "+u", "-u"), np.where(dr > 0, "+v", "-v"))
    miss = ~MEAS
    zmax_miss = ndimage.maximum_filter(np.where(miss & np.isfinite(ZCf), ZCf, -np.inf), size=7)
    gap_step = (zmax_miss - ZC) >= STEP
    agree = LR == LAB
    base0 = PM & np.isfinite(Zraw) & (d_miss <= 8.5)
    base = base0 & agree
    interior = PM & agree & (d_miss > 15) & np.isfinite(Zraw) & (dnear > 15)
    out = dict(n_base=int(base0.sum()), n_base_render_agree=int(base.sum()),
               interior_ref=dict(up=qstats(up[interior]), frac_up_gt0p3=float(np.mean(up[interior] > TAU)),
                                 frac_up_gt0p1=float(np.mean(up[interior] > 0.1)),
                                 frac_dn_gt0p3=float(np.mean(up[interior] < -TAU)),
                                 noncorr_rate=float(NONC[interior & INSET].mean())))
    byd = {}
    for d in range(1, 9):
        m = base & (d_miss >= d - 0.5) & (d_miss < d + 0.5)
        mi = m & INSET
        m0 = base0 & (d_miss >= d - 0.5) & (d_miss < d + 0.5)
        byd[str(d)] = dict(up=qstats(up[m]), up_in=qstats(up_in[m]), frac_up_gt0p3=float(np.mean(up[m] > TAU)),
                           frac_up_gt0p1=float(np.mean(up[m] > 0.1)), frac_dn_gt0p3=float(np.mean(up[m] < -TAU)),
                           noncorr_rate=float(NONC[mi].sum() / max(mi.sum(), 1)), n_inset=int(mi.sum()),
                           noncorr_floating_frac=float(np.mean(up[mi & NONC] > 0)) if (mi & NONC).any() else np.nan,
                           p2pl_mean_corr=float(np.nanmean(P2PL[mi & ~NONC])) if (mi & ~NONC).any() else np.nan,
                           render_disagree_frac=float(1 - agree[m0].mean()) if m0.any() else np.nan,
                           noncorr_rate_incl_render_disagree=float(NONC[m0 & INSET].sum() / max((m0 & INSET).sum(), 1)))
    out["by_distance_px"] = byd
    bydir = {}
    for dd in DIRS:
        for d in (1, 2, 3):
            m = base & (dirb == dd) & (d_miss >= d - 0.5) & (d_miss < d + 0.5)
            x = up[m]
            bydir[f"{dd}|d{d}"] = dict(n=int(m.sum()), up_mean=float(np.mean(x)) if m.any() else np.nan,
                                       up_trim1_mean=float(np.mean(x[np.abs(x) <= 1])) if m.any() else np.nan,
                                       up_median=float(np.median(x)) if m.any() else np.nan,
                                       frac_up_gt0p3=float(np.mean(x > TAU)) if m.any() else np.nan,
                                       frac_dn_gt0p3=float(np.mean(x < -TAU)) if m.any() else np.nan,
                                       noncorr_rate=float(NONC[m & INSET].sum() / max((m & INSET).sum(), 1)))
    out["by_direction_to_missing"] = bydir
    out["render_disagree_by_direction"] = {
        f"{dd}|d{d}": dict(n=int((base0 & (dirb == dd) & (d_miss >= d - 0.5) & (d_miss < d + 0.5)).sum()),
                           frac_LR_ne_LAB=float(1 - agree[base0 & (dirb == dd) & (d_miss >= d - 0.5) & (d_miss < d + 0.5)].mean()),
                           noncorr_rate_all=float(NONC[base0 & INSET & (dirb == dd) & (d_miss >= d - 0.5) & (d_miss < d + 0.5)].mean()))
        for dd in DIRS for d in (1, 2, 3)}
    sub = {}
    for nm_, g in (("gap_at_step", gap_step), ("gap_on_surface", ~gap_step)):
        for d in (1, 2, 3):
            m = base & g & (d_miss >= d - 0.5) & (d_miss < d + 0.5)
            sub[f"{nm_}|d{d}"] = dict(n=int(m.sum()), up_mean=float(np.mean(up[m])) if m.any() else np.nan,
                                      up_median=float(np.median(up[m])) if m.any() else np.nan,
                                      frac_up_gt0p3=float(np.mean(up[m] > TAU)) if m.any() else np.nan,
                                      frac_dn_gt0p3=float(np.mean(up[m] < -TAU)) if m.any() else np.nan,
                                      noncorr_rate=float(NONC[m & INSET].sum() / max((m & INSET).sum(), 1)))
    out["by_gap_content"] = sub
    out["gap_content_note"] = "gap_at_step: 7x7 안 빈 픽셀의 CAD 렌더가 자신보다 0.5 mm 이상 깊음(실루엣/투영 그림자), gap_on_surface: 같은 면 결손"
    sil = {}
    PROD = np.isin(LRf, PRODC)
    for (di, dj), nm_ in DIRN.items():
        qMiss = shift(~MEAS, di, dj, False)
        qZ = shift(ZCf, di, dj, np.nan)
        cad_sil = PROD & MEAS & ((qZ - ZC) >= STEP)
        sil[nm_] = dict(cad_silhouette_iface=int(cad_sil.sum()), missing_at_cad_silhouette=int((cad_sil & qMiss).sum()),
                        frac_missing=float((cad_sil & qMiss).sum() / max(cad_sil.sum(), 1)),
                        shadow_iface_measured_frame=int(iface["shadow"][nm_]))
    out["silhouette_dropout_by_dir"] = sil
    adj = miss & ndimage.binary_dilation(PM, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))

    def runlen(Mx, axis):
        A = Mx if axis == 1 else Mx.T
        Lr = np.zeros(A.shape, int)
        for i in range(A.shape[0]):
            d = np.diff(np.r_[0, A[i].astype(np.int8), 0])
            for x0, x1 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
                Lr[i, x0:x1] = x1 - x0
        return Lr if axis == 1 else Lr.T
    Lu, Lv = runlen(miss, 1), runlen(miss, 0)
    out["gap_run_length_px_adjacent_to_product"] = dict(u=qstats(Lu[adj]), v=qstats(Lv[adj]))
    out["gap_pixels_adjacent_to_product"] = int(adj.sum())
    out["gap_render_content_adjacent"] = {str(k): int(v) for k, v in zip(*np.unique(LRf[adj], return_counts=True))}
    Mx = strip_matrix(st, np.where(LR == LAB, up, np.nan))
    out["xsec_up"] = prof(Mx)
    out["xsec_up_by_outward_dir"] = {d: np.nanmedian(Mx[st["outdir"] == d], 0).tolist() for d in DIRS if (st["outdir"] == d).sum() > 20}
    out["xsec_n_by_outward_dir"] = {d: int((st["outdir"] == d).sum()) for d in DIRS}
    out["upC_by_distance_px"] = {str(d): qstats(upC[base & (d_miss >= d - 0.5) & (d_miss < d + 0.5)]) for d in (1, 2, 3, 4)}
    return out


def step_bias(st, Sst, PM, near, ZCf, LRf, preds, bestname, P2PL, INSET, NONC, Zref):
    """M틀 단차(측정 실루엣) 앞쪽 0.5–1 mm 계통 편향: 블러·혼합 예측 / CAD 모서리 처짐(필렛) / 방향 / 높이 / guided 필터."""
    sid, s, r, c = st["sid"], st["s"], st["r"], st["c"]
    lab_seed = LAB[st["seed_r"], st["seed_c"]][sid]
    seedz = Zraw[st["seed_r"], st["seed_c"]][sid]
    zr, zi, zc = Zraw[r, c], Zin[r, c], ZCf[r, c]
    fg = (s > 0) & (LAB[r, c] == lab_seed) & (np.abs(zr - seedz) < STEP + 0.3 * s) & MEAS[r, c]
    agree = LR[r, c] == LAB[r, c]
    lo, hi = MID
    pk5, pb, pn = preds["KERN5"][r, c], preds[bestname][r, c], preds["none"][r, c]
    zref = Zref[r, c]
    p2pl = np.where(INSET[r, c] & ~NONC[r, c], P2PL[r, c], np.nan)
    cosv, raynv = COS[r, c], RAYN[r, c]
    rows = []
    n_dis = 0
    for i in range(st["n_strips"]):
        jj = np.arange(st["bounds"][i], st["bounds"][i + 1])
        j = jj[fg[jj]]
        sj = s[j]
        mid = (sj >= lo) & (sj < hi)
        far = (sj >= 6) & (sj <= 12) & agree[j]
        if mid.sum() < 1 or far.sum() < 3 or np.ptp(sj[far]) == 0:
            continue
        if not agree[j][mid].all():
            n_dis += 1
            continue
        lcad = np.polyfit(sj[far], zc[j][far], 1)
        lmea = np.polyfit(sj[far], zr[j][far], 1)
        drop_cad = np.mean(zc[j][mid] - np.polyval(lcad, sj[mid]))
        drop_meas = np.mean(zr[j][mid] - np.polyval(lmea, sj[mid]))
        e = zr[j] - zc[j]
        ei = zi[j] - zc[j]
        other = jj[LRf[r[jj], c[jj]] != lab_seed[jj]]
        so = s[other]
        sc_edge = float(np.max(so[so < 4])) + 0.5 if (so < 4).any() else np.nan
        rows.append((i, np.mean(e[mid]), np.mean(e[far]), np.mean(ei[mid]), np.mean(ei[far]), drop_cad, drop_meas,
                     np.mean((pk5[j] - zref[j])[mid]), np.mean((pb[j] - zref[j])[mid]), np.mean((pn[j] - zref[j])[mid]),
                     np.nanmean(p2pl[j][mid]) if np.isfinite(p2pl[j][mid]).any() else np.nan,
                     np.mean(cosv[j][mid]), sc_edge, np.mean(-e[mid] * raynv[j][mid] * cosv[j][mid])))
    A = np.array(rows, float)
    idx = A[:, 0].astype(int)
    e_mid, e_far, ei_mid, ei_far, drop, dmeas, pk5m, pbm, pnm, p2m, cosm, cad_edge, hmid = A[:, 1:].T
    rel = e_mid - e_far
    reli = ei_mid - ei_far
    od = st["outdir"][idx]
    seedlab = LAB[st["seed_r"][idx], st["seed_c"][idx]]
    br = np.clip(np.rint(st["seed_r"][idx] - 1.5 * st["nr"][idx]).astype(int), 0, H - 1)
    bc = np.clip(np.rint(st["seed_c"][idx] - 1.5 * st["nc"][idx]).astype(int), 0, W - 1)
    hstep = Zraw[br, bc] - Zraw[st["seed_r"][idx], st["seed_c"][idx]]
    out = dict(window_mm=[0.5, 1.0], window_px=[lo, hi], n_strips=int(len(A)), n_skipped_render_disagree=int(n_dis),
               e_raw_mid=qstats(e_mid), e_in_mid=qstats(ei_mid), e_raw_far6_12px=qstats(e_far),
               e_raw_mid_minus_far=qstats(rel), e_in_mid_minus_far=qstats(reli), h_mid_normal=qstats(hmid),
               p2pl_R12_corr_mid=qstats(p2m),
               pred_none_mid=qstats(pnm), pred_KERN5_mid=qstats(pk5m), pred_best_mid=qstats(pbm), best_kernel=bestname,
               cad_drop_mid=qstats(drop), meas_drop_mid=qstats(dmeas), cad_edge_s_px=qstats(cad_edge))
    ok = np.isfinite(rel) & np.isfinite(drop)
    b, a = np.polyfit(drop[ok], rel[ok], 1)
    b2, a2 = np.polyfit(drop[ok], dmeas[ok], 1)
    out["regress_rel_on_cad_drop"] = dict(slope=float(b), intercept=float(a), corr=float(np.corrcoef(drop[ok], rel[ok])[0, 1]),
                                          meas_drop_on_cad_drop_slope=float(b2), meas_drop_on_cad_drop_intercept=float(a2),
                                          meas_drop_on_cad_drop_corr=float(np.corrcoef(drop[ok], dmeas[ok])[0, 1]),
                                          note="rel = e_mid − e_far ≈ drop_meas − drop_cad. slope≈−1: 측정이 CAD 처짐을 따르지 않음, slope≈0: 측정이 CAD 처짐을 그대로 따름")
    bins = ((-np.inf, -0.02), (-0.02, 0.02), (0.02, 0.06), (0.06, 0.15), (0.15, np.inf))
    out["by_cad_drop"] = {f"{l:g}..{h:g}": dict(n=int(((drop >= l) & (drop < h)).sum()), rel=qstats(rel[(drop >= l) & (drop < h)]),
                                                meas_drop=qstats(dmeas[(drop >= l) & (drop < h)]),
                                                cad_drop=qstats(drop[(drop >= l) & (drop < h)]),
                                                p2pl=qstats(p2m[(drop >= l) & (drop < h)]))
                          for l, h in bins}
    out["by_outward_dir"] = {d: dict(n=int((od == d).sum()), rel=qstats(rel[od == d]), p2pl=qstats(p2m[od == d]),
                                     cad_drop=qstats(drop[od == d]), meas_drop=qstats(dmeas[od == d])) for d in DIRS}
    out["by_body"] = {str(bb): dict(n=int((seedlab == bb).sum()), rel=qstats(rel[seedlab == bb]), p2pl=qstats(p2m[seedlab == bb]),
                                    cad_drop=qstats(drop[seedlab == bb]), meas_drop=qstats(dmeas[seedlab == bb])) for bb in PRODC}
    out["by_meas_step_height"] = {f"{l:g}-{h:g}": dict(n=int(((hstep >= l) & (hstep < h)).sum()), rel=qstats(rel[(hstep >= l) & (hstep < h)]))
                                  for l, h in ((0.5, 1.5), (1.5, 4.0), (4.0, np.inf))}
    out["by_cos"] = {f"{l:g}-{h:g}": dict(n=int(((cosm >= l) & (cosm < h)).sum()), rel=qstats(rel[(cosm >= l) & (cosm < h)]))
                     for l, h in ((0, 0.8), (0.8, 0.95), (0.95, 1.01))}
    out["by_cad_edge_offset"] = {f"{l:g}..{h:g}": dict(n=int(((cad_edge >= l) & (cad_edge < h)).sum()),
                                                       rel=qstats(rel[(cad_edge >= l) & (cad_edge < h)]),
                                                       cad_drop=qstats(drop[(cad_edge >= l) & (cad_edge < h)]))
                                 for l, h in ((-np.inf, -0.5), (-0.5, 0.5), (0.5, 1.5), (1.5, np.inf))}
    out["cad_edge_note"] = "cad_edge_s_px: 측정 실루엣 단면에서 CAD 렌더 라벨이 시드와 달라지는 마지막 위치(+0.5, s<4). 0 = CAD·측정 실루엣 일치, + = CAD 실루엣이 측정 제품 안쪽"
    sm = Sst["s"]
    frontm = PM & (near == 0) & (sm > 0)
    pp = {}
    for k in range(0, 12):
        m = frontm & (sm >= k) & (sm < k + 1) & INSET & ~NONC
        m_all = frontm & (sm >= k) & (sm < k + 1) & INSET
        pp[f"{k + 0.5:g}"] = dict(dev=float(np.nanmean(P2PL[m & (SPL == 0)])), val=float(np.nanmean(P2PL[m & (SPL == 1)])),
                                  dev_render_agree=float(np.nanmean(P2PL[m & (SPL == 0) & (LR == LAB)])),
                                  val_render_agree=float(np.nanmean(P2PL[m & (SPL == 1) & (LR == LAB)])),
                                  n=int(m.sum()), noncorr_rate=float(NONC[m_all].mean()),
                                  render_disagree=float((LR != LAB)[m_all].mean()))
    out["pixel_p2pl_profile_meas_step_front"] = pp
    hK5 = -(preds["KERN5"] - Zref) * RAYN * COS
    hB = -(preds[bestname] - Zref) * RAYN * COS
    hO = -(Zin - Zref) * RAYN * COS
    hC = -(Zin - ZC) * RAYN * COS
    ph = {}
    for k in range(0, 12):
        m = frontm & (sm >= k) & (sm < k + 1) & INSET & ~NONC & (LR == LAB)
        ph[f"{k + 0.5:g}"] = dict(n=int(m.sum()), h_meas_vs_ZC=float(np.nanmean(hC[m])), h_meas_vs_ZC_plus_O=float(np.nanmean(hO[m])),
                                  h_pred_KERN5=float(np.nanmean(hK5[m])), h_pred_best=float(np.nanmean(hB[m])), p2pl=float(np.nanmean(P2PL[m])))
    out["pixel_h_profile_meas_step_front"] = ph
    out["pixel_h_note"] = ("h = −(Z − ref)·RAYN·COS (+ = 표면 위), 대응점·렌더 라벨 일치 점만. h_meas_vs_ZC_plus_O: 12 px 밖 저주파 오프셋 O 제거 후. "
                           "h_pred_*: 커널 블러가 만드는 예측 편향 (블러(ZC+O) − (ZC+O))")
    Mp = strip_matrix(st, np.where(INSET & ~NONC & (LR == LAB), P2PL, np.nan))
    out["xsec_p2pl_by_outward_dir"] = {d: dict(n=int((st["outdir"] == d).sum()), mean=np.nanmean(Mp[st["outdir"] == d], 0).tolist())
                                       for d in DIRS if (st["outdir"] == d).sum() > 20}
    out["xsec_s_px"] = SBC.tolist()
    return out


def decomposition(Sm, d_miss, INSET, NONC, P2PL, LOSS, between, Zref):
    """R12 제품 val, eval_DB < 2 mm band 의 절단 손실·비대응점을 메커니즘별(상호 배타, 우선순위 순)로 근사 분해.
    거리 기준: M틀(측정 실루엣·빈 픽셀) — 평가 집합이 LAB 기준이므로."""
    val = INSET & (SPL == 1)
    band = val & (DB < eh.BAND_MM)
    inter = val & (DB >= eh.BAND_MM)
    sm, dfm = Sm["step"]["s"], Sm["step"]["df"]
    dfl = Sm["flush"]["df"]
    doc = Sm["occl"]["df"]
    inter_loss = float(np.nanmean(LOSS[inter]))
    inter_nc = float(NONC[inter].mean())
    up = -(Zraw - Zref) * RAYN
    cats = []
    taken = np.zeros((H, W), bool)
    allm = {}

    def add(name, m, mech):
        allm[name] = m & band
        m = m & band & ~taken
        taken[...] |= m
        cats.append((name, m, mech))
    add("footprint_mismatch(LR!=LAB)", (LR != LAB), "CAD 발자국-측정 라벨 불일치 (자세·변형·치수; 스커트 포함)")
    add("shadow_edge(d_miss<=3px)", d_miss <= 3.5, "그림자/빈 픽셀 가장자리 측정 이상 (부유 이상점)")
    add("silhouette_mixed(s_M<=2.5px)", (sm > 0) & (dfm <= 2), "측정 실루엣 2.5 px 안 (혼합 픽셀·블러 폭)")
    add("step_bias_zone(2.5<s_M<=10px)", (sm > 0) & (dfm <= 9.5), "측정 실루엣 0.5–2 mm 계통 편향 구간")
    add("flush(d<=10px)", dfl <= 10, "평탄 라벨 경계 (부품 간 이음)")
    add("shadow_far(3<d_miss<=10px)", d_miss <= 10.5, "그림자 경계 원거리 (0.7–2 mm)")
    add("occl(d<=10px)", doc <= 10, "제품이 뒤인 단차 (가려짐)")
    add("other_band", np.ones((H, W), bool), "기타 band (eval_DB 정의 차이·라벨 −1 등)")
    tot_loss = float(np.nansum(LOSS[band]))
    tot_nc = int(NONC[band].sum())
    excess_tot = tot_loss - band.sum() * inter_loss
    rows = []
    for name, m, mech in cats:
        n = int(m.sum())
        Ls = float(np.nansum(LOSS[m]))
        nc = int(NONC[m].sum())
        exc = Ls - n * inter_loss
        rows.append(dict(category=name, mechanism=mech, n=n, point_share=n / max(band.sum(), 1),
                         loss_sum=Ls, loss_share=Ls / tot_loss, mean_loss=Ls / max(n, 1),
                         excess_over_interior=exc, excess_share=exc / excess_tot,
                         n_noncorr=nc, noncorr_share=nc / max(tot_nc, 1), noncorr_rate=nc / max(n, 1),
                         noncorr_excess_over_interior=nc - n * inter_nc,
                         noncorr_up_gt0_frac=float(np.mean(up[m & NONC] > 0)) if (m & NONC).any() else np.nan,
                         p2pl_corr_mean=float(np.nanmean(P2PL[m & ~NONC])) if (m & ~NONC).any() else np.nan,
                         rmse_corr=float(np.sqrt(np.nanmean(P2PL[m & ~NONC] ** 2))) if (m & ~NONC).any() else np.nan,
                         corr_loss_part=float(np.nansum(LOSS[m & ~NONC])), noncorr_loss_part=float(nc * TAU ** 2),
                         mixed_between_pixels=int((m & between).sum()),
                         n_if_first_priority=int(allm[name].sum()), noncorr_if_first_priority=int(NONC[allm[name]].sum())))
    # 발자국 불일치 점: 같은 body 의 CAD 렌더 픽셀이 +u 쪽(1–6 px) 에 있는지 / −u 쪽에 있는지
    fm = cats[0][1]
    fr_, fc_ = np.nonzero(fm)
    side = {}
    for nm_, sgn in (("+u", 1), ("-u", -1), ("+v", 2), ("-v", -2)):
        hit = np.zeros(len(fr_), bool)
        for k in range(1, 7):
            if abs(sgn) == 1:
                cc = np.clip(fc_ + sgn * k, 0, W - 1)
                hit |= LR[fr_, cc] == LAB[fr_, fc_]
            else:
                rr = np.clip(fr_ + (sgn // 2) * k, 0, H - 1)
                hit |= LR[rr, fc_] == LAB[fr_, fc_]
        side[nm_] = dict(frac=float(hit.mean()) if len(hit) else np.nan, noncorr_rate=float(NONC[fr_, fc_][hit].mean()) if hit.any() else np.nan)
    allval = float(np.nanmean(LOSS[val]))
    out = dict(footprint_mismatch_cad_body_side_within_6px=side, band_n=int(band.sum()), band_loss_mean=tot_loss / max(band.sum(), 1), band_loss_sum=tot_loss, band_noncorr=tot_nc,
               band_noncorr_loss_share=float(tot_nc * TAU ** 2 / tot_loss),
               interior_n=int(inter.sum()), interior_loss_mean=inter_loss, interior_noncorr_rate=inter_nc,
               product_val_n=int(val.sum()), product_val_loss_mean=allval, product_val_noncorr=int(NONC[val].sum()),
               product_val_noncorr_in_band_share=float(tot_nc / max(NONC[val].sum(), 1)),
               band_excess_loss_sum=excess_tot, rows=rows,
               priority_note="범주는 위 순서로 상호 배타 배정. n_if_first_priority = 우선순위와 무관하게 해당 조건을 만족하는 band 점 수")
    cf = {"_current": dict(product_val_loss_mean=allval, product_val_ratio=float(1 - NONC[val].mean()),
                           band_loss_mean=tot_loss / max(band.sum(), 1), band_ratio=float(1 - tot_nc / max(band.sum(), 1)))}
    for rrow in rows:
        Lnew = np.nansum(LOSS[val]) - rrow["loss_sum"] + rrow["n"] * inter_loss
        ncnew = NONC[val].sum() - rrow["n_noncorr"] + rrow["n"] * inter_nc
        cf[rrow["category"]] = dict(product_val_loss_mean=float(Lnew / val.sum()), product_val_ratio=float(1 - ncnew / val.sum()))
    out["counterfactual_category_as_interior"] = cf
    dev = INSET & (SPL == 0) & ~NONC
    corr_val = band & ~NONC
    adj = np.zeros((H, W))
    tab = {}
    for k in range(0, 10):
        mk = (sm >= k) & (sm < k + 1) & (sm > 0) & (dfm <= 9.5) & ~(d_miss <= 3.5) & (LR == LAB)
        md = dev & mk & (DB < eh.BAND_MM)
        if md.sum() > 30:
            b = float(np.nanmean(P2PL[md]))
            adj[mk] = b
            tab[f"{k + 0.5:g}"] = dict(n_dev=int(md.sum()), mean_p2pl_dev=b,
                                       mean_p2pl_val=float(np.nanmean(P2PL[corr_val & mk])) if (corr_val & mk).any() else np.nan)
    p2 = P2PL - adj
    Lb = np.where(NONC, TAU ** 2, np.minimum(p2 ** 2, TAU ** 2))
    out["step_profile_bias_removed"] = dict(table=tab, band_loss_mean_before=tot_loss / max(band.sum(), 1),
                                            band_loss_mean_after=float(np.nanmean(Lb[band])),
                                            band_rmse_corr_before=float(np.sqrt(np.nanmean(P2PL[corr_val] ** 2))),
                                            band_rmse_corr_after=float(np.sqrt(np.nanmean(p2[corr_val] ** 2))),
                                            product_val_rmse_before=float(np.sqrt(np.nanmean(P2PL[val & ~NONC] ** 2))),
                                            product_val_rmse_after=float(np.sqrt(np.nanmean(p2[val & ~NONC] ** 2))),
                                            note="비대응점 집합 고정(대응 판정 불변) 근사, dev 평균을 val 에 적용. 정합 결과 아님")
    return out


def shadow_width(PM, dnear, d_miss, mir, mic, Zref, INSET, NONC, Sm=None):
    """(4) 보완: 그림자(빈 픽셀) 경계의 부유 이상점 — 광선 방향(up)·법선 방향(hN=up·COS) 분포, 거리별 초과율, 폭(px), 방향 비대칭.
    렌더 라벨=평가 라벨 점만. 'isolated' = 측정 단차·평탄 경계에서 10 px 이상 떨어진 점 (그림자만의 영향)."""
    up = -(Zraw - Zref) * RAYN
    hN = up * COS
    dr, dc = mir - np.arange(H)[:, None], mic - np.arange(W)[None, :]
    dirb = np.where(np.abs(dc) >= np.abs(dr), np.where(dc > 0, "+u", "-u"), np.where(dr > 0, "+v", "-v"))
    base = PM & np.isfinite(Zraw) & (LR == LAB)
    iso = np.ones((H, W), bool) if Sm is None else (Sm["step"]["df"] > 10) & (Sm["flush"]["df"] > 10)
    dist = np.rint(d_miss).astype(int)
    out = {}

    def curve(m0):
        rows = {}
        for d in range(1, 13):
            m = m0 & (dist == d)
            if m.sum() < 30:
                continue
            mi = m & INSET
            rows[d] = dict(n=int(m.sum()), frac_up_gt0p3=float(np.mean(up[m] > TAU)), frac_hN_gt0p3=float(np.mean(hN[m] > TAU)),
                           frac_hN_lt_m0p3=float(np.mean(hN[m] < -TAU)), up_median=float(np.median(up[m])),
                           noncorr_rate=float(NONC[mi].sum() / max(mi.sum(), 1)),
                           noncorr_floating_frac=float(np.mean(up[mi & NONC] > 0)) if (mi & NONC).any() else np.nan)
        ks = [d for d in rows if 8 <= d <= 12]
        o = dict(by_distance_px={str(d): r for d, r in rows.items()})
        for key in ("frac_up_gt0p3", "frac_hN_gt0p3", "noncorr_rate"):
            if not ks:
                continue
            b = float(np.mean([rows[d][key] for d in ks]))
            exc = {d: rows[d][key] - b for d in rows if d < 8}
            wpx = 0
            for d in sorted(exc):
                if exc[d] >= 0.02:
                    wpx = d
                else:
                    break
            o[f"{key}_baseline_d8_12"] = b
            o[f"{key}_excess"] = {str(d): float(e) for d, e in exc.items()}
            o[f"{key}_width_px"] = int(wpx)
        return o
    out["all"] = curve(base)
    out["isolated"] = curve(base & iso)
    out["isolated_by_direction_to_missing"] = {d: curve(base & iso & (dirb == d)) for d in DIRS}
    near3 = base & (dist <= 3)
    flo = near3 & (up > TAU)
    out["floating_up_distribution_d_le3"] = dict(up_mm=qstats(up[flo]), hN_mm=qstats(hN[flo]), n=int(flo.sum()),
                                                 frac_of_near3=float(flo.sum() / max(near3.sum(), 1)),
                                                 by_direction={d: dict(n=int((flo & (dirb == d)).sum()), up_mm=qstats(up[flo & (dirb == d)]),
                                                                       frac=float((flo & (dirb == d)).sum() / max((near3 & (dirb == d)).sum(), 1)))
                                                               for d in DIRS})
    out["noncorr_up_distribution_d_le3"] = dict(up_mm=qstats(up[near3 & NONC]), frac_up_gt0=float(np.mean(up[near3 & NONC] > 0)))
    out["note"] = ("up = −(Zraw − (ZC+O))·RAYN (+ = 카메라 쪽으로 뜸), hN = up·COS (법선 방향, p2pl 과 같은 축). "
                   "폭 = 거리 d(px, 최근접 빈 픽셀까지 EDT, 1 = 인접) 에서 기준(d 8–12 평균) 대비 초과가 0.02 이상인 마지막 d")
    return out


def step_bias_db(Sm, nearm, kinds, preds, P2PL, INSET, NONC, Zref, ZCf, LRf):
    """(5) 보완: 고정 평가 집합(R12 대응점, 렌더 라벨 일치)에서 '가장 가까운 경계 유형' × eval_DB 구간(mm) 별 p2pl 평균과
    블러·혼합 순방향 예측(같은 점의 h_pred = −(pred − (ZC+O))·RAYN·COS)을 비교. 단차 유형은 배경 종류·방향·CAD 평탄도로 층화."""
    hm = -(Zin - Zref) * RAYN * COS
    hC = -(Zin - ZC) * RAYN * COS
    hp = {nm: -(preds[nm] - Zref) * RAYN * COS for nm in ("KERN5", "KERN5_ea", "box3", "gauss1", "gauss0.5")}
    flat = cad_flatness(ZCf, LRf)
    base = INSET & ~NONC & (LR == LAB) & np.isfinite(P2PL)
    DBB = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0))

    def row(m, mall):
        if m.sum() < 20:
            return dict(n=int(m.sum()))
        r = dict(n=int(m.sum()), p2pl_mean=float(P2PL[m].mean()), p2pl_median=float(np.median(P2PL[m])),
                 h_in_vs_ZC=float(hC[m].mean()), h_in_vs_ZC_plus_O=float(hm[m].mean()),
                 cad_flat_frac=float(np.mean(flat[m] < 0.01)), cad_flat_rms_median=float(np.nanmedian(flat[m])),
                 noncorr_rate=float(NONC[mall].sum() / max(mall.sum(), 1)))
        for nm, hh in hp.items():
            r[f"h_pred_{nm}"] = float(np.nanmean(hh[m]))
        return r
    out = dict(by_type={})
    for ti, tn in enumerate(kinds[:3]):
        o = {}
        for sn, sv in (("dev", 0), ("val", 1)):
            for lo, hi in DBB:
                sel = (nearm == ti) & (SPL == sv) & (DB >= lo) & (DB < hi)
                o[f"{sn}|{lo:g}-{hi:g}"] = row(base & sel, INSET & sel)
        out["by_type"][tn] = o
    # 단차 유형 층화: 배경 종류 (가장 가까운 '뒤' 단차 픽셀의 평가 라벨), 방향, CAD 평탄도
    br, bc = Sm["step"]["bi"]
    bg = LAB[br, bc]
    cls = np.full((H, W), "other", dtype=object)
    cls[(bg >= 1) & (bg == LAB)] = "same_body(self_step)"
    cls[(bg >= 1) & (bg != LAB)] = "other_body"
    cls[bg == 0] = "jig(bright_metal)"
    ddr = br - np.arange(H)[:, None]
    ddc = bc - np.arange(W)[None, :]
    dirn = np.where(np.abs(ddc) >= np.abs(ddr), np.where(ddc > 0, "+u", "-u"), np.where(ddr > 0, "+v", "-v"))
    fl = np.where(np.isfinite(flat), np.where(flat < 0.01, "cad_flat(<0.01)", np.where(flat < 0.05, "cad_mild(0.01-0.05)",
                                                                                        "cad_strong(>=0.05)")), "nan")
    fr_, fc_ = Sm["step"]["fi"]
    hstep = Zraw[br, bc] - Zraw[fr_, fc_]
    hcls = np.where(hstep < 2, "h0.5-2", np.where(hstep < 5, "h2-5", np.where(hstep < 15, "h5-15", "h>=15")))
    bodyc = np.where(LAB >= 1, np.char.add("body", np.maximum(LAB, 0).astype(str)), "none")
    bgdir = np.char.add(np.char.add(np.where(bg == 0, "jig", np.where(bg >= 1, "self", "other")), "|"), dirn.astype(str))
    strat = {}
    for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0)):
        sel = (nearm == 0) & (DB >= lo) & (DB < hi)
        o = {}
        for key, img, vals in (("background", cls, ("jig(bright_metal)", "same_body(self_step)", "other_body", "other")),
                               ("direction_to_background", dirn, DIRS),
                               ("cad_flatness", fl, ("cad_flat(<0.01)", "cad_mild(0.01-0.05)", "cad_strong(>=0.05)")),
                               ("measured_step_height_mm", hcls, ("h0.5-2", "h2-5", "h5-15", "h>=15")),
                               ("body", bodyc, tuple(f"body{b}" for b in PRODC)),
                               ("background_x_direction", bgdir, tuple(f"{a}|{d}" for a in ("jig", "self") for d in DIRS))):
            o[key] = {}
            for v in vals:
                mm = sel & (img == v)
                o[key][v] = dict(val=row(base & mm & (SPL == 1), INSET & mm & (SPL == 1)),
                                 dev=row(base & mm & (SPL == 0), INSET & mm & (SPL == 0)))
        strat[f"{lo:g}-{hi:g}"] = o
    out["step_stratified"] = strat
    # 평탄 라벨 경계(깊이 단차 없음)의 이웃 종류별 — 밝은 지그와 어두운 제품의 명암 경계만 있고 깊이 단차가 없는 대조군
    fbr, fbc = Sm["flush"]["bi"]
    fbg = LAB[fbr, fbc]
    fcls = np.where(fbg == 0, "jig(bright_metal)", np.where(fbg >= 1, "other_body", "other"))
    fst = {}
    for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0)):
        sel = (nearm == 2) & (DB >= lo) & (DB < hi)
        fst[f"{lo:g}-{hi:g}"] = {v: dict(val=row(base & sel & (fcls == v) & (SPL == 1), INSET & sel & (fcls == v) & (SPL == 1)),
                                         dev=row(base & sel & (fcls == v) & (SPL == 0), INSET & sel & (fcls == v) & (SPL == 0)))
                                 for v in ("jig(bright_metal)", "other_body", "other")}
    out["flush_stratified_by_neighbor"] = fst
    v = {}
    for sn in ("dev", "val"):
        for b in ("0-0.5", "0.5-1", "1-2"):
            r = out["by_type"]["step"][f"{sn}|{b}"]
            if "p2pl_mean" not in r:
                continue
            v[f"{sn}|{b}"] = dict(p2pl_mean=r["p2pl_mean"], pred_KERN5=r["h_pred_KERN5"], pred_KERN5_ea=r["h_pred_KERN5_ea"],
                                  unexplained_after_KERN5=r["p2pl_mean"] - r["h_pred_KERN5"],
                                  unexplained_after_KERN5_ea=r["p2pl_mean"] - r["h_pred_KERN5_ea"])
    out["verdict_table"] = v
    out["note"] = ("p2pl·h 부호: + = 표면 위(카메라 쪽). 선형 블러·혼합은 더 깊은 배경과 섞으므로 앞(제품) 쪽에 음(−)의 편향만 만들 수 있다. "
                   "h_pred_* 는 (ZC+O) 에 커널을 적용한 예측 편향 (O: 경계 12 px 밖 저주파 오프셋). nearest type: M틀 df 최소 유형. "
                   "cad_flatness: CAD 렌더 9×9(≈1.9 mm) 같은 라벨 국소 평면 잔차 RMS")
    return out


def decomposition_nonexclusive(Sm, d_miss, INSET, NONC, P2PL, LOSS, between_h1):
    """(6) 보완: 메커니즘 지표(겹침 허용)별 band 점·손실·비대응 비중. 합은 1 을 넘을 수 있다."""
    val = INSET & (SPL == 1)
    band = val & (DB < eh.BAND_MM)
    inter = val & (DB >= eh.BAND_MM)
    il = float(np.nanmean(LOSS[inter]))
    inc = float(NONC[inter].mean())
    sm, dfm, dfl = Sm["step"]["s"], Sm["step"]["df"], Sm["flush"]["df"]
    tot_l = float(np.nansum(LOSS[band]))
    tot_nc = int(NONC[band].sum())
    exc_tot = tot_l - band.sum() * il
    masks = {"skirt: LAB=제품 & CAD 렌더=지그/마그넷/없음": ~np.isin(LR, PRODC),
             "footprint_mismatch_any: LR!=LAB": LR != LAB,
             "shadow_edge: d_miss<=3px": d_miss <= 3.5,
             "shadow_far: 3<d_miss<=10px": (d_miss > 3.5) & (d_miss <= 10.5),
             "measured_silhouette_le2.5px": (sm > 0) & (dfm <= 2),
             "step_zone_2.5-10px": (sm > 0) & (dfm > 2) & (dfm <= 9.5),
             "mixed_between_pixels(C틀, h>=1mm)": between_h1,
             "flush_le10px": dfl <= 10}
    rows = {}
    for nm, m in masks.items():
        mb = band & m
        n = int(mb.sum())
        Ls = float(np.nansum(LOSS[mb]))
        nc = int(NONC[mb].sum())
        rows[nm] = dict(n=n, loss_share=Ls / tot_l, excess_share=(Ls - n * il) / exc_tot, n_noncorr=nc, noncorr_share=nc / max(tot_nc, 1),
                        noncorr_share_of_all_val=nc / max(int(NONC[val].sum()), 1), noncorr_rate=nc / max(n, 1),
                        noncorr_excess=float(nc - n * inc))
    return dict(rows=rows, note="겹침 허용 (같은 점이 여러 지표에 들어감). 상호 배타 분해는 rows(우선순위) 참고")


# ============================================================================ 그림
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", magenta="#e87ba4", green="#008300",
             violet="#4a3aa7", red="#e34948", ink="#0b0b0b", ink2="#52514e", grid="#e4e3df")
    R = json.loads((OUT / "analysis.json").read_text())
    K = json.loads((OUT / "kernel_estimate.json").read_text())
    pc = np.load(OUT / "plotcache.npz")

    def style(a, zero=True):
        a.grid(True, color=C["grid"], lw=0.6)
        if zero:
            a.axhline(0, color=C["ink2"], lw=0.8)
        a.axvline(0, color=C["ink2"], lw=0.8, ls=":")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)

    # fig1: 유형별 단면 프로파일 (열 = 유형, 행 = C틀 프로파일 / 비율, M틀 프로파일 / 비율)
    fig, ax = plt.subplots(4, 3, figsize=(17, 13), gridspec_kw=dict(height_ratios=[2.2, 1, 2.2, 1]), sharex=True)
    cols = [("step", "(a) 단차 경계"), ("shadow", "(b) 그림자/빈 픽셀 경계"), ("flush", "(c) 평탄 라벨 경계")]
    for fi, (fr, ftxt) in enumerate((("C", "C틀(CAD 실루엣)"), ("M", "M틀(측정 실루엣)"))):
        for j, (k, t) in enumerate(cols):
            a = ax[2 * fi, j]
            P = R["profiles"][f"{fr}_{k}"]["xsec"]
            sx = np.array(P["e_raw"]["s_px"])
            a.fill_between(sx, P["e_raw"]["p25"], P["e_raw"]["p75"], color=C["blue"], alpha=0.18, lw=0, label="Zraw−ZC 25–75 %")
            a.plot(sx, P["e_raw"]["median"], color=C["blue"], lw=2, label="Zraw−ZC 중앙값")
            a.plot(sx, P["e_raw"]["trim1_mean"], color=C["blue"], lw=1.2, ls="--", label="Zraw−ZC 절사평균(|e|≤1 mm)")
            a.plot(sx, P["e_in"]["median"], color=C["orange"], lw=1.5, ls="-.", label="Zin(guided1.0)−ZC 중앙값")
            a.set_title(f"{t} — {ftxt}, 단면 {P['n_strips']}개", fontsize=10)
            a.set_ylim(-0.5, 0.5)
            a.set_xlim(-10, 10)
            style(a)
            b = ax[2 * fi + 1, j]
            b.plot(sx, P["e_raw"]["frac_abs_gt1"], color=C["red"], lw=1.8, label="|e|>1 mm 비율 (다른 면을 봄)")
            b.plot(sx, P["missing_frac"], color=C["ink2"], lw=1.5, ls="--", label="빈 픽셀 비율")
            b.set_ylim(0, 1)
            style(b, zero=False)
        ax[2 * fi, 0].set_ylabel("e = Z측정 − Z_CAD (mm, + = 깊음/아래)")
        ax[2 * fi + 1, 0].set_ylabel("비율")
    for j in range(3):
        ax[3, j].set_xlabel("부호 거리 s (px, 1 px≈0.207 mm; 제품 +, 배경/빈 −)")
    ax[0, 0].legend(fontsize=7.5, loc="upper left")
    ax[1, 0].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_boundary_profiles.png", dpi=110)
    plt.close(fig)

    # fig2: 커널 검증 (재정렬 ESF) + 발자국 오프셋
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.9))
    a = ax[0]
    Kd = R["kernel"]
    rb = np.array(Kd["rb_centers"])
    a.plot(rb, Kd["measured"]["realigned_alpha"], color=C["ink"], lw=2.4, marker="o", ms=3, label="실측 Zraw")
    best = K["kernel_name"]
    show = list(dict.fromkeys(["none", "KERN5", "KERN5_ea", "SBN_KERN5"]))[:4]
    post = {r["kernel"]: r for r in K["table"] if r["variant"] == "post_dropout"}
    for cname, col in zip(show, (C["ink2"], C["violet"], C["orange"], C["aqua"])):
        a.plot(rb, Kd["detail"][cname]["realigned_alpha"], color=col, lw=1.5, ls="--", marker=".", ms=3,
               label=f"예측 {cname} (RMS {post[cname]['realigned_alpha_rms']:.3f})")
    a.set_xlim(-5, 5)
    a.set_ylim(-0.15, 1.15)
    a.set_title(f"단차 경계 재정렬 ESF (단면 {Kd['n_strips_used']}개, 단차≥1 mm)", fontsize=10)
    a.set_xlabel("측정 에지 기준 s' (px)")
    a.set_ylabel("α = (Z−Z_fg)/(Z_bg−Z_fg)")
    style(a)
    a.legend(fontsize=7.5)
    a = ax[1]
    tab = list(post.values())
    names = [r["kernel"] for r in tab]
    y = np.arange(len(names))
    a.barh(y, [r["realigned_alpha_rms"] for r in tab], height=0.6, color=C["blue"])
    for i, r in enumerate(tab):
        a.text(r["realigned_alpha_rms"] + 0.002, i, f"사이값 {r['between_px_per_xsec_pred']:.2f} px/단면", va="center", fontsize=7.5,
               color=C["ink2"])
    a.set_yticks(y)
    a.set_yticklabels(names, fontsize=8)
    a.invert_yaxis()
    a.set_xlabel("재정렬 ESF RMS (|s'|≤4 px, α 단위)")
    a.set_title(f"커널별 ESF 적합 (실측 사이값 {tab[0]['between_px_per_xsec_meas']:.2f} px/단면)", fontsize=10)
    a.grid(True, axis="x", color=C["grid"], lw=0.6)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    a = ax[2]
    dfp, ddir = pc["delta_fp"], pc["delta_dir"]
    bins = np.arange(-5.25, 5.3, 0.5)
    for d, col in zip(DIRS, (C["blue"], C["orange"], C["aqua"], C["violet"])):
        hcount, _ = np.histogram(dfp[ddir == d], bins)
        a.plot((bins[:-1] + bins[1:]) / 2, hcount / max(len(dfp[ddir == d]), 1), color=col, lw=1.8, marker=".",
               label=f"바깥 방향 {d} (n={int((ddir == d).sum())}, 중앙 {np.median(dfp[ddir == d]):+.1f})")
    a.set_xlabel("측정 에지 − CAD 에지 δ (px, + = 측정 제품이 CAD 발자국 안쪽)")
    a.set_ylabel("단면 비율")
    a.set_title("실루엣 위치 불일치 분포 (C틀 단차, R12 자세)", fontsize=10)
    style(a, zero=False)
    a.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_kernel_validation.png", dpi=120)
    plt.close(fig)

    # fig3: 그림자 경계
    Sh = R["shadow"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.7))
    a = ax[0]
    ds = np.arange(1, 9)
    a.plot(ds, [Sh["by_distance_px"][str(d)]["frac_up_gt0p3"] for d in ds], color=C["red"], marker="o", lw=2, label="위로 뜬 이상점 (up>0.3 mm)")
    a.plot(ds, [Sh["by_distance_px"][str(d)]["frac_dn_gt0p3"] for d in ds], color=C["blue"], marker="s", lw=2, label="아래 이상점 (up<−0.3 mm)")
    a.plot(ds, [Sh["by_distance_px"][str(d)]["noncorr_rate"] for d in ds], color=C["ink2"], marker="^", lw=1.5, ls="--",
           label="R12 비대응률 (평가점)")
    wn = Sh["width_and_normal"]["isolated"]["by_distance_px"]
    dsi = [int(k) for k in wn if int(k) <= 8]
    a.plot(dsi, [wn[str(d)]["frac_hN_gt0p3"] for d in dsi], color=C["magenta"], marker="D", lw=1.5, ls="-.",
           label="법선 방향 hN>0.3 (단차·평탄 경계 10 px 밖)")
    a.axhline(Sh["interior_ref"]["frac_up_gt0p3"], color=C["red"], lw=1, ls=":")
    a.axhline(Sh["interior_ref"]["noncorr_rate"], color=C["ink2"], lw=1, ls=":")
    a.set_xlabel("최근접 빈 픽셀까지 거리 (px)")
    a.set_ylabel("비율")
    a.set_title("그림자 경계: 거리별 이상점 비율 (점선 = 내부 기준)", fontsize=10)
    style(a, zero=False)
    a.legend(fontsize=8)
    a = ax[1]
    for d, col in zip(DIRS, (C["blue"], C["orange"], C["aqua"], C["violet"])):
        vv = [Sh["by_direction_to_missing"][f"{d}|d{k}"]["frac_up_gt0p3"] for k in (1, 2, 3)]
        a.plot((1, 2, 3), vv, marker="o", color=col, lw=2, label=f"빈 픽셀이 {d} 쪽 (n={Sh['by_direction_to_missing'][f'{d}|d1']['n']})")
    a.set_xlabel("빈 픽셀까지 거리 (px)")
    a.set_ylabel("up>0.3 mm 비율")
    a.set_title("빈 쪽 방향별 부유 이상점 비율", fontsize=10)
    style(a, zero=False)
    a.legend(fontsize=8)
    a = ax[2]
    sil = Sh["silhouette_dropout_by_dir"]
    a.bar(np.arange(4), [sil[d]["frac_missing"] for d in DIRS], color=C["blue"], width=0.6)
    for i, d in enumerate(DIRS):
        a.text(i, sil[d]["frac_missing"] + 0.01, f"{sil[d]['missing_at_cad_silhouette']}/{sil[d]['cad_silhouette_iface']}", ha="center",
               fontsize=8, color=C["ink2"])
    a.set_xticks(np.arange(4))
    a.set_xticklabels([f"배경이 {d} 쪽" for d in DIRS])
    a.set_ylabel("CAD 실루엣 바깥 이웃이 빈 픽셀인 비율")
    a.set_title("CAD 실루엣(제품 앞) 결손: 방향 비대칭", fontsize=10)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_shadow_boundary.png", dpi=120)
    plt.close(fig)

    # fig4: 분해
    De = R["decomposition"]
    rows = De["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(16, 4.9))
    nm = [r["category"] for r in rows]
    y = np.arange(len(nm))
    a = ax[0]
    a.barh(y + 0.2, [r["loss_share"] for r in rows], height=0.38, color=C["blue"], label="절단 손실 비중")
    a.barh(y - 0.2, [r["excess_share"] for r in rows], height=0.38, color=C["orange"], label="내부 대비 초과 손실 비중")
    a.axvline(0, color=C["ink2"], lw=0.8)
    a.set_yticks(y)
    a.set_yticklabels(nm, fontsize=8)
    a.invert_yaxis()
    a.set_xlabel("band(<2 mm) 합계 대비 비중")
    a.set_title(f"R12 제품 val 경계 band 절단 손실 분해 (n={De['band_n']}, 평균 {De['band_loss_mean']:.4f})", fontsize=10)
    a.legend(fontsize=8)
    a.grid(True, axis="x", color=C["grid"], lw=0.6)
    a = ax[1]
    a.barh(y, [r["noncorr_share"] for r in rows], height=0.6, color=C["red"])
    for i, r in enumerate(rows):
        a.text(r["noncorr_share"] + 0.005, i, f"{r['n_noncorr']} / {r['n']} (율 {r['noncorr_rate']:.2f})", va="center", fontsize=8,
               color=C["ink2"])
    a.set_yticks(y)
    a.set_yticklabels(nm, fontsize=8)
    a.invert_yaxis()
    a.set_xlabel("band 비대응점 비중")
    a.set_title(f"비대응점 (p2s>0.3) 분해, band 합계 {De['band_noncorr']} (내부 비대응률 {De['interior_noncorr_rate']:.3f})", fontsize=10)
    a.grid(True, axis="x", color=C["grid"], lw=0.6)
    for aa in ax:
        for sp in ("top", "right"):
            aa.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_band_decomposition.png", dpi=120)
    plt.close(fig)

    # fig5: +0.07 계통 편향 (M틀)
    B = R["step_bias"]
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.7))
    a = ax[0]
    pp = B["pixel_p2pl_profile_meas_step_front"]
    ks = sorted(pp, key=float)
    xs = np.array([float(k) for k in ks])
    a.plot(xs * PIX, [pp[k]["dev"] for k in ks], color=C["blue"], marker="o", lw=2, label="R12 p2pl 평균 dev")
    a.plot(xs * PIX, [pp[k]["val"] for k in ks], color=C["orange"], marker="s", lw=2, label="R12 p2pl 평균 val")
    a.plot(xs * PIX, [pp[k]["val_render_agree"] for k in ks], color=C["orange"], marker=".", lw=1.2, ls="--",
           label="val, 렌더 라벨 일치 점만")
    a.axvspan(0.5, 1.0, color=C["yellow"], alpha=0.15, lw=0)
    a.set_xlabel("측정 실루엣으로부터 거리 (mm, 제품 쪽)")
    a.set_ylabel("p2pl (mm, + = 표면 위)")
    a.set_title("측정 단차 경계 앞쪽 p2pl 프로파일 (R12 대응점)", fontsize=10)
    style(a)
    a.legend(fontsize=8)
    a = ax[1]
    SD = R["step_bias_db"]["by_type"]["step"]
    bins_ = ("0-0.5", "0.5-1", "1-2", "2-4")
    x = np.arange(len(bins_))
    series = [("val p2pl", [SD[f"val|{b}"].get("p2pl_mean", np.nan) for b in bins_], C["orange"]),
              ("dev p2pl", [SD[f"dev|{b}"].get("p2pl_mean", np.nan) for b in bins_], C["blue"]),
              ("예측 KERN5(선형, 단차 혼합)", [SD[f"val|{b}"].get("h_pred_KERN5", np.nan) for b in bins_], C["ink2"]),
              ("예측 KERN5 에지 보존", [SD[f"val|{b}"].get("h_pred_KERN5_ea", np.nan) for b in bins_], C["violet"])]
    for i, (lab, vals, col) in enumerate(series):
        a.bar(x + (i - 1.5) * 0.2, vals, width=0.19, color=col, label=lab)
    a.set_xticks(x)
    a.set_xticklabels([f"{b} mm\n(n={SD[f'val|{b}'].get('n', 0)})" for b in bins_], fontsize=8)
    a.set_xlabel("eval_DB 구간 (가장 가까운 경계 = 측정 단차, R12 대응점·렌더 라벨 일치)")
    a.set_ylabel("평균 (mm, + = 표면 위)")
    a.set_title("단차 경계 편향: 실측 p2pl vs 블러·혼합 예측", fontsize=10)
    a.set_ylim(-0.15, 0.12)
    style(a)
    a.legend(fontsize=7.5, loc="lower right")
    a = ax[2]
    ST = R["step_bias_db"]["step_stratified"]["0.5-1"]
    groups = [("background", ("jig(bright_metal)", "same_body(self_step)", "other_body")),
              ("cad_flatness", ("cad_flat(<0.01)", "cad_mild(0.01-0.05)", "cad_strong(>=0.05)")),
              ("direction_to_background", DIRS)]
    labs, vv, vd, cc = [], [], [], []
    for gi, (g, keys) in enumerate(groups):
        for kk in keys:
            r = ST[g][kk]
            labs.append(f"{kk}\n(n={r['val'].get('n', 0)})")
            vv.append(r["val"].get("p2pl_mean", np.nan))
            vd.append(r["dev"].get("p2pl_mean", np.nan))
            cc.append((C["aqua"], C["yellow"], C["violet"])[gi])
    x = np.arange(len(labs))
    a.bar(x - 0.2, vv, width=0.38, color=cc, label="val")
    a.bar(x + 0.2, vd, width=0.38, color=cc, alpha=0.45, label="dev (옅은 색)")
    a.set_xticks(x)
    a.set_xticklabels(labs, fontsize=6.5, rotation=60, ha="right")
    a.set_ylabel("p2pl 평균 (mm), eval_DB 0.5–1 mm")
    a.set_title("0.5–1 mm 단차 편향 층화: 배경 종류 / CAD 평탄도 / 배경 방향", fontsize=10)
    style(a)
    a.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_step_bias.png", dpi=120)
    plt.close(fig)
    print("plots done")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot()
    else:
        main()
        plot()
