"""F007 round5 / Z2: 빈 픽셀(구조광 그림자·구멍)·깊이 불연속 근처 경계점의 기하학적 재추정 (사용자 요청 방향).

가설: 빈 픽셀/깊이 불연속에서 ~2 mm 이내의 측정점은 카메라 평활(5-tap, ~1 mm)·hole repair 로 오염되어 있고,
      그 참 표면은 같은 표면(같은 라벨, 깊이 불연속을 넘지 않는 연결 영역)의 '신뢰 내부점'(경계에서 >= d0) 으로부터
      국소 다항(평면/2차) 외삽으로 추정할 수 있다. 점은 자기 카메라 광선 방향으로만 이동하며, 새 점은 만들지 않는다.

방법 (픽셀 격자: results/f007_diag/spectral/pixel_grid.npz 의 row/col, 747x1032)
  기준 점: guided1.0 PCD (results/f002_v3/pcd_guided1.0.npz, Y3/Y5 와 동일 입력)
  1) 세그먼트: 4-이웃이 모두 유효 ∧ 같은 라벨(고정 eval_sets label) ∧ |Δz| <= JT(0.5 mm/px, 입사각 ~68°) 인 간선의 연결 성분.
  2) 경계 B = 빈 픽셀 ∪ 다른 세그먼트와 맞닿은 픽셀. d_b = 경계까지 거리 (픽셀 EDT × z·pitch, mm).
  3) 후보점: d_b < d0 ∧ label >= 0. 지지점: 같은 세그먼트 ∧ d_b >= d0 ∧ 센서 유효(SOR) ∧ 비산 픽셀 아님 ∧ 반경 r 이내.
  4) 역깊이 국소 다항 적합: y_j = z_i (z_i/z_j - 1) (평면이면 (u,v) 에 정확히 선형) ~ poly_deg(Δcol, Δrow), 가우시안 가중
     σ = r/2, Tukey IRLS (c=0.2 mm, 2 회). z_i' = z_i / (1 + ŷ(0)/z_i).  P_i' = P_i · z_i'/z_i (광선 방향 이동만).
  5) 게이트: 유효 지지점 >= 15, 지지 가중 RMS <= 0.1 mm, |Δ광선| <= 0.3 mm, 정규방정식 조건수 OK. 실패 시 원래 점 유지.
검증 (사전 선언 기준, 결과 보기 전 고정 — CRIT):
  V1 [SYNTHETIC] 참 CAD(노이즈·블러 없음) → guided → Z2: 경계 band 의 (Z2-참)·n RMS <= 0.010 mm (제품, 테두리)
  V2 [SYNTHETIC] 참 CAD + 측정통계 노이즈 + 카메라 5-tap 평활(깊이 에지 혼합 포함) → guided → Z2:
     band RMS(Z2-참) <= 0.95 × RMS(guided-참), 그리고 어떤 d_b 구간에서도 +0.002 mm 초과 악화 없음
  V3 [실측 지그] T_jig 기준 지그 CAD: band 지그 잔차 RMS 변화 <= +0.002 mm, 대응비율 변화 >= -0.005,
     CAD 단차 에지(카운터보어/관통홀/각인) 상단높이 손실·하단 메움 변화 <= 0.02 mm, 상/하 분류 변화 <= 0.02
  V4 [실측 제품] R12 자세 고정, >5 mm 파장(LP σ=0.94 mm) 잔차 성분 변화율 <= 0.10
  선택: 통과 cfg 중 dev 근사 목적함수(R12 강체 + Y3 비강체 메쉬 고정, dev 절단 이차 손실) 최소 — val 미사용.
STEP 2 (통과 시): results/f002_v3/pcd_z2_<cfg>.npz 저장 → SG_PCD_FILTER=z2_<cfg> 로 per-body 강체(R12 설정, multistart) →
  Y3 body 별 선택 설정(results/f007_round4/Y3/selection.json) 비강체 → expt.record (Z2_ 접두).

사용 (src 에서):
  SG_SERIES=v3 SG_PCD_FILTER=guided1.0 SG_RIGID_INIT=R12_piecewise_tukey_multistart ../.venv/bin/python round5_Z2.py prep|validate|select
  SG_SERIES=v3 SG_PCD_FILTER=z2_<cfg> SG_RIGID_INIT=R12_piecewise_tukey_multistart ../.venv/bin/python round5_Z2.py rigid|nonrigid
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "f007_round5" / "Z2"
VAL = OUT / "validation"
SCR = Path("/private/tmp/claude-501/-Users-woojaejoo-Documents-Hardness-smartglass/"
           "319b2bcf-9c07-4a17-8bc2-b11501f9096f/scratchpad/z2")
PITCH = 4.016e-4          # rad/px (diag_spectral)
S0 = 0.2067               # 공칭 픽셀 간격 (diag_preprocess 와 동일, guided 재현용)
JT = 0.5                  # mm: 같은 표면으로 연결하는 4-이웃 최대 깊이 차
TUKEY_C = 0.2
GATE_MOVE = 0.3
GATE_RMS = 0.1
MIN_SUP = 15
KERN5 = np.array([0.18, 0.21, 0.22, 0.21, 0.18])
KERN5 = KERN5 / KERN5.sum()
R12 = "R12_piecewise_tukey_multistart"
Y3_EXP = "Y3_perbody_devsel_trunc"
CRIT = dict(V1_synth_clean_band_rms_product=0.010, V1_synth_clean_band_rms_rim=0.010,
            V2_synth_band_rms_ratio=0.95, V2_synth_bin_worsen_mm=0.002,
            V3_jig_band_rms_increase=0.002, V3_jig_band_ratio_drop=0.005, V3_jig_edge_height_change=0.02,
            V3_jig_edge_class_change=0.02, V4_lp5_change_ratio=0.10)
# 사전 선언 cfg 격자 (작게): d0 = 후보 band 폭이자 지지점 최소 경계거리, r = 지지 반경, deg = 다항 차수
CFGS = [dict(d0=d0, r=d0 + dr, deg=deg) for d0 in (1.0, 2.0) for dr in (1.0, 2.0) for deg in (1, 2)]
D_BINS = ((0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 1e9))


def cfg_name(c):
    return f"d{c['d0']:g}_r{c['r']:g}_p{c['deg']}"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(o, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(o, indent=1, ensure_ascii=False, default=float))


def rstat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), rms=float(np.sqrt(np.mean(x ** 2))), mean=float(np.mean(x)),
                p99_abs=float(np.percentile(np.abs(x), 99)))


# ----------------------------------------------------------------------------------------------- guided1.0 재현 (diag_preprocess 복사)
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def shifted(A, di, dj, fill):
    out = np.full_like(A, fill)
    H, W = A.shape[:2]
    out[max(0, -di):H - max(0, di), max(0, -dj):W - max(0, dj)] = A[max(0, di):H - max(0, -di), max(0, dj):W - max(0, -dj)]
    return out


def flying_flagged(Z):
    valid = np.isfinite(Z)
    s = Z * (S0 / 515.0)
    nvalid = np.zeros(Z.shape, int)
    jump = np.zeros(Z.shape, bool)
    fg = np.full(Z.shape, np.inf)
    bg = np.full(Z.shape, -np.inf)
    for di, dj in NB8:
        Zn = shifted(Z, di, dj, np.nan)
        ok = np.isfinite(Zn) & valid
        nvalid += ok
        jmp = ok & (np.abs(Zn - Z) > s * np.tan(np.radians(80.0)) * np.hypot(di, dj))
        jump |= jmp
        fg = np.where(ok, np.minimum(fg, Zn), fg)
        bg = np.where(ok, np.maximum(bg, Zn), bg)
    mixed = jump & (Z - fg > 0.3) & (bg - Z > 0.3)
    isolated = valid & (nvalid <= 2)
    return (mixed | isolated) & valid


def f_guided(Z, G, r=1.0, eps=0.05 ** 2):
    k = max(1, int(round(r / S0)))
    zr = np.nanmedian(Z)
    I = np.where(G, Z - zr, 0.0)
    g = G.astype(float)
    box = lambda A: ndimage.uniform_filter(A, 2 * k + 1, mode="constant")
    nb = np.maximum(box(g), 1e-12)
    mI = box(I) / nb
    mII = box(I * I) / nb
    var = np.maximum(mII - mI * mI, 0)
    a = var / (var + eps)
    b = mI - a * mI
    ma = box(a * g) / nb
    mb = box(b * g) / nb
    return np.where(G, ma * I + mb + zr, Z)


def blur5(Z, M):
    """[SYNTHETIC] 카메라 분리형 5-tap 평활 (유효 픽셀 정규화, 깊이 에지는 넘어서 혼합 — 그림자(빈 픽셀)는 제외)."""
    zr = np.nanmedian(Z[M])
    A = np.where(M, Z - zr, 0.0)
    g = M.astype(float)
    for ax in (0, 1):
        A = ndimage.convolve1d(A, KERN5, axis=ax, mode="constant")
        g = ndimage.convolve1d(g, KERN5, axis=ax, mode="constant")
    return np.where(M, A / np.maximum(g, 1e-12) + zr, np.nan)


def masked_gauss(A, M, sig_px):
    num = ndimage.gaussian_filter(np.where(M, A, 0.0), sig_px, mode="constant")
    den = ndimage.gaussian_filter(M.astype(float), sig_px, mode="constant")
    return np.where(M, num / np.maximum(den, 1e-9), np.nan)


# ----------------------------------------------------------------------------------------------- 핵심: 세그먼트·경계거리·재추정
def segments(Z, LAB):
    """4-이웃 간선: 둘 다 유효 ∧ 같은 라벨 ∧ |Δz|<=JT. 반환 seg (H,W; 빈 픽셀 -1), 경계 마스크 B."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    H, W = Z.shape
    valid = np.isfinite(Z)
    ids = np.arange(H * W).reshape(H, W)
    rows, cols = [], []
    cut = np.zeros((H, W), bool)
    for di, dj in ((0, 1), (1, 0)):
        a = (slice(0, H - di), slice(0, W - dj))
        b = (slice(di, H), slice(dj, W))
        both = valid[a] & valid[b]
        ok = both & (LAB[a] == LAB[b]) & (np.abs(Z[a] - Z[b]) <= JT)
        rows.append(ids[a][ok]); cols.append(ids[b][ok])
        bad = both & ~ok
        cut[a] |= bad
        cut[b] |= bad
    r = np.concatenate(rows); c = np.concatenate(cols)
    G = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(H * W, H * W))
    _, lab = connected_components(G, directed=False)
    seg = np.where(valid, lab.reshape(H, W), -1)
    B = ~valid | cut
    return seg, B


def boundary_dist_mm(B, Z):
    dpx = ndimage.distance_transform_edt(~B)
    return dpx * np.where(np.isfinite(Z), Z, 500.0) * PITCH


def offsets(r_mm, max_n=320):
    rp = r_mm / 0.2
    st = 1
    while True:
        k = int(np.ceil(rp / st))
        o = [(di * st, dj * st) for di in range(-k, k + 1) for dj in range(-k, k + 1)
             if (di * st) ** 2 + (dj * st) ** 2 <= rp * rp and not (di == 0 and dj == 0)]
        if len(o) <= max_n:
            return np.array(o, int), st, rp
        st += 1


def reestimate(Z, seg, dmm, supp, cand, cfg, chunk=2500):
    """후보 픽셀(cand mask) 의 깊이를 같은 세그먼트·신뢰 지지점의 역깊이 국소 다항으로 재추정.
    반환: Znew (H,W; 비후보/게이트 실패는 원래 값), info dict(per-candidate 배열)."""
    H, W = Z.shape
    offs, st, rp = offsets(cfg["r"])
    di, dj = offs[:, 0], offs[:, 1]
    sig = rp / 2.0
    w_sp = np.exp(-(di ** 2 + dj ** 2) / (2 * sig * sig))
    a = dj / rp; b = di / rp
    if cfg["deg"] == 1:
        PHI = np.stack([np.ones_like(a), a, b], 1)
        ridge = np.array([0.0, 1e-6, 1e-6])
    else:
        PHI = np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], 1)
        ridge = np.array([0.0, 1e-6, 1e-6, 1e-3, 1e-3, 1e-3])
    rr, cc = np.nonzero(cand)
    n = len(rr)
    znew = np.full(n, np.nan)
    nsup = np.zeros(n, int)
    frms = np.full(n, np.nan)
    extrap = np.full(n, np.nan)
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        R = rr[s0:s1, None] + di[None]
        C = cc[s0:s1, None] + dj[None]
        ins = (R >= 0) & (R < H) & (C >= 0) & (C < W)
        Rc, Cc = np.clip(R, 0, H - 1), np.clip(C, 0, W - 1)
        segi = seg[rr[s0:s1], cc[s0:s1]]
        ok = ins & supp[Rc, Cc] & (seg[Rc, Cc] == segi[:, None])
        zi = Z[rr[s0:s1], cc[s0:s1]]
        zj = np.where(ok, Z[Rc, Cc], zi[:, None])
        y = np.where(ok, zi[:, None] * (zi[:, None] / zj - 1.0), 0.0)
        w0 = ok * w_sp[None]
        w = w0.copy()
        for it in range(3):
            A = np.einsum("no,oi,oj->nij", w, PHI, PHI)
            sw = w.sum(1)
            A += (ridge[None, :, None] * np.eye(len(ridge))[None]) * np.maximum(sw, 1e-12)[:, None, None]
            A[sw < 1e-9] = np.eye(len(ridge))
            rhs = np.einsum("no,oi,no->ni", w, PHI, y)
            coef = np.linalg.solve(A, rhs[..., None])[..., 0]
            res = y - coef @ PHI.T
            if it < 2:
                u = np.clip(res / TUKEY_C, -1, 1)
                w = w0 * (1 - u ** 2) ** 2
        sw = w.sum(1)
        cnt = (w > 0.05 * w_sp[None]).sum(1)
        rms = np.sqrt((w * res ** 2).sum(1) / np.maximum(sw, 1e-12))
        cond = np.linalg.cond(A)
        y0 = coef[:, 0]
        zn = zi / (1.0 + y0 / zi)
        cy = (w * (di[None] * 1.0)).sum(1) / np.maximum(sw, 1e-12)
        cx = (w * (dj[None] * 1.0)).sum(1) / np.maximum(sw, 1e-12)
        good = (cnt >= MIN_SUP) & (rms <= GATE_RMS) & np.isfinite(zn) & (cond < 1e8)
        znew[s0:s1] = np.where(good, zn, np.nan)
        nsup[s0:s1] = cnt
        frms[s0:s1] = rms
        extrap[s0:s1] = np.hypot(cx, cy) * zi * PITCH
    Zn = Z.copy()
    dt_ray = np.full(n, np.nan)
    fin = np.isfinite(znew)
    dt_ray[fin] = (znew[fin] - Z[rr[fin], cc[fin]])  # z 변화 (광선 길이 변화 = dz * |ray|/z ≈ dz)
    move = fin & (np.abs(dt_ray) <= GATE_MOVE)
    Zn[rr[move], cc[move]] = znew[move]
    info = dict(rr=rr, cc=cc, moved=move, dz=np.where(move, dt_ray, 0.0), nsup=nsup, fit_rms=frms, extrap_mm=extrap,
                gate_fail_fit=~fin, gate_fail_move=fin & ~move)
    return Zn, info


def run_z2(Z, LAB, valid_sor, cfg, labels_ok):
    """Z (H,W) 기준 깊이 영상 → Z2 깊이 영상. labels_ok: 재추정 대상 라벨 마스크 (H,W)."""
    seg, B = segments(Z, LAB)
    dmm = boundary_dist_mm(B, Z)
    fly = flying_flagged(Z)
    supp = np.isfinite(Z) & valid_sor & ~fly & (dmm >= cfg["d0"])
    cand = np.isfinite(Z) & labels_ok & (dmm < cfg["d0"])
    Zn, info = reestimate(Z, seg, dmm, supp, cand, cfg)
    info["dmm"] = dmm
    return Zn, info


# ----------------------------------------------------------------------------------------------- 준비 (격자·렌더)
def stage_prep():
    from cad_io import load_cached
    from common import RESULTS, load_pcd
    from evaluate import load_sets
    from expt import EXP_DIR
    from scene import CAD_CACHE, CadScene
    from segment import BODIES
    SCR.mkdir(parents=True, exist_ok=True)
    g = np.load(RESULTS / "f007_diag/spectral/pixel_grid.npz")
    row, col = g["row"].astype(int), g["col"].astype(int)
    H, W = row.max() + 1, col.max() + 1
    P = load_pcd()
    Pg = np.load(RESULTS / "f002_v3/pcd_guided1.0.npz")["P"]
    S = load_sets()
    IDX = np.full((H, W), -1, np.int64)
    IDX[row, col] = np.arange(len(P))
    Zraw = np.full((H, W), np.nan); Zraw[row, col] = P[:, 2]
    Zg = np.full((H, W), np.nan); Zg[row, col] = Pg[:, 2]
    LAB = np.full((H, W), -3, np.int64); LAB[row, col] = S["label"]
    VS = np.zeros((H, W), bool); VS[row, col] = S["valid"]
    # guided1.0 재현 검증
    good = np.isfinite(Zraw) & ~flying_flagged(Zraw)
    Zg2 = f_guided(Zraw, good, 1.0)
    rep = dict(H=int(H), W=int(W), missing_frac=float((IDX < 0).mean()),
               guided_replica_max_abs_dz=float(np.nanmax(np.abs(Zg2 - Zg))))
    # CAD 렌더 (같은 픽셀 광선, 지그/마그넷 = T_jig, body = R12)
    parts = load_cached(CAD_CACHE)
    Tz = np.load(EXP_DIR / R12 / "transforms.npz")
    pm = IDX >= 0
    D = P[IDX[pm]] / np.linalg.norm(P[IDX[pm]], axis=1, keepdims=True)
    scenes = [(0, CadScene(parts, groups=("jig",)), S["T_jig"]), (6, CadScene(parts, groups=("magnet",)), S["T_jig"])]
    scenes += [(b, CadScene(parts, groups=("product",), names=ns), Tz[f"T_WC_body{b}"]) for b, (_, ns) in BODIES.items()]
    t = np.full(len(D), np.inf); labr = np.full(len(D), -1); Nc = np.zeros((len(D), 3))
    for code, sc, T in scenes:
        R = T[:3, :3]
        r = sc.raycast(np.tile(T[:3, 3], (len(D), 1)), D @ R.T)
        bt = r["hit"] & (r["t"] < t)
        t[bt] = r["t"][bt]; labr[bt] = code; Nc[bt] = r["n"][bt] @ R
    Nc *= -np.sign((Nc * D).sum(1))[:, None]
    zc = np.where(np.isfinite(t), t * D[:, 2], np.nan)
    ZC = np.full((H, W), np.nan); ZC[pm] = zc
    LR = np.full((H, W), -1); LR[pm] = labr
    NC = np.zeros((H, W, 3)); NC[pm] = Nc
    COS = np.zeros((H, W)); COS[pm] = np.abs((Nc * D).sum(1))
    RAYN = np.ones((H, W)); RAYN[pm] = np.linalg.norm(P[IDX[pm]], axis=1) / P[IDX[pm], 2]
    RIM = np.zeros((H, W), bool); RIM[row, col] = S["rim"]
    SPL = np.full((H, W), -1); SPL[row, col] = S["split"]
    np.savez_compressed(SCR / "prep.npz", IDX=IDX, Zraw=Zraw, Zg=Zg, LAB=LAB, VS=VS, ZC=ZC, LR=LR, NC=NC, COS=COS,
                        RAYN=RAYN, RIM=RIM, SPL=SPL)
    rep["render_label_agreement_product"] = float(np.mean(LR[pm & (LAB >= 1)] == LAB[pm & (LAB >= 1)]))
    jdump(rep, VAL / "prep.json")
    log("prep", rep)


def load_prep():
    z = np.load(SCR / "prep.npz")
    return {k: z[k] for k in z.files}


def img_to_pts(Zn, Zg, IDX, Pg):
    """Z 영상 → 점 (같은 인덱스): 광선 방향 이동 P' = P_g · z'/z_g."""
    Pn = Pg.copy()
    pm = IDX >= 0
    ii = IDX[pm]
    Pn[ii] = Pg[ii] * (Zn[pm] / Zg[pm])[:, None]
    return Pn


# ----------------------------------------------------------------------------------------------- 검증
class Synth:
    """[SYNTHETIC — 방법 검증 전용] CAD 가시 표면을 같은 픽셀 격자(같은 빈 픽셀 마스크)에 렌더한 깊이."""

    def __init__(self, D, seed=5):
        rng = np.random.default_rng(seed)
        self.D = D
        ZC, LR, LAB = D["ZC"], D["LR"], D["LAB"]
        self.M = np.isfinite(D["Zraw"]) & np.isfinite(ZC)
        self.LABs = np.where(self.M, LR, -3)
        self.Ztrue = np.where(self.M, ZC, np.nan)
        cos = np.maximum(D["COS"], 0.3)
        # 실측 고역(σ=3 mm) 잔차 통계: 광선 방향 r_t = (z - z_cad)·|ray|/z, 법선 성분 RMS
        rt = (D["Zraw"] - ZC) * D["RAYN"]
        hp = np.full(ZC.shape, np.nan)
        stats = {}
        for nm, codes in (("product", (1, 2, 3, 4, 5)), ("jig", (0,))):
            Mm = self.M & np.isin(LR, codes) & (LR == LAB) & D["VS"] & (np.abs(rt * D["COS"]) <= 0.3)
            for c in codes:
                Mb = Mm & (LR == c)
                hp[Mb] = (rt - masked_gauss(np.nan_to_num(rt), Mb, 3.0 / 0.2))[Mb]
            stats[nm] = float(np.sqrt(np.nanmean((hp[Mm] * D["COS"][Mm]) ** 2)))
        # 노이즈: 백색 → σ=1 px 가우시안 → (카메라 5-tap 은 측정 단계에서 적용) ; 5-tap 후 HP RMS 가 실측과 같도록 크기 조정
        wn = ndimage.gaussian_filter(rng.normal(size=ZC.shape), 1.0)
        nb = blur5(wn, self.M)
        hpn = np.full(ZC.shape, np.nan)
        noise_n = np.zeros(ZC.shape)
        for nm, codes in (("product", (1, 2, 3, 4, 5)), ("jig", (0,))):
            Mm = self.M & np.isin(LR, codes)
            for c in codes:
                Mb = Mm & (LR == c)
                hpn[Mb] = (nb - masked_gauss(np.nan_to_num(nb), Mb, 3.0 / 0.2))[Mb]
            sc = stats[nm] / np.sqrt(np.nanmean(hpn[Mm] ** 2))
            noise_n[Mm] = wn[Mm] * sc
        self.noise_z = noise_n / cos / D["RAYN"]   # 법선 노이즈 → 광선 → z
        self.stats = dict(real_hp3_normal_rms=stats, model="white→gauss σ=1px→(측정 시 5-tap), HP(σ=3mm) 법선 RMS 를 실측과 일치")

    def measure(self, cond):
        Zt = self.Ztrue
        if cond == "S0_clean":
            Zm = Zt.copy()
        elif cond == "SB_blur":
            Zm = blur5(Zt, self.M)
        else:  # SBN
            Zm = blur5(Zt + self.noise_z, self.M)
        good = self.M & ~flying_flagged(Zm)
        return f_guided(Zm, good, 1.0)


def eval_synth(syn, D, Zg_s, Zz_s, dmm_real):
    """참 대비 법선 오차 e = -(Δz·|ray|/z_cad... ) ≈ -(z_est - z_true)·RAYN·cos."""
    cosn = D["COS"]
    e_g = -(Zg_s - syn.Ztrue) * D["RAYN"] * cosn
    e_z = -(Zz_s - syn.Ztrue) * D["RAYN"] * cosn
    prod = syn.M & (D["LAB"] >= 1) & (syn.LABs == D["LAB"]) & D["VS"]
    rim = prod & D["RIM"]
    jig = syn.M & (D["LAB"] == 0) & (syn.LABs == 0) & D["VS"]
    out = {}
    for rn, Mr in (("product", prod), ("rim", rim), ("jig", jig)):
        o = {}
        for lo, hi in D_BINS:
            m = Mr & (dmm_real >= lo) & (dmm_real < hi)
            o[f"{lo}-{hi if hi < 1e8 else 'inf'}"] = dict(guided=rstat(e_g[m]), z2=rstat(e_z[m]))
        band = Mr & (dmm_real < 2.0)
        o["band_lt2"] = dict(guided=rstat(e_g[band]), z2=rstat(e_z[band]))
        out[rn] = o
    return out


def jig_eval(D, Pn, Pg, SJ, T_jig, jig_idx, dmm_pt, Edist, top_cad, step_reg, zc_pt):
    from scene import transform
    out = {}
    for nm, PP in (("guided", Pg), ("z2", Pn)):
        c = SJ.closest(transform(T_jig, PP[jig_idx]))
        inl = c["dist"] <= 0.3
        o = {}
        for lo, hi in D_BINS:
            m = (dmm_pt >= lo) & (dmm_pt < hi)
            o[f"{lo}-{hi if hi < 1e8 else 'inf'}"] = dict(rms=float(np.sqrt(np.mean(c["p2pl"][m & inl] ** 2))),
                                                          mean=float(np.mean(c["p2pl"][m & inl])), ratio=float(inl[m].mean()),
                                                          n=int(m.sum()))
        band = dmm_pt < 2.0
        o["band_lt2"] = dict(rms=float(np.sqrt(np.mean(c["p2pl"][band & inl] ** 2))), ratio=float(inl[band].mean()),
                             n=int(band.sum()))
        # CAD 단차 에지 (카운터보어/관통홀/각인 등): 광선 깊이 차 dz = z_meas - z_cad
        dz = PP[jig_idx, 2] - zc_pt
        st = step_reg & np.isfinite(dz) & (np.abs(dz) <= 0.5)
        near = st & (Edist <= 0.4)
        o["edge"] = dict(top_height_loss=float(np.mean(dz[near & top_cad])), bottom_fill=float(-np.mean(dz[near & ~top_cad])),
                         n_near=int(near.sum()))
        out[nm] = o
    return out


def stage_validate():
    from cad_io import load_cached
    from common import RESULTS
    from evaluate import load_sets
    from expt import EXP_DIR
    from nonrigid_experiments import bodies
    from scene import CAD_CACHE, CadScene, transform
    from segment import BODIES
    D = load_prep()
    S = load_sets()
    Pg = np.load(RESULTS / "f002_v3/pcd_guided1.0.npz")["P"]
    IDX = D["IDX"]; pm = IDX >= 0
    parts = load_cached(CAD_CACHE)
    SJ = CadScene(parts, groups=("jig",))
    BSC = {b: CadScene(parts, groups=("product",), names=ns) for b, (_, ns) in BODIES.items()}
    Tz = np.load(EXP_DIR / R12 / "transforms.npz")
    T12 = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
    # Y3 비강체 메쉬 (dev 근사 목적함수용, 고정)
    B = bodies()
    Vz = np.load(EXP_DIR / Y3_EXP / "deformed_vertices.npz")
    Ty = np.load(EXP_DIR / Y3_EXP / "transforms.npz")
    TY3 = {b: Ty[f"T_WC_body{b}"] for b in BODIES}
    Y3S = {}
    for b, db in B.items():
        db.V = np.vstack([Vz[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        Y3S[b] = db.scene()
    lab, valid, split = S["label"], S["valid"], S["split"]
    prod_idx = np.nonzero((lab >= 1) & valid)[0]
    row, col = np.nonzero(pm)  # (unused order) ; per-point row/col:
    rowp = np.zeros(len(Pg), int); colp = np.zeros(len(Pg), int)
    rr, cc = np.nonzero(pm); rowp[IDX[pm]] = rr; colp[IDX[pm]] = cc

    def prod_res(PP, Tset, scs, ii):
        p2pl = np.full(len(PP), np.nan); d = np.full(len(PP), np.nan)
        for b in BODIES:
            jj = ii[lab[ii] == b]
            c = scs[b].closest(transform(Tset[b], PP[jj]))
            p2pl[jj], d[jj] = c["p2pl"], c["dist"]
        return p2pl, d

    def trunc_loss(p2pl, d, ii):
        return float(np.mean(np.where(d[ii] <= 0.3, np.minimum(p2pl[ii] ** 2, 0.09), 0.09)))

    dev_idx = prod_idx[split[prod_idx] == 0]
    g_r12 = prod_res(Pg, T12, BSC, prod_idx)
    g_y3 = prod_res(Pg, TY3, Y3S, prod_idx)
    # 지그 에지 (CAD 렌더 기준)
    ZC, LR = D["ZC"], D["LR"]
    jr = LR == 0
    E = np.zeros(ZC.shape, bool)
    for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        E |= jr & (shifted(LR, di, dj, -1) == 0) & (np.abs(shifted(ZC, di, dj, np.nan) - ZC) > 0.1)
    Ed = ndimage.distance_transform_edt(~E) * 0.207
    wpx = 2 * int(round(1.0 / 0.207)) + 1
    ztop = ndimage.minimum_filter(np.where(jr, ZC, np.inf), wpx)
    zbot = ndimage.maximum_filter(np.where(jr, ZC, -np.inf), wpx)
    far_prod = ndimage.distance_transform_edt(~((LR >= 1) & (LR <= 6))) * 0.207 > 2.0
    step_img = jr & far_prod & (zbot - ztop >= 0.3) & (Ed <= 1.0) & (D["LAB"] == 0)
    top_img = ZC < 0.5 * (ztop + zbot)
    jig_idx = np.nonzero((lab == 0) & valid)[0]
    jr_, jc_ = rowp[jig_idx], colp[jig_idx]
    syn = Synth(D)
    jdump(syn.stats, VAL / "synthetic_noise_stats.json")
    Zs = {c: syn.measure(c) for c in ("S0_clean", "SB_blur", "SBN_blur_noise")}
    labels_ok_real = D["LAB"] >= 0
    labels_ok_syn = syn.LABs >= 0
    results = {}
    for cfg in CFGS:
        nm = cfg_name(cfg)
        fn = VAL / f"val_{nm}.json"
        if fn.exists():
            results[nm] = json.loads(fn.read_text()); continue
        t0 = time.time()
        Zn, info = run_z2(D["Zg"], D["LAB"], D["VS"], cfg, labels_ok_real)
        dmm = info["dmm"]
        Pn = img_to_pts(Zn, D["Zg"], IDX, Pg)
        mv = np.linalg.norm(Pn - Pg, axis=1)
        dmm_pt = np.zeros(len(Pg)); dmm_pt[IDX[pm]] = dmm[pm]
        res = dict(cfg=cfg, name=nm, n_candidates=int(len(info["rr"])), n_moved=int(info["moved"].sum()),
                   n_gate_fit=int(info["gate_fail_fit"].sum()), n_gate_move=int(info["gate_fail_move"].sum()),
                   move_all=dict(max=float(mv.max()), rms_moved=float(np.sqrt(np.mean(mv[mv > 0] ** 2))) if (mv > 0).any() else 0.0),
                   move_product=rstat(mv[prod_idx][mv[prod_idx] > 0]),
                   extrap_mm_moved=rstat(info["extrap_mm"][info["moved"]]))
        # (c)+(dev) 실측 제품: R12 / Y3 고정 자세, dev 근사 목적함수, d_b 구간별
        z_r12 = prod_res(Pn, T12, BSC, prod_idx)
        z_y3 = prod_res(Pn, TY3, Y3S, prod_idx)
        res["dev_proxy"] = dict(R12=dict(guided=trunc_loss(*g_r12, dev_idx), z2=trunc_loss(*z_r12, dev_idx)),
                                Y3=dict(guided=trunc_loss(*g_y3, dev_idx), z2=trunc_loss(*z_y3, dev_idx)))
        bins = {}
        for lo, hi in D_BINS:
            ii = dev_idx[(dmm_pt[dev_idx] >= lo) & (dmm_pt[dev_idx] < hi)]
            row_ = {}
            for k, (pg, dg), (pz, dz) in (("Y3", g_y3, z_y3), ("R12", g_r12, z_r12)):
                ig, iz = dg[ii] <= 0.3, dz[ii] <= 0.3
                row_[k] = dict(guided=[float(np.sqrt(np.mean(pg[ii][ig] ** 2))), float(ig.mean())],
                               z2=[float(np.sqrt(np.mean(pz[ii][iz] ** 2))), float(iz.mean())])
            bins[f"{lo}-{hi if hi < 1e8 else 'inf'}"] = dict(n=int(len(ii)), **row_)
        res["dev_bins_rmse_ratio"] = bins
        # LP5 변화율 (R12 고정, guided 대응점 집합)
        corr = np.isfinite(g_r12[1]) & (g_r12[1] <= 0.3)
        d_all, s0_all = [], []
        H, W = ZC.shape
        for b in BODIES:
            ii = np.nonzero(corr & (lab == b))[0]
            M = np.zeros((H, W), bool); M[rowp[ii], colp[ii]] = True
            A0 = np.zeros((H, W)); A0[rowp[ii], colp[ii]] = g_r12[0][ii]
            A1 = np.zeros((H, W)); A1[rowp[ii], colp[ii]] = z_r12[0][ii]
            L0 = masked_gauss(A0, M, 0.94 / 0.2)[rowp[ii], colp[ii]]
            L1 = masked_gauss(A1, M, 0.94 / 0.2)[rowp[ii], colp[ii]]
            d_all.append(L1 - L0); s0_all.append(L0)
        d_all, s0_all = np.concatenate(d_all), np.concatenate(s0_all)
        f = np.isfinite(d_all) & np.isfinite(s0_all)
        res["lp5"] = dict(lp_raw_rms=float(np.sqrt(np.mean(s0_all[f] ** 2))), change_rms=float(np.sqrt(np.mean(d_all[f] ** 2))),
                          change_ratio=float(np.sqrt(np.mean(d_all[f] ** 2)) / np.sqrt(np.mean(s0_all[f] ** 2))))
        # (a) 지그
        res["jig"] = jig_eval(D, Pn, Pg, SJ, S["T_jig"], jig_idx, dmm_pt[jig_idx], Ed[jr_, jc_], top_img[jr_, jc_],
                              step_img[jr_, jc_], ZC[jr_, jc_])
        # 분류 변화 (상/하): 측정 깊이로 분류한 상단 여부 vs CAD
        zmid = (0.5 * (ztop + zbot))[jr_, jc_]
        st = step_img[jr_, jc_]
        tc = top_img[jr_, jc_]
        res["jig"]["edge_class_mismatch"] = dict(guided=float(np.mean((Pg[jig_idx, 2] < zmid)[st] != tc[st])),
                                                 z2=float(np.mean((Pn[jig_idx, 2] < zmid)[st] != tc[st])))
        # 지그 에지 근처 (CAD 단차 1 mm 이내) 만의 band 잔차
        res["jig"]["near_cad_step_band_n"] = int((st & (dmm_pt[jig_idx] < cfg["d0"])).sum())
        # (b) 합성
        syn_out = {}
        for cond, Zm in Zs.items():
            Zsn, _ = run_z2(Zm, syn.LABs, D["VS"], cfg, labels_ok_syn)
            syn_out[cond] = eval_synth(syn, D, Zm, Zsn, dmm)
        res["synthetic"] = syn_out
        res["time_s"] = time.time() - t0
        jdump(res, fn)
        results[nm] = res
        y3 = res["dev_proxy"]["Y3"]
        log(f"[{nm}] moved {res['n_moved']}/{res['n_candidates']} dev Y3 {y3['guided']:.6f}->{y3['z2']:.6f} "
            f"R12 {res['dev_proxy']['R12']['guided']:.6f}->{res['dev_proxy']['R12']['z2']:.6f} lp5 {res['lp5']['change_ratio']:.3f} "
            f"jig band {res['jig']['guided']['band_lt2']['rms']:.4f}/{res['jig']['guided']['band_lt2']['ratio']:.3f}->"
            f"{res['jig']['z2']['band_lt2']['rms']:.4f}/{res['jig']['z2']['band_lt2']['ratio']:.3f} "
            f"S0 band prod {syn_out['S0_clean']['product']['band_lt2']['z2']['rms']:.4f} "
            f"SBN band {syn_out['SBN_blur_noise']['product']['band_lt2']['guided']['rms']:.4f}->"
            f"{syn_out['SBN_blur_noise']['product']['band_lt2']['z2']['rms']:.4f} t={res['time_s']:.0f}s")
    return results


def criteria(res):
    S = res["synthetic"]
    j = res["jig"]
    v = {}
    v["V1_clean_band_rms_product"] = S["S0_clean"]["product"]["band_lt2"]["z2"]["rms"]
    v["V1_clean_band_rms_rim"] = S["S0_clean"]["rim"]["band_lt2"]["z2"]["rms"]
    sb = S["SBN_blur_noise"]["product"]
    v["V2_band_rms_ratio"] = sb["band_lt2"]["z2"]["rms"] / sb["band_lt2"]["guided"]["rms"]
    v["V2_max_bin_worsen"] = max(sb[k]["z2"]["rms"] - sb[k]["guided"]["rms"] for k in sb if k != "band_lt2" and sb[k]["z2"].get("n", 0))
    v["V3_jig_band_rms_change"] = j["z2"]["band_lt2"]["rms"] - j["guided"]["band_lt2"]["rms"]
    v["V3_jig_band_ratio_change"] = j["z2"]["band_lt2"]["ratio"] - j["guided"]["band_lt2"]["ratio"]
    v["V3_top_loss_change"] = j["z2"]["edge"]["top_height_loss"] - j["guided"]["edge"]["top_height_loss"]
    v["V3_bottom_fill_change"] = j["z2"]["edge"]["bottom_fill"] - j["guided"]["edge"]["bottom_fill"]
    v["V3_class_change"] = j["edge_class_mismatch"]["z2"] - j["edge_class_mismatch"]["guided"]
    v["V4_lp5_change_ratio"] = res["lp5"]["change_ratio"]
    ok = dict(V1=v["V1_clean_band_rms_product"] <= CRIT["V1_synth_clean_band_rms_product"] and
              v["V1_clean_band_rms_rim"] <= CRIT["V1_synth_clean_band_rms_rim"],
              V2=v["V2_band_rms_ratio"] <= CRIT["V2_synth_band_rms_ratio"] and v["V2_max_bin_worsen"] <= CRIT["V2_synth_bin_worsen_mm"],
              V3=v["V3_jig_band_rms_change"] <= CRIT["V3_jig_band_rms_increase"] and
              v["V3_jig_band_ratio_change"] >= -CRIT["V3_jig_band_ratio_drop"] and
              abs(v["V3_top_loss_change"]) <= CRIT["V3_jig_edge_height_change"] and
              abs(v["V3_bottom_fill_change"]) <= CRIT["V3_jig_edge_height_change"] and
              abs(v["V3_class_change"]) <= CRIT["V3_jig_edge_class_change"],
              V4=v["V4_lp5_change_ratio"] <= CRIT["V4_lp5_change_ratio"])
    return v, ok


def stage_select():
    rows = []
    for cfg in CFGS:
        res = json.loads((VAL / f"val_{cfg_name(cfg)}.json").read_text())
        v, ok = criteria(res)
        rows.append(dict(name=res["name"], cfg=cfg, values=v, pass_=ok, pass_all=all(ok.values()),
                         dev_proxy_Y3=res["dev_proxy"]["Y3"], dev_proxy_R12=res["dev_proxy"]["R12"],
                         n_moved=res["n_moved"], n_candidates=res["n_candidates"]))
    passing = [r for r in rows if r["pass_all"]]
    sel = None
    if passing:
        best = min(passing, key=lambda r: r["dev_proxy_Y3"]["z2"])
        improve = best["dev_proxy_Y3"]["z2"] < best["dev_proxy_Y3"]["guided"]
        sel = dict(best=best["name"], cfg=best["cfg"], dev_improves=bool(improve))
    doc = dict(criteria=CRIT, rows=rows, n_pass=len(passing), selection=sel,
               rule="통과(V1~V4) cfg 중 dev 근사 목적함수(Y3 메쉬·자세 고정, dev 절단 이차 손실) 최소; val 미사용")
    jdump(doc, OUT / "selection.json")
    for r in rows:
        log(r["name"], "pass" if r["pass_all"] else "FAIL", r["pass_"],
            {k: round(v, 4) for k, v in r["values"].items()}, "devY3", round(r["dev_proxy_Y3"]["guided"], 6), "->",
            round(r["dev_proxy_Y3"]["z2"], 6))
    log("selection", sel)
    return doc


# ----------------------------------------------------------------------------------------------- 진단 (기록 아님)
def stage_diag(name="d2_r3_p1"):
    """왜 경계 잔차가 큰가: (D1) 실측 Y3 잔차를 '참 CAD 의 국소 외삽 가능성'(합성 S0 에서 Z2 가 만든 오차 |e_S0|)으로 층화,
    (D2) 합성 블러 오염 모델의 대응비율 vs 실측, (D3) 깊이 단차 쪽 부호 편향. 진단 전용 (expt.record 미사용)."""
    from common import RESULTS
    from evaluate import load_sets
    from expt import EXP_DIR
    D = load_prep()
    S = load_sets()
    cfg = next(c for c in CFGS if cfg_name(c) == name)
    syn = Synth(D)
    Z0 = syn.measure("S0_clean")
    Zs, info_s = run_z2(Z0, syn.LABs, D["VS"], cfg, syn.LABs >= 0)
    e_s0 = np.abs((Zs - Z0) * D["RAYN"] * D["COS"])          # 참 CAD 를 국소 외삽으로 바꿨을 때의 법선 변화 = 외삽 불가능성
    _, info_r = run_z2(D["Zg"], D["LAB"], D["VS"], cfg, D["LAB"] >= 0)
    dmm = info_r["dmm"]
    IDX = D["IDX"]; pm = IDX >= 0
    rowp = np.zeros(len(S["label"]), int); colp = np.zeros(len(S["label"]), int)
    rr, cc = np.nonzero(pm); rowp[IDX[pm]] = rr; colp[IDX[pm]] = cc
    out = {}
    for exp in (Y3_EXP, R12):
        R = np.load(EXP_DIR / exp / "residuals.npz")
        idx, p2pl, p2s = R["idx"], R["p2pl"].astype(float), R["p2s"].astype(float)
        r_, c_ = rowp[idx], colp[idx]
        d = dmm[r_, c_]; e = e_s0[r_, c_]
        cad_ok = np.isfinite(e) & (syn.LABs[r_, c_] == S["label"][idx])
        inl = p2s <= 0.3
        o = {}
        for dn, dm in (("band_lt2", d < 2.0), ("interior_ge2", d >= 2.0)):
            for en, em in (("cad_extrapolable_lt0.01", e < 0.01), ("cad_mid_0.01-0.05", (e >= 0.01) & (e < 0.05)),
                           ("cad_curved_ge0.05", e >= 0.05)):
                m = dm & em & cad_ok
                mi = m & inl
                o[f"{dn}|{en}"] = dict(n=int(m.sum()), rmse=float(np.sqrt(np.mean(p2pl[mi] ** 2))) if mi.any() else None,
                                       ratio=float(mi.sum() / max(m.sum(), 1)), mean=float(np.mean(p2pl[mi])) if mi.any() else None,
                                       sq_err_share=None)
        tot = np.sum(np.where(inl, p2pl ** 2, 0.09))
        for k, m in (("band_lt2", d < 2.0), ("band_lt2_cad_extrapolable", (d < 2.0) & (e < 0.01) & cad_ok),
                     ("band_lt2_cad_curved_ge0.01", (d < 2.0) & (e >= 0.01) & cad_ok)):
            o[f"trunc_sq_err_share|{k}"] = float(np.sum(np.where(inl[m], p2pl[m] ** 2, 0.09)) / tot)
            o[f"point_share|{k}"] = float(m.mean())
        out[exp] = o
    # D2: 합성 블러 오염 모델 vs 실측 — 경계 구간별 '|e|<=0.3 비율' (참 대비, 자세 오차 없음)
    prod = syn.M & (D["LAB"] >= 1) & (syn.LABs == D["LAB"]) & D["VS"]
    d2 = {}
    for cond in ("S0_clean", "SB_blur", "SBN_blur_noise"):
        Zm = syn.measure(cond)
        e = np.abs((Zm - syn.Ztrue) * D["RAYN"] * D["COS"])
        d2[cond] = {f"{lo}-{hi if hi < 1e8 else 'inf'}": dict(
            frac_le_0p3=float(np.mean(e[prod & (dmm >= lo) & (dmm < hi)] <= 0.3)),
            rms_trunc=float(np.sqrt(np.mean(np.minimum(e[prod & (dmm >= lo) & (dmm < hi)], 0.3) ** 2))))
            for lo, hi in D_BINS}
    R = np.load(EXP_DIR / Y3_EXP / "residuals.npz")
    idx, p2s = R["idx"], R["p2s"].astype(float)
    d = dmm[rowp[idx], colp[idx]]
    d2["real_Y3_ratio"] = {f"{lo}-{hi if hi < 1e8 else 'inf'}": float(np.mean(p2s[(d >= lo) & (d < hi)] <= 0.3)) for lo, hi in D_BINS}
    out["D2_blur_contamination_model_vs_real"] = d2
    # D3: 실측 부호 편향 — 깊이 단차 인접(4-이웃이 유효·다른 세그먼트이고 더 먼(배경) 경우) vs 빈 픽셀 인접
    seg, B = segments(D["Zg"], D["LAB"])
    Zg = D["Zg"]
    fg_edge = np.zeros(Zg.shape, bool)
    for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        zn = shifted(Zg, di, dj, np.nan); sn = shifted(seg, di, dj, -1)
        fg_edge |= np.isfinite(zn) & (sn != seg) & (sn >= 0) & (zn - Zg > JT)
    miss = ~np.isfinite(Zg)
    dist_fg = ndimage.distance_transform_edt(~fg_edge) * 0.2
    dist_ms = ndimage.distance_transform_edt(~miss) * 0.2
    R = np.load(EXP_DIR / Y3_EXP / "residuals.npz")
    idx, p2pl, p2s = R["idx"], R["p2pl"].astype(float), R["p2s"].astype(float)
    r_, c_ = rowp[idx], colp[idx]
    inl = p2s <= 0.3
    d3 = {}
    for nm, dd in (("near_valid_depth_step_to_background", dist_fg[r_, c_]), ("near_missing_pixel", dist_ms[r_, c_])):
        d3[nm] = {f"{lo}-{hi}": dict(n=int(((dd >= lo) & (dd < hi)).sum()),
                                     mean_p2pl=float(np.mean(p2pl[(dd >= lo) & (dd < hi) & inl])),
                                     rmse=float(np.sqrt(np.mean(p2pl[(dd >= lo) & (dd < hi) & inl] ** 2))),
                                     ratio=float(np.mean(inl[(dd >= lo) & (dd < hi)])))
                  for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0))}
    out["D3_sign_near_edges_Y3"] = d3
    out["cfg_for_extrapolability"] = cfg
    out["note"] = ("|e_S0| = [SYNTHETIC] 노이즈 없는 참 CAD 깊이에 같은 Z2 외삽을 적용했을 때의 법선 변화 → 그 픽셀에서 참 표면이 "
                   "내부점 국소 다항으로 외삽 가능한 정도. 실측 잔차(Y3/R12)를 이것으로 층화.")
    jdump(out, OUT / "diag_boundary_residual.json")
    log(json.dumps(out, ensure_ascii=False, default=float)[:4000])


def stage_diag2(names=("d1_r2_p1", "d2_r3_p1")):
    """보충 진단 (사전 기준 판정 불변): Z2 효과를 (a) 실측 dev band 를 CAD 외삽 가능성으로 층화 (Y3 메쉬·자세 고정),
    (b) 합성 SB/SBN 의 절단 지표(|e|<=0.3 비율, 절단 RMS — 평가 정의와 같은 형태)로 본다."""
    from cad_io import load_cached
    from common import RESULTS
    from evaluate import load_sets
    from expt import EXP_DIR
    from nonrigid_experiments import bodies
    from scene import transform
    from segment import BODIES
    D = load_prep(); S = load_sets()
    Pg = np.load(RESULTS / "f002_v3/pcd_guided1.0.npz")["P"]
    IDX = D["IDX"]; pm = IDX >= 0
    rowp = np.zeros(len(Pg), int); colp = np.zeros(len(Pg), int)
    rr, cc = np.nonzero(pm); rowp[IDX[pm]] = rr; colp[IDX[pm]] = cc
    B = bodies()
    Vz = np.load(EXP_DIR / Y3_EXP / "deformed_vertices.npz")
    Ty = np.load(EXP_DIR / Y3_EXP / "transforms.npz")
    scs = {}
    for b, db in B.items():
        db.V = np.vstack([Vz[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        scs[b] = db.scene()
    lab, valid, split = S["label"], S["valid"], S["split"]
    dev = np.nonzero((lab >= 1) & valid & (split == 0))[0]

    def res(PP):
        p = np.full(len(PP), np.nan); d = np.full(len(PP), np.nan)
        for b in BODIES:
            jj = dev[lab[dev] == b]
            c = scs[b].closest(transform(Ty[f"T_WC_body{b}"], PP[jj]))
            p[jj], d[jj] = c["p2pl"], c["dist"]
        return p, d

    def st(p, d, m):
        i = m & (d <= 0.3)
        return dict(n=int(m.sum()), rmse=float(np.sqrt(np.mean(p[i] ** 2))), ratio=float(i.sum() / max(m.sum(), 1)),
                    trunc_loss=float(np.mean(np.where(d[m] <= 0.3, np.minimum(p[m] ** 2, 0.09), 0.09))))
    pg, dg = res(Pg)
    syn = Synth(D)
    Zm = {c: syn.measure(c) for c in ("S0_clean", "SB_blur", "SBN_blur_noise")}
    prod = syn.M & (D["LAB"] >= 1) & (syn.LABs == D["LAB"]) & D["VS"]
    out = {}
    for name in names:
        cfg = next(c for c in CFGS if cfg_name(c) == name)
        Zs0, _ = run_z2(Zm["S0_clean"], syn.LABs, D["VS"], cfg, syn.LABs >= 0)
        e_s0 = np.abs((Zs0 - Zm["S0_clean"]) * D["RAYN"] * D["COS"])
        Zn, info = run_z2(D["Zg"], D["LAB"], D["VS"], cfg, D["LAB"] >= 0)
        dmm = info["dmm"]
        Pn = img_to_pts(Zn, D["Zg"], IDX, Pg)
        pz, dz = res(Pn)
        mv = np.linalg.norm(Pn - Pg, axis=1)
        e = e_s0[rowp, colp]; dd = dmm[rowp, colp]
        cad_ok = np.isfinite(e) & (syn.LABs[rowp, colp] == lab)
        o = {}
        for k, m in (("band_cad_extrapolable_lt0.01", (dd < cfg["d0"]) & (e < 0.01) & cad_ok),
                     ("band_cad_curved_ge0.01", (dd < cfg["d0"]) & (e >= 0.01) & cad_ok),
                     ("band_all", dd < cfg["d0"]), ("all_dev", np.ones(len(Pg), bool))):
            mm = np.zeros(len(Pg), bool); mm[dev] = True; m = m & mm
            o[k] = dict(guided=st(pg, dg, m), z2=st(pz, dz, m), move_rms_mm=float(np.sqrt(np.mean(mv[m] ** 2))),
                        frac_moved=float(np.mean(mv[m] > 0)))
        sy = {}
        for cond in ("SB_blur", "SBN_blur_noise"):
            Zz, _ = run_z2(Zm[cond], syn.LABs, D["VS"], cfg, syn.LABs >= 0)
            eg = np.abs((Zm[cond] - syn.Ztrue) * D["RAYN"] * D["COS"])
            ez = np.abs((Zz - syn.Ztrue) * D["RAYN"] * D["COS"])
            sy[cond] = {f"{lo}-{hi if hi < 1e8 else 'inf'}": dict(
                guided=dict(frac_le_0p3=float(np.mean(eg[m] <= 0.3)), rms_corr=float(np.sqrt(np.mean(eg[m][eg[m] <= 0.3] ** 2)))),
                z2=dict(frac_le_0p3=float(np.mean(ez[m] <= 0.3)), rms_corr=float(np.sqrt(np.mean(ez[m][ez[m] <= 0.3] ** 2)))))
                for lo, hi in D_BINS for m in [prod & (dmm >= lo) & (dmm < hi)]}
        out[name] = dict(real_dev_Y3_fixed=o, synthetic_truncated=sy)
        log(name, json.dumps(o, default=float)[:1500])
        log(name, json.dumps(sy, default=float)[:1500])
    out["note"] = "보충 진단 — 사전 선언 V1~V4 판정은 바뀌지 않는다. CAD 외삽 가능성(|e_S0|) 층화는 CAD 를 쓰므로 전처리 규칙으로는 쓰지 않는다."
    jdump(out, OUT / "diag_z2_effect.json")


# ----------------------------------------------------------------------------------------------- STEP 2 (검증 통과 시에만)
def stage_save(name):
    """선택 cfg 로 재추정 PCD 저장: results/f002_v3/pcd_z2_<cfg>.npz (같은 인덱스, 경계점만 광선 방향 이동)."""
    from common import PCD_SHA256, RESULTS
    doc = json.loads((OUT / "selection.json").read_text())
    assert doc["selection"] and doc["selection"]["best"] == name, "검증 통과·선택된 cfg 만 저장"
    cfg = doc["selection"]["cfg"]
    D = load_prep()
    Pg = np.load(RESULTS / "f002_v3/pcd_guided1.0.npz")["P"]
    Zn, info = run_z2(D["Zg"], D["LAB"], D["VS"], cfg, D["LAB"] >= 0)
    Pn = img_to_pts(Zn, D["Zg"], D["IDX"], Pg)
    mv = np.linalg.norm(Pn - Pg, axis=1)
    moved = mv > 0
    note = (f"round5_Z2: guided1.0 + 경계점 재추정 cfg {cfg_name(cfg)} (d_b<{cfg['d0']} mm 점만, 같은 세그먼트·d_b>={cfg['d0']} "
            f"지지점 역깊이 poly{cfg['deg']} r={cfg['r']} mm, 광선 방향 이동, 게이트 |dz|<={GATE_MOVE}) ; 새 점 없음, 인덱스 동일")
    f = RESULTS / "f002_v3" / f"pcd_z2_{name}.npz"
    np.savez_compressed(f, P=Pn, source_sha256=np.array(PCD_SHA256), filter=np.array(f"z2_{name}"), note=np.array(note),
                        moved=moved, base=np.array("guided1.0"))
    st = dict(file=str(f.relative_to(ROOT)), n_moved=int(moved.sum()), frac_moved=float(moved.mean()),
              max_move_mm=float(mv.max()), rms_move_moved_mm=float(np.sqrt(np.mean(mv[moved] ** 2))),
              rms_move_all_mm=float(np.sqrt(np.mean(mv ** 2))), cfg=cfg)
    jdump(st, OUT / f"pcd_z2_{name}_stats.json")
    log("saved", st)


SCHED_NR = ((0.75, 15), (0.5, 45))
_W = {}


def _init_worker(rigid_T_path):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    _patch()
    from rigid_experiments import DEV, LAB, P, PARTS, SETS, SPLIT, VALID
    Tz = np.load(rigid_T_path)
    _W.update(P=P, PARTS=PARTS, DEV=DEV, LAB=LAB, VALID=VALID, SPLIT=SPLIT, SETS=SETS,
              body_T={b: Tz[f"T_WC_body{b}"] for b in range(1, 6)})


def _patch():
    """Y3 와 동일한 속도 패치 (수학 동일): SPD SuperLU, V0 basis 캐시."""
    import nonrigid
    from scipy.sparse.linalg import splu

    def spsolve_spd(A, b):
        lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        return lu.solve(np.asarray(b, float))
    nonrigid.spsolve = spsolve_spd

    def ffd_displace(self, X, chunk=100000):
        c = getattr(self, "_y3_cache", None)
        if c is None or c[0] is not X:
            self._y3_cache = (X, self.basis(X))
        return self._y3_cache[1] @ self.u
    nonrigid.FFD3D.displace = ffd_displace


def _stats(r):
    p2pl, p2s = r["p2pl"], r["dist"]
    inl = p2s <= 0.3
    a = p2pl[inl]
    return dict(n_eval=int(len(p2pl)), ratio=float(inl.mean()), rmse_p2pl=float(np.sqrt(np.mean(a ** 2))) if len(a) else float("nan"),
                loss_trunc=float(np.mean(np.where(inl, np.minimum(p2pl ** 2, 0.09), 0.09))))


def _fit_body(task):
    b, cfg = task
    from nonrigid import DeformableBody, fit_ffd3d, shape_metrics
    from nonrigid_experiments import MAX_DISP, STRAIN_P99
    from scene import transform
    from segment import BODIES
    P, DEV, LAB = _W["P"], _W["DEV"], _W["LAB"]
    db = DeformableBody([p for p in _W["PARTS"] if p["name"] in BODIES[b][1]])
    X = transform(_W["body_T"][b], P[DEV[LAB[DEV] == b]])
    t0 = time.time()
    _, info = fit_ffd3d(db, X, cfg["h"], cfg["lam_b"], cfg["lam_m"], 1e-6, d_schedule=SCHED_NR, kernel="tukey", kparam=0.3,
                        conv_disp=1e-3, mu_p2p=0.05)
    sm = shape_metrics(db)
    shape_ok = bool(sm["max_disp_mm"] <= MAX_DISP and sm["strain_p99"] <= STRAIN_P99 and sm["flipped_triangles"] == 0)
    f = info["history"][-1]
    strict = bool(f["d_max"] == SCHED_NR[-1][0] and f["disp_rms"] < 1e-3)
    dev = _stats(db.scene().closest(X))
    return b, dict(cfg=cfg, dev=dev, shape=sm, shape_ok=shape_ok, converged_strict=strict, iterations=info["iterations"],
                   time_s=time.time() - t0), db.V.copy(), {k: v for k, v in info.items() if k != "history"}


def stage_rigid():
    """per-body 강체, R12 설정 그대로 (multistart: T_jig + 교란 1/2/3 mm·deg × 6, seed 7, Tukey 0.3, SCHED, dev 목적함수 선택)."""
    from common import PCD_FILTER
    from expt import record
    from icp import MeshTarget, icp, pose_diff
    from piecewise_experiments import dev_objective, perturb
    from rigid_experiments import BSC, DEV, LAB, P, SCHED, SETS, T_JIG
    from scene import transform
    from segment import BODIES
    assert PCD_FILTER.startswith("z2_")
    name = PCD_FILTER[3:]
    rng = np.random.default_rng(7)
    levels = ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0))
    t0 = time.time()
    body_T, infos, conv = {}, {}, True
    from expt import EXP_DIR
    T12 = np.load(EXP_DIR / R12 / "transforms.npz")
    for b, (nm, _) in BODIES.items():
        idx = DEV[LAB[DEV] == b]
        c = transform(T_JIG, P[idx]).mean(0)
        cands = []
        for rot, tr in levels:
            for k in range(1 if rot == 0 else 6):
                T0 = T_JIG if rot == 0 else perturb(T_JIG, c, rot, tr, rng)
                Tb, info = icp(P[idx], MeshTarget(BSC[b]), T0, mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED)
                cands.append(dict(T=Tb, obj=dev_objective(Tb, b, idx), conv=info["converged"], level=(rot, tr)))
        ok = [cd for cd in cands if cd["conv"]] or cands
        best = min(ok, key=lambda cd: cd["obj"])
        body_T[b] = best["T"]
        conv &= best["conv"]
        Xb = transform(best["T"], P[idx])
        disp = [float(np.sqrt(np.mean(np.sum((transform(cd["T"], P[idx]) - Xb) ** 2, 1)))) for cd in cands]
        rot12, _ = pose_diff(T12[f"T_WC_body{b}"], best["T"])
        infos[nm] = dict(n_starts=len(cands), best_level=best["level"], best_dev_obj=best["obj"],
                         n_within_0p01mm=int(sum(d < 0.01 for d in disp)), n_converged=int(sum(cd["conv"] for cd in cands)),
                         rot_vs_R12guided_deg=rot12,
                         disp_vs_R12guided_mm=float(np.sqrt(np.mean(np.sum((transform(T12[f"T_WC_body{b}"], P[idx]) - Xb) ** 2, 1)))))
    fit = dict(converged=bool(conv), time_s=time.time() - t0, per_body=infos,
               selection="dev-only truncated quadratic loss mean(min(r^2, 0.3^2)); val 미사용")
    exp_id = f"Z2_R12ms_{name}"
    rec, _ = record(exp_id, "F007/round5", f"Z2 boundary re-estimated PCD ({name}) + piecewise rigid multi-start (R12 settings)",
                    dict(model="5 rigid bodies, multi-start (R12 settings)", kernel="tukey", kparam=0.3, schedule=SCHED,
                         levels=[list(l) for l in levels], n_per_level=6, seed=7, selection="dev objective",
                         points=f"pcd_z2_{name} (guided1.0 + boundary re-estimation)"),
                    P, SETS, body_T, BSC, fit,
                    hypothesis="빈 픽셀/깊이 불연속 근처 경계점을 같은 표면 내부점으로부터 재추정하면 강체 잔차가 줄어든다",
                    notes="평가 점 좌표 변경: 경계점(d_b<d0)만 광선 방향 이동. metrics_rawpcd = 같은 변환의 원본 PCD 평가.")
    for nm, v in infos.items():
        log(nm, v["best_level"], f"same_sol {v['n_within_0p01mm']}/{v['n_starts']} disp_vs_R12g {v['disp_vs_R12guided_mm']:.4f}")
    return rec


def stage_nonrigid(nproc=5):
    from common import PCD_FILTER
    from evaluate import metrics
    from expt import BODY_NAMES, EXP_DIR, record
    from nonrigid_experiments import GEN_GAP, MAX_DISP, STRAIN_P99, bodies
    from rigid_experiments import P, SETS
    assert PCD_FILTER.startswith("z2_")
    name = PCD_FILTER[3:]
    _patch()
    rig = f"Z2_R12ms_{name}"
    tpath = EXP_DIR / rig / "transforms.npz"
    Tz = np.load(tpath)
    body_T = {b: Tz[f"T_WC_body{b}"] for b in range(1, 6)}
    sel = {int(b): v for b, v in json.loads((ROOT / "results/f007_round4/Y3/selection.json").read_text())["selection"].items()}
    ctx = mp.get_context("spawn")
    order = sorted(range(1, 6), key=lambda b: {1: 2, 2: 0, 3: 1, 4: 3, 5: 4}[b])
    with ctx.Pool(nproc, initializer=_init_worker, initargs=(str(tpath),)) as pool:
        outs = pool.map(_fit_body, [(b, sel[b]["cfg"]) for b in order])
    B = bodies()
    infos, shapes, conv, t_fit = {}, {}, True, 0.0
    for b, res, V, info in outs:
        B[b].V = V
        nm = BODY_NAMES[b]
        infos[nm] = dict(info, model=res["cfg"], converged_strict=res["converged_strict"], dev=res["dev"])
        shapes[nm] = res["shape"]
        conv = conv and res["converged_strict"]
        t_fit += info["time_s"]
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    fit = dict(converged=bool(conv), time_s=t_fit, per_body=infos,
               convergence_rule="strict: last schedule stage d_max=0.5 reached and disp_rms<1e-3 mm")
    extra = dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim,
                 shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP),
                 y3_selection={BODY_NAMES[b]: sel[b]["key"] for b in range(1, 6)}, rigid_init=rig,
                 z2_stats=json.loads((OUT / f"pcd_z2_{name}_stats.json").read_text()))
    exp_id = f"Z2_Y3cfg_{name}"
    rec, _ = record(exp_id, "F007/round5", f"Z2 boundary re-estimated PCD ({name}) + {rig} + Y3 per-body FFD3D cfgs",
                    dict(points=f"pcd_z2_{name}", rigid_init=rig, body_models={BODY_NAMES[b]: sel[b]["cfg"] for b in range(1, 6)},
                         lam_0=1e-6, mu_p2p=0.05, schedule=SCHED_NR, kernel="tukey", kparam=0.3, fit_data="dev split only",
                         solver_patch="SPD SuperLU (exact), cached V0 basis (Y3 동일)"),
                    P, SETS, body_T, scenes, fit,
                    hypothesis="경계점 재추정 PCD 에서 Y3 body 별 비강체 설정이 Y3 대비 RMSE·대응비율을 개선한다",
                    notes="평가 점 좌표 변경: 경계점(d_b<d0)만 광선 방향 이동. metrics_rawpcd = 같은 변환·변형의 원본 PCD 평가.",
                    shape_ok=shape_ok, extra=extra, deformed={b: db.deformed_parts() for b, db in B.items()})
    log(f"gap {gap:.3f}/{gap_rim:.3f} shape_ok {shape_ok} conv {conv}")
    return rec


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    VAL.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "validate"
    if cmd == "prep":
        stage_prep()
    elif cmd == "validate":
        stage_validate()
    elif cmd == "select":
        stage_select()
    elif cmd == "diag":
        stage_diag(*(sys.argv[2:3]))
    elif cmd == "diag2":
        stage_diag2()
    elif cmd == "save":
        stage_save(sys.argv[2])
    elif cmd == "rigid":
        stage_rigid()
    elif cmd == "nonrigid":
        stage_nonrigid()
