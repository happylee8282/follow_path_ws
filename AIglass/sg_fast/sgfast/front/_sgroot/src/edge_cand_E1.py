"""F007 경계 전처리 후보 E1 — 단차 외곽 융기(lift) 프로파일 보정 (v4, 기준 입력 guided1.0).

사양: results/edge_prep/v4/analysis/design.md §4 E1, design_result.json candidates[E1]. 채택 기준: CRIT_V2['empirical_lift'].
후보 알고리즘 경로(maps / gate / algorithm / apply_points)는 get_inputs() 키(Zraw, Zin, P_in, RAYN, pitch_u, pitch_v)만 쓴다.
CAD·라벨·정합 자세·잔차는 '파라미터 선택·검증' 단계(select_*, cv_*, 보고)에서만 쓰며, 그 단계도 dev(split==0)만으로 고른다.
val 은 보고 전용이다.

실행 (src 에서): SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python edge_cand_E1.py maps|grid|cv|final|all
출력: results/edge_prep/v4/E1/ (report.json, README.md, 그림), results/f002_v4/pcd_edge_E1_<cfg>.npz (save_candidate)
"""
from __future__ import annotations

import itertools
import json
import sys
import time

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import edge_harness as eh

OUT = eh.OUTROOT / "E1"
OUT.mkdir(parents=True, exist_ok=True)

JT = 0.5            # 깊이 연속 성분·단차 임계 (mm)
# [사양 이탈 1] 재질 게이트의 잡음 존재 검사: Otsu '매끈' 군의 R̂ 기하평균이 이 값 미만이면 측정 잡음이 없는 영상으로 보고
# 재질 판정을 정의하지 않는다(제품형 픽셀 0 → 게이트 켬 cfg 는 이동 0). 근거: 사양대로의 화소별 Otsu 는 무잡음 S0 에서
# CAD 곡률·급경사 면을 '거친' 군으로 잡아 앞면 단차 수천 픽셀이 게이트를 통과했다(설계의 'S0 거칠기 0 → 이동 0' 가정 불성립).
# S0 매끈 군 0.035 µm = float32 렌더 깊이 양자화(450 mm 에서 ULP 3.1e-5 mm), 실측 지그 0.46 µm. 그 사이(각 약 3–5배)인 0.1 µm.
R_NOISE_MIN = 1e-4  # mm
REACH_MM = 4.0      # 최대 도달 거리 (CRIT_V2 empirical_lift max_reach_mm)
T_MAX = 0.2         # 광선 방향 이동 상한 (mm)
COS_MIN = 0.3
DIRS = {(0, 1): "u", (0, -1): "u", (1, 0): "v", (-1, 0): "v"}   # (drow, dcol): u = 열(col) 방향, v = 행(row) 방향

# dev 그리드 (design.md E1)
A_GRID = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10)
MU_GRID = (0.75, 1.0, 1.25, 1.5)
W_GRID = (0.35, 0.5, 0.75)
HMIN_GRID = (1.0, 2.0, 5.0, 15.0)
GATE_GRID = (True, False)
GROUPS = {"G1": (2,), "G2": (3,), "G3": (1, 4, 5)}   # body 그룹 교차검증: TEMPLE_L, TEMPLE_R, 나머지
TOPK = 5


def _shift(A, di, dj, fill):
    return eh._shift(A, di, dj, fill)


# ============================================================================ CAD-free 공통 맵
def components(Z):
    """C: 4-이웃 |Δz| ≤ JT 간선의 연결 성분. 빈 픽셀 = -1."""
    H, W = Z.shape
    fin = np.isfinite(Z)
    lin = np.arange(H * W).reshape(H, W)
    rows, cols = [], []
    for di, dj in ((0, 1), (1, 0)):
        a = Z[:H - di, :W - dj]
        b = Z[di:, dj:]
        ok = np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) <= JT)
        rows.append(lin[:H - di, :W - dj][ok])
        cols.append(lin[di:, dj:][ok])
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    G = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(H * W, H * W))
    _, lab = connected_components(G, directed=False)
    lab = lab.reshape(H, W).astype(np.int64)
    lab[~fin] = -1
    return lab


def roughness(Z, C, win=9):
    """R̂ = 1.4826·median_{win×win, 같은 C}|ℓ|, ℓ = Z − mean4(Z) (4-이웃 모두 유효·|Δz|<JT 인 픽셀에서만)."""
    H, W = Z.shape
    nb = [_shift(Z, di, dj, np.nan) for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1))]
    ok = np.isfinite(Z)
    for Zn in nb:
        ok &= np.isfinite(Zn) & (np.abs(Zn - Z) < JT)
    ell = np.where(ok, Z - sum(np.nan_to_num(Zn) for Zn in nb) / 4.0, np.nan)
    A = np.abs(ell).astype(np.float32)
    r = win // 2
    out = np.full((H, W), np.nan, np.float32)
    Ap = np.pad(A, r, constant_values=np.nan)
    Cp = np.pad(C, r, constant_values=-2)
    step = 64
    for r0 in range(0, H, step):
        r1 = min(H, r0 + step)
        stack = np.empty((win * win, r1 - r0, W), np.float32)
        c0 = C[r0:r1]
        k = 0
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                a = Ap[r0 + r + di:r1 + r + di, r + dj:r + dj + W]
                cc = Cp[r0 + r + di:r1 + r + di, r + dj:r + dj + W]
                stack[k] = np.where(cc == c0, a, np.nan)
                k += 1
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out[r0:r1] = np.nanmedian(stack, axis=0)
    out = 1.4826 * out.astype(np.float64)
    out[C < 0] = np.nan
    return out, ell


def otsu_log10(R, nbins=256):
    """log10 R̂ 히스토그램 Otsu 임계 (mm 단위 R̂). 반환 (t_R [mm], 정보)."""
    x = R[np.isfinite(R) & (R > 0)]
    lx = np.log10(x)
    lo, hi = np.percentile(lx, [0.1, 99.9])
    h, e = np.histogram(np.clip(lx, lo, hi), bins=nbins, range=(lo, hi))
    c = 0.5 * (e[:-1] + e[1:])
    p = h / h.sum()
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * c)
    mt = m0[-1]
    with np.errstate(all="ignore"):
        sb = (mt * w0 - m0) ** 2 / (w0 * (1 - w0))
    sb[~np.isfinite(sb)] = -1
    k = int(np.argmax(sb))
    t = 10 ** c[k]
    m_lo = 10 ** (m0[k] / max(w0[k], 1e-12))
    m_hi = 10 ** ((mt - m0[k]) / max(1 - w0[k], 1e-12))
    return float(t), dict(t_R_mm=float(t), log10_t=float(c[k]), frac_rough=float(1 - w0[k]),
                          geo_mean_smooth_mm=float(m_lo), geo_mean_rough_mm=float(m_hi), n=int(len(x)),
                          hist=h.tolist(), edges=e.tolist())


def principal_point(RAYN, valid):
    """RAYN² − 1 = tx² + ty² ≈ ((col−c0)pu)² + ((row−r0)pv)² 의 LS 적합으로 주점(c0, r0)을 추정 (CAD-free, 픽셀 격자 정렬 좌표)."""
    rr, cc = np.nonzero(valid)
    sub = slice(None, None, 7)
    rr, cc = rr[sub], cc[sub]
    y = RAYN[rr, cc] ** 2 - 1
    X = np.c_[cc.astype(float) ** 2, cc, rr.astype(float) ** 2, rr, np.ones(len(rr))]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    c0, r0 = -b[1] / (2 * b[0]), -b[3] / (2 * b[2])
    res = y - X @ b
    return float(c0), float(r0), dict(c0=float(c0), r0=float(r0), pu_fit=float(np.sqrt(b[0])), pv_fit=float(np.sqrt(b[2])),
                                      resid_rms=float(np.sqrt(np.mean(res ** 2))))


def cos_incidence(Z, C, RAYN, pu, pv, c0, r0, R=2):
    """같은 C 의 (2R+1)² 깊이 LS 평면 → 원근 정합 법선과 광선의 cosθ̂ (하한 COS_MIN)."""
    H, W = Z.shape
    keys = ("n", "x", "y", "xx", "xy", "yy", "z", "xz", "yz")
    S = {k: np.zeros((H, W)) for k in keys}
    zc = np.where(np.isfinite(Z), Z, 0.0)
    for di in range(-R, R + 1):
        for dj in range(-R, R + 1):
            Zs = _shift(Z, di, dj, np.nan)
            Cs = _shift(C, di, dj, -2)
            m = (Cs == C) & np.isfinite(Zs) & (C >= 0)
            dz = np.where(m, Zs - zc, 0.0)
            mf = m.astype(float)
            S["n"] += mf; S["x"] += mf * dj; S["y"] += mf * di
            S["xx"] += mf * dj * dj; S["xy"] += mf * dj * di; S["yy"] += mf * di * di
            S["z"] += dz; S["xz"] += dz * dj; S["yz"] += dz * di
    M = np.stack([np.stack([S["n"], S["x"], S["y"]], -1), np.stack([S["x"], S["xx"], S["xy"]], -1),
                  np.stack([S["y"], S["xy"], S["yy"]], -1)], -2)
    b = np.stack([S["z"], S["xz"], S["yz"]], -1)
    det = np.linalg.det(M)
    good = (S["n"] >= 6) & (np.abs(det) > 1e-6)
    sol = np.zeros((H, W, 3))
    sol[good] = np.linalg.solve(M[good], b[good][..., None])[..., 0]
    gc, gr = sol[..., 1], sol[..., 2]   # dz/dcol, dz/drow (mm/px)
    zz = np.where(np.isfinite(Z), Z, np.nan)
    gu = gc / (zz * pu)
    gv = gr / (zz * pv)
    cols = np.arange(W)[None, :]
    rows = np.arange(H)[:, None]
    tx = (cols - c0) * pu
    ty = (rows - r0) * pv
    with np.errstate(all="ignore"):
        cosv = 1.0 / (RAYN * np.sqrt(gu ** 2 + gv ** 2 + (1 + gu * tx + gv * ty) ** 2))
    cosv = np.where(good & np.isfinite(cosv), cosv, 1.0 / RAYN)
    return np.clip(cosv, COS_MIN, 1.0), good


def front_steps(Z):
    """4-이웃 앞면 단차: (i, j=i+dir) 유효 쌍에서 z_j − z_i ≥ JT 이면 i 는 앞면. h_i = median(z_j, z_{j+dir}, z_{j+2dir}) − z_i."""
    out = {}
    for (di, dj) in DIRS:
        Zj = [_shift(Z, k * di, k * dj, np.nan) for k in (1, 2, 3)]
        step = np.isfinite(Z) & np.isfinite(Zj[0]) & (Zj[0] - Z >= JT)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                h = np.nanmedian(np.stack(Zj), axis=0) - Z
        out[(di, dj)] = (step, np.where(step, h, np.nan))
    return out


def maps(inp):
    """후보 알고리즘이 쓰는 CAD-free 맵 전체 (게이트 파라미터와 무관한 부분). inp = get_inputs() 형식."""
    Z = inp["Zraw"]
    t0 = time.time()
    C = components(Z)
    Rh, ell = roughness(Z, C)
    tR, oinfo = otsu_log10(Rh[np.isfinite(Z)])
    oinfo["material_defined"] = bool(oinfo["geo_mean_smooth_mm"] >= R_NOISE_MIN)
    if not oinfo["material_defined"]:
        tR = np.inf   # 잡음 없음 → 제품형 판정 불가 → 재질 게이트 통과 0
    c0, r0, ppinfo = principal_point(inp["RAYN"], np.isfinite(Z))
    cosv, cgood = cos_incidence(Z, C, inp["RAYN"], inp["pitch_u"], inp["pitch_v"], c0, r0)
    st = front_steps(Z)
    back = np.zeros(Z.shape, bool)   # 깊은 쪽 단차 픽셀 (이웃이 JT 이상 가까움)
    for (di, dj), (s, _) in st.items():
        back |= _shift(s, -di, -dj, False)
    zbar = float(np.nanmedian(Z))
    samp = (inp["pitch_v"] * zbar, inp["pitch_u"] * zbar)
    E = ~np.isfinite(Z)
    dE = ndimage.distance_transform_edt(~E, sampling=samp)
    return dict(Z=Z, C=C, R=Rh, tR=tR, otsu=oinfo, pp=ppinfo, cos=cosv, cos_good=cgood, steps=st, back=back, E=E, dE=dE,
                samp=samp, zbar=zbar, secs=time.time() - t0)


def gate(M, h_min, mat_gate=True):
    """F_g(앞면 단차 게이트) → 각 픽셀의 최근접 F 거리 d(mm), 군(0=v, 1=u), 채택 마스크."""
    R, tR, C = M["R"], M["tR"], M["C"]
    F = {"v": np.zeros(C.shape, bool), "u": np.zeros(C.shape, bool)}
    front_any = np.zeros(C.shape, bool)
    for (di, dj), (s, h) in M["steps"].items():
        front_any |= s
        ok = s & (h >= h_min)
        if mat_gate:
            Rj = _shift(R, di, dj, np.nan)
            ok &= (R >= tR) & (Rj < tR)          # 앞면 제품형(거칠), 배경 지그형(매끈)
        F[DIRS[(di, dj)]] |= ok
    Fall = F["v"] | F["u"]
    other = M["E"] | (front_any & ~Fall) | (M["back"] & ~Fall)   # 다른 경계: 빈 픽셀, 게이트 밖 단차 앞면, 깊은 쪽 단차 픽셀
    dO = ndimage.distance_transform_edt(~other, sampling=M["samp"])
    dd, nn = {}, {}
    for g in ("v", "u"):
        if F[g].any():
            dd[g], idx = ndimage.distance_transform_edt(~F[g], sampling=M["samp"], return_indices=True)
            nn[g] = idx
        else:
            dd[g], nn[g] = np.full(C.shape, np.inf), None
    grp = np.where(dd["u"] < dd["v"], 1, 0)
    d = np.minimum(dd["v"], dd["u"])
    near_c = np.full(C.shape, -3)
    for gi, g in enumerate(("v", "u")):
        if nn[g] is None:
            continue
        sel = grp == gi
        near_c[sel] = C[nn[g][0][sel], nn[g][1][sel]]
    elig = (C >= 0) & np.isfinite(d) & (d <= REACH_MM) & (near_c == C) & (M["dE"] > d) & (dO > d)
    return dict(d=d, grp=grp, elig=elig, nF_v=int(F["v"].sum()), nF_u=int(F["u"].sum()), n_elig=int(elig.sum()), F=F)


def profile(d, grp, elig, pv, pu):
    """Δ_up = A_g·exp(−½((d−μ_g)/w_g)²), 게이트 밖 0. p = (A, μ, w)."""
    out = np.zeros(d.shape)
    for gi, p in ((0, pv), (1, pu)):
        A, mu, w = p
        if A == 0:
            continue
        m = elig & (grp == gi)
        out[m] = A * np.exp(-0.5 * ((d[m] - mu) / w) ** 2)
    return out


def t_move(dup, cosv):
    return np.clip(dup / cosv, 0.0, T_MAX)


def algorithm(Zmeas, inp, cfg, M=None):
    """하네스 eval_synth 인터페이스: 깊이 영상 → 깊이 영상. z' = Zin + t/RAYN (광선 방향 t mm, 카메라에서 멀어짐)."""
    if M is None:
        M = maps(dict(inp, Zraw=inp["Zraw"]))
    G = gate(M, cfg["h_min"], cfg["mat_gate"])
    dup = profile(G["d"], G["grp"], G["elig"], cfg["v"], cfg["u"])
    t = t_move(dup, M["cos"])
    Zin = inp["Zin"]
    return np.where(np.isfinite(Zin), Zin + t / inp["RAYN"], np.nan)


def apply_points(inp, M, cfg):
    """실측: P' = P_in + t·r̂, r̂ = P_in/|P_in| (점 삭제 없음). 반환 P', 점별 t, 점별 d."""
    G = gate(M, cfg["h_min"], cfg["mat_gate"])
    dup = profile(G["d"], G["grp"], G["elig"], cfg["v"], cfg["u"])
    t = t_move(dup, M["cos"])
    row, col = inp["row"], inp["col"]
    tp = t[row, col]
    P = inp["P_in"]
    rh = P / np.linalg.norm(P, axis=1, keepdims=True)
    return P + tp[:, None] * rh, tp, G["d"][row, col], G


# ============================================================================ cfg 표기
def cfg_name(cfg):
    def g(p):
        A, mu, w = p
        return "A00" if A == 0 else f"A{int(round(A * 100)):02d}m{int(round(mu * 100)):03d}w{int(round(w * 100)):03d}"
    return f"h{int(cfg['h_min'])}_g{int(cfg['mat_gate'])}_v{g(cfg['v'])}_u{g(cfg['u'])}"


def prof_list():
    out = [(0.0, None, None)]
    for A, mu, w in itertools.product(A_GRID[1:], MU_GRID, W_GRID):
        out.append((A, mu, w))
    return out


# ============================================================================ 선택용 잔차 (dev 실측 지표; 후보 알고리즘 경로 밖)
class Evaluator:
    """R12 고정 자세 잔차 (eval_fixed 와 같은 evaluate.residuals·_scenes). 선택은 split==0(dev)만."""

    def __init__(self, model="R12"):
        from evaluate import load_sets
        self.D = eh._prep_load()
        self.S = load_sets()
        self.sc, self.T = eh._scenes(model)
        self.model = model
        R0 = self.resid(self.D["P_in"])
        self.R0 = R0
        self.idx = R0["idx"]
        self.split = self.S["split"][self.idx]
        self.body = R0["body"]
        self.rc = (self.D["row"][self.idx], self.D["col"][self.idx])
        self.db = self.D["eval_DB"][self.rc]

    def resid(self, P):
        from evaluate import residuals
        return residuals(P, self.S, self.T, self.sc, "product")

    @staticmethod
    def loss(p2pl, p2s):
        return np.where(p2s <= eh.TAU, np.minimum(p2pl ** 2, eh.TAU ** 2), eh.TAU ** 2)

    def group_mask(self, bodies, split=0):
        return (self.split == split) & np.isin(self.body, bodies)


def fast_tables(ev, M, h_min, mat_gate, train_mask):
    """빠른 근사 (design: p2pl' ≈ p2pl − Δ_up; 상한 적용 p2pl − t·cosθ̂, 접선 성분 유지 p2s'² = p2s² − p2pl² + p2pl'²).
    반환: 군별 profile 목록에 대한 train 손실 증분(합)."""
    G = gate(M, h_min, mat_gate)
    rc = ev.rc
    d, grp, el = G["d"][rc], G["grp"][rc], G["elig"][rc]
    cs = M["cos"][rc]
    p2pl, p2s = ev.R0["p2pl"], ev.R0["p2s"]
    tang2 = np.maximum(p2s ** 2 - p2pl ** 2, 0.0)
    L0 = ev.loss(p2pl, p2s)
    res = {}
    for gi, g in enumerate(("v", "u")):
        m = train_mask & el & (grp == gi)
        dm, cm, pl, t2, l0 = d[m], cs[m], p2pl[m], tang2[m], L0[m]
        dl = []
        for A, mu, w in prof_list():
            if A == 0:
                dl.append(0.0)
                continue
            dup = A * np.exp(-0.5 * ((dm - mu) / w) ** 2)
            t = np.clip(dup / cm, 0, T_MAX)
            pl2 = pl - t * cm
            s2 = np.sqrt(t2 + pl2 ** 2)
            dl.append(float((ev.loss(pl2, s2) - l0).sum()))
        res[g] = np.array(dl)
        res[f"n_{g}"] = int(m.sum())
    res["gate"] = dict(nF_v=G["nF_v"], nF_u=G["nF_u"], n_elig=G["n_elig"])
    return res


def s0_admissible(M0):
    """합성 S0(무잡음 CAD 렌더)에서 군별 채택 픽셀 수. 0 이 아닌 군은 A>0 이면 S0 이동이 생기므로(CRIT_V2 s0_moves_zero 위반)
    선택 전에 그 군의 A>0 을 제외한다 (사전 고정 제약; 합성 S0 만 쓰며 val·실측 미사용)."""
    out = {}
    for h_min, mg in itertools.product(HMIN_GRID, GATE_GRID):
        G = gate(M0, h_min, mg)
        out[f"h{int(h_min)}_g{int(mg)}"] = dict(n_s0_v=int((G["elig"] & (G["grp"] == 0)).sum()),
                                                n_s0_u=int((G["elig"] & (G["grp"] == 1)).sum()))
    return out


def fast_grid(ev, M, train_mask, adm=None, topk=TOPK):
    """전 그리드(h_min × 게이트 × v 72 × u 72) 빠른 근사 → train 평균 손실 상위 topk cfg.
    adm(s0_admissible 결과)이 주어지면 S0 이동을 만드는 군의 A>0 을 제외한다."""
    PL = prof_list()
    n = int(train_mask.sum())
    base = float(ev.loss(ev.R0["p2pl"], ev.R0["p2s"])[train_mask].mean())
    cands, tables = [], {}
    for h_min, mg in itertools.product(HMIN_GRID, GATE_GRID):
        key = f"h{int(h_min)}_g{int(mg)}"
        T = fast_tables(ev, M, h_min, mg, train_mask)
        if adm is not None:
            for g in ("v", "u"):
                if adm[key][f"n_s0_{g}"] > 0:
                    T[g] = np.where(np.arange(len(PL)) == 0, T[g], np.inf)
        iv, iu = int(np.argmin(T["v"])), int(np.argmin(T["u"]))
        tables[key] = dict(gate=T["gate"], n_v=T["n_v"], n_u=T["n_u"], best_v=PL[iv], best_u=PL[iu],
                           best_loss=float((T["v"][iv] + T["u"][iu]) / n + base))
        tot = (T["v"][:, None] + T["u"][None, :]) / n + base
        order = np.argsort(tot, axis=None)[:topk]
        for o in order:
            i, j = np.unravel_index(o, tot.shape)
            cands.append((float(tot[i, j]), dict(h_min=h_min, mat_gate=mg, v=PL[i], u=PL[j])))
    cands.sort(key=lambda x: x[0])
    seen, top = set(), []
    for L, c in cands:
        nm = cfg_name(c)
        if nm in seen:
            continue
        seen.add(nm)
        top.append(dict(cfg=c, name=nm, approx_loss=L))
        if len(top) >= topk:
            break
    return dict(base_loss=base, n_train=n, top=top, tables=tables)


def exact_losses(ev, inp, M, cfg):
    P, tp, dp, G = apply_points(inp, M, cfg)
    R = ev.resid(P)
    L = ev.loss(R["p2pl"], R["p2s"])
    return P, R, L, tp, dp


# ============================================================================ 단계
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def save(obj, name):
    (OUT / name).write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=1, default=float))


def cfg_from_json(c):
    return dict(h_min=float(c["h_min"]), mat_gate=bool(c["mat_gate"]), v=tuple(c["v"]), u=tuple(c["u"]))


def dev_bins(ev, R, mask):
    """dev 거리 구간(eval_DB) 통계 — eval_fixed 의 val 구간과 같은 정의(_fstats)."""
    o = {}
    for lo, hi in zip(eh.DBINS[:-1], eh.DBINS[1:]):
        m = mask & (ev.db >= lo) & (ev.db < hi)
        o[f"d{lo:g}-{hi:g}"] = eh._fstats(R["p2pl"], R["p2s"], m)
    return o


def stage_grid():
    """(1)(2) CAD-free 맵 + S0 허용 집합 + 전 dev 그리드 선택 (빠른 근사 → 상위 5 → eval_fixed('R12') dev 확정)."""
    t0 = time.time()
    inp = eh.get_inputs()
    M = maps(inp)
    syn = eh.Synth(5)
    Z0 = syn.measure("S0")
    M0 = maps(dict(inp, Zraw=Z0, Zin=Z0, VALID=syn.M.copy(), P_raw=None, P_in=None))
    adm = s0_admissible(M0)
    ev = Evaluator("R12")
    dev = ev.split == 0
    unc = fast_grid(ev, M, dev, adm=None)
    con = fast_grid(ev, M, dev, adm=adm)
    confirm = []
    for c in con["top"]:
        cfg = c["cfg"]
        P, tp, dp, G = apply_points(inp, M, cfg)
        o = eh.eval_fixed(P, "R12")
        confirm.append(dict(name=c["name"], cfg=cfg, approx_dev_loss=c["approx_loss"],
                            exact_dev_loss=o["cand"]["product_dev"]["loss_trunc"],
                            input_dev_loss=o["input"]["product_dev"]["loss_trunc"],
                            dev=o["cand"]["product_dev"], n_moved=int((tp > 1e-6).sum()), max_t=float(tp.max())))
    best = min(confirm, key=lambda r: r["exact_dev_loss"])
    rep = dict(stage="grid", secs=time.time() - t0,
               maps=dict(otsu={k: v for k, v in M["otsu"].items() if k not in ("hist", "edges")}, principal_point=M["pp"],
                         zbar=M["zbar"], cos_fit_frac=float(M["cos_good"][np.isfinite(M["Z"])].mean())),
               maps_S0=dict(otsu={k: v for k, v in M0["otsu"].items() if k not in ("hist", "edges")}),
               s0_admissible=adm, unconstrained=dict(base=unc["base_loss"], top=unc["top"], tables=unc["tables"]),
               constrained=dict(base=con["base_loss"], top=con["top"], tables=con["tables"]),
               confirm_R12=confirm, selected=dict(name=best["name"], cfg=best["cfg"]))
    save(rep, "grid.json")
    np.savez_compressed(OUT / "maps_hist.npz", hist=np.array(M["otsu"]["hist"]), edges=np.array(M["otsu"]["edges"]),
                        hist_S0=np.array(M0["otsu"]["hist"]), edges_S0=np.array(M0["otsu"]["edges"]))
    print(json.dumps(_jsonable(dict(selected=rep["selected"], confirm=[(r["name"], r["approx_dev_loss"], r["exact_dev_loss"])
                                                                         for r in confirm],
                                    unconstrained_top=[(r["name"], r["approx_loss"]) for r in unc["top"]],
                                    base=con["base_loss"])), indent=1))
    return rep


def stage_cv():
    """(3) body 그룹 교차검증: 그룹 k 를 빼고 dev 로 고른 cfg_k(빠른 근사 상위 5 → 정확 잔차 확정)가
    빠진 그룹 k 의 dev 절단 손실을 늘리면 cfg_k 기각. 세 접기 모두 기각이 없어야 통과."""
    t0 = time.time()
    inp = eh.get_inputs()
    M = maps(inp)
    syn = eh.Synth(5)
    Z0 = syn.measure("S0")
    M0 = maps(dict(inp, Zraw=Z0, Zin=Z0, VALID=syn.M.copy(), P_raw=None, P_in=None))
    adm = s0_admissible(M0)
    ev = Evaluator("R12")
    L0 = ev.loss(ev.R0["p2pl"], ev.R0["p2s"])
    cache = {}

    def exact(cfg):
        nm = cfg_name(cfg)
        if nm not in cache:
            P, R, L, tp, dp = exact_losses(ev, inp, M, cfg)
            cache[nm] = L
        return cache[nm]

    folds = {}
    for k, bodies in GROUPS.items():
        others = tuple(b for g, bs in GROUPS.items() if g != k for b in bs)
        tr = ev.group_mask(others)
        te = ev.group_mask(bodies)
        fg = fast_grid(ev, M, tr, adm=adm)
        conf = []
        for c in fg["top"]:
            L = exact(c["cfg"])
            conf.append(dict(name=c["name"], cfg=c["cfg"], approx_train=c["approx_loss"], exact_train=float(L[tr].mean())))
        best = min(conf, key=lambda r: r["exact_train"])
        L = exact(best["cfg"])
        held_in, held_c = float(L0[te].mean()), float(L[te].mean())
        folds[k] = dict(held_out_bodies=bodies, train_bodies=others, n_train=int(tr.sum()), n_held=int(te.sum()),
                        train_input=float(L0[tr].mean()), confirm=conf, cfg=best["name"], cfg_dict=best["cfg"],
                        held_input_loss=held_in, held_cand_loss=held_c, held_delta=held_c - held_in,
                        held_delta_rel=(held_c - held_in) / held_in, rejected=bool(held_c > held_in))
    rep = dict(stage="cv", secs=time.time() - t0, folds=folds, pass_cv=bool(not any(f["rejected"] for f in folds.values())))
    save(rep, "cv.json")
    print(json.dumps(_jsonable({k: (f["cfg"], f["held_delta"], f["rejected"]) for k, f in folds.items()}), indent=1))
    return rep


def stage_final():
    """(4)(5)(6) 선택 cfg: 4 mm 밖 이동 0, eval_jig, eval_synth(S0, SEN), save_candidate, eval_fixed R12·Y3."""
    t0 = time.time()
    g = json.loads((OUT / "grid.json").read_text())
    cv = json.loads((OUT / "cv.json").read_text())
    cfg = cfg_from_json(g["selected"]["cfg"])
    name = cfg_name(cfg)
    rep = dict(stage="final", cfg=name, cfg_dict=cfg)
    if cfg["v"][0] == 0 and cfg["u"][0] == 0:
        rep["stopped"] = "선택된 A=0 (두 군 모두) → 후보 중단"
        save(rep, "final.json")
        return rep
    inp = eh.get_inputs()
    M = maps(inp)
    P, tp, dp, G = apply_points(inp, M, cfg)
    D = eh._prep_load()
    moved = tp > 1e-6
    db_pts = D["eval_DB"][inp["row"], inp["col"]]
    lab_pts = D["eval_LAB"][inp["row"], inp["col"]]
    disp = np.linalg.norm(P - inp["P_in"], axis=1)
    rep["moves"] = dict(n_moved=int(moved.sum()), n_moved_gt_1um=int((disp > 1e-3).sum()), max_t=float(tp.max()),
                        mean_t_moved=float(tp[moved].mean()), frac_at_cap=float((tp[moved] >= T_MAX - 1e-9).mean()),
                        max_d_moved_mm=float(dp[moved].max()), n_moved_beyond_reach=int((moved & ~(dp <= REACH_MM)).sum()),
                        n_moved_evalDB_gt4=int((moved & (db_pts > 4.0)).sum()),
                        by_label={str(int(l)): int((moved & (lab_pts == l)).sum()) for l in np.unique(lab_pts[moved])},
                        reach_ok=bool((moved & ~(dp <= REACH_MM)).sum() == 0))
    # 지그
    rep["jig"] = eh.eval_jig(P, one_sided=False)
    # 합성 (S0 이동 0 확인, SEN 보고)
    syn = eh.eval_synth(lambda Zm, ii: algorithm(Zm, ii, cfg), conds=("S0", "SEN"), cand_class="empirical_lift")
    rep["synth"] = syn
    # 저장
    meta = dict(candidate="E1", cfg=name, cfg_dict=cfg, spec="results/edge_prep/v4/analysis/design.md §4 E1",
                deviations=DEVIATIONS, selection="dev(R12 고정) 절단 손실, val 미사용", needs_user_decision=True)
    f = eh.save_candidate(f"edge_E1_{name}", P, meta)
    rep["saved"] = str(f.relative_to(eh.ROOT))
    # 실측 고정 자세 평가
    ev = Evaluator("R12")
    R = ev.resid(P)
    dev = ev.split == 0
    rep["dev_bins_R12"] = dict(input=dev_bins(ev, ev.R0, dev), cand=dev_bins(ev, R, dev))
    rep["dev_bins_R12"]["max_rmse_worsening"] = float(max(
        rep["dev_bins_R12"]["cand"][k]["rmse"] - rep["dev_bins_R12"]["input"][k]["rmse"] for k in rep["dev_bins_R12"]["cand"]))
    L0, L1 = ev.loss(ev.R0["p2pl"], ev.R0["p2s"]), ev.loss(R["p2pl"], R["p2s"])
    rep["per_group_dev_R12"] = {k: dict(input=float(L0[ev.group_mask(b)].mean()), cand=float(L1[ev.group_mask(b)].mean()))
                                for k, b in GROUPS.items()}
    rep["per_group_val_R12"] = {k: dict(input=float(L0[ev.group_mask(b, 1)].mean()), cand=float(L1[ev.group_mask(b, 1)].mean()))
                                for k, b in GROUPS.items()}
    for model in ("R12", "Y3"):
        rep[f"fixed_{model}"] = eh.eval_fixed(P, model)
    # 판정 (사전 고정: CRIT_V2 empirical_lift + design 합격(제안) a–d; e(refit)·f(사용자 결정)는 이 과제 밖)
    fr = rep["fixed_R12"]
    crit = dict(
        a_cv_pass=cv["pass_cv"],
        b_dev_loss_decrease=bool(fr["cand"]["product_dev"]["loss_trunc"] < fr["input"]["product_dev"]["loss_trunc"]),
        b_dev_bins_ok=bool(rep["dev_bins_R12"]["max_rmse_worsening"] <= eh.CRIT_V2["common"]["bin_worse_max"]),
        c_jig_pass=rep["jig"]["verdict"]["pass"],
        d_s0_moves_zero=syn["verdict"].get("s0_moves_zero_ok", False),
        reach_4mm_ok=rep["moves"]["reach_ok"])
    crit["pass_pre_registered"] = bool(all(crit.values()))
    rep["criteria"] = crit
    rep["secs"] = time.time() - t0
    save(rep, "final.json")
    print(json.dumps(_jsonable(crit), indent=1))
    return rep


DEVIATIONS = [
    "재질 게이트 잡음 존재 검사 추가(R_NOISE_MIN=0.1 µm): 사양대로의 화소별 Otsu 는 무잡음 S0 에서 CAD 곡률을 '거친' 군으로 잡아 "
    "게이트가 통과했다(설계 가정 'S0 거칠기 0' 불성립). Otsu 매끈 군 기하평균이 0.1 µm 미만이면 재질 판정을 정의하지 않는다.",
    "S0 허용 제약: S0 에서 채택 픽셀이 생기는 (h_min, 게이트, 군)은 A>0 을 선택에서 제외(CRIT_V2 s0_moves_zero 는 필수 조건). "
    "결과적으로 재질 게이트 끔 cfg 는 A=0 만 허용. 제약 없는 선택 결과도 함께 보고.",
    "'다른 경계' 해석: 빈 픽셀 ∪ 게이트 밖 단차 앞면(h<h_min 및 재질 게이트 탈락) ∪ 깊은 쪽 단차 픽셀. 가장 가까운 경계가 게이트 통과 단차인 점만 이동.",
    "군 배정: F_v, F_u 중 더 가까운 단차의 군 프로파일만 적용(군별 손실이 분리되어 v·u 를 독립 탐색).",
    "빠른 근사: p2pl' = p2pl − t·cosθ̂ (t 상한 적용, 상한 미도달 시 사양의 p2pl − Δ_up 와 같음), p2s'² = p2s² − p2pl² + p2pl'².",
    "cosθ̂: 5×5 같은 성분 LS 평면의 원근 정합 법선(주점은 RAYN 2차 적합으로 CAD-free 추정; P_raw 기반 값과 0.1 px 일치).",
]


C_IN, C_CA, C_PR, INK2, GRID_C = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#e6e5e0"


def stage_plot():
    """그림: fig1 거리별 평균 p2pl 프로파일(dev 선택·val 보고), fig2 이동량 지도, fig3 교차검증."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    g = json.loads((OUT / "grid.json").read_text())
    cv = json.loads((OUT / "cv.json").read_text())
    cfg = cfg_from_json(g["selected"]["cfg"])
    inp = eh.get_inputs()
    M = maps(inp)
    P, tp, dp, G = apply_points(inp, M, cfg)
    ev = Evaluator("R12")
    R = ev.resid(P)
    d, grp, el = G["d"][ev.rc], G["grp"][ev.rc], G["elig"][ev.rc]
    edges = np.arange(0, REACH_MM + 0.25, 0.25)
    xc = 0.5 * (edges[:-1] + edges[1:])
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True, sharey=True)
    for si, (sn, sp) in enumerate((("dev (선택)", 0), ("val (보고 전용)", 1))):
        for gi, gn in enumerate(("v", "u")):
            a = ax[si, gi]
            m = (ev.split == sp) & el & (grp == gi)
            inl0, inl1 = ev.R0["p2s"] <= eh.TAU, R["p2s"] <= eh.TAU
            for lab, RR, inl, col in (("입력", ev.R0, inl0, C_IN), ("E1 후보", R, inl1, C_CA)):
                y = [np.mean(RR["p2pl"][m & inl & (d >= lo) & (d < hi)]) if (m & inl & (d >= lo) & (d < hi)).sum() >= 30
                     else np.nan for lo, hi in zip(edges[:-1], edges[1:])]
                a.plot(xc, y, "-o", color=col, lw=2, ms=4, label=lab)
            A, mu, w = cfg[gn]
            xs = np.linspace(0, REACH_MM, 200)
            if A:
                a.plot(xs, A * np.exp(-0.5 * ((xs - mu) / w) ** 2), "--", color=C_PR, lw=2, label=f"보정 프로파일 Δ_up (A={A}, μ={mu}, w={w})")
            a.axhline(0, color=INK2, lw=0.8)
            a.grid(color=GRID_C, lw=0.6)
            a.set_title(f"{sn} · 군 {gn} (n={int(m.sum())})", fontsize=10)
            if si == 1:
                a.set_xlabel("게이트 통과 단차까지 거리 d (mm, CAD-free)")
            if gi == 0:
                a.set_ylabel("R12 고정 p2pl 평균 (mm, + = 표면 위)")
            a.legend(fontsize=7.5, loc="upper right")
    fig.suptitle(f"E1 {cfg_name(cfg)} — 거리별 평균 법선 잔차 (대응점, 0.25 mm 구간, n≥30)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_profile.png", dpi=130)
    plt.close(fig)
    # fig2 이동량 지도
    T = np.full(M["Z"].shape, np.nan)
    T[inp["row"], inp["col"]] = np.where(tp > 1e-6, tp, np.nan)
    fig, a = plt.subplots(figsize=(10, 7.4))
    a.imshow(np.where(np.isfinite(M["Z"]), 1.0, np.nan), cmap="gray", vmin=0, vmax=1.6, interpolation="nearest")
    im = a.imshow(T, cmap="Oranges", vmin=0, vmax=T_MAX, interpolation="nearest")
    a.set_title(f"E1 광선 방향 이동량 t (mm) — 이동 {int((tp > 1e-6).sum()):,}점, 최대 {tp.max():.3f} mm (회색 = 무이동 측정 픽셀)",
                fontsize=10)
    a.set_xlabel("col (u)"); a.set_ylabel("row (v)")
    fig.colorbar(im, ax=a, shrink=0.7, label="t (mm)")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_move_map.png", dpi=120)
    plt.close(fig)
    # fig3 교차검증
    fig, a = plt.subplots(figsize=(8.5, 3.4))
    ks = list(cv["folds"])
    vals = [100 * cv["folds"][k]["held_delta_rel"] for k in ks]
    gname = {"G1": "TEMPLE_L", "G2": "TEMPLE_R", "G3": "COVER_REAR·SPK_R·SPK_L"}
    lbl = [f"{k}({gname[k]}) 제외 선택\n{cv['folds'][k]['cfg']}" for k in ks]
    a.barh(range(len(ks)), vals, color=C_CA, height=0.5)
    for i, v in enumerate(vals):
        a.text(v, i, f" {v:+.2f} %", va="center", ha="left" if v >= 0 else "right", fontsize=8, color="#0b0b0b")
    a.set_yticks(range(len(ks)))
    a.set_yticklabels(lbl, fontsize=8)
    a.axvline(0, color=INK2, lw=0.8)
    a.grid(axis="x", color=GRID_C, lw=0.6)
    a.set_xlabel("빠진 그룹 dev 절단 손실 변화 (%) — 음수 = 개선, 양수면 cfg 기각")
    a.set_title("body 그룹 교차검증 — 빠진 그룹의 dev 손실", fontsize=10)
    a.invert_yaxis()
    lo = min(vals + [0])
    a.set_xlim(lo * 1.6 - 0.1, 0.6)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_cv.png", dpi=130)
    plt.close(fig)


def stage_report():
    """grid / cv / final 을 report.json 으로 묶는다."""
    g = json.loads((OUT / "grid.json").read_text())
    cv = json.loads((OUT / "cv.json").read_text())
    f = json.loads((OUT / "final.json").read_text())
    fx = lambda m, k: dict(input=f[f"fixed_{m}"]["input"][k], cand=f[f"fixed_{m}"]["cand"][k])
    summ = {}
    for m in ("R12", "Y3"):
        summ[m] = {k: fx(m, k) for k in f[f"fixed_{m}"]["cand"] if k.startswith(("product_", "rim_"))}
    s = f["synth"]
    sen = s["SEN"]
    sen_v = dict(band_ratio=sen["product"]["band"]["cand"]["rms"] / sen["product"]["band"]["input"]["rms"],
                 nonharm=eh._nonharm(s, "SEN", eh.CRIT_V2["common"]), moves=sen["moves"])
    rep = dict(
        id="E1", candidate="단차 외곽 융기(lift) 프로파일 보정", cand_class="empirical_lift", series=eh.SERIES,
        input_filter=eh.INPUT_FILTER, script="src/edge_cand_E1.py",
        spec="results/edge_prep/v4/analysis/design.md §4 E1, design_result.json candidates[E1]",
        criteria_source="decisions.md 2026-10-28 CRIT_V2 / edge_harness.CRIT_V2['empirical_lift']",
        deviations=DEVIATIONS,
        selected_cfg=f["cfg"], selected_cfg_dict=f["cfg_dict"], saved_candidate=f.get("saved"),
        grid_boundary_note="선택 A=0.10 은 그리드 상한(두 군), u 군 μ=0.75·w=0.35 는 그리드 하한. 사전 고정 그리드를 넓히지 않았다.",
        selection=dict(objective="R12 고정 product dev 절단 손실 (val 미사용)", fast_top5_confirm=g["confirm_R12"],
                       unconstrained_fast_top=g["unconstrained"]["top"], s0_admissible=g["s0_admissible"],
                       per_gate_best=g["constrained"]["tables"]),
        maps=dict(real=g["maps"], S0=g["maps_S0"]),
        cv=cv, moves=f["moves"], jig=f["jig"],
        synth=dict(verdict=s["verdict"], S0_moves=s["S0"]["moves"], SEN=sen_v, SEN_full=sen,
                   SENL="미실행(하네스에 SENL 조건 없음, 설계상 보고 전용)", info=s["info"]),
        dev_bins_R12=f["dev_bins_R12"], per_group_dev_R12=f["per_group_dev_R12"], per_group_val_R12=f["per_group_val_R12"],
        fixed=summ, fixed_full=dict(R12=f["fixed_R12"], Y3=f["fixed_Y3"]),
        criteria=f["criteria"],
        not_done=["refit(R12 → Y3 재정합) dev 개선 — 설계 합격(제안) (e), 이 과제 범위 밖",
                  "SENL 보고 — 하네스 미구현"],
        needs_user_decision=True,
        user_decision="원인 미확인(+0.06–0.09 mm) 편향을 CAD 쪽으로 보정하는 것이 측정 용도상 허용되는지. 실제 가장자리 들림·립이면 검사 대상 편차를 가린다.",
        status="pass_pre_registered" if f["criteria"]["pass_pre_registered"] else "fail",
    )
    save(rep, "report.json")
    print(rep["status"], rep["selected_cfg"])


def stage_all():
    stage_grid()
    stage_cv()
    stage_final()
    stage_plot()
    stage_report()


if __name__ == "__main__":
    {"grid": stage_grid, "cv": stage_cv, "final": stage_final, "plot": stage_plot, "report": stage_report,
     "all": stage_all}[sys.argv[1]]()
