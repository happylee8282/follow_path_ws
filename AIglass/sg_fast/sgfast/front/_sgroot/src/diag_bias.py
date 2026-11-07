"""F007 진단 (key=bias): H2 체계적 깊이(광선 방향) 편향 가설 검증.

목적: N10 / R12 잔차의 부호 평균·RMS 가 입사각, 화면 위치(u,v / 시야각), 깊이 z, 깊이 불연속까지의 거리,
CAD 곡률, body, PCD 국소 밀도에 따라 체계적으로 변하는지 측정하고, 측정점을 카메라 광선 방향으로만 옮기는
저자유도 센서 보정 모델을 dev(split==0) 제품점에서만 적합한 뒤 고정 평가 정의 metrics() 로 val/all 에서 검증한다.

규칙: 원본 PCD/CAD/결과 파일은 읽기만 한다. expt.record() 를 호출하지 않는다. 정합 변환/보정 메쉬는 고정
(R12 transforms, N10 transforms + deformed_vertices). 적합 데이터는 dev 제품점(또는 지그점)뿐이며 val 은 평가에만 사용.
출력: results/f007_diag/bias/ (summary.json, README.md, *.png).  캐시: $DIAG_SCRATCH (기본 시스템 임시폴더).
사용: SG_SERIES=v2 python diag_bias.py
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import ROOT, local_plane_stats, save_json  # noqa: E402
from evaluate import TAU, metrics, residuals  # noqa: E402
from icp import MeshTarget, icp  # noqa: E402
from expt import BODY_NAMES, EXP_DIR  # noqa: E402
from nonrigid_experiments import bodies  # noqa: E402
from rigid_experiments import BSC, DEV, LAB, P, SETS, SPLIT, T_JIG, VALID  # noqa: E402
from scene import CadScene, transform  # noqa: E402

OUT = ROOT / "results/f007_diag/bias"
OUT.mkdir(parents=True, exist_ok=True)
SCR = Path(os.environ.get("DIAG_SCRATCH", tempfile.gettempdir())) / "diag_bias_cache"
SCR.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(0)
EXPS = {"R12": "R12_piecewise_tukey_multistart", "N10": "N10_ffd3d_h5_b1_m100_mu0.05"}
JUMP_MM = 1.0          # 인접 화소 거리(range) 차 > 1 mm (0.2 mm 화소에서 경사 ~79° 초과) = 깊이 불연속
DETAIL_S = (0.4, 0.8, 1.6)  # mm: 화상 공간 국소 평면 적합 가우시안 스케일 (상세 성분 h_s = rho - plane)
CURV_R = 0.8           # mm: CAD 곡률(형상 연산자) 추정 반경
DENS_R = 0.5           # mm: PCD 국소 밀도 반경
N_OUTER = 3            # 보정 모델 적합 외부 반복 (대응 재계산, 정합 고정)
COL = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", magenta="#e87ba4", green="#008300",
           violet="#4a3aa7", red="#e34948", ink="#0b0b0b", ink2="#52514e", grid="#e4e3df")
BODY_COL = {1: COL["blue"], 2: COL["orange"], 3: COL["aqua"], 4: COL["yellow"], 5: COL["magenta"]}


# ----------------------------------------------------------------------------- 화소 격자
def pixel_grid():
    """Zivid PCD 는 NaN 제거된 행 우선 순서로 저장되어 있다 → (row, col) 복원. 반환 img[r,c] = 점 인덱스 or -1."""
    u = P[:, 0] / P[:, 2]
    du = np.diff(u)
    pitch = float(np.median(du[(du > 0) & (du < 6e-4)]))
    br = np.nonzero(du < -50 * pitch)[0]
    start = np.r_[0, br + 1]; end = np.r_[br + 1, len(u)]
    row = np.repeat(np.arange(len(start)), end - start)
    st = np.r_[0, np.round(du / pitch)].astype(int); st[start] = 0
    crel = np.zeros(len(u), int)
    for s, e in zip(start, end):
        crel[s:e] = np.cumsum(st[s:e])
    uf = u[start]
    edge = uf < np.percentile(uf, 50) + 0.5 * pitch
    rr = np.arange(len(start))
    ul = np.interp(rr, rr[edge], ndimage.median_filter(uf[edge], 5))
    col = crel + np.repeat(np.round((uf - ul) / pitch).astype(int), end - start)
    img = -np.ones((row.max() + 1, col.max() + 1), np.int64)
    assert (img[row, col] < 0).all()
    img[row, col] = np.arange(len(u))
    assert len(np.unique(row * 10000 + col)) == len(u), "화소 중복"
    # 격자 규칙성 검증: 이웃 화소 u,v 1·2차 차분
    v = P[:, 1] / P[:, 2]
    a, b = img[:-1], img[1:]; m = (a >= 0) & (b >= 0)
    a2, b2 = img[:, :-1], img[:, 1:]; m2 = (a2 >= 0) & (b2 >= 0)
    c3 = img[:, :-2], img[:, 1:-1], img[:, 2:]; m3 = (c3[0] >= 0) & (c3[1] >= 0) & (c3[2] >= 0)
    sec = (u[c3[0][m3]] - 2 * u[c3[1][m3]] + u[c3[2][m3]]) / pitch
    rc = np.c_[np.ones(len(u)), col, row, col ** 2, row ** 2, col * row]
    lin_res = [float(np.std(y - rc[:, :3] @ np.linalg.lstsq(rc[:, :3], y, rcond=None)[0]) / pitch) for y in (u, v)]
    quad_res = [float(np.std(y - rc @ np.linalg.lstsq(rc, y, rcond=None)[0]) / pitch) for y in (u, v)]
    info = dict(pitch_rad=pitch, footprint_mm_at_515=pitch * 515, shape=list(img.shape), n_points=int(len(u)),
                fill_fraction=float(len(u) / img.size),
                vertical_neighbor_du_px_std=float(np.std((u[b[m]] - u[a[m]]) / pitch)),
                vertical_neighbor_dv_px_mean=float(np.mean((v[b[m]] - v[a[m]]) / pitch)),
                horizontal_neighbor_du_px_mean=float(np.mean((u[b2[m2]] - u[a2[m2]]) / pitch)),
                horizontal_neighbor_dv_px_std=float(np.std((v[b2[m2]] - v[a2[m2]]) / pitch)),
                second_diff_u_px_std=float(np.std(sec)),
                global_linear_fit_resid_px_std_uv=lin_res, global_quadratic_fit_resid_px_std_uv=quad_res,
                note="u=x/z, v=y/z 가 (col,row) 의 매끈한 함수(국소 지터 ~1e-3 px) → 각 화소의 광선은 고정, "
                     "측정 오차는 광선(깊이) 방향 성분뿐이다.")
    return img, row, col, pitch, info


# ----------------------------------------------------------------------------- PCD 전용 특징
def image_features(img, row, col, pitch):
    H, W = img.shape
    M = img >= 0
    rho_all = np.linalg.norm(P, axis=1)
    R = np.zeros(img.shape); R[M] = rho_all[img[M]]
    # 4-이웃 불연속/결측
    jump = np.zeros(img.shape, bool); hole = np.zeros(img.shape, bool)
    side = np.zeros(img.shape)  # +1 near side (자신이 더 가까움), -1 far side
    best = np.zeros(img.shape)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        Ms = np.zeros_like(M); Rs = np.zeros_like(R); inb = np.zeros_like(M)
        sr = slice(max(dr, 0), H + min(dr, 0)); dr_ = slice(max(-dr, 0), H + min(-dr, 0))
        sc = slice(max(dc, 0), W + min(dc, 0)); dc_ = slice(max(-dc, 0), W + min(-dc, 0))
        Ms[dr_, dc_] = M[sr, sc]; Rs[dr_, dc_] = R[sr, sc]; inb[dr_, dc_] = True
        hole |= M & inb & ~Ms
        d = np.where(M & Ms, Rs - R, 0.0)
        j = np.abs(d) > JUMP_MM
        jump |= j
        upd = j & (np.abs(d) > best)
        side[upd] = np.sign(d[upd]); best[upd] = np.abs(d[upd])
    dj, ij = ndimage.distance_transform_edt(~jump, return_indices=True)
    dh = ndimage.distance_transform_edt(~hole)
    side_nb = side[ij[0], ij[1]]
    # 화상 공간 국소 평면 적합 (정규화 합성곱) → 상세 성분 h_s = rho - plane_s(center)
    zmed = float(np.median(P[:, 2]))
    det = {}
    Mf = M.astype(float)
    for s in DETAIL_S:
        sig = s / (pitch * zmed)
        rad = int(np.ceil(3 * sig))
        x = np.arange(-rad, rad + 1, dtype=float)
        g = np.exp(-x ** 2 / (2 * sig ** 2))
        ks = {0: g, 1: g * x, 2: g * x * x}

        def corr(Im, kr, kc):
            return ndimage.correlate1d(ndimage.correlate1d(Im, ks[kr], axis=0, mode="constant"), ks[kc], axis=1, mode="constant")

        m = {(i, j): corr(Mf, i, j) for (i, j) in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))}
        bm = {(i, j): corr(Mf * R, i, j) for (i, j) in ((0, 0), (1, 0), (0, 1))}
        # 미지수 [a, b_r, b_c] : rho ≈ a + b_r dr + b_c dc
        A = np.stack([np.stack([m[0, 0], m[1, 0], m[0, 1]], -1), np.stack([m[1, 0], m[2, 0], m[1, 1]], -1),
                      np.stack([m[0, 1], m[1, 1], m[0, 2]], -1)], -2)
        bb = np.stack([bm[0, 0], bm[1, 0], bm[0, 1]], -1)
        A = A[M]; bb = bb[M]
        A = A + 1e-9 * np.eye(3)
        sol = np.linalg.solve(A, bb[..., None])[..., 0]
        h = np.zeros(img.shape); h[M] = R[M] - sol[:, 0]
        det[s] = h
    fp = pitch * P[:, 2]  # 화소 footprint (mm)
    feat = dict(rho=rho_all, u=P[:, 0] / P[:, 2], v=P[:, 1] / P[:, 2], col=col.astype(float), row=row.astype(float), z=P[:, 2].copy(),
                d_jump_mm=dj[row, col] * fp, d_hole_mm=dh[row, col] * fp, jump_side=side_nb[row, col])
    for s in DETAIL_S:
        feat[f"detail_{s}"] = det[s][row, col]
    feat["field_deg"] = np.degrees(np.arccos(P[:, 2] / rho_all))
    stats = dict(n_jump_px=int(jump.sum()), n_hole_px=int(hole.sum()), jump_mm=JUMP_MM)
    return feat, stats


def pcd_normal_density(ids, feat):
    _, Nn, _, cnt = local_plane_stats(P, 0.6, ids, min_nb=6)
    d = P[ids] / feat["rho"][ids, None]
    cos_pcd = np.abs((Nn * d).sum(1))
    tree = cKDTree(P)
    dens = tree.query_ball_point(P[ids], DENS_R, return_length=True, workers=-1).astype(float)
    fp = feat["z"][ids] * 4.0165e-4
    expect = np.pi * DENS_R ** 2 * np.clip(np.nan_to_num(cos_pcd, nan=1.0), 0.05, 1) / fp ** 2
    return np.nan_to_num(cos_pcd, nan=np.nanmedian(cos_pcd)), dens, dens / expect


# ----------------------------------------------------------------------------- 정합 결과/잔차/CAD 특징
def load_reg(key):
    Tz = np.load(EXP_DIR / EXPS[key] / "transforms.npz")
    bT = {b: Tz[f"T_WC_body{b}"] for b in BODY_NAMES}
    if key == "N10":
        B = bodies()
        D = np.load(EXP_DIR / EXPS[key] / "deformed_vertices.npz")
        for b, db in B.items():
            db.V = np.vstack([D[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        scenes = {b: db.scene() for b, db in B.items()}
    else:
        B = None
        scenes = BSC
    return bT, scenes, B


def ray_dirs_W(idx, body, bT):
    d = P[idx] / np.linalg.norm(P[idx], axis=1, keepdims=True)
    out = np.empty_like(d)
    for b in np.unique(body):
        m = body == b
        out[m] = d[m] @ bT[b][:3, :3].T
    return out


def cad_curvature(q, n, body, r=CURV_R):
    """CAD 최근접점 q 와 면 법선 n (카메라 방향으로 정렬) 으로 형상 연산자 dn = S dq 를 접평면 2D 최소제곱 추정.
    H = tr(S)/2 (>0: 카메라 쪽으로 볼록), kmax = max|eig(sym S)|."""
    Hm = np.full(len(q), np.nan); km = np.full(len(q), np.nan)
    for b in np.unique(body):
        ib = np.nonzero(body == b)[0]
        Q, N = q[ib], n[ib]
        tree = cKDTree(Q)
        pairs = tree.query_pairs(r, output_type="ndarray")
        if len(pairs) == 0:
            continue
        pi = np.r_[pairs[:, 0], pairs[:, 1]]; pj = np.r_[pairs[:, 1], pairs[:, 0]]
        # 접평면 기저
        a = np.where(np.abs(N[:, 0:1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
        e1 = np.cross(N, a); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(N, e1)
        dq = Q[pj] - Q[pi]; dn = N[pj] - N[pi]
        t = np.c_[(dq * e1[pi]).sum(1), (dq * e2[pi]).sum(1)]
        s = np.c_[(dn * e1[pi]).sum(1), (dn * e2[pi]).sum(1)]
        TT = np.zeros((len(ib), 2, 2)); TS = np.zeros((len(ib), 2, 2)); cnt = np.bincount(pi, minlength=len(ib))
        np.add.at(TT, pi, t[:, :, None] * t[:, None, :])
        np.add.at(TS, pi, t[:, :, None] * s[:, None, :])
        ok = cnt >= 8
        TT[ok] += 1e-6 * np.eye(2)
        det = TT[ok, 0, 0] * TT[ok, 1, 1] - TT[ok, 0, 1] ** 2
        ok2 = np.nonzero(ok)[0][det > 1e-6]
        S = np.linalg.solve(TT[ok2], TS[ok2])
        S = 0.5 * (S + np.transpose(S, (0, 2, 1)))
        Hm[ib[ok2]] = 0.5 * (S[:, 0, 0] + S[:, 1, 1])
        km[ib[ok2]] = np.abs(np.linalg.eigvalsh(S)).max(1)
    return Hm, km


def reg_features(key, feat_u, idx_u):
    """정합별 잔차 + CAD 의존 특징 (unfiltered 집합 = label>=1 전체)."""
    bT, scenes, B = load_reg(key)
    R = residuals(P, SETS, bT, scenes, "unfiltered")
    assert np.array_equal(R["idx"], idx_u)
    dW = ray_dirs_W(R["idx"], R["body"], bT)
    g = (dW * R["n"]).sum(1)                       # d·n
    sg = np.where(g >= 0, 1.0, -1.0)
    n_cam = -R["n"] * sg[:, None]                  # 카메라 쪽 법선
    Hc, kc = cad_curvature(R["q"], n_cam, R["body"])
    r_behind = R["p2pl"] * sg                      # >0: 측정점이 CAD 면보다 카메라에서 멀다 (광선 방향 뒤)
    return dict(bT=bT, scenes=scenes, B=B, R=R, g=g, cos_cad=np.abs(g), r_behind=r_behind, curv_H=Hc, curv_kmax=kc,
                frac_normals_facing_camera=float(np.mean(g < 0)))


# ----------------------------------------------------------------------------- 구간 통계
def binned(x, rb, absg, inl, sel, bins):
    out = []
    k = np.digitize(x, bins) - 1
    for i in range(len(bins) - 1):
        m = sel & (k == i)
        if m.sum() < 30:
            continue
        mi = m & inl
        e = dict(lo=float(bins[i]), hi=float(bins[i + 1]), n=int(m.sum()), ratio=float(mi.sum() / m.sum()))
        if mi.sum() >= 30:
            a = rb[mi]; gg = absg[mi]
            dl = float((gg * a).sum() / max((gg * gg).sum(), 1e-12))
            e.update(mean_behind=float(a.mean()), rms=float(np.sqrt(np.mean(a ** 2))), sem=float(a.std() / np.sqrt(mi.sum())),
                     ray_offset_ls=dl, rms_after_ray_offset=float(np.sqrt(np.mean((a - gg * dl) ** 2))))
        out.append(e)
    return out


def cv_binned_gain(x, rb, absg, inl, dev, val, bins):
    """비모수 1D 상한: dev 구간별 광선 오프셋(최소제곱)을 val 에 적용한 선형화 RMS (대응 고정). NaN 특징 점은 보정 0."""
    fin = np.isfinite(x)
    k = np.clip(np.digitize(np.where(fin, x, 0.0), bins) - 1, 0, len(bins) - 2)
    dl = np.zeros(len(bins) - 1)
    for i in range(len(bins) - 1):
        m = dev & inl & fin & (k == i)
        if m.sum() >= 30:
            dl[i] = (absg[m] * rb[m]).sum() / max((absg[m] ** 2).sum(), 1e-12)
    off = np.where(fin, dl[k], 0.0)
    mv = val & inl; md = dev & inl
    f = lambda mm: float(np.sqrt(np.mean((rb[mm] - absg[mm] * off[mm]) ** 2)))
    return dict(dev_before=float(np.sqrt(np.mean(rb[md] ** 2))), dev_after=f(md),
                val_before=float(np.sqrt(np.mean(rb[mv] ** 2))), val_after=f(mv), n_bins=int(len(bins) - 1))


# ----------------------------------------------------------------------------- 보정 모델
def leg(x, k):
    return np.polynomial.legendre.legval(x, [0] * k + [1])


def design(name, F, body):
    """광선 방향 보정량 δ = Φ a (mm, + = 카메라에서 멀어지는 방향). 반환 Φ (n,k), 열 이름."""
    cols, names = [], []

    def add(c, nm):
        cols.append(np.asarray(c, float)); names.append(nm)

    def body_onehot():
        for b in BODY_NAMES:
            add(body == b, f"off_{BODY_NAMES[b]}")

    def uv(deg, const=False):
        un = (F["col"] - 515.5) / 516.0; vn = (F["row"] - 373.0) / 373.5
        for i in range(deg + 1):
            for j in range(deg + 1 - i):
                if i + j == 0 and not const:
                    continue
                add(leg(un, i) * leg(vn, j), f"uv_P{i}{j}")

    c_cad, c_pcd = F["cos_cad"], F["cos_pcd"]
    zn = (F["z"] - 515.0) / 20.0
    ej = lambda lam, s: np.exp(-F["d_jump_mm"] / lam) * (F["jump_side"] == s)
    eh = lambda lam: np.exp(-F["d_hole_mm"] / lam)
    det = {s: np.clip(F[f"detail_{s}"], -0.3, 0.3) for s in DETAIL_S}
    H = np.clip(np.nan_to_num(F["curv_H"]), -0.5, 0.5)
    ld = np.clip(np.log(np.maximum(F["dens_ratio"], 1e-3)), -2, 1)
    th = np.degrees(np.arccos(np.clip(c_cad, 0, 1)))

    parts = name.split("+")
    for p in parts:
        if p == "const":
            add(np.ones(len(body)), "const")
        elif p == "body":
            body_onehot()
        elif p == "cos2cad":
            add(c_cad, "cos"); add(c_cad ** 2, "cos2")
        elif p == "cos2cad_c":
            add(np.ones(len(body)), "const"); add(c_cad, "cos"); add(c_cad ** 2, "cos2")
        elif p == "cos2pcd":
            add(c_pcd, "cos_pcd"); add(c_pcd ** 2, "cos2_pcd")
        elif p == "cos2pcd_c":
            add(np.ones(len(body)), "const"); add(c_pcd, "cos_pcd"); add(c_pcd ** 2, "cos2_pcd")
        elif p == "thetahat":  # 입사각 구간 선형 hat 기저 (10° 간격, 상수 제외 → body 와 함께)
            knots = np.arange(0, 91, 10.0)
            for kk in knots[1:]:
                add(np.clip(1 - np.abs(th - kk) / 10.0, 0, 1), f"theta_hat{int(kk)}")
        elif p.startswith("uv"):
            deg = int(p[2:].rstrip("c"))
            uv(deg, const=p.endswith("c"))
        elif p.startswith("gam"):  # 가법 모델 상한: 특징별 구간 선형 hat 기저 (첫 기저 = 기준, body offset 과 함께)
            sets = GAM_SENSOR if p == "gam" else {**GAM_SENSOR, **GAM_DETAIL}
            for fname, knots in sets.items():
                x = np.clip(np.nan_to_num(F[fname] if fname in F else F["jump_side"] * F["d_jump_mm"], nan=0.0), knots[0], knots[-1])
                for j in range(1, len(knots)):
                    lo = knots[j - 1]; hi = knots[j + 1] if j + 1 < len(knots) else None
                    w = np.where(x <= knots[j], (x - lo) / (knots[j] - lo), 0.0)
                    if hi is not None:
                        w = np.where(x > knots[j], np.clip((hi - x) / (hi - knots[j]), 0, None), w)
                    else:
                        w = np.where(x > knots[j], 1.0, w)
                    add(np.clip(w, 0, 1), f"gam_{fname}_{knots[j]:g}")
        elif p in ("rad", "rad_c"):  # 광축 기준 방사 대칭 짝수 다항식 (시야각/15°)
            fn = F["field_deg"] / 15.0
            if p == "rad_c":
                add(np.ones(len(body)), "const")
            add(fn ** 2, "rad2"); add(fn ** 4, "rad4")
        elif p == "z2":
            add(zn, "z"); add(zn ** 2, "z2")
        elif p == "edge":
            for lam in (0.3, 1.0):
                add(ej(lam, 1), f"jump_near_l{lam}"); add(ej(lam, -1), f"jump_far_l{lam}"); add(eh(lam), f"hole_l{lam}")
        elif p == "curv":
            add(H, "H"); add(np.abs(H), "absH")
        elif p == "dens":
            add(ld, "log_dens_ratio")
        elif p == "detail":
            for s in DETAIL_S:
                add(det[s], f"detail_{s}")
        else:
            raise ValueError(p)
    return np.stack(cols, 1), names


GAM_SENSOR = dict(theta_cad_deg=np.arange(0, 91, 5.0), theta_pcd_deg=np.arange(0, 61, 5.0), field_deg=np.arange(3, 17, 1.0),
                  z=np.arange(490, 509, 2.0), d_jump_signed=np.array([-10, -5, -3, -2, -1, -0.6, -0.3, 0, 0.3, 0.6, 1, 2, 3, 5, 10.0]),
                  d_hole_mm=np.array([0, 0.2, 0.4, 0.6, 1, 1.5, 2, 3, 5, 10.0]),
                  curv_H=np.array([-0.5, -0.2, -0.1, -0.05, -0.02, 0, 0.02, 0.05, 0.1, 0.2, 0.5]),
                  dens_ratio=np.array([0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6]))
GAM_DETAIL = {"detail_0.8": np.array([-0.05, -0.02, -0.01, -0.005, 0, 0.005, 0.01, 0.02, 0.05])}

MODELS = {
    # name: (design, 적합 데이터, 배치 가능성)
    "M01_const": ("const", "product_dev", "pcd_only"),
    "M02_body_offset": ("body", "product_dev", "pcd_only(body seg)"),
    "M03_cos2_cad": ("cos2cad_c", "product_dev", "cad_dependent"),
    "M04_body+cos2_cad": ("body+cos2cad", "product_dev", "cad_dependent"),
    "M05_body+cos2_pcd": ("body+cos2pcd", "product_dev", "pcd_only(body seg)"),
    "M06_body+theta_hat_cad": ("body+thetahat", "product_dev", "cad_dependent"),
    "M07_uv2_shared": ("uv2c", "product_dev", "pcd_only"),
    "M08_uv4_shared": ("uv4c", "product_dev", "pcd_only"),
    "M09_body+uv4": ("body+uv4", "product_dev", "pcd_only(body seg)"),
    "M10_body+z2": ("body+z2", "product_dev", "pcd_only(body seg)"),
    "M11_body+edge": ("body+edge", "product_dev", "pcd_only(body seg)"),
    "M12_body+curv_cad": ("body+curv", "product_dev", "cad_dependent"),
    "M13_body+density": ("body+dens", "product_dev", "pcd_only(body seg)"),
    "M14_body+detail": ("body+detail", "product_dev", "pcd_only(body seg)"),
    "M15_all_pcd": ("body+cos2pcd+uv4+z2+edge+dens+detail", "product_dev", "pcd_only(body seg)"),
    "M16_all": ("body+cos2cad+uv4+z2+edge+curv+dens+detail", "product_dev", "cad_dependent"),
    # 지그(다른 재질, 제품 평가 집합과 무관)에서 적합한 순수 센서 보정 → 제품에 그대로 적용
    "J01_jig_cos2_cad": ("cos2cad_c", "jig", "cad_dependent(jig-calibrated)"),
    "J02_jig_cos2_pcd": ("cos2pcd_c", "jig", "pcd_only(jig-calibrated)"),
    "J03_jig_uv4": ("uv4c", "jig", "pcd_only(jig-calibrated)"),
    "J04_jig_all_pcd": ("cos2pcd_c+uv4+z2+edge+dens+detail", "jig", "pcd_only(jig-calibrated)"),
    "J05_jig_radial": ("rad_c", "jig", "pcd_only(jig-calibrated)"),
    "M17_body+radial": ("body+rad", "product_dev", "pcd_only(body seg)"),
    # 절제(ablation): 'detail'(평활화와 동등) 항을 뺀 순수 편향 특징 조합
    "M18_all_pcd_no_detail": ("body+cos2pcd+uv4+z2+edge+dens", "product_dev", "pcd_only(body seg)"),
    "M19_all_no_detail": ("body+cos2cad+uv4+z2+edge+curv+dens", "product_dev", "cad_dependent"),
    # 유연한 가법 상한 (u,v 제외: 공간 위치 암기 방지). ~100 계수
    "M20_additive_bins_sensor": ("body+gam", "product_dev", "cad_dependent(upper bound)"),
    "M21_additive_bins_sensor+detail": ("body+gamd", "product_dev", "cad_dependent(upper bound)"),
}
# 재정합(dev, body 별 강체 ICP, 초기값=기존 변환, 메쉬 고정) 후 평가할 모델. CTRL = 보정 없음(재정합 자체 효과 대조군)
REREG = ("CTRL_no_correction", "J03_jig_uv4", "J05_jig_radial", "M08_uv4_shared", "M17_body+radial", "M14_body+detail",
         "M15_all_pcd", "M16_all", "M18_all_pcd_no_detail", "M19_all_no_detail", "M20_additive_bins_sensor",
         "M21_additive_bins_sensor+detail")
REREG_SCHED = [(0.75, 40), (0.5, 120)]


MIN_SUPPORT = 200.0  # 적합 점에서 Σ|Φ_j| 가 이 값 미만인 열은 제외(계수 0): 지지 없는 구간의 외삽 폭주 방지 (dev 만으로 결정)


def solve_ls(Phi, gres, r, ridge=1e-6):
    """min Σ (r + g Φ a)^2 + ridge·n·|a|^2 (열 정규화, 지지 부족 열 제외)."""
    keep = np.abs(Phi).sum(0) >= MIN_SUPPORT
    a = np.zeros(Phi.shape[1])
    if not keep.any():
        return a
    A = Phi[:, keep] * gres[:, None]
    sc = np.sqrt((A ** 2).mean(0)) + 1e-12
    An = A / sc
    lhs = An.T @ An + ridge * len(r) * np.eye(A.shape[1])
    a[keep] = np.linalg.solve(lhs, -An.T @ r) / sc
    return a


def apply_delta(delta_u, idx_u):
    Pc = P.copy()
    d = P[idx_u] / np.linalg.norm(P[idx_u], axis=1, keepdims=True)
    Pc[idx_u] = P[idx_u] + delta_u[:, None] * d
    return Pc


def fit_product(Phi_u, idx_u, body_u, reg, fit_mask_u):
    """정합(변환·메쉬) 고정, dev 제품점에서 외부 반복으로 a 추정."""
    a = np.zeros(Phi_u.shape[1])
    hist = []
    sel = np.nonzero(fit_mask_u)[0]
    for it in range(N_OUTER):
        delta = Phi_u @ a
        Pc = apply_delta(delta, idx_u)
        R = residuals(Pc, SETS, reg["bT"], reg["scenes"], "unfiltered")
        dW = ray_dirs_W(R["idx"][sel], R["body"][sel], reg["bT"])
        g = (dW * R["n"][sel]).sum(1)
        inl = R["p2s"][sel] <= TAU
        r = R["p2pl"][sel][inl]
        hist.append(dict(it=it, n_corr=int(inl.sum()), rmse=float(np.sqrt(np.mean(r ** 2)))))
        a = a + solve_ls(Phi_u[sel][inl], g[inl], r)
    return a, hist


def fit_jig(Phi_j, jig):
    a = np.zeros(Phi_j.shape[1])
    hist = []
    for it in range(N_OUTER):
        delta = Phi_j @ a
        d = P[jig["idx"]] / np.linalg.norm(P[jig["idx"]], axis=1, keepdims=True)
        Xc = transform(T_JIG, P[jig["idx"]] + delta[:, None] * d)
        r = jig["scene"].closest(Xc)
        g = ((d @ T_JIG[:3, :3].T) * r["n"]).sum(1)
        inl = r["dist"] <= TAU
        hist.append(dict(it=it, n_corr=int(inl.sum()), rmse=float(np.sqrt(np.mean(r["p2pl"][inl] ** 2)))))
        a = a + solve_ls(Phi_j[inl], g[inl], r["p2pl"][inl])
    return a, hist


KEYS = ("product_all", "product_val", "product_dev", "rim_all", "rim_val", "product_all_unfiltered", "product_val_unfiltered",
        "rim_all_unfiltered", "rim_val_unfiltered")


def brief(m):
    return {k: dict(rmse=m[k].get("rmse_p2pl"), ratio=m[k]["ratio"], n_corr=m[k]["n_corr"]) for k in KEYS}


def reregister(Pc, reg):
    """보정된 점군으로 body 별 강체 재정합: dev 제품점만, p2pl Tukey(0.3) (R12 와 동일 커널), 초기값 = 기존 변환, 메쉬 고정."""
    bT, conv, moved = {}, True, {}
    for b in BODY_NAMES:
        idx = DEV[LAB[DEV] == b]
        Tb, info = icp(Pc[idx], MeshTarget(reg["scenes"][b]), reg["bT"][b], mode="p2pl", kernel="tukey", kparam=0.3,
                       d_schedule=REREG_SCHED)
        bT[b] = Tb
        conv &= bool(info["converged"])
        moved[BODY_NAMES[b]] = float(np.sqrt(np.mean(np.sum((transform(Tb, Pc[idx]) - transform(reg["bT"][b], Pc[idx])) ** 2, 1))))
    return bT, conv, moved


def affine_resid(y, X, body):
    """body 별 [1, X, Y, Z] 최소제곱 성분 제거 (강체 정합이 흡수하는 광선 방향 성분의 1차 근사)."""
    out = np.empty_like(y)
    for b in np.unique(body):
        m = body == b
        A = np.c_[np.ones(m.sum()), X[m] - X[m].mean(0)]
        c, *_ = np.linalg.lstsq(A, y[m], rcond=None)
        out[m] = y[m] - A @ c
    return out


def ffd_vs_field(reg_n10, idx_u, field_pred_u):
    """N10 FFD 변형의 광선 방향 성분 vs 지그에서 추정한 화상 공간 깊이 편향장. 둘 다 body 별 affine 제거 후 비교."""
    R = reg_n10["R"]
    sel = VALID[idx_u] & (R["p2s"] <= TAU)
    out = {}
    a_ray = np.full(len(idx_u), np.nan)
    for b, db in reg_n10["B"].items():
        m = sel & (R["body"] == b)
        X = R["X"][m]
        q0, qd, _ = db.closest_with_origin(reg_n10["scenes"][b], X)
        dW = ray_dirs_W(idx_u[m], R["body"][m], reg_n10["bT"])
        a_ray[m] = ((qd - q0) * dW).sum(1)  # + = CAD 면이 카메라에서 멀어지는 쪽으로 변형
    m = sel & np.isfinite(a_ray)
    for nm, pred in field_pred_u.items():
        A = affine_resid(a_ray[m], R["X"][m], R["body"][m]); Fp = affine_resid(pred[m], R["X"][m], R["body"][m])
        per = {}
        for b in BODY_NAMES:
            mb = R["body"][m] == b
            per[BODY_NAMES[b]] = dict(n=int(mb.sum()), corr=float(np.corrcoef(A[mb], Fp[mb])[0, 1]),
                                      slope=float((A[mb] @ Fp[mb]) / max(Fp[mb] @ Fp[mb], 1e-12)),
                                      ffd_ray_rms_after_affine=float(np.sqrt(np.mean(A[mb] ** 2))),
                                      field_rms_after_affine=float(np.sqrt(np.mean(Fp[mb] ** 2))),
                                      field_rms_raw=float(np.sqrt(np.mean(pred[m][mb] ** 2))),
                                      field_ptp_raw=float(np.ptp(pred[m][mb])))
        out[nm] = dict(all=dict(corr=float(np.corrcoef(A, Fp)[0, 1]), slope=float((A @ Fp) / (Fp @ Fp)),
                                ffd_ray_rms_after_affine=float(np.sqrt(np.mean(A ** 2))),
                                field_rms_after_affine=float(np.sqrt(np.mean(Fp ** 2)))), per_body=per)
    out["ffd_ray_raw_rms"] = float(np.sqrt(np.nanmean(a_ray[m] ** 2)))
    return out


def fig_rereg(rr, path):
    names = [n for n in rr["N10"] if not n.startswith("CTRL")]
    fig, axs = plt.subplots(1, 2, figsize=(16, 0.5 * len(names) + 2), sharey=True)
    y = np.arange(len(names))
    for ax, metric, lab in ((axs[0], "rmse", "val RMSE gain vs re-registered control (mm), positive = better"),
                            (axs[1], "ratio", "val ratio gain vs re-registered control, positive = better")):
        for key, region, col, off in (("N10", "product", COL["blue"], -0.2), ("N10", "rim", COL["orange"], -0.07),
                                      ("R12", "product", COL["aqua"], 0.07), ("R12", "rim", COL["violet"], 0.2)):
            vals = [rr[key][n][f"gain_vs_ctrl_val_{metric}"][region] for n in names]
            ax.barh(y + off, vals, height=0.12, color=col, label=f"{key} {region}_val")
        ax.axvline(0, color=COL["ink2"], lw=0.8); ax.set_xlabel(lab, fontsize=9); style(ax)
    axs[0].set_yticks(y); axs[0].set_yticklabels(names, fontsize=8); axs[0].invert_yaxis()
    axs[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("After correction + per-body rigid re-registration (dev only). Target gap N10 product val: 0.0265 mm", fontsize=11)
    plt.tight_layout(); plt.savefig(path, dpi=80); plt.close()


# ----------------------------------------------------------------------------- 그림
def style(ax):
    ax.grid(True, color=COL["grid"], lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=COL["ink2"], labelsize=8)


def fig_bias_curves(tabs, path, quantity="mean_behind", ylabel="mean signed residual, + = behind CAD (mm)"):
    feats = [("theta_cad_deg", "incidence vs CAD normal (deg)"), ("theta_pcd_deg", "incidence vs PCD normal (deg)"),
             ("field_deg", "field angle (deg)"), ("u_deg", "image u angle (deg)"), ("v_deg", "image v angle (deg)"),
             ("z", "depth z (mm)"), ("d_jump_near", "dist. to depth jump, near side (mm)"),
             ("d_jump_far", "dist. to depth jump, far side (mm)"), ("d_hole", "dist. to missing pixel (mm)"),
             ("curv_H", "CAD mean curvature H (1/mm), + convex"), ("dens_ratio", "PCD density / expected"),
             ("detail_0.8", "PCD detail h(0.8 mm) (mm)")]
    fig, axs = plt.subplots(3, 4, figsize=(18, 11))
    for ax, (f, lab) in zip(axs.ravel(), feats):
        for (key, split, col, ls) in (("N10", "dev", COL["blue"], "-"), ("N10", "val", COL["orange"], "-"),
                                     ("R12", "val", COL["aqua"], "--"), ("JIG", "all", COL["ink2"], ":")):
            t = tabs.get(key, {}).get(split, {}).get(f)
            if not t:
                continue
            xs = [0.5 * (e["lo"] + e["hi"]) if np.isfinite(e["hi"]) else e["lo"] for e in t if quantity in e]
            ys = [e[quantity] for e in t if quantity in e]
            if f in ("d_jump_near", "d_jump_far", "d_hole"):
                xs = [min(x, 12.0) for x in xs]
            ax.plot(xs, ys, ls, color=col, lw=2, marker="o", ms=4, label=f"{key} {split}")
        ax.axhline(0, color=COL["ink2"], lw=0.8)
        ax.set_xlabel(lab, fontsize=9, color=COL["ink"])
        style(ax)
    axs[0, 0].set_ylabel(ylabel, fontsize=9)
    axs[1, 0].set_ylabel(ylabel, fontsize=9)
    axs[2, 0].set_ylabel(ylabel, fontsize=9)
    axs[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{quantity} by feature (correspondences p2s<=0.3 mm only). N10/R12 product, JIG = jig surface (T_jig)", fontsize=11)
    plt.tight_layout(); plt.savefig(path, dpi=80); plt.close()


def fig_image_maps(maps, path):
    fig, axs = plt.subplots(1, len(maps), figsize=(7 * len(maps), 6))
    for ax, (title, Mg, lim) in zip(np.atleast_1d(axs), maps):
        im = ax.imshow(Mg, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        plt.colorbar(im, ax=ax, fraction=0.035, label="mean residual, + = behind CAD (mm)")
        ax.set_title(title, fontsize=10); ax.set_xlabel("image col / 8 px"); ax.set_ylabel("image row / 8 px")
    plt.tight_layout(); plt.savefig(path, dpi=80); plt.close()


FIG_EXCLUDE = ("J01_jig_cos2_cad", "J02_jig_cos2_pcd")  # 지그 입사각 범위(0-15°) 밖 외삽으로 무효 → 축척 왜곡 방지 위해 그림에서 제외 (summary 에는 기록)


def fig_models(res, base, path):
    names = [n for n in res["N10"].keys() if n not in FIG_EXCLUDE]
    fig, axs = plt.subplots(1, 2, figsize=(16, 0.42 * len(names) + 2), sharey=True)
    y = np.arange(len(names))
    for ax, metric, lab in ((axs[0], "rmse", "change in val RMSE p2pl (mm), negative = better"),
                            (axs[1], "ratio", "change in val correspondence ratio, positive = better")):
        for k, (key, region, col, off) in enumerate((("N10", "product_val", COL["blue"], -0.2), ("N10", "rim_val", COL["orange"], -0.07),
                                                     ("R12", "product_val", COL["aqua"], 0.07), ("R12", "rim_val", COL["violet"], 0.2))):
            vals = [res[key][n]["metrics"][region][metric] - base[key][region][metric] for n in names]
            ax.barh(y + off, vals, height=0.12, color=col, label=f"{key} {region}")
        ax.axvline(0, color=COL["ink2"], lw=0.8)
        ax.set_xlabel(lab, fontsize=9); style(ax)
    axs[0].set_yticks(y); axs[0].set_yticklabels(names, fontsize=8); axs[0].invert_yaxis()
    axs[1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle("Along-ray sensor correction models fitted on dev only; fixed metrics(), registration fixed "
                 "(J01/J02 omitted: jig incidence 0-15 deg only, extrapolation invalid)", fontsize=11)
    plt.tight_layout(); plt.savefig(path, dpi=80); plt.close()


def image_map(row, col, vals, mask, shape, cell=8):
    Hc, Wc = shape[0] // cell + 1, shape[1] // cell + 1
    s = np.zeros((Hc, Wc)); c = np.zeros((Hc, Wc))
    np.add.at(s, (row[mask] // cell, col[mask] // cell), vals[mask]); np.add.at(c, (row[mask] // cell, col[mask] // cell), 1)
    return np.where(c >= 5, s / np.maximum(c, 1), np.nan)


# ----------------------------------------------------------------------------- 메인
def main():
    t0 = time.time()
    summary = dict(task="H2 systematic depth (along-ray) bias diagnosis", key="bias", tau=TAU, experiments=EXPS,
                   fit_rule="모든 보정 계수는 dev(split==0) 제품 유효점(또는 지그점)에서만 적합. val 은 평가 전용.")
    img, row, col, pitch, ginfo = pixel_grid()
    summary["pixel_grid"] = ginfo
    print("grid", ginfo)
    cf = SCR / "pcd_features.npz"
    if cf.exists():
        z = np.load(cf, allow_pickle=True); feat = {k: z[k] for k in z.files if k != "stats"}; fstats = z["stats"].item()
    else:
        feat, fstats = image_features(img, row, col, pitch)
        np.savez(cf, stats=np.array(fstats, dtype=object), **feat)
    summary["discontinuity"] = fstats
    print("image features", fstats, f"{time.time() - t0:.0f}s")

    idx_u = np.nonzero(LAB >= 1)[0]
    rng = np.random.default_rng(1)
    jig_idx = np.nonzero((LAB == 0) & VALID)[0]
    jig_idx = np.sort(rng.choice(jig_idx, 150000, replace=False))
    cf2 = SCR / "pcd_normal_density.npz"
    if cf2.exists():
        z = np.load(cf2); cos_u, dens_u, dr_u, cos_j, dens_j, dr_j = (z[k] for k in ("cu", "du", "ru", "cj", "dj", "rj"))
    else:
        cos_u, dens_u, dr_u = pcd_normal_density(idx_u, feat)
        cos_j, dens_j, dr_j = pcd_normal_density(jig_idx, feat)
        np.savez(cf2, cu=cos_u, du=dens_u, ru=dr_u, cj=cos_j, dj=dens_j, rj=dr_j)
    print("normals/density", f"{time.time() - t0:.0f}s")

    def F_for(ids, extra):
        F = {k: feat[k][ids] for k in feat}
        F.update(extra)
        F["u_deg"] = np.degrees(np.arctan(F["u"])); F["v_deg"] = np.degrees(np.arctan(F["v"]))
        F["theta_pcd_deg"] = np.degrees(np.arccos(np.clip(F["cos_pcd"], 0, 1)))
        F["theta_cad_deg"] = np.degrees(np.arccos(np.clip(F["cos_cad"], 0, 1)))
        return F

    BINS = dict(theta_cad_deg=np.array([0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90.0]),
                theta_pcd_deg=np.array([0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90.0]),
                field_deg=np.arange(0, 17, 1.0), u_deg=np.arange(-16, 9, 1.0), v_deg=np.arange(-10, 9, 1.0),
                z=np.arange(490, 532, 2.0), d_jump_near=np.array([0, 0.2, 0.4, 0.6, 1, 1.5, 2, 3, 5, 10, np.inf]),
                d_jump_far=np.array([0, 0.2, 0.4, 0.6, 1, 1.5, 2, 3, 5, 10, np.inf]),
                d_hole=np.array([0, 0.2, 0.4, 0.6, 1, 1.5, 2, 3, 5, 10, np.inf]),
                d_jump_signed=np.array([-np.inf, -10, -5, -3, -2, -1, -0.6, -0.3, 0, 0.3, 0.6, 1, 2, 3, 5, 10, np.inf]),
                curv_H=np.array([-np.inf, -0.5, -0.2, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.2, 0.5, np.inf]),
                dens_ratio=np.array([0, 0.3, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6, 2.0, np.inf]),
                body=np.arange(0.5, 6.5, 1.0),
                **{f"detail_{s}": np.array([-np.inf, -0.05, -0.02, -0.01, -0.005, -0.002, 0.002, 0.005, 0.01, 0.02, 0.05, np.inf])
                   for s in DETAIL_S})

    def featvals(F, body):
        out = {k: F[k] for k in ("theta_cad_deg", "theta_pcd_deg", "field_deg", "u_deg", "v_deg", "z", "curv_H", "dens_ratio")}
        out["d_jump_near"] = np.where(F["jump_side"] > 0, F["d_jump_mm"], np.nan)
        out["d_jump_far"] = np.where(F["jump_side"] < 0, F["d_jump_mm"], np.nan)
        out["d_hole"] = F["d_hole_mm"]
        out["d_jump_signed"] = F["jump_side"] * F["d_jump_mm"]
        out["body"] = body.astype(float)
        for s in DETAIL_S:
            out[f"detail_{s}"] = F[f"detail_{s}"]
        return out

    tabs, regs, Fs, cvg = {}, {}, {}, {}
    # --- 지그 기준 (T_jig, 지그 CAD) ---
    SJ = CadScene(groups=("jig",))
    rj = SJ.closest(transform(T_JIG, P[jig_idx]))
    dWj = (P[jig_idx] / feat["rho"][jig_idx, None]) @ T_JIG[:3, :3].T
    gj = (dWj * rj["n"]).sum(1)
    Fj = F_for(jig_idx, dict(cos_pcd=cos_j, dens=dens_j, dens_ratio=dr_j, cos_cad=np.abs(gj), curv_H=np.full(len(jig_idx), np.nan)))
    inl_j = rj["dist"] <= TAU
    rb_j = rj["p2pl"] * np.where(gj >= 0, 1, -1)
    jig = dict(idx=jig_idx, scene=SJ, F=Fj)
    fvj = featvals(Fj, np.zeros(len(jig_idx)))
    tabs["JIG"] = {"all": {f: binned(fvj[f], rb_j, np.abs(gj), inl_j, np.isfinite(fvj[f]), BINS[f]) for f in fvj if f not in ("body", "curv_H")}}
    summary["jig_reference"] = dict(n=int(len(jig_idx)), ratio=float(inl_j.mean()), rmse_corr=float(np.sqrt(np.mean(rj["p2pl"][inl_j] ** 2))),
                                    mean_behind=float(rb_j[inl_j].mean()), frac_normals_facing_camera=float(np.mean(gj < 0)))
    print("jig", summary["jig_reference"])

    base = {}
    for key in ("R12", "N10"):
        reg = reg_features(key, feat, idx_u)
        regs[key] = reg
        R = reg["R"]
        F = F_for(idx_u, dict(cos_pcd=cos_u, dens=dens_u, dens_ratio=dr_u, cos_cad=reg["cos_cad"], curv_H=reg["curv_H"],
                              curv_kmax=reg["curv_kmax"]))
        Fs[key] = F
        body = R["body"]
        valid = VALID[idx_u]
        sp = SPLIT[idx_u]
        inl = R["p2s"] <= TAU
        dev = valid & (sp == 0); val = valid & (sp == 1)
        fv = featvals(F, body)
        tabs[key] = {s: {f: binned(fv[f], reg["r_behind"], reg["cos_cad"], inl, m & np.isfinite(fv[f]), BINS[f]) for f in fv}
                     for s, m in (("dev", dev), ("val", val))}
        tabs[key]["val_by_body"] = {BODY_NAMES[b]: {f: binned(fv[f], reg["r_behind"], reg["cos_cad"], inl, val & (body == b) & np.isfinite(fv[f]), BINS[f])
                                                    for f in ("theta_cad_deg", "d_jump_near", "d_jump_far", "curv_H", "field_deg")}
                                    for b in BODY_NAMES}
        cvg[key] = {f: cv_binned_gain(fv[f], reg["r_behind"], reg["cos_cad"], inl, dev, val, BINS[f])
                    for f in fv if f not in ("d_jump_near", "d_jump_far")}
        m0, _ = metrics(P, SETS, reg["bT"], reg["scenes"], BODY_NAMES)
        base[key] = brief(m0)
        rec = json.loads((EXP_DIR / EXPS[key] / "record.json").read_text())["metrics"]
        repro = {k: abs(m0[k]["rmse_p2pl"] - rec[k]["rmse_p2pl"]) + abs(m0[k]["ratio"] - rec[k]["ratio"]) for k in KEYS}
        summary.setdefault("baseline", {})[key] = dict(metrics=base[key], max_abs_diff_vs_record=float(max(repro.values())),
                                                        frac_normals_facing_camera=reg["frac_normals_facing_camera"])
        print(key, "baseline repro diff", max(repro.values()), base[key]["product_val"], base[key]["rim_val"])
        # 전체 상관 요약 (val, 대응점)
        mv = val & inl
        cc = {}
        for f in ("theta_cad_deg", "theta_pcd_deg", "field_deg", "z", "curv_H", "dens_ratio", "detail_0.4", "detail_0.8", "detail_1.6"):
            x = fv[f][mv]; y = reg["r_behind"][mv]; ok = np.isfinite(x)
            cc[f] = float(np.corrcoef(x[ok], y[ok])[0, 1])
        summary.setdefault("pearson_r_val_corr", {})[key] = cc
        bb = {}
        for b in BODY_NAMES:
            for s, msk in (("dev", dev), ("val", val)):
                mm = msk & inl & (body == b)
                bb[f"{BODY_NAMES[b]}_{s}"] = dict(n=int(mm.sum()), mean_behind=float(reg["r_behind"][mm].mean()),
                                                 rms=float(np.sqrt(np.mean(reg["r_behind"][mm] ** 2))),
                                                 ray_offset_ls=float((reg["cos_cad"][mm] * reg["r_behind"][mm]).sum() / (reg["cos_cad"][mm] ** 2).sum()))
        summary.setdefault("per_body", {})[key] = bb
        print(f"{key} features done {time.time() - t0:.0f}s")

    summary["binned"] = tabs
    summary["cv_binned_1d_upper_bound_linearized"] = cvg

    # --- 그림: 특징별 편향/RMS 곡선, 화상 공간 지도 ---
    fig_bias_curves(tabs, OUT / "fig1_mean_signed_vs_features.png")
    fig_bias_curves(tabs, OUT / "fig2_rms_vs_features.png", "rms", "RMS p2pl of correspondences (mm)")
    fig_bias_curves(tabs, OUT / "fig3_ratio_vs_features.png", "ratio", "correspondence ratio (p2s<=0.3)")
    maps = []
    for key in ("N10", "R12"):
        R = regs[key]["R"]; inl = R["p2s"] <= TAU
        maps.append((f"{key} product (corr), mean residual per 8x8 px", image_map(row[idx_u], col[idx_u], regs[key]["r_behind"], inl & VALID[idx_u], img.shape), 0.15))
    maps.append(("JIG surface (T_jig), mean residual per 8x8 px", image_map(row[jig_idx], col[jig_idx], rb_j, inl_j, img.shape), 0.08))
    fig_image_maps(maps, OUT / "fig4_image_space_bias_maps.png")

    # --- 보정 모델 적합 (dev 만) 및 고정 평가 ---
    res = {"R12": {}, "N10": {}}
    jig_fits = {}
    deltas = {}
    for mname, (dz, data, deploy) in MODELS.items():
        if data == "jig":
            Phi_j, cn = design(dz, Fj, np.zeros(len(jig_idx), int))
            aj, hj = fit_jig(Phi_j, jig)
            jig_fits[mname] = dict(coef=dict(zip(cn, aj.tolist())), history=hj)
        for key in ("R12", "N10"):
            reg = regs[key]; F = Fs[key]; R = reg["R"]
            if data == "jig":
                # 지그에서 적합한 계수를 그대로 제품에 적용 (cos_cad 는 각 정합의 제품 CAD 법선)
                Phi, cn = design(dz, F, R["body"])
                a, hist = aj, jig_fits[mname]["history"]
            else:
                Phi, cn = design(dz, F, R["body"])
                fit_mask = VALID[idx_u] & (SPLIT[idx_u] == 0)
                a, hist = fit_product(Phi, idx_u, R["body"], reg, fit_mask)
            delta = Phi @ a
            deltas.setdefault(key, {})[mname] = delta
            Pc = apply_delta(delta, idx_u)
            m, _ = metrics(Pc, SETS, reg["bT"], reg["scenes"], BODY_NAMES)
            res[key][mname] = dict(design=dz, fit_data=data, deployability=deploy, n_params=int(Phi.shape[1]),
                                   coef=dict(zip(cn, [float(x) for x in a])), fit_history=hist,
                                   delta_stats_mm=dict(rms=float(np.sqrt(np.mean(delta ** 2))), p99_abs=float(np.percentile(np.abs(delta), 99))),
                                   metrics=brief(m),
                                   gain_val_rmse=dict(product=base[key]["product_val"]["rmse"] - m["product_val"]["rmse_p2pl"],
                                                      rim=base[key]["rim_val"]["rmse"] - m["rim_val"]["rmse_p2pl"],
                                                      product_unf=base[key]["product_val_unfiltered"]["rmse"] - m["product_val_unfiltered"]["rmse_p2pl"]),
                                   gain_val_ratio=dict(product=m["product_val"]["ratio"] - base[key]["product_val"]["ratio"],
                                                       rim=m["rim_val"]["ratio"] - base[key]["rim_val"]["ratio"]),
                                   gain_dev_rmse_product=base[key]["product_dev"]["rmse"] - m["product_dev"]["rmse_p2pl"])
            g = res[key][mname]
            print(f"{key} {mname:28s} k={g['n_params']:2d} dRMSE val prod {g['gain_val_rmse']['product']:+.4f} rim {g['gain_val_rmse']['rim']:+.4f} "
                  f"dRatio prod {g['gain_val_ratio']['product']:+.4f} | dev {g['gain_dev_rmse_product']:+.4f} | {time.time() - t0:.0f}s")
    summary["jig_fits"] = jig_fits

    # --- 무작위 대조 (permutation): M15 설계 행렬의 행을 dev 점 사이에서 섞어 적합 → 우연 이득 수준 ---
    null = {}
    for key in ("N10",):
        reg = regs[key]; F = Fs[key]; R = reg["R"]
        Phi, _ = design(MODELS["M15_all_pcd"][0], F, R["body"])
        outs = []
        for rep in range(3):
            perm = np.arange(len(idx_u))
            for b in BODY_NAMES:  # body 내에서만 섞음 (body offset 은 유지)
                ib = np.nonzero(R["body"] == b)[0]
                perm[ib] = RNG.permutation(ib)
            Phip = Phi[perm]
            a, _ = fit_product(Phip, idx_u, R["body"], reg, VALID[idx_u] & (SPLIT[idx_u] == 0))
            m, _ = metrics(apply_delta(Phip @ a, idx_u), SETS, reg["bT"], reg["scenes"], BODY_NAMES)
            outs.append(dict(gain_val_rmse_product=base[key]["product_val"]["rmse"] - m["product_val"]["rmse_p2pl"],
                             gain_val_rmse_rim=base[key]["rim_val"]["rmse"] - m["rim_val"]["rmse_p2pl"],
                             gain_dev_rmse_product=base[key]["product_dev"]["rmse"] - m["product_dev"]["rmse_p2pl"]))
        null[key] = outs
        print("null", key, outs)
    summary["null_permutation_M15"] = null
    summary["models"] = res
    fig_models(res, base, OUT / "fig5_model_gains_val.png")

    # --- 재정합 후 평가 (정합이 흡수한 성분 문제 해소: 지그 보정 이식의 공정한 검정) ---
    rr = {}
    for key in ("R12", "N10"):
        reg = regs[key]
        rr[key] = {}
        for mname in REREG:
            delta = np.zeros(len(idx_u)) if mname.startswith("CTRL") else deltas[key][mname]
            Pc = apply_delta(delta, idx_u)
            bT2, conv, moved = reregister(Pc, reg)
            m, _ = metrics(Pc, SETS, bT2, reg["scenes"], BODY_NAMES)
            rr[key][mname] = dict(converged=conv, pose_change_rms_mm=moved, metrics=brief(m))
            print(f"rereg {key} {mname:22s} conv={conv} val prod {m['product_val']['rmse_p2pl']:.4f}/{m['product_val']['ratio']:.4f} "
                  f"rim {m['rim_val']['rmse_p2pl']:.4f}/{m['rim_val']['ratio']:.4f} | {time.time() - t0:.0f}s")
        c0 = rr[key]["CTRL_no_correction"]["metrics"]
        for mname, v in rr[key].items():
            v["gain_vs_ctrl_val_rmse"] = dict(product=c0["product_val"]["rmse"] - v["metrics"]["product_val"]["rmse"],
                                              rim=c0["rim_val"]["rmse"] - v["metrics"]["rim_val"]["rmse"])
            v["gain_vs_ctrl_val_ratio"] = dict(product=v["metrics"]["product_val"]["ratio"] - c0["product_val"]["ratio"],
                                               rim=v["metrics"]["rim_val"]["ratio"] - c0["rim_val"]["ratio"])
    fig_rereg(rr, OUT / "fig6_rereg_gains_val.png")
    summary["rereg"] = dict(schedule=REREG_SCHED, note="body 별 강체 ICP(dev, tukey 0.3), 초기값=기존 변환, R12=원본 CAD / N10=보정 메쉬 고정",
                            results=rr)
    # --- 지그 편향장 vs N10 FFD 변형 (광선 방향) ---
    fp = {nm: deltas["N10"][nm] for nm in ("J03_jig_uv4", "J05_jig_radial")}
    summary["ffd_vs_jig_field"] = ffd_vs_field(regs["N10"], idx_u, fp)
    print("ffd_vs_field", json.dumps(summary["ffd_vs_jig_field"]["J03_jig_uv4"]["all"]), summary["ffd_vs_jig_field"]["ffd_ray_raw_rms"])
    th_j = np.degrees(np.arccos(np.clip(Fj["cos_cad"], 0, 1)))
    th_p = Fs["N10"]["theta_cad_deg"][VALID[idx_u]]
    summary["incidence_support"] = dict(jig_frac_theta_lt15=float(np.mean(th_j < 15)), product_frac_theta_gt15=float(np.mean(th_p > 15)),
                                        product_frac_theta_gt30=float(np.mean(th_p > 30)),
                                        note="지그는 입사각 0-15° 에 집중 → 지그로 적합한 cos 모델(J01/J02)은 제품 입사각 범위로 외삽되어 무효")

    # --- 결론용 요약 ---
    def best(key, region="product", deploy_prefix=None):
        cands = [(v["gain_val_rmse"][region], n) for n, v in res[key].items()
                 if deploy_prefix is None or v["deployability"].startswith(deploy_prefix)]
        return max(cands)

    summary["best"] = {key: dict(any_product=best(key), any_rim=best(key, "rim"), pcd_only_product=best(key, "product", "pcd_only"),
                                 pcd_only_rim=best(key, "rim", "pcd_only")) for key in res}
    summary["runtime_s"] = time.time() - t0
    save_json(summary, OUT / "summary.json")
    print("done", f"{time.time() - t0:.0f}s", summary["best"])


if __name__ == "__main__":
    main()
