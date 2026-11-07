"""F007 round4 (key=Y1): 센서 광선 방향 깊이 편향 보정(dev 적합) + 재정합(R12 설정 강체 → N10 비강체).

가설: Zivid 측정 오차는 광선(깊이) 방향 성분뿐이다(diag_bias P1). v3 N10 잔차에 남은 저자유도 체계적 깊이 편향
(입사각 cos 항, body 오프셋, 화상 위치 다항식, 깊이, 깊이 불연속/결측/CAD 특징 거리 항)을 dev 제품점에서만 적합해
모든 제품 라벨 점을 자기 광선 위에서 δ 만큼 옮기면(센서 모델 보정), 정합(강체/비강체)이 이 편향을 형상 변형으로
흡수할 필요가 줄어 val RMSE/비율이 개선된다.

방법
 1) features: PCD 화소 격자 복원(diag_bias), PCD 전용 특징 + v3 N10 기준 CAD 의존 특징(CAD 법선 입사각, 곡률,
    CAD 특징 거리 = diag_preprocess D4 정의를 최근접 CAD 법선으로 재현).
 2) cv: 1차(정합 고정, body 오프셋 포함) 적합은 dev 부격자 CV 에서 모두 악화 — 오프셋/cos/uv/z 항이 광선 방향 강체 운동과
    거의 공선이라 정합 성분을 흡수(δ RMS 0.1-0.2 mm). → 채택: 편향 계수 + body 별 선형화 강체 6 DOF 동시 적합(Tukey 0.3),
    body 오프셋 제외(강체 이동과 퇴화), 공유 센서 항만. 후보 설계 × ridge 를 dev 부격자 CV(대조군 = 강체만)로 선택.
 3) run: 선택 모델을 dev 전체에서 적합 → δ 를 모든 제품 라벨 점에 적용 → R12 설정 강체 재정합(초기값 v3 R12) →
    N10 설정 FFD3D 재적합 → record. 라운드 2 는 라운드 1 결과 정합에서 같은 설계로 계수를 누적 재적합(계수 수 불변).

규칙
 - 적합(편향 계수, 모델 선택 CV, 강체/비강체 재정합)은 dev(SPLIT==0) 제품 유효점만 사용. val 은 보고 전용.
 - 보정은 **센서 모델 보정(dev 적합)** 이다. 평가 점 집합(인덱스)은 고정이며 점을 제거하지 않는다. 원본 PCD/CAD 불변.
 - 기록: expt.record(P=보정된 guided 필터 점). extra 에 같은 변환으로 (a) 보정 전 guided 점, (b) 보정 전 원본 점,
   (c) 보정된 원본 점(같은 δ) 지표를 함께 저장. record() 자체의 metrics_rawpcd = 보정 전 원본 점.
 - 출력: results/f007_round4/Y1/ (summary.json, 그림), 실험 기록: rdir('experiments')/Y1_*.

사용 (src 에서): SG_SERIES=v3 SG_PCD_FILTER=guided1.0 SG_RIGID_INIT=R12_piecewise_tukey_multistart \
      ../.venv/bin/python round4_Y1.py [features|explore|cv|run]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("DIAG_SCRATCH", "/private/tmp/claude-501/-Users-woojaejoo-Documents-Hardness-smartglass/"
                                      "319b2bcf-9c07-4a17-8bc2-b11501f9096f/scratchpad")

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

import diag_bias as DB  # noqa: E402
from common import ROOT, SERIES, PCD_FILTER, load_pcd, save_json  # noqa: E402
from evaluate import TAU, metrics, residuals  # noqa: E402
from expt import BODY_NAMES, EXP_DIR, record  # noqa: E402
from icp import MeshTarget, icp, pose_diff  # noqa: E402
from nonrigid import fit_ffd3d, shape_metrics  # noqa: E402
from nonrigid_experiments import GEN_GAP, MAX_DISP, STRAIN_P99, bodies  # noqa: E402
from rigid_experiments import BSC, DEV, LAB, P, SCHED, SETS, SPLIT, VALID  # noqa: E402
from scene import transform  # noqa: E402
from segment import BODIES  # noqa: E402

assert SERIES == "v3" and PCD_FILTER == "guided1.0", "SG_SERIES=v3 SG_PCD_FILTER=guided1.0 로 실행"
OUT = ROOT / "results/f007_round4/Y1"
OUT.mkdir(parents=True, exist_ok=True)
SCR = Path(os.environ["DIAG_SCRATCH"]) / "Y1_cache"
SCR.mkdir(parents=True, exist_ok=True)
N10 = "N10_ffd3d_h5_b1_m100_mu0.05"
R12 = "R12_piecewise_tukey_multistart"
N10_PARAMS = dict(h=5, lam_b=1.0, lam_m=100.0, lam_0=1e-6, sched=[(0.75, 15), (0.5, 45)], kernel="tukey", kparam=0.3, mu_p2p=0.05)
IDX_U = np.nonzero(LAB >= 1)[0]          # 모든 제품 라벨 점 (filtered/unfiltered 평가 집합의 합집합)
FEAT_ANG = 10.0                          # CAD 특징: 인접 화소 CAD 법선각 > 10° (diag_preprocess D4 정의)
FEAT_JUMP = 0.5                          # 또는 깊이 점프 > 0.5 mm, 라벨 경계, 결측 화소
KEYS = DB.KEYS


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- 정합 상태
def load_state(exp):
    """exp 의 body 변환과 (N10 계열이면) 보정 메쉬 장면."""
    Tz = np.load(EXP_DIR / exp / "transforms.npz")
    bT = {b: Tz[f"T_WC_body{b}"] for b in BODY_NAMES}
    f = EXP_DIR / exp / "deformed_vertices.npz"
    if f.exists():
        B = bodies()
        D = np.load(f)
        for b, db in B.items():
            db.V = np.vstack([D[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        return bT, {b: db.scene() for b, db in B.items()}
    return bT, BSC


# ----------------------------------------------------------------------------- 특징
def cad_feature_distance(row, col, shape, R, pitch):
    """화상 격자에서 CAD 특징 거리 (diag_preprocess D4 정의를 최근접 CAD 법선으로 재현).
    특징 화소 = 인접 화소와 CAD 법선각 > 10° | 깊이 점프 > 0.5 mm | body 라벨 경계 | 결측/비제품 화소.
    반환: d_feat (mm), 최근접 특징 화소의 곡률 부호를 쓰기 위한 인덱스 (row, col)."""
    H, W = shape
    lab = np.full(shape, -9, int)
    N = np.full(shape + (3,), np.nan)
    Rho = np.full(shape, np.nan)
    rr, cc = row[IDX_U], col[IDX_U]
    lab[rr, cc] = LAB[IDX_U]
    N[rr, cc] = R["n"]
    Rho[rr, cc] = np.linalg.norm(P[IDX_U], axis=1)
    good = lab >= 1
    E = np.zeros(shape, bool)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ln = np.full(shape, -9, int); Nn = np.full(shape + (3,), np.nan); Rn = np.full(shape, np.nan)
        sr = slice(max(dr, 0), H + min(dr, 0)); tr = slice(max(-dr, 0), H + min(-dr, 0))
        sc = slice(max(dc, 0), W + min(dc, 0)); tc = slice(max(-dc, 0), W + min(-dc, 0))
        ln[tr, tc] = lab[sr, sc]; Nn[tr, tc] = N[sr, sc]; Rn[tr, tc] = Rho[sr, sc]
        dot = np.abs(np.einsum("ijk,ijk->ij", np.nan_to_num(N), np.nan_to_num(Nn)))  # 법선 방향 부호 무시
        ang = np.degrees(np.arccos(np.clip(dot, -1, 1)))
        E |= good & ((ln != lab) | (ang > FEAT_ANG) | ~np.isfinite(Rn) | (np.abs(np.nan_to_num(Rn - Rho)) > FEAT_JUMP))
    d, ind = ndimage.distance_transform_edt(~E, return_indices=True)
    fp = pitch * P[IDX_U, 2]
    return d[rr, cc] * fp, ind[0][rr, cc], ind[1][rr, cc], E


def features():
    """PCD 전용 특징(diag_bias) + N10 기준 CAD 의존 특징 (cos_cad, 곡률, CAD 특징 거리). 캐시."""
    cf = SCR / "features.npz"
    if cf.exists():
        z = np.load(cf, allow_pickle=True)
        return {k: z[k] for k in z.files}
    t0 = time.time()
    img, row, col, pitch, ginfo = DB.pixel_grid()
    log("grid", ginfo["shape"], ginfo["fill_fraction"])
    feat, fstats = DB.image_features(img, row, col, pitch)
    log("image features", fstats, f"{time.time() - t0:.0f}s")
    cos_u, dens_u, dr_u = DB.pcd_normal_density(IDX_U, feat)
    log("normals/density", f"{time.time() - t0:.0f}s")
    bT, scenes = load_state(N10)
    R = residuals(P, SETS, bT, scenes, "unfiltered")
    assert np.array_equal(R["idx"], IDX_U)
    dW = DB.ray_dirs_W(IDX_U, R["body"], bT)
    g = (dW * R["n"]).sum(1)
    sg = np.where(g >= 0, 1.0, -1.0)
    Hc, kc = DB.cad_curvature(R["q"], -R["n"] * sg[:, None], R["body"])
    dfe, fr, fc, E = cad_feature_distance(row, col, img.shape, R, pitch)
    # 최근접 특징 화소의 곡률 (convex>0 / concave<0): 특징 화소가 제품점이면 그 점의 H, 아니면 NaN
    Himg = np.full(img.shape, np.nan)
    Himg[row[IDX_U], col[IDX_U]] = Hc
    H_near = Himg[fr, fc]
    out = {k: feat[k][IDX_U] for k in feat}
    out.update(cos_pcd=cos_u, dens=dens_u, dens_ratio=dr_u, cos_cad=np.abs(g), curv_H=Hc, curv_kmax=kc, d_feat_mm=dfe,
               H_feat=H_near, body=R["body"], r_behind_N10=R["p2pl"] * sg, p2s_N10=R["p2s"], row=row[IDX_U].astype(float),
               col=col[IDX_U].astype(float), X_N10=R["X"], pitch=np.array(pitch), feat_frac=np.array(E[row[IDX_U], col[IDX_U]].mean()))
    np.savez(cf, **out)
    log("features cached", f"{time.time() - t0:.0f}s")
    return out


# ----------------------------------------------------------------------------- 설계 행렬
def design(name, F):
    """diag_bias.design 확장. 추가 항:
      cadfeat: CAD 특징 근접 지수항 exp(-d/λ) (λ=0.3, 1.0 mm) × {최근접 특징 볼록(H>0.05), 오목(H<-0.05)} — 4 계수
               (카메라 ~1 mm 평활에 의한 모서리 깊이 편향: 볼록은 뒤, 오목은 앞으로 당겨지는 부호 있는 편향 모델)
    + = 카메라에서 멀어지는 방향(광선 뒤) 보정량 δ."""
    parts = name.split("+")
    std = [p for p in parts if p != "cadfeat"]
    Phi, names = DB.design("+".join(std), F, F["body"]) if std else (np.zeros((len(F["body"]), 0)), [])
    cols, nm = [Phi], list(names)
    if "cadfeat" in parts:
        Hn = np.nan_to_num(F["H_feat"], nan=0.0)
        for lam in (0.3, 1.0):
            e = np.exp(-F["d_feat_mm"] / lam)
            cols.append((e * (Hn > 0.05))[:, None]); nm.append(f"cadfeat_convex_l{lam}")
            cols.append((e * (Hn < -0.05))[:, None]); nm.append(f"cadfeat_concave_l{lam}")
    return np.concatenate(cols, 1), nm


CANDIDATES_FIXED_REG = {
    # 1차 시도 (정합 고정 적합, body 오프셋 포함) — dev 부격자 CV 에서 모두 악화 (cv_model_selection_fixedreg.json):
    # body 오프셋/cos/uv/z 항이 광선 방향 강체 운동(시선 방향 이동·기울기)과 거의 공선이라 정합 성분을 흡수, δ RMS 0.1-0.2 mm 로 비물리적.
    "A_pcd30": "body+cos2pcd+uv4+z2+edge+dens",                 # diag_bias M18 (PCD 전용, 30)
    "B_cad30": "body+cos2cad+uv4+z2+edge+dens",
    "C_cad29_feat": "body+cos2cad+uv3+z2+edge+dens+cadfeat",
    "D_cad24_feat_curv": "body+cos2cad+uv2+edge+curv+cadfeat",
    "E_theta25": "body+thetahat+uv2+edge",
    "F_pcd13": "body+cos2pcd+edge",
}
CANDIDATES = {
    # 2차 (채택 구조): body 별 선형화 강체 6 자유도와 **동시** 적합 → 편향 계수는 강체 정합이 흡수할 수 없는 성분만 표현.
    # body 오프셋/상수는 강체 이동과 퇴화하므로 제외. 모든 항은 body 간 공유(센서 모델). 계수 수 ≤ 30 (강체 자유도는 정합 변수).
    "S1_pcd25": "cos2pcd+uv4+z2+edge+dens",                     # 2+14+2+6+1 = 25 (PCD 전용)
    "S2_cad29": "cos2cad+uv4+z2+edge+dens+cadfeat",             # 2+14+2+6+1+4 = 29
    "S3_cad19": "cos2cad+uv2+edge+curv+cadfeat",                # 2+5+6+2+4 = 19
    "S4_theta19": "thetahat+edge+cadfeat",                      # 9+6+4 = 19
    "S5_cad14": "cos2cad+edge+curv+cadfeat",                    # 2+6+2+4 = 14
    "S6_pcd8": "cos2pcd+edge",                                  # 2+6 = 8
    "S7_edge10": "edge+cadfeat",                                # 6+4 = 10
}
RIDGES = (1e-4, 1e-2, 1e-1)


# ----------------------------------------------------------------------------- 탐색
def explore():
    F = features()
    inl = F["p2s_N10"] <= TAU
    val = VALID[IDX_U] & (SPLIT[IDX_U] == 1)
    dev = VALID[IDX_U] & (SPLIT[IDX_U] == 0)
    rb = F["r_behind_N10"]
    res = {}
    bins = np.array([0, 0.2, 0.4, 0.6, 1, 1.5, 2, 3, 5, np.inf])
    Hn = np.nan_to_num(F["H_feat"], nan=0.0)
    for cls, cm in (("convex", Hn > 0.05), ("concave", Hn < -0.05), ("flat/other", np.abs(Hn) <= 0.05)):
        rows = []
        for i in range(len(bins) - 1):
            for sn, sm in (("dev", dev), ("val", val)):
                m = sm & cm & (F["d_feat_mm"] >= bins[i]) & (F["d_feat_mm"] < bins[i + 1])
                mi = m & inl
                if mi.sum() < 30:
                    continue
                rows.append(dict(split=sn, lo=float(bins[i]), hi=float(bins[i + 1]), n=int(m.sum()), ratio=float(mi.sum() / m.sum()),
                                 mean_behind=float(rb[mi].mean()), rms=float(np.sqrt(np.mean(rb[mi] ** 2)))))
        res[cls] = rows
    for cls, rows in res.items():
        print(cls)
        for r in rows:
            print(f"  {r['split']} {r['lo']:.1f}-{r['hi']:.1f} n={r['n']:6d} ratio={r['ratio']:.3f} mean={r['mean_behind']:+.4f} rms={r['rms']:.4f}")
    print("feature pixel frac", float(F["feat_frac"]))
    return res


# ----------------------------------------------------------------------------- 편향 적합 (정합 고정)
def apply_delta(Pbase, delta_u):
    Pc = Pbase.copy()
    d = Pbase[IDX_U] / np.linalg.norm(Pbase[IDX_U], axis=1, keepdims=True)
    Pc[IDX_U] = Pbase[IDX_U] + delta_u[:, None] * d
    return Pc


def fit_bias(Phi, bT, scenes, fit_mask_u, a0=None, n_outer=DB.N_OUTER, Pbase=None):
    """정합 고정, fit_mask_u(dev 제품 유효점) 에서 외부 반복으로 a 추정 (대응 재계산). diag_bias.fit_product 와 동일 해법."""
    Pbase = P if Pbase is None else Pbase
    a = np.zeros(Phi.shape[1]) if a0 is None else a0.copy()
    sel = np.nonzero(fit_mask_u)[0]
    hist = []
    for it in range(n_outer):
        Pc = apply_delta(Pbase, Phi @ a)
        R = residuals(Pc, SETS, bT, scenes, "unfiltered")
        dW = DB.ray_dirs_W(IDX_U[sel], R["body"][sel], bT)
        g = (dW * R["n"][sel]).sum(1)
        inl = R["p2s"][sel] <= TAU
        r = R["p2pl"][sel][inl]
        hist.append(dict(it=it, n_corr=int(inl.sum()), rmse=float(np.sqrt(np.mean(r ** 2)))))
        a = a + DB.solve_ls(Phi[sel][inl], g[inl], r)
    return a, hist


def _se3(xi):
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(xi[:3]).as_matrix()
    T[:3, 3] = xi[3:]
    return T


def fit_joint(Phi, bT, scenes, fit_mask_u, ridge=1e-2, a0=None, n_outer=4, Pbase=None, kernel="tukey", kparam=0.3):
    """편향 계수 a 와 body 별 선형화 강체 갱신 ξ_b 를 dev 제품점(fit_mask_u)에서 동시 추정 (가우스-뉴턴, 대응 재계산).
    잔차 모델: r_i + g_i Φ_i a + [(x_i × n_i), n_i]·ξ_b = 0 (W 좌표, g = 광선·법선). Tukey(0.3) IRLS 가중 (R12 와 동일 커널).
    정규화: 편향 열(열 RMS 정규화 후) 에만 ridge·n·|a|², 강체는 1e-9. 반환: a, 갱신된 bT, history."""
    Pbase = P if Pbase is None else Pbase
    a = np.zeros(Phi.shape[1]) if a0 is None else a0.copy()
    bT = {b: T.copy() for b, T in bT.items()}
    sel = np.nonzero(fit_mask_u)[0]
    bl = sorted(bT)
    hist = []
    for it in range(n_outer):
        Pc = apply_delta(Pbase, Phi @ a)
        R = residuals(Pc, SETS, bT, scenes, "unfiltered")
        Rs = {k: R[k][sel] for k in ("p2pl", "p2s", "X", "n", "body")}
        dW = DB.ray_dirs_W(IDX_U[sel], Rs["body"], bT)
        g = (dW * Rs["n"]).sum(1)
        inl = Rs["p2s"] <= TAU
        r = Rs["p2pl"][inl]
        from icp import kernel_weights
        w = np.sqrt(kernel_weights(r, kernel, kparam))
        A = Phi[sel][inl] * g[inl, None]
        sc = np.sqrt((A ** 2).mean(0)) + 1e-12
        An = A / sc
        X, n, bd = Rs["X"][inl], Rs["n"][inl], Rs["body"][inl]
        J = np.zeros((len(r), 6 * len(bl)))
        for k, b in enumerate(bl):
            m = bd == b
            c = X[m].mean(0)
            J[m, 6 * k:6 * k + 3] = np.cross(X[m] - c, n[m]); J[m, 6 * k + 3:6 * k + 6] = n[m]
        M = np.c_[An, J] * w[:, None]
        reg = np.r_[np.full(An.shape[1], ridge * len(r)), np.full(J.shape[1], 1e-9 * len(r))]
        sol = np.linalg.solve(M.T @ M + np.diag(reg), -(M.T @ (r * w)))
        a = a + sol[:An.shape[1]] / sc
        for k, b in enumerate(bl):
            xi = sol[An.shape[1] + 6 * k: An.shape[1] + 6 * k + 6]
            m = bd == b
            c = X[m].mean(0)
            D = _se3(xi)
            D[:3, 3] = D[:3, 3] + c - D[:3, :3] @ c  # 중심 c 기준 회전
            bT[b] = D @ bT[b]
        hist.append(dict(it=it, n_corr=int(inl.sum()), rmse=float(np.sqrt(np.mean(r ** 2))),
                         step_rigid=float(np.abs(sol[An.shape[1]:]).max())))
    return a, bT, hist


def dev_folds(F=None):
    """dev 내부 CV 분할: dev/val 체커보드와 같은 구조를 dev 안에서 재현한다 (val 미사용).
    segment.py 의 body 국소 좌표 10 mm 셀 (i, j), dev 는 (i+j) 짝수. dev 셀을 두 부격자로 나누는 2-fold 분할 두 종류:
      P1: i mod 2,   P2: floor(i/2)+floor(j/2) mod 2  → 4 개 (train, test) 쌍. 각 test 셀은 대각 이웃이 train 셀."""
    from segment import SPLIT_BLOCK
    Praw = load_pcd()
    i = np.zeros(len(IDX_U), int); j = np.zeros(len(IDX_U), int)
    lab = LAB[IDX_U]
    for b in BODIES:
        m = lab == b
        Xb = transform(SETS[f"T_body{b}"], Praw[IDX_U[m]])
        i[m] = np.floor(Xb[:, 0] / SPLIT_BLOCK).astype(int); j[m] = np.floor(Xb[:, 2] / SPLIT_BLOCK).astype(int)
    assert np.array_equal((i + j) % 2, SPLIT[IDX_U]), "셀 재현 불일치"
    return [np.mod(i, 2), np.mod(np.floor_divide(i, 2) + np.floor_divide(j, 2), 2)]


def cv():
    """후보 모델을 dev 내부 부격자 CV (정합 = N10 고정, 외부 반복 적합) 로 비교. val 미사용."""
    F = features()
    bT, scenes = load_state(N10)
    dev = VALID[IDX_U] & (SPLIT[IDX_U] == 0)
    folds = dev_folds()
    R0 = residuals(P, SETS, bT, scenes, "unfiltered")
    out = {}
    t0 = time.time()

    def obj(Rx, m):  # 고정 정의와 같은 절단 손실 mean(min(p2pl², τ²)) (비율·RMSE 동시 반영), 대응 RMSE, 비율
        e2 = np.where(Rx["p2s"][m] <= TAU, Rx["p2pl"][m] ** 2, TAU ** 2)
        inl = Rx["p2s"][m] <= TAU
        return float(e2.mean()), float(np.sqrt(np.mean(Rx["p2pl"][m][inl] ** 2))), float(inl.mean())

    for cname, dz in CANDIDATES_FIXED_REG.items():
        Phi, cn = design(dz, F)
        per = []
        for pi, fold in enumerate(folds):
            for k in (0, 1):
                trm = dev & (fold != k); tem = dev & (fold == k)
                a, _ = fit_bias(Phi, bT, scenes, trm, n_outer=2)
                R = residuals(apply_delta(P, Phi @ a), SETS, bT, scenes, "unfiltered")
                o1, r1, q1 = obj(R, tem); o0, r0, q0 = obj(R0, tem)
                per.append(dict(partition=pi, fold=k, obj_before=o0, obj_after=o1, rmse_before=r0, rmse_after=r1,
                                ratio_before=q0, ratio_after=q1))
        ob = np.mean([p["obj_before"] for p in per]); oa = np.mean([p["obj_after"] for p in per])
        rb_ = np.mean([p["rmse_before"] for p in per]); ra = np.mean([p["rmse_after"] for p in per])
        qb = np.mean([p["ratio_before"] for p in per]); qa = np.mean([p["ratio_after"] for p in per])
        out[cname] = dict(design=dz, n_params=int(Phi.shape[1]), cv_obj_before=ob, cv_obj_after=oa, cv_obj_gain=ob - oa,
                          cv_rmse_before=rb_, cv_rmse_after=ra, cv_ratio_before=qb, cv_ratio_after=qa, folds=per)
        log(f"CV {cname:20s} k={Phi.shape[1]:2d} obj {ob:.5f}->{oa:.5f} rmse {rb_:.4f}->{ra:.4f} ratio {qb:.4f}->{qa:.4f} "
            f"| {time.time() - t0:.0f}s")
    best = max(out, key=lambda c: out[c]["cv_obj_gain"])
    res = dict(rule="dev 내부 부격자 2-fold CV x 2 분할 (body 국소 10mm 셀, dev/val 체커보드 구조 재현), 정합 N10 고정, 선택 기준 = held-out 절단 손실 감소. val 미사용",
               candidates=out, selected=best)
    save_json(res, OUT / "cv_model_selection_fixedreg.json")
    log("selected", best)
    return res


def cv_joint():
    """편향+강체 동시 적합 후보 (설계 × ridge) 를 dev 부격자 CV 로 비교 (정합 기준 = v3 N10, val 미사용).
    대조군 = 같은 train 에서 강체만 동시 적합 (편향 0). 선택 = held-out 절단 손실 mean(min(p2pl², τ²)) 의 대조군 대비 감소 최대."""
    F = features()
    bT0, scenes = load_state(N10)
    dev = VALID[IDX_U] & (SPLIT[IDX_U] == 0)
    folds = dev_folds()
    t0 = time.time()

    def obj(Rx, m):
        inl = Rx["p2s"][m] <= TAU
        return (float(np.mean(np.where(inl, Rx["p2pl"][m] ** 2, TAU ** 2))), float(np.sqrt(np.mean(Rx["p2pl"][m][inl] ** 2))),
                float(inl.mean()))

    pairs = [(pi, k, dev & (f != k), dev & (f == k)) for pi, f in enumerate(folds) for k in (0, 1)]
    ctrl = []
    for pi, k, trm, tem in pairs:
        _, bT, _ = fit_joint(np.zeros((len(IDX_U), 0)), bT0, scenes, trm)
        ctrl.append(obj(residuals(P, SETS, bT, scenes, "unfiltered"), tem))
    out = dict(control_rigid_only=dict(obj=float(np.mean([c[0] for c in ctrl])), rmse=float(np.mean([c[1] for c in ctrl])),
                                       ratio=float(np.mean([c[2] for c in ctrl]))))
    log("CV control (rigid only)", out["control_rigid_only"])
    for cname, dz in CANDIDATES.items():
        Phi, cn = design(dz, F)
        for rg in RIDGES:
            per = []
            for (pi, k, trm, tem), c0 in zip(pairs, ctrl):
                a, bT, _ = fit_joint(Phi, bT0, scenes, trm, ridge=rg)
                d = Phi @ a
                o = obj(residuals(apply_delta(P, d), SETS, bT, scenes, "unfiltered"), tem)
                per.append(dict(partition=pi, fold=k, obj_ctrl=c0[0], obj=o[0], rmse_ctrl=c0[1], rmse=o[1], ratio_ctrl=c0[2], ratio=o[2],
                                delta_rms=float(np.sqrt(np.mean(d ** 2)))))
            key = f"{cname}|ridge={rg:g}"
            gain = float(np.mean([p["obj_ctrl"] - p["obj"] for p in per]))
            out[key] = dict(candidate=cname, design=dz, ridge=rg, n_params=int(Phi.shape[1]), cv_obj_gain=gain,
                            cv_obj_gain_min_fold=float(min(p["obj_ctrl"] - p["obj"] for p in per)),
                            cv_rmse_gain=float(np.mean([p["rmse_ctrl"] - p["rmse"] for p in per])),
                            cv_ratio_gain=float(np.mean([p["ratio"] - p["ratio_ctrl"] for p in per])),
                            delta_rms=float(np.mean([p["delta_rms"] for p in per])), folds=per)
            log(f"CVj {key:28s} k={Phi.shape[1]:2d} obj_gain {gain:+.6f} (min {out[key]['cv_obj_gain_min_fold']:+.6f}) "
                f"rmse_gain {out[key]['cv_rmse_gain']:+.4f} ratio_gain {out[key]['cv_ratio_gain']:+.4f} drms {out[key]['delta_rms']:.4f} "
                f"| {time.time() - t0:.0f}s")
    keys = [k for k in out if k != "control_rigid_only"]
    best = max(keys, key=lambda k: out[k]["cv_obj_gain"])
    res = dict(rule="dev 부격자 2-fold x 2 분할 CV (body 국소 10mm 셀; dev/val 체커보드 구조 재현). 편향 + body 별 강체 동시 적합(Tukey 0.3), "
                    "정합 기준 v3 N10. held-out 절단 손실의 강체-only 대조군 대비 감소로 선택. val 미사용.",
               results=out, selected=best, selected_candidate=out[best]["candidate"], selected_ridge=out[best]["ridge"])
    save_json(res, OUT / "cv_model_selection.json")
    log("selected", best)
    return res


# ----------------------------------------------------------------------------- 재정합
def rigid_rereg(Pc, T0):
    """R12 설정(body 별 p2pl Tukey 0.3, SCHED) 강체 ICP, dev 제품점만, 초기값 = v3 R12 변환, 원본 CAD."""
    t0 = time.time()
    body_T, infos, conv = {}, {}, True
    for b, (nm, _) in BODIES.items():
        idx = DEV[LAB[DEV] == b]
        Tb, info = icp(Pc[idx], MeshTarget(BSC[b]), T0[b], mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED)
        body_T[b] = Tb
        conv &= bool(info["converged"])
        rot, tr = pose_diff(T0[b], Tb)
        infos[nm] = dict(converged=info["converged"], iterations=info["iterations"], final=info["final"], n_src=int(len(idx)),
                         delta_vs_R12_rot_deg=rot,
                         delta_vs_R12_disp_rms_mm=float(np.sqrt(np.mean(np.sum((transform(Tb, Pc[idx]) - transform(T0[b], Pc[idx])) ** 2, 1)))),
                         dev_obj=DB_dev_obj(Tb, b, idx, Pc))
    return body_T, dict(converged=bool(conv), time_s=time.time() - t0, per_body=infos)


def DB_dev_obj(T, b, idx, Pc, tau=0.3):
    X = transform(T, Pc[idx])
    r = BSC[b].closest(X)
    return float(np.mean(np.where(r["dist"] <= tau, r["p2pl"] ** 2, tau ** 2)))


def nonrigid_refit(Pc, body_T):
    """N10 설정 그대로 (FFD3D h=5, lam_b=1, lam_m=100, mu_p2p=0.05, tukey 0.3, sched (0.75,15),(0.5,45)), dev 점만."""
    B = bodies()
    infos, shapes, conv, t_fit = {}, {}, True, 0.0
    for b, db in B.items():
        idx = DEV[LAB[DEV] == b]
        X = transform(body_T[b], Pc[idx])
        _, info = fit_ffd3d(db, X, N10_PARAMS["h"], N10_PARAMS["lam_b"], N10_PARAMS["lam_m"], N10_PARAMS["lam_0"],
                            d_schedule=N10_PARAMS["sched"], kernel=N10_PARAMS["kernel"], kparam=N10_PARAMS["kparam"],
                            mu_p2p=N10_PARAMS["mu_p2p"])
        conv &= bool(info["converged"])
        t_fit += info["time_s"]
        infos[BODY_NAMES[b]] = {k: v for k, v in info.items() if k != "history"}
        shapes[BODY_NAMES[b]] = shape_metrics(db)
        log(f"  FFD {BODY_NAMES[b]} conv={info['converged']} it={info['iterations']} rmse={info['final']['rmse']:.4f}")
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(Pc, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    fit = dict(converged=bool(conv), time_s=t_fit, per_body=infos)
    extra = dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim,
                 shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP))
    return B, scenes, fit, shape_ok, extra


def brief(m):
    return {k: dict(rmse=m[k].get("rmse_p2pl"), ratio=m[k]["ratio"], n_corr=m[k]["n_corr"]) for k in KEYS + ("rim_dev",)}


def side_metrics(body_T, scenes, delta, Praw):
    """같은 변환·메쉬로 보정 전 guided / 보정 전 원본 / 보정된 원본(같은 δ) 지표."""
    out = {}
    for nm, Px in (("guided_uncorrected", P), ("raw_uncorrected", Praw), ("raw_corrected_same_delta", apply_delta(Praw, delta))):
        m, _ = metrics(Px, SETS, body_T, scenes, BODY_NAMES)
        out[nm] = brief(m)
    return out


def corr_info(cname, dz, cn, a, delta, hist, fit_on):
    return dict(type="sensor-model correction (along-ray depth bias), fitted on DEV product valid points only",
                candidate=cname, design=dz, n_coef=int(len(a)), coef=dict(zip(cn, [float(x) for x in a])), fit_on=fit_on,
                fit_history=hist, delta_rms_mm=float(np.sqrt(np.mean(delta ** 2))),
                delta_p99_abs_mm=float(np.percentile(np.abs(delta), 99)), delta_max_abs_mm=float(np.abs(delta).max()),
                applied_to="all product-labelled points (label>=1: dev+val, valid+invalid), moved along own camera ray; jig points unchanged",
                note="평가 점 인덱스 고정, 점 제거 없음. 원본 PCD/CAD 불변. 보정은 dev 에서 적합한 센서 모델이다.")


def run(cname=None, rounds=2):
    F = features()
    Praw = load_pcd()
    sel = json.loads((OUT / "cv_model_selection.json").read_text())
    cname = cname or sel["selected_candidate"]
    ridge = sel["selected_ridge"] if cname == sel["selected_candidate"] else 1e-2
    dz = CANDIDATES[cname]
    Phi, cn = design(dz, F)
    devm = VALID[IDX_U] & (SPLIT[IDX_U] == 0)
    T_R12, _ = load_state(R12)
    bT_fit, sc_fit = load_state(N10)
    fit_from = N10
    a = np.zeros(Phi.shape[1])
    summary = dict(key="Y1", candidate=cname, design=dz, n_coef=int(Phi.shape[1]), rounds=[],
                   baseline=dict(N10=brief(metrics(P, SETS, bT_fit, sc_fit, BODY_NAMES)[0])))
    log("baseline N10", summary["baseline"]["N10"]["product_val"], summary["baseline"]["N10"]["rim_val"])
    for rd in range(1, rounds + 1):
        t0 = time.time()
        # 1) 편향 적합: 현재 정합(라운드1 = v3 N10, 라운드2 = 라운드1 결과) 고정, dev 제품점, 기존 계수에 누적 (같은 설계 → 계수 수 불변)
        a, bT_joint, hist = fit_joint(Phi, bT_fit, sc_fit, devm, ridge=ridge, a0=a)
        delta = Phi @ a
        Pc = apply_delta(P, delta)
        mfix, _ = metrics(Pc, SETS, bT_joint, sc_fit, BODY_NAMES)  # 편향+강체 동시 적합 상태 (메쉬 고정), 참고용
        log(f"round{rd} bias fit on {fit_from}: delta rms {np.sqrt(np.mean(delta ** 2)):.4f} | fixed-reg val prod "
            f"{mfix['product_val']['rmse_p2pl']:.4f}/{mfix['product_val']['ratio']:.4f} rim {mfix['rim_val']['rmse_p2pl']:.4f}/{mfix['rim_val']['ratio']:.4f}")
        ci = corr_info(cname, dz, cn, a, delta, hist, fit_from)
        ci.update(ridge=ridge, joint_fit="편향 계수 + body 별 선형화 강체 6 DOF 동시 적합 (Tukey 0.3, dev 제품점). 강체 부분은 버리고 아래 재정합에서 다시 추정",
                  model_selection="results/f007_round4/Y1/cv_model_selection.json (dev 부격자 CV, val 미사용)")
        np.savez_compressed(OUT / f"correction_round{rd}.npz", idx=IDX_U, delta=delta, coef=a, names=np.array(cn))
        # 2) 강체 재정합 (R12 설정, 초기값 v3 R12)
        bT_r, fit_r = rigid_rereg(Pc, T_R12)
        sm_r = side_metrics(bT_r, BSC, delta, Praw)
        eid_r = f"Y1_R12c_r{rd}_{cname}"
        rec_r, _ = record(eid_r, "F007/F004", f"Y1 sensor along-ray bias correction ({cname}, {Phi.shape[1]} coef, dev fit) + "
                          f"per-body rigid re-registration (R12 settings, init v3 R12)",
                          dict(correction=dict(candidate=cname, design=dz, n_coef=int(Phi.shape[1]), ridge=ridge, fit_on=fit_from, round=rd),
                               rigid=dict(model="5 rigid bodies p2pl", kernel="tukey", kparam=0.3, schedule=SCHED, init=R12,
                                          target="original CAD"), fit_data="dev split only"),
                          Pc, SETS, bT_r, BSC, fit_r,
                          hypothesis="dev 에서 적합한 광선 방향 깊이 편향 보정 후 강체 재정합이 R12 대비 개선",
                          notes="P = 센서 모델 보정(dev 적합) 적용 guided 점. extra.metrics_same_transform 에 보정 전 guided/원본 및 보정 원본 지표.",
                          shape_ok=True, extra=dict(correction=ci, metrics_same_transform=sm_r,
                                                    joint_fit_metrics_mesh_fixed=brief(mfix)))
        # 3) 비강체 재적합 (N10 설정)
        B, scenes, fit_n, shape_ok, extra_n = nonrigid_refit(Pc, bT_r)
        sm_n = side_metrics(bT_r, scenes, delta, Praw)
        eid_n = f"Y1_N10c_r{rd}_{cname}"
        extra_n.update(correction=ci, metrics_same_transform=sm_n, rigid_init_exp=eid_r,
                       validity=("valid" if (shape_ok and fit_n["converged"]) else "INVALID (shape consistency 또는 수렴 실패)"))
        rec_n, _ = record(eid_n, "F007/F008", f"Y1 sensor along-ray bias correction ({cname}, {Phi.shape[1]} coef, dev fit) + "
                          f"Rigid({eid_r}) + per-body FFD3D h=5 lam_b=1 lam_m=100 mu=0.05 (N10 settings)",
                          dict(correction=dict(candidate=cname, design=dz, n_coef=int(Phi.shape[1]), ridge=ridge, fit_on=fit_from, round=rd),
                               model="FFD3D cubic B-spline, 3D strain sym(grad u) + curvature reg", **{k: v for k, v in N10_PARAMS.items()},
                               rigid_init=eid_r, fit_data="dev split only"),
                          Pc, SETS, bT_r, scenes, fit_n,
                          hypothesis="센서 깊이 편향을 보정하면 FFD 가 편향을 형상으로 흡수할 필요가 줄어 N10 대비 val 개선",
                          notes=("P = 센서 모델 보정(dev 적합) 적용 guided 점. " +
                                 ("" if (shape_ok and fit_n["converged"]) else "INVALID: shape consistency/수렴 실패. ")),
                          shape_ok=shape_ok, extra=extra_n, deformed={b: db.deformed_parts() for b, db in B.items()})
        summary["rounds"].append(dict(round=rd, bias_fit_on=fit_from, correction=ci, fixed_reg_metrics=brief(mfix),
                                      rigid=dict(exp_id=eid_r, converged=fit_r["converged"], metrics=brief(rec_r["metrics"]),
                                                 metrics_same_transform=sm_r, per_body=fit_r["per_body"]),
                                      nonrigid=dict(exp_id=eid_n, converged=fit_n["converged"], shape_ok=shape_ok,
                                                    gap=(extra_n["generalization_gap_product"], extra_n["generalization_gap_rim"]),
                                                    shape={k: {kk: v[kk] for kk in ("max_disp_mm", "strain_p99", "flipped_triangles")}
                                                           for k, v in extra_n["shape"].items()},
                                                    metrics=brief(rec_n["metrics"]), metrics_same_transform=sm_n),
                                      time_s=time.time() - t0))
        save_json(summary, OUT / "summary.json")
        bT_fit, sc_fit, fit_from = bT_r, scenes, eid_n
    return summary


def complete(rd=1, cname="S5_cad14", extra_stage=(0.5, 60)):
    """라운드 rd 비강체 결과에서 미수렴 body 만 N10 스케줄 + 추가 단계 extra_stage 로 다시 적합 (수렴 완료 규칙, dev 만).
    수렴한 body 는 Y1_N10c_r{rd} 의 변형 메쉬를 그대로 사용 (같은 설정·같은 결정론적 해). 별도 exp id 로 기록."""
    Praw = load_pcd()
    z = np.load(OUT / f"correction_round{rd}.npz")
    assert np.array_equal(z["idx"], IDX_U)
    delta = z["delta"]
    Pc = apply_delta(P, delta)
    src_n = f"Y1_N10c_r{rd}_{cname}"; src_r = f"Y1_R12c_r{rd}_{cname}"
    rec0 = json.loads((EXP_DIR / src_n / "record.json").read_text())
    Tz = np.load(EXP_DIR / src_r / "transforms.npz")
    body_T = {b: Tz[f"T_WC_body{b}"] for b in BODY_NAMES}
    D = np.load(EXP_DIR / src_n / "deformed_vertices.npz")
    B = bodies()
    infos, shapes, conv, t_fit = {}, {}, True, 0.0
    sched = [tuple(x) for x in N10_PARAMS["sched"]] + [tuple(extra_stage)]
    for b, db in B.items():
        nm = BODY_NAMES[b]
        pb = rec0["fit"]["per_body"][nm]
        if pb["converged"]:
            db.V = np.vstack([D[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
            infos[nm] = dict(pb, reused_from=src_n)
        else:
            idx = DEV[LAB[DEV] == b]
            X = transform(body_T[b], Pc[idx])
            _, info = fit_ffd3d(db, X, N10_PARAMS["h"], N10_PARAMS["lam_b"], N10_PARAMS["lam_m"], N10_PARAMS["lam_0"],
                                d_schedule=sched, kernel=N10_PARAMS["kernel"], kparam=N10_PARAMS["kparam"], mu_p2p=N10_PARAMS["mu_p2p"])
            infos[nm] = {k: v for k, v in info.items() if k != "history"}
            infos[nm]["refit_schedule"] = sched
            t_fit += info["time_s"]
            log(f"  refit {nm} conv={info['converged']} it={info['iterations']} final={info['final']}")
        conv &= bool(infos[nm]["converged"])
        shapes[nm] = shape_metrics(db)
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(Pc, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    fit = dict(converged=bool(conv), time_s=t_fit, per_body=infos,
               note=f"수렴 완료 규칙: {src_n} 에서 미수렴 body 만 N10 스케줄 + {extra_stage} 추가 단계로 재적합 (dev 만). 수렴 body 재사용")
    sm = side_metrics(body_T, scenes, delta, Praw)
    ci = rec0["extra"]["correction"]
    valid = shape_ok and conv
    extra = dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim,
                 shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP), correction=ci,
                 metrics_same_transform=sm, rigid_init_exp=src_r, completes=src_n,
                 validity="valid" if valid else "INVALID (shape consistency 또는 수렴 실패)")
    eid = f"Y1_N10cx_r{rd}_{cname}"
    rec, _ = record(eid, "F007/F008", f"Y1 sensor along-ray bias correction ({cname}, {len(z['coef'])} coef, dev fit) + "
                    f"Rigid({src_r}) + per-body FFD3D N10 settings, non-converged bodies continued with extra stage {extra_stage}",
                    dict(correction=dict(candidate=cname, design=ci["design"], n_coef=ci["n_coef"], ridge=ci.get("ridge"), round=rd),
                         model="FFD3D cubic B-spline, 3D strain sym(grad u) + curvature reg", **{k: v for k, v in N10_PARAMS.items()},
                         extra_stage_for_nonconverged=list(extra_stage), rigid_init=src_r, fit_data="dev split only"),
                    Pc, SETS, body_T, scenes, fit,
                    hypothesis="센서 깊이 편향 보정 후 N10 설정 비강체 (수렴 완료) 가 N10 대비 val 개선",
                    notes="P = 센서 모델 보정(dev 적합) 적용 guided 점. " + ("" if valid else "INVALID: shape consistency/수렴 실패. "),
                    shape_ok=shape_ok, extra=extra, deformed={b: db.deformed_parts() for b, db in B.items()})
    print("   gap prod %.3f rim %.3f | " % (gap, gap_rim) + " ".join(
        f"{k}:max{v['max_disp_mm']:.2f}/strain{v['strain_p99']:.4f}/flip{v['flipped_triangles']}" for k, v in shapes.items()))
    sj = OUT / "summary.json"
    S = json.loads(sj.read_text())
    S.setdefault("completed", []).append(dict(exp_id=eid, converged=conv, shape_ok=shape_ok, gap=(gap, gap_rim),
                                              metrics=brief(rec["metrics"]), metrics_same_transform=sm,
                                              per_body_converged={k: v["converged"] for k, v in infos.items()}))
    save_json(S, sj)
    return rec


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "features":
        features()
    elif cmd == "explore":
        explore()
    elif cmd == "cv_fixedreg":
        cv()
    elif cmd == "cv":
        cv_joint()
    elif cmd == "complete":
        complete()
    elif cmd == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else None, int(sys.argv[3]) if len(sys.argv) > 3 else 2)
