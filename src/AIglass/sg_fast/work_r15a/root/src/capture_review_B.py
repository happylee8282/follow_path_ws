"""과제 B — '그림자 경계 부유점'과 '단차 외곽 융기(+0.06–0.09 mm)' 가 카메라(영상 방향)에 고정된 센서 현상인지,
부품(형상)에 고정된 것인지 기존 3개 촬영(v4/v5/v6)으로 판별한다. 분석·진단 전용 (expt.record 호출 없음, 공용 코드 수정 없음).

배경: v4 의 초기정합 θ=271.75°, v5 2.25°, v6 2.75° → 카메라 영상 축과 지그(W) 축의 대응이 v4 와 v5/v6 에서 90° 다르다
      (T_jig 로 확인: v4 +u→W+Z, +v→W−X / v5·v6 +u→W+X, +v→W+Z). 같은 부품 가장자리가 v4 와 v5/v6 에서 서로 다른 영상 방향으로 보인다.
판별 논리
  - 카메라 고정: 효과가 시리즈와 무관하게 같은 '영상 방향'(예: −u)에 몰리고, W 방향 분포는 시리즈마다 바뀐다.
  - 부품 고정: 같은 'W 방향·같은 부품 가장자리(body×W 방향, W 5 mm 셀)' 에서 시리즈와 무관하게 같다.
정의 (edge_prep/v4/analysis/README.md 와 같은 부호·정의, 거리는 mm·px 병기)
  - up = −(Z_raw − (Z_CAD + O))·RAYN : 광선 방향 변위, + = 카메라 쪽으로 뜸. O = 경계에서 2.5 mm 이상 떨어진 깨끗한 점으로 만든
    저주파 오프셋(가우시안 σ 2.5 mm, 영역별 정규화). hN = up·COS (법선 방향).
  - Z_CAD: 각 측정 픽셀 광선으로 CAD 렌더 (지그·마그넷 = T_jig, body = R12 자세). src/scene.CadScene 장면을 쓰되 스레드 수만 제한.
  - 그림자 표본: 측정 제품 픽셀(LAB≥1) 중 렌더 라벨 = 평가 라벨. 최근접 빈 픽셀까지 d (EDT, 인접 = 1 px), 방향 = 최근접 빈 픽셀 쪽.
    'isolated' = 측정 단차·평탄 라벨 경계 앞 픽셀에서 2.0 mm 초과 (v4 README 의 10 px ≈ 2.07 mm 를 mm 로 고정).
  - 단차(지그 배경) 경계: 제품 픽셀의 4-이웃이 측정됐고 ≥0.5 mm 멀며 이웃 평가 라벨 = 지그(0). 경계 거리 DB(mm) = 빈 픽셀 ∪
    라벨 경계(양쪽)까지 EDT (prep 와 같은 정의), 가장 가까운 경계가 지그 배경 단차 앞 픽셀인 점만. 방향 = 최근접 지그 쪽 뒤 픽셀.
  - p2pl: R12 저장 잔차(v4 는 guided1.0 입력), 원본 좌표 재계산(R12 자세), Y3 저장 잔차(있으면), 렌더 기반 hO (= up·COS).
사용 (src 에서)
  SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python capture_review_B.py series
  SG_SERIES=v5 ../.venv/bin/python capture_review_B.py series
  SG_SERIES=v6 ../.venv/bin/python capture_review_B.py series      (v6 입력은 읽기 전용, 결과는 B/v6 에만)
  ../.venv/bin/python capture_review_B.py compare                   (시리즈 비교·그림)
출력: results/f007_diag/capture_review/B/{v4,v5,v6}/{series.json,points.npz}, B/compare.json, B/fig*.png
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from common import PCD_FILTER, PCD_PATH, PCD_SHA256, RESULTS, SERIES, load_pcd, load_points, save_json, sha256

OUT = RESULTS / "f007_diag" / "capture_review" / "B"
R12 = "R12_piecewise_tukey_multistart"
Y3 = "Y3_perbody_devsel_trunc"
TAU = 0.3
STEP = 0.5
NT = 2  # open3d 스레드 수 (다른 세션이 CPU 8개 사용 중)
# segment.BODIES 와 같은 값 (segment 를 import 하면 rdir('f002') mkdir 가 실행되므로 상수만 옮겨 둠; series() 에서 v4 일 때 일치 확인)
SPK_R = ("L01603F-001:1", "AG_FPCB_SPK_R_AF0:1", "AG_TAPE_SPEAKER:1", "AG_BRACKET_SPK_UPPER:1", "AG_PAD-CONN_SPK-RT:1")
SPK_L = ("AG_FPCB_SPK_L_AF0:1", "AG_BRACKET_SPK_UPPER_L:1", "L01603F-001:2", "AG_TAPE_SPEAKER:2")
BODIES = {1: ("COVER_REAR", ("AG_COVER_REAR:1",)), 2: ("TEMPLE_L", ("AG_TEMPLE_LOWER_LEFT:1",)),
          3: ("TEMPLE_R", ("AG_TEMPLE_LOWER_RIGHT:1",)), 4: ("SPK_R", SPK_R), 5: ("SPK_L", SPK_L)}
PRODC = (1, 2, 3, 4, 5)
NB4 = ((0, 1), (0, -1), (1, 0), (-1, 0))
DIRN = {(0, 1): "+u", (0, -1): "-u", (1, 0): "+v", (-1, 0): "-v"}
IDIRS = ("+u", "-u", "+v", "-v")
WDIRS = ("+X", "-X", "+Z", "-Z")
# 부품 가장자리 이름 (W, 바깥쪽 = 배경/빈 쪽 방향). 템플은 Z 방향으로 긴 팔(TEMPLE_L X<0, TEMPLE_R X>0), 커버는 Z<−41 의 가로 막대.
EDGE_NAME = {(1, "-Z"): "COVER_REAR rear(-Z)", (1, "+Z"): "COVER_REAR front(+Z)", (1, "-X"): "COVER_REAR end(-X)",
             (1, "+X"): "COVER_REAR end(+X)",
             (2, "-X"): "TEMPLE_L outer(-X)", (2, "+X"): "TEMPLE_L inner(+X)", (2, "+Z"): "TEMPLE_L tip(+Z)", (2, "-Z"): "TEMPLE_L root(-Z)",
             (3, "+X"): "TEMPLE_R outer(+X)", (3, "-X"): "TEMPLE_R inner(-X)", (3, "+Z"): "TEMPLE_R tip(+Z)", (3, "-Z"): "TEMPLE_R root(-Z)"}
DBB = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0))
ISO_MM = 2.0
BASE_MM = (1.65, 2.5)    # 기준(먼 쪽) 구간: v4 README 의 d 8–12 px ≈ 1.65–2.5 mm
INTERIOR_MM = 4.0
MMBINS = ((0.0, 0.65), (0.65, 1.3), (1.3, 1.65))   # 빈 픽셀 거리 mm 구간 (v4·v6 1–3 px ≈ 첫 구간, v5 1 px = 0.73 mm → 둘째 구간)
CELL_MM = 5.0
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def shift(A, di, dj, fill):
    """edge_harness._shift 와 같다: out[i, j] = A[i+di, j+dj]."""
    out = np.full_like(A, fill)
    H, W = A.shape[:2]
    out[max(0, -di):H - max(0, di), max(0, -dj):W - max(0, dj)] = A[max(0, di):H - max(0, -di), max(0, dj):W - max(0, -dj)]
    return out


def raycast_nt(sc, origins, dirs):
    """scene.CadScene.raycast 와 같은 계산, 스레드 수만 NT 로 제한."""
    import open3d as o3d
    r = sc.scene.cast_rays(o3d.core.Tensor(np.c_[origins, dirs].astype(np.float32)), nthreads=NT)
    t = r["t_hit"].numpy().astype(np.float64)
    return t, np.isfinite(t), r["primitive_normals"].numpy().astype(np.float64)


def closest_nt(sc, X):
    """scene.CadScene.closest 와 같은 p2pl/p2s, 스레드 수만 NT 로 제한."""
    import open3d as o3d
    r = sc.scene.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)), nthreads=NT)
    q = r["points"].numpy().astype(np.float64)
    n = r["primitive_normals"].numpy().astype(np.float64)
    d = X - q
    return (d * n).sum(1), np.linalg.norm(d, axis=1)


def transform(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


def cl_mean(y, cl):
    """평균과 군집(W 5 mm 셀) 강건 표준오차. y: 값, cl: 군집 id (정수)."""
    y = np.asarray(y, float)
    n = len(y)
    if n == 0:
        return np.nan, np.nan, 0
    m = float(y.mean())
    _, inv = np.unique(cl, return_inverse=True)
    k = int(inv.max() + 1)
    if k < 2:
        return m, np.nan, k
    s = np.bincount(inv, weights=y - m)
    se = float(np.sqrt((s ** 2).sum() * k / (k - 1)) / n)
    return m, se, k


def axis_map(R):
    """카메라 → W 회전 R 에서 영상 방향(±u = 카메라 ±x, ±v = ±y)이 가리키는 W 수평 축(±X / ±Z) 과 각도."""
    out, ang = {}, {}
    for name, vec in (("+u", (1, 0, 0)), ("-u", (-1, 0, 0)), ("+v", (0, 1, 0)), ("-v", (0, -1, 0))):
        w = R @ np.array(vec, float)
        x, z = w[0], w[2]
        out[name] = ("+X" if x > 0 else "-X") if abs(x) >= abs(z) else ("+Z" if z > 0 else "-Z")
        ang[name] = float(np.degrees(np.arctan2(z, x)))
    return out, ang


# ============================================================================ 시리즈별 계산
def series():
    from cad_io import load_cached
    from pixgrid import pixel_grid
    from scene import CAD_CACHE, CadScene
    s = SERIES
    assert s in ("v4", "v5", "v6"), s
    assert PCD_FILTER == {"v4": "guided1.0", "v5": "", "v6": ""}[s], f"{s}: SG_PCD_FILTER={PCD_FILTER!r}"
    out = OUT / s
    out.mkdir(parents=True, exist_ok=True)
    assert sha256(PCD_PATH) == PCD_SHA256, "PCD 해시 불일치"
    if s == "v4":
        import segment
        assert {b: (n, tuple(ns)) for b, (n, ns) in segment.BODIES.items()} == BODIES, "BODIES 불일치"
    P = load_pcd()
    P_in = load_points()
    N = len(P)
    row, col, ginfo = pixel_grid(P)
    H, W = ginfo["n_rows"], ginfo["n_cols"]
    pu, pv = ginfo["pitch_u_rad"], ginfo["pitch_v_rad"]
    log(s, "grid", H, W, "points", N)
    E = np.load(RESULTS / f"f002_{s}" / "eval_sets.npz")
    lab, valid, split, rim, T_jig = E["label"].astype(int), E["valid"], E["split"].astype(int), E["rim"], E["T_jig"]
    expd = RESULTS / f"experiments_{s}"
    Tz = np.load(expd / R12 / "transforms.npz")
    TB = {b: Tz[f"T_WC_body{b}"] for b in PRODC}
    Rs = np.load(expd / R12 / "residuals.npz")
    y3f = expd / Y3 / "residuals.npz"
    Ry = np.load(y3f) if y3f.exists() else None
    idx = np.nonzero((lab >= 1) & valid)[0]
    assert np.array_equal(idx, Rs["idx"]), "R12 잔차 idx ≠ 고정 평가 집합"
    if Ry is not None:
        assert np.array_equal(idx, Ry["idx"])

    # ---------------- CAD 렌더 (각 측정 픽셀 광선) + 원본 좌표 p2pl 재계산
    parts = load_cached(CAD_CACHE)
    Dr = P / np.linalg.norm(P, axis=1, keepdims=True)
    bsc = {b: CadScene(parts, groups=("product",), names=ns) for b, (_, ns) in BODIES.items()}
    scenes = [(0, CadScene(parts, groups=("jig",)), T_jig), (6, CadScene(parts, groups=("magnet",)), T_jig)]
    scenes += [(b, bsc[b], TB[b]) for b in PRODC]
    t = np.full(N, np.inf)
    labr = np.full(N, -1)
    Nc = np.zeros((N, 3))
    for code, sc, T in scenes:
        R = T[:3, :3]
        th, hit, nW = raycast_nt(sc, np.tile(T[:3, 3], (N, 1)), Dr @ R.T)
        bt = hit & (th < t)
        t[bt] = th[bt]
        labr[bt] = code
        Nc[bt] = nW[bt] @ R
    Nc *= -np.sign((Nc * Dr).sum(1))[:, None]
    zc = np.where(np.isfinite(t), t * Dr[:, 2], np.nan)
    cosp = np.abs((Nc * Dr).sum(1))
    log("render done")
    p2pl_raw = np.full(len(idx), np.nan)
    p2s_raw = np.full(len(idx), np.nan)
    p2pl_in = np.full(len(idx), np.nan)
    for b in PRODC:
        m = lab[idx] == b
        p2pl_raw[m], p2s_raw[m] = closest_nt(bsc[b], transform(TB[b], P[idx[m]]))
        p2pl_in[m], _ = closest_nt(bsc[b], transform(TB[b], P_in[idx[m]]))
    chk = dict(stored_vs_recomputed_input_p2pl_max_abs=float(np.max(np.abs(p2pl_in - Rs["p2pl"]))),
               raw_vs_stored_p2pl_median_abs=float(np.median(np.abs(p2pl_raw - Rs["p2pl"]))),
               raw_vs_stored_p2pl_p99_abs=float(np.percentile(np.abs(p2pl_raw - Rs["p2pl"]), 99)))
    log("p2pl recompute", chk)

    # ---------------- 영상
    def img(v, fill=np.nan, dt=float):
        A = np.full((H, W), fill, dt)
        A[row, col] = v
        return A
    IDX = img(np.arange(N), -1, np.int64)
    MEAS = IDX >= 0
    Z = img(P[:, 2])
    LAB = img(lab, -3, np.int64)
    VALID = img(valid, False, bool)
    SPL = img(split, -1, np.int64)
    ZC = img(zc)
    LR = img(labr, -9, np.int64)
    COS = img(cosp, 0.0)
    RAYN = img(np.linalg.norm(P, axis=1) / P[:, 2], 1.0)
    PIXMM = np.where(MEAS, Z, np.nanmedian(P[:, 2])) * 0.5 * (pu + pv)
    pixel_mm = float(np.median(P[:, 2]) * pu)
    # W 좌표 (제품: 각 body 의 R12 자세, 그 외: T_jig) — 부품 고정 좌표
    XWp = transform(T_jig, P)
    for b in PRODC:
        m = lab == b
        XWp[m] = transform(TB[b], P[m])
    XW, ZW = img(XWp[:, 0]), img(XWp[:, 2])
    def setimg(vals, fill=np.nan):
        A = np.full((H, W), fill)
        A[row[idx], col[idx]] = vals
        return A
    INSET = np.zeros((H, W), bool)
    INSET[row[idx], col[idx]] = True
    P2PL, P2S = setimg(Rs["p2pl"]), setimg(Rs["p2s"])
    P2PLR, P2SR = setimg(p2pl_raw), setimg(p2s_raw)
    if Ry is not None:
        P2PLY, P2SY = setimg(Ry["p2pl"]), setimg(Ry["p2s"])
    else:
        P2PLY = P2SY = np.full((H, W), np.nan)
    NONC = INSET & (P2S > TAU)

    # 렌더 검증 (v4/v5: edge_prep 하네스 캐시와 비교, 읽기 전용)
    rchk = {}
    pf = RESULTS / "edge_prep" / s / "prep.npz"
    if pf.exists():
        z = np.load(pf)
        ok = MEAS & np.isfinite(ZC) & np.isfinite(z["eval_ZC"])
        rchk = dict(grid_equal=bool(np.array_equal(z["row"], row) and np.array_equal(z["col"], col)),
                    zc_max_abs_diff=float(np.max(np.abs(ZC[ok] - z["eval_ZC"][ok]))),
                    lr_agree=float(np.mean(LR[MEAS] == z["eval_LR"][MEAS])))
        log("render check vs prep.npz", rchk)

    # ---------------- 경계 분류 (M틀: 측정 실루엣, 4-이웃)
    front = MEAS & (LAB >= 1) & np.isfinite(Z)
    ones = np.ones((H, W), bool)
    K = ("shadow", "step", "stepjig", "flush", "occl")
    F = {k: np.zeros((H, W), bool) for k in K}
    Bk = {k: np.zeros((H, W), bool) for k in K}
    hmax = np.zeros((H, W))
    iface = {k: {} for k in K}
    for di, dj in NB4:
        qIn, qM = shift(ones, di, dj, False), shift(MEAS, di, dj, False)
        qZ, qL = shift(Z, di, dj, np.nan), shift(LAB, di, dj, -9)
        dz = qZ - Z
        m = dict(shadow=front & qIn & ~qM, step=front & qM & (dz >= STEP), occl=front & qM & (dz <= -STEP),
                 flush=front & qM & (np.abs(dz) < STEP) & (qL != LAB))
        m["stepjig"] = m["step"] & (qL == 0)
        hmax = np.where(m["stepjig"], np.fmax(hmax, dz), hmax)
        for k in K:
            F[k] |= m[k]
            Bk[k] |= shift(m[k], -di, -dj, False)
            iface[k][DIRN[(di, dj)]] = int(m[k].sum())
    tot = {d: sum(iface[k][d] for k in ("shadow", "step", "flush", "occl")) for d in IDIRS}
    shadow_side = {d: dict(n_shadow_iface=iface["shadow"][d], n_boundary_iface=tot[d],
                           frac_shadow=float(iface["shadow"][d] / max(tot[d], 1))) for d in IDIRS}
    # 제품 쪽 빈 픽셀 면적 대비 (방향별 빈 픽셀 인터페이스 수의 비율)
    shadow_share = {d: float(iface["shadow"][d] / max(sum(iface["shadow"].values()), 1)) for d in IDIRS}

    # ---------------- 축 대응 (영상 → W)
    amap, aang = axis_map(T_jig[:3, :3])
    body_yaw = {}
    for b in PRODC:
        dR = TB[b][:3, :3] @ T_jig[:3, :3].T
        body_yaw[BODIES[b][0]] = dict(rot_vs_jig_deg=float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))),
                                      yaw_about_Y_deg=float(np.degrees(np.arctan2(dR[0, 2], dR[2, 2]))))

    def wclass_cont(dr, dc, Rimg):
        """연속 W 방향 분류: 영상 변위 (dc, dr) → 카메라 (dc·pu, dr·pv, 0) → 각 점의 body 회전으로 W. 반환 W 방향 문자열 배열."""
        v = np.stack([dc * pu, dr * pv, np.zeros_like(dr, dtype=float)], -1)
        w = np.einsum("nij,nj->ni", Rimg, v)
        x, z_ = w[:, 0], w[:, 2]
        return np.where(np.abs(x) >= np.abs(z_), np.where(x > 0, "+X", "-X"), np.where(z_ > 0, "+Z", "-Z"))
    RBODY = {b: TB[b][:3, :3] for b in PRODC}

    def rot_of(labs):
        return np.stack([RBODY.get(int(l), T_jig[:3, :3]) for l in labs]) if len(labs) else np.zeros((0, 3, 3))

    # ---------------- 저주파 오프셋 O (mm 기준: 경계 2.5 mm 밖, σ 2.5 mm)
    anyb = ~MEAS.copy()
    for k in K:
        anyb |= F[k] | Bk[k]
    for di, dj in NB4:
        anyb |= MEAS & shift(MEAS, di, dj, False) & (shift(LR, di, dj, -9) != LR)
    dany_mm = ndimage.distance_transform_edt(~anyb) * PIXMM
    sig = 2.5 / pixel_mm
    r_ = Z - ZC
    clean = MEAS & VALID & np.isfinite(r_) & (np.abs(r_ * RAYN * COS) < TAU) & (dany_mm >= 2.5)
    O = np.zeros((H, W))
    for c in (0, 1, 2, 3, 4, 5, 6):
        reg = LR == c
        Mc = clean & reg & ((LAB == c) if c in PRODC else (LAB <= 0))
        if Mc.sum() < 50:
            continue
        num = ndimage.gaussian_filter(np.where(Mc, r_, 0.0), sig, mode="constant")
        den = ndimage.gaussian_filter(Mc.astype(float), sig, mode="constant")
        med = float(np.median(r_[Mc]))
        O[reg] = np.where(den[reg] > 1e-3, num[reg] / np.maximum(den[reg], 1e-12), med)
    up = -(Z - (ZC + O)) * RAYN
    hN = up * COS
    log("offset O done; |O| median", float(np.nanmedian(np.abs(O[front]))))

    # ================================================================ (2) 그림자 경계 부유점
    d_px, (mir, mic) = ndimage.distance_transform_edt(MEAS, return_indices=True)
    d_mm = d_px * PIXMM
    rr, cc = np.arange(H)[:, None], np.arange(W)[None, :]
    dr, dc = mir - rr, mic - cc
    dirb = np.where(np.abs(dc) >= np.abs(dr), np.where(dc > 0, "+u", "-u"), np.where(dr > 0, "+v", "-v"))
    sf_mm = ndimage.distance_transform_edt(~(F["step"] | F["flush"])) * PIXMM
    iso = sf_mm > ISO_MM
    base = front & np.isfinite(ZC) & (LR == LAB)
    dist = np.rint(d_px).astype(int)
    cell = lambda m: (LAB[m] * 1000003 + np.floor(XW[m] / CELL_MM).astype(np.int64) * 1009  # noqa: E731
                      + np.floor(ZW[m] / CELL_MM).astype(np.int64))

    def srow(m):
        n = int(m.sum())
        if n == 0:
            return dict(n=0)
        mi = m & INSET
        fl = up[m] > TAU
        mean_, se_, k_ = cl_mean(fl.astype(float), cell(m))
        return dict(n=n, frac_up_gt0p3=mean_, se_cluster=se_, n_cells=k_, frac_hN_gt0p3=float(np.mean(hN[m] > TAU)),
                    up_median=float(np.median(up[m])), up_median_floating=float(np.median(up[m][fl])) if fl.any() else np.nan,
                    noncorr_rate_R12=float(NONC[mi].sum() / max(mi.sum(), 1)), n_inset=int(mi.sum()))

    def scurve(m0):
        o = dict(by_d_px={str(d): srow(m0 & (dist == d)) for d in (1, 2, 3)},
                 d1_3px=srow(m0 & (dist >= 1) & (dist <= 3)),
                 by_mm={f"{a:g}-{b:g}": srow(m0 & (d_mm > a) & (d_mm <= b)) for a, b in MMBINS},
                 baseline_mm=srow(m0 & (d_mm > BASE_MM[0]) & (d_mm <= BASE_MM[1])),
                 interior=srow(m0 & (d_mm > INTERIOR_MM)))
        b = o["baseline_mm"].get("frac_up_gt0p3", np.nan)
        o["excess_d1_3px"] = o["d1_3px"].get("frac_up_gt0p3", np.nan) - b
        return o
    # W 방향: 시리즈 축 대응(영상 방향 → W) 로 붙이고, 각 점의 body 회전으로 계산한 연속 분류와의 일치율을 보고
    wlab_img = np.vectorize(amap.get, otypes=[object])(dirb)
    near = base & (dist >= 1) & (dist <= 3)
    wc = wclass_cont(dr[near].astype(float), dc[near].astype(float), rot_of(LAB[near]))
    w_agree = float(np.mean(wc == wlab_img[near].astype(str))) if near.any() else np.nan
    SH = dict(all=scurve(base), isolated=scurve(base & iso),
              isolated_by_img_dir={d: scurve(base & iso & (dirb == d)) for d in IDIRS},
              all_by_img_dir={d: scurve(base & (dirb == d)) for d in IDIRS},
              isolated_by_W_dir={amap[d]: scurve(base & iso & (dirb == d)) for d in IDIRS},
              w_class_agreement_d1_3=w_agree)
    be = {}
    for b in (1, 2, 3):
        for d in IDIRS:
            m = base & iso & (dirb == d) & (LAB == b)
            be[f"{b}|{amap[d]}"] = dict(edge=EDGE_NAME[(b, amap[d])], img_dir=d, d1_3px=srow(m & (dist >= 1) & (dist <= 3)),
                                       baseline_mm=srow(m & (d_mm > BASE_MM[0]) & (d_mm <= BASE_MM[1])))
    SH["isolated_by_body_W_dir"] = be
    # v4 README 정의 재현 검사 (px 기준 isolated: 단차·평탄 앞 픽셀에서 > 10 px, hN > 0.3, d = 1/2/3)
    if s == "v4":
        sfp = ndimage.distance_transform_edt(~F["step"]) > 10
        sfp &= ndimage.distance_transform_edt(~F["flush"]) > 10
        SH["readme_check_isolated10px_hN"] = {d: [float(np.mean(hN[base & sfp & (dirb == d) & (dist == k)] > TAU))
                                                  for k in (1, 2, 3)] for d in IDIRS}
        SH["readme_check_all_d_le3_up"] = float(np.mean(up[base & (dist <= 3)] > TAU))
    log("shadow done; isolated d1-3", {d: round(SH["isolated_by_img_dir"][d]["d1_3px"].get("frac_up_gt0p3", np.nan), 3)
                                         for d in IDIRS})

    # ================================================================ (3) 단차(지그 배경) 외곽 융기
    bnd = ~MEAS.copy()
    for ax in (0, 1):
        a = [slice(None)] * 2
        b_ = [slice(None)] * 2
        a[ax] = slice(0, -1)
        b_[ax] = slice(1, None)
        la, lb = LAB[tuple(a)], LAB[tuple(b_)]
        dd = (la != lb) & (la != -3) & (lb != -3)
        bnd[tuple(a)] |= dd
        bnd[tuple(b_)] |= dd
    samp = (pv, pu)
    zfill = np.where(MEAS, Z, np.nanmedian(P[:, 2]))
    DB = ndimage.distance_transform_edt(~bnd, sampling=samp) * zfill
    dA, (fr_, fc_) = ndimage.distance_transform_edt(~F["stepjig"], sampling=samp, return_indices=True)
    dA = dA * zfill
    _, (br_, bc_) = ndimage.distance_transform_edt(~Bk["stepjig"], return_indices=True)
    sdr, sdc = br_ - rr, bc_ - cc
    sdir = np.where(np.abs(sdc) >= np.abs(sdr), np.where(sdc > 0, "+u", "-u"), np.where(sdr > 0, "+v", "-v"))
    hstep = hmax[fr_, fc_]
    nearjig = (dA - DB) < 1e-6
    # CAD 렌더 실루엣(C틀) 경계까지 거리 dC (mm): 렌더 제품 픽셀 중 4-이웃(측정) 렌더 라벨이 다른 픽셀
    bndC = np.zeros((H, W), bool)
    prodR = MEAS & np.isin(LR, PRODC)
    for di, dj in NB4:
        bndC |= prodR & shift(MEAS, di, dj, False) & (shift(LR, di, dj, -9) != LR)
    dC = ndimage.distance_transform_edt(~bndC, sampling=samp) * zfill
    sbase = INSET & (LR == LAB) & np.isfinite(ZC) & nearjig
    hO = hN  # = up·COS (렌더 기반 법선 높이, O 보정)
    corr_s = sbase & (P2S <= TAU)
    corr_r = sbase & (P2SR <= TAU)
    corr_y = sbase & (P2SY <= TAU)

    def mrow(m, Sx=SPL):
        o = dict(n=int((m & corr_s).sum()))
        for key, vals, cm in (("p2pl_R12", P2PL, corr_s), ("p2pl_R12_raw", P2PLR, corr_r), ("hO_raw", hO, corr_s),
                              ("p2pl_Y3", P2PLY, corr_y)):
            mm = m & cm & np.isfinite(vals)
            if mm.sum() < 5:
                o[key] = dict(n=int(mm.sum()))
                continue
            mean_, se_, k_ = cl_mean(vals[mm], cell(mm))
            o[key] = dict(n=int(mm.sum()), mean=mean_, se_cluster=se_, n_cells=k_,
                          dev=float(vals[mm & (Sx == 0)].mean()) if (mm & (Sx == 0)).any() else np.nan,
                          val=float(vals[mm & (Sx == 1)].mean()) if (mm & (Sx == 1)).any() else np.nan)
        mi = m & sbase
        o["noncorr_rate_R12"] = float(((P2S > TAU) & mi).sum() / max(mi.sum(), 1))
        return o

    def dprof(m0):
        o = {f"{a:g}-{b:g}": mrow(m0 & (DB >= a) & (DB < b)) for a, b in DBB}
        o["0.5-2"] = mrow(m0 & (DB >= 0.5) & (DB < 2.0))
        return o
    ST = dict(all=dprof(sbase), by_img_dir={d: dprof(sbase & (sdir == d)) for d in IDIRS},
              by_W_dir={amap[d]: dprof(sbase & (sdir == d)) for d in IDIRS},
              by_body={BODIES[b][0]: dprof(sbase & (LAB == b)) for b in PRODC},
              big_step_ge5mm_by_img_dir={d: dprof(sbase & (sdir == d) & (hstep >= 5)) for d in IDIRS})
    sb = {}
    for b in (1, 2, 3):
        for d in IDIRS:
            sb[f"{b}|{amap[d]}"] = dict(edge=EDGE_NAME[(b, amap[d])], img_dir=d, prof=dprof(sbase & (LAB == b) & (sdir == d)))
    ST["by_body_W_dir"] = sb
    nears = sbase & (DB < 2.0)
    wcs = wclass_cont(sdr[nears].astype(float), sdc[nears].astype(float), rot_of(LAB[nears]))
    ST["w_class_agreement_lt2mm"] = float(np.mean(wcs == np.vectorize(amap.get, otypes=[object])(sdir[nears]).astype(str)))
    if s == "v4":   # README 재현 검사: 0.5–1 mm, val, 지그 배경 × 방향
        ST["readme_check_0.5-1_val_by_img_dir"] = {d: float(P2PL[corr_s & (sdir == d) & (DB >= 0.5) & (DB < 1) & (SPL == 1)].mean())
                                                   for d in IDIRS}
    log("step done; 0.5-2 by img", {d: round(ST["by_img_dir"][d]["0.5-2"]["p2pl_R12"].get("mean", np.nan), 3) for d in IDIRS})

    # ---------------- 저장
    res = dict(series=s, pcd=str(PCD_PATH.relative_to(RESULTS.parent)), input_filter=PCD_FILTER or "raw", grid=ginfo,
               pixel_mm=pixel_mm, n_points=N, n_inset=int(INSET.sum()), y3_available=Ry is not None,
               init_theta_deg=json.load(open(RESULTS / f"f002_{s}" / "f002_report.json"))["init"]["theta_deg"],
               axis_map_img_to_W=amap, axis_angle_deg_in_XZ=aang, camera_origin_W=T_jig[:3, 3].tolist(),
               body_rotation_vs_jig=body_yaw, checks=dict(p2pl=chk, render=rchk,
                                                          render_label_agreement_product=float(np.mean(LR[front] == LAB[front]))),
               boundary_interfaces=iface, shadow_side=shadow_side, shadow_iface_share=shadow_share,
               missing_fraction=float(1 - MEAS.mean()), offset_O_abs_median_product=float(np.nanmedian(np.abs(O[front]))),
               shadow=SH, step=ST,
               conventions=dict(up="-(Z_raw-(Z_CAD+O))*RAYN, + = toward camera", hN="up*COS", p2pl="+ = above CAD surface",
                                dir="image direction from the point to its nearest empty pixel (shadow) / nearest jig-side step "
                                    "pixel (step); W dir = axis_map of the image dir (series T_jig)",
                                iso_mm=ISO_MM, baseline_mm=BASE_MM, cell_mm=CELL_MM))
    save_json(res, out / "series.json")
    # 그림·비교용 점 (W 좌표)
    shp = base & (d_mm <= BASE_MM[1] + 0.5)
    stp = INSET & np.isfinite(ZC) & nearjig & (DB < 4.0)   # 렌더 라벨 불일치 점도 저장 (st_lrok 로 구분)
    allp = INSET
    np.savez_compressed(
        out / "points.npz",
        sh_X=XW[shp], sh_Z=ZW[shp], sh_body=LAB[shp], sh_dpx=d_px[shp], sh_dmm=d_mm[shp], sh_dir=dirb[shp].astype("U2"),
        sh_iso=iso[shp], sh_up=up[shp], sh_hN=hN[shp], sh_inset=INSET[shp], sh_nonc=NONC[shp],
        st_X=XW[stp], st_Z=ZW[stp], st_body=LAB[stp], st_DB=DB[stp], st_dir=sdir[stp].astype("U2"), st_split=SPL[stp],
        st_p2pl=P2PL[stp], st_p2s=P2S[stp], st_p2pl_raw=P2PLR[stp], st_p2s_raw=P2SR[stp], st_hO=hO[stp],
        st_p2pl_y3=P2PLY[stp], st_p2s_y3=P2SY[stp], st_hstep=hstep[stp], st_dC=dC[stp], st_lrok=(LR == LAB)[stp],
        all_X=XW[allp], all_Z=ZW[allp], all_body=LAB[allp],
        miss_adj_X=XW[front & F["shadow"]], miss_adj_Z=ZW[front & F["shadow"]],
        amap=json.dumps(amap), pixel_mm=pixel_mm)
    log("saved", out)


# ============================================================================ 비교·그림
SER = ("v4", "v5", "v6")
SLAB = {"v4": "v4 기존 PCD (0.207 mm, θ 271.75°)", "v5": "v5 median7 (0.73 mm, θ 2.25°)", "v6": "v6 전해상도 (0.182 mm, θ 2.75°)"}
SCOL = {"v4": "#2a78d6", "v5": "#eb6834", "v6": "#1baf7a"}   # 범주 슬롯 1–3 (dataviz 기준 팔레트)
INK, INK2, MUTED, GRIDC = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df"
NMIN_SH = 30     # 그림자 방향 막대: 표본 30 미만은 그리지 않음
NMIN_CELL = {"v4": 20, "v5": 5, "v6": 20}   # 셀 평균 최소 점 수 (v5 는 면적당 점 수가 약 1/12)


def _load(s):
    z = np.load(OUT / s / "points.npz")
    d = {k: z[k] for k in z.files}
    d["amap"] = json.loads(str(z["amap"]))
    d["json"] = json.load(open(OUT / s / "series.json"))
    return d


def _cid(body, X, Z, size=CELL_MM):
    return body.astype(np.int64) * 1000003 + np.floor(X / size).astype(np.int64) * 1009 + np.floor(Z / size).astype(np.int64)


def _sets(d):
    """그림자: isolated & d 1–3 px (y = up>0.3). 단차: 지그 배경 단차, DB 0.5–2 mm, R12 대응점 (y = p2pl)."""
    dpx = np.rint(d["sh_dpx"]).astype(int)
    ms = d["sh_iso"] & (dpx >= 1) & (dpx <= 3)
    mt = (d["st_DB"] >= 0.5) & (d["st_DB"] < 2.0) & (d["st_p2s"] <= TAU) & d["st_lrok"]
    mt2 = (d["st_DB"] >= 2.0) & (d["st_DB"] < 4.0) & (d["st_p2s"] <= TAU) & d["st_lrok"]
    amap = d["amap"]
    sh = dict(y=(d["sh_up"][ms] > TAU).astype(float), dir=d["sh_dir"][ms], body=d["sh_body"][ms],
              X=d["sh_X"][ms], Z=d["sh_Z"][ms], h=np.zeros(int(ms.sum())))
    st = dict(y=d["st_p2pl"][mt].astype(float), dir=d["st_dir"][mt], body=d["st_body"][mt], X=d["st_X"][mt], Z=d["st_Z"][mt],
              h=d["st_hstep"][mt])
    st2 = dict(y=d["st_p2pl"][mt2].astype(float), dir=d["st_dir"][mt2], body=d["st_body"][mt2], X=d["st_X"][mt2],
               Z=d["st_Z"][mt2], h=d["st_hstep"][mt2])
    mc = (d["st_dC"] >= 0.5) & (d["st_dC"] < 2.0) & (d["st_p2s"] <= TAU) & d["st_lrok"]
    stc = dict(y=d["st_p2pl"][mc].astype(float), dir=d["st_dir"][mc], body=d["st_body"][mc], X=d["st_X"][mc], Z=d["st_Z"][mc],
               h=d["st_hstep"][mc])
    for g in (sh, st, st2, stc):
        g["wdir"] = np.array([amap[x] for x in g["dir"]], dtype="U2")
        g["cid"] = _cid(g["body"], g["X"], g["Z"])
    return sh, st, st2, stc


def _sub(g, m):
    return {k: v[m] for k, v in g.items()}


BIG_MM = 5.0   # 큰 단차(제품 외곽 윤곽: 템플 ≈ 14–24 mm) 부분집합 기준


def _cells(g, nmin):
    uniq, inv = np.unique(g["cid"], return_inverse=True)
    n = np.bincount(inv)
    mean = np.bincount(inv, weights=g["y"]) / n
    maj = {}
    for key in ("dir", "wdir"):
        codes, ci = np.unique(g[key], return_inverse=True)
        cnt = np.zeros((len(uniq), len(codes)))
        np.add.at(cnt, (inv, ci), 1)
        maj[key] = codes[np.argmax(cnt, 1)]
    body = np.zeros(len(uniq), int)
    body[inv] = g["body"]
    keep = n >= nmin
    return dict(cid=uniq[keep], mean=mean[keep], n=n[keep], dir=maj["dir"][keep], wdir=maj["wdir"][keep], body=body[keep])


def _split_half(g, nmin, seed=20261028):
    """셀 평균의 분할반 신뢰도 (점 무작위 반분, Spearman–Brown). 공간 상관 때문에 상한 추정치다."""
    rg = np.random.default_rng(seed)
    h = rg.random(len(g["y"])) < 0.5
    a = _cells({k: v[h] for k, v in g.items()}, max(2, nmin // 2))
    b = _cells({k: v[~h] for k, v in g.items()}, max(2, nmin // 2))
    common, ia, ib = np.intersect1d(a["cid"], b["cid"], return_indices=True)
    if len(common) < 5:
        return dict(n_cells=int(len(common)))
    r = float(np.corrcoef(a["mean"][ia], b["mean"][ib])[0, 1])
    return dict(n_cells=int(len(common)), r_half=r, r_spearman_brown=float(2 * r / (1 + r)) if r > -1 else np.nan)


def _group_mean(g, keys):
    out = {}
    lab = np.array(["|".join(str(g[k][i]) for k in keys) for i in range(len(g["y"]))]) if len(g["y"]) else np.array([])
    for v in np.unique(lab):
        m = lab == v
        out[v] = float(g["y"][m].mean())
    return out


def _cross_predict(gA, gB, nminA, nminB):
    """B 의 셀 평균을 A 로 예측: (1) 같은 W 셀(부품 고정·세밀), (2) A 의 body×W 방향 평균(부품 고정·거친),
    (3) A 의 영상 방향 평균(카메라 고정), (4) A 의 body×영상 방향 평균(카메라 고정+body). 공통 셀에서 Pearson r."""
    cA, cB = _cells(gA, nminA), _cells(gB, nminB)
    common, ia, ib = np.intersect1d(cA["cid"], cB["cid"], return_indices=True)
    yB = cB["mean"][ib]
    preds = {"same_W_cell(part)": cA["mean"][ia]}
    gm = {"body_x_W_dir(part)": (_group_mean(gA, ("body", "wdir")), lambda j: f"{cB['body'][j]}|{cB['wdir'][j]}"),
          "img_dir(camera)": (_group_mean(gA, ("dir",)), lambda j: f"{cB['dir'][j]}"),
          "body_x_img_dir(camera)": (_group_mean(gA, ("body", "dir")), lambda j: f"{cB['body'][j]}|{cB['dir'][j]}")}
    for name, (tab, keyf) in gm.items():
        preds[name] = np.array([tab.get(keyf(j), np.nan) for j in ib])
    ok = np.all(np.isfinite(np.stack(list(preds.values()))), 0) if len(ib) else np.zeros(0, bool)
    out = dict(n_common_cells=int(len(common)), n_cells_all_predictors=int(ok.sum()))
    for name, p in preds.items():
        out[f"r_{name}"] = float(np.corrcoef(p[ok], yB[ok])[0, 1]) if ok.sum() >= 5 else np.nan
    # 같은 셀인데 영상 방향이 다른 셀 비율 (판별력의 원천)
    out["frac_cells_img_dir_differs"] = float(np.mean(cA["dir"][ia][ok] != cB["dir"][ib][ok])) if ok.any() else np.nan
    return out


def _dirtab(g):
    """영상 방향·W 방향별 평균, 군집 SE, n."""
    out = {}
    for key, dirs in (("dir", IDIRS), ("wdir", WDIRS)):
        o = {}
        for d_ in dirs:
            m = g[key] == d_
            mean_, se_, k_ = cl_mean(g["y"][m], g["cid"][m])
            o[d_] = dict(n=int(m.sum()), mean=mean_, se_cluster=se_, n_cells=k_)
        out[key] = o
    return out


def _edgetab(g, amap):
    inv = {v: k for k, v in amap.items()}
    out = {}
    for (b, wd), name in EDGE_NAME.items():
        m = (g["body"] == b) & (g["wdir"] == wd)
        mean_, se_, k_ = cl_mean(g["y"][m], g["cid"][m])
        out[name] = dict(img_dir=inv[wd], n=int(m.sum()), mean=mean_, se_cluster=se_, n_cells=k_)
    return out


def compare():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    D = {s: _load(s) for s in SER}
    G = {s: _sets(D[s]) for s in SER}
    res = dict(note="그림자: isolated(측정 단차·평탄 경계에서 >2 mm) & 최근접 빈 픽셀 d 1–3 px, 값 = up>0.3 비율. "
                    "단차: 지그 배경 단차가 가장 가까운 경계인 R12 대응점, DB 0.5–2 mm, 값 = 부호 p2pl 평균. "
                    "SE = W 5 mm 셀 군집 강건 표준오차.",
               axis_map={s: D[s]["amap"] for s in SER},
               init_theta_deg={s: D[s]["json"]["init_theta_deg"] for s in SER},
               body_rotation_vs_jig={s: D[s]["json"]["body_rotation_vs_jig"] for s in SER},
               shadow_iface_share={s: D[s]["json"]["shadow_iface_share"] for s in SER},
               shadow_side={s: D[s]["json"]["shadow_side"] for s in SER})
    res["shadow_by_dir"] = {s: _dirtab(G[s][0]) for s in SER}
    res["step_by_dir"] = {s: _dirtab(G[s][1]) for s in SER}
    res["step_2_4mm_by_dir"] = {s: _dirtab(G[s][2]) for s in SER}
    GB = {s: _sub(G[s][1], G[s][1]["h"] >= BIG_MM) for s in SER}
    GB2 = {s: _sub(G[s][2], G[s][2]["h"] >= BIG_MM) for s in SER}
    res["step_big5_by_dir"] = {s: _dirtab(GB[s]) for s in SER}
    res["step_big5_2_4mm_by_dir"] = {s: _dirtab(GB2[s]) for s in SER}
    res["step_big5_by_edge"] = {s: _edgetab(GB[s], D[s]["amap"]) for s in SER}
    # CAD 렌더 실루엣 기준(dC 0.5–2 mm) — 측정 실루엣 변위의 영향을 뺀 같은 점 집합
    res["step_cadframe_by_dir"] = {s: _dirtab(G[s][3]) for s in SER}
    res["step_cadframe_by_edge"] = {s: _edgetab(G[s][3], D[s]["amap"]) for s in SER}
    res["shadow_by_edge"] = {s: _edgetab(G[s][0], D[s]["amap"]) for s in SER}
    res["step_by_edge"] = {s: _edgetab(G[s][1], D[s]["amap"]) for s in SER}
    res["step_2_4mm_by_edge"] = {s: _edgetab(G[s][2], D[s]["amap"]) for s in SER}
    # 단차 높이 (같은 가장자리에서 시리즈 간 기하가 비슷한지 확인)
    hs = {}
    for s in SER:
        d = D[s]
        mt = (d["st_DB"] >= 0.5) & (d["st_DB"] < 2.0) & (d["st_p2s"] <= TAU) & d["st_lrok"]
        wd = np.array([d["amap"][x] for x in d["st_dir"][mt]])
        hs[s] = {name: float(np.median(d["st_hstep"][mt][(d["st_body"][mt] == b) & (wd == w)]))
                 for (b, w), name in EDGE_NAME.items() if ((d["st_body"][mt] == b) & (wd == w)).sum() >= 20}
    res["step_height_median_mm_by_edge"] = hs
    # 셀 수준 교차 예측 + 신뢰도
    cp = {}
    GG = {"step": {s: G[s][1] for s in SER}, "step_big5": GB, "step_cadframe": {s: G[s][3] for s in SER},
          "shadow": {s: G[s][0] for s in SER}}
    for kind, gs in GG.items():
        o = {}
        for a, b in (("v4", "v6"), ("v6", "v4"), ("v4", "v5"), ("v5", "v4"), ("v5", "v6"), ("v6", "v5")):
            o[f"{a}->{b}"] = _cross_predict(gs[a], gs[b], NMIN_CELL[a], NMIN_CELL[b])
        o["split_half_reliability"] = {s: _split_half(gs[s], NMIN_CELL[s]) for s in SER}
        cp[kind] = o
    res["cell_cross_prediction"] = cp
    # 같은 가장자리 · 다른 영상 방향 요약 (v4 ↔ v6)
    pairs = []
    for kind, key in (("shadow", "shadow_by_edge"), ("step", "step_by_edge"), ("step_big5", "step_big5_by_edge"),
                      ("step_cadframe", "step_cadframe_by_edge")):
        for name in EDGE_NAME.values():
            a, b = res[key]["v4"][name], res[key]["v6"][name]
            nmin = NMIN_SH if kind == "shadow" else 100
            if a["n"] >= nmin and b["n"] >= nmin:
                pairs.append(dict(kind=kind, edge=name, v4_img=a["img_dir"], v6_img=b["img_dir"], v4=a["mean"], v6=b["mean"],
                                  v4_se=a["se_cluster"], v6_se=b["se_cluster"], v4_n=a["n"], v6_n=b["n"], diff=b["mean"] - a["mean"]))
    res["same_edge_v4_vs_v6"] = pairs
    save_json(res, OUT / "compare.json")
    log("compare.json saved")

    # ------------------------------------------------------------------ 그림
    def style(ax):
        ax.grid(axis="y", color=GRIDC, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.tick_params(colors=INK2, labelsize=9)

    def dirbars(ax, kind, frame, ylab, zero=False, key=None):
        dirs = IDIRS if frame == "dir" else WDIRS
        key = key or f"{kind}_by_dir"
        x = np.arange(len(dirs))
        w = 0.26
        for k, s in enumerate(SER):
            tab = res[key][s][frame]
            for j, d_ in enumerate(dirs):
                r = tab[d_]
                xx = x[j] + (k - 1) * w
                nmin = NMIN_SH if kind == "shadow" else 100
                if r["n"] < nmin or not np.isfinite(r["mean"]):
                    ax.text(xx, 0.0, f"n={r['n']}", rotation=90, ha="center", va="bottom", fontsize=6.5, color=MUTED)
                    continue
                ax.bar(xx, r["mean"], w * 0.9, color=SCOL[s], edgecolor="white", lw=1.0)
                if np.isfinite(r["se_cluster"]):
                    ax.errorbar(xx, r["mean"], yerr=r["se_cluster"], color=INK, lw=0.9, capsize=2)
                ytxt = r["mean"] + (r["se_cluster"] if np.isfinite(r["se_cluster"]) else 0)
                ax.text(xx, max(ytxt, 0) + (0.012 if kind == "shadow" else 0.004), f"{r['n']}", ha="center", va="bottom",
                        fontsize=6.5, color=INK2, rotation=90)
            if frame == "dir":
                pass
        ax.set_xticks(x)
        if frame == "dir":
            ax.set_xticklabels(dirs, fontsize=10)
        else:
            ax.set_xticklabels(dirs, fontsize=10)
        if zero:
            ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_ylabel(ylab, fontsize=9, color=INK2)
        style(ax)

    def wsub(ax, frame):
        # 각 방향 아래 다른 기준틀의 대응 표기 (시리즈별)
        dirs = IDIRS if frame == "dir" else WDIRS
        lines = []
        for s in SER:
            am = D[s]["amap"]
            inv = {v: k for k, v in am.items()}
            lines.append(s + ": " + "  ".join(f"{d_}={am[d_] if frame == 'dir' else inv[d_]}" for d_ in dirs))
        ax.text(0.0, -0.2, "\n".join(lines), transform=ax.transAxes, fontsize=7, color=INK2, va="top", family="monospace")

    # fig1: 그림자 부유점 — 영상 방향 vs W 방향
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax, fr, tt in ((axs[0], "dir", "(a) 영상 방향 (최근접 빈 픽셀 쪽)"), (axs[1], "wdir", "(b) 지그·부품 W 방향")):
        dirbars(ax, "shadow", fr, "위로 뜬 점 비율 (up > 0.3 mm)")
        ax.set_title(tt, fontsize=11, color=INK, loc="left")
        wsub(ax, fr)
    for s in SER:
        b = D[s]["json"]["shadow"]["isolated"]["baseline_mm"]
        if b.get("n", 0) >= NMIN_SH:
            for ax in axs:
                ax.axhline(b["frac_up_gt0p3"], color=SCOL[s], lw=0.9, ls=(0, (3, 3)))
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SCOL[s]) for s in SER], labels=[SLAB[s] for s in SER],
               fontsize=8.5, frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0.01, 0.95))
    fig.suptitle("그림자 경계 부유점: isolated, 빈 픽셀까지 1–3 px (막대 위 숫자 = 점 수, 오차막대 = 셀 군집 SE, "
                 "점선 = 1.65–2.5 mm 기준)", fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.91))
    fig.savefig(OUT / "fig1_shadow_direction_bars.png", dpi=130)
    plt.close(fig)

    # fig2: 단차 외곽 — 영상 방향 vs W 방향
    fig, axs = plt.subplots(2, 2, figsize=(12, 10), sharey=True)
    for r_, (key, sub_) in enumerate((("step_by_dir", "모든 지그 배경 단차 (≥0.5 mm)"), ("step_big5_by_dir", "큰 단차만 (≥5 mm, 제품 외곽 윤곽)"))):
        for ax, fr, tt in ((axs[r_, 0], "dir", "영상 방향 (지그 쪽 단차 방향)"), (axs[r_, 1], "wdir", "지그·부품 W 방향")):
            dirbars(ax, "step", fr, "부호 p2pl 평균 (mm, + = CAD 위)", zero=True, key=key)
            ax.set_title(f"({'abcd'[2 * r_ + (fr == 'wdir')]}) {tt} — {sub_}", fontsize=10.5, color=INK, loc="left")
            if r_ == 1:
                wsub(ax, fr)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SCOL[s]) for s in SER], labels=[SLAB[s] for s in SER],
               fontsize=8.5, frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0.01, 0.965))
    fig.suptitle("단차(지그 배경) 외곽 0.5–2 mm 부호 p2pl (R12 대응점; 숫자 = 점 수, 오차막대 = 셀 군집 SE, n<100 생략)",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(OUT / "fig2_step_direction_bars.png", dpi=130)
    plt.close(fig)

    # fig3: 같은 부품 가장자리, 시리즈별 (점 옆 = 그 촬영의 영상 방향)
    names = list(EDGE_NAME.values())
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    for ax, kind, xl, nmin in ((axs[0], "shadow", "위로 뜬 점 비율 (isolated, 1–3 px)", NMIN_SH),
                               (axs[1], "step", "부호 p2pl 평균 0.5–2 mm (mm)", 100)):
        for k, s in enumerate(SER):
            tab = res[f"{kind}_by_edge"][s]
            for i, nm in enumerate(names):
                r = tab[nm]
                if r["n"] < nmin or not np.isfinite(r["mean"]):
                    continue
                yy = i + (k - 1) * 0.25
                se = r["se_cluster"] if np.isfinite(r["se_cluster"]) else 0
                ax.errorbar(r["mean"], yy, xerr=se, fmt="o", ms=6, color=SCOL[s], mec="white", mew=1.0, elinewidth=1.0)
                hh = res["step_height_median_mm_by_edge"][s].get(nm) if kind == "step" else None
                txt = f"{r['img_dir']} (n={r['n']}" + (f", 단차 {hh:.1f} mm)" if hh is not None else ")")
                ax.text(r["mean"] + se + (0.015 if kind == "shadow" else 0.006), yy, txt, va="center", fontsize=7, color=INK2)
        if kind == "step":
            ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(xl, fontsize=9, color=INK2)
        ax.grid(axis="x", color=GRIDC, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2)
    axs[0].set_title("(a) 그림자 경계 부유점", fontsize=11, loc="left", color=INK)
    axs[1].set_title("(b) 단차(지그 배경) 외곽", fontsize=11, loc="left", color=INK)
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=SCOL[s]) for s in SER], labels=[SLAB[s] for s in SER],
               fontsize=8.5, frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0.01, 0.955))
    fig.suptitle("같은 부품 가장자리(W 기준)를 촬영별로 비교 — 점 옆 표기 = 그 촬영에서의 영상 방향, 오차막대 = 셀 군집 SE",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig3_same_edge_by_series.png", dpi=130)
    plt.close(fig)

    # fig4: 부품 지도 (W XZ) — 위: 그림자 부유 비율(2 mm 격자), 아래: 단차 외곽 p2pl(2 mm 격자)
    div = LinearSegmentedColormap.from_list("bgr", ["#1c5cab", "#86b6ef", "#f0efec", "#f19a8f", "#c0312f"])
    seq = LinearSegmentedColormap.from_list("blu", ["#e8f0fb", "#86b6ef", "#2a78d6", "#0d366b"])
    fig, axs = plt.subplots(2, 3, figsize=(16, 12.5))
    for k, s in enumerate(SER):
        d = D[s]
        dpx = np.rint(d["sh_dpx"]).astype(int)
        ms = (dpx >= 1) & (dpx <= 3)
        mt = (d["st_DB"] >= 0.5) & (d["st_DB"] < 2.0) & (d["st_p2s"] <= TAU) & d["st_lrok"]
        for row_, (m, val, cmap, vmin, vmax, lab_) in enumerate(
                ((ms, (d["sh_up"] > TAU).astype(float), seq, 0, 0.8, "위로 뜬 점 비율 (빈 픽셀 1–3 px, 2 mm 격자)"),
                 (mt, d["st_p2pl"].astype(float), div, -0.15, 0.15, "단차 외곽 0.5–2 mm 부호 p2pl 평균 (mm, 2 mm 격자)"))):
            ax = axs[row_, k]
            sub = np.arange(len(d["all_X"]))[::max(1, len(d["all_X"]) // 60000)]
            ax.scatter(d["all_X"][sub], d["all_Z"][sub], s=0.3, c="#d9d8d4", lw=0, rasterized=True)
            X = (d["sh_X"] if row_ == 0 else d["st_X"])[m]
            Zc = (d["sh_Z"] if row_ == 0 else d["st_Z"])[m]
            v = val[m]
            gx, gz = np.floor(X / 2.0).astype(int), np.floor(Zc / 2.0).astype(int)
            uq, inv = np.unique(np.c_[gx, gz], axis=0, return_inverse=True)
            inv = inv.ravel()
            n = np.bincount(inv)
            mv = np.bincount(inv, weights=v) / n
            ok = n >= (3 if s != "v5" else 1)
            sc = ax.scatter(uq[ok, 0] * 2.0 + 1.0, uq[ok, 1] * 2.0 + 1.0,
                            c=mv[ok], s=7, marker="s", cmap=cmap, vmin=vmin, vmax=vmax, lw=0)
            ax.set_aspect("equal")
            ax.set_xlim(-80, 80)
            ax.set_ylim(-90, 90)
            ax.set_xlabel("W X (mm)", fontsize=8, color=INK2)
            ax.set_ylabel("W Z (mm)", fontsize=8, color=INK2)
            ax.tick_params(labelsize=7, colors=INK2)
            # 영상 축 화살표 (W 에서): +u, +v, 그림자 쪽 −u
            ang = D[s]["json"]["axis_angle_deg_in_XZ"]
            for nm_, col_ in (("+u", INK), ("+v", MUTED)):
                a = np.radians(ang[nm_])
                ax.annotate("", xy=(-60 + 14 * np.cos(a), 70 + 14 * np.sin(a)), xytext=(-60, 70),
                            arrowprops=dict(arrowstyle="->", color=col_, lw=1.4))
                ax.text(-60 + 19 * np.cos(a), 70 + 19 * np.sin(a), nm_, fontsize=8, color=col_, ha="center", va="center")
            ax.set_title(f"{SLAB[s]}\n{lab_}", fontsize=9, color=INK)
            if k == 2:
                fig.colorbar(sc, ax=axs[row_, :], fraction=0.02, pad=0.01)
    fig.suptitle("부품 지도 (W XZ, 각 body 를 R12 자세로 CAD 위치에 배치). 화살표 = 그 촬영의 영상 +u/+v 방향 (그림자는 −u 쪽)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(OUT / "fig4_part_map.png", dpi=110)
    plt.close(fig)

    # fig5/fig6: 같은 부품 가장자리의 거리 프로파일 (p2pl, 0.25 mm 구간). fig5 = 측정 실루엣 거리 DB, fig6 = CAD 렌더 실루엣 거리 dC
    edges5 = [(2, "+X"), (3, "+X"), (2, "-X"), (3, "-X"), (2, "+Z"), (1, "+Z")]
    bins = np.arange(0, 4.01, 0.25)
    prof = {}
    for fname, dkey, xlab in (("fig5_step_profiles_same_edge.png", "st_DB", "측정 실루엣 경계 거리 DB (mm)"),
                              ("fig6_step_profiles_same_edge_cadframe.png", "st_dC", "CAD 렌더 실루엣 경계 거리 dC (mm)")):
        fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
        pf = {}
        for ax, (b, wd) in zip(axs.ravel(), edges5):
            nm = EDGE_NAME[(b, wd)]
            pf[nm] = {}
            for s in SER:
                d = D[s]
                wdd = np.array([d["amap"][x] for x in d["st_dir"]])
                sel = (d["st_body"] == b) & (wdd == wd)
                m = sel & (d["st_p2s"] <= TAU) & d["st_lrok"]
                inv = {v: k for k, v in d["amap"].items()}
                cid = _cid(d["st_body"], d["st_X"], d["st_Z"])
                xs_, ys_, ns_, ses_ = [], [], [], []
                for lo, hi in zip(bins[:-1], bins[1:]):
                    mm = m & (d[dkey] >= lo) & (d[dkey] < hi)
                    if mm.sum() >= (15 if s != "v5" else 5):
                        mean_, se_, _ = cl_mean(d["st_p2pl"][mm], cid[mm])
                        xs_.append((lo + hi) / 2)
                        ys_.append(mean_)
                        ses_.append(se_)
                        ns_.append(int(mm.sum()))
                pk = m & (d["st_DB"] >= 0.75) & (d["st_DB"] < 1.25)
                pkm, pks, pkc = cl_mean(d["st_p2pl"][pk], cid[pk])
                band = sel & (d["st_DB"] < 2.0)
                okb = band & d["st_lrok"] & (d["st_p2s"] <= TAU)
                pf[nm][s] = dict(img_dir=inv[wd], dist_mid=xs_, p2pl_mean=ys_, se_cluster=ses_, n=ns_,
                                 DB_0p75_1p25=dict(n=int(pk.sum()), mean=pkm, se_cluster=pks, n_cells=pkc),
                                 silhouette_offset_median_mm=float(np.median(d["st_dC"][okb] - d["st_DB"][okb])) if okb.sum() >= 20 else np.nan,
                                 label_render_mismatch_frac_lt2mm=float(np.mean(~d["st_lrok"][band])) if band.sum() >= 20 else np.nan)
                if xs_:
                    ax.plot(xs_, ys_, "-o", color=SCOL[s], lw=2, ms=4, label=f"{s} ({inv[wd]}, n={sum(ns_)})")
            ax.axhline(0, color=MUTED, lw=0.8)
            ax.axvspan(0.5, 2.0, color="#f0efec", zorder=0)
            ax.set_title(nm, fontsize=10, color=INK, loc="left")
            ax.set_xlabel(xlab, fontsize=8, color=INK2)
            ax.legend(fontsize=7.5, frameon=False)
            style(ax)
        axs[0, 0].set_ylabel("부호 p2pl 평균 (mm)", fontsize=9, color=INK2)
        axs[1, 0].set_ylabel("부호 p2pl 평균 (mm)", fontsize=9, color=INK2)
        fig.suptitle(f"단차(지그 배경) 경계로부터의 부호 p2pl 프로파일, 같은 부품 가장자리 — x = {xlab} "
                     "(회색 띠 = 0.5–2 mm, 범례 = 그 촬영의 영상 방향)", fontsize=10.5, color=INK, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(OUT / fname, dpi=130)
        plt.close(fig)
        prof[dkey] = pf
    # 같은 가장자리 프로파일의 촬영 간 상관 (공통 0.25 mm 구간, 두 기준틀)
    pc = {}
    for dkey, pf in prof.items():
        o = {}
        for nm, v in pf.items():
            for a_, b_ in (("v4", "v6"), ("v4", "v5"), ("v5", "v6")):
                xa, xb = v[a_]["dist_mid"], v[b_]["dist_mid"]
                com = sorted(set(xa) & set(xb))
                if len(com) >= 5:
                    ya = np.array([v[a_]["p2pl_mean"][xa.index(x)] for x in com])
                    yb = np.array([v[b_]["p2pl_mean"][xb.index(x)] for x in com])
                    o[f"{nm}|{a_}-{b_}"] = dict(n_bins=len(com), r=float(np.corrcoef(ya, yb)[0, 1]),
                                                rms_diff=float(np.sqrt(np.mean((ya - yb) ** 2))),
                                                img_dirs=f"{v[a_]['img_dir']}/{v[b_]['img_dir']}")
        pc[dkey] = o
    res["step_profile_correlation"] = pc
    res["step_profiles_same_edge"] = prof
    save_json(res, OUT / "compare.json")
    log("figures saved")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "series"
    if cmd == "series":
        series()
    elif cmd == "compare":
        compare()
    else:
        raise SystemExit(cmd)


if __name__ == "__main__":
    main()
