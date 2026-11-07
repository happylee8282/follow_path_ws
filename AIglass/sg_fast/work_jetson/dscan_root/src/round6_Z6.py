"""F007 round6 / Z6: 픽셀 격자 실루엣의 매끄러운 sub-pixel 윤곽선 추정 + 윤곽선 구속 정합 (평가 불변).

사용자 요청: 템플 옆 테두리가 카메라 픽셀 격자에서 계단·작은 결측 점으로 들쭉날쭉한데, 보간/전처리로 매끄럽게 이을 수 없나?
가설: 실루엣 테두리는 픽셀 양자화(±0.5 px ≈ ±0.1 mm)와 결측 점 때문에 들쭉날쭉하지만, 테두리를 따라 강건 평활
      스플라인으로 맞추면 sub-pixel(≈0.01 mm 급) 윤곽선이 된다. point-to-plane 은 윗면 위주라 측면(x/z_W) 위치·템플
      길이 방향 미끄럼 구속이 약하다(부트스트랩 테두리 위치 퍼짐 0.2–0.4 mm). 깊이 불연속(지그보다 훨씬 위) 테두리의
      매끄러운 윤곽선과 CAD 실루엣(카메라 광선 투영)의 2D 거리를 적합 항으로 더하면 측면 위치가 고정되어
      테두리(rim) 위치 정확도가 좋아지고, 고정 평가 지표도 나빠지지 않는다(또는 개선된다).
방법:
  1) contour: body b 라벨 픽셀 마스크의 marching-squares 경계(contourpy, 레벨 0.5 = 인접 픽셀 중점)를 꼭짓점별로
     바깥 픽셀 종류로 분류: far(측정 픽셀, 깊이 +3 mm 초과 = 깊이 불연속), miss(결측 = 그림자/구멍 경계), near(접촉·기울기).
     닫힌 고리별로 가우시안 기준 곡선 → 법선 오프셋 e(s) 에 주기 3차 P-spline(매듭 KNOT_PX, 2차 차분 벌점) 을
     Tukey IRLS(c=4.685σ_MAD) 로 맞춤 (miss 꼭짓점 사전 가중 W_MISS=0.1 → 테두리의 점 결측(speck)을 건너 이음) → 매끄러운 윤곽선 C(s) = C0(s) + ê(s) n0(s). 들쭉날쭉함 = 원 꼭짓점 오프셋의
     곡선 주위 표준편차, 불확도 = 샌드위치 공분산의 점별 표준편차.
     정합용 표본 = far 꼭짓점(±4 이웃 중 ≥7/9 far, Tukey 가중 > 0.5) 위치의 매끄러운 윤곽선 점.
     표본 split = 안쪽 픽셀 측정점의 고정 split. 평가/정합 표본 집합은 R12 자세에서 CAD 위상 게이트
     (안쪽 광선이 지그에 가리지 않음 ∧ 바깥 광선이 지그 상 >= 3 mm 아래 또는 미적중)로 한 번 고정.
  2) CAD 실루엣: 표본마다 관측 법선 방향 선 위에서 카메라 광선(6차 다항 (col,row)->(u,v), Z3 와 같은 모형)을 body CAD 에
     raycast 해 '적중→미적중' 전환을 0.25 px 격자 + 이분법(12 회)으로 찾음 → 부호 거리 s*(px, + = CAD 가 바깥),
     mm 환산 = s*·pitch·z. 접점(contour generator) X 의 1차 근사로 자세 Jacobian [a×X, −a] (a = R[n_u, n_v, −(n·uv)]).
  3) 강체: R12 자세에서 시작, R12 와 같은 p2pl Tukey 0.3 + 윤곽선 항 λ·mean(w_c r_c²) (Tukey 0.3 mm) + body 별
     윤곽선 두께 편향 δ_b(관측 실루엣 비대/수축·제조 폭 공차 흡수, 장애 모수). dev 점 + dev 윤곽 표본만 사용.
     λ ∈ LAMS 를 body 별로, dev 만으로 선택 (사전 선언): dev 절단 이차 손실 증가 <= 1 % (λ=0 대비) 인 후보 중
     dev 윤곽선 RMS(δ 보정) 최소. val 은 선택에 사용하지 않음. (첫 실행 Z6_R_contour_rigid 는 λ 격자 {0,.1,.3,1,3} —
     TEMPLE_R 에 허용 후보가 λ=0 뿐이라 격자를 {.01,.03} 로 세분해 Z6_R_contour_rigid_fine 로 다시 기록.
     λ=0 선택 body 는 R12 변환 그대로.)
  4) 비강체: Y3 body 별 선택 cfg (FFD3D) 의 데이터항 + 같은 λ 의 윤곽선 잔차 행 (변형 메쉬 위 접점의 rest 좌표 basis).
     δ_b 는 강체 단계 값 고정. 시작점: Z6 강체 자세 + Y3 변형 계수(u, Y3 변형 정점에서 최소제곱 복원; 시간 절약용 초기값).
     λ=0 body 는 자세(R12)·적합이 Y3 와 같은 계산이므로 Y3 변형을 그대로 사용.
  5) 평가: expt.record (guided1.0 PCD, 고정 평가 집합, 원본 PCD 지표 자동). 평가 점은 바꾸지 않음.
     추가 보고: 윤곽선 위치 정확도 (dev/val 표본, mm), R12/Y3 대비 전·후, rim 위치(카메라 좌표의 CAD rim 점) 변화.
산출: results/f007_round5/Z6/

사용 (src 에서): SG_SERIES=v3 SG_PCD_FILTER=guided1.0 SG_RIGID_INIT=R12_piecewise_tukey_multistart \
      ../.venv/bin/python round6_Z6.py [contour|rigid|nonrigid|report|all]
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
OUT = ROOT / "results" / "f007_round5" / "Z6"
PIXGRID = ROOT / "results" / "f007_diag" / "spectral" / "pixel_grid.npz"
Y3SEL = ROOT / "results" / "f007_round4" / "Y3" / "selection.json"
Y3EXP = "Y3_perbody_devsel_trunc"
Y5EXP = "Y5_combined_perbody_cfgobj"
H_IMG, W_IMG = 747, 1032
PITCH_RAD = 4.016e-4
BODY_IDS = (1, 2, 3, 4, 5)

DZ_FAR = 3.0          # mm: 바깥 픽셀이 이만큼 더 멀면 깊이 불연속(far)
MIN_LOOP = 60         # 꼭짓점: 이보다 짧은 고리(내부 점 결측)는 윤곽선으로 쓰지 않음
KNOT_PX = 4.0         # P-spline 매듭 간격 (px)
PEN = 2.0             # 2차 차분 벌점
SIG_FLOOR = 0.15      # px: 강건 척도 하한
W_MISS = 0.1          # 결측 경계(miss) 꼭짓점 사전 가중
FAR_WIN, FAR_MIN = 4, 7
SEARCH_PX, STEP_PX, NBIS = 4.0, 0.25, 12
EVAL_SEARCH_PX = 8.0
TAU = 0.3
KC = 0.3              # 윤곽선 Tukey (mm)
LAMS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
LOSS_TOL = 0.01
SCHED_R = ((0.75, 30), (0.5, 150))
CONV_DISP, CONV_WIN = 1e-3, 5
# 비강체 (Y3 와 동일)
SCHED_NR = ((0.75, 15), (0.5, 45))
MU = 0.05
LAM0 = 1e-6


# ============================================================================ 픽셀 격자 / 광선
def _feats(c, r, deg=6):
    u = (np.asarray(c, float) - 516.0) / 516.0
    v = (np.asarray(r, float) - 373.0) / 373.0
    return np.stack([u ** i * v ** j for i in range(deg + 1) for j in range(deg + 1 - i)], 1)


def load_grid():
    from common import load_pcd, load_points
    from evaluate import load_sets
    P = load_points()
    P0 = load_pcd()
    S = load_sets()
    g = np.load(PIXGRID)
    row, col = g["row"].astype(np.int64), g["col"].astype(np.int64)
    A = _feats(col, row)
    ca = np.linalg.lstsq(A, P0[:, 0] / P0[:, 2], rcond=None)[0]
    cb = np.linalg.lstsq(A, P0[:, 1] / P0[:, 2], rcond=None)[0]
    res = np.r_[np.abs(A @ ca - P0[:, 0] / P0[:, 2]), np.abs(A @ cb - P0[:, 1] / P0[:, 2])]
    lab = np.full((H_IMG, W_IMG), -9, np.int16); lab[row, col] = S["label"]
    Z = np.full((H_IMG, W_IMG), np.nan); Z[row, col] = P[:, 2]
    pid = np.full((H_IMG, W_IMG), -1, np.int64); pid[row, col] = np.arange(len(P))
    return dict(P=P, S=S, row=row, col=col, ca=ca, cb=cb, lab=lab, Z=Z, pid=pid,
                ray_fit=dict(deg=6, max_abs_rad=float(res.max()), p99_abs_rad=float(np.percentile(res, 99))))


def uv_of(G, c, r):
    A = _feats(c, r)
    return np.c_[A @ G["ca"], A @ G["cb"]]


def uv_jac(G, c, r, h=0.01):
    du_dc = (uv_of(G, c + h, r) - uv_of(G, c - h, r)) / (2 * h)
    du_dr = (uv_of(G, c, r + h) - uv_of(G, c, r - h)) / (2 * h)
    return du_dc, du_dr   # (n,2) each: d(u,v)/dcol, d(u,v)/drow


# ============================================================================ 1) 윤곽선 추출 + 강건 평활 스플라인
def _pspline_periodic(s, e, L, w0=None):
    K = max(8, int(round(L / KNOT_PX)))
    d = L / K
    sk = np.arange(K) * d
    t = ((s[:, None] - sk[None, :] + L / 2) % L - L / 2) / d
    a = np.abs(t)
    B = np.where(a < 1, (4 - 6 * a ** 2 + 3 * a ** 3) / 6, np.where(a < 2, (2 - a) ** 3 / 6, 0.0))
    I = np.eye(K)
    D = I - 2 * np.roll(I, 1, 1) + np.roll(I, 2, 1)
    Pm = PEN * D.T @ D
    w = np.ones(len(e)) if w0 is None else w0.copy()
    for _ in range(8):
        Am = (B.T * w) @ B + Pm
        c = np.linalg.solve(Am, (B.T * w) @ e)
        res = e - B @ c
        inl = w > 0
        sig = max(1.4826 * np.median(np.abs(res[inl] - np.median(res[inl]))), SIG_FLOOR)
        w_new = np.where(np.abs(res) < 4.685 * sig, (1 - (res / (4.685 * sig)) ** 2) ** 2, 0.0)
        if w0 is not None:
            w_new = w_new * w0
        if np.allclose(w_new, w, atol=1e-4):
            w = w_new
            break
        w = w_new
    Am = (B.T * w) @ B + Pm
    c = np.linalg.solve(Am, (B.T * w) @ e)
    fit = B @ c
    res = e - fit
    inl = w > 0
    sig = float(np.sqrt(np.sum(w * res ** 2) / max(np.sum(w), 1)))
    Sm = B @ np.linalg.solve(Am, (B.T * w))         # smoother matrix (n×n)
    sd = sig * np.sqrt(np.sum(Sm ** 2, 1))
    edf = float(np.trace(Sm))
    return fit, res, w, sd, dict(K=K, sigma_px=sig, edf=edf, n_rejected=int((~inl).sum()))


def extract_contours(G):
    import contourpy
    from scipy.ndimage import gaussian_filter1d
    lab, Z, pid, S = G["lab"], G["Z"], G["pid"], G["S"]
    rows = []
    loops_meta = []
    for b in BODY_IDS:
        M = (lab == b)
        gen = contourpy.contour_generator(z=M.astype(float), line_type="Separate")
        lines = gen.lines(0.5)
        for li, L_ in enumerate(lines):
            xy = np.asarray(L_, float)
            if np.allclose(xy[0], xy[-1]):
                xy = xy[:-1]
            else:
                continue          # 열린 선(영상 경계) 없음
            if len(xy) < MIN_LOOP:
                continue
            # 꼭짓점의 픽셀 쌍
            fx = xy[:, 0] - np.floor(xy[:, 0])
            horiz = np.abs(fx - 0.5) < 1e-6
            c1 = np.where(horiz, np.floor(xy[:, 0]), np.round(xy[:, 0])).astype(int)
            r1 = np.where(horiz, np.round(xy[:, 1]), np.floor(xy[:, 1])).astype(int)
            c2 = np.where(horiz, c1 + 1, c1); r2 = np.where(horiz, r1, r1 + 1)
            in1 = lab[r1, c1] == b
            ci, ri = np.where(in1, c1, c2), np.where(in1, r1, r2)
            co, ro = np.where(in1, c2, c1), np.where(in1, r2, r1)
            assert np.all(lab[ri, ci] == b) and np.all(lab[ro, co] != b)
            lo = lab[ro, co]
            dz = Z[ro, co] - Z[ri, ci]
            typ = np.where(lo == -9, 1, np.where(dz > DZ_FAR, 0, 2))   # 0 far, 1 miss, 2 near
            dio = np.c_[co - ci, ro - ri].astype(float)               # 안→밖 (px)
            # 기준 곡선 (가우시안) 과 법선
            C0 = gaussian_filter1d(xy, 6.0, axis=0, mode="wrap")
            tg = np.roll(C0, -1, 0) - np.roll(C0, 1, 0)
            tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-12
            n0 = np.c_[tg[:, 1], -tg[:, 0]]
            if np.mean((n0 * dio).sum(1)) < 0:
                n0 = -n0
            seg = np.linalg.norm(np.roll(C0, -1, 0) - C0, axis=1)
            s = np.r_[0, np.cumsum(seg)[:-1]]
            Lp = float(seg.sum())
            e = ((xy - C0) * n0).sum(1)
            w0 = np.where(typ == 1, W_MISS, 1.0)           # 결측 경계 꼭짓점은 사전 가중 낮춤 → 점 결측(speck) 을 건너 이음
            fit, res, w, sd, info = _pspline_periodic(s, e, Lp, w0)
            w = np.where(w0 > 0, w / w0, 0.0)              # 보고용: 강건(Tukey) 가중만
            Cs = C0 + fit[:, None] * n0
            # 매끄러운 곡선의 법선 (재계산)
            tg2 = np.roll(Cs, -1, 0) - np.roll(Cs, 1, 0)
            tg2 /= np.linalg.norm(tg2, axis=1, keepdims=True) + 1e-12
            ns = np.c_[tg2[:, 1], -tg2[:, 0]]
            ns *= np.sign((ns * n0).sum(1))[:, None]
            far = typ == 0
            k = np.arange(-FAR_WIN, FAR_WIN + 1)
            nfar = np.sum(far[(np.arange(len(far))[:, None] + k[None, :]) % len(far)], 1)
            pidx = pid[ri, ci]
            use = far & (nfar >= FAR_MIN) & (w > 0.5)
            lid = len(loops_meta)
            loops_meta.append(dict(body=b, loop=li, n=len(xy), length_px=Lp, **info,
                                   frac_far=float(far.mean()), frac_miss=float((typ == 1).mean()),
                                   frac_near=float((typ == 2).mean()), n_use=int(use.sum())))
            rows.append(dict(body=np.full(len(xy), b, np.int8), loop=np.full(len(xy), lid, np.int32), xy=xy, typ=typ.astype(np.int8),
                             C=Cs, n=ns, res=res, w=w, sd=sd, s=s, pid=pidx, z=G["P"][pidx, 2], split=S["split"][pidx],
                             valid=S["valid"][pidx], use=use))
    cat = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return cat, loops_meta


# ============================================================================ 2) CAD 실루엣 탐색
def _cast(scene_o3d, O, D):
    import open3d as o3d
    r = scene_o3d.cast_rays(o3d.core.Tensor(np.c_[O, D].astype(np.float32)))
    t = r["t_hit"].numpy().astype(np.float64)
    return dict(t=t, hit=np.isfinite(t), prim=r["primitive_ids"].numpy().astype(np.int64),
                uv=r["primitive_uvs"].numpy().astype(np.float64))


def cad_contour(scene_o3d, T, uv, nuv, smax=SEARCH_PX, step=STEP_PX, nbis=NBIS):
    """uv: (n,2) 관측 윤곽 표본 (정규화 좌표), nuv: (n,2) 바깥 단위법선 (uv 평면).
    반환: s(px, + = CAD 실루엣이 관측보다 바깥), X(W, 안쪽 grazing 적중점), ok, uv_star, t(깊이), prim, bary."""
    R, c = T[:3, :3], T[:3, 3]
    n = len(uv)
    ss = np.arange(-smax, smax + 1e-9, step)
    K = len(ss)
    UV = uv[:, None, :] + (ss[None, :, None] * PITCH_RAD) * nuv[:, None, :]
    Dc = np.c_[UV.reshape(-1, 2), np.ones(n * K)]
    hit = _cast(scene_o3d, np.tile(c, (n * K, 1)), Dc @ R.T)["hit"].reshape(n, K)
    tr = hit[:, :-1] & ~hit[:, 1:]
    mid = 0.5 * (ss[:-1] + ss[1:])
    dist = np.where(tr, np.abs(mid)[None, :], np.inf)
    k = np.argmin(dist, 1)
    ok = np.isfinite(dist[np.arange(n), k])
    lo, hi = ss[k].copy(), ss[k + 1].copy()
    for _ in range(nbis):
        m = 0.5 * (lo + hi)
        Dm = np.c_[uv + (m * PITCH_RAD)[:, None] * nuv, np.ones(n)]
        h = _cast(scene_o3d, np.tile(c, (n, 1)), Dm @ R.T)["hit"]
        lo = np.where(h, m, lo); hi = np.where(h, hi, m)
    uvs = uv + (lo * PITCH_RAD)[:, None] * nuv
    Dl = np.c_[uvs, np.ones(n)]
    r = _cast(scene_o3d, np.tile(c, (n, 1)), Dl @ R.T)
    ok &= r["hit"]
    t = np.where(r["hit"], r["t"], np.nan)
    X = c + (Dl @ R.T) * t[:, None]
    return dict(s=lo, X=X, ok=ok, uv=uvs, t=t, prim=r["prim"], bary=r["uv"], hi=hi)


def contour_rows(T, X, uvs, nuv):
    """r_mm 의 자세 Jacobian 행 [a×X, −a] (T ← exp(ξ)T, ξ=(ω,t)) 와 a (W)."""
    nn = np.c_[nuv, -(nuv * uvs).sum(1)]
    a = nn @ T[:3, :3].T
    return np.c_[np.cross(a, X), -a], a


def samples_uv(G, C):
    return uv_of(G, C[:, 0], C[:, 1])


def normals_uv(G, C, npx):
    dc, dr = uv_jac(G, C[:, 0], C[:, 1])
    tpx = np.c_[-npx[:, 1], npx[:, 0]]
    tuv = dc * tpx[:, [0]] + dr * tpx[:, [1]]
    nuv = np.c_[tuv[:, 1], -tuv[:, 0]]
    nref = dc * npx[:, [0]] + dr * npx[:, [1]]
    nuv *= np.sign((nuv * nref).sum(1))[:, None]
    return nuv / np.linalg.norm(nuv, axis=1, keepdims=True)


# ============================================================================ contour 단계
def run_contour():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cad_io import load_cached
    from scene import CAD_CACHE, CadScene
    from segment import BODIES
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    t0 = time.time()
    G = load_grid()
    cat, loops = extract_contours(G)
    uv = samples_uv(G, cat["C"])
    nuv = normals_uv(G, cat["C"], cat["n"])
    # CAD 위상 게이트 (R12 자세) — 표본 집합을 한 번 고정
    from expt import EXP_DIR
    PARTS = load_cached(CAD_CACHE)
    JIG = CadScene(PARTS, groups=("jig", "magnet"))
    S = G["S"]
    Tz = np.load(EXP_DIR / RIGID / "transforms.npz")
    gate = np.zeros(len(uv), bool)
    s_r12 = np.full(len(uv), np.nan)
    for b in BODY_IDS:
        m = (cat["body"] == b) & cat["use"]
        if not m.any():
            continue
        sc = CadScene(PARTS, groups=("product",), names=BODIES[b][1])
        Tb = Tz[f"T_WC_body{b}"]
        cc = cad_contour(sc.scene, Tb, uv[m], nuv[m], smax=EVAL_SEARCH_PX)
        # 안쪽(적중) 광선이 지그에 가리는지 / 바깥 광선의 지그 깊이 (지그는 T_jig 자세)
        Tj = S["T_jig"]
        Din = np.c_[cc["uv"], np.ones(m.sum())]
        Dout = np.c_[uv[m] + ((cc["hi"] + 0.5) * PITCH_RAD)[:, None] * nuv[m], np.ones(m.sum())]
        rin = _cast(JIG.scene, np.tile(Tj[:3, 3], (m.sum(), 1)), Din @ Tj[:3, :3].T)
        rout = _cast(JIG.scene, np.tile(Tj[:3, 3], (m.sum(), 1)), Dout @ Tj[:3, :3].T)
        occl = rin["hit"] & (rin["t"] < cc["t"] - 0.3)
        far_ok = ~rout["hit"] | (rout["t"] > cc["t"] + DZ_FAR)
        g_ = cc["ok"] & ~occl & far_ok
        gate[np.nonzero(m)[0]] = g_
        s_r12[np.nonzero(m)[0]] = np.where(cc["ok"], cc["s"], np.nan)
    cat["gate"] = gate
    cat["uv"] = uv; cat["nuv"] = nuv
    cat["s_r12"] = s_r12
    np.savez_compressed(OUT / "contours.npz", **cat)
    # 통계
    mmpx = PITCH_RAD * cat["z"]
    summ = {}
    for b in BODY_IDS:
        mb = cat["body"] == b
        st = {}
        for tn, tv in (("all", None), ("far", 0), ("miss", 1), ("near", 2)):
            m = mb if tv is None else mb & (cat["typ"] == tv)
            if not m.any():
                continue
            r = cat["res"][m]; w = cat["w"][m]
            st[tn] = dict(n=int(m.sum()), raw_offset_std_px=float(np.std(r)), raw_offset_std_mm=float(np.std(r * mmpx[m])),
                          inlier_offset_std_px=float(np.std(r[w > 0])) if (w > 0).any() else None,
                          rejected_frac=float(np.mean(w == 0)),
                          curve_sd_px_median=float(np.median(cat["sd"][m])), curve_sd_mm_median=float(np.median(cat["sd"][m] * mmpx[m])))
        u = mb & cat["use"]; gte = u & cat["gate"]
        st["registration_samples"] = dict(use=int(u.sum()), gated=int(gte.sum()), dev=int((gte & (cat["split"] == 0)).sum()),
                                          val=int((gte & (cat["split"] == 1)).sum()),
                                          r12_contour_mm_mean=float(np.nanmean((s_r12 * mmpx)[gte])) if gte.any() else None,
                                          r12_contour_mm_rms=float(np.sqrt(np.nanmean(((s_r12 * mmpx)[gte]) ** 2))) if gte.any() else None)
        summ[BODIES[b][0]] = st
    doc = dict(params=dict(DZ_FAR=DZ_FAR, MIN_LOOP=MIN_LOOP, KNOT_PX=KNOT_PX, PEN=PEN, SIG_FLOOR=SIG_FLOOR, FAR_WIN=FAR_WIN,
                           FAR_MIN=FAR_MIN, mm_per_px_median=float(np.median(mmpx))),
               ray_fit=G["ray_fit"], loops=loops, summary=summ, time_s=time.time() - t0)
    (OUT / "contour_report.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(summ, indent=1, ensure_ascii=False, default=float)[:4000])
    _plot_contours(G, cat, plt)
    print(f"[contour] done {time.time() - t0:.0f}s")


def _plot_contours(G, cat, plt):
    from matplotlib.colors import ListedColormap
    lab, Z = G["lab"], G["Z"]
    img = np.zeros(lab.shape, np.int8)                     # 0 지그(측정)
    img[lab == -9] = 1                                     # 결측
    img[lab >= 1] = 2                                      # 제품
    cmap = ListedColormap(["#f2f2f2", "#e0002a", "#9a9a9a"])
    tcol = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c"}
    tname = {0: "far(깊이 불연속)", 1: "miss(결측 경계)", 2: "near(접촉/기울기)"}

    def panel(ax, b, c0, c1, r0, r1, title):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=2, interpolation="nearest", extent=(-0.5, W_IMG - 0.5, H_IMG - 0.5, -0.5))
        m = (cat["body"] == b) & (cat["xy"][:, 0] >= c0) & (cat["xy"][:, 0] <= c1) & (cat["xy"][:, 1] >= r0) & (cat["xy"][:, 1] <= r1)
        for tv in (0, 1, 2):
            mm = m & (cat["typ"] == tv)
            ax.scatter(cat["xy"][mm, 0], cat["xy"][mm, 1], s=9, c=tcol[tv], marker="s", label=f"원 경계 꼭짓점: {tname[tv]}", zorder=3)
        rej = m & (cat["w"] == 0)
        ax.scatter(cat["xy"][rej, 0], cat["xy"][rej, 1], s=40, facecolors="none", edgecolors="k", lw=0.8, label="강건 적합 제외(이상)", zorder=4)
        for lid in np.unique(cat["loop"][m]):
            ml = cat["loop"] == lid
            C = cat["C"][ml]
            C = np.r_[C, C[:1]]
            ax.plot(C[:, 0], C[:, 1], "-", c="#7b00d4", lw=1.6, label="매끄러운 sub-pixel 윤곽선" if lid == np.unique(cat["loop"][m])[0] else None, zorder=5)
        us = m & cat["use"] & cat["gate"]
        ax.scatter(cat["C"][us, 0], cat["C"][us, 1], s=4, c="#111111", zorder=6, label="정합용 표본(far, 게이트 통과)")
        ax.set_xlim(c0, c1); ax.set_ylim(r1, r0); ax.set_aspect("equal")
        ax.set_title(title, fontsize=11); ax.set_xlabel("col (px)"); ax.set_ylabel("row (px)")

    fig, axs = plt.subplots(3, 2, figsize=(22, 20))
    # 템플별 개관 + 확대
    for j, b in enumerate((2, 3)):
        mb = cat["body"] == b
        c0, c1 = cat["xy"][mb, 0].min() - 5, cat["xy"][mb, 0].max() + 5
        r0, r1 = cat["xy"][mb, 1].min() - 5, cat["xy"][mb, 1].max() + 5
        panel(axs[0, j], b, c0, c1, r0, r1, f"{'TEMPLE_L' if b == 2 else 'TEMPLE_R'} 전체 (회색 제품, 빨강 결측, 연회색 지그)")
        # 확대 2 곳: 길이 방향 1/3, 2/3 지점의 위/아래 측면
        for k, frac in enumerate((0.35, 0.7)):
            cc = c0 + frac * (c1 - c0)
            mm = mb & (np.abs(cat["xy"][:, 0] - cc) < 40)
            rr0, rr1 = cat["xy"][mm, 1].min() - 4, cat["xy"][mm, 1].max() + 4
            panel(axs[1 + k, j], b, cc - 40, cc + 40, rr0, rr1, f"확대 col {cc - 40:.0f}–{cc + 40:.0f}")
    h, l = axs[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=11)
    fig.suptitle("Z6: 픽셀 격자 실루엣 경계(계단·결측) → 강건 P-spline 매끄러운 sub-pixel 윤곽선 (템플)", fontsize=15)
    plt.tight_layout(rect=(0, 0.04, 1, 0.97))
    plt.savefig(OUT / "temple_contours.png", dpi=80); plt.close()
    # 원 픽셀 스케일 확대 1장 (사용자 크롭과 유사)
    fig, axs = plt.subplots(1, 2, figsize=(22, 8))
    for j, b in enumerate((2, 3)):
        mb = cat["body"] == b
        cmid = np.median(cat["xy"][mb, 0])
        mm = mb & (np.abs(cat["xy"][:, 0] - cmid) < 25)
        side = cat["xy"][mm, 1]
        r_lo = side.min()
        panel(axs[j], b, cmid - 25, cmid + 25, r_lo - 6, r_lo + 14, f"{'TEMPLE_L' if b == 2 else 'TEMPLE_R'} 측면 테두리 확대 (1 px ≈ 0.2 mm)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=11)
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    plt.savefig(OUT / "temple_edge_zoom.png", dpi=90); plt.close()


# ============================================================================ 3) 강체 + 윤곽선
_W = {}


def _init_worker():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from expt import EXP_DIR
    from rigid_experiments import BSC, DEV, LAB, P, SETS
    Tz = np.load(EXP_DIR / RIGID / "transforms.npz")
    C = dict(np.load(OUT / "contours.npz"))
    _W.update(P=P, BSC=BSC, DEV=DEV, LAB=LAB, SETS=SETS, C=C, T12={b: Tz[f"T_WC_body{b}"] for b in BODY_IDS})


def _csel(C, b, split):
    m = (C["body"] == b) & C["use"] & C["gate"]
    if split is not None:
        m &= C["split"] == split
    return np.nonzero(m)[0]


def contour_resid(scene_o3d, T, C, idx, delta=0.0, smax=SEARCH_PX):
    cc = cad_contour(scene_o3d, T, C["uv"][idx], C["nuv"][idx], smax=smax)
    mmpx = PITCH_RAD * np.where(np.isfinite(cc["t"]), cc["t"], C["z"][idx])
    r = cc["s"] * mmpx + delta
    return r, cc


def _tukey(r, k):
    a = np.abs(r)
    return np.where(a <= k, (1 - (a / k) ** 2) ** 2, 0.0)


def rigid_fit(b, lam, T0=None, sched=SCHED_R):
    from icp import _se3
    from scene import transform
    P, BSC, DEV, LAB, C = _W["P"], _W["BSC"], _W["DEV"], _W["LAB"], _W["C"]
    idx = DEV[LAB[DEV] == b]
    cidx = _csel(C, b, 0)
    sc = BSC[b]
    T = (_W["T12"][b] if T0 is None else T0).copy()
    delta = 0.0
    hist, conv, t0 = [], False, time.time()
    Pb = P[idx]
    for dm, its in sched:
        conv, small = False, 0
        for it in range(its):
            X = transform(T, Pb)
            q = sc.closest(X)
            r = q["p2pl"]; m = q["dist"] < dm
            w = _tukey(r[m], TAU)
            A = np.c_[np.cross(X[m], q["n"][m]), q["n"][m], np.zeros(m.sum())]
            Np = max(m.sum(), 1)
            H = (A * w[:, None]).T @ A / Np
            g = (A * w[:, None]).T @ (-r[m]) / Np
            nc = 0
            if lam > 0 and len(cidx):
                rc, cc = contour_resid(sc.scene, T, C, cidx, delta)
                ok = cc["ok"]
                J, _ = contour_rows(T, cc["X"][ok], cc["uv"][ok], C["nuv"][cidx][ok])
                J = np.c_[J, np.ones(ok.sum())]
                wc = _tukey(rc[ok], KC)
                nc = max(int(ok.sum()), 1)
                H += lam * (J * wc[:, None]).T @ J / nc
                g += lam * (J * wc[:, None]).T @ (-rc[ok]) / nc
            if lam == 0 or nc == 0:
                H[6, 6] = 1.0
            xi = np.linalg.solve(H + 1e-12 * np.eye(7), g)
            dT = _se3(xi[:6])
            T = dT @ T
            delta += xi[6]
            disp = float(np.sqrt(np.mean(np.sum((X @ dT[:3, :3].T + dT[:3, 3] - X) ** 2, 1))))
            hist.append(dict(d_max=dm, it=it, n_corr=int(m.sum()), rmse=float(np.sqrt(np.mean(r[m] ** 2))), disp_rms=disp,
                             n_contour=nc, delta=delta))
            small = small + 1 if disp < CONV_DISP else 0
            if small >= CONV_WIN:
                conv = True
                break
    return T, delta, dict(converged=conv, iterations=len(hist), final=hist[-1], time_s=time.time() - t0, history=hist)


def dev_scores(b, T, delta):
    """dev 전용: 절단 이차 손실(R12/Y3 와 같은 정의) + dev 윤곽선 잔차 (δ 포함/미포함)."""
    from scene import transform
    P, BSC, DEV, LAB, C = _W["P"], _W["BSC"], _W["DEV"], _W["LAB"], _W["C"]
    idx = DEV[LAB[DEV] == b]
    q = BSC[b].closest(transform(T, P[idx]))
    e2 = np.where(q["dist"] <= TAU, q["p2pl"] ** 2, TAU ** 2)
    out = dict(dev_loss=float(np.mean(e2)))
    cidx = _csel(C, b, 0)
    if len(cidx):
        rc, cc = contour_resid(BSC[b].scene, T, C, cidx, 0.0, smax=EVAL_SEARCH_PX)
        ok = cc["ok"]
        out.update(dev_contour_n=int(ok.sum()), dev_contour_mean=float(rc[ok].mean()), dev_contour_rms=float(np.sqrt(np.mean(rc[ok] ** 2))),
                   dev_contour_rms_minus_delta=float(np.sqrt(np.mean((rc[ok] + delta) ** 2))))
    return out


def _contour_key(b):
    """캐시 검증용: body b 의 dev 윤곽 표본(인덱스·uv·법선·깊이) 해시. contours.npz 가 바뀌면 캐시 무효."""
    import hashlib
    C = _W["C"]
    idx = _csel(C, b, 0)
    h = hashlib.sha1(idx.astype(np.int64).tobytes())
    for k in ("uv", "nuv", "z"):
        h.update(np.ascontiguousarray(C[k][idx], np.float64).tobytes())
    return h.hexdigest()[:16]


def _rigid_task(task):
    b, lam = task
    f = OUT / "rigid_grid" / f"b{b}_lam{lam}.npz"
    key = _contour_key(b)
    if f.exists():
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if meta.get("contour_key") == key:      # 재개(resume) 시: 같은 윤곽 표본으로 계산된 캐시만 재사용
            return meta, z["T"]
    T, delta, info = rigid_fit(b, lam)
    sc = dev_scores(b, T, delta)
    from icp import pose_diff
    rot, tr = pose_diff(_W["T12"][b], T)
    meta = dict(body=b, lam=lam, delta=delta, converged=info["converged"], iterations=info["iterations"], time_s=info["time_s"],
                final=info["final"], dev=sc, dpose_vs_R12=dict(rot_deg=rot, trans_mm=tr), contour_key=key)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, T=T, meta=json.dumps(meta, default=float))
    (f.with_suffix(".history.json")).write_text(json.dumps(info["history"], default=float))
    print(f"[rigid] b{b} lam={lam} conv={info['converged']} it={info['iterations']} delta={delta:+.4f} dev_loss={sc['dev_loss']:.6f} "
          f"cont_rms={sc.get('dev_contour_rms', float('nan')):.4f} t={info['time_s']:.0f}s", flush=True)
    return meta, T


def run_rigid(nproc=5):
    from segment import BODIES
    tasks = [(b, lam) for lam in LAMS for b in BODY_IDS]
    ctx = mp.get_context("spawn")
    with ctx.Pool(nproc, initializer=_init_worker) as pool:
        outs = pool.map(_rigid_task, tasks, chunksize=1)
    G = {}
    for meta, T in outs:
        G.setdefault(meta["body"], {})[meta["lam"]] = (meta, T)
    sel = {}
    for b in BODY_IDS:
        base = G[b][0.0][0]["dev"]
        ok = [lam for lam in LAMS if G[b][lam][0]["converged"] and G[b][lam][0]["dev"]["dev_loss"] <= (1 + LOSS_TOL) * base["dev_loss"]]
        if "dev_contour_rms" in base:
            lam_s = min(ok, key=lambda l: G[b][l][0]["dev"]["dev_contour_rms_minus_delta"] if l > 0 else G[b][l][0]["dev"]["dev_contour_rms"])
        else:
            lam_s = 0.0
        sel[b] = lam_s
        print(f"[select] {BODIES[b][0]}: lam={lam_s} (feasible {ok})")
    doc = dict(rule=f"dev only: among converged λ with dev trunc loss <= (1+{LOSS_TOL})·loss(λ=0), minimize dev contour RMS "
                    "(δ 보정 후; λ=0 은 δ 미추정이므로 원 RMS)", selection={str(b): v for b, v in sel.items()},
               grid={str(b): {str(l): G[b][l][0] for l in LAMS} for b in BODY_IDS})
    (OUT / "rigid_selection.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=float))
    _record_rigid(G, sel)


def _record_rigid(G, sel, exp_id="Z6_R_contour_rigid_fine"):
    """λ=0 으로 선택된 body 는 R12 변환을 그대로 사용 (윤곽선 항 없음 = R12; 짧은 스케줄 재수렴에 의한 차이 배제)."""
    from expt import BODY_NAMES, record
    from rigid_experiments import BSC, P, SETS
    from expt import EXP_DIR
    Tz = np.load(EXP_DIR / RIGID / "transforms.npz")
    body_T = {b: (G[b][sel[b]][1] if sel[b] > 0 else Tz[f"T_WC_body{b}"]) for b in BODY_IDS}
    conv = all(G[b][sel[b]][0]["converged"] for b in BODY_IDS)
    fit = dict(converged=bool(conv), time_s=float(sum(G[b][sel[b]][0]["time_s"] for b in BODY_IDS)),
               per_body={BODY_NAMES[b]: G[b][sel[b]][0] for b in BODY_IDS},
               convergence_rule="icp 와 같음: 마지막 스케일 d_max=0.5 에서 연속 5 회 disp_rms<1e-3 mm")
    params = dict(model="per-body rigid p2pl Tukey 0.3 + contour term λ·mean(tukey_0.3(r_c)) + per-body silhouette offset δ",
                  init=RIGID, schedule=SCHED_R, lam_grid=LAMS, lam_selected={BODY_NAMES[b]: sel[b] for b in BODY_IDS},
                  selection=f"dev only: dev trunc loss <= (1+{LOSS_TOL})·λ0, min dev contour RMS",
                  contour=dict(source="results/f007_round5/Z6/contours.npz (dev ∧ use ∧ gate samples)", knot_px=KNOT_PX, pen=PEN,
                               dz_far=DZ_FAR, search_px=SEARCH_PX, kc=KC), fit_data="dev points + dev contour samples")
    rec, _ = record(exp_id, "F007", "Per-body rigid (R12 start) + observed smooth silhouette contour term",
                    params, P, SETS, body_T, BSC, fit,
                    hypothesis="깊이 불연속 실루엣의 매끄러운 윤곽선 2D 정렬 항이 p2pl 의 약한 측면/길이 방향 구속을 보완",
                    notes="평가 점·평가 집합 불변. λ·δ 는 dev 만으로 결정. λ=0 선택 body 는 R12 변환 그대로.", shape_ok=True,
                    extra=dict(delta_mm={BODY_NAMES[b]: G[b][sel[b]][0]["delta"] for b in BODY_IDS}))
    return rec


# ============================================================================ 4) 비강체 + 윤곽선 (Y3 cfg)
def _patch():
    import nonrigid
    from scipy.sparse.linalg import splu

    def spsolve_spd(A, b):
        lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        return lu.solve(np.asarray(b, float))
    nonrigid.spsolve = spsolve_spd
    return spsolve_spd


def fit_ffd3d_contour(body, X, h, lam_b, lam_m, Tb, Cs, cidx, lam_c, delta, u0=None, lam_0=LAM0, d_schedule=SCHED_NR,
                      kparam=0.3, conv_disp=CONV_DISP, mu_p2p=MU):
    """nonrigid.fit_ffd3d 와 같은 수학 + 윤곽선 잔차 행 (λ_c·N/N_c 가중, Tukey KC). u0: 초기 제어점 변위."""
    import scipy.sparse as sp
    from icp import kernel_weights
    from nonrigid import FFD3D, surface_points_from_hits
    spsolve = _patch()
    t0 = time.time()
    ffd = FFD3D(body.V0.min(0), body.V0.max(0), h)
    if u0 is not None:
        ffd.u = u0.copy()
        body.V = body.V0 + ffd.displace(body.V0)
    L = ffd.bending_operator()
    E, nc = ffd.strain_operator()
    N = len(X)
    reg1 = lam_b * N / max(L.shape[0], 1) * (L.T @ L) + lam_0 * N / ffd.n * sp.eye(ffd.n)
    R3 = (sp.block_diag([reg1, reg1, reg1]) + lam_m * N / max(nc, 1) * (E.T @ E)).tocsc()
    hist, converged = [], False
    for dm, its in d_schedule:
        for it in range(its):
            sc = body.scene()
            q0, qd, nd = body.closest_with_origin(sc, X)
            dist = np.linalg.norm(X - qd, axis=1)
            r = ((X - qd) * nd).sum(1)
            m = dist < dm
            w = kernel_weights(r[m], "tukey", kparam)
            Bm = ffd.basis(q0[m])
            nm = nd[m]
            A = sp.hstack([Bm.multiply(nm[:, [0]]), Bm.multiply(nm[:, [1]]), Bm.multiply(nm[:, [2]])]).tocsr()
            b = ((X[m] - q0[m]) * nm).sum(1)
            Aw = A.multiply(w[:, None]).tocsr()
            lhs = (A.T @ Aw + R3)
            rhs = Aw.T @ b
            if mu_p2p > 0:
                Bw = Bm.multiply(w[:, None]).tocsr()
                BtB = mu_p2p * (Bm.T @ Bw)
                lhs = lhs + sp.block_diag([BtB, BtB, BtB])
                dX = X[m] - q0[m]
                rhs = rhs + mu_p2p * np.concatenate([Bw.T @ dX[:, a] for a in range(3)])
            ncn = 0
            if lam_c > 0 and len(cidx):
                rc, cc = contour_resid(sc.scene, Tb, Cs, cidx, delta)
                ok = cc["ok"]
                ncn = int(ok.sum())
                if ncn:
                    _, a = contour_rows(Tb, cc["X"][ok], cc["uv"][ok], Cs["nuv"][cidx][ok])
                    Xr = surface_points_from_hits(body.V0, body.T, cc["prim"][ok], cc["bary"][ok])
                    Bc = ffd.basis(Xr)
                    Ac = sp.hstack([Bc.multiply(a[:, [0]]), Bc.multiply(a[:, [1]]), Bc.multiply(a[:, [2]])]).tocsr()
                    u_flat = ffd.u.T.reshape(-1)
                    bc = Ac @ u_flat - rc[ok]
                    wc = _tukey(rc[ok], KC) * (lam_c * max(m.sum(), 1) / ncn)
                    Acw = Ac.multiply(wc[:, None]).tocsr()
                    lhs = lhs + Ac.T @ Acw
                    rhs = rhs + Acw.T @ bc
            u_new = spsolve(lhs.tocsc(), rhs).reshape(3, ffd.n).T
            du = u_new - ffd.u
            ffd.u = u_new
            body.V = body.V0 + ffd.displace(body.V0)
            disp = float(np.sqrt(np.mean(np.sum((Bm @ du) ** 2, 1))))
            hist.append(dict(d_max=dm, it=it, n_corr=int(m.sum()), rmse=float(np.sqrt(np.mean(r[m] ** 2))), disp_rms=disp, n_contour=ncn))
            if disp < conv_disp:
                converged = True
                break
    return ffd, dict(converged=converged, iterations=len(hist), final=hist[-1], history=hist, time_s=time.time() - t0,
                     h=h, lam_b=lam_b, lam_m=lam_m, lam_0=lam_0, n_ctrl=ffd.n, mu_p2p=mu_p2p, lam_contour=lam_c, delta=delta)


def _y3_u0(body, h, b):
    """Y3 변형 정점에서 FFD 제어점 변위 u 를 최소제곱 복원 (초기값 전용)."""
    import scipy.sparse as sp
    from nonrigid import FFD3D
    from scipy.sparse.linalg import spsolve
    from expt import EXP_DIR
    Dz = np.load(EXP_DIR / Y3EXP / "deformed_vertices.npz")
    V = np.vstack([Dz[f"V_body{b}_part{k}"] for k in range(len(body.parts))])
    ffd = FFD3D(body.V0.min(0), body.V0.max(0), h)
    B = ffd.basis(body.V0)
    A = (B.T @ B + 1e-9 * sp.eye(ffd.n)).tocsc()
    u = np.stack([spsolve(A, B.T @ (V - body.V0)[:, a]) for a in range(3)], 1)
    err = float(np.sqrt(np.mean(np.sum((B @ u - (V - body.V0)) ** 2, 1))))
    return u, err


def _nr_task(task):
    b, cfg, lam_c, delta, Tb, tag = task
    f = OUT / "nonrigid" / f"{tag}_b{b}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        return b, json.loads(str(z["meta"])), z["V"]
    from nonrigid import DeformableBody, shape_metrics
    from nonrigid_experiments import MAX_DISP, STRAIN_P99
    from scene import transform
    from segment import BODIES
    P, DEV, LAB, C = _W["P"], _W["DEV"], _W["LAB"], _W["C"]
    db = DeformableBody([p for p in _W["PARTS"] if p["name"] in BODIES[b][1]])
    X = transform(Tb, P[DEV[LAB[DEV] == b]])
    u0, u0_err = _y3_u0(db, cfg["h"], b)
    cidx = _csel(C, b, 0)
    _, info = fit_ffd3d_contour(db, X, cfg["h"], cfg["lam_b"], cfg["lam_m"], Tb, C, cidx, lam_c, delta, u0=u0)
    sm = shape_metrics(db)
    shape_ok = bool(sm["max_disp_mm"] <= MAX_DISP and sm["strain_p99"] <= STRAIN_P99 and sm["flipped_triangles"] == 0)
    hist = info.pop("history")
    fl = hist[-1]
    strict = bool(fl["d_max"] == SCHED_NR[-1][0] and fl["disp_rms"] < CONV_DISP)
    meta = dict(body=b, cfg=cfg, lam_c=lam_c, delta=delta, info=info, shape=sm, shape_ok=shape_ok, converged_strict=strict,
                u0_recovery_rms_mm=u0_err, n_dev=int(len(X)))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, V=db.V, meta=json.dumps(meta, default=float))
    (f.with_suffix(".history.json")).write_text(json.dumps(hist, default=float))
    print(f"[nr] b{b} {tag} lam_c={lam_c} conv={strict} it={info['iterations']} shape={shape_ok} t={info['time_s']:.0f}s", flush=True)
    return b, meta, db.V


def _init_worker_nr():
    _init_worker()
    from cad_io import load_cached
    from scene import CAD_CACHE
    _W["PARTS"] = load_cached(CAD_CACHE)


RIGID_EXP = "Z6_R_contour_rigid_fine"


def run_nonrigid(nproc=5, tag="Z6_N_Y3cfg_contour"):
    from expt import BODY_NAMES, EXP_DIR, record
    from evaluate import metrics
    from nonrigid_experiments import GEN_GAP, MAX_DISP, STRAIN_P99, bodies
    from rigid_experiments import P, SETS
    _patch()
    sel = {int(b): v for b, v in json.loads(Y3SEL.read_text())["selection"].items()}
    rs = json.loads((OUT / "rigid_selection.json").read_text())
    lam = {int(b): float(v) for b, v in rs["selection"].items()}
    Tz = np.load(EXP_DIR / RIGID_EXP / "transforms.npz")
    body_T = {b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}
    delta = {b: float(rs["grid"][str(b)][str(lam[b])]["delta"]) for b in BODY_IDS}
    # λ=0 body: 자세 = R12, 윤곽선 항 없음 → Y3 와 같은 계산이므로 Y3 변형·기록을 그대로 사용
    tasks = [(b, sel[b]["cfg"], lam[b], delta[b], body_T[b], tag) for b in (2, 1, 3, 4, 5) if lam[b] > 0]
    outs = []
    if tasks:
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(nproc, len(tasks)), initializer=_init_worker_nr) as pool:
            outs = pool.map(_nr_task, tasks, chunksize=1)
    y3rec = json.loads((EXP_DIR / Y3EXP / "record.json").read_text())
    Dz = np.load(EXP_DIR / Y3EXP / "deformed_vertices.npz")
    Ty3 = np.load(EXP_DIR / Y3EXP / "transforms.npz")
    for b in BODY_IDS:
        if lam[b] > 0:
            continue
        assert np.allclose(Ty3[f"T_WC_body{b}"], body_T[b])
        nm = BODY_NAMES[b]
        pb = y3rec["fit"]["per_body"][nm]
        nparts = sum(1 for k in Dz.files if k.startswith(f"V_body{b}_part"))
        V = np.vstack([Dz[f"V_body{b}_part{k}"] for k in range(nparts)])
        meta = dict(info=dict({k: v for k, v in pb.items() if k not in ("model", "converged_strict")}, reused_from=Y3EXP),
                    cfg=sel[b]["cfg"], converged_strict=pb["converged_strict"], u0_recovery_rms_mm=None,
                    shape=y3rec["extra"]["shape"][nm])
        outs.append((b, meta, V))
    B = bodies()
    infos, shapes, conv, t_fit = {}, {}, True, 0.0
    for b, meta, V in outs:
        B[b].V = V
        nm = BODY_NAMES[b]
        infos[nm] = dict(meta["info"], model=meta["cfg"], converged_strict=meta["converged_strict"], u0_recovery_rms_mm=meta["u0_recovery_rms_mm"])
        shapes[nm] = meta["shape"]
        conv &= meta["converged_strict"]
        t_fit += meta["info"]["time_s"]
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    fit = dict(converged=bool(conv), time_s=t_fit, per_body=infos,
               convergence_rule="strict: last schedule stage d_max=0.5 reached and disp_rms<1e-3 mm")
    params = dict(model="Z6 rigid + per-body Y3-selected FFD3D + contour residual rows", body_models={BODY_NAMES[b]: sel[b]["cfg"] for b in BODY_IDS},
                  lam_contour={BODY_NAMES[b]: lam[b] for b in BODY_IDS}, delta_fixed_from_rigid={BODY_NAMES[b]: delta[b] for b in BODY_IDS},
                  lam_0=LAM0, mu_p2p=MU, schedule=SCHED_NR, kernel="tukey", kparam=0.3, kc=KC, rigid_init=RIGID_EXP,
                  init_u="Y3 deformed vertices -> least-squares FFD coefficients (warm start)", fit_data="dev points + dev contour samples")
    rec, _ = record(tag, "F008/F007", "Z6 rigid + Y3 per-body FFD3D with silhouette contour residuals", params, P, SETS, body_T, scenes, fit,
                    hypothesis="윤곽선 항을 비강체 데이터항에 더하면 측면 위치/폭이 실루엣에 맞춰지고 고정 지표는 유지/개선",
                    notes="평가 점·평가 집합 불변. λ 는 강체 단계 dev 선택값 재사용.", shape_ok=shape_ok,
                    extra=dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim),
                    deformed={b: db.deformed_parts() for b, db in B.items()})
    print(f"   gap prod {gap:.3f} rim {gap_rim:.3f}")
    return rec


# ============================================================================ 5) 보고: 윤곽선 정확도 · rim 위치
def _model_scenes(exp):
    from expt import EXP_DIR
    from nonrigid_experiments import bodies
    d = EXP_DIR / exp
    Tz = np.load(d / "transforms.npz")
    T = {b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}
    if (d / "deformed_vertices.npz").exists():
        Dz = np.load(d / "deformed_vertices.npz")
        B = bodies()
        for b, db in B.items():
            db.V = np.vstack([Dz[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        sc = {b: db.scene() for b, db in B.items()}
    else:
        from rigid_experiments import BSC
        sc = BSC
    return T, sc


def run_report(exps=("R12_piecewise_tukey_multistart", Y3EXP, Y5EXP, "Z6_R_contour_rigid", "Z6_R_contour_rigid_fine", "Z6_N_Y3cfg_contour")):
    """윤곽선 위치 정확도 (dev/val) 와 rim 위치 변화.
    - raw: 관측 매끄러운 윤곽선 대비 CAD 실루엣 부호 거리 (mm, + = CAD 가 바깥), δ 미보정
    - devmean: body 별 dev 평균(관측 실루엣 비대/수축·폭 공차 = δ 추정, dev 만 사용)을 빼고 dev/val 평가
    - lateral: 템플 위/아래(영상 row 방향) 두 측면 평균 차의 절반 = 측면 위치 오차 추정 (+ = CAD 가 -row 쪽)
    - rim 위치: Y3 변형 메쉬 위 rim∧valid 점의 최근접 재질점(삼각형+무게중심)을 각 모델 메쉬(강체는 원 CAD)에서
      카메라 좌표로 옮긴 위치의 차 (같은 CAD 재질점의 예측 위치 변화)."""
    from expt import EXP_DIR, BODY_NAMES
    from evaluate import load_sets
    from common import load_points
    from nonrigid_experiments import bodies
    from scene import inv, transform
    import open3d as o3d
    C = dict(np.load(OUT / "contours.npz"))
    P = load_points(); S = load_sets()
    out, models = {}, {}
    for e in exps:
        if not (EXP_DIR / e / "transforms.npz").exists():
            continue
        T, sc = _model_scenes(e)
        models[e] = T
        res = {}
        for b in BODY_IDS:
            rr = {}
            for sn, sv in (("dev", 0), ("val", 1)):
                idx = _csel(C, b, sv)
                if not len(idx):
                    continue
                rc, cc = contour_resid(sc[b].scene, T[b], C, idx, 0.0, smax=EVAL_SEARCH_PX)
                ok = cc["ok"]
                rr[sn] = (rc[ok], C["n"][idx][ok])
            if "dev" not in rr:
                continue
            dmean = float(rr["dev"][0].mean())
            for sn, (r, npx) in rr.items():
                up, dn = npx[:, 1] < -0.5, npx[:, 1] > 0.5
                lat = float(0.5 * (r[up].mean() - r[dn].mean())) if up.sum() > 10 and dn.sum() > 10 else None
                res[f"{BODY_NAMES[b]}_{sn}"] = dict(n=int(len(r)), mean_mm=float(r.mean()), rms_mm=float(np.sqrt(np.mean(r ** 2))),
                                                    p95_abs_mm=float(np.percentile(np.abs(r), 95)), dev_mean_offset_mm=dmean,
                                                    rms_devmean_removed_mm=float(np.sqrt(np.mean((r - dmean) ** 2))),
                                                    lateral_row_mm=lat)
        for sn in ("dev", "val"):
            ks = [k for k in res if k.endswith("_" + sn) and k.startswith("TEMPLE")]
            nn = sum(res[k]["n"] for k in ks)
            res[f"temples_{sn}"] = dict(n=nn, rms_mm=float(np.sqrt(sum(res[k]["rms_mm"] ** 2 * res[k]["n"] for k in ks) / nn)),
                                        rms_devmean_removed_mm=float(np.sqrt(sum(res[k]["rms_devmean_removed_mm"] ** 2 * res[k]["n"] for k in ks) / nn)))
        out[e] = res
    # rim 재질점 위치
    Bref = bodies()
    Dz = np.load(EXP_DIR / Y3EXP / "deformed_vertices.npz")
    Ty3 = models[Y3EXP]
    mat = {}
    for b in (1, 2, 3):
        db = Bref[b]
        db.V = np.vstack([Dz[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        m = np.nonzero((S["label"] == b) & S["valid"] & S["rim"])[0]
        sc = db.scene()
        r = sc.scene.compute_closest_points(o3d.core.Tensor(transform(Ty3[b], P[m]).astype(np.float32)))
        mat[b] = (r["primitive_ids"].numpy().astype(np.int64), r["primitive_uvs"].numpy().astype(np.float64), S["split"][m])

    def rim_cam(e, b):
        d = EXP_DIR / e
        db = bodies()[b]
        if (d / "deformed_vertices.npz").exists():
            Dd = np.load(d / "deformed_vertices.npz")
            db.V = np.vstack([Dd[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        prim, uv, _ = mat[b]
        tri = db.T[prim]
        X = (1 - uv[:, 0] - uv[:, 1])[:, None] * db.V[tri[:, 0]] + uv[:, [0]] * db.V[tri[:, 1]] + uv[:, [1]] * db.V[tri[:, 2]]
        return transform(inv(models[e][b]), X)

    rimchg = {}
    ref = {b: rim_cam(Y3EXP, b) for b in (1, 2, 3)}
    for e in models:
        if e == Y3EXP:
            continue
        rc = {}
        for b in (1, 2, 3):
            dd = rim_cam(e, b) - ref[b]
            sp_ = mat[b][2]
            rc[BODY_NAMES[b]] = dict(mean_xyz_cam_mm=dd.mean(0).tolist(), rms_mm=float(np.sqrt(np.mean(np.sum(dd ** 2, 1)))),
                                     rms_xy_cam_mm=float(np.sqrt(np.mean(np.sum(dd[:, :2] ** 2, 1)))),
                                     max_mm=float(np.linalg.norm(dd, axis=1).max()),
                                     rms_val_mm=float(np.sqrt(np.mean(np.sum(dd[sp_ == 1] ** 2, 1)))))
        rimchg[e] = rc
    # 고정 평가 지표 요약 (기록에서 읽기; 평가 재계산 없음)
    msum = {}
    for e in models:
        rec = json.loads((EXP_DIR / e / "record.json").read_text())
        row = dict(converged=rec["converged"], shape_consistency=rec["shape_consistency"], pass_all=rec["pass_all"],
                   series=rec["series"], pcd_filter=rec["pcd_filter"], timestamp=rec["timestamp"])
        for src, mm in (("filtered", rec["metrics"]), ("rawpcd", rec["metrics_rawpcd"])):
            for k in ("product_all", "product_val", "rim_all", "rim_val", "product_all_unfiltered", "product_val_unfiltered",
                      "rim_all_unfiltered", "rim_val_unfiltered"):
                x = mm[k]
                row[f"{src}:{k}"] = dict(rmse=x["rmse_p2pl"], ratio=x["ratio"], max_abs_corr=x["max_abs_p2pl"], max_p2s_all=x["max_p2s_all"],
                                         n_eval=x["n_eval"])
        msum[e] = row
    doc = dict(contour_accuracy=out, rim_position_change_vs_Y3=rimchg, fixed_metrics=msum,
               final_records=dict(rigid="Z6_R_contour_rigid_fine", nonrigid="Z6_N_Y3cfg_contour",
                                  superseded=dict(Z6_R_contour_rigid="첫 λ 격자 {0,.1,.3,1,3}; TEMPLE_R 후보 부족으로 세분 격자 기록 _fine 로 대체")),
               note=run_report.__doc__)
    (OUT / "report.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=float))
    _plot_contour_before_after(C, exps_fig=("R12_piecewise_tukey_multistart", Y3EXP, "Z6_R_contour_rigid_fine", "Z6_N_Y3cfg_contour"))
    for e, r in out.items():
        print(e)
        for k, v in r.items():
            print("   ", k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    for e, r in rimchg.items():
        print("rim", e, {k: (round(v["rms_mm"], 4), round(v["rms_xy_cam_mm"], 4), np.round(v["mean_xyz_cam_mm"], 3).tolist()) for k, v in r.items()})


def _plot_contour_before_after(C, exps_fig):
    """템플 윤곽 표본별 부호 거리 (관측 매끄러운 윤곽선 → CAD 실루엣, mm) 를 col 에 대해 (위/아래 측면 · dev/val 구분) +
    측면 확대에서 관측 윤곽선과 투영 CAD 실루엣 (전: R12 / 후: Z6_N) 겹쳐 그리기."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from expt import EXP_DIR
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    exps_fig = [e for e in exps_fig if (EXP_DIR / e / "transforms.npz").exists()]
    R = {}
    for e in exps_fig:
        T, sc = _model_scenes(e)
        for b in (2, 3):
            idx = _csel(C, b, None)
            rc, cc = contour_resid(sc[b].scene, T[b], C, idx, 0.0, smax=EVAL_SEARCH_PX)
            R[(e, b)] = (idx, rc, cc["ok"], cc["s"])
    fig, axs = plt.subplots(len(exps_fig), 2, figsize=(20, 3.6 * len(exps_fig)), sharex="col", sharey=True)
    for i, e in enumerate(exps_fig):
        for j, b in enumerate((2, 3)):
            ax = axs[i, j]
            idx, rc, ok, _ = R[(e, b)]
            col = C["C"][idx, 0]; up = C["n"][idx, 1] < 0; dev = C["split"][idx] == 0
            dmean = float(rc[ok & dev].mean())
            for side, mk in ((True, "^"), (False, "v")):
                for sv, fc in ((True, "#1f77b4"), (False, "#d62728")):
                    m = ok & (up == side) & (dev == sv)
                    ax.scatter(col[m], rc[m], s=10, marker=mk, c=fc, alpha=0.7,
                               label=f"{'위(-row)' if side else '아래(+row)'} 측면 {'dev' if sv else 'val'}")
            ax.axhline(0, c="k", lw=0.8); ax.axhline(dmean, c="#7b00d4", ls="--", lw=1.0, label=f"dev 평균 {dmean:+.3f} mm")
            rv = rc[ok & ~dev]
            ax.set_title(f"{e} · {'TEMPLE_L' if b == 2 else 'TEMPLE_R'}  val RMS {np.sqrt(np.mean(rv ** 2)):.3f} / dev평균 제거 "
                         f"{np.sqrt(np.mean((rv - dmean) ** 2)):.3f} mm", fontsize=10)
            ax.set_ylim(-0.6, 1.0); ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel("CAD 실루엣 − 관측 윤곽 (mm, + = CAD 가 바깥)")
            if i == len(exps_fig) - 1:
                ax.set_xlabel("col (px)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=10)
    fig.suptitle("Z6: 템플 깊이 불연속 측면의 윤곽선 위치 오차 (전: R12 / Y3, 후: Z6 강체 / Z6 비강체)", fontsize=14)
    plt.tight_layout(rect=(0, 0.04, 1, 0.97))
    plt.savefig(OUT / "contour_residual_before_after.png", dpi=80); plt.close()
    # 측면 확대 겹침
    G = load_grid()
    lab = G["lab"]
    img = np.zeros(lab.shape, np.int8); img[lab == -9] = 1; img[lab >= 1] = 2
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#f2f2f2", "#e0002a", "#9a9a9a"])
    e0, e1 = exps_fig[0], exps_fig[-1]
    fig, axs = plt.subplots(2, 2, figsize=(22, 11))
    for j, b in enumerate((2, 3)):
        idx = R[(e0, b)][0]
        cols = C["C"][idx, 0]
        for k, up_side in enumerate((True, False)):
            ax = axs[k, j]
            sel = (C["n"][idx, 1] < 0) == up_side
            if sel.sum() < 5:
                ax.axis("off"); continue
            cmid = float(np.median(cols[sel]))
            win = sel & (np.abs(cols - cmid) < 30)
            rr = C["C"][idx[win], 1]
            ax.imshow(img, cmap=cmap, vmin=0, vmax=2, interpolation="nearest", extent=(-0.5, W_IMG - 0.5, H_IMG - 0.5, -0.5))
            lb = (C["body"] == b) & (np.abs(C["xy"][:, 0] - cmid) < 30) & (np.abs(C["xy"][:, 1] - rr.mean()) < 8)
            ax.scatter(C["xy"][lb, 0], C["xy"][lb, 1], s=10, marker="s", c=np.where(C["typ"][lb] == 0, "#1f77b4", np.where(C["typ"][lb] == 1, "#ff7f0e", "#2ca02c")),
                       label="원 경계 꼭짓점 (파랑 far / 주황 miss / 초록 near)")
            for lid in np.unique(C["loop"][lb]):
                ml = lb & (C["loop"] == lid)
                o = np.argsort(C["s"][ml])
                ax.plot(C["C"][ml][o, 0], C["C"][ml][o, 1], "-", c="#7b00d4", lw=1.8, label="관측 매끄러운 윤곽선" if lid == np.unique(C["loop"][lb])[0] else None)
            for e, mc in ((e0, "#ff7f0e"), (e1, "#000000")):
                ii, rc, ok, s = R[(e, b)]
                w2 = win & ok
                P2 = C["C"][ii[w2]] + s[w2][:, None] * C["n"][ii[w2]]      # 1 px ≈ PITCH_RAD (uv) 근사
                ax.scatter(P2[:, 0], P2[:, 1], s=14, marker="x", c=mc, label=f"투영 CAD 실루엣: {e}")
            ax.set_xlim(cmid - 30, cmid + 30); ax.set_ylim(rr.mean() + 6, rr.mean() - 6); ax.set_aspect("equal")
            ax.set_title(f"{'TEMPLE_L' if b == 2 else 'TEMPLE_R'} {'위(-row)' if up_side else '아래(+row)'} 측면 (far 표본 구간)", fontsize=11)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=10)
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    plt.savefig(OUT / "contour_overlay_before_after.png", dpi=80); plt.close()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("contour", "all"):
        run_contour()
    if cmd in ("rigid", "all"):
        run_rigid(int(os.environ.get("Z6_NPROC", "5")))
    if cmd in ("nonrigid", "all"):
        run_nonrigid(int(os.environ.get("Z6_NPROC", "5")))
    if cmd in ("report", "all"):
        run_report()
