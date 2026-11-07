"""F007 round4 (KEY=Y2): 카메라 PSF 순방향 모델을 '적합(fitting)'에만 사용 — sensor-view CAD target.

가설: 카메라가 깊이 영상에 ~5-tap(~1 mm) 평활을 적용해 CAD 의 날카로운 형상(모서리/단차)이 측정에서 둥글게 된다.
      날카로운 CAD 에 직접 맞추면 이 블러 불일치가 자세/변형 추정을 끌어당긴다 → 적합 대상을 '센서처럼 흐린 CAD' 로
      바꾸면 자세/변형 추정이 개선되고, 고정 평가(원본 CAD 기준 metrics())도 개선될 것이다.

방법
 1. 카메라 픽셀 격자: diag_spectral.pixel_grid (PCD 의 u=x/z, v=y/z 만 사용, 깊이 미사용) → (row, col).
    전 픽셀 광선 방향 (RU,RV,1): (col,row)->(u,v) 5차 다항식, **val(SPLIT==1) 점 제외** (dev+지그+미분류 픽셀) 로 적합.
 2. 렌더: 지그·마그넷(T_jig), 제품 body 1..5 (현재 자세 T_b, 비강체는 현재 변형 메쉬) 를 카메라 광선으로 ray casting
    → z-buffer 깊이 영상 Z (카메라 z), 라벨 영상.
 3. 블러: Z 에 커널 K (가우시안 σ px 또는 스펙트럼 지문 5-tap 분리형) 를 에지 보존 정규화 컨볼루션
    (|Δz|<DZMAX 인 유효 이웃만, diag_spectral.blur_masked 와 같은 정의) 으로 적용 → Zb.
    body b 라벨 픽셀마다 날카로운 렌더 점 s_j (CAD 표면 위, W) 와 블러 오프셋 벡터 δ_j = (Zb−Z)_j·(RU,RV,1)_j (광선 방향).
    블러 영역(domain): all = 렌더된 모든 물체 깊이 (지그·다른 body 와 경계에서 섞임), body = 해당 body 픽셀끼리만.
    설정 이름 "<kernel>_<domain>_dz<dzmax>" (SWEEP), "none" = 블러 없음 (δ=0).
 4. sensor-view CAD 표면 = 정확한 (변형) CAD 메쉬 최근접점 q + δ_n(q)·n(q),  δ_n(q) = Σ w_j δ_j·n(q) / Σ w_j,
    j = q 의 4-NN 렌더 샘플 중 |q−s_j| ≤ FIELD_TOL (역거리 가중), 없으면 0 (카메라가 보지 못한 면/스침각 면은 보정 없음).
    재렌더마다 픽셀 샘플 위치가 흔들려 µm 수준 진동이 생기므로: 강체는 재렌더 ≤4 회 후 오프셋장 고정 ICP 로 수렴,
    FFD 는 처음 15 반복만 매 반복 재렌더 후 고정 (고정 시점 대비 자세 변화 field_lag 기록).
    → point-to-plane 잔차 r = (x−q)·n − δ_n(q).  K=none 이면 δ=0 으로 R12/N10 의 MeshTarget 목적함수와 동일.
    (초기 구현: 픽셀 샘플 자체를 PointTarget 으로 사용 → 스침각 측벽 샘플 간격이 수 mm 로 벌어져 블러 없는 대조군도
     R12 에서 이탈·미수렴 (COVER_REAR dev 대응률 0.79→0.62). 이 결함 때문에 폐기, results/f007_round4/Y2/discarded_pointtarget_v0/)
 5. 강체 (R12-like): body 별 R12 해에서 시작, p2pl ICP (Tukey 0.3, sched (0.75,40),(0.5,150)) vs sensor-view 표면,
    바깥 루프에서 현재 자세로 재렌더 → 반복 (자세 변화 RMS < 1 µm 이고 ICP 수렴).  K 후보 sweep, dev 만으로 K 선택.
 6. 비강체 (N10 설정): FFD3D h=5, λ_b=1, λ_m=100, λ_0=1e-6, μ_p2p=0.05, Tukey 0.3, sched (0.75,15),(0.5,45), conv 1 µm.
    매 반복 변형 메쉬를 재렌더·블러 → 잔차 n·(x − q0 − B(q0)u) − δ_n  (fit_ffd3d 와 동일 정규화/선형화, δ_n 만 추가).
 7. 평가: 고정 metrics() — **원본 CAD** (강체) 또는 FFD 로 변형한 **원본 CAD 메쉬** (비강체). expt.record 로 기록.

K 선택 (dev 만, 결과 보기 전 고정): 강체 sweep 에서 σ>0 후보 중 J_dev = ½[trunc(product_dev) + trunc(rim_dev)] 최소,
  trunc = mean(min(p2pl², τ²)) (p2s>τ 는 τ²) — R12 multi-start 선택과 같은 형태의 dev 절단 제곱 손실 (고정 평가 정의, dev 점만).
  보조 지표(보고용): dev 점 vs sensor-view 표면 절단 손실 (모델 충실도).
사용: SG_SERIES=v3 SG_PCD_FILTER=guided1.0 SG_RIGID_INIT=R12_piecewise_tukey_multistart python round4_Y2.py rigid|record_rigid|nonrigid K..
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import open3d as o3d
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

assert os.environ.get("SG_SERIES") == "v3" and os.environ.get("SG_PCD_FILTER") == "guided1.0", "v3 + guided1.0 필요"

from common import RESULTS, load_pcd, save_json  # noqa: E402
from diag_spectral import pixel_grid  # noqa: E402
from evaluate import TAU, metrics  # noqa: E402
from expt import BODY_NAMES, EXP_DIR, record  # noqa: E402
from icp import icp, kernel_weights, pose_diff  # noqa: E402
from nonrigid import FFD3D, shape_metrics  # noqa: E402
from nonrigid_experiments import GEN_GAP, MAX_DISP, RIGID_INIT, STRAIN_P99, bodies  # noqa: E402
from rigid_experiments import BSC, DEV, LAB, P, PARTS, SETS, SPLIT, T_JIG  # noqa: E402
from scene import CadScene, transform  # noqa: E402
from segment import BODIES  # noqa: E402

OUT = RESULTS / "f007_round4" / "Y2"
OUT.mkdir(parents=True, exist_ok=True)
DZMAX = 1.0           # mm: 블러 이웃 허용 깊이차 (diag_spectral blur_forward_diag 와 동일)
FIELD_TOL = 0.25      # mm: CAD 최근접점 ↔ 렌더 샘플 연결 허용 거리 (픽셀 반대각 0.146 mm + 여유, 조정하지 않음)
CROP_PAD = 30         # px
RIGID_SCHED = [(0.75, 40), (0.5, 150)]
FFD_RERENDER_ITERS = 15  # FFD: 처음 15 반복은 매 반복 재렌더, 이후 오프셋장 고정 (재샘플링 흔들림으로 인한 1 µm 수렴 판정 방해 방지)
FFD_CFG = dict(h=5.0, lam_b=1.0, lam_m=100.0, lam_0=1e-6, sched=((0.75, 15), (0.5, 45)), kernel="tukey", kparam=0.3,
               conv_disp=1e-3, mu_p2p=0.05)
TAP5_U = [0.18031549199002958, 0.2122275230680193, 0.21491396988390224, 0.2122275230680193, 0.18031549199002958]
TAP5_V = [0.16958722828237852, 0.21584359995196123, 0.22913834353132045, 0.21584359995196123, 0.16958722828237852]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ kernels
def k_gauss(sg):
    R = int(np.ceil(3 * sg)); x = np.arange(-R, R + 1); g = np.exp(-x ** 2 / (2 * sg * sg)); g /= g.sum()
    return np.outer(g, g)


KERNELS = {"none": None, "tap5": np.outer(TAP5_V, TAP5_U),  # 행(v) x 열(u), 스펙트럼 지문 (diag_spectral)
           "g1.0": k_gauss(1.0), "g1.5": k_gauss(1.5), "g2.0": k_gauss(2.0), "g2.5": k_gauss(2.5), "g3.0": k_gauss(3.0)}
# 설정 이름: "none" 또는 "<kernel>_<domain>_dz<dzmax>"; domain all = 렌더된 모든 물체(지그·다른 body 포함) 깊이로 블러,
#            body = 해당 body 픽셀끼리만 블러 (경계에서 지그/다른 body 와 섞지 않음). dzmax = 이웃 허용 깊이차 (mm).
SWEEP = ["none"] + [f"{k}_{d}_dz{z}" for d in ("all", "body") for z in ("0.3", "1.0") for k in ("tap5", "g1.0", "g1.5", "g2.0", "g3.0")]


def parse_cfg(name):
    if name == "none":
        return None, "all", DZMAX
    k, d, z = name.split("_")
    return KERNELS[k], d, float(z[2:])


def blur_masked(Z, K, dzmax=DZMAX):
    """에지 보존 정규화 컨볼루션 (패딩, wrap 없음): 중심 유효 & 이웃 유효 & |Δz|<dzmax 만 가중."""
    R = K.shape[0] // 2
    H, W = Z.shape
    Zp = np.pad(Z, R, constant_values=np.nan)
    num = np.zeros_like(Z); den = np.zeros_like(Z)
    v0 = np.isfinite(Z)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            w = K[dy + R, dx + R]
            Zs = Zp[R + dy:R + dy + H, R + dx:R + dx + W]
            ok = np.isfinite(Zs) & v0 & (np.abs(Zs - Z) < dzmax)
            num += np.where(ok, w * Zs, 0.0); den += np.where(ok, w, 0.0)
    return np.where(v0, num / np.maximum(den, 1e-12), np.nan)


# ------------------------------------------------------------------------------------------------ camera
def camera_rays():
    P0 = load_pcd()
    rid, col, info = pixel_grid(P0)
    H, W = info["n_rows"], info["n_cols"]
    u, v = P0[:, 0] / P0[:, 2], P0[:, 1] / P0[:, 2]

    def design(a, b, deg=5):
        return np.stack([a ** i * b ** j for i in range(deg + 1) for j in range(deg + 1 - i)], 1)
    cn, rn = (col - W / 2) / (W / 2), (rid - H / 2) / (H / 2)
    fit = SPLIT != 1  # val 점의 광선 방향은 사용하지 않는다
    A = design(cn[fit], rn[fit])
    cu, *_ = np.linalg.lstsq(A, u[fit], rcond=None)
    cv, *_ = np.linalg.lstsq(A, v[fit], rcond=None)
    pitch = info["pitch_u_rad"]
    Aall = design(cn, rn)
    res = dict(u_rms_px=float(np.sqrt(np.mean((Aall @ cu - u) ** 2)) / pitch),
               v_rms_px=float(np.sqrt(np.mean((Aall @ cv - v) ** 2)) / pitch),
               u_max_px=float(np.abs(Aall @ cu - u).max() / pitch), v_max_px=float(np.abs(Aall @ cv - v).max() / pitch))
    rr, cc = np.mgrid[0:H, 0:W]
    Af = design(((cc - W / 2) / (W / 2)).ravel(), ((rr - H / 2) / (H / 2)).ravel())
    RU = (Af @ cu).reshape(H, W); RV = (Af @ cv).reshape(H, W)
    info.update(ray_model_residual=res, ray_model_fit="poly5 (col,row)->(u,v), SPLIT!=1 points only")
    return rid, col, RU, RV, info


class Renderer:
    """카메라 좌표계 z-buffer 렌더러. 물체: 0 지그, 6 마그넷 (T_jig 고정), 1..5 body (DeformableBody 병합 메쉬)."""

    def __init__(self, RU, RV, B, body_T):
        self.H, self.W = RU.shape
        self.D = np.stack([RU, RV, np.ones_like(RU)], -1)                    # z * D = 카메라 좌표 점
        self.Dn = self.D / np.linalg.norm(self.D, axis=-1, keepdims=True)
        self.t = {}
        full = (0, self.H, 0, self.W)
        for code, grp in ((0, "jig"), (6, "magnet")):
            self._cast(code, CadScene(PARTS, groups=(grp,)).scene, T_JIG, full)
        self.crop = {}
        for b, db in B.items():
            self._cast(b, db.scene().scene, body_T[b], full)
        lab = self.labels(full)
        for b in B:
            r, c = np.nonzero(lab == b)
            self.crop[b] = (max(r.min() - CROP_PAD, 0), min(r.max() + CROP_PAD + 1, self.H),
                            max(c.min() - CROP_PAD, 0), min(c.max() + CROP_PAD + 1, self.W))

    def _cast(self, code, o3d_scene, T, crop):
        r0, r1, c0, c1 = crop
        if code not in self.t:
            self.t[code] = np.full((self.H, self.W), np.inf)
        Dn = self.Dn[r0:r1, c0:c1].reshape(-1, 3)
        rays = np.c_[np.tile(T[:3, 3], (len(Dn), 1)), Dn @ T[:3, :3].T]
        t = o3d_scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy().astype(np.float64)
        self.t[code][r0:r1, c0:c1] = np.where(np.isfinite(t), t, np.inf).reshape(r1 - r0, c1 - c0)

    def render_body(self, b, o3d_scene, T):
        self._cast(b, o3d_scene, T, self.crop[b])

    def labels(self, crop):
        r0, r1, c0, c1 = crop
        codes = sorted(self.t)
        S = np.stack([self.t[k][r0:r1, c0:c1] for k in codes])
        lab = np.array(codes)[np.argmin(S, 0)]
        lab[~np.isfinite(S.min(0))] = -1
        return lab

    def field(self, b, K, T, domain="all", dzmax=DZMAX):
        """body b 블러 오프셋장: 날카로운 렌더 샘플 s_j (W, CAD 표면 위) 와 광선 방향 오프셋 벡터 δ_j (W)."""
        r0, r1, c0, c1 = self.crop[b]
        codes = sorted(self.t)
        S = np.stack([self.t[k][r0:r1, c0:c1] for k in codes])
        tmin = S.min(0)
        lab = np.array(codes)[np.argmin(S, 0)]
        lab[~np.isfinite(tmin)] = -1
        Dn, D = self.Dn[r0:r1, c0:c1], self.D[r0:r1, c0:c1]
        Z = np.where(np.isfinite(tmin), tmin * Dn[..., 2], np.nan)
        if domain == "body":
            Z = np.where(lab == b, Z, np.nan)
        Zb = Z if K is None else blur_masked(Z, K, dzmax)
        sel = (lab == b) & np.isfinite(Zb)
        Xs = Z[sel][:, None] * D[sel]
        dz = Zb[sel] - Z[sel]
        return BlurField(transform(T, Xs), (dz[:, None] * D[sel]) @ T[:3, :3].T, dz)


class BlurField:
    def __init__(self, S, dvec, dz):
        self.S, self.dvec, self.tree = S, dvec, cKDTree(S)
        self.n_px = len(S)
        self.dz_rms = float(np.sqrt(np.mean(dz ** 2))) if len(dz) else 0.0
        self.dz_p95 = float(np.percentile(np.abs(dz), 95)) if len(dz) else 0.0

    def offset_n(self, q, n, k=4):
        """δ_n(q): FIELD_TOL 이내 k-NN 샘플의 역거리 가중 평균 (재렌더 시 샘플 위치 흔들림에 대한 연속성)."""
        d, j = self.tree.query(q, k=k, workers=-1)
        ok = d <= FIELD_TOL
        w = np.where(ok, 1.0 / (d + 0.02), 0.0)
        dn = (np.einsum("ikc,ic->ik", self.dvec[np.minimum(j, len(self.S) - 1)], n) * w).sum(1) / np.maximum(w.sum(1), 1e-12)
        return np.where(ok.any(1), dn, 0.0), ok.any(1)


class PsfMeshTarget:
    """icp() target 인터페이스: sensor-view 표면점 q + δ_n n, 법선 n (CAD 면 법선)."""

    def __init__(self, scene, field):
        self.scene, self.field = scene, field
        self.last_cov = np.nan

    def query(self, X):
        r = self.scene.closest(X)
        dn, ok = self.field.offset_n(r["q"], r["n"])
        q = r["q"] + dn[:, None] * r["n"]
        self.last_cov = float(ok.mean())
        return dict(q=q, n=r["n"], dist=np.linalg.norm(X - q, axis=1), dn=dn, ok=ok)


# ------------------------------------------------------------------------------------------------ helpers
def trunc_loss(p2pl, p2s, tau=TAU):
    return float(np.mean(np.where(p2s <= tau, p2pl ** 2, tau ** 2)))


def dev_eval(body_T, scenes):
    """고정 metrics() + dev 절단 손실 (선택용) — val 은 보고만."""
    m, R = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    sp_ = SETS["split"][R["idx"]]; rim = SETS["rim"][R["idx"]]
    d = sp_ == 0
    J = dict(trunc_product_dev=trunc_loss(R["p2pl"][d], R["p2s"][d]),
             trunc_rim_dev=trunc_loss(R["p2pl"][d & rim], R["p2s"][d & rim]))
    J["J_dev"] = 0.5 * (J["trunc_product_dev"] + J["trunc_rim_dev"])
    keys = ("product_all", "product_dev", "product_val", "rim_all", "rim_dev", "rim_val",
            "product_all_unfiltered", "product_val_unfiltered", "rim_all_unfiltered", "rim_val_unfiltered")
    short = {k: dict(rmse=round(m[k]["rmse_p2pl"], 5), ratio=round(m[k]["ratio"], 5)) for k in keys}
    return m, short, J


def load_rigid_init():
    Tz = np.load(EXP_DIR / RIGID_INIT / "transforms.npz")
    return {b: Tz[f"T_WC_body{b}"] for b in BODIES}


_CAM = None


def cam():
    global _CAM
    if _CAM is None:
        _CAM = camera_rays()
    return _CAM


# ------------------------------------------------------------------------------------------------ rigid
def fit_rigid(kname, T_init, n_rerender=4, outer_tol=1e-3):
    """바깥 루프: 현재 자세로 재렌더 → ICP, 최대 n_rerender 회 (자세 변화 < 1 µm 이고 ICP 수렴 시 종료).
    미종료 시 마지막 자세에서 오프셋장을 고정하고 ICP 를 수렴할 때까지 추가 실행 (고정 목적함수; 고정 시점 대비 자세 변화 field_lag 기록)."""
    rid, col, RU, RV, ginfo = cam()
    K, dom, dz = parse_cfg(kname)
    B = bodies()
    rend = Renderer(RU, RV, B, T_init)
    t0 = time.time()
    body_T, per = {}, {}
    conv_all = True
    for b, db in B.items():
        idx = DEV[LAB[DEV] == b]
        osc = db.scene().scene
        Tb = T_init[b].copy()
        outer = []
        conv = False
        for k in range(n_rerender + 1):
            frozen = k == n_rerender
            rend.render_body(b, osc, Tb)
            fld = rend.field(b, K, Tb, dom, dz)
            tgt = PsfMeshTarget(BSC[b], fld)
            Tn, info = icp(P[idx], tgt, Tb, mode="p2pl", kernel="tukey", kparam=0.3,
                           d_schedule=[(0.5, 400)] if frozen else RIGID_SCHED)
            ch = float(np.sqrt(np.mean(np.sum((transform(Tn, P[idx]) - transform(Tb, P[idx])) ** 2, 1))))
            outer.append(dict(outer=k, frozen_field=frozen, icp_converged=info["converged"], icp_iterations=info["iterations"],
                              pose_change_rms_mm=ch, fit_rmse=info["final"]["rmse"], n_corr=info["final"]["n_corr"],
                              n_field_px=fld.n_px, blur_dz_rms=fld.dz_rms, blur_dz_p95=fld.dz_p95, field_coverage=tgt.last_cov))
            Tb = Tn
            if frozen:
                conv = bool(info["converged"])
                break
            if ch < outer_tol and info["converged"]:
                conv = True
                break
        # 적합 충실도 (최종 자세 재렌더 sensor-view 표면 vs dev 점)
        field_lag = outer[-1]["pose_change_rms_mm"] if outer[-1]["frozen_field"] else 0.0
        rend.render_body(b, osc, Tb)
        fld = rend.field(b, K, Tb, dom, dz)
        X = transform(Tb, P[idx])
        c = PsfMeshTarget(BSC[b], fld).query(X)
        r = ((X - c["q"]) * c["n"]).sum(1)
        inl = c["dist"] <= TAU
        rot, tr = pose_diff(T_init[b], Tb)
        body_T[b] = Tb
        conv_all &= conv
        per[BODY_NAMES[b]] = dict(converged=conv, outer=outer, n_src=int(len(idx)), field_frozen_final=outer[-1]["frozen_field"],
                                  field_lag_mm=field_lag,
                                  fidelity_dev=dict(rmse_p2pl=float(np.sqrt(np.mean(r[inl] ** 2))), ratio=float(inl.mean()),
                                                    trunc=trunc_loss(r, c["dist"]), field_coverage=float(c["ok"].mean()),
                                                    dn_rms_at_dev=float(np.sqrt(np.mean(c["dn"] ** 2)))),
                                  delta_vs_init_rot_deg=rot, delta_vs_init_trans_mm=tr,
                                  disp_vs_init_rms_mm=float(np.sqrt(np.mean(np.sum((X - transform(T_init[b], P[idx])) ** 2, 1)))))
        f = per[BODY_NAMES[b]]
        log(f"  rigid {kname} {BODY_NAMES[b]}: conv={conv} outer={len(outer)} disp_vs_init={f['disp_vs_init_rms_mm']:.4f}mm "
            f"fid_rmse={f['fidelity_dev']['rmse_p2pl']:.4f} fid_ratio={f['fidelity_dev']['ratio']:.3f} cov={f['fidelity_dev']['field_coverage']:.3f} "
            f"dn_rms={f['fidelity_dev']['dn_rms_at_dev']:.4f}")
    fit = dict(converged=bool(conv_all), time_s=time.time() - t0, per_body=per, config=kname, blur_domain=dom, dzmax=dz, field_tol=FIELD_TOL,
               camera_grid={k: v for k, v in ginfo.items()})
    return body_T, fit


def stage_rigid(knames=None):
    T0 = load_rigid_init()
    path = OUT / "rigid_sweep.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    m0, s0, J0 = dev_eval(T0, BSC)
    out["R12_reference"] = dict(metrics=s0, J=J0)
    log("R12 ref", s0["product_dev"], s0["product_val"], J0)
    for kn in knames or SWEEP:
        bT, fit = fit_rigid(kn, T0)
        m, s, J = dev_eval(bT, BSC)
        nd = sum(v["n_src"] for v in fit["per_body"].values())
        fid_trunc = sum(v["fidelity_dev"]["trunc"] * v["n_src"] for v in fit["per_body"].values()) / nd
        out[kn] = dict(metrics=s, J=J, converged=fit["converged"], time_s=fit["time_s"], fidelity_trunc_dev=fid_trunc,
                       per_body={k: {kk: vv for kk, vv in v.items() if kk != "outer"} | dict(n_outer=len(v["outer"]), last=v["outer"][-1])
                                 for k, v in fit["per_body"].items()})
        np.savez_compressed(OUT / f"rigid_{kn}_transforms.npz", **{f"T_WC_body{b}": T for b, T in bT.items()})
        save_json(fit, OUT / f"rigid_{kn}_fit.json")
        log(f"RIGID {kn}: conv={fit['converged']} J_dev={J['J_dev']:.6f} fid_trunc={fid_trunc:.6f} | "
            f"prod dev {s['product_dev']} val {s['product_val']} | rim dev {s['rim_dev']} val {s['rim_val']}")
        save_json(out, path)
    cands = [k for k in out if k in SWEEP and k != "none"]
    if cands:
        sel = min(cands, key=lambda k: out[k]["J"]["J_dev"])
        sel_fid = min(cands, key=lambda k: out[k]["fidelity_trunc_dev"])
        out["selection"] = dict(rule="sigma>0 후보 중 J_dev=0.5*(trunc(product_dev)+trunc(rim_dev)) 최소 (고정 평가 정의, dev 점만)",
                                selected=sel, aux_fidelity_selected=sel_fid,
                                J_dev={k: out[k]["J"]["J_dev"] for k in out if k in SWEEP},
                                fidelity_trunc_dev={k: out[k]["fidelity_trunc_dev"] for k in out if k in SWEEP})
        log("SELECTION", out["selection"])
    save_json(out, path)
    return out


def stage_record_rigid(knames):
    for kn in knames:
        Tz = np.load(OUT / f"rigid_{kn}_transforms.npz")
        bT = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
        fit = json.loads((OUT / f"rigid_{kn}_fit.json").read_text())
        record(f"Y2_R12psf_{kn}", "F007/F004",
               f"Per-body rigid p2pl ICP (Tukey 0.3) vs sensor-view CAD (camera PSF {kn} offset field), init {RIGID_INIT}",
               dict(model="5 rigid bodies", target=f"exact CAD closest point + normal offset from CAD rendered on camera pixel grid, "
                    f"depth blurred with config {kn} (kernel_domain_dzmax, masked normalized conv), field_tol={FIELD_TOL}mm",
                    config=kn, field_tol_mm=FIELD_TOL, icp_kernel="tukey", kparam=0.3, schedule=RIGID_SCHED,
                    init=RIGID_INIT, outer="re-render at current pose (<=4x) until pose change < 1um, else final ICP with frozen offset field", fit_data="dev split only",
                    kernel_selection="dev only: min 0.5*(trunc(product_dev)+trunc(rim_dev)) among sigma>0",
                    eval="fixed metrics() vs ORIGINAL CAD"),
               P, SETS, bT, BSC, fit,
               hypothesis="카메라 PSF 로 흐린 CAD(sensor-view) 를 적합 대상으로 쓰면 특징부 블러 불일치가 제거되어 강체 자세가 개선된다")


# ------------------------------------------------------------------------------------------------ non-rigid
def fit_ffd3d_psf(db, b, X, Tb, rend, K, h, lam_b, lam_m, lam_0, sched, kernel, kparam, conv_disp, mu_p2p):
    """fit_ffd3d 와 동일 정규화·스케줄·수렴 판정·선형화. 잔차에 sensor-view 블러 오프셋 δ_n 만 추가 (매 반복 재렌더)."""
    t0 = time.time()
    ffd = FFD3D(db.V0.min(0), db.V0.max(0), h)
    L = ffd.bending_operator()
    E, nc = ffd.strain_operator()
    N = len(X)
    reg1 = lam_b * N / max(L.shape[0], 1) * (L.T @ L) + lam_0 * N / ffd.n * sp.eye(ffd.n)
    R3 = (sp.block_diag([reg1, reg1, reg1]) + lam_m * N / max(nc, 1) * (E.T @ E)).tocsc()
    hist, converged = [], False
    K, dom, dz = K
    fld = None
    for dm, its in sched:
        for it in range(its):
            sc = db.scene()
            if fld is None or len(hist) < FFD_RERENDER_ITERS:   # 처음 FFD_RERENDER_ITERS 반복은 매번 재렌더, 이후 오프셋장 고정
                rend.render_body(b, sc.scene, Tb)
                fld = rend.field(b, K, Tb, dom, dz)
            q0, qd, nd = db.closest_with_origin(sc, X)
            dn, ok = fld.offset_n(qd, nd)
            qs = qd + dn[:, None] * nd                       # sensor-view 표면점
            dist = np.linalg.norm(X - qs, axis=1)
            r = ((X - qs) * nd).sum(1)
            m = dist < dm
            w = kernel_weights(r[m], kernel, kparam)
            Bm = ffd.basis(q0[m])
            nm = nd[m]
            base = q0[m] + dn[m, None] * nm
            A = sp.hstack([Bm.multiply(nm[:, [0]]), Bm.multiply(nm[:, [1]]), Bm.multiply(nm[:, [2]])]).tocsr()
            bb = ((X[m] - base) * nm).sum(1)
            Aw = A.multiply(w[:, None]).tocsr()
            lhs = A.T @ Aw + R3
            rhs = Aw.T @ bb
            if mu_p2p > 0:
                Bw = Bm.multiply(w[:, None]).tocsr()
                BtB = mu_p2p * (Bm.T @ Bw)
                lhs = lhs + sp.block_diag([BtB, BtB, BtB])
                dX = X[m] - base
                rhs = rhs + mu_p2p * np.concatenate([Bw.T @ dX[:, a] for a in range(3)])
            u_new = spsolve(lhs.tocsc(), rhs).reshape(3, ffd.n).T
            du = u_new - ffd.u
            ffd.u = u_new
            db.V = db.V0 + ffd.displace(db.V0)
            disp = float(np.sqrt(np.mean(np.sum((Bm @ du) ** 2, 1))))
            hist.append(dict(d_max=dm, it=it, n_corr=int(m.sum()), rmse=float(np.sqrt(np.mean(r[m] ** 2))), disp_rms=disp,
                             field_coverage=float(ok.mean()), dn_rms=float(np.sqrt(np.mean(dn ** 2))), blur_dz_rms=fld.dz_rms,
                             rerendered=len(hist) < FFD_RERENDER_ITERS))
            if disp < conv_disp:
                converged = True
                break
    return ffd, dict(converged=converged, iterations=len(hist), final=hist[-1], history=hist, time_s=time.time() - t0,
                     h=h, lam_b=lam_b, lam_m=lam_m, lam_0=lam_0, n_ctrl=ffd.n, mu_p2p=mu_p2p, rerender_iters=FFD_RERENDER_ITERS)


def stage_nonrigid(knames, do_record=True):
    rid, col, RU, RV, ginfo = cam()
    res = {}
    for kn in knames:
        K = parse_cfg(kn)
        Tz = np.load(OUT / f"rigid_{kn}_transforms.npz")
        body_T = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
        B = bodies()
        rend = Renderer(RU, RV, B, body_T)      # 가림: 다른 body 는 이 커널의 강체 자세(비변형)
        c = FFD_CFG
        infos, shapes, conv, t_fit = {}, {}, True, 0.0
        for b, db in B.items():
            idx = DEV[LAB[DEV] == b]
            X = transform(body_T[b], P[idx])
            ffd, info = fit_ffd3d_psf(db, b, X, body_T[b], rend, K, c["h"], c["lam_b"], c["lam_m"], c["lam_0"], c["sched"],
                                      c["kernel"], c["kparam"], c["conv_disp"], c["mu_p2p"])
            conv &= info["converged"]
            t_fit += info["time_s"]
            infos[BODY_NAMES[b]] = {k: v for k, v in info.items() if k != "history"}
            shapes[BODY_NAMES[b]] = shape_metrics(db)
            log(f"  ffd {kn} {BODY_NAMES[b]}: conv={info['converged']} it={info['iterations']} rmse_fit={info['final']['rmse']:.4f} "
                f"t={info['time_s']:.0f}s max_disp={shapes[BODY_NAMES[b]]['max_disp_mm']:.3f} strain99={shapes[BODY_NAMES[b]]['strain_p99']:.4f} "
                f"cov={info['final']['field_coverage']:.3f} dn_rms={info['final']['dn_rms']:.4f}")
        scenes = {b: db.scene() for b, db in B.items()}       # FFD 로 변형된 '원본 CAD' 메쉬
        m, s, J = dev_eval(body_T, scenes)
        gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
        gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
        shape_ok = bool(all(v["max_disp_mm"] <= MAX_DISP and v["strain_p99"] <= STRAIN_P99 and v["flipped_triangles"] == 0
                            for v in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
        res[kn] = dict(metrics=s, J=J, converged=bool(conv), shape_ok=shape_ok, gap=gap, gap_rim=gap_rim, time_s=t_fit,
                       per_body=infos, shape=shapes)
        log(f"FFD {kn}: conv={conv} shape_ok={shape_ok} gap={gap:.3f}/{gap_rim:.3f} J_dev={J['J_dev']:.6f} | prod dev {s['product_dev']} "
            f"val {s['product_val']} | rim dev {s['rim_dev']} val {s['rim_val']}")
        np.savez_compressed(OUT / f"ffd_{kn}_deformed.npz", **{f"V_body{b}_part{k}": v for b, db in B.items()
                                                               for k, v in enumerate(db.deformed_parts())})
        prev = json.loads((OUT / "nonrigid.json").read_text()) if (OUT / "nonrigid.json").exists() else {}
        prev[kn] = res[kn]
        save_json(prev, OUT / "nonrigid.json")
        if do_record:
            valid = bool(conv and shape_ok)
            fit = dict(converged=bool(conv), time_s=t_fit, per_body=infos)
            extra = dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim,
                         shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP), J_dev=J,
                         validity="VALID" if valid else "INVALID (not converged or shape inconsistent)")
            record(f"Y2_N10psf_{kn}", "F008/F007",
                   f"Rigid(Y2 {kn}) + per-body FFD3D h=5 lam_b=1 lam_m=100 mu=0.05 vs sensor-view CAD (PSF {kn} offset field)",
                   dict(model="FFD3D cubic B-spline, 3D strain sym(grad u) + curvature reg (N10 regularization)",
                        target=f"deformed CAD closest point + normal offset from deformed CAD re-rendered on camera pixel grid every "
                               f"iteration, depth blurred with config {kn} (kernel_domain_dzmax), field_tol={FIELD_TOL}mm, "
                               f"re-render first {FFD_RERENDER_ITERS} iterations then frozen offset field",
                        config=kn, field_tol_mm=FIELD_TOL,
                        h=c["h"], lam_b=c["lam_b"], lam_m=c["lam_m"], lam_0=c["lam_0"], schedule=[list(x) for x in c["sched"]],
                        icp_kernel=c["kernel"], kparam=c["kparam"], mu_p2p=c["mu_p2p"], conv_disp=c["conv_disp"],
                        rigid_init=f"Y2_R12psf_{kn} (from {RIGID_INIT})", fit_data="dev split only",
                        eval="fixed metrics() vs FFD-deformed ORIGINAL CAD meshes"),
                   P, SETS, body_T, scenes, fit, shape_ok=shape_ok, extra=extra,
                   hypothesis="PSF 로 흐린 sensor-view CAD 에 FFD 를 맞추면 변형장이 블러 불일치를 흡수하지 않아 원본 CAD 기준 평가가 개선된다",
                   deformed={b: db.deformed_parts() for b, db in B.items()},
                   notes="" if valid else "INVALID: 수렴 또는 형상 일관성 실패")
    return res


def stage_record_nonrigid(knames):
    """nonrigid_norecord 로 저장된 변형 정점(ffd_<kn>_deformed.npz)·적합 정보(nonrigid.json)로 expt.record (재적합 없음)."""
    allres = json.loads((OUT / "nonrigid.json").read_text())
    for kn in knames:
        res = allres[kn]
        Tz = np.load(OUT / f"rigid_{kn}_transforms.npz")
        body_T = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
        D = np.load(OUT / f"ffd_{kn}_deformed.npz")
        B = bodies()
        for b, db in B.items():
            db.V = np.vstack([D[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        shapes = {BODY_NAMES[b]: shape_metrics(db) for b, db in B.items()}
        assert all(abs(shapes[k]["max_disp_mm"] - res["shape"][k]["max_disp_mm"]) < 1e-9 for k in shapes)
        scenes = {b: db.scene() for b, db in B.items()}
        conv, shape_ok = bool(res["converged"]), bool(res["shape_ok"])
        valid = conv and shape_ok
        c = FFD_CFG
        fit = dict(converged=conv, time_s=res["time_s"], per_body=res["per_body"])
        extra = dict(shape=shapes, generalization_gap_product=res["gap"], generalization_gap_rim=res["gap_rim"],
                     shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP), J_dev=res["J"],
                     validity="VALID" if valid else "INVALID (not converged or shape inconsistent)")
        hyp = ("대조군: δ=0 (블러 없음) — 이 스크립트의 FFD 재구현이 N10 (fit_ffd3d) 과 같은 해를 주는지 확인" if kn == "none" else
               "PSF 로 흐린 sensor-view CAD 에 FFD 를 맞추면 변형장이 블러 불일치를 흡수하지 않아 원본 CAD 기준 평가가 개선된다")
        record(f"Y2_N10psf_{kn}", "F008/F007",
               f"Rigid(Y2 {kn}) + per-body FFD3D h=5 lam_b=1 lam_m=100 mu=0.05 vs sensor-view CAD (PSF {kn} offset field)",
               dict(model="FFD3D cubic B-spline, 3D strain sym(grad u) + curvature reg (N10 regularization)",
                    target=f"deformed CAD closest point + normal offset from deformed CAD re-rendered on camera pixel grid, "
                           f"depth blurred with config {kn} (kernel_domain_dzmax), field_tol={FIELD_TOL}mm, "
                           f"re-render first {FFD_RERENDER_ITERS} iterations then frozen offset field",
                    config=kn, field_tol_mm=FIELD_TOL,
                    h=c["h"], lam_b=c["lam_b"], lam_m=c["lam_m"], lam_0=c["lam_0"], schedule=[list(x) for x in c["sched"]],
                    icp_kernel=c["kernel"], kparam=c["kparam"], mu_p2p=c["mu_p2p"], conv_disp=c["conv_disp"],
                    rigid_init=f"Y2 rigid {kn} (from {RIGID_INIT})", fit_data="dev split only",
                    kernel_selection="dev only (rigid sweep): min 0.5*(trunc(product_dev)+trunc(rim_dev)) among sigma>0",
                    eval="fixed metrics() vs FFD-deformed ORIGINAL CAD meshes"),
               P, SETS, body_T, scenes, fit, shape_ok=shape_ok, extra=extra, hypothesis=hyp,
               deformed={b: db.deformed_parts() for b, db in B.items()},
               notes="" if valid else "INVALID: 수렴 또는 형상 일관성 실패")


if __name__ == "__main__":
    st, *args = sys.argv[1:]
    if st == "record_nonrigid":
        stage_record_nonrigid(args)
        sys.exit(0)
    if st == "rigid":
        stage_rigid(args or None)
    elif st == "record_rigid":
        stage_record_rigid(args)
    elif st == "nonrigid":
        stage_nonrigid(args)
    elif st == "nonrigid_norecord":
        stage_nonrigid(args, do_record=False)
    else:
        raise SystemExit(st)
