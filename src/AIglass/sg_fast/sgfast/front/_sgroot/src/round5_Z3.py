"""F007 round5 / Z3: PCD 결측 픽셀(구멍) 보간점을 '추가 적합 구속'으로만 사용 (평가에는 절대 미사용).

가설: 구조광 그림자·저반사로 빠진 픽셀 때문에 일부 방향(템플 길이 방향 미끄럼, 측벽 등)의 구속이 사라진다.
      측정점으로 둘러싸인 구멍을 같은 표면으로 보간(inpainting)해 낮은 가중치의 적합점으로 추가하면
      강체 자세·비강체 변형이 안정되고(블록 부트스트랩 퍼짐 감소) 고정 평가 지표가 개선된다.
방법 (CAD 미사용 보간 + CAD 위상 게이트):
  1) 픽셀 격자 복원(results/f007_diag/spectral/pixel_grid.npz, 747x1032). 결측 = PCD 에 점이 없는 픽셀.
     광선 방향 (X/z, Y/z) 은 측정점에서 (col,row) 6차 다항식으로 적합(최대 오차 < 2e-6 rad, 500 mm 에서 < 1 µm).
  2) 결측 8-연결 성분 = 구멍. 구멍 주변 2 px 링의 측정 픽셀 중 한 제품 body b 라벨 비율 >= 0.9 인 구멍만 대상
     (지그/다른 body 와 맞닿은 구멍 = 깊이 불연속(그림자 에지)·지그 구멍 → 제외).
     링 4 px 띠의 valid body-b 점에 역깊이 w=1/z 의 2차 곡면을 맞춰 표면 연속성 검사(RMS·최대 잔차, mm 환산),
     구멍 반경(거리변환 최대) <= R_MAX px.
  3) 보간: 역깊이 w 를 2차 곡면 사전값 대비 잔차 e 로 바꿔 Dirichlet(링 valid body-b 측정값) 조건의
     {quadric(사전값만), harmonic(Δe=0), biharmonic(Δ²e=0)} 중 하나로 채움. 방법·띠 폭은 **dev 블록에서만**
     '측정 픽셀을 실제 구멍 모양으로 가려 복원' 검증 오차로 선택(실데이터 자기검증, CAD 미사용).
  4) CAD 위상 게이트 (R12 자세): 보간 픽셀의 카메라 광선이 처음 맞는 CAD 가 같은 body b 의 윗면(입사각 cos>=0.5)이고
     |보간 깊이 - CAD 깊이| <= 1 mm 인 픽셀만 사용(관통 개구부 너머 자석/지그를 표면으로 메우는 것 방지).
     게이트로 제거된 픽셀로부터 2 px 이내 보간점도 제거(CAD 예측 개구부 경계에 자세를 고정시키는 효과 방지).
  5) 분할: 보간점도 F002 와 같은 규칙(라벨링 자세 T_body{b} 의 body 국소 x,z 10 mm 체커보드)으로 split 을 매기고
     split==0(dev 블록) 보간점만 적합에 사용 → val 분리 유지.
  6) 적합: 강체 = R12 설정(p2pl, Tukey 0.3, SCHED, 같은 seed 의 multi-start) + 보간점 가중치 W_FILL,
     후보 선택은 **측정 dev 점만**의 절단 이차 손실(R12 와 동일 기준). 비강체 = Y3 body 별 선택 설정
     (FFD3D, mu_p2p 0.05, schedule ((0.75,15),(0.5,45)), Tukey 0.3) 을 가중 데이터항으로 재적합(이 파일의 가중 복제본,
     수학은 nonrigid.fit_ffd3d 와 같고 데이터 가중치만 추가, 정규화 스케일 N 은 가중치 합).
  7) 평가: expt.record() 에 원래 guided1.0 PCD(측정점)만 넘긴다 — 보간점은 평가 집합에 들어가지 않는다.
  8) 자세 안정성: 하우징 3 body, 10 mm 블록 부트스트랩(같은 난수의 쌍대 표본) 보간점 유/무 테두리 위치 퍼짐.

사용: cd src && SG_SERIES=v3 SG_PCD_FILTER=guided1.0 SG_RIGID_INIT=R12_piecewise_tukey_multistart \
      ../.venv/bin/python round5_Z3.py [fill|rigid|nonrigid|bootstrap|nearmiss|summary|all]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

assert os.environ.get("SG_SERIES") == "v3" and os.environ.get("SG_PCD_FILTER") == "guided1.0", "v3/guided1.0 환경 필요"
RIGID = os.environ.get("SG_RIGID_INIT", "R12_piecewise_tukey_multistart")
assert RIGID == "R12_piecewise_tukey_multistart"

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "f007_round5" / "Z3"
PIXGRID = ROOT / "results" / "f007_diag" / "spectral" / "pixel_grid.npz"
H_IMG, W_IMG = 747, 1032
PITCH_RAD = 4.016e-4
BODY_IDS = (1, 2, 3, 4, 5)
HOUSING = (1, 2, 3)

# 구멍 선택 (CAD 미사용)
RING_PX = 2           # 순도 판정 링
PURITY = 0.9          # 링 측정 픽셀 중 body b 라벨 비율
R_MAX = 10.0          # 구멍 반경(px) 상한 (~2 mm)
CV_RMS = 0.15         # 링 교차검증 깊이 오차 RMS 상한 (mm) — 측정 잡음(제품 0.04–0.08 mm, 구멍 주변 더 큼) 수준
CV_MAX = 0.60         # 링 교차검증 최대 오차 상한 (mm) — 깊이 단차(불연속) 배제
MIN_KNOWN = 8
# CAD 위상 게이트
GATE_INC = 0.5
GATE_DEPTH = 1.0
GATE_ERODE = 2
# 적합
W_FILL = 0.3
SPLIT_BLOCK = 10.0
SCHED_NR = ((0.75, 15), (0.5, 45))
MU = 0.05
LAM0 = 1e-6
TAU = 0.3
CONV_DISP = 1e-3

METHODS = [("quadric", 4), ("quadric", 6), ("harmonic", 4), ("biharmonic", 4), ("biharmonic", 6)]


# ============================================================================ 픽셀 격자 / 광선
def _feats(c, r, deg=6):
    u = (np.asarray(c, float) - 516.0) / 516.0
    v = (np.asarray(r, float) - 373.0) / 373.0
    return np.stack([u ** i * v ** j for i in range(deg + 1) for j in range(deg + 1 - i)], 1)


def load_grid():
    from common import load_pcd, load_points
    from evaluate import load_sets
    P = load_points()     # guided1.0 (적합·보간에 사용하는 점)
    P0 = load_pcd()       # 원본 (광선 모델 적합 — guided 필터는 광선 방향을 바꾸지 않음)
    S = load_sets()
    g = np.load(PIXGRID)
    row, col = g["row"].astype(np.int64), g["col"].astype(np.int64)
    A = _feats(col, row)
    ca = np.linalg.lstsq(A, P0[:, 0] / P0[:, 2], rcond=None)[0]
    cb = np.linalg.lstsq(A, P0[:, 1] / P0[:, 2], rcond=None)[0]
    ray_res = np.r_[np.abs(A @ ca - P0[:, 0] / P0[:, 2]), np.abs(A @ cb - P0[:, 1] / P0[:, 2])]
    guided_ray_dev = float(max(np.abs(P[:, 0] / P[:, 2] - P0[:, 0] / P0[:, 2]).max(),
                               np.abs(P[:, 1] / P[:, 2] - P0[:, 1] / P0[:, 2]).max()))
    G = dict(P=P, S=S, row=row, col=col, ca=ca, cb=cb,
             ray_fit=dict(deg=6, max_abs_rad=float(ray_res.max()), p99_abs_rad=float(np.percentile(ray_res, 99)),
                          guided_vs_raw_ray_dev=guided_ray_dev))
    lab = np.full((H_IMG, W_IMG), -9, np.int16); lab[row, col] = S["label"]
    val = np.zeros((H_IMG, W_IMG), bool); val[row, col] = S["valid"]
    Z = np.full((H_IMG, W_IMG), np.nan); Z[row, col] = P[:, 2]
    pid = np.full((H_IMG, W_IMG), -1, np.int64); pid[row, col] = np.arange(len(P))
    G.update(lab=lab, val=val, Z=Z, pid=pid, miss=(lab == -9))
    return G


def rays(G, r, c):
    A = _feats(c, r)
    return np.c_[A @ G["ca"], A @ G["cb"], np.ones(len(A))]


# ============================================================================ 보간 엔진
def _poly2(rr, cc):
    return np.c_[np.ones(len(rr)), rr, cc, rr * rr, rr * cc, cc * cc]


def _lap_rows(centers, idx_map, H, W):
    """5-point Laplacian rows (centers: (k,2) pixel coords). 반환: (rows, cols, vals) — 모든 이웃이 idx_map>=0 인 중심만."""
    rows, cols, vals = [], [], []
    k = 0
    for (y, x) in centers:
        nb = [(y, x), (y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]
        if any(not (0 <= a < H and 0 <= b < W) or idx_map[a, b] < 0 for a, b in nb):
            continue
        rows += [k] * 5; cols += [idx_map[a, b] for a, b in nb]; vals += [-4.0, 1.0, 1.0, 1.0, 1.0]
        k += 1
    return np.array(rows, int), np.array(cols, int), np.array(vals), k


def inpaint_window(Wv, known, unknown, method, band_px, z0):
    """Wv: 창 내부 역깊이(측정값, known 에서만 유효). known/unknown: bool 창. 반환 (w_unknown, info) 또는 (None, info).
    e = (w - quadric) * z0² (mm 깊이 환산) 으로 풀어 수치 조건을 맞춘다."""
    from scipy import ndimage as ndi
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    H, W = Wv.shape
    band = ndi.binary_dilation(unknown, np.ones((3, 3)), iterations=band_px) & known
    yb, xb = np.nonzero(band)
    yu, xu = np.nonzero(unknown)
    info = dict(n_band=int(len(yb)), n_unknown=int(len(yu)))
    if len(yb) < max(MIN_KNOWN, 7):
        info["reject"] = "band_too_small"
        return None, info
    y0, x0 = yu.mean(), xu.mean()
    Ab = _poly2(yb - y0, xb - x0)
    wb = Wv[yb, xb]
    co = np.linalg.lstsq(Ab, wb, rcond=None)[0]
    res_mm = (wb - Ab @ co) * z0 ** 2
    info.update(surf_rms_mm=float(np.sqrt(np.mean(res_mm ** 2))), surf_max_mm=float(np.abs(res_mm).max()))
    prior_u = _poly2(yu - y0, xu - x0) @ co
    info["used"] = np.ones(len(yu), bool)
    if method == "quadric":
        return prior_u, info
    # e-field 잔차 (mm)
    yy, xx = np.mgrid[0:H, 0:W]
    E = (Wv - _poly2((yy - y0).ravel(), (xx - x0).ravel()).dot(co).reshape(H, W)) * z0 ** 2
    var = unknown | known
    idx = -np.ones((H, W), int)
    idx[var] = np.arange(var.sum())
    if method == "harmonic":
        centers = np.c_[yu, xu]
    else:  # biharmonic: 구멍 + 1 px 링 중심의 Laplacian 제곱합 최소
        cm = ndi.binary_dilation(unknown, np.ones((3, 3))) & var
        centers = np.c_[np.nonzero(cm)]
    rr, cc, vv, nrow = _lap_rows(centers, idx, H, W)
    nvar = int(var.sum())
    if nrow == 0:
        info["reject"] = "no_rows"
        return None, info
    L = sp.csr_matrix((vv, (rr, cc)), shape=(nrow, nvar))
    vu = idx[unknown]
    vk = idx[known]
    Lu, Lk = L[:, vu], L[:, vk]
    ek = E[known]
    eps = 1e-6
    lhs = (Lu.T @ Lu + eps * sp.eye(len(vu))).tocsc()
    rhs = -(Lu.T @ (Lk @ ek))
    eu = spsolve(lhs, rhs)
    # 어떤 행에도 등장하지 않는 미지수 = 사전값(e=0)만 결정 → 표시
    used = np.asarray(np.abs(Lu).sum(0)).ravel() > 0
    info["n_unconstrained"] = int((~used).sum())
    info["used"] = used
    w_u = prior_u + eu / z0 ** 2
    return w_u, info


# ============================================================================ (1) 구멍 선택·보간·검증·게이트
def holes(G):
    from scipy import ndimage as ndi
    miss, lab, val = G["miss"], G["lab"], G["val"]
    cc, n = ndi.label(miss, structure=np.ones((3, 3)))
    objs = ndi.find_objects(cc)
    out = []
    pad = 8
    for k, sl in enumerate(objs, 1):
        y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, H_IMG)
        x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, W_IMG)
        win = (slice(y0, y1), slice(x0, x1))
        m = cc[win] == k
        ring = ndi.binary_dilation(m, np.ones((3, 3)), iterations=RING_PX) & ~miss[win]
        L = lab[win][ring]
        cnt = Counter(L.tolist())
        top, tn = cnt.most_common(1)[0] if len(L) else (-9, 0)
        purity = tn / max(len(L), 1)
        rad = float(ndi.distance_transform_edt(np.pad(m, 1)).max())
        out.append(dict(k=k, win=(y0, y1, x0, x1), size=int(m.sum()), body=int(top), purity=float(purity),
                        ring_counts={int(a): int(b) for a, b in cnt.items()}, radius_px=rad,
                        ring_valid_frac=float(((L == top) & val[win][ring]).sum() / max(len(L), 1))))
    return cc, out


def candidate(h):
    return h["body"] >= 1 and h["purity"] >= PURITY and h["radius_px"] <= R_MAX


def fill_hole(G, cc, h, method, band_px):
    """구멍 보간. 미지수 = 구멍 픽셀 ∪ 창 내 같은 body 의 invalid 측정 픽셀(이상점은 경계값으로 쓰지 않음, 출력 안 함).
    경계값 = 같은 body valid 측정 픽셀. 다른 라벨·다른 결측 성분은 제외(행에서 빠짐).
    수용 검사(CAD 미사용) = 구멍에 맞닿은 1 px 링 valid 측정값을 가리고 나머지로 함께 복원했을 때의 오차(링 교차검증)."""
    from scipy import ndimage as ndi
    y0, y1, x0, x1 = h["win"]
    win = (slice(y0, y1), slice(x0, x1))
    hole = cc[win] == h["k"]
    same = (G["lab"][win] == h["body"]) & ~G["miss"][win]
    known = same & G["val"][win]
    extra = same & ~G["val"][win]
    Zw = G["Z"][win]
    Wv = np.where(known, 1.0 / np.where(np.isfinite(Zw), Zw, 1.0), 0.0)
    z0 = float(np.nanmedian(Zw[known])) if known.any() else 500.0
    unknown = hole | extra
    w_all, info = inpaint_window(Wv, known, unknown, method, band_px, z0)
    yu, xu = np.nonzero(unknown)
    if w_all is None:
        return None, yu[:0] + y0, xu[:0] + x0, info, z0
    sel = hole[yu, xu] & info["used"]
    info["n_extra_invalid_unknowns"] = int(extra.sum())
    info["n_hole_unconstrained"] = int((hole[yu, xu] & ~info["used"]).sum())
    # 링 교차검증
    held = ndi.binary_dilation(hole, np.ones((3, 3))) & known
    info["cv_n"] = int(held.sum())
    if held.sum() >= 3 and (known & ~held).sum() >= MIN_KNOWN:
        w_cv, icv = inpaint_window(Wv, known & ~held, unknown | held, method, band_px, z0)
        if w_cv is not None:
            yc, xc = np.nonzero(unknown | held)
            m = held[yc, xc] & icv["used"]
            err = 1.0 / w_cv[m] - Zw[yc[m], xc[m]]
            info.update(cv_rmse_mm=float(np.sqrt(np.mean(err ** 2))) if m.any() else None,
                        cv_max_mm=float(np.abs(err).max()) if m.any() else None, cv_mean_mm=float(err.mean()) if m.any() else None)
    info.pop("used", None)
    return w_all[sel], yu[sel] + y0, xu[sel] + x0, info, z0


def surface_ok(info):
    """링 교차검증 RMS <= CV_RMS, 최대 <= CV_MAX (깊이 단차·불연속이면 크게 실패)."""
    return ("reject" not in info and info.get("cv_rmse_mm") is not None and info["cv_rmse_mm"] <= CV_RMS
            and info["cv_max_mm"] <= CV_MAX)


def split_of(S, b, Xc):
    from scene import transform
    Xb = transform(S[f"T_body{b}"], Xc)
    return ((np.floor(Xb[:, 0] / SPLIT_BLOCK) + np.floor(Xb[:, 2] / SPLIT_BLOCK)).astype(int) % 2).astype(np.int8)


def mask_validation(G, cc, H, rng, n_place=12):
    """실데이터 자기검증 (CAD 미사용): 실제 후보 구멍 모양을 같은 body 의 완전 측정 영역에 옮겨 가리고 복원.
    오차 = 보간 깊이 - 측정 깊이(guided1.0) (mm). dev 배치(가려진 픽셀 중심이 split 0)만 선택에 사용."""
    from scipy import ndimage as ndi
    lab, val, miss, Z, pid, S = G["lab"], G["val"], G["miss"], G["Z"], G["pid"], G["S"]
    split_img = np.full((H_IMG, W_IMG), -1, np.int8); split_img[G["row"], G["col"]] = S["split"]
    res = {f"{m}_{bp}": dict(dev=[], val=[]) for m, bp in METHODS}
    shapes = [h for h in H if candidate(h)]
    for h in shapes:
        y0, y1, x0, x1 = h["win"]
        m = cc[y0:y1, x0:x1] == h["k"]
        ys, xs = np.nonzero(m)
        m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        pad = 8
        mp_ = np.pad(m, pad)
        need = ndi.binary_dilation(mp_, np.ones((3, 3)), iterations=6)
        good = (lab == h["body"]) & val & ~miss
        ok = ndi.binary_erosion(good, structure=need, border_value=0)
        cy, cx = np.nonzero(ok)
        if not len(cy):
            continue
        sel = rng.choice(len(cy), min(n_place, len(cy)), replace=False)
        hh, ww = mp_.shape
        for s in sel:
            ty, tx = cy[s] - hh // 2, cx[s] - ww // 2
            if ty < 0 or tx < 0 or ty + hh > H_IMG or tx + ww > W_IMG:
                continue
            win = (slice(ty, ty + hh), slice(tx, tx + ww))
            unknown = mp_.copy()
            if not good[win][unknown].all():
                continue
            known = good[win] & ~unknown
            Zw = Z[win]
            Wv = np.where(known, 1.0 / np.where(np.isfinite(Zw), Zw, 1.0), 0.0)
            z0 = float(np.nanmedian(Zw[known]))
            truth = Zw[unknown]
            sp_ = split_img[win][unknown]
            which = "dev" if np.mean(sp_ == 0) >= 0.5 else "val"
            for meth, bp in METHODS:
                w_u, info = inpaint_window(Wv, known, unknown, meth, bp, z0)
                if w_u is None:
                    continue
                err = 1.0 / w_u - truth
                res[f"{meth}_{bp}"][which].append(dict(body=h["body"], n=int(len(err)), sse=float(np.sum(err ** 2)),
                                                      max_abs=float(np.abs(err).max()), mean=float(err.mean()),
                                                      surf_ok="reject" not in info))
    summ = {}
    for key, d in res.items():
        summ[key] = {}
        for which in ("dev", "val"):
            rr = [x for x in d[which] if x["surf_ok"]]
            n = sum(x["n"] for x in rr)
            summ[key][which] = dict(n_place=len(rr), n_px=n,
                                    rmse_mm=float(np.sqrt(sum(x["sse"] for x in rr) / n)) if n else None,
                                    max_abs_mm=float(max(x["max_abs"] for x in rr)) if rr else None,
                                    mean_mm=float(sum(x["mean"] * x["n"] for x in rr) / n) if n else None)
    return summ


def gate(G, b, Xc):
    """CAD 위상 게이트 (R12 자세): 첫 교차가 body b 윗면(cos>=GATE_INC), |보간 거리-CAD 거리|<=GATE_DEPTH."""
    from expt import EXP_DIR
    from rigid_experiments import BSC, PARTS, T_JIG
    from scene import CadScene
    Tz = np.load(EXP_DIR / RIGID / "transforms.npz")
    D = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)
    t_fill = np.linalg.norm(Xc, axis=1)
    best = np.full(len(D), np.inf); who = np.full(len(D), -1); inc = np.zeros(len(D))
    nonprod = CadScene(PARTS, groups=("jig", "magnet"))
    for key, sc, T in [(0, nonprod, T_JIG)] + [(bb, BSC[bb], Tz[f"T_WC_body{bb}"]) for bb in BODY_IDS]:
        Dw = D @ T[:3, :3].T
        r = sc.raycast(np.tile(T[:3, 3], (len(D), 1)), Dw)
        t = np.where(r["hit"], r["t"], np.inf)
        u = t < best
        best[u] = t[u]; who[u] = key; inc[u] = np.abs((r["n"][u] * Dw[u]).sum(1))
    ok = (who == b) & (inc >= GATE_INC) & (np.abs(best - t_fill) <= GATE_DEPTH)
    return ok, dict(first_hit=who, inc=inc, dt=np.where(np.isfinite(best), best - t_fill, np.nan))


def run_fill():
    from scipy import ndimage as ndi
    from common import PCD_SHA256, save_json, verify_inputs
    t0 = time.time()
    inputs_before = verify_inputs()
    G = load_grid()
    cc, H = holes(G)
    rng = np.random.default_rng(5)
    val_summ = mask_validation(G, cc, H, rng)
    # dev 배치 RMSE 최소 방법 선택
    best_key = min((k for k in val_summ if val_summ[k]["dev"]["rmse_mm"] is not None),
                   key=lambda k: val_summ[k]["dev"]["rmse_mm"])
    meth, bp = best_key.rsplit("_", 1)[0], int(best_key.rsplit("_", 1)[1])
    print(f"[fill] mask validation (dev): " + ", ".join(f"{k}={v['dev']['rmse_mm']:.4f}" for k, v in val_summ.items()))
    print(f"[fill] selected method {best_key}")
    rows = []
    allF = []
    for h in H:
        rec = {k: v for k, v in h.items() if k != "win"}
        rec["candidate"] = bool(candidate(h))
        if not rec["candidate"]:
            rows.append(rec); continue
        w_u, yu, xu, info, z0 = fill_hole(G, cc, h, meth, bp)
        rec.update(info)
        rec["surface_ok"] = bool(w_u is not None and surface_ok(info))
        if rec["surface_ok"]:
            Xc = rays(G, yu, xu) / w_u[:, None]
            allF.append(dict(k=h["k"], b=h["body"], X=Xc, r=yu, c=xu))
        rows.append(rec)
    # 게이트 (body 별 일괄)
    F_list = []
    gate_stats = {}
    for b in BODY_IDS:
        items = [f for f in allF if f["b"] == b]
        if not items:
            continue
        X = np.vstack([f["X"] for f in items]); r = np.concatenate([f["r"] for f in items]); c = np.concatenate([f["c"] for f in items])
        k = np.concatenate([np.full(len(f["X"]), f["k"]) for f in items])
        ok, gi = gate(G, b, X)
        # 게이트 제거 픽셀 근방(2 px) 보간점 제거
        rej = np.zeros((H_IMG, W_IMG), bool); rej[r[~ok], c[~ok]] = True
        near = ndi.binary_dilation(rej, np.ones((3, 3)), iterations=GATE_ERODE)[r, c]
        keep = ok & ~near
        gate_stats[b] = dict(n_interp=int(len(X)), n_gate_ok=int(ok.sum()), n_keep=int(keep.sum()),
                             first_hit=dict(Counter(gi["first_hit"].tolist())),
                             n_dt_gt_1mm=int(np.sum(np.abs(np.nan_to_num(gi["dt"], nan=99)) > GATE_DEPTH)),
                             dt_keep_mean_mm=float(np.nanmean(gi["dt"][keep])) if keep.any() else None,
                             dt_keep_rms_mm=float(np.sqrt(np.nanmean(gi["dt"][keep] ** 2))) if keep.any() else None)
        sp_ = split_of(G["S"], b, X)
        F_list.append(dict(X=X[keep], body=np.full(keep.sum(), b, np.int8), split=sp_[keep], row=r[keep], col=c[keep],
                           comp=k[keep]))
    F = {key: np.concatenate([f[key] for f in F_list]) for key in F_list[0]}
    # 결측 제품 윗면 픽셀 중 보간 가능 비율 (진단; CAD R12 raycast)
    miss_r, miss_c = np.nonzero(G["miss"])
    Xm = rays(G, miss_r, miss_c) * 500.0
    first = np.full(len(Xm), -1); inc = np.zeros(len(Xm)); best = np.full(len(Xm), np.inf)
    from expt import EXP_DIR
    from rigid_experiments import BSC, PARTS, T_JIG
    from scene import CadScene
    Tz = np.load(EXP_DIR / RIGID / "transforms.npz")
    D = Xm / np.linalg.norm(Xm, axis=1, keepdims=True)
    for key, sc, T in [(0, CadScene(PARTS, groups=("jig", "magnet")), T_JIG)] + [(bb, BSC[bb], Tz[f"T_WC_body{bb}"]) for bb in BODY_IDS]:
        Dw = D @ T[:3, :3].T
        rr = sc.raycast(np.tile(T[:3, 3], (len(D), 1)), Dw)
        t = np.where(rr["hit"], rr["t"], np.inf); u = t < best
        best[u] = t[u]; first[u] = key; inc[u] = np.abs((rr["n"][u] * Dw[u]).sum(1))
    prod_top = (first >= 1) & (inc >= GATE_INC)
    filled_img = np.zeros((H_IMG, W_IMG), bool); filled_img[F["row"], F["col"]] = True
    cand_comp = {h["k"] for h in H if candidate(h)}
    in_cand = np.isin(cc[miss_r, miss_c], list(cand_comp))
    prod_dist = ndi.distance_transform_edt(~(G["lab"] >= 1))[miss_r, miss_c]
    coverage = dict(
        n_missing=int(len(miss_r)), missing_frac=float(G["miss"].mean()),
        cad_first_hit_counts={({-1: "none", 0: "jig_or_magnet"}.get(k, f"body{k}")): int(v)
                              for k, v in Counter(np.where(np.isfinite(best), first, -1).tolist()).items()},
        n_missing_product_top=int(prod_top.sum()),
        n_missing_product_top_in_candidate_holes=int((prod_top & in_cand).sum()),
        n_missing_product_top_filled=int((prod_top & filled_img[miss_r, miss_c]).sum()),
        n_missing_product_top_within_5px_of_product_outside_candidates=int((prod_top & ~in_cand & (prod_dist <= 5)).sum()),
        per_body_missing_top={int(b): int((prod_top & (first == b)).sum()) for b in BODY_IDS},
        note="CAD raycast(R12 자세) 진단: 결측 픽셀이 실제로 무엇을 보고 있었을지. 보간값 자체에는 CAD 미사용.")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "fill_points.npz", X=F["X"], body=F["body"], split=F["split"], row=F["row"], col=F["col"],
                        comp=F["comp"], method=best_key, source_sha256=PCD_SHA256, pcd_filter="guided1.0",
                        note="Z3 보간점(카메라 좌표, mm). 적합 구속 전용 — 평가 집합에는 포함되지 않음. split 0 만 적합에 사용.")
    per_body = {int(b): dict(total=int((F["body"] == b).sum()), dev=int(((F["body"] == b) & (F["split"] == 0)).sum()),
                             val=int(((F["body"] == b) & (F["split"] == 1)).sum())) for b in BODY_IDS}
    n_meas_dev = {int(b): int(((G["S"]["label"] == b) & G["S"]["valid"] & (G["S"]["split"] == 0)).sum()) for b in BODY_IDS}
    rep = dict(params=dict(RING_PX=RING_PX, PURITY=PURITY, R_MAX=R_MAX, CV_RMS=CV_RMS, CV_MAX=CV_MAX, MIN_KNOWN=MIN_KNOWN,
                           GATE_INC=GATE_INC, GATE_DEPTH=GATE_DEPTH, GATE_ERODE=GATE_ERODE, W_FILL=W_FILL, methods=METHODS),
               ray_fit=G["ray_fit"], n_holes=len(H), n_candidate_holes=int(sum(candidate(h) for h in H)),
               n_surface_ok_holes=int(sum(r.get("surface_ok", False) for r in rows)),
               reject_reasons=dict(Counter(("not_product" if r["body"] < 1 else "impure" if r["purity"] < PURITY else
                                            "too_large" if r["radius_px"] > R_MAX else
                                            "surface" if not r.get("surface_ok") else "accepted") for r in rows)),
               mask_validation=val_summ, selected_method=best_key,
               selection_rule="dev 배치(가린 픽셀 과반이 split 0)만의 깊이 RMSE 최소; val 배치는 보고 전용",
               gate=gate_stats, fill_points_per_body=per_body, measured_dev_points_per_body=n_meas_dev,
               coverage=coverage, holes=rows, time_s=time.time() - t0,
               inputs_before=inputs_before, inputs_after=verify_inputs())
    save_json(rep, OUT / "fill_report.json")
    _plot_fill(G, F, cc, H)
    print(f"[fill] holes={len(H)} candidates={rep['n_candidate_holes']} surface_ok={rep['n_surface_ok_holes']} "
          f"fill pts={len(F['X'])} dev={int((F['split'] == 0).sum())} per_body={per_body} gate={gate_stats}")
    print(f"[fill] coverage {json.dumps(coverage, default=float)}")
    return rep


def _plot_fill(G, F, cc, H):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = np.full((H_IMG, W_IMG, 3), 1.0)
    img[G["lab"] == 0] = (0.85, 0.85, 0.85)
    img[G["lab"] >= 1] = (0.55, 0.65, 0.85)
    img[G["miss"]] = (0.15, 0.15, 0.15)
    cand = np.isin(cc, [h["k"] for h in H if candidate(h)])
    img[cand] = (1.0, 0.6, 0.0)
    img[F["row"], F["col"]] = np.where((F["split"] == 0)[:, None], np.array([[0.0, 0.7, 0.2]]), np.array([[0.8, 0.0, 0.6]]))
    fig, ax = plt.subplots(figsize=(16, 11.6))
    ax.imshow(img, interpolation="nearest")
    ax.set_title("Z3 hole filling: grey=jig, blue=product, black=missing, orange=candidate interior holes,\n"
                 "green=filled (dev blocks, used), magenta=filled (val blocks, NOT used)")
    ax.set_xlabel("col"); ax.set_ylabel("row")
    plt.tight_layout(); plt.savefig(OUT / "fill_map.png", dpi=80); plt.close()


def load_fill():
    z = np.load(OUT / "fill_points.npz")
    return {k: z[k] for k in ("X", "body", "split", "row", "col")}


# ============================================================================ (2) 강체 (R12 설정 + 보간점)
def rigid(exp_id, w_fill=W_FILL, use_fill=True):
    from expt import record
    from icp import MeshTarget, icp, pose_diff
    from piecewise_experiments import dev_objective, perturb
    from rigid_experiments import BSC, DEV, LAB, P, SCHED, SETS, T_JIG
    from scene import transform
    from segment import BODIES
    F = load_fill()
    levels, n_per_level, seed = ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)), 6, 7
    rng = np.random.default_rng(seed)
    t0 = time.time()
    body_T, infos, conv = {}, {}, True
    Tr12 = np.load(__import__("expt").EXP_DIR / RIGID / "transforms.npz")
    for b, (nm, _) in BODIES.items():
        idx = DEV[LAB[DEV] == b]
        Fb = F["X"][(F["body"] == b) & (F["split"] == 0)] if use_fill else np.zeros((0, 3))
        src = np.vstack([P[idx], Fb])
        wts = np.r_[np.ones(len(idx)), np.full(len(Fb), w_fill)]
        c = transform(T_JIG, P[idx]).mean(0)
        cands = []
        if len(Fb) == 0:
            # dev 보간점 0개 → 입력이 R12 와 동일. 같은 난수 시작점을 소비만 하고 R12 해를 그대로 사용
            # (보간점 없이 이 함수를 돌리면 R12 변환과 비트 단위로 같음을 확인함: max|ΔT| = 0).
            for rot, tr in levels:
                for k in range(1 if rot == 0 else n_per_level):
                    if rot != 0:
                        perturb(T_JIG, c, rot, tr, rng)
            T12b = Tr12[f"T_WC_body{b}"]
            cands = [dict(T=T12b, obj=dev_objective(T12b, b, idx), conv=True, level="reused_R12")]
        for rot, tr in (levels if len(Fb) else ()):
            for k in range(1 if rot == 0 else n_per_level):
                T0 = T_JIG if rot == 0 else perturb(T_JIG, c, rot, tr, rng)
                Tb, info = icp(src, MeshTarget(BSC[b]), T0, mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED,
                               src_weights=wts)
                cands.append(dict(T=Tb, obj=dev_objective(Tb, b, idx), conv=info["converged"], level=(rot, tr)))
        ok = [cd for cd in cands if cd["conv"]] or cands
        best = min(ok, key=lambda cd: cd["obj"])
        body_T[b] = best["T"]
        conv &= best["conv"]
        Xb = transform(best["T"], P[idx])
        disp = [float(np.sqrt(np.mean(np.sum((transform(cd["T"], P[idx]) - Xb) ** 2, 1)))) for cd in cands]
        T12 = Tr12[f"T_WC_body{b}"]
        rot12, tr12 = pose_diff(T12, best["T"])
        d12 = np.linalg.norm(transform(best["T"], P[idx]) - transform(T12, P[idx]), axis=1)
        infos[nm] = dict(n_starts=len(cands), best_level=best["level"], best_dev_obj_measured=best["obj"],
                         n_converged=int(sum(cd["conv"] for cd in cands)), n_within_0p01mm=int(sum(d < 0.01 for d in disp)),
                         n_src_measured=int(len(idx)), n_src_fill=int(len(Fb)), w_fill=w_fill,
                         vs_R12=dict(rot_deg=rot12, trans_mm_at_W_origin=tr12, dev_point_disp_mean_mm=float(d12.mean()),
                                     dev_point_disp_max_mm=float(d12.max())))
        print(f"  [{exp_id}] {nm}: fill={len(Fb)} obj={best['obj']:.6f} vsR12 disp mean={d12.mean():.4f} max={d12.max():.4f} "
              f"conv={infos[nm]['n_converged']}/{len(cands)}")
    fit = dict(converged=bool(conv), time_s=time.time() - t0, per_body=infos,
               selection="measured dev points only: mean(min(r^2, 0.3^2)) (R12 와 동일 기준; 보간점은 선택에 미사용)")
    params = dict(model="5 rigid bodies, multi-start (R12 settings) + Z3 hole-fill points as extra weighted constraints",
                  kernel="tukey", kparam=0.3, schedule=SCHED, levels=[list(l) for l in levels], n_per_level=n_per_level,
                  seed=seed, w_fill=w_fill if use_fill else 0.0, fill="results/f007_round5/Z3/fill_points.npz (split 0 only)",
                  eval_points="unchanged guided1.0 PCD fixed evaluation set (fill points never evaluated)")
    rec, _ = record(exp_id, "F007/Z3", f"Piecewise rigid R12-multistart + hole-fill constraints (w={w_fill})", params, P, SETS,
                    body_T, BSC, fit, hypothesis="구멍 보간점(저가중 추가 구속)으로 강체 자세가 안정·개선된다",
                    notes="보간점은 dev 블록만 적합에 사용, 평가·선택에 미사용. 평가점은 수정하지 않음.")
    np.savez_compressed(OUT / f"{exp_id}_transforms.npz", **{f"T_WC_body{b}": T for b, T in body_T.items()})
    return rec


# ============================================================================ (3) 비강체 (Y3 설정, 가중 FFD3D)
def fit_ffd3d_w(body, X, wd, h, lam_b, lam_m, lam_0=LAM0, d_schedule=SCHED_NR, kernel="tukey", kparam=0.3,
                conv_disp=CONV_DISP, mu_p2p=MU):
    """nonrigid.fit_ffd3d 와 같은 수학 + 점별 데이터 가중치 wd (정규화 스케일 N = sum(wd))."""
    import scipy.sparse as sp
    import nonrigid
    from icp import kernel_weights
    t0 = time.time()
    ffd = nonrigid.FFD3D(body.V0.min(0), body.V0.max(0), h)
    L = ffd.bending_operator()
    E, nc = ffd.strain_operator()
    N = float(np.sum(wd))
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
            w = kernel_weights(r[m], kernel, kparam) * wd[m]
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
            u_new = nonrigid.spsolve(lhs.tocsc(), rhs).reshape(3, ffd.n).T
            du = u_new - ffd.u
            ffd.u = u_new
            body.V = body.V0 + ffd.displace(body.V0)
            disp = float(np.sqrt(np.mean(np.sum((Bm @ du) ** 2, 1))))
            hist.append(dict(d_max=dm, it=it, n_corr=int(m.sum()), rmse=float(np.sqrt(np.mean(r[m] ** 2))), disp_rms=disp))
            if disp < conv_disp:
                converged = True
                break
    return ffd, dict(converged=converged, iterations=len(hist), final=hist[-1], history=hist, time_s=time.time() - t0,
                     h=h, lam_b=lam_b, lam_m=lam_m, lam_0=lam_0, n_ctrl=ffd.n, mu_p2p=mu_p2p, N_eff=N)


def _nr_task(task):
    b, cfg, rigid_npz, w_fill = task
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import round4_Y3 as Y3
    Y3._patch()
    from nonrigid import DeformableBody, shape_metrics
    from nonrigid_experiments import MAX_DISP, STRAIN_P99
    from rigid_experiments import DEV, LAB, P, PARTS
    from scene import transform
    from segment import BODIES
    T = np.load(rigid_npz)[f"T_WC_body{b}"]
    F = load_fill()
    idx = DEV[LAB[DEV] == b]
    Fb = F["X"][(F["body"] == b) & (F["split"] == 0)]
    X = transform(T, np.vstack([P[idx], Fb]))
    wd = np.r_[np.ones(len(idx)), np.full(len(Fb), w_fill)]
    db = DeformableBody([p for p in PARTS if p["name"] in BODIES[b][1]])
    assert cfg["model"] == "ffd3d"
    _, info = fit_ffd3d_w(db, X, wd, cfg["h"], cfg["lam_b"], cfg["lam_m"])
    sm = shape_metrics(db)
    shape_ok = bool(sm["max_disp_mm"] <= MAX_DISP and sm["strain_p99"] <= STRAIN_P99 and sm["flipped_triangles"] == 0)
    f = info["history"][-1]
    conv_strict = bool(f["d_max"] == SCHED_NR[-1][0] and f["disp_rms"] < CONV_DISP)
    sc = db.scene()
    dev_meas = Y3._stats(sc.closest(X[:len(idx)]))
    fill_stats = Y3._stats(sc.closest(X[len(idx):])) if len(Fb) else None
    res = dict(body=b, cfg=cfg, shape=sm, shape_ok=shape_ok, converged_strict=conv_strict, dev_measured=dev_meas,
               fill_dev=fill_stats, n_dev=int(len(idx)), n_fill=int(len(Fb)),
               info={k: v for k, v in info.items() if k != "history"})
    print(f"  [nr] body{b} conv={conv_strict} shape={shape_ok} it={info['iterations']} t={info['time_s']:.0f}s "
          f"dev_loss={dev_meas['loss_trunc']:.5f}", flush=True)
    return b, res, db.V.copy()


def nonrigid_fit(exp_id, rigid_exp, w_fill=W_FILL, nproc=5):
    from expt import BODY_NAMES, EXP_DIR, record
    from evaluate import metrics
    from nonrigid_experiments import GEN_GAP, MAX_DISP, STRAIN_P99, bodies
    from rigid_experiments import P, SETS
    sel = json.loads((ROOT / "results/f007_round4/Y3/selection.json").read_text())["selection"]
    sel = {int(b): v for b, v in sel.items()}
    rigid_npz = EXP_DIR / rigid_exp / "transforms.npz"
    Tz = np.load(rigid_npz)
    body_T = {b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}
    t0 = time.time()
    # 입력이 Y3 와 비트 단위로 같은 body(dev 보간점 0개 ∧ 강체 변환 = R12) 는 Y3 결과를 그대로 재사용(결정적 동일 계산).
    F = load_fill()
    T12 = np.load(EXP_DIR / RIGID / "transforms.npz")
    y3_dir = EXP_DIR / "Y3_perbody_devsel_trunc"
    y3 = json.loads((y3_dir / "record.json").read_text())
    y3V = np.load(y3_dir / "deformed_vertices.npz")
    reuse = [b for b in BODY_IDS if int(((F["body"] == b) & (F["split"] == 0)).sum()) == 0
             and np.array_equal(body_T[b], T12[f"T_WC_body{b}"]) and y3["params"]["body_models"][BODY_NAMES[b]] == sel[b]["cfg"]]
    tasks = [(b, sel[b]["cfg"], str(rigid_npz), w_fill) for b in (2, 3, 1, 5, 4) if b not in reuse]
    print(f"   reuse Y3 (identical inputs): {[BODY_NAMES[b] for b in reuse]}; refit: {[BODY_NAMES[t[0]] for t in tasks]}")
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(nproc, len(tasks))) as pool:
        outs = pool.map(_nr_task, tasks)
    wall = time.time() - t0
    B = bodies()
    infos, shapes, conv, t_fit = {}, {}, True, 0.0
    per = {}
    for b in reuse:
        nm = BODY_NAMES[b]
        nparts = len(B[b].parts)
        B[b].V = np.vstack([y3V[f"V_body{b}_part{k}"] for k in range(nparts)])
        assert B[b].V.shape == B[b].V0.shape
        yi = y3["fit"]["per_body"][nm]
        infos[nm] = dict(yi, reused_from="Y3_perbody_devsel_trunc (identical inputs: no dev fill points, rigid T == R12)",
                         n_fill=0)
        shapes[nm] = y3["extra"]["shape"][nm]
        conv &= bool(yi["converged_strict"])
        per[nm] = dict(reused_from_Y3=True)
    for b, res, V in outs:
        B[b].V = V
        nm = BODY_NAMES[b]
        infos[nm] = dict(res["info"], model=sel[b]["cfg"], converged_strict=res["converged_strict"], n_dev=res["n_dev"],
                         n_fill=res["n_fill"])
        shapes[nm] = res["shape"]
        conv &= res["converged_strict"]
        t_fit += res["info"]["time_s"]
        per[nm] = dict(dev_measured=res["dev_measured"], fill_dev=res["fill_dev"], shape_ok=res["shape_ok"])
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    fit = dict(converged=bool(conv), time_s=t_fit, wall_s=wall, per_body=infos,
               convergence_rule="strict: last schedule stage d_max=0.5 reached and disp_rms<1e-3 mm")
    extra = dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim,
                 shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP), per_body_fit_stats=per,
                 rigid_init=rigid_exp, y3_selection="results/f007_round4/Y3/selection.json (재선택 없음)")
    params = dict(model="per-body FFD3D (Y3 selected configs) with weighted data term; hole-fill points as extra constraints",
                  body_models={BODY_NAMES[b]: sel[b]["cfg"] for b in BODY_IDS}, lam_0=LAM0, mu_p2p=MU, schedule=SCHED_NR,
                  kernel="tukey", kparam=0.3, rigid_init=rigid_exp, w_fill=w_fill,
                  fit_data="dev measured points (w=1) + dev-block fill points (w=w_fill)",
                  regularization_scale="N = sum of data weights",
                  eval_points="unchanged guided1.0 PCD fixed evaluation set (fill points never evaluated)")
    rec, _ = record(exp_id, "F008/F007/Z3", f"Rigid({rigid_exp}) + Y3 per-body FFD3D + hole-fill constraints (w={w_fill})",
                    params, P, SETS, body_T, scenes, fit,
                    hypothesis="구멍 보간점을 저가중 추가 구속으로 쓰면 비강체 변형이 안정되고 val 지표가 개선된다",
                    notes="보간점은 dev 블록만 적합에 사용, 평가·선택에 미사용. Y3 설정 재사용(재선택 없음).",
                    shape_ok=shape_ok, extra=extra, deformed={b: db.deformed_parts() for b, db in B.items()})
    print(f"   gap prod {gap:.3f} rim {gap_rim:.3f} wall {wall:.0f}s")
    return rec


# ============================================================================ (4) 블록 부트스트랩 (보간점 유/무)
_BW = {}


def _bs_init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from evaluate import residuals
    from expt import EXP_DIR
    from rigid_experiments import BSC, DEV, LAB, P, SCHED, SETS
    Tz = np.load(EXP_DIR / RIGID / "transforms.npz")
    T12 = {b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}
    _BW.update(P=P, DEV=DEV, LAB=LAB, SETS=SETS, BSC=BSC, SCHED=SCHED, T12=T12, F=load_fill())


def _block_keys(S, b, Xc):
    from scene import transform
    Xs = transform(S[f"T_body{b}"], Xc)
    return np.c_[np.floor(Xs[:, 0] / SPLIT_BLOCK), np.floor(Xs[:, 2] / SPLIT_BLOCK)].astype(np.int64)


def _bs_task(task):
    b, rep, seed, w_fill = task
    from icp import MeshTarget, icp
    P, DEV, LAB, S = _BW["P"], _BW["DEV"], _BW["LAB"], _BW["SETS"]
    F = _BW["F"]
    idx = DEV[LAB[DEV] == b]
    Fb = F["X"][(F["body"] == b) & (F["split"] == 0)]
    km, kf = _block_keys(S, b, P[idx]), _block_keys(S, b, Fb)
    keys, inv_ = np.unique(np.vstack([km, kf]), axis=0, return_inverse=True)
    inv_ = inv_.ravel()
    gm, gf = inv_[:len(km)], inv_[len(km):]
    Gm = np.unique(gm)                     # 측정 dev 점이 있는 블록만 표본 대상 (보간점만 있는 블록은 없음 확인)
    rng = np.random.default_rng([seed, b, rep])
    draw = rng.choice(Gm, len(Gm), replace=True)
    cnt = np.bincount(draw, minlength=len(keys)).astype(float)
    out = {}
    for cond in ("measured", "measured+fill"):
        if cond == "measured+fill" and not len(Fb):   # dev 보간점 없음 → 입력 동일, 결과 동일
            out[cond] = out["measured"]
            continue
        w = cnt[gm]
        src = P[idx]
        if cond == "measured+fill" and len(Fb):
            src = np.vstack([src, Fb]); w = np.r_[w, w_fill * cnt[gf]]
        s = w > 0
        T, info = icp(src[s], MeshTarget(_BW["BSC"][b]), _BW["T12"][b], mode="p2pl", kernel="tukey", kparam=0.3,
                      d_schedule=_BW["SCHED"], src_weights=w[s])
        out[cond] = (T, bool(info["converged"]))
    return b, rep, out, int(len(Gm)), int(np.setdiff1d(np.unique(gf), Gm).size)


def bootstrap(n_rep=30, seed=17, w_fill=W_FILL, nproc=8):
    from common import save_json
    from evaluate import residuals
    from expt import EXP_DIR
    from rigid_experiments import BSC, P, SETS
    from scene import inv, transform
    Tz = np.load(EXP_DIR / RIGID / "transforms.npz")
    T12 = {b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}
    R = residuals(P, SETS, T12, BSC, "product")
    rim = SETS["rim"][R["idx"]]
    t0 = time.time()
    tasks = [(b, k, seed, w_fill) for b in HOUSING for k in range(n_rep)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(nproc, initializer=_bs_init) as pool:
        outs = pool.map(_bs_task, tasks)
    res = {}
    poses = {}
    for b in HOUSING:
        rr = [o for o in outs if o[0] == b]
        rr.sort(key=lambda o: o[1])
        m = (R["body"] == b) & rim
        Q, Nn = R["q"][m], R["n"][m]
        n_cam = Nn @ T12[b][:3, :3]          # 법선을 카메라 좌표로 (회전만)
        res[b] = dict(n_blocks=rr[0][3], n_fill_only_blocks=rr[0][4], n_rep=len(rr))
        for cond in ("measured", "measured+fill"):
            Ts = np.array([o[2][cond][0] for o in rr])
            conv = [o[2][cond][1] for o in rr]
            Y = np.stack([transform(inv(T), Q) for T in Ts])
            dev = Y - Y.mean(0)
            sd3 = np.sqrt((dev ** 2).sum(2).mean(0))
            sdn = np.sqrt(((dev * n_cam[None]).sum(2) ** 2).mean(0))
            # 6 자세 파라미터 퍼짐 (W 보정 D=T T12^-1, body 중심)
            from scipy.spatial.transform import Rotation
            c = transform(T12[b], P[(SETS["label"] == b) & SETS["valid"]]).mean(0)
            prm = []
            for T in Ts:
                D = T @ inv(T12[b])
                prm.append(np.r_[np.degrees(Rotation.from_matrix(D[:3, :3]).as_rotvec()), D[:3, :3] @ c + D[:3, 3] - c])
            prm = np.array(prm)
            res[b][cond] = dict(rim_sd3d_mean_mm=float(sd3.mean()), rim_sd3d_max_mm=float(sd3.max()),
                                rim_sd_normal_mean_mm=float(sdn.mean()), rim_sd_normal_max_mm=float(sdn.max()),
                                pose_sd=dict(zip(["rx_deg", "ry_deg", "rz_deg", "tx_mm", "ty_mm", "tz_mm"], prm.std(0).tolist())),
                                converged_frac=float(np.mean(conv)))
            poses[f"b{b}_{cond}"] = Ts
        a, f = res[b]["measured"], res[b]["measured+fill"]
        res[b]["ratio_fill_over_measured_sd3d_mean"] = f["rim_sd3d_mean_mm"] / a["rim_sd3d_mean_mm"]
        print(f"  [boot] body{b}: rim sd3d mean {a['rim_sd3d_mean_mm']:.4f} -> {f['rim_sd3d_mean_mm']:.4f} "
              f"(normal {a['rim_sd_normal_mean_mm']:.4f} -> {f['rim_sd_normal_mean_mm']:.4f})")
    doc = dict(setting=dict(n_rep=n_rep, seed=seed, w_fill=w_fill, block_mm=SPLIT_BLOCK, start="R12 transform",
                            icp="p2pl, Tukey 0.3, SCHED (R12 settings)", paired="같은 블록 추출을 두 조건에 공통 사용",
                            rim_points="R12 자세에서 테두리 평가점의 CAD 최근접점 q (W) → inv(T)·q 카메라 좌표 퍼짐"),
               per_body={str(b): v for b, v in res.items()}, time_s=time.time() - t0)
    save_json(doc, OUT / "bootstrap.json")
    np.savez_compressed(OUT / "bootstrap_poses.npz", **poses)
    return doc


# ============================================================================ (5) 결측 근접도별 잔차 (진단)
def nearmiss(exps):
    from scipy import ndimage as ndi
    from common import save_json
    from evaluate import load_sets
    from expt import EXP_DIR
    G = load_grid()
    S = G["S"]
    dpx = ndi.distance_transform_edt(~G["miss"])[G["row"], G["col"]]
    dmm = dpx * G["P"][:, 2] * PITCH_RAD
    bins = [(0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 1e9)]
    out = {}
    for e in exps:
        z = np.load(EXP_DIR / e / "residuals.npz")
        idx, p2pl, p2s = z["idx"], z["p2pl"].astype(float), z["p2s"].astype(float)
        sp_ = S["split"][idx]
        d = dmm[idx]
        o = {}
        for sn, sm in (("all", np.ones(len(idx), bool)), ("val", sp_ == 1)):
            for lo, hi in bins:
                m = sm & (d >= lo) & (d < hi)
                inl = m & (p2s <= TAU)
                o[f"{sn}_{lo}-{hi if hi < 1e8 else 'inf'}"] = dict(
                    n=int(m.sum()), ratio=float(inl.sum() / max(m.sum(), 1)),
                    rmse=float(np.sqrt(np.mean(p2pl[inl] ** 2))) if inl.any() else None,
                    sq_err_share=None)
            tot = np.sum(np.where(sm & (p2s <= TAU), p2pl ** 2, 0))
            for lo, hi in bins:
                m = sm & (d >= lo) & (d < hi) & (p2s <= TAU)
                o[f"{sn}_{lo}-{hi if hi < 1e8 else 'inf'}"]["sq_err_share"] = float(np.sum(p2pl[m] ** 2) / tot)
        out[e] = o
        print(e, {k: (round(v["rmse"], 4) if v["rmse"] else None, round(v["ratio"], 3)) for k, v in o.items()})
    save_json(dict(definition="평가점(product valid)의 가장 가까운 결측 픽셀까지 거리(픽셀 격자 EDT × z × 4.016e-4 rad)",
                   per_exp=out), OUT / "nearmiss.json")
    return out


# ============================================================================ (6) 요약
KEYS = ("product_all", "product_val", "rim_all", "rim_val", "product_all_unfiltered", "product_val_unfiltered",
        "rim_all_unfiltered", "rim_val_unfiltered")


def summary(exps, refs=("R12_piecewise_tukey_multistart", "Y3_perbody_devsel_trunc", "Y5_combined_perbody_cfgobj")):
    from common import save_json
    from expt import EXP_DIR
    rows = {}
    for e in list(refs) + list(exps):
        f = EXP_DIR / e / "record.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        m, rm = r["metrics"], r.get("metrics_rawpcd") or {}
        rows[e] = dict(converged=r["converged"], shape_consistency=r["shape_consistency"], pass_all=r["pass_all"],
                       **{k: dict(rmse=m[k].get("rmse_p2pl"), ratio=m[k]["ratio"], n_corr=m[k]["n_corr"],
                                  max_abs_p2pl=m[k].get("max_abs_p2pl"), max_p2s_all=m[k].get("max_p2s_all"),
                                  raw_rmse=rm.get(k, {}).get("rmse_p2pl"), raw_ratio=rm.get(k, {}).get("ratio"),
                                  raw_max_abs_p2pl=rm.get(k, {}).get("max_abs_p2pl"),
                                  raw_max_p2s_all=rm.get(k, {}).get("max_p2s_all")) for k in KEYS},
                       per_body={nm: dict(rmse=m.get(f"body_{nm}", {}).get("rmse_p2pl"), ratio=m.get(f"body_{nm}", {}).get("ratio"))
                                 for nm in ("COVER_REAR", "TEMPLE_L", "TEMPLE_R", "SPK_R", "SPK_L")},
                       gen_gap=r.get("extra", {}).get("generalization_gap_product"),
                       gen_gap_rim=r.get("extra", {}).get("generalization_gap_rim"))
    doc = dict(rows=rows)
    for f in ("fill_report.json", "bootstrap.json", "nearmiss.json", "refine_diag.json"):
        p = OUT / f
        if p.exists():
            d = json.loads(p.read_text())
            doc[f.split(".")[0]] = {k: v for k, v in d.items() if k != "holes"}
    save_json(doc, OUT / "summary.json")
    for e, r in rows.items():
        print(f"{e:45s} " + " ".join(f"{k}={r[k]['rmse']:.4f}/{r[k]['ratio']:.3f}" for k in ("product_val", "rim_val", "product_all", "rim_all")))
    return doc


# ============================================================================ (7) 진단: R12 자세에서 단일 시작 국소 재적합 (다중 시작 분지 전환과 분리)
def refine_diag(w_list=(0.0, 0.3, 1.0)):
    """R12 변환에서 한 번만 ICP(R12 설정) — 보간점 가중치별 자세 변화(측정 dev 점 변위)와 측정 dev 목적함수.
    w=0 은 대조군(보간점 없음). 다중 시작의 분지 선택 효과를 배제한 '순수 구속 효과' 진단 (기록 실험 아님)."""
    from common import save_json
    from icp import MeshTarget, icp
    from piecewise_experiments import dev_objective
    from rigid_experiments import BSC, DEV, LAB, P
    from rigid_experiments import SCHED
    from scene import transform
    from segment import BODIES
    from expt import EXP_DIR
    F = load_fill()
    T12 = np.load(EXP_DIR / RIGID / "transforms.npz")
    out = {}
    for b, (nm, _) in BODIES.items():
        idx = DEV[LAB[DEV] == b]
        Fb = F["X"][(F["body"] == b) & (F["split"] == 0)]
        T0 = T12[f"T_WC_body{b}"]
        X12 = transform(T0, P[idx])
        o = dict(n_fill_dev=int(len(Fb)), R12_dev_obj=float(dev_objective(T0, b, idx)))
        Ts = {}
        for w in w_list:
            src = np.vstack([P[idx], Fb]) if w > 0 else P[idx]
            wt = np.r_[np.ones(len(idx)), np.full(len(Fb), w)] if w > 0 else np.ones(len(idx))
            T, info = icp(src, MeshTarget(BSC[b]), T0, mode="p2pl", kernel="tukey", kparam=0.3, d_schedule=SCHED,
                          src_weights=wt)
            Ts[w] = T
            d = np.linalg.norm(transform(T, P[idx]) - X12, axis=1)
            o[f"w{w}"] = dict(conv=bool(info["converged"]), dev_obj=float(dev_objective(T, b, idx)),
                              disp_vs_R12_mean_mm=float(d.mean()), disp_vs_R12_max_mm=float(d.max()))
        for w in w_list:
            if w > 0:
                d = np.linalg.norm(transform(Ts[w], P[idx]) - transform(Ts[0.0], P[idx]), axis=1)
                o[f"w{w}"].update(disp_vs_w0_mean_mm=float(d.mean()), disp_vs_w0_max_mm=float(d.max()))
        out[nm] = o
        print(f"  [refine] {nm}: " + json.dumps(o, default=float))
    save_json(dict(setting="single-start ICP from R12 transform (p2pl, Tukey 0.3, SCHED); measured dev points + dev fill (w)",
                   per_body=out), OUT / "refine_diag.json")
    return out


EXP_R = "Z3_R12ms_fill0.3"
EXP_R1 = "Z3_R12ms_fill1.0"
EXP_N = "Z3_Y3cfg_fill0.3_fromZ3R"
EXP_N2 = "Z3_Y3cfg_fill0.3_fromR12"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("fill", "all"):
        run_fill()
    if cmd in ("rigid", "all"):
        rigid(EXP_R, W_FILL)
        rigid(EXP_R1, 1.0)
    if cmd == "rigid1":
        rigid(EXP_R1, 1.0)
    if cmd == "refine":
        refine_diag()
    if cmd == "nrtest":
        # 가중 복제본 == nonrigid.fit_ffd3d 확인: SPK_R(보간점 0) 을 R12 에서 가중치 1 로 적합 → Y3 변형 정점과 비교
        import round4_Y3 as Y3
        Y3._patch()
        from expt import EXP_DIR
        from nonrigid import DeformableBody
        from rigid_experiments import DEV, LAB, P, PARTS
        from scene import transform
        from segment import BODIES
        b = 4
        T = np.load(EXP_DIR / RIGID / "transforms.npz")[f"T_WC_body{b}"]
        idx = DEV[LAB[DEV] == b]
        db = DeformableBody([p for p in PARTS if p["name"] in BODIES[b][1]])
        cfg = json.loads((ROOT / "results/f007_round4/Y3/selection.json").read_text())["selection"][str(b)]["cfg"]
        t0 = time.time()
        _, info = fit_ffd3d_w(db, transform(T, P[idx]), np.ones(len(idx)), cfg["h"], cfg["lam_b"], cfg["lam_m"])
        y3V = np.load(EXP_DIR / "Y3_perbody_devsel_trunc" / "deformed_vertices.npz")
        V3 = np.vstack([y3V[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        print(f"[nrtest] body{b} it={info['iterations']} t={time.time() - t0:.1f}s max|V-V_Y3|={np.abs(db.V - V3).max():.3e} mm")
    if cmd in ("nonrigid", "all"):
        nonrigid_fit(EXP_N, EXP_R, W_FILL)
    if cmd == "nonrigid_r12":
        nonrigid_fit(EXP_N2, RIGID, W_FILL)
    if cmd in ("bootstrap", "all"):
        bootstrap()
    if cmd in ("nearmiss", "all"):
        nearmiss(["R12_piecewise_tukey_multistart", "Y3_perbody_devsel_trunc", "Y5_combined_perbody_cfgobj", EXP_R, EXP_N, EXP_N2])
    if cmd in ("summary", "all"):
        summary([EXP_R, EXP_R1, EXP_N, EXP_N2])
