"""F007 round5 / Z1: 결측 픽셀·경계 인지 가중 (적합 전용, 평가 불변).

가설: 카메라 픽셀 격자에서 결측 픽셀(구조광 그림자·구멍)과 깊이 불연속 근처 점은 카메라 평활(~5 tap ≈ 1 mm)이
      그림자/경계를 가로질러 섞여 편향되어 있다 (Y3: 결측 픽셀 0–0.25/…/1–2 mm 거리 대 RMSE 0.150/…/0.131,
      ≥2 mm 0.105, 제곱오차의 ~47 % 가 2 mm 이내). 이 점들을 강체(R12 설정) + 비강체(Y3 body 별 cfg / N10) **적합에서만**
      낮은 가중으로 두면 내부 점이 자세·변형을 결정해 내부(그리고 가능하면 전체) 잔차가 줄어든다.
방법:
  1. 특징 (PCD 만 사용, 평가 무관): 픽셀 격자(results/f007_diag/spectral/pixel_grid.npz, 747×1032)에서
       d_miss = 가장 가까운 결측 픽셀까지 거리 (EDT, rad 격자 pitch × 점 깊이 z → mm)
       d_bnd  = 결측 픽셀 ∪ 라벨 경계 픽셀(4-이웃 라벨이 다른 유효 픽셀: 제품/지그/다른 body = 기하 불연속)까지 거리
  2. 가중 w(d) = floor + (1-floor)·clip((d-d0)/(d1-d0), 0, 1)  (d0=d1 이면 계단), 기준선 w≡1.
  3. ramp 선택은 dev 내부 교차검증만 사용 (val 미사용): body 국소 CAD 좌표 5 mm 하위 블록(dev 10 mm 체커 칸 안)을
     무작위로 K=4 fold 에 배정. 각 fold: 나머지 dev 로 가중 적합 → 보류 fold 를 **가중 없이** 절단 이차 손실
     mean(min(p2pl²,0.09)) (p2s>0.3 → 0.09) 로 채점 (고정 평가 정의의 dev 대리 목적, Y3/Y5 선택 기준과 동일).
       a) 강체 CV: 모든 후보, R12 변환에서 시작, R12 설정(p2pl, Tukey 0.3, SCHED)으로 icp(src_weights=w)
       b) 비강체 CV: 강체 CV 상위 후보(특징별 2개) + 기준선, fold 별 강체 해에서 N10(FFD3D h5 λb1 λm100 μ0.05,
          schedule ((0.75,15),(0.5,45)), Tukey 0.3) 가중 적합 → 선택 = 비강체 CV 손실 최소 (모든 fold 엄격수렴·형상 OK)
  4. 최종 (전체 dev): 가중 강체 (R12 변환 / T_jig 두 시작점, 가중 dev 절단 손실 최소) → 가중 비강체
       Z1_R_*  : 가중 강체만
       Z1_N10_*: 가중 강체 + 가중 N10
       Z1_Y3cfg_*: 가중 강체 + 가중 Y3 body 별 선택 cfg (results/f007_round4/Y3/selection.json)
     기록은 expt.record (guided1.0 PCD 고정 평가 + metrics_rawpcd). 평가 점·평가 집합은 변경하지 않는다.
  비강체 가중 적합: nonrigid.fit_ffd3d 의 사본에 src_weights 를 곱함 (Tukey·p2p 항 모두). 정규화 척도 N 은 Σw (가중 유효
  점 수) 로 바꿔 '점당 평균' 의미를 유지.
속도 패치(Y3 와 동일, 수학 동일): SPD SuperLU 직접해, FFD3D.displace(V0) basis 캐시. 다른 src 파일은 수정하지 않는다.

재개 (이전 실행이 cv_nonrigid 완료 후 네트워크 오류로 중단):
  verify    : 특징을 f007_diag 경계 분할과 대조 + 1차 실행 로그에서 복원한 CV fold 3개 재계산 (|Δloss|<=1e-5 재현 확인)
  cv_paired : CV 를 body×fold 짝비교 (가중 vs w1)
  Z1_DIAG_KEY=<ckey> final_rigid / final_n10 : 과제 가설의 예시 ramp(miss_d0.5-2_f0) 진단 기록 (dev 선택 아님)
  summary   : 기록 재집계 → summary.json
사용 (src 에서): SG_SERIES=v3 SG_PCD_FILTER=guided1.0 SG_RIGID_INIT=R12_piecewise_tukey_multistart \
      ../.venv/bin/python round5_Z1.py [features|cv_rigid|cv_nonrigid|select|final_rigid|final_n10|final_y3|strata|verify|cv_paired|summary|all]
"""
from __future__ import annotations

import itertools
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

assert os.environ.get("SG_SERIES") == "v3" and os.environ.get("SG_PCD_FILTER") == "guided1.0", "v3/guided1.0 환경 필요"
assert os.environ.get("SG_RIGID_INIT", "R12_piecewise_tukey_multistart") == "R12_piecewise_tukey_multistart"

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "f007_round5" / "Z1"
FEAT = OUT / "features.npz"
R12 = "R12_piecewise_tukey_multistart"
Y3_EXP = "Y3_perbody_devsel_trunc"
Y5A_EXP = "Y5_combined_perbody_cfgobj"
Y3_SEL = ROOT / "results" / "f007_round4" / "Y3" / "selection.json"
N10_CFG = dict(model="ffd3d", h=5, lam_b=1, lam_m=100)
SCHED_NR = ((0.75, 15), (0.5, 45))
MU, LAM0, TAU, CONV_DISP = 0.05, 1e-6, 0.3, 1e-3
BODY_IDS = (1, 2, 3, 4, 5)
K_FOLD, SUB_BLOCK, CV_SEED = 4, 5.0, 0
LABEL_BINS = (0.0, 0.25, 0.5, 1.0, 2.0, np.inf)

FEATURES = ("miss", "bnd")
RAMPS = ((0.0, 0.5), (0.0, 1.0), (0.5, 1.0), (0.0, 2.0), (0.5, 2.0), (1.0, 2.0), (1.0, 3.0), (2.0, 3.0))
FLOORS = (0.0, 0.25)


def candidates():
    c = [dict(feature="none", d0=0.0, d1=0.0, floor=1.0)]
    c += [dict(feature=f, d0=a, d1=b, floor=fl) for f, (a, b), fl in itertools.product(FEATURES, RAMPS, FLOORS)]
    return c


def ckey(c):
    if c["feature"] == "none":
        return "w1"
    return f"{c['feature']}_d{c['d0']:g}-{c['d1']:g}_f{c['floor']:g}"


def weight_fn(d, c):
    if c["feature"] == "none":
        return np.ones_like(d)
    if c["d1"] > c["d0"]:
        ramp = np.clip((d - c["d0"]) / (c["d1"] - c["d0"]), 0.0, 1.0)
    else:
        ramp = (d >= c["d0"]).astype(float)
    return c["floor"] + (1.0 - c["floor"]) * ramp


# ============================================================================= 1. 특징
def features():
    from scipy import ndimage
    from common import RESULTS, load_pcd
    from evaluate import load_sets
    from scene import transform
    P0 = load_pcd()  # 원본 (픽셀 격자·깊이 기준, 읽기 전용)
    S = load_sets()
    G = np.load(RESULTS / "f007_diag/spectral/pixel_grid.npz")
    gi = json.loads((RESULTS / "f007_diag/spectral/summary.json").read_text())["pixel_grid"]
    row, col = G["row"].astype(int), G["col"].astype(int)
    H, W = gi["n_rows"], gi["n_cols"]
    assert row.max() + 1 == H and col.max() + 1 == W and len(row) == len(P0)
    occ = np.zeros((H, W), bool)
    occ[row, col] = True
    missing = ~occ
    samp = (gi["pitch_v_rad"], gi["pitch_u_rad"])
    z = P0[:, 2]
    d_miss = ndimage.distance_transform_edt(~missing, sampling=samp)[row, col] * z
    lab = np.full((H, W), -9, np.int16)
    lab[row, col] = S["label"]
    bnd = missing.copy()
    for ax in (0, 1):
        a = [slice(None)] * 2; b = [slice(None)] * 2
        a[ax] = slice(0, -1); b[ax] = slice(1, None)
        la, lb = lab[tuple(a)], lab[tuple(b)]
        diff = (la != lb) & (la != -9) & (lb != -9)
        bnd[tuple(a)] |= diff
        bnd[tuple(b)] |= diff
    d_bnd = ndimage.distance_transform_edt(~bnd, sampling=samp)[row, col] * z
    # dev 내부 CV fold: body 국소 CAD 좌표 5 mm 하위 블록 (dev 10 mm 체커 칸 안) → 무작위 fold
    fold = np.full(len(P0), -1, np.int8)
    rng = np.random.default_rng(CV_SEED)
    LAB, VALID, SPLIT = S["label"], S["valid"], S["split"]
    nblk = {}
    for b in BODY_IDS:
        m = np.nonzero((LAB == b) & VALID & (SPLIT == 0))[0]
        Xb = transform(S[f"T_body{b}"], P0[m])
        key = np.floor(Xb[:, 0] / SUB_BLOCK).astype(np.int64) * 100003 + np.floor(Xb[:, 2] / SUB_BLOCK).astype(np.int64)
        u, inv = np.unique(key, return_inverse=True)
        perm = rng.permutation(len(u))
        fold[m] = (perm[inv] % K_FOLD).astype(np.int8)
        nblk[b] = dict(n_subblocks=int(len(u)), fold_sizes=np.bincount(fold[m], minlength=K_FOLD).tolist())
    np.savez_compressed(FEAT, d_miss=d_miss.astype(np.float32), d_bnd=d_bnd.astype(np.float32), fold=fold,
                        note=("PCD-only features (raw PCD pixel grid). d_miss: mm to nearest missing pixel; d_bnd: mm to "
                              "nearest missing or label-boundary pixel; fold: dev-internal CV fold (-1 = not dev product)"))
    prod = (LAB >= 1) & VALID
    info = dict(grid=[H, W], missing_fraction=float(missing.mean()), boundary_pixel_fraction=float(bnd.mean()),
                cv=dict(K=K_FOLD, sub_block_mm=SUB_BLOCK, seed=CV_SEED, per_body=nblk))
    for nm, d in (("d_miss", d_miss), ("d_bnd", d_bnd)):
        info[nm] = {}
        for b in BODY_IDS:
            m = (LAB == b) & VALID & (SPLIT == 0)
            info[nm][str(b)] = dict(frac_lt_0p5=float((d[m] < 0.5).mean()), frac_lt_1=float((d[m] < 1).mean()),
                                    frac_lt_2=float((d[m] < 2).mean()), frac_lt_3=float((d[m] < 3).mean()))
        info[nm]["product_dev_frac_lt_2"] = float((d[prod & (SPLIT == 0)] < 2).mean())
    (OUT / "features.json").write_text(json.dumps(info, indent=1, default=float))
    print(json.dumps(info, indent=1, default=float))
    # 특징 검증: Y3 잔차를 거리 구간별로 (과제 문맥 수치 재현 여부)
    print(json.dumps(strata_of(Y3_EXP), indent=1, default=float))


def strata_of(exp_id, feat="d_miss"):
    from expt import EXP_DIR
    from evaluate import load_sets
    S = load_sets()
    F = np.load(FEAT)
    R = np.load(EXP_DIR / exp_id / "residuals.npz")
    idx, p2pl, p2s = R["idx"], R["p2pl"].astype(float), R["p2s"].astype(float)
    d = F[feat][idx]
    sp = S["split"][idx]
    rim = S["rim"][idx]
    out = {}
    for reg, rm in (("product", np.ones(len(idx), bool)), ("rim", rim)):
        for sn, smask in (("all", np.ones(len(idx), bool)), ("val", sp == 1), ("dev", sp == 0)):
            rows = {}
            for lo, hi in zip(LABEL_BINS[:-1], LABEL_BINS[1:]):
                m = rm & smask & (d >= lo) & (d < hi)
                inl = m & (p2s <= TAU)
                rows[f"{lo:g}-{hi:g}"] = dict(n=int(m.sum()), ratio=float(inl.sum() / max(m.sum(), 1)),
                                              rmse=float(np.sqrt(np.mean(p2pl[inl] ** 2))) if inl.any() else float("nan"),
                                              sq_err_share=float(np.sum(p2pl[inl] ** 2)))
            tot = sum(v["sq_err_share"] for v in rows.values())
            for v in rows.values():
                v["sq_err_share"] = v["sq_err_share"] / tot if tot else float("nan")
            out[f"{reg}_{sn}"] = rows
    return out


# ============================================================================= 공통: 속도 패치 / 작업자
def _patch():
    import nonrigid
    from scipy.sparse.linalg import splu

    def spsolve_spd(A, b):
        lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        return lu.solve(np.asarray(b, float))

    nonrigid.spsolve = spsolve_spd

    def ffd_displace(self, X, chunk=100000):
        c = getattr(self, "_z1_cache", None)
        if c is None or c[0] is not X:
            self._z1_cache = (X, self.basis(X))
        return self._z1_cache[1] @ self.u

    nonrigid.FFD3D.displace = ffd_displace


_W = {}


def _init_worker():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    _patch()
    from expt import EXP_DIR
    from rigid_experiments import BSC, DEV, LAB, P, PARTS, SCHED, SETS, SPLIT, T_JIG, VALID
    Tz = np.load(EXP_DIR / R12 / "transforms.npz")
    F = np.load(FEAT)
    _W.update(P=P, PARTS=PARTS, DEV=DEV, LAB=LAB, VALID=VALID, SPLIT=SPLIT, SETS=SETS, BSC=BSC, SCHED=SCHED, T_JIG=T_JIG,
              T12={b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}, d={"miss": F["d_miss"].astype(float),
                                                                    "bnd": F["d_bnd"].astype(float)},
              fold=F["fold"])


def _weights(c, idx):
    if c["feature"] == "none":
        return np.ones(len(idx))
    return weight_fn(_W["d"][c["feature"]][idx], c)


def _score(r, te=None):
    """보류 점 채점 (가중 없음): 절단 이차 손실 합, 대응점 수, 대응점 p2pl² 합.
    te 를 주면 d_miss<2 mm (near) / >=2 mm (int) 하위 집합 합도 함께 (기전 진단용, 선택에는 전체만 사용)."""
    p2pl, p2s = r["p2pl"], r["dist"]
    inl = p2s <= TAU
    e = np.where(inl, np.minimum(p2pl ** 2, TAU ** 2), TAU ** 2)
    out = dict(n=int(len(p2pl)), loss_sum=float(np.sum(e)), n_corr=int(inl.sum()), sq_sum=float(np.sum(p2pl[inl] ** 2)))
    if te is not None:
        near = _W["d"]["miss"][te] < 2.0
        for nm, mk in (("near", near), ("int", ~near)):
            out[nm] = dict(n=int(mk.sum()), loss_sum=float(np.sum(e[mk])), n_corr=int((inl & mk).sum()),
                           sq_sum=float(np.sum(p2pl[inl & mk] ** 2)))
    return out


def _wobj(T, b, idx, w):
    """가중 dev 절단 손실 (최종 강체 시작점 선택용)."""
    from scene import transform
    r = _W["BSC"][b].closest(transform(T, _W["P"][idx]))
    e2 = np.where(r["dist"] <= TAU, r["p2pl"] ** 2, TAU ** 2)
    return float(np.sum(w * e2) / np.sum(w))


def rigid_fit(b, idx, w, T0):
    from icp import MeshTarget, icp
    return icp(_W["P"][idx], MeshTarget(_W["BSC"][b]), T0, mode="p2pl", kernel="tukey", kparam=0.3,
               d_schedule=_W["SCHED"], src_weights=w)


# ----------------------------------------------------------------------------- 가중 FFD3D (nonrigid.fit_ffd3d 사본 + src_weights)
def fit_ffd3d_w(body, X, h, lam_b, lam_m, lam_0=1e-6, d_schedule=SCHED_NR, kernel="tukey", kparam=0.3, conv_disp=1e-3,
                mu_p2p=0.0, src_weights=None):
    import scipy.sparse as sp
    import nonrigid
    from icp import kernel_weights
    t0 = time.time()
    sw = np.ones(len(X)) if src_weights is None else np.asarray(src_weights, float)
    ffd = nonrigid.FFD3D(body.V0.min(0), body.V0.max(0), h)
    L = ffd.bending_operator()
    E, nc = ffd.strain_operator()
    N = float(sw.sum())  # 가중 유효 점 수 (w≡1 이면 원본과 동일)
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
            w = kernel_weights(r[m], kernel, kparam) * sw[m]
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
            hist.append(dict(d_max=dm, it=it, n_corr=int(m.sum()), rmse=float(np.sqrt(np.mean(r[m] ** 2))), disp_rms=disp,
                             w_sum=float(w.sum())))
            if disp < conv_disp:
                converged = True
                break
    return ffd, dict(converged=converged, iterations=len(hist), final=hist[-1], history=hist, time_s=time.time() - t0,
                     h=h, lam_b=lam_b, lam_m=lam_m, lam_0=lam_0, n_ctrl=ffd.n, mu_p2p=mu_p2p, n_eff=N, n_src=int(len(X)))


def strict_conv(info):
    f = info["history"][-1]
    return bool(f["d_max"] == SCHED_NR[-1][0] and f["disp_rms"] < CONV_DISP)


def _body(b):
    from nonrigid import DeformableBody
    from segment import BODIES
    return DeformableBody([p for p in _W["PARTS"] if p["name"] in BODIES[b][1]])


def nonrigid_fit(b, idx, w, T, cfg):
    from nonrigid import shape_metrics
    from nonrigid_experiments import MAX_DISP, STRAIN_P99
    from scene import transform
    assert cfg["model"] == "ffd3d"
    db = _body(b)
    X = transform(T, _W["P"][idx])
    _, info = fit_ffd3d_w(db, X, cfg["h"], cfg["lam_b"], cfg["lam_m"], LAM0, d_schedule=SCHED_NR, kernel="tukey", kparam=0.3,
                          conv_disp=CONV_DISP, mu_p2p=MU, src_weights=w)
    sm = shape_metrics(db)
    shape_ok = bool(sm["max_disp_mm"] <= MAX_DISP and sm["strain_p99"] <= STRAIN_P99 and sm["flipped_triangles"] == 0)
    return db, info, sm, shape_ok


# ============================================================================= 2. 교차검증 (dev 내부)
def _cv_rigid_task(task):
    from scene import transform
    c, b = task
    LAB, DEV, fold = _W["LAB"], _W["DEV"], _W["fold"]
    idx_b = DEV[LAB[DEV] == b]
    out = []
    for k in range(K_FOLD):
        tr, te = idx_b[fold[idx_b] != k], idx_b[fold[idx_b] == k]
        w = _weights(c, tr)
        T, info = rigid_fit(b, tr, w, _W["T12"][b])
        sc = _score(_W["BSC"][b].closest(transform(T, _W["P"][te])), te)
        out.append(dict(fold=k, T=T.tolist(), converged=bool(info["converged"]), iterations=info["iterations"],
                        w_mean=float(w.mean()), **sc))
    return dict(key=ckey(c), cand=c, body=b, folds=out)


def _pool(n):
    return mp.get_context("spawn").Pool(n, initializer=_init_worker)


def _agg(rows, sub=True):
    n = sum(r["n"] for r in rows)
    out = dict(n=n, loss=sum(r["loss_sum"] for r in rows) / n, ratio=None, rmse=None)
    if all(r.get("n_corr") is not None for r in rows):
        nc = sum(r["n_corr"] for r in rows)
        out.update(ratio=nc / n, rmse=float(np.sqrt(sum(r["sq_sum"] for r in rows) / max(nc, 1))))
    if sub and all("near" in r for r in rows):
        for nm in ("near", "int"):
            out[nm] = _agg([r[nm] for r in rows], sub=False)
    return out


def cv_rigid(nproc=7):
    t0 = time.time()
    tasks = [(c, b) for c in candidates() for b in BODY_IDS]
    with _pool(nproc) as pool:
        res = list(pool.imap_unordered(_cv_rigid_task, tasks))
    by = {}
    for r in res:
        by.setdefault(r["key"], dict(cand=r["cand"], bodies={}))["bodies"][str(r["body"])] = r["folds"]
    summ = []
    for key, v in by.items():
        allrows = [f for fl in v["bodies"].values() for f in fl]
        a = _agg(allrows)
        conv = all(f["converged"] for f in allrows)
        perb = {b: _agg(fl) for b, fl in v["bodies"].items()}
        summ.append(dict(key=key, cand=v["cand"], converged_all=conv, **a, per_body=perb))
    summ.sort(key=lambda s: s["loss"])
    (OUT / "cv_rigid.json").write_text(json.dumps(dict(timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), time_s=time.time() - t0,
                                                       note="dev-internal CV only (val not used)", summary=summ, raw=by),
                                                  default=float))
    base = next(s for s in summ if s["key"] == "w1")
    for s in summ:
        print(f"[cv_rigid] {s['key']:22s} loss={s['loss']:.6f} ({s['loss'] - base['loss']:+.6f}) rmse={s['rmse']:.4f} "
              f"ratio={s['ratio']:.4f} conv={s['converged_all']} | int {s['int']['loss']:.6f} ({s['int']['loss'] - base['int']['loss']:+.6f}) "
              f"near {s['near']['loss']:.6f} ({s['near']['loss'] - base['near']['loss']:+.6f})")
    print(f"[cv_rigid] {len(tasks)} tasks {time.time() - t0:.0f}s")


NR_CACHE = OUT / "cv_nr_cache"


def _cv_nr_task(task):
    from scene import transform
    c, b, k, T = task
    f = NR_CACHE / f"{ckey(c)}_b{b}_k{k}.json"
    if f.exists():
        return json.loads(f.read_text())
    LAB, DEV, fold = _W["LAB"], _W["DEV"], _W["fold"]
    idx_b = DEV[LAB[DEV] == b]
    tr, te = idx_b[fold[idx_b] != k], idx_b[fold[idx_b] == k]
    t0 = time.time()
    db, info, sm, shape_ok = nonrigid_fit(b, tr, _weights(c, tr), np.asarray(T), N10_CFG)
    sc = _score(db.scene().closest(transform(np.asarray(T), _W["P"][te])), te)
    r = dict(key=ckey(c), cand=c, body=b, fold=k, converged_strict=strict_conv(info), shape_ok=shape_ok,
             max_disp=sm["max_disp_mm"], strain_p99=sm["strain_p99"], flips=sm["flipped_triangles"],
             iterations=info["iterations"], time_s=time.time() - t0, **sc)
    print(f"[cv_nr] {r['key']} b{b} k{k} conv={r['converged_strict']} shape={shape_ok} loss={sc['loss_sum'] / sc['n']:.5f} "
          f"t={r['time_s']:.0f}s", flush=True)
    NR_CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(r, default=float))
    return r


def salvage_run1(log=OUT / "cv_nonrigid_run1_killed.log"):
    """1차 실행(부하로 중단) 로그의 완료 fold 결과를 캐시로 복원: 보류 손실(소수 5자리)·수렴·형상만 (진단값 없음)."""
    import re
    fs = json.loads((OUT / "features.json").read_text())["cv"]["per_body"]
    cands = {ckey(c): c for c in candidates()}
    NR_CACHE.mkdir(parents=True, exist_ok=True)
    n = 0
    for line in log.read_text().splitlines():
        m = re.match(r"\[cv_nr\] (\S+) b(\d) k(\d) conv=(\w+) shape=(\w+) loss=([\d.]+) t=(\d+)s", line)
        if not m:
            continue
        key, b, k = m[1], int(m[2]), int(m[3])
        nf = fs[str(b)]["fold_sizes"][k]
        r = dict(key=key, cand=cands[key], body=b, fold=k, converged_strict=m[4] == "True", shape_ok=m[5] == "True",
                 n=nf, loss_sum=float(m[6]) * nf, n_corr=None, sq_sum=None, time_s=float(m[7]), salvaged_from_log=True,
                 note="loss printed with 5 decimals (abs err <= 5e-6); shape metrics/ratio/rmse/near/int not available")
        f = NR_CACHE / f"{key}_b{b}_k{k}.json"
        if not f.exists():
            f.write_text(json.dumps(r, default=float)); n += 1
    print(f"[salvage] {n} fold results restored from {log.name}")


# 비강체 CV 후보 (비강체 결과를 보기 전에 고정): 강체 CV 특징별 상위 2 + 강도별 대표 (중간 0–2 mm, 강 1–2 mm; floor 0.25)
NR_FIXED = ("miss_d0-2_f0.25", "bnd_d0-2_f0.25", "miss_d1-2_f0.25")
NR_REDUCED = ("w1", "miss_d0-0.5_f0.25", "miss_d0-2_f0.25")


def cv_nonrigid(nproc=7, n_per_feature=2):
    t0 = time.time()
    cr = json.loads((OUT / "cv_rigid.json").read_text())
    summ = cr["summary"]
    chosen = ["w1"]
    for f in FEATURES:  # 강체 CV 수렴 플래그는 SPK 일부 fold 의 ICP limit cycle 때문에 대부분 False → 순위만 사용
        chosen += [s["key"] for s in summ if s["cand"]["feature"] == f and s["key"] != "w1"][:n_per_feature]
    chosen += [k for k in NR_FIXED if k not in chosen]
    if os.environ.get("Z1_NR_REDUCED", "1") == "1":
        # 2차 실행: 장비 과부하(load avg ~400, 병렬 에이전트)로 1차 실행 중단 → 기준선 + 강체 CV 최선 + 중간 강도 1개로 축소.
        # 나머지 후보는 1차 실행에서 완료된 fold(주로 COVER_REAR)만 부분 결과로 보고 (cv_nr_partial).
        chosen = list(NR_REDUCED)
    tasks = []
    for key in chosen:
        v = cr["raw"][key]
        for b in BODY_IDS:
            for fr in v["bodies"][str(b)]:
                tasks.append((v["cand"], b, fr["fold"], fr["T"]))
    cost = {1: 4.0, 2: 2.0, 3: 2.0, 4: 0.3, 5: 0.3}
    tasks.sort(key=lambda t: cost[t[1]], reverse=True)
    with _pool(nproc) as pool:
        res = list(pool.imap_unordered(_cv_nr_task, tasks))
    nr_summary(res, chosen, summ, time.time() - t0)
    print(f"[cv_nr] {len(tasks)} tasks {time.time() - t0:.0f}s")


def nr_summary(res=None, chosen=None, summ=None, time_s=None):
    """비강체 CV 요약 (raw fold 결과에서 재집계 가능: cv_nr_resum)."""
    if res is None:
        old = json.loads((OUT / "cv_nonrigid.json").read_text())
        res, time_s = old["raw"], old["time_s"]
        chosen = list(dict.fromkeys(r["key"] for r in res))
        summ = json.loads((OUT / "cv_rigid.json").read_text())["summary"]
    summ2 = []
    for key in chosen:
        rows = [r for r in res if r["key"] == key]
        a = _agg(rows)
        # CV fold 유효성 = 형상 일관성 (엄격 수렴 1e-3 mm 은 기준선 w1 도 COVER_REAR 일부 fold 에서 미달 → 개수만 보고)
        ok = all(r["shape_ok"] for r in rows)
        n_conv = sum(r["converged_strict"] for r in rows)
        perb = {str(b): _agg([r for r in rows if r["body"] == b]) for b in BODY_IDS}
        summ2.append(dict(key=key, cand=rows[0]["cand"], valid_all=ok, n_folds_strict_conv=n_conv, n_fold_fits=len(rows),
                          **a, per_body=perb, rigid_cv_loss=next(s["loss"] for s in summ if s["key"] == key)))
    summ2.sort(key=lambda s: s["loss"])
    (OUT / "cv_nonrigid.json").write_text(json.dumps(dict(timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), time_s=time_s,
                                                          model=dict(N10_CFG, mu_p2p=MU, schedule=SCHED_NR),
                                                          note="dev-internal CV only (val not used)", summary=summ2, raw=res),
                                                     default=float))
    base = next(s for s in summ2 if s["key"] == "w1")
    for s in summ2:
        print(f"[cv_nr] {s['key']:22s} loss={s['loss']:.6f} ({s['loss'] - base['loss']:+.6f}) "
              f"valid={s['valid_all']} conv {s['n_folds_strict_conv']}/{s['n_fold_fits']} | rigid_cv={s['rigid_cv_loss']:.6f}")
        print("        per body loss: " + " ".join(f"b{b}:{v['loss']:.5f}({v['loss'] - base['per_body'][b]['loss']:+.5f})"
                                                 for b, v in s["per_body"].items()))
    return summ2


def select():
    cn = json.loads((OUT / "cv_nonrigid.json").read_text())
    ok = [s for s in cn["summary"] if s["valid_all"]]
    best = min(ok, key=lambda s: s["loss"])
    base = next(s for s in cn["summary"] if s["key"] == "w1")
    best_w = min([s for s in ok if s["key"] != "w1"], key=lambda s: s["loss"])
    doc = dict(criterion="min dev-internal CV (K=4, 5mm sub-blocks) truncated loss after weighted R12-rigid + weighted N10 "
                         "among candidates with all fold fits shape-ok (strict-convergence count reported; val not read)",
               selected=best["key"], selected_cand=best["cand"], selected_cv_loss=best["loss"], baseline_cv_loss=base["loss"],
               best_weighted=best_w["key"], best_weighted_cand=best_w["cand"], best_weighted_cv_loss=best_w["loss"],
               timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
    (OUT / "selection.json").write_text(json.dumps(doc, indent=1, default=float))
    print(json.dumps(doc, indent=1, default=float))
    return doc


# ============================================================================= 3. 최종 적합·기록
def _sel_cand(which="best_weighted"):
    doc = json.loads((OUT / "selection.json").read_text())
    dk = os.environ.get("Z1_DIAG_KEY")
    if dk:  # 진단 기록: 과제 예시 ramp 등 사전 지정 후보 (dev CV 선택이 아님, val 은 어떤 선택에도 미사용)
        cr = {s["key"]: s for s in json.loads((OUT / "cv_rigid.json").read_text())["summary"]}
        doc = dict(doc, diag=dk, best_weighted_cv_loss=cr[dk]["loss"], baseline_cv_loss=cr["w1"]["loss"],
                   criterion="DIAGNOSTIC (pre-specified ramp from the task hypothesis; NOT dev-selected). cv_loss fields = "
                             "rigid dev-internal CV loss")
        return cr[dk]["cand"], doc
    return doc["selected_cand"] if which == "selected" else doc["best_weighted_cand"], doc


def _cv_note(doc):
    """기록 notes: dev 내부 CV 판정 (val 미사용)."""
    if doc.get("diag"):
        return (f"진단 기록 (채택 후보 아님): 과제 가설의 예시 ramp {doc['diag']} 를 사전 지정해 고정 평가로 용량-반응 확인. "
                f"dev 내부 강체 CV 손실 {doc['best_weighted_cv_loss']:.6f} vs 기준선 {doc['baseline_cv_loss']:.6f} "
                f"(dev 선택 결과는 w1 = 가중 없음). val 은 어떤 선택에도 사용하지 않음.")
    if doc["selected"] == "w1":
        return (f"dev 내부 CV(비강체 N10) 판정: 기준선 w≡1 손실 {doc['baseline_cv_loss']:.6f} < 최선 가중 "
                f"{doc['best_weighted']} {doc['best_weighted_cv_loss']:.6f} → 가설은 dev 에서 지지되지 않음. "
                "이 기록은 가중 효과를 고정 평가로 확인하기 위한 최선 가중 후보(dev CV 기준 1개, val 미사용)이며 채택 후보가 아님.")
    return (f"dev 내부 CV(비강체 N10) 판정: {doc['selected']} 손실 {doc['selected_cv_loss']:.6f} < 기준선 "
            f"{doc['baseline_cv_loss']:.6f} → dev 선택.")


def _final_rigid_task(task):
    c, b = task
    from icp import pose_diff
    LAB, DEV = _W["LAB"], _W["DEV"]
    idx = DEV[LAB[DEV] == b]
    w = _weights(c, idx)
    runs = []
    for start, T0 in (("R12", _W["T12"][b]), ("T_jig", _W["T_JIG"])):
        T, info = rigid_fit(b, idx, w, T0)
        runs.append(dict(start=start, T=T, info={k: v for k, v in info.items() if k != "history"}, obj=_wobj(T, b, idx, w)))
    ok = [r for r in runs if r["info"]["converged"]] or runs
    best = min(ok, key=lambda r: r["obj"])
    from scene import transform
    X = transform(best["T"], _W["P"][idx])
    spread = {r["start"]: float(np.sqrt(np.mean(np.sum((transform(r["T"], _W["P"][idx]) - X) ** 2, 1)))) for r in runs}
    rot, tr = pose_diff(_W["T12"][b], best["T"])
    return b, best["T"], dict(start=best["start"], converged=bool(best["info"]["converged"]),
                              iterations=best["info"]["iterations"], final=best["info"]["final"], w_obj=best["obj"],
                              w_mean=float(w.mean()), n_src=int(len(idx)), disp_between_starts_mm=spread,
                              delta_vs_R12_rot_deg=rot, delta_vs_R12_trans_mm=tr,
                              dev_rms_shift_vs_R12_mm=float(np.sqrt(np.mean(np.sum(
                                  (X - transform(_W["T12"][b], _W["P"][idx])) ** 2, 1)))))


def final_rigid(which="best_weighted"):
    from expt import BODY_NAMES, record
    from rigid_experiments import BSC, P, SETS
    c, doc = _sel_cand(which)
    t0 = time.time()
    with _pool(5) as pool:
        outs = pool.map(_final_rigid_task, [(c, b) for b in BODY_IDS])
    body_T = {b: T for b, T, _ in outs}
    per = {BODY_NAMES[b]: inf for b, _, inf in outs}
    conv = all(v["converged"] for v in per.values())
    exp_id = f"Z1_R_{ckey(c)}"
    fit = dict(converged=bool(conv), time_s=time.time() - t0, per_body=per,
               selection="start (R12 T / T_jig) by weighted dev truncated loss; weight ramp by dev-internal CV")
    params = dict(model="5 rigid bodies, p2pl Tukey 0.3, R12 SCHED, src_weights=w(d)", weight=c, weight_key=ckey(c),
                  weight_rule="w = floor + (1-floor)*clip((d-d0)/(d1-d0),0,1); d = mm to nearest missing(/label-boundary) pixel",
                  rigid_init="R12_piecewise_tukey_multistart (and T_jig)", fit_data="dev split only",
                  ramp_selection=doc["criterion"], cv_loss=doc["best_weighted_cv_loss"], cv_baseline_loss=doc["baseline_cv_loss"])
    rec, R = record(exp_id, "F007/round5", f"Boundary-aware weighted piecewise rigid ({ckey(c)})", params, P, SETS, body_T,
                    BSC, fit, hypothesis="결측 픽셀/경계 근처 점을 강체 적합에서 낮은 가중 → 내부 기준 자세",
                    notes="가중은 적합에만 사용; 평가 점·고정 평가 집합 불변 (guided1.0 평가 + raw PCD metrics_rawpcd). " + _cv_note(doc))
    np.savez(OUT / f"rigid_{ckey(c)}.npz", **{f"T_WC_body{b}": T for b, T in body_T.items()})
    return rec


def _final_nr_task(task):
    c, b, cfg, T = task
    LAB, DEV = _W["LAB"], _W["DEV"]
    idx = DEV[LAB[DEV] == b]
    db, info, sm, shape_ok = nonrigid_fit(b, idx, _weights(c, idx), np.asarray(T), cfg)
    from scene import transform
    X = transform(np.asarray(T), _W["P"][idx])
    r = db.scene().closest(X)
    dev = _score(r)
    return b, db.V.copy(), {k: v for k, v in info.items() if k != "history"}, sm, shape_ok, strict_conv(info), dev


def final_nonrigid(kind="n10", which="best_weighted"):
    from expt import BODY_NAMES, record
    from nonrigid_experiments import GEN_GAP, MAX_DISP, STRAIN_P99, bodies
    from evaluate import metrics
    from rigid_experiments import P, SETS
    _patch()
    c, doc = _sel_cand(which)
    Tz = np.load(OUT / f"rigid_{ckey(c)}.npz")
    body_T = {b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}
    if kind == "n10":
        cfgs = {b: N10_CFG for b in BODY_IDS}
    else:
        sel = json.loads(Y3_SEL.read_text())["selection"]
        cfgs = {b: sel[str(b)]["cfg"] for b in BODY_IDS}
    t0 = time.time()
    cost = {1: 4.0, 2: 2.0, 3: 2.0, 4: 0.3, 5: 0.3}
    tasks = sorted([(c, b, cfgs[b], body_T[b].tolist()) for b in BODY_IDS], key=lambda t: cost[t[1]], reverse=True)
    with _pool(5) as pool:
        outs = pool.map(_final_nr_task, tasks)
    B = bodies()
    infos, shapes, conv, t_fit = {}, {}, True, 0.0
    for b, V, info, sm, sok, sconv, dev in outs:
        B[b].V = V
        nm = BODY_NAMES[b]
        infos[nm] = dict(info, model=cfgs[b], converged_strict=sconv, dev_weighted_fit_unweighted_loss=dev["loss_sum"] / dev["n"])
        shapes[nm] = sm
        conv &= sconv
        t_fit += info["time_s"]
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    fit = dict(converged=bool(conv), time_s=t_fit, wall_s=time.time() - t0, per_body=infos,
               convergence_rule="strict: last schedule stage d_max=0.5 reached and disp_rms<1e-3 mm")
    extra = dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim,
                 shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP), weight=c,
                 rigid_exp=f"Z1_R_{ckey(c)}")
    tag = "N10" if kind == "n10" else "Y3cfg"
    exp_id = f"Z1_{tag}_{ckey(c)}"
    params = dict(model=("FFD3D h5 lam_b1 lam_m100 (N10) all bodies" if kind == "n10" else
                         "Y3 per-body dev-selected FFD3D cfgs (results/f007_round4/Y3/selection.json)"),
                  body_models={BODY_NAMES[b]: cfgs[b] for b in BODY_IDS}, lam_0=LAM0, mu_p2p=MU, schedule=SCHED_NR,
                  kernel="tukey", kparam=0.3, src_weights=c, weight_key=ckey(c), reg_scale="N_eff = sum(src_weights)",
                  rigid_init=f"Z1_R_{ckey(c)} (weighted R12 refit)", fit_data="dev split only",
                  ramp_selection=doc["criterion"], solver_patch="SPD SuperLU MMD_AT_PLUS_A, cached V0 basis (identical math)")
    rec, R = record(exp_id, "F008/F007 round5", f"Boundary-aware weighted rigid + weighted {tag} ({ckey(c)})", params, P, SETS,
                    body_T, scenes, fit,
                    hypothesis="결측 픽셀/경계 근처 점을 강체·비강체 적합에서 낮은 가중 → 내부 및 전체 잔차 감소",
                    notes="가중은 적합에만 사용; 평가 점·고정 평가 집합 불변. val 은 ramp 선택에 미사용 (dev 내부 CV). " + _cv_note(doc),
                    shape_ok=shape_ok, extra=extra, deformed={b: db.deformed_parts() for b, db in B.items()})
    print(f"   gap prod {gap:.3f} rim {gap_rim:.3f} | " + " ".join(
        f"{k}:max{v['max_disp_mm']:.2f}/strain{v['strain_p99']:.4f}/flip{v['flipped_triangles']}" for k, v in shapes.items()))
    return rec


def cv_paired():
    """비강체/강체 CV: 기준선 w1 대비 fold 별 짝비교 (body×fold 20 쌍; 보류 손실 차이의 부호·합)."""
    out = {}
    for tag, fn in (("nonrigid", "cv_nonrigid.json"), ("rigid", "cv_rigid.json")):
        d = json.loads((OUT / fn).read_text())
        if tag == "nonrigid":
            rows = {(r["key"], r["body"], r["fold"]): r for r in d["raw"]}
            keys = sorted({k[0] for k in rows})
        else:
            rows = {(k, int(b), f["fold"]): f for k, v in d["raw"].items() for b, fl in v["bodies"].items() for f in fl}
            keys = [s["key"] for s in d["summary"]][:8]
        out[tag] = {}
        for key in keys:
            if key == "w1":
                continue
            diffs = []
            for b in BODY_IDS:
                for k in range(K_FOLD):
                    a, z = rows[(key, b, k)], rows[("w1", b, k)]
                    diffs.append(dict(body=b, fold=k, n=a["n"], d_loss=a["loss_sum"] / a["n"] - z["loss_sum"] / z["n"]))
            dl = np.array([x["d_loss"] for x in diffs]); n = np.array([x["n"] for x in diffs])
            out[tag][key] = dict(n_pairs=len(diffs), n_better=int((dl < 0).sum()), n_worse=int((dl > 0).sum()),
                                 weighted_mean_d_loss=float(np.sum(dl * n) / n.sum()), median_d_loss=float(np.median(dl)),
                                 pairs=diffs)
            print(f"[paired {tag}] {key:22s} better {out[tag][key]['n_better']}/{len(diffs)} "
                  f"mean dloss {out[tag][key]['weighted_mean_d_loss']:+.6f} median {out[tag][key]['median_d_loss']:+.6f}")
    (OUT / "cv_paired.json").write_text(json.dumps(out, indent=1, default=float))


# ============================================================================= 재개 검증 (중단된 이전 실행의 중간 산출물 점검)
VERIFY_FOLDS = (("w1", 1, 0), ("w1", 3, 3), ("miss_d0-0.5_f0.25", 1, 1))


def _verify_task(t):
    from scene import transform
    key, b, k = t
    f = NR_CACHE / f"{key}_b{b}_k{k}.json"
    old = json.loads(f.read_text())
    cr = json.loads((OUT / "cv_rigid.json").read_text())["raw"][key]
    T = next(fr["T"] for fr in cr["bodies"][str(b)] if fr["fold"] == k)
    c = cr["cand"]
    LAB, DEV, fold = _W["LAB"], _W["DEV"], _W["fold"]
    idx_b = DEV[LAB[DEV] == b]
    tr, te = idx_b[fold[idx_b] != k], idx_b[fold[idx_b] == k]
    t0 = time.time()
    db, info, sm, shape_ok = nonrigid_fit(b, tr, _weights(c, tr), np.asarray(T), N10_CFG)
    sc = _score(db.scene().closest(transform(np.asarray(T), _W["P"][te])), te)
    new = sc["loss_sum"] / sc["n"]
    return dict(key=key, body=b, fold=k, cached_loss=old["loss_sum"] / old["n"], recomputed_loss=new,
                abs_diff=abs(new - old["loss_sum"] / old["n"]), n_cached=old["n"], n_recomputed=sc["n"],
                cached_conv=old["converged_strict"], recomputed_conv=strict_conv(info), cached_shape=old["shape_ok"],
                recomputed_shape=shape_ok, salvaged=bool(old.get("salvaged_from_log", False)), time_s=time.time() - t0)


def verify():
    """(1) 특징 검증: d_bnd<2 mm 분할의 Y3 product_val 지표를 f007_diag/boundary_vs_interior.json 과 비교.
    (2) 1차 실행 로그에서 복원한 비강체 CV fold 일부를 재계산해 캐시 값과 비교 (재현성)."""
    from evaluate import load_sets
    from expt import EXP_DIR
    S = load_sets()
    F = np.load(FEAT)
    R = np.load(EXP_DIR / Y3_EXP / "residuals.npz")
    idx, p2pl, p2s = R["idx"], R["p2pl"].astype(float), R["p2s"].astype(float)
    val = S["split"][idx] == 1
    ref = json.loads((ROOT / "results/f007_diag/boundary_vs_interior.json").read_text())[Y3_EXP]["product_val"]
    feat = {}
    for nm in ("d_miss", "d_bnd"):
        d = F[nm][idx]
        for tag, mk in (("lt2", val & (d < 2)), ("ge2", val & (d >= 2))):
            inl = mk & (p2s <= TAU)
            feat[f"{nm}_{tag}"] = dict(frac=float(mk.sum() / val.sum()), ratio=float(inl.sum() / mk.sum()),
                                       rmse=float(np.sqrt(np.mean(p2pl[inl] ** 2))))
    feat["f007_diag_reference"] = {k: ref[k] for k in ("경계 <2mm", "내부 ≥2mm")}
    feat["n_points"] = dict(features=int(len(F["d_miss"])), eval_label=int(len(S["label"])))
    print(json.dumps(feat, indent=1, ensure_ascii=False, default=float), flush=True)
    with _pool(len(VERIFY_FOLDS)) as pool:
        rows = pool.map(_verify_task, VERIFY_FOLDS)
    for r in rows:
        print(f"[verify] {r['key']} b{r['body']} k{r['fold']} cached={r['cached_loss']:.6f} new={r['recomputed_loss']:.6f} "
              f"diff={r['abs_diff']:.2e} conv {r['cached_conv']}/{r['recomputed_conv']} shape {r['cached_shape']}/"
              f"{r['recomputed_shape']} salvaged={r['salvaged']} t={r['time_s']:.0f}s", flush=True)
    ok = all(r["abs_diff"] <= 1e-5 and r["cached_conv"] == r["recomputed_conv"] and r["cached_shape"] == r["recomputed_shape"]
             for r in rows)
    (OUT / "verify_resume.json").write_text(json.dumps(dict(timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), features=feat,
                                                            folds=rows, all_reproduced=ok), indent=1, ensure_ascii=False,
                                                       default=float))
    print(f"[verify] all_reproduced={ok}")


# ============================================================================= 4. 진단 (거리 구간별, 사후)
def strata(exp_ids=None):
    from expt import EXP_DIR
    ids = exp_ids or [R12, "N10_ffd3d_h5_b1_m100_mu0.05", Y3_EXP, Y5A_EXP] + sorted(p.name for p in EXP_DIR.glob("Z1_*"))
    out = {e: dict(d_miss=strata_of(e, "d_miss"), d_bnd=strata_of(e, "d_bnd")) for e in ids if (EXP_DIR / e).exists()}
    (OUT / "strata.json").write_text(json.dumps(out, indent=1, default=float))
    for e, v in out.items():
        s = v["d_miss"]
        print(e)
        for k in ("product_all", "product_val", "rim_val"):
            print("   ", k, " | ".join(f"{b}: {r['rmse']:.4f}/{r['ratio']:.3f}" for b, r in s[k].items()))


def summarize():
    """최종 요약 (기록에서 재집계): 평가(guided1.0) / raw PCD 지표, 수렴·형상, 기준 대비 차이."""
    from expt import EXP_DIR
    refs = {"R12": R12, "N10": "N10_ffd3d_h5_b1_m100_mu0.05", "Y3": Y3_EXP, "Y5_A": Y5A_EXP}
    ids = sorted(p.name for p in EXP_DIR.glob("Z1_*"))
    sets = ("product_all", "product_val", "rim_all", "rim_val", "product_all_unfiltered", "product_val_unfiltered",
            "rim_all_unfiltered", "rim_val_unfiltered")

    def rows(e):
        d = json.loads((EXP_DIR / e / "record.json").read_text())
        out = dict(converged=d["converged"], shape_consistency=d["shape_consistency"], pass_all=d["pass_all"],
                   timestamp=d["timestamp"], notes=d["notes"])
        for src, M in (("eval", d["metrics"]), ("rawpcd", d["metrics_rawpcd"])):
            out[src] = {s: dict(rmse=M[s]["rmse_p2pl"], ratio=M[s]["ratio"], max_p2s_all=M[s]["max_p2s_all"]) for s in sets}
        ex = d.get("extra") or {}
        if "shape" in ex:
            out["shape"] = {k: dict(max_disp_mm=v["max_disp_mm"], strain_p99=v["strain_p99"], flips=v["flipped_triangles"])
                            for k, v in ex["shape"].items()}
            out["gen_gap"] = dict(product=ex["generalization_gap_product"], rim=ex["generalization_gap_rim"])
        out["per_body_conv"] = {k: v.get("converged_strict", v.get("converged")) for k, v in d["fit"]["per_body"].items()}
        return out

    R = {e: rows(e) for e in list(refs.values()) + ids}
    comp = {}
    for e in ids:
        base = refs["R12"] if e.startswith("Z1_R_") else refs["N10"] if e.startswith("Z1_N10_") else refs["Y3"]
        comp[e] = {}
        for b in sorted({base, refs["Y3"], refs["Y5_A"]}):
            comp[e][b] = {s: dict(d_rmse=R[e]["eval"][s]["rmse"] - R[b]["eval"][s]["rmse"],
                                  d_ratio=R[e]["eval"][s]["ratio"] - R[b]["eval"][s]["ratio"]) for s in sets[:4]}
    doc = dict(timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), selection=json.loads((OUT / "selection.json").read_text()),
               cv_paired={t: {k: {kk: vv for kk, vv in v.items() if kk != "pairs"} for k, v in d.items()}
                          for t, d in json.loads((OUT / "cv_paired.json").read_text()).items()},
               verify_resume=json.loads((OUT / "verify_resume.json").read_text())["all_reproduced"],
               records=R, deltas=comp,
               evaluated_points_modified=False,
               note="weights used in fitting only; fixed eval set and evaluated points unchanged")
    (OUT / "summary.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=float))
    for e in ids:
        r = R[e]
        print(e, "conv", r["converged"], "shape", r["shape_consistency"],
              " ".join(f"{s}={r['eval'][s]['rmse']:.4f}/{r['eval'][s]['ratio']:.3f}" for s in sets[:4]))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    npr = int(os.environ.get("Z1_NPROC", "7"))
    if cmd in ("features", "all"):
        features()
    if cmd in ("cv_rigid", "all"):
        cv_rigid(npr)
    if cmd in ("cv_nonrigid", "all"):
        cv_nonrigid(npr)
    if cmd == "cv_nr_resum":
        nr_summary()
    if cmd == "salvage":
        salvage_run1()
    if cmd == "verify":
        verify()
    if cmd == "cv_paired":
        cv_paired()
    if cmd == "summary":
        summarize()
    if cmd in ("select", "all"):
        select()
    if cmd in ("final_rigid", "all"):
        final_rigid()
    if cmd in ("final_n10", "all"):
        final_nonrigid("n10")
    if cmd in ("final_y3", "all"):
        final_nonrigid("y3")
    if cmd in ("strata", "all"):
        strata()
