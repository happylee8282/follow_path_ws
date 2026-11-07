"""segment.py 병렬판 — 계산은 segment.main 그대로, 서로 독립인 계산만 동시에 돌린다 (사용자 요청 2026-11-02 «스레드 사용 가능한 파트 적용, 정확도 유지»).

결과(eval_sets.npz·f002_report.json·rim_bands.npz)는 segment.main 과 비트 단위로 같아야 한다. 바꾼 것은 실행 순서와 프로세스뿐이다.
  - 작업 프로세스(fork)는 Open3D·Embree·OpenMP 를 쓰기 전에 만든다 (그 뒤 fork 는 안전하지 않다). 작업 프로세스는 자기 CAD 장면을 따로 만든다
    (Embree 최근접 결과는 장면 인스턴스·프로세스와 무관하게 같다).
  - BLAS 스레드 수는 건드리지 않는다. 지그 ICP 는 BLAS 스레드 수(2 vs 12)만 바꿔도 마지막 자리가 달라진다(sg_fast 2026-11-02 확인) →
    지그 ICP 는 주 프로세스에서 원본과 같은 설정으로 돈다. 작업 프로세스도 같은 기본 설정을 물려받는다.
    대신 OPENBLAS_THREAD_TIMEOUT=4 로 일을 마친 BLAS 스레드가 바로 쉬게 한다 (스레드 수·계산 순서는 그대로, 바쁜 대기만 짧게).
    이것 없이 작업 프로세스 8개가 BLAS 스레드 12개씩 바쁘게 기다리면 회전각 탐색 180개가 8 프로세스로도 43.7 s(혼자 42 s) → 4.4 s (2026-11-02 jet).
  - 동시에 도는 것: 센서 유효점·지그 평면(RANSAC)·외곽 테두리 band(CAD 만 씀) / 높이맵 NCC 회전각 180+25 개 /
    body 라벨링 ICP 5개 + 각 body 거리 / 자석 격자 맞춤. 난수(rng.choice)는 원본과 같은 순서로 주 프로세스에서 먼저 뽑는다.
  - 그림(segmentation.png)은 `segment_par.py plot` 으로 따로 그린다 (eval_sets.npz + PCD 로 같은 그림). 파이프라인은 이것을 R12 와 함께 돌린다.
사용 (src 에서): SG_SERIES=<s> [SG_PAR_WORKERS=8] python segment_par.py [run|plot]   (run 은 그림을 그리지 않는다)
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "4")   # numpy import 전에 (OpenBLAS 가 읽어 들일 때만 적용된다)

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import align_init  # noqa: E402
import segment as S  # noqa: E402
from cad_io import load_cached  # noqa: E402
from common import MAGNET_BODIES, RESULTS, load_pcd, rdir, save_json, verify_inputs  # noqa: E402
from scene import CAD_CACHE, CadScene, transform  # noqa: E402

N_WORKERS = int(os.environ.get("SG_PAR_WORKERS", "8"))
_G = {}   # fork 로 작업 프로세스에 물려줄 값 (P, parts, NCC 입력)
_T0 = [time.time()]


def _t(what):
    print(f"  [segment_par {time.time() - _T0[0]:6.1f}s] {what}", flush=True)


# ----------------------------------------------------------------------------- 작업 프로세스 쪽
def _w_sensor_valid():
    return S.sensor_valid(_G["P"])


def _w_plane():
    return align_init.fit_jig_plane(_G["P"])          # 모듈 속성으로 부른다 (시험 도구의 평면 고정이 그대로 적용되게)


def _w_rim():
    return S.rim_band_masks(_G["parts"])


def _w_ncc(th):
    """align_init.jig_heightmap_init 의 search() 안 한 각도 몫 그대로."""
    Q, yq, Hcr, x0c, z0c, r = (_G["ncc"][k] for k in ("Q", "yq", "Hcr", "x0c", "z0c", "r"))
    X = Q @ align_init.Ry(th).T
    x, z = X[:, 0], X[:, 2]
    x0, z0 = x.min(), z.min()
    nx, nz = int((x.max() - x0) / r) + 1, int((z.max() - z0) / r) + 1
    T, M = align_init._raster(x, z, yq, x0, z0, nx, nz, r)
    T[M == 0] = 0
    c = align_init.masked_ncc(Hcr, T, M)
    k = np.unravel_index(np.argmax(c), c.shape)
    tx = x0c + k[0] * r - x0
    tz = z0c + k[1] * r - z0
    return (c[k], th, tx, tz)


def _w_body(b, idx, all_idx, T_jig):
    """segment.main 4) 의 body 한 개 몫 그대로 + 5) 의 그 body 거리 D[:, b]."""
    from icp import MeshTarget, icp
    P = _G["P"]
    sc = CadScene(_G["parts"], groups=("product",), names=S.BODIES[b][1])
    kw = dict(mode="p2pl", d_schedule=[(S.SEG_DMAX, 30), (1.5, 30), (0.75, 60)], kernel="tukey", kparam=0.5,
              tol_rot=1e-6, tol_trans=1e-4)
    Tb, ib = icp(P[idx], MeshTarget(sc), T_jig, **kw)
    retries = 0
    while not np.all(np.isfinite(Tb)) and retries < 3:
        retries += 1
        idx = np.random.default_rng(1000 + retries).choice(all_idx, min(30000, len(all_idx)), replace=False)
        Tb, ib = icp(P[idx], MeshTarget(sc), T_jig, **kw)
    if not np.all(np.isfinite(Tb)):
        raise RuntimeError(f"{S.BODIES[b][0]} 라벨링 ICP 가 표본을 바꿔도 발산 (NaN)")
    info = {k: v for k, v in ib.items() if k != "history"} | dict(n_src=int(len(idx)), nan_retries=retries)
    return b, Tb, info, sc.closest(transform(Tb, P))["dist"]


def _w_magnet(nm, Xt):
    msc = CadScene(_G["parts"], groups=("magnet",), names=(nm,))
    return S.fit_magnet_grid(Xt, msc)


# ----------------------------------------------------------------------------- 주 프로세스
def _heightmap_init(P, tv, pool_main, res=1.0, h_cap=30.0):
    """align_init.jig_heightmap_init(P, tv, res=1.0) 과 같은 계산. 평면은 작업 프로세스, 회전각 탐색은 새 fork 풀에서."""
    t0 = time.time()
    n, d = pool_main.apply(_w_plane)
    _t("jig plane")
    R0 = align_init.rot_a_to_b(n, np.array([0, 1.0, 0]))
    Q = P @ R0.T
    ty = d + align_init.JIG_TOP_Y
    xs, zs, H = tv["xs"], tv["zs"], tv["H"]
    cres = xs[1] - xs[0]
    step = max(1, int(round(res / cres)))
    Hc = np.nan_to_num(H[::step, ::step], nan=align_init.JIG_TOP_Y - 5)
    Hc = np.minimum(Hc, h_cap + align_init.JIG_TOP_Y)
    pad = int(60 / res)
    c = (Q[:, [0, 2]].min(0) + Q[:, [0, 2]].max(0)) / 2
    span = int(2 * np.linalg.norm(Q[:, [0, 2]] - c, axis=1).max() / res) + 3
    pad = max(pad, -(-(span - min(Hc.shape)) // 2))
    Hc = np.pad(Hc, pad, constant_values=align_init.JIG_TOP_Y)
    x0c, z0c = xs[0] - pad * res, zs[0] - pad * res
    yq = np.minimum(Q[:, 1] + ty, h_cap + align_init.JIG_TOP_Y)
    _G["ncc"] = dict(Q=Q, yq=yq, Hcr=Hc, x0c=x0c, z0c=z0c, r=res)
    # 주 프로세스는 아직 numpy 만 썼다 (Open3D·OpenMP 없음) → 여기서 fork 해도 안전. NCC 는 numpy·scipy.fft 만 쓴다.
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        _t("NCC pool ready")
        res_all = pool.map(_w_ncc, list(np.radians(np.arange(0, 360, 2.0))), chunksize=1)
        _t("NCC 180 angles")
        res_all.sort(key=lambda r: -r[0])
        score, th, tx, tz = res_all[0]
        second = next((r for r in res_all[1:] if abs(np.degrees(r[1] - th) + 180) % 360 - 180 > 10), None)
        ths = th + np.radians(np.arange(-3, 3.01, 0.25))
        r2 = pool.map(_w_ncc, list(ths), chunksize=1)
    _G.pop("ncc")
    r2.sort(key=lambda r: -r[0])
    score, th, tx, tz = r2[0]
    T = np.eye(4)
    T[:3, :3] = align_init.Ry(th) @ R0
    T[:3, 3] = [tx, ty, tz]
    return T, dict(method="jig_plane+heightmap_NCC", score=float(score), theta_deg=float(np.degrees(th)),
                   second_peak_score=float(second[0]) if second else None,
                   second_peak_theta_deg=float(np.degrees(second[1])) if second else None,
                   plane_normal=n.tolist(), plane_d=float(d), time_s=time.time() - t0)


def main():
    from icp import MeshTarget, icp
    t_start = _T0[0] = time.time()
    rep = dict(inputs=verify_inputs())
    P = load_pcd()
    parts = load_cached(CAD_CACHE)
    tv = dict(np.load(rdir("f001") / "cad_topview_0.25.npz"))
    _G.update(P=P, parts=parts)
    pose_src = os.environ.get("SG_SEG_POSES_FROM")
    pool = mp.get_context("fork").Pool(N_WORKERS)     # Open3D 를 쓰기 전에
    try:
        a_valid = pool.apply_async(_w_sensor_valid)
        a_rim = pool.apply_async(_w_rim)

        # 1) 센서 유효점 (작업 프로세스) / 2) 초기 정렬 + 지그 ICP
        rng = np.random.default_rng(0)
        if pose_src:
            valid, rep["sensor_validity"] = a_valid.get()
            Zp = np.load(RESULTS / f"f002_{pose_src}" / "eval_sets.npz")
            Zrep = json.loads((RESULTS / f"f002_{pose_src}" / "f002_report.json").read_text())
            assert Zrep["inputs"]["pcd_sha256"] == rep["inputs"]["pcd_sha256"], "자세 재사용은 같은 PCD 에서만"
            assert np.array_equal(Zp["valid"], valid), "센서 유효점이 원본 시리즈와 다름"
            T_jig = Zp["T_jig"]
            rep["poses_from"] = dict(series=pose_src, file=str((RESULTS / f"f002_{pose_src}" / "eval_sets.npz").relative_to(RESULTS.parent)))
            rep["init"], rep["jig_icp"] = Zrep["init"], Zrep["jig_icp"]
            full = CadScene(parts)
            SJ = CadScene(parts, groups=("jig",))
        else:
            T0, init = _heightmap_init(P, tv, pool)
            _t("heightmap init")
            valid, rep["sensor_validity"] = a_valid.get()
            _t("sensor valid")
            rep["init"] = init
            full = CadScene(parts)
            SJ = CadScene(parts, groups=("jig",))
            r0 = full.closest(transform(T0, P))
            jig0 = (full.groups[r0["part"]] == "jig") & (r0["dist"] < 1.0) & valid
            Jidx = rng.choice(np.nonzero(jig0)[0], min(80000, int(jig0.sum())), replace=False)
            T_jig, info = icp(P[Jidx], MeshTarget(SJ), T0, mode="p2pl", d_schedule=[(1.0, 40), (0.5, 60)],
                              kernel="tukey", kparam=0.3)
            rep["jig_icp"] = {k: v for k, v in info.items() if k != "history"}
            _t("jig ICP")
        # 원본 순서: sensor_validity 가 init 보다 먼저 rep 에 들어간다
        rep = {k: rep[k] for k in ("inputs", "sensor_validity")} | {k: v for k, v in rep.items() if k not in ("inputs", "sensor_validity")}

        # 3) 1차 라벨 (지그 자세 기준)
        X = transform(T_jig, P)
        rf = full.closest(X)
        grp = full.groups[rf["part"]]
        name2body = {n: b for b, (_, ns) in S.BODIES.items() for n in ns}
        body0 = np.array([name2body.get(full.names[k], 0) if full.groups[k] == "product" else 0 for k in rf["part"]])
        lab1 = np.full(len(P), -1)
        lab1[(grp == "jig") & (rf["dist"] < S.SEG_DMAX)] = 0
        pm = (grp == "product") & (rf["dist"] < S.SEG_DMAX)
        lab1[pm] = body0[pm]
        rep["label_pass1_counts"] = {str(k): int((lab1 == k).sum()) for k in range(-1, 6)}
        _t("pass-1 labels")

        # 4) body 별 강체 라벨링 정합 — 표본은 원본 순서대로 먼저 뽑고, ICP 5개 + 각 body 거리는 동시에
        D = np.full((len(P), 7 if MAGNET_BODIES else 6), np.inf)
        T_body = {}
        rep["body_icp"] = {}
        if pose_src:
            T_body = {b: Zp[f"T_body{b}"] for b in S.BODIES}
            rep["body_icp"] = Zrep["body_icp"]
            D[:, 0] = SJ.closest(X)["dist"]
            bsc = S.body_scenes(parts)
            for b in S.BODIES:
                D[:, b] = bsc[b].closest(transform(T_body[b], P))["dist"]
        else:
            jobs = []
            for b in S.BODIES:
                all_idx = np.nonzero((lab1 == b) & valid)[0]
                idx = all_idx
                if len(idx) > 30000:
                    idx = rng.choice(idx, 30000, replace=False)
                jobs.append(pool.apply_async(_w_body, (b, idx, all_idx, T_jig)))
            D[:, 0] = SJ.closest(X)["dist"]
            for j in jobs:
                b, Tb, info, db = j.get()
                T_body[b] = Tb
                rep["body_icp"][S.BODIES[b][0]] = info
                D[:, b] = db
                _t(f"body ICP {b}")

        # 5a) 자석: 실물 확인은 주 프로세스, 격자 맞춤은 동시에
        T_mag = {}
        if MAGNET_BODIES:
            rep["magnet_fit"] = {}
            todo = []
            for k in np.nonzero(full.groups == "magnet")[0]:
                nm = full.names[k]
                V = [p for p in parts if p["group"] == "magnet" and p["name"] == nm][0]["vertices"]
                ytop = float(V[:, 1].max())
                inxz = np.all((X[:, [0, 2]] >= V[:, [0, 2]].min(0) - S.MAG_TOP_XZ) & (X[:, [0, 2]] <= V[:, [0, 2]].max(0) + S.MAG_TOP_XZ), axis=1)
                near = valid & inxz
                top = near & (X[:, 1] >= ytop + S.MAG_TOP_BAND[0]) & (X[:, 1] <= ytop + S.MAG_TOP_BAND[1]) & (D[:, :6].min(1) > S.MAG_UNEXPL)
                n_top = int(top.sum())
                info_m = dict(n_near=int(near.sum()), n_top_band_unexplained=n_top, y_top_cad=ytop,
                              y_meas_max=float(X[near, 1].max()) if near.any() else None, present=bool(n_top >= S.MAG_MIN_TOP))
                todo.append((nm, info_m, pool.apply_async(_w_magnet, (nm, X[top])) if info_m["present"] else None))
            for nm, info_m, job in todo:
                if job is None:
                    rep["magnet_fit"][nm] = dict(info_m, fitted=False)
                    continue
                shift, im = job.get()
                ok = bool(im["median_dist_best"] <= S.MAG_FIT_MAXMED and not im["at_grid_edge"])
                if ok:
                    Tm = T_jig.copy()
                    Tm[:3, 3] = T_jig[:3, 3] + shift
                    T_mag[nm] = Tm
                rep["magnet_fit"][nm] = dict(info_m, **im, fitted=True, accepted=ok)

            for nm, Tm in T_mag.items():
                msc = CadScene(parts, groups=("magnet",), names=(nm,))
                V = msc.parts[0]["vertices"]
                Xm = transform(Tm, P)
                near = np.all((Xm >= V.min(0) - S.SEG_DMAX - 1) & (Xm <= V.max(0) + S.SEG_DMAX + 1), axis=1)
                if near.any():
                    r = msc.closest(Xm[near])
                    d = np.where(S.magnet_valid_corr(r, Tm[:3, 3]), r["dist"], np.inf)
                    D[near, 6] = np.minimum(D[near, 6], d)
        _t("magnets")
        amin = D[:, :6].argmin(1)
        dmin = D[np.arange(len(P)), amin]
        label = np.where(dmin < S.SEG_DMAX, amin, -1)
        if MAGNET_BODIES:
            mag = (D[:, 6] < S.SEG_DMAX) & (D[:, 6] + S.MAG_MARGIN < dmin)
            label[mag] = S.MAG_LABEL
            was = lambda b: (amin == b) & (dmin < S.SEG_DMAX) & mag  # noqa: E731
            rep["magnet_relabel_from_v6_rule"] = {S.BODIES[b][0]: int(was(b).sum()) for b in S.BODIES}
            rep["magnet_relabel_valid_good_corr"] = {S.BODIES[b][0]: int((was(b) & valid & (D[:, b] <= 0.3)).sum()) for b in S.BODIES}
            rep["magnet_rule"] = dict(min_top=S.MAG_MIN_TOP, top_band=S.MAG_TOP_BAND, top_xz=S.MAG_TOP_XZ, inside=S.MAG_INSIDE, margin=S.MAG_MARGIN,
                                      fit_max_median=S.MAG_FIT_MAXMED,
                                      present=[nm for nm, v in rep["magnet_fit"].items() if v.get("present")], accepted=list(T_mag))
        lab_name = lambda k: "magnet" if k == S.MAG_LABEL else ("unknown" if k < 0 else ("jig" if k == 0 else S.BODIES[k][0]))  # noqa: E731
        codes = ([S.MAG_LABEL] if MAGNET_BODIES else []) + list(range(-1, 6))
        rep["label_counts"] = {lab_name(k): int((label == k).sum()) for k in codes}
        rep["label_counts_valid"] = {lab_name(k): int(((label == k) & valid).sum()) for k in codes}
        unk = (label == -1)
        rep["unknown_height_stats"] = dict(n=int(unk.sum()), y_W_pct=np.percentile(X[unk, 1], [5, 50, 95]).round(2).tolist() if unk.any() else None)

        # 6) 본딩 외곽 테두리 (band 는 처음부터 작업 프로세스에서 계산)
        rim_info = a_rim.get()
        _t("rim band")
    finally:
        pool.close()
        pool.join()
    rim = np.zeros(len(P), bool)
    for b in S.HOUSING_BODIES:
        m = label == b
        Xb = transform(T_body[b], P[m])
        rim[np.nonzero(m)[0][S.lookup(rim_info[b], Xb)]] = True
    rep["rim_definition"] = dict(bodies=[S.BODIES[b][0] for b in S.HOUSING_BODIES], width_mm=S.RIM_WIDTH,
                                 rule="CAD 상면(+Y) 직교투영 footprint 의 외곽 윤곽선(구멍 채움)으로부터 RIM_WIDTH 이내 band, 해당 하우징 body 표면")
    rep["rim_band_area_mm2"] = {S.BODIES[b][0]: float(rim_info[b]["band"].sum() * 0.01) for b in S.HOUSING_BODIES}
    rep["rim_band_visible_area_mm2"] = {S.BODIES[b][0]: float(rim_info[b]["band_visible"].sum() * 0.01) for b in S.HOUSING_BODIES}

    # 7) dev/val 공간 분할
    split = np.full(len(P), -1)
    for b in S.BODIES:
        m = label == b
        Xb = transform(T_body[b], P[m])
        split[m] = (np.floor(Xb[:, 0] / S.SPLIT_BLOCK) + np.floor(Xb[:, 2] / S.SPLIT_BLOCK)).astype(int) % 2
    prod = (label >= 1) & valid
    rep["eval_sets"] = dict(
        product_all=int(prod.sum()), product_dev=int((prod & (split == 0)).sum()), product_val=int((prod & (split == 1)).sum()),
        rim_all=int((prod & rim).sum()), rim_dev=int((prod & rim & (split == 0)).sum()), rim_val=int((prod & rim & (split == 1)).sum()),
        jig=int(((label == 0) & valid).sum()),
        per_body={S.BODIES[b][0]: dict(all=int(((label == b) & valid).sum()), rim=int(((label == b) & valid & rim).sum()))
                  for b in S.BODIES})
    OUT = S.OUT
    np.savez_compressed(OUT / "eval_sets.npz", valid=valid, label=label.astype(np.int8), rim=rim,
                        split=split.astype(np.int8), T_jig=T_jig,
                        **{f"T_body{b}": T_body[b] for b in S.BODIES},
                        **({"magnet_names": np.array(list(T_mag), dtype=str),
                            "T_mag": np.stack(list(T_mag.values())) if T_mag else np.zeros((0, 4, 4))} if MAGNET_BODIES else {}))
    rep["files"] = dict(eval_sets=str((OUT / "eval_sets.npz").relative_to(RESULTS.parent)))
    rep["bodies"] = {b: dict(name=n, parts=list(ns)) for b, (n, ns) in S.BODIES.items()}
    save_json(rep, OUT / "f002_report.json")
    np.savez_compressed(OUT / "rim_bands.npz", **{f"{k}_{b}": rim_info[b][k] for b in S.HOUSING_BODIES
                                                 for k in ("xs", "zs", "band", "band_visible", "foot", "outer")})
    print(json.dumps({k: rep[k] for k in ["sensor_validity", "label_counts", "label_counts_valid", "unknown_height_stats",
                                          "rim_band_area_mm2", "rim_band_visible_area_mm2", "eval_sets"]}, indent=1, ensure_ascii=False))
    print(rep["jig_icp"])
    print(f"[segment_par] {time.time() - t_start:.1f}s (workers {N_WORKERS}, 그림은 'segment_par.py plot')", flush=True)


def plot():
    """segment.main 끝의 시각화와 같은 그림 — 저장된 eval_sets.npz 와 PCD 로 그린다."""
    import matplotlib.pyplot as plt
    E = np.load(S.OUT / "eval_sets.npz")
    P = load_pcd()
    X = transform(E["T_jig"], P)
    valid, rim = E["valid"], E["rim"]
    label, split = E["label"].astype(np.int64), E["split"].astype(np.int64)
    fig, ax = plt.subplots(1, 2, figsize=(20, 11))
    cmap = plt.get_cmap("tab10")
    for k, nm in ([(S.MAG_LABEL, "magnet")] if MAGNET_BODIES else []) + [(-1, "unknown"), (0, "jig")] + [(b, S.BODIES[b][0]) for b in S.BODIES]:
        m = (label == k) & valid
        s = m.nonzero()[0][::3 if k == 0 else 1]
        ax[0].scatter(X[s, 0], X[s, 2], s=0.05 if k != S.MAG_LABEL else 0.3,
                      color="0.85" if k == 0 else ("c" if k == S.MAG_LABEL else ("k" if k < 0 else cmap(k))), label=nm)
    inv = ~valid
    ax[0].scatter(X[inv, 0], X[inv, 2], s=0.5, c="m", label="sensor invalid")
    ax[0].legend(markerscale=40); ax[0].set_aspect("equal"); ax[0].set_title("PCD labels (W frame, jig pose)")
    pm = (label >= 1) & valid
    ax[1].scatter(X[pm & ~rim, 0], X[pm & ~rim, 2], s=0.05, c=np.where(split[pm & ~rim] == 0, 0.3, 0.7), cmap="coolwarm", vmin=0, vmax=1)
    ax[1].scatter(X[pm & rim, 0], X[pm & rim, 2], s=0.2, c="k")
    ax[1].set_aspect("equal"); ax[1].set_title("product eval set: blue=dev, red=val (10mm checker), black=bonding rim")
    plt.tight_layout(); plt.savefig(S.OUT / "segmentation.png", dpi=90); plt.close()


if __name__ == "__main__":
    {"run": main, "plot": plot}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
