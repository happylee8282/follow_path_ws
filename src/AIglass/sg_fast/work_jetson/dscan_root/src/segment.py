"""F002: Camera PCD 영역 분할(제품/지그/미분류), 고정 평가 집합, 본딩 외곽 테두리, dev/val 공간 분할.

고정 평가 집합은 PCD 인덱스 마스크로 저장되며 이후 모든 실험에서 변경하지 않는다.
 - valid: 센서 기준 유효점 (SOR + radius outlier) — PCD 만으로 결정, 정합 잔차와 무관
 - label: -1 미분류, 0 지그, 1..5 제품 강체 body (BODIES 순서), -2 자석 (MAGNET_BODIES 시리즈만, 평가 제외)
 - rim: 본딩 대상 외곽 테두리 (CAD 정의 → 라벨링 정합으로 PCD 에 1회 매핑 후 고정)
 - split: 0 = dev(정합/파라미터 조정), 1 = val(검증 전용). CAD body 국소좌표 10mm 체커보드.
라벨링 정합(jig ICP + body 별 강체 ICP)은 집합 소속 결정에만 사용하며 평가 지표 산출에 사용하지 않는다.
"""
from __future__ import annotations

import json
import os

import matplotlib
import numpy as np
import open3d as o3d
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from align_init import jig_heightmap_init  # noqa: E402
from cad_io import load_cached  # noqa: E402
from common import MAGNET_BODIES, RESULTS, SENSOR_RADIUS_MM, load_pcd, rdir, save_json, verify_inputs  # noqa: E402
from icp import MeshTarget, icp  # noqa: E402
from scene import CAD_CACHE, CadScene, transform  # noqa: E402

OUT = rdir("f002")
OUT.mkdir(parents=True, exist_ok=True)

SPK_R = ("L01603F-001:1", "AG_FPCB_SPK_R_AF0:1", "AG_TAPE_SPEAKER:1", "AG_BRACKET_SPK_UPPER:1", "AG_PAD-CONN_SPK-RT:1")
SPK_L = ("AG_FPCB_SPK_L_AF0:1", "AG_BRACKET_SPK_UPPER_L:1", "L01603F-001:2", "AG_TAPE_SPEAKER:2")
BODIES = {1: ("COVER_REAR", ("AG_COVER_REAR:1",)), 2: ("TEMPLE_L", ("AG_TEMPLE_LOWER_LEFT:1",)),
          3: ("TEMPLE_R", ("AG_TEMPLE_LOWER_RIGHT:1",)), 4: ("SPK_R", SPK_R), 5: ("SPK_L", SPK_L)}
HOUSING_BODIES = (1, 2, 3)  # 본딩 대상 하우징
SEG_DMAX = 3.0  # mm: 제품 최대 예상 편차(2mm)+여유
RIM_WIDTH = 2.0  # mm: 외곽 윤곽선으로부터 상면 투영 거리
SPLIT_BLOCK = 10.0  # mm
MAG_LABEL = -2  # 자석 라벨 (label >= 1 = 제품 이므로 평가·적합에서 자동 제외)
# 실물 확인 (리뷰 2026-10-28: CAD 자석 중 실물이 없는 위치가 있어, 확인 없이 후보로 두면 그 자리 제품 점을 자석으로 빼앗았다)
MAG_MIN_TOP = 20     # CAD 자석 윗면 높이 띠(ytop−1.0 … ytop+0.5)·평면 범위(bbox + 1.5 mm) 안에서 다른 CAD(지그·body)로 설명되지 않는
                     # (거리 > MAG_UNEXPL) 유효점이 이 수 이상이어야 '실물 있음'. 같은 높이의 다른 표면(제품에 가려진 하부 자석 등)을 배제
MAG_UNEXPL = 0.5     # mm
MAG_TOP_BAND = (-1.0, 0.5)  # mm (W y, 자석 CAD 최고점 기준). 실물 자석이 CAD 대비 ~1 mm 옆·0.4 mm 아래여도 잡히도록 면 근접 대신 높이로
MAG_TOP_XZ = 1.5     # mm
MAG_INSIDE = 1.0     # mm: 자석 부피 안쪽 깊이(p2pl < -1.0) 점은 라벨 거리에서 제외 (실물이면 가려져 측정될 수 없음, 자세 오차 여유 1 mm)
MAG_GRID = ((0.1, 2.0, 0.25, 1.0), (0.02, 0.1, 0.02, 0.1))  # (측방 간격, 측방 반폭, 높이 간격, 높이 반폭) mm: 거친 → 세밀
MAG_FIT_TAU = 0.5    # mm: 격자 탐색 비용 = mean(min(d, τ)²), d = 윗면 띠 점 ↔ CAD 자석 표면
MAG_FIT_NMAX = 300   # 격자 탐색에 쓰는 윗면 띠 점 수 상한 (고정 시드 표본)
MAG_FIT_MAXMED = 0.15  # mm: 정합 후 윗면 띠 점 ↔ CAD 자석 거리 중앙값이 이 이하이고 탐색 경계가 아니어야 수용(라벨 후보)
MAG_MARGIN = 0.1     # mm: 자석 거리가 다른 후보(지그·body)보다 이만큼 이상 가까울 때만 자석 라벨


def sensor_valid(P):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    _, i1 = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    m1 = np.zeros(len(P), bool); m1[i1] = True
    _, i2 = pc.remove_radius_outlier(nb_points=8, radius=SENSOR_RADIUS_MM)
    m2 = np.zeros(len(P), bool); m2[i2] = True
    return m1 & m2, dict(sor_removed=int((~m1).sum()), radius_removed=int((~m2).sum()), valid=int((m1 & m2).sum()),
                         radius_mm=SENSOR_RADIUS_MM)


def magnet_valid_corr(r, cam):
    """자석 라벨 거리로 쓸 수 있는 점: 최근접 면이 카메라를 향하고(n·(cam−q) > 0) 부피 안쪽 깊이가 아님(p2pl ≥ −MAG_INSIDE)."""
    return (((cam - r["q"]) * r["n"]).sum(1) > 0) & (r["p2pl"] >= -MAG_INSIDE)


def fit_magnet_grid(Xt, sc, seed=0):
    """실물 자석 평행이동(W 좌표 점 이동량): 윗면 높이 띠 점 Xt 를 CAD 자석 표면에 맞추는 거친→세밀 격자 탐색.
    원기둥(3x5 mm)은 축 대칭이라 축 회전이 관측되지 않고 압입 자석 기울기는 무시한다. ICP(Tukey 0.5) 는 1 mm 이상 측방
    어긋남을 따라가지 못해(2026-10-28 확인) 측방 ±2 mm 전역 탐색을 쓴다. 반환 (shift, info)."""
    if len(Xt) > MAG_FIT_NMAX:
        Xt = Xt[np.random.default_rng(seed).choice(len(Xt), MAG_FIT_NMAX, replace=False)]

    def cost(S):
        out = []
        for i in range(0, len(S), 4000):
            Y = (Xt[None] + S[i:i + 4000, None]).reshape(-1, 3)
            d = sc.closest(Y)["dist"].reshape(-1, len(Xt))
            out.append(np.mean(np.minimum(d, MAG_FIT_TAU) ** 2, axis=1))
        return np.concatenate(out)

    c = np.zeros(3)
    c_zero = float(cost(c[None])[0])
    for sxz, hxz, sy, hy in MAG_GRID:
        gxz, gy = np.arange(-hxz, hxz + 1e-9, sxz), np.arange(-hy, hy + 1e-9, sy)
        S = c + np.stack(np.meshgrid(gxz, gy, gxz, indexing="ij"), -1).reshape(-1, 3)
        cs = cost(S)
        c = S[int(np.argmin(cs))]
    c_best = float(cost(c[None])[0])
    d = sc.closest(Xt + c)["dist"]
    return c, dict(n_fit=int(len(Xt)), shift_mm=c.tolist(), shift_norm_mm=float(np.linalg.norm(c)), cost_zero=c_zero,
                   cost_best=c_best, median_dist_zero=float(np.median(sc.closest(Xt)["dist"])), median_dist_best=float(np.median(d)),
                   at_grid_edge=bool(np.any(np.abs(c[[0, 2]]) >= MAG_GRID[0][1] - 1e-9) or abs(c[1]) >= MAG_GRID[0][3] - 1e-9))


def body_scenes(parts):
    return {b: CadScene(parts, groups=("product",), names=names) for b, (_, names) in BODIES.items()}


def rim_band_masks(parts, res=0.1):
    """각 하우징 body 의 상면 투영 외곽 윤곽선 band (CAD W 좌표). 반환: {b: (xs, zs, band_mask)}"""
    full = CadScene(parts)
    out = {}
    for b in HOUSING_BODIES:
        sc = CadScene(parts, groups=("product",), names=BODIES[b][1])
        V = np.vstack([p["vertices"] for p in sc.parts])
        lo, hi = V.min(0) - 3, V.max(0) + 3
        xs, zs, Hb, Pb, _ = sc.topview((lo[0], hi[0]), (lo[2], hi[2]), res=res)
        _, _, Hf, Pf, _ = full.topview((lo[0], hi[0]), (lo[2], hi[2]), res=res)
        foot = np.isfinite(Hb)
        outer = ndimage.binary_fill_holes(ndimage.binary_closing(foot, iterations=3))
        dist_in = ndimage.distance_transform_edt(outer) * res
        visible_top = np.isfinite(Hf) & np.isfinite(Hb) & (np.abs(Hf - Hb) < 1e-3)
        band = outer & (dist_in <= RIM_WIDTH) & foot
        out[b] = dict(xs=xs, zs=zs, band=band, band_visible=band & visible_top, foot=foot, outer=outer,
                      visible_top=visible_top)
    return out


def lookup(mask_info, X):
    xs, zs, M = mask_info["xs"], mask_info["zs"], mask_info["band"]
    res = xs[1] - xs[0]
    i = np.round((X[:, 0] - xs[0]) / res).astype(int)
    j = np.round((X[:, 2] - zs[0]) / res).astype(int)
    ok = (i >= 0) & (i < len(xs)) & (j >= 0) & (j < len(zs))
    out = np.zeros(len(X), bool)
    out[ok] = M[i[ok], j[ok]]
    return out


def main():
    rep = dict(inputs=verify_inputs())
    P = load_pcd()
    parts = load_cached(CAD_CACHE)
    tv = dict(np.load(rdir("f001") / "cad_topview_0.25.npz"))

    # 1) 센서 유효점
    valid, rep["sensor_validity"] = sensor_valid(P)

    # 2) 초기 정렬 + 지그 ICP (라벨링용)
    # SG_SEG_POSES_FROM=<series>: 같은 PCD 의 다른 시리즈 동결 라벨링 자세(T_jig, T_body)를 재사용한다. 지그 평면 RANSAC
    # (open3d segment_plane)이 시드 고정에도 실행마다 달라 T_jig 가 ~0.1 mm 흔들리므로(2026-10-28 확인), 변경 효과만 비교할 때 쓴다.
    pose_src = os.environ.get("SG_SEG_POSES_FROM")
    full = CadScene(parts)
    rng = np.random.default_rng(0)
    SJ = CadScene(parts, groups=("jig",))
    if pose_src:
        Zp = np.load(RESULTS / f"f002_{pose_src}" / "eval_sets.npz")
        Zrep = json.loads((RESULTS / f"f002_{pose_src}" / "f002_report.json").read_text())
        assert Zrep["inputs"]["pcd_sha256"] == rep["inputs"]["pcd_sha256"], "자세 재사용은 같은 PCD 에서만"
        assert np.array_equal(Zp["valid"], valid), "센서 유효점이 원본 시리즈와 다름"
        T_jig = Zp["T_jig"]
        rep["poses_from"] = dict(series=pose_src, file=str((RESULTS / f"f002_{pose_src}" / "eval_sets.npz").relative_to(RESULTS.parent)))
        rep["init"], rep["jig_icp"] = Zrep["init"], Zrep["jig_icp"]
    else:
        T0, rep["init"] = jig_heightmap_init(P, tv, res=1.0)
        r0 = full.closest(transform(T0, P))
        jig0 = (full.groups[r0["part"]] == "jig") & (r0["dist"] < 1.0) & valid
        Jidx = rng.choice(np.nonzero(jig0)[0], min(80000, int(jig0.sum())), replace=False)
        T_jig, info = icp(P[Jidx], MeshTarget(SJ), T0, mode="p2pl", d_schedule=[(1.0, 40), (0.5, 60)],
                          kernel="tukey", kparam=0.3)
        rep["jig_icp"] = {k: v for k, v in info.items() if k != "history"}

    # 3) 1차 라벨 (지그 자세 기준)
    X = transform(T_jig, P)
    rf = full.closest(X)
    grp = full.groups[rf["part"]]
    bsc = body_scenes(parts)
    name2body = {n: b for b, (_, ns) in BODIES.items() for n in ns}
    body0 = np.array([name2body.get(full.names[k], 0) if full.groups[k] == "product" else 0 for k in rf["part"]])
    lab1 = np.full(len(P), -1)
    lab1[(grp == "jig") & (rf["dist"] < SEG_DMAX)] = 0
    pm = (grp == "product") & (rf["dist"] < SEG_DMAX)
    lab1[pm] = body0[pm]
    rep["label_pass1_counts"] = {str(k): int((lab1 == k).sum()) for k in range(-1, 6)}

    # 4) body 별 강체 라벨링 정합
    T_body = {}
    rep["body_icp"] = {}
    if pose_src:
        T_body = {b: Zp[f"T_body{b}"] for b in BODIES}
        rep["body_icp"] = Zrep["body_icp"]
    for b in ([] if pose_src else BODIES):
        idx = np.nonzero((lab1 == b) & valid)[0]
        if len(idx) > 30000:
            idx = rng.choice(idx, 30000, replace=False)
        Tb, ib = icp(P[idx], MeshTarget(bsc[b]), T_jig, mode="p2pl",
                     d_schedule=[(SEG_DMAX, 30), (1.5, 30), (0.75, 60)], kernel="tukey", kparam=0.5,
                     tol_rot=1e-6, tol_trans=1e-4)
        retries = 0
        # v15 TEMPLE_R: 이 표본에서만 ICP 가 발산해 자세가 NaN → 2차 라벨 전부 미분류. 유한하지 않을 때만 다른 표본으로 다시 (정상 시리즈는 그대로)
        while not np.all(np.isfinite(Tb)) and retries < 3:
            retries += 1
            all_idx = np.nonzero((lab1 == b) & valid)[0]
            idx = np.random.default_rng(1000 + retries).choice(all_idx, min(30000, len(all_idx)), replace=False)
            Tb, ib = icp(P[idx], MeshTarget(bsc[b]), T_jig, mode="p2pl",
                         d_schedule=[(SEG_DMAX, 30), (1.5, 30), (0.75, 60)], kernel="tukey", kparam=0.5,
                         tol_rot=1e-6, tol_trans=1e-4)
        if not np.all(np.isfinite(Tb)):
            raise RuntimeError(f"{BODIES[b][0]} 라벨링 ICP 가 표본을 바꿔도 발산 (NaN)")
        T_body[b] = Tb
        rep["body_icp"][BODIES[b][0]] = {k: v for k, v in ib.items() if k != "history"} | dict(n_src=int(len(idx)), nan_retries=retries)

    # 5) 2차 라벨: 각 body 를 자기 자세로 두고 최근접 할당 (지그는 T_jig, 자석은 자석별 자세)
    D = np.full((len(P), 7 if MAGNET_BODIES else 6), np.inf)
    D[:, 0] = SJ.closest(X)["dist"]
    for b in BODIES:
        D[:, b] = bsc[b].closest(transform(T_body[b], P))["dist"]

    # 5a) (MAGNET_BODIES) 자석 (지그·body 거리 D[:, :6] 계산 후): ① 실물 확인(CAD 윗면 높이 띠에서 지그·body 로 설명되지 않는
    #     유효점 수) → ② 실물만 강체(평행이동) 정합(그 점들로 격자 탐색, T_jig 기준) → ③ 실물 자석만 2차 라벨 후보. 나머지는 제외.
    T_mag = {}
    if MAGNET_BODIES:
        rep["magnet_fit"] = {}
        for k in np.nonzero(full.groups == "magnet")[0]:
            nm = full.names[k]
            msc = CadScene(parts, groups=("magnet",), names=(nm,))
            V = msc.parts[0]["vertices"]
            ytop = float(V[:, 1].max())
            inxz = np.all((X[:, [0, 2]] >= V[:, [0, 2]].min(0) - MAG_TOP_XZ) & (X[:, [0, 2]] <= V[:, [0, 2]].max(0) + MAG_TOP_XZ), axis=1)
            near = valid & inxz
            top = near & (X[:, 1] >= ytop + MAG_TOP_BAND[0]) & (X[:, 1] <= ytop + MAG_TOP_BAND[1]) & (D[:, :6].min(1) > MAG_UNEXPL)
            n_top = int(top.sum())
            info_m = dict(n_near=int(near.sum()), n_top_band_unexplained=n_top, y_top_cad=ytop,
                          y_meas_max=float(X[near, 1].max()) if near.any() else None, present=bool(n_top >= MAG_MIN_TOP))
            if not info_m["present"]:
                rep["magnet_fit"][nm] = dict(info_m, fitted=False)
                continue
            shift, im = fit_magnet_grid(X[top], msc)
            ok = bool(im["median_dist_best"] <= MAG_FIT_MAXMED and not im["at_grid_edge"])
            if ok:  # 수용된 실물 자석만 라벨 후보 (정합이 나쁘면 자석 면이 아닌 다른 미모델 표면일 수 있어 제외)
                Tm = T_jig.copy()
                Tm[:3, 3] = T_jig[:3, 3] + shift
                T_mag[nm] = Tm
            rep["magnet_fit"][nm] = dict(info_m, **im, fitted=True, accepted=ok)

    if MAGNET_BODIES:
        for nm, Tm in T_mag.items():  # 실물 자석만, 주변(bbox + SEG_DMAX + 1 mm) 점만 질의
            msc = CadScene(parts, groups=("magnet",), names=(nm,))
            V = msc.parts[0]["vertices"]
            Xm = transform(Tm, P)
            near = np.all((Xm >= V.min(0) - SEG_DMAX - 1) & (Xm <= V.max(0) + SEG_DMAX + 1), axis=1)
            if near.any():
                r = msc.closest(Xm[near])
                d = np.where(magnet_valid_corr(r, Tm[:3, 3]), r["dist"], np.inf)
                D[near, 6] = np.minimum(D[near, 6], d)
    amin = D[:, :6].argmin(1)
    dmin = D[np.arange(len(P)), amin]
    label = np.where(dmin < SEG_DMAX, amin, -1)
    if MAGNET_BODIES:
        mag = (D[:, 6] < SEG_DMAX) & (D[:, 6] + MAG_MARGIN < dmin)
        label[mag] = MAG_LABEL
        was = lambda b: (amin == b) & (dmin < SEG_DMAX) & mag  # noqa: E731  자석이 없었다면 body b 였을 점
        rep["magnet_relabel_from_v6_rule"] = {BODIES[b][0]: int(was(b).sum()) for b in BODIES}
        rep["magnet_relabel_valid_good_corr"] = {BODIES[b][0]: int((was(b) & valid & (D[:, b] <= 0.3)).sum()) for b in BODIES}
        rep["magnet_rule"] = dict(min_top=MAG_MIN_TOP, top_band=MAG_TOP_BAND, top_xz=MAG_TOP_XZ, inside=MAG_INSIDE, margin=MAG_MARGIN,
                                  fit_max_median=MAG_FIT_MAXMED,
                                  present=[nm for nm, v in rep["magnet_fit"].items() if v.get("present")], accepted=list(T_mag))
    # 지그 상면 위 높이로 떠 있는데 미분류인 점 (제품 편차 > 3mm 가능성) 점검
    lab_name = lambda k: "magnet" if k == MAG_LABEL else ("unknown" if k < 0 else ("jig" if k == 0 else BODIES[k][0]))  # noqa: E731
    codes = ([MAG_LABEL] if MAGNET_BODIES else []) + list(range(-1, 6))
    rep["label_counts"] = {lab_name(k): int((label == k).sum()) for k in codes}
    rep["label_counts_valid"] = {lab_name(k): int(((label == k) & valid).sum()) for k in codes}
    unk = (label == -1)
    rep["unknown_height_stats"] = dict(n=int(unk.sum()), y_W_pct=np.percentile(X[unk, 1], [5, 50, 95]).round(2).tolist() if unk.any() else None)

    # 6) 본딩 외곽 테두리
    rim_info = rim_band_masks(parts)
    rim = np.zeros(len(P), bool)
    for b in HOUSING_BODIES:
        m = label == b
        Xb = transform(T_body[b], P[m])
        rim[np.nonzero(m)[0][lookup(rim_info[b], Xb)]] = True
    rep["rim_definition"] = dict(bodies=[BODIES[b][0] for b in HOUSING_BODIES], width_mm=RIM_WIDTH,
                                 rule="CAD 상면(+Y) 직교투영 footprint 의 외곽 윤곽선(구멍 채움)으로부터 RIM_WIDTH 이내 band, 해당 하우징 body 표면")
    rep["rim_band_area_mm2"] = {BODIES[b][0]: float(rim_info[b]["band"].sum() * 0.01) for b in HOUSING_BODIES}
    rep["rim_band_visible_area_mm2"] = {BODIES[b][0]: float(rim_info[b]["band_visible"].sum() * 0.01) for b in HOUSING_BODIES}

    # 7) dev/val 공간 분할 (body 국소 CAD 좌표 10mm 체커보드)
    split = np.full(len(P), -1)
    for b in BODIES:
        m = label == b
        Xb = transform(T_body[b], P[m])
        split[m] = (np.floor(Xb[:, 0] / SPLIT_BLOCK) + np.floor(Xb[:, 2] / SPLIT_BLOCK)).astype(int) % 2
    prod = (label >= 1) & valid
    rep["eval_sets"] = dict(
        product_all=int(prod.sum()), product_dev=int((prod & (split == 0)).sum()), product_val=int((prod & (split == 1)).sum()),
        rim_all=int((prod & rim).sum()), rim_dev=int((prod & rim & (split == 0)).sum()), rim_val=int((prod & rim & (split == 1)).sum()),
        jig=int(((label == 0) & valid).sum()),
        per_body={BODIES[b][0]: dict(all=int(((label == b) & valid).sum()), rim=int(((label == b) & valid & rim).sum()))
                  for b in BODIES})
    np.savez_compressed(OUT / "eval_sets.npz", valid=valid, label=label.astype(np.int8), rim=rim,
                        split=split.astype(np.int8), T_jig=T_jig,
                        **{f"T_body{b}": T_body[b] for b in BODIES},
                        # 수용 자석이 0개인 촬영(v15)도 저장되게 빈 (0,4,4) — 읽는 쪽은 zip/enumerate 라 빈 배열이면 건너뛴다
                        **({"magnet_names": np.array(list(T_mag), dtype=str),
                            "T_mag": np.stack(list(T_mag.values())) if T_mag else np.zeros((0, 4, 4))} if MAGNET_BODIES else {}))
    rep["files"] = dict(eval_sets=str((OUT / "eval_sets.npz").relative_to(RESULTS.parent)))
    rep["bodies"] = {b: dict(name=n, parts=list(ns)) for b, (n, ns) in BODIES.items()}
    save_json(rep, OUT / "f002_report.json")
    np.savez_compressed(OUT / "rim_bands.npz", **{f"{k}_{b}": rim_info[b][k] for b in HOUSING_BODIES
                                                 for k in ("xs", "zs", "band", "band_visible", "foot", "outer")})

    # 시각화
    fig, ax = plt.subplots(1, 2, figsize=(20, 11))
    cmap = plt.get_cmap("tab10")
    for k, nm in ([(MAG_LABEL, "magnet")] if MAGNET_BODIES else []) + [(-1, "unknown"), (0, "jig")] + [(b, BODIES[b][0]) for b in BODIES]:
        m = (label == k) & valid
        s = m.nonzero()[0][::3 if k == 0 else 1]
        ax[0].scatter(X[s, 0], X[s, 2], s=0.05 if k != MAG_LABEL else 0.3,
                      color="0.85" if k == 0 else ("c" if k == MAG_LABEL else ("k" if k < 0 else cmap(k))), label=nm)
    inv = ~valid
    ax[0].scatter(X[inv, 0], X[inv, 2], s=0.5, c="m", label="sensor invalid")
    ax[0].legend(markerscale=40); ax[0].set_aspect("equal"); ax[0].set_title("PCD labels (W frame, jig pose)")
    pm = prod
    ax[1].scatter(X[pm & ~rim, 0], X[pm & ~rim, 2], s=0.05, c=np.where(split[pm & ~rim] == 0, 0.3, 0.7), cmap="coolwarm", vmin=0, vmax=1)
    ax[1].scatter(X[pm & rim, 0], X[pm & rim, 2], s=0.2, c="k")
    ax[1].set_aspect("equal"); ax[1].set_title("product eval set: blue=dev, red=val (10mm checker), black=bonding rim")
    plt.tight_layout(); plt.savefig(OUT / "segmentation.png", dpi=90); plt.close()
    print(json.dumps({k: rep[k] for k in ["sensor_validity", "label_counts", "label_counts_valid", "unknown_height_stats",
                                          "rim_band_area_mm2", "rim_band_visible_area_mm2", "eval_sets"]}, indent=1, ensure_ascii=False))
    print(json.dumps(rep["body_icp"], indent=1, default=float)[:3000])
    print(rep["jig_icp"])


if __name__ == "__main__":
    main()
