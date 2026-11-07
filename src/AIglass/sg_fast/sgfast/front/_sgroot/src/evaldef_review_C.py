"""F007 진단 C — 평가 정의 변경 선택지 정량화 (사용자 결정용. 이 스크립트는 선택하지 않는다).

목적: '측정 무효 영역(Z_invalid)'을 평가에서 빼거나(O1/O2) 보조 지표로 병기(O3)할 때 지표·대응 비율·대응점 수·
      테두리 커버리지가 어떻게 바뀌는지, 그리고 빠지는 점들이 정말 측정 무효인지(O4)를 같은 고정 자세로 정량화한다.
      정합은 다시 하지 않는다(R12/Y3 저장 자세·변형 고정). expt.record 를 호출하지 않는다. 기존 파일은 고치지 않는다.

CAD-free 측정 무효 영역 (C·D 공통 정의, 원본 PCD 만 사용):
  - 원본 PCD(load_pcd) → pixgrid.pixel_grid → 깊이 영상 Z(H,W) (빈 픽셀 NaN)
  - d_miss_px, (r*,c*) = distance_transform_edt(~missing, return_indices=True); (dr,dc) = 최근접 빈 픽셀 − 자기
    |dc|>=|dr| ∧ dc<0 → '-u', |dc|>=|dr| ∧ dc>0 → '+u', 그 외 '±v'
  - Z_shadow = (d_miss_px <= 3) ∨ (side=='-u' ∧ d_miss_px <= 5)
  - 단차 픽셀: 4-이웃 유효 픽셀과 원본 깊이 차 |Δz| >= 1.0 mm (양쪽 모두 표시). Z_sil = EDT(단차 픽셀) <= 2 px
  - Z_invalid = Z_shadow ∪ Z_sil.  (CAD·라벨·자세 미사용. 점 인덱스로 옮길 때만 같은 PCD 인덱스를 쓴다)
선택지: O0 현행 / O1 Z_shadow 제외 / O2 Z_invalid 제외 / O3 O0 공식 + 유효 영역 지표·커버리지 보조 병기 /
        O4 제외 점 오차 분포(부유·스커트 vs 실제 형상) — 같은 촬영 안 국소 일관성 + 다른 촬영(v6 카메라 약 90° 회전, v5 재배치)과
        같은 CAD 위치 비교.

입력 (모두 읽기 전용, 명시 경로):
  v4: data/PCD/zivid_20261027_115940.pcd, guided1.0 필터 좌표(common.load_points), results/f002_v4, results/experiments_v4/{R12,Y3}
  v5: data/PCD/1027_median7_2230.pcd, results/f002_v5, results/experiments_v5/{R12,Y3}
  v6: data/PCD/E1_1028_1626.pcd, results/f002_v6, results/experiments_v6/R12 (Y3 는 있으면) — 읽기만 한다
  CAD 메쉬 캐시: results/f001_v4 (v5·v6 도 common._SHARED 로 v4 공유)
출력: results/f007_diag/eval_definition_review/
  zones_<s>.npz (점 인덱스 bool 마스크 Z_shadow/Z_sil/Z_invalid + d_miss_px/side/d_step_px/row/col),
  perpoint_<s>.npz (평가점별 잔차·CAD 최근접점 q), metrics_<s>.json, summary.json, fig*.png
사용: cd src && SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python evaldef_review_C.py [compute [v4 v5 v6] | report | all]
  (모든 시리즈 입력을 명시 경로로 읽으므로 공용 모듈 import 는 v4 환경 하나로 실행한다. v6 디렉터리에는 쓰지 않는다.)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

assert os.environ.get("SG_SERIES") == "v4" and os.environ.get("SG_PCD_FILTER") == "guided1.0", \
    "SG_SERIES=v4 SG_PCD_FILTER=guided1.0 환경에서 실행 (v5/v6 입력은 명시 경로로 읽음)"

import common  # noqa: E402
from common import load_pcd, load_points, save_json, sha256  # noqa: E402
from pixgrid import pixel_grid  # noqa: E402

ROOT = common.ROOT
RES = ROOT / "results"
OUT = RES / "f007_diag" / "eval_definition_review"
TAU = 0.3
RMSE_T, RATIO_T, NCORR_T = 0.1, 0.9, 500
SHADOW_PX, SHADOW_MU_PX, STEP_DZ_MM, SIL_PX = 3, 5, 1.0, 2
SIDE_NAMES = {1: "-u", 2: "+u", 3: "±v"}
CAD_CACHE = RES / "f001_v4"
SER = {
    "v4": dict(pcd=common._PCD_ORIG, eval_coord="guided1.0", exp=RES / "experiments_v4", f002=RES / "f002_v4"),
    "v5": dict(pcd=common._PCD_MEDIAN7, eval_coord="raw", exp=RES / "experiments_v5", f002=RES / "f002_v5"),
    "v6": dict(pcd=common._PCD_E1, eval_coord="raw", exp=RES / "experiments_v6", f002=RES / "f002_v6"),
}
EXPS = {"R12": "R12_piecewise_tukey_multistart", "Y3": "Y3_perbody_devsel_trunc"}
OPTS = ("O0", "O1", "O2")
# v6 경로 쓰기 방지: 이 스크립트가 쓰는 곳은 OUT 뿐
assert "_v6" not in str(OUT)


def _wpath(p):
    p = Path(p)
    assert str(p.resolve()).startswith(str(OUT.resolve())), f"쓰기 금지 경로: {p}"
    return p


# ============================================================================ 1. 측정 무효 영역 (CAD-free)
def compute_zones(P):
    row, col, ginfo = pixel_grid(P)
    H, W = ginfo["n_rows"], ginfo["n_cols"]
    Z = np.full((H, W), np.nan)
    Z[row, col] = P[:, 2]
    missing = np.isnan(Z)
    d_miss, ind = ndimage.distance_transform_edt(~missing, return_indices=True)
    rr, cc = np.indices((H, W))
    dr, dc = ind[0] - rr, ind[1] - cc
    horiz = np.abs(dc) >= np.abs(dr)
    side = np.where(horiz & (dc < 0), 1, np.where(horiz & (dc > 0), 2, 3)).astype(np.int8)
    shadow = (d_miss <= SHADOW_PX) | ((side == 1) & (d_miss <= SHADOW_MU_PX))
    step = np.zeros((H, W), bool)
    for ax in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[ax], b[ax] = slice(0, -1), slice(1, None)
        za, zb = Z[tuple(a)], Z[tuple(b)]
        s = np.isfinite(za) & np.isfinite(zb) & (np.abs(za - zb) >= STEP_DZ_MM)
        step[tuple(a)] |= s
        step[tuple(b)] |= s
    assert step.any()
    d_step = ndimage.distance_transform_edt(~step)
    sil = d_step <= SIL_PX
    inval = shadow | sil
    # 제외 영역 밖 점이 영역까지 떨어진 픽셀 거리 (O4 대조군용)
    d_to_inval = ndimage.distance_transform_edt(~inval)
    pt = lambda A: A[row, col]
    info = dict(pixel_grid=ginfo, n_missing_pixels=int(missing.sum()), missing_fraction=float(missing.mean()),
                n_step_pixels=int(step.sum()),
                pixel_mm_median=float(np.median(P[:, 2]) * ginfo["pitch_u_rad"]))
    return dict(row=row.astype(np.int32), col=col.astype(np.int32), H=H, W=W, Z_shadow=pt(shadow), Z_sil=pt(sil),
                Z_invalid=pt(inval), d_miss_px=pt(d_miss).astype(np.float32), side=pt(side),
                d_step_px=pt(d_step).astype(np.float32), d_to_invalid_px=pt(d_to_inval).astype(np.float32),
                missing_img=missing, info=info)


# ============================================================================ 2. 잔차 (저장 자세 고정)
def _bodies():
    from segment import BODIES
    return BODIES


def scenes_for(exp_dir):
    from cad_io import load_cached
    from scene import CadScene
    parts = load_cached(CAD_CACHE)
    Tz = np.load(exp_dir / "transforms.npz")
    dvp = exp_dir / "deformed_vertices.npz"
    Dv = np.load(dvp) if dvp.exists() else None
    sc, T = {}, {}
    for b, (_, ns) in _bodies().items():
        bp = [p for p in parts if p["group"] == "product" and p["name"] in ns]
        V = None if Dv is None else [Dv[f"V_body{b}_part{k}"] for k in range(len(bp))]
        sc[b] = CadScene(parts, groups=("product",), names=ns, vertices_override=V)
        T[b] = Tz[f"T_WC_body{b}"]
    return sc, T


def st(p2pl, p2s, m, n_ref=None):
    n_eval = int(m.sum())
    inl = m & (p2s <= TAU)
    n = int(inl.sum())
    a = p2pl[inl]
    o = dict(n_eval=n_eval, n_corr=n, ratio=float(n / n_eval) if n_eval else float("nan"))
    if n:
        o.update(rmse_p2pl=float(np.sqrt(np.mean(a ** 2))), mae_p2pl=float(np.mean(np.abs(a))),
                 p95_abs_p2pl=float(np.percentile(np.abs(a), 95)), mean_signed_p2pl=float(np.mean(a)))
    if n_ref is not None:
        o.update(n_eval_O0=int(n_ref), excluded_fraction=float(1 - n_eval / n_ref) if n_ref else float("nan"),
                 ratio_vs_O0_set=float(n / n_ref) if n_ref else float("nan"))
    o["pass_rmse"] = bool(o.get("rmse_p2pl", np.inf) <= RMSE_T)
    o["pass_ratio"] = bool(o["ratio"] >= RATIO_T)
    o["pass_ncorr"] = bool(n >= NCORR_T)
    return o


def option_metrics(R, Ru, E, zone):
    """R: product(valid) 잔차, Ru: unfiltered 잔차 (evaluate.residuals 형식). zone: 점 인덱스 bool 마스크 사전."""
    names = {b: n for b, (n, _) in _bodies().items()}
    out = {}
    for opt in OPTS:
        o = {}
        for tag, RR in (("", R), ("_unfiltered", Ru)):
            idx = RR["idx"]
            keep = np.ones(len(idx), bool) if opt == "O0" else ~zone["Z_shadow" if opt == "O1" else "Z_invalid"][idx]
            rim, sp = E["rim"][idx], E["split"][idx]
            for rn, rm in (("product", np.ones(len(idx), bool)), ("rim", rim)):
                for sn, sm in (("all", np.ones(len(idx), bool)), ("dev", sp == 0), ("val", sp == 1)):
                    if tag and sn == "dev":
                        continue
                    o[f"{rn}_{sn}{tag}"] = st(RR["p2pl"], RR["p2s"], rm & sm & keep, int((rm & sm).sum()))
            if not tag:
                for b, nm in names.items():
                    bm = RR["body"] == b
                    for sn, sm in (("all", np.ones(len(idx), bool)), ("val", sp == 1)):
                        o[f"body_{nm}_{sn}"] = st(RR["p2pl"], RR["p2s"], bm & sm & keep, int((bm & sm).sum()))
                        if b <= 3:
                            o[f"body_{nm}_rim_{sn}"] = st(RR["p2pl"], RR["p2s"], bm & rim & sm & keep,
                                                          int((bm & rim & sm).sum()))
        keys = ("product_all", "product_val", "rim_all", "rim_val", "product_all_unfiltered", "product_val_unfiltered",
                "rim_all_unfiltered", "rim_val_unfiltered")
        fails = [f"{k}.{c}" for k in keys for c in ("rmse", "ratio", "ncorr") if not o[k][f"pass_{c}"]]
        o["verdict_metric_checks"] = dict(pass_all_metric_checks=not fails, failing=fails,
                                          note="수렴·형상 일관성은 기록(record.json)값 그대로이며 여기서는 지표 조건만 판정")
        out[opt] = o
    return out


# ============================================================================ 3. 테두리 길이 커버리지 (CAD 윤곽 기준)
def rim_contours(f002):
    rb = np.load(f002 / "rim_bands.npz")
    C = {}
    for b in (1, 2, 3):
        outer = rb[f"outer_{b}"]
        edge = outer & ~ndimage.binary_erosion(outer)
        i, j = np.nonzero(edge)
        C[b] = dict(xz=np.c_[rb[f"xs_{b}"][i], rb[f"zs_{b}"][j]], ij=np.c_[i, j], shape=outer.shape,
                    res=float(rb[f"xs_{b}"][1] - rb[f"xs_{b}"][0]))
    return C


def contour_coverage(C, XZ, tol=0.5):
    """각 점을 최근접 윤곽 픽셀에 사영 → 그 픽셀에서 tol(mm) 안의 윤곽 픽셀을 덮인 것으로 본다."""
    xz = C["xz"]
    if len(XZ) == 0:
        cov = np.zeros(len(xz), bool)
    else:
        _, nn = cKDTree(xz).query(XZ)
        hit = xz[np.unique(nn)]
        d, _ = cKDTree(hit).query(xz)
        cov = d <= tol + 1e-9
    # 덮이지 않은 구간(8-연결) 길이: 픽셀 수 × 해상도 (근사)
    img = np.zeros(C["shape"], bool)
    img[C["ij"][~cov, 0], C["ij"][~cov, 1]] = True
    lab, n = ndimage.label(img, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:] * C["res"] if n else np.array([0.0])
    return cov, dict(coverage=float(cov.mean()), contour_px=int(len(xz)), contour_len_mm_approx=float(len(xz) * C["res"]),
                     uncovered_len_mm_approx=float((~cov).sum() * C["res"]), n_gaps_ge5mm=int((sizes >= 5).sum()),
                     max_gap_mm_approx=float(sizes.max()))


def rim_coverage(E, P_raw, idx_rim, masks, C):
    """masks: 이름 → (len(idx_rim),) bool. 라벨링 자세(eval_sets T_body)로 W 사영."""
    from scene import transform
    out, covs = {}, {}
    lab = E["label"][idx_rim]
    for b in (1, 2, 3):
        bm = lab == b
        X = transform(E[f"T_body{b}"], P_raw[idx_rim[bm]])
        XZ = X[:, [0, 2]]
        for nm, m in masks.items():
            cov, s = contour_coverage(C[b], XZ[m[bm]])
            s["n_points"] = int(m[bm].sum())
            out.setdefault(nm, {})[f"body{b}"] = s
            covs[(nm, b)] = cov
    for nm in masks:
        L = sum(out[nm][f"body{b}"]["contour_len_mm_approx"] for b in (1, 2, 3))
        U = sum(out[nm][f"body{b}"]["uncovered_len_mm_approx"] for b in (1, 2, 3))
        out[nm]["housing_total"] = dict(coverage=float(1 - U / L), contour_len_mm_approx=L,
                                        n_points=int(sum(out[nm][f"body{b}"]["n_points"] for b in (1, 2, 3))))
    return out, covs


# ============================================================================ 4. O4: 제외 점 오차 분포
def o4_stats(p2pl, p2s, m, n_eval_total):
    n = int(m.sum())
    if n == 0:
        return dict(n=0)
    a, s = p2pl[m], p2s[m]
    inl = s <= TAU
    o = dict(n=n, frac_of_eval=float(n / n_eval_total), corr_frac=float(inl.mean()),
             up_gt0p3_frac=float(np.mean(a > 0.3)), down_lt_m0p3_frac=float(np.mean(a < -0.3)),
             noncorr_up_share=float(np.mean(a[~inl] > 0)) if (~inl).any() else float("nan"),
             median_p2pl=float(np.median(a)), p10_p2pl=float(np.percentile(a, 10)), p90_p2pl=float(np.percentile(a, 90)),
             abs_le_0p1_frac=float(np.mean(np.abs(a) <= 0.1)))
    if inl.any():
        o.update(corr_mean_signed=float(np.mean(a[inl])), corr_rmse=float(np.sqrt(np.mean(a[inl] ** 2))))
    return o


def zone_categories(zone, idx):
    zs, zi, d, side = zone["Z_shadow"][idx], zone["Z_invalid"][idx], zone["d_miss_px"][idx], zone["side"][idx]
    core = d <= SHADOW_PX
    cats = {"kept(Z_invalid 밖)": ~zi, "Z_invalid 전체": zi, "Z_shadow 전체": zs,
            "shadow_core(d<=3)": core, "shadow_-u_ext(3<d<=5)": zs & ~core, "Z_sil_only": zi & ~zs}
    for k, nm in SIDE_NAMES.items():
        cats[f"shadow_core side {nm}"] = core & (side == k)
    cats["kept 근접대조(영역까지 1-4 px)"] = ~zi & (zone["d_to_invalid_px"][idx] <= 4)
    return cats


def local_consistency(q, p2pl, p2s, body, sel, ref, r=1.0, min_nb=5):
    """sel 점의 p2pl − (같은 body, CAD 위치 q 반경 r mm 안 ref 점 p2pl 중앙값). ref 에 자기 자신이 있으면 제외."""
    out = np.full(sel.sum(), np.nan)
    si = np.nonzero(sel)[0]
    for b in np.unique(body[si]):
        rb = np.nonzero(ref & (body == b))[0]
        sb = si[body[si] == b]
        if len(rb) < min_nb:
            continue
        tree = cKDTree(q[rb])
        nbs = tree.query_ball_point(q[sb], r)
        pos = np.searchsorted(si, sb)
        for k, (i, nb) in enumerate(zip(sb, nbs)):
            nb = [j for j in nb if rb[j] != i]
            if len(nb) >= min_nb:
                out[pos[k]] = p2pl[i] - np.median(p2pl[rb[nb]])
    return out


def o4_local(q, p2pl, p2s, body, cats, r=1.0):
    ref = cats["kept(Z_invalid 밖)"]
    o = {}
    for nm in ("Z_invalid 전체", "shadow_core(d<=3)", "shadow_-u_ext(3<d<=5)", "Z_sil_only", "kept 근접대조(영역까지 1-4 px)"):
        dlt = local_consistency(q, p2pl, p2s, body, cats[nm], ref, r=r)
        ok = np.isfinite(dlt)
        if ok.sum() == 0:
            o[nm] = dict(n_with_neighbors=0)
            continue
        dd = dlt[ok]
        o[nm] = dict(radius_mm=r, n=int(cats[nm].sum()), n_with_neighbors=int(ok.sum()), median_delta=float(np.median(dd)),
                     delta_gt_0p3_frac=float(np.mean(dd > 0.3)), delta_lt_m0p3_frac=float(np.mean(dd < -0.3)),
                     abs_delta_le_0p1_frac=float(np.mean(np.abs(dd) <= 0.1)))
    return o


def o4_profile(p2pl, p2s, zone, idx, maxd=10):
    d, side = zone["d_miss_px"][idx], zone["side"][idx]
    prof = {}
    for k, nm in SIDE_NAMES.items():
        rows = []
        for px in range(1, maxd + 1):
            m = (side == k) & (np.rint(d) == px)
            n = int(m.sum())
            rows.append(dict(d_px=px, n=n, up_gt0p3_frac=float(np.mean(p2pl[m] > 0.3)) if n else None,
                             corr_frac=float(np.mean(p2s[m] <= TAU)) if n else None,
                             median_p2pl=float(np.median(p2pl[m])) if n else None))
        prof[nm] = rows
    m = d > 15
    prof["interior(d>15)"] = dict(n=int(m.sum()), up_gt0p3_frac=float(np.mean(p2pl[m] > 0.3)) if m.any() else None,
                                  corr_frac=float(np.mean(p2s[m] <= TAU)) if m.any() else None)
    return prof


# ============================================================================ compute (시리즈별)
def compute(s):
    from evaluate import residuals
    import evaluate
    t0 = time.time()
    cfg = SER[s]
    (pcd_path, pcd_sha) = cfg["pcd"]
    assert sha256(pcd_path) == pcd_sha, f"{s} PCD 해시 불일치"
    assert evaluate.TAU == TAU
    if s in ("v5", "v6"):
        assert common._SHARED[s]["f001"] == "v4"
    P_raw = load_pcd(pcd_path)
    P_eval = load_points() if s == "v4" else P_raw  # v4: guided1.0 (SG_PCD_FILTER, 원본 해시 검사 포함)
    assert len(P_eval) == len(P_raw)
    E = {k: v for k, v in np.load(cfg["f002"] / "eval_sets.npz").items()}
    assert len(E["label"]) == len(P_raw)

    z = compute_zones(P_raw)
    zone = {k: z[k] for k in ("Z_shadow", "Z_sil", "Z_invalid")}
    np.savez_compressed(_wpath(OUT / f"zones_{s}.npz"), Z_shadow=z["Z_shadow"], Z_sil=z["Z_sil"], Z_invalid=z["Z_invalid"],
                        d_miss_px=z["d_miss_px"], side=z["side"], d_step_px=z["d_step_px"],
                        d_to_invalid_px=z["d_to_invalid_px"], row=z["row"], col=z["col"], H=z["H"], W=z["W"],
                        missing_img=z["missing_img"],
                        definition=json.dumps(dict(shadow_px=SHADOW_PX, shadow_mu_px=SHADOW_MU_PX, step_dz_mm=STEP_DZ_MM,
                                                   sil_px=SIL_PX, side_code=SIDE_NAMES, pcd=str(pcd_path.relative_to(ROOT)),
                                                   pcd_sha256=pcd_sha), ensure_ascii=False))
    zone.update(d_miss_px=z["d_miss_px"], side=z["side"], d_to_invalid_px=z["d_to_invalid_px"])
    pmm = z["info"]["pixel_mm_median"]
    rep = dict(series=s, pcd=str(pcd_path.relative_to(ROOT)), pcd_sha256=pcd_sha, eval_coord=cfg["eval_coord"],
               zone_info=z["info"], zone_width_mm=dict(shadow=SHADOW_PX * pmm, shadow_mu=SHADOW_MU_PX * pmm, sil=SIL_PX * pmm))
    prod = (E["label"] >= 1) & E["valid"]
    rim = prod & E["rim"]
    rep["zone_fraction"] = {
        reg: {zn: float(zone[zn][m].mean()) for zn in ("Z_shadow", "Z_sil", "Z_invalid")} | {"n": int(m.sum())}
        for reg, m in (("product", prod), ("rim", rim), ("product_unfiltered", E["label"] >= 1),
                       ("rim_unfiltered", (E["label"] >= 1) & E["rim"]), ("jig", (E["label"] == 0) & E["valid"]))}
    # 테두리 점의 경계 근접: 빈 픽셀 또는 단차 픽셀까지 거리 (mm 환산) — '테두리 99 % 가 경계 2 mm 안' 확인용
    dmin_mm = np.minimum(z["d_miss_px"], z["d_step_px"]) * pmm
    rep["rim_boundary_proximity"] = dict(
        frac_rim_within_2mm_of_missing_or_step=float(np.mean(dmin_mm[rim] <= 2.0)),
        frac_rim_within_2mm_of_missing=float(np.mean(z["d_miss_px"][rim] * pmm <= 2.0)),
        frac_product_within_2mm_of_missing_or_step=float(np.mean(dmin_mm[prod] <= 2.0)),
        note="빈 픽셀·깊이 단차(|Δz|>=1mm) 픽셀까지의 픽셀 거리 × 중앙 픽셀 크기. 라벨 경계는 포함하지 않음")

    C = rim_contours(cfg["f002"])
    rep["experiments"] = {}
    perpoint = {}
    for ek, en in EXPS.items():
        d = cfg["exp"] / en
        need = ["record.json", "transforms.npz", "residuals.npz"] + (["deformed_vertices.npz"] if ek == "Y3" else [])
        if not all((d / f).exists() for f in need):  # 다른 세션이 아직 쓰는 중이면(Y3: deformed 가 마지막) 건너뜀
            rep["experiments"][ek] = dict(available=False)
            continue
        rec = json.loads((d / "record.json").read_text())
        stored = np.load(d / "residuals.npz")
        sc, T = scenes_for(d)
        coords = {"eval": P_eval} | ({"raw": P_raw} if s == "v4" else {})
        er = dict(available=True, exp_dir=str(d.relative_to(ROOT)), converged=rec["converged"],
                  shape_consistency=rec["shape_consistency"], pass_all_recorded=rec["pass_all"], coords={})
        for cn, PP in coords.items():
            R = residuals(PP, E, T, sc, "product")
            Ru = residuals(PP, E, T, sc, "unfiltered")
            chk = {}
            if cn == "eval":
                assert np.array_equal(R["idx"], stored["idx"])
                chk["max_abs_diff_p2pl_vs_stored"] = float(np.max(np.abs(R["p2pl"].astype(np.float32) - stored["p2pl"])))
                chk["max_abs_diff_p2s_vs_stored"] = float(np.max(np.abs(R["p2s"].astype(np.float32) - stored["p2s"])))
                refm = rec["metrics"]
            else:
                refm = rec.get("metrics_rawpcd") or {}
            om = option_metrics(R, Ru, E, zone)
            for k in ("product_all", "product_val", "rim_all", "rim_val", "product_val_unfiltered", "rim_val_unfiltered"):
                if k in refm:
                    chk[f"d_rmse_{k}_vs_record"] = float(om["O0"][k]["rmse_p2pl"] - refm[k]["rmse_p2pl"])
                    chk[f"d_ncorr_{k}_vs_record"] = int(om["O0"][k]["n_corr"] - refm[k]["n_corr"])
            # 테두리 길이 커버리지
            idx = R["idx"]
            rm = E["rim"][idx]
            ir = idx[rm]
            corr = (R["p2s"] <= TAU)[rm]
            zs, zi = zone["Z_shadow"][ir], zone["Z_invalid"][ir]
            masks = {"O0_eval": np.ones(len(ir), bool), "O1_eval": ~zs, "O2_eval": ~zi,
                     "O0_corr": corr, "O1_corr": corr & ~zs, "O2_corr": corr & ~zi}
            cov, covmask = rim_coverage(E, P_raw, ir, masks, C)
            # O4
            cats = zone_categories(zone, idx)
            o4 = {nm: o4_stats(R["p2pl"], R["p2s"], m, len(idx)) for nm, m in cats.items()}
            o4rim = {nm: o4_stats(R["p2pl"], R["p2s"], m & rm, int(rm.sum())) for nm, m in cats.items()}
            o4b = {}
            for b, (bn, _) in _bodies().items():
                bm = R["body"] == b
                o4b[bn] = {nm: o4_stats(R["p2pl"], R["p2s"], cats[nm] & bm, int(bm.sum()))
                           for nm in ("kept(Z_invalid 밖)", "Z_invalid 전체", "shadow_core(d<=3)", "Z_sil_only")}
            o4loc = o4_local(R["q"], R["p2pl"], R["p2s"], R["body"], cats, r=max(1.0, 2.0 * pmm))  # v5(0.73 mm/px): 1.46 mm
            er["coords"][cn] = dict(check=chk, options=om, rim_coverage=cov, O4=dict(categories=o4, categories_rim=o4rim,
                                    by_body=o4b, local_consistency_r1mm=o4loc,
                                    profile_vs_d_miss=o4_profile(R["p2pl"], R["p2s"], zone, idx)))
            pre = f"{ek}_{cn}_"
            perpoint.update({pre + "idx": idx.astype(np.int32), pre + "p2pl": R["p2pl"].astype(np.float32),
                             pre + "p2s": R["p2s"].astype(np.float32), pre + "q": R["q"].astype(np.float32),
                             pre + "body": R["body"].astype(np.int8)})
            if cn == "eval":
                for b in (1, 2, 3):
                    for nm in ("O0_eval", "O2_eval", "O0_corr", "O2_corr"):
                        perpoint[f"{ek}_cov_{nm}_b{b}"] = covmask[(nm, b)]
            print(f"[{s} {ek} {cn}] chk={ {k: round(v, 7) if isinstance(v, float) else v for k, v in chk.items()} }", flush=True)
            for opt in OPTS:
                o = om[opt]
                print(f"   {opt}: prod val {o['product_val'].get('rmse_p2pl', np.nan):.4f}/{o['product_val']['ratio']:.3f}"
                      f" n={o['product_val']['n_corr']} excl={o['product_val']['excluded_fraction']:.3f} | rim val "
                      f"{o['rim_val'].get('rmse_p2pl', np.nan):.4f}/{o['rim_val']['ratio']:.3f} n={o['rim_val']['n_corr']}"
                      f" excl={o['rim_val']['excluded_fraction']:.3f} | rimcov {cov[opt + '_eval']['housing_total']['coverage']:.3f}",
                      flush=True)
        rep["experiments"][ek] = er
    for b in (1, 2, 3):
        perpoint[f"contour_xz_b{b}"] = C[b]["xz"].astype(np.float32)
    perpoint["split_all"] = E["split"]
    perpoint["rim_all"] = E["rim"]
    np.savez_compressed(_wpath(OUT / f"perpoint_{s}.npz"), **perpoint)
    rep["runtime_s"] = time.time() - t0
    save_json(rep, _wpath(OUT / f"metrics_{s}.json"))
    print(f"[{s}] done {rep['runtime_s']:.1f}s", flush=True)


# ============================================================================ report: 시리즈 간 O4 비교 + summary + 그림
_HP_CACHE = {}


def cross_capture(A, B, zA, zB, ek="R12", r=0.25, hp_r=3.0, tagA="", tagB=""):
    """A 의 각 범주 점 ↔ B 의 같은 CAD 위치(같은 body, |q_A−q_B|<=r) 점. B 는 Z_invalid 밖(측정 유효)만 사용.
    hp: 각 촬영에서 Z_invalid 밖 점의 반경 hp_r mm 국소 중앙값을 뺀 고주파 성분 (재배치에 따른 저주파 변형 차이 제거)."""
    def load(D, z):
        pre = f"{ek}_eval_"
        idx = D[pre + "idx"]
        return dict(idx=idx, p2pl=D[pre + "p2pl"].astype(float), p2s=D[pre + "p2s"].astype(float),
                    q=D[pre + "q"].astype(float), body=D[pre + "body"], inv=z["Z_invalid"][idx], sh=z["Z_shadow"][idx],
                    core=z["d_miss_px"][idx] <= SHADOW_PX, side=z["side"][idx], rim=D["rim_all"][idx])

    a, b = load(A, zA), load(B, zB)

    def highpass(x, tag):
        """메모리 제한: Z_invalid 밖 기준점을 면적 밀도 약 3 점/mm² 로 무작위 부표본(재현 seed) 후
        최근접 128 개(반경 hp_r 상한) 중앙값. 10 개 미만이면 NaN."""
        if tag in _HP_CACHE:
            return _HP_CACHE[tag]
        rng = np.random.default_rng(0)
        hp = np.full(len(x["p2pl"]), np.nan)
        for bb in np.unique(x["body"]):
            ref = np.nonzero(~x["inv"] & (x["body"] == bb))[0]
            al = np.nonzero(x["body"] == bb)[0]
            if len(ref) < 10:
                continue
            # 밀도 추정: 기준점 10 번째 이웃 거리 중앙값 → 점/mm²
            d10, _ = cKDTree(x["q"][ref]).query(x["q"][ref[:: max(1, len(ref) // 2000)]], k=11)
            dens = 10 / (np.pi * np.median(d10[:, -1]) ** 2)
            f = min(1.0, 3.0 / dens)
            sub = ref[rng.random(len(ref)) < f]
            dd, nn = cKDTree(x["q"][sub]).query(x["q"][al], k=min(128, len(sub)), distance_upper_bound=hp_r)
            ok = np.isfinite(dd)
            vals = np.where(ok, x["p2pl"][sub][np.minimum(nn, len(sub) - 1)], np.nan)
            med = np.nanmedian(np.where(ok.sum(1, keepdims=True) >= 10, vals, np.nan), axis=1)
            hp[al] = x["p2pl"][al] - med
        _HP_CACHE[tag] = hp
        return hp

    a["hp"], b["hp"] = highpass(a, tagA), highpass(b, tagB)
    match = np.full(len(a["idx"]), -1)
    for bb in np.unique(a["body"]):
        ib = np.nonzero((b["body"] == bb) & ~b["inv"])[0]
        ia = np.nonzero(a["body"] == bb)[0]
        if len(ib) == 0:
            continue
        dd, nn = cKDTree(b["q"][ib]).query(a["q"][ia])
        ok = dd <= r
        match[ia[ok]] = ib[nn[ok]]
    cats = {"A kept (대조)": ~a["inv"], "A Z_invalid": a["inv"], "A shadow_core": a["core"],
            "A shadow_core -u": a["core"] & (a["side"] == 1), "A shadow -u ext": a["sh"] & ~a["core"],
            "A Z_sil_only": a["inv"] & ~a["sh"], "A Z_invalid ∩ rim": a["inv"] & a["rim"], "A kept ∩ rim (대조)": ~a["inv"] & a["rim"]}
    out = {}
    for nm, m in cats.items():
        mm = m & (match >= 0)
        j = match[mm]
        pa, pb = a["p2pl"][mm], b["p2pl"][j]
        ha, hb = a["hp"][mm], b["hp"][j]
        o = dict(n_A=int(m.sum()), n_matched_to_B_valid=int(mm.sum()), match_frac=float(mm.sum() / max(m.sum(), 1)))
        if mm.sum() >= 20:
            ca, cb = np.clip(pa, -1, 1), np.clip(pb, -1, 1)
            hok = np.isfinite(ha) & np.isfinite(hb)
            upA = pa > 0.3
            o.update(A_up_gt0p3_frac=float(upA.mean()), B_up_gt0p3_frac=float(np.mean(pb > 0.3)),
                     B_abs_le0p3_given_A_up=float(np.mean(np.abs(pb[upA]) <= 0.3)) if upA.any() else None,
                     B_up_given_A_up=float(np.mean(pb[upA] > 0.3)) if upA.any() else None,
                     median_A=float(np.median(pa)), median_B=float(np.median(pb)), median_A_minus_B=float(np.median(pa - pb)),
                     # 두 촬영 모두 같은 부호로 0.3 mm 넘게 벗어난 쌍 = 촬영과 무관하게 재현되는 큰 편차(실제 형상 후보)
                     both_up_gt0p3_frac=float(np.mean((pa > 0.3) & (pb > 0.3))),
                     both_down_lt_m0p3_frac=float(np.mean((pa < -0.3) & (pb < -0.3))),
                     A_down_lt_m0p3_frac=float(np.mean(pa < -0.3)),
                     pearson_clip1=float(np.corrcoef(ca, cb)[0, 1]),
                     hp_n=int(hok.sum()), hp_pearson_clip1=float(np.corrcoef(np.clip(ha[hok], -1, 1), np.clip(hb[hok], -1, 1))[0, 1])
                     if hok.sum() > 20 else None,
                     hp_median_A=float(np.median(ha[hok])) if hok.any() else None,
                     hp_median_B=float(np.median(hb[hok])) if hok.any() else None,
                     hp_abs_diff_le0p1_frac=float(np.mean(np.abs(ha[hok] - hb[hok]) <= 0.1)) if hok.any() else None)
        out[nm] = o
    return out, dict(a=a, b=b, match=match)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    M = {s: json.loads((OUT / f"metrics_{s}.json").read_text()) for s in SER if (OUT / f"metrics_{s}.json").exists()}
    Z = {s: np.load(OUT / f"zones_{s}.npz") for s in M}
    D = {s: np.load(OUT / f"perpoint_{s}.npz") for s in M}

    # ---- 시리즈 간 같은 CAD 위치 비교 (R12; v6 카메라 약 90° 회전, v5 재배치·4x4 서브샘플)
    cross, cross_raw = {}, {}
    pairs = [("v4", "v6", 0.25), ("v6", "v4", 0.25), ("v4", "v5", 0.5), ("v5", "v4", 0.5), ("v6", "v5", 0.5)]
    for A, B, r in pairs:
        if A in M and B in M:
            cross[f"{A}->{B}"], cross_raw[f"{A}->{B}"] = cross_capture(D[A], D[B], Z[A], Z[B], r=r, tagA=A, tagB=B)
            print(f"cross {A}->{B} done", flush=True)
            cross[f"{A}->{B}"]["match_radius_mm"] = r

    summ = dict(
        title="F007 진단 C — 평가 정의 변경 선택지 정량화 (사용자 결정 사항; 선택하지 않음)",
        zone_definition=dict(text="CAD-free: 원본 PCD → pixel_grid → Z_shadow=(d_miss<=3px) ∨ (side −u ∧ d_miss<=5px); "
                                  "Z_sil=EDT(|Δz|>=1mm 4-이웃 단차 픽셀)<=2px; Z_invalid=Z_shadow∪Z_sil",
                             shadow_px=SHADOW_PX, shadow_mu_px=SHADOW_MU_PX, step_dz_mm=STEP_DZ_MM, sil_px=SIL_PX),
        series={}, cross_capture_R12=cross,
        options=dict(O0="현행: 고정 평가 집합 전체", O1="Z_shadow 제외", O2="Z_invalid(=Z_shadow∪Z_sil) 제외",
                     O3="공식=O0 유지 + 보조: O2 지표와 유효 영역 비율(점·테두리 길이 커버리지) 병기",
                     O4="(참고) 제외 영역 점 오차 분포: 부유·스커트 vs 실제 형상"))
    for s, m in M.items():
        ss = dict(pcd=m["pcd"], eval_coord=m["eval_coord"], zone_width_mm=m["zone_width_mm"], zone_fraction=m["zone_fraction"],
                  rim_boundary_proximity=m["rim_boundary_proximity"], pixel_grid=m["zone_info"]["pixel_grid"],
                  missing_fraction=m["zone_info"]["missing_fraction"], experiments={})
        for ek, er in m["experiments"].items():
            if not er.get("available"):
                ss["experiments"][ek] = dict(available=False)
                continue
            ee = dict(converged=er["converged"], shape_consistency=er["shape_consistency"], coords={})
            for cn, c in er["coords"].items():
                keys = ["product_all", "product_dev", "product_val", "rim_all", "rim_dev", "rim_val", "product_all_unfiltered",
                        "product_val_unfiltered", "rim_all_unfiltered", "rim_val_unfiltered"]
                opts = {o: {k: c["options"][o][k] for k in keys} | {"verdict_metric_checks": c["options"][o]["verdict_metric_checks"]}
                        for o in OPTS}
                bodies = {o: {k: v for k, v in c["options"][o].items() if k.startswith("body_")} for o in OPTS}
                o3 = dict(official_O0={k: c["options"]["O0"][k] for k in ("product_all", "product_val", "rim_all", "rim_val")},
                          aux_valid_region_O2={k: c["options"]["O2"][k] for k in ("product_all", "product_val", "rim_all", "rim_val")},
                          coverage=dict(product_point_fraction_valid=1 - c["options"]["O2"]["product_all"]["excluded_fraction"],
                                        rim_point_fraction_valid=1 - c["options"]["O2"]["rim_all"]["excluded_fraction"],
                                        rim_length_coverage_O0=c["rim_coverage"]["O0_eval"]["housing_total"]["coverage"],
                                        rim_length_coverage_valid=c["rim_coverage"]["O2_eval"]["housing_total"]["coverage"],
                                        rim_length_coverage_corr_O0=c["rim_coverage"]["O0_corr"]["housing_total"]["coverage"],
                                        rim_length_coverage_corr_valid=c["rim_coverage"]["O2_corr"]["housing_total"]["coverage"]))
                ee["coords"][cn] = dict(check=c["check"], options=opts, options_by_body=bodies, O3=o3,
                                        rim_length_coverage=c["rim_coverage"], O4=c["O4"])
            ss["experiments"][ek] = ee
        summ["series"][s] = ss
    save_json(summ, _wpath(OUT / "summary.json"))
    figures(M, Z, D, cross, cross_raw, plt)
    print("summary.json + figures written")


# ============================================================================ 그림
COL = dict(c1="#2a78d6", c2="#eb6834", c3="#1baf7a", ink="#0b0b0b", ink2="#52514e", grid="#e4e3df", surf="#fcfcfb",
           kept="#b9b8b2", other="#ebeae6", miss="#ffffff")


def _style(ax):
    ax.set_facecolor(COL["surf"])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(COL["ink2"])
    ax.tick_params(colors=COL["ink2"], labelsize=8)
    ax.grid(True, color=COL["grid"], lw=0.6)
    ax.set_axisbelow(True)


def figures(M, Z, D, cross, cross_raw, plt):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    # fig1: 픽셀 격자 zone 지도
    ser = [s for s in ("v4", "v5", "v6") if s in M]
    fig, axs = plt.subplots(1, len(ser), figsize=(6.2 * len(ser), 6.4), facecolor=COL["surf"])
    cmap = ListedColormap([COL["miss"], COL["other"], COL["kept"], COL["c2"], COL["c1"], COL["c3"]])
    for ax, s in zip(np.atleast_1d(axs), ser):
        z, d = Z[s], D[s]
        H, W = int(z["H"]), int(z["W"])
        img = np.zeros((H, W), int)
        img[~z["missing_img"]] = 1
        idx = d["R12_eval_idx"]
        r, c = z["row"][idx], z["col"][idx]
        cat = np.full(len(idx), 2)
        core = z["d_miss_px"][idx] <= SHADOW_PX
        cat[z["Z_shadow"][idx] & ~core] = 4
        cat[core] = 3
        cat[z["Z_sil"][idx] & ~z["Z_shadow"][idx]] = 5
        img[r, c] = cat
        ax.imshow(img, cmap=cmap, vmin=-0.5, vmax=5.5, interpolation="nearest")
        pm = M[s]["zone_info"]["pixel_mm_median"]
        zf = M[s]["zone_fraction"]
        ax.set_title(f"{s}  ({H}×{W} px, 1 px≈{pm:.3f} mm)\n제품 평가점 중 Z_shadow {zf['product']['Z_shadow']:.1%}, "
                     f"Z_invalid {zf['product']['Z_invalid']:.1%} / 테두리 Z_invalid {zf['rim']['Z_invalid']:.1%}",
                     fontsize=9, color=COL["ink"])
        ax.set_xticks([]); ax.set_yticks([])
    leg = [Patch(color=COL["kept"], label="제품 평가점: Z_invalid 밖(유지)"),
           Patch(color=COL["c2"], label="Z_shadow 핵심 (빈 픽셀 ≤3 px)"),
           Patch(color=COL["c1"], label="Z_shadow −u 확장 (3<d≤5 px)"),
           Patch(color=COL["c3"], label="Z_sil만 (단차 ≤2 px)"),
           Patch(color=COL["other"], label="기타 측정 픽셀(지그 등)"), Patch(facecolor="white", edgecolor="#999", label="빈 픽셀")]
    fig.legend(handles=leg, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle("CAD-free 측정 무효 영역 (카메라 픽셀 격자; 가로 = u(열), 세로 = v(행))", fontsize=11)
    plt.tight_layout(rect=(0, 0.05, 1, 0.95))
    plt.savefig(_wpath(OUT / "fig1_zone_maps.png"), dpi=110, facecolor=COL["surf"]); plt.close()

    # fig2: 선택지별 RMSE / 비율 (dot plot, 두 개의 독립 차트)
    rows = []
    for s in ser:
        for ek in ("R12", "Y3"):
            er = M[s]["experiments"].get(ek, {})
            if not er.get("available"):
                continue
            for cn in er["coords"]:
                rows.append((f"{s} {ek}" + (" (원본 좌표)" if cn == "raw" else ""), er["coords"][cn]["options"]))
    oc = {"O0": COL["c1"], "O1": COL["c2"], "O2": COL["c3"]}
    fig, axs = plt.subplots(2, 2, figsize=(13, 0.48 * len(rows) * 2 + 2.2), facecolor=COL["surf"])
    for j, reg in enumerate(("product_val", "rim_val")):
        for i, (met, tgt, lab) in enumerate((("rmse_p2pl", RMSE_T, "RMSE p2pl (mm)"), ("ratio", RATIO_T, "대응 비율"))):
            ax = axs[i, j]
            _style(ax)
            for k, (nm, opts) in enumerate(rows):
                y = len(rows) - 1 - k
                vals = [opts[o][reg].get(met, np.nan) for o in OPTS]
                ax.plot([min(vals), max(vals)], [y, y], color=COL["grid"], lw=2, zorder=1)
                for o, v, dy in zip(OPTS, vals, (0.18, 0.0, -0.18)):  # 겹침 방지용 세로 오프셋
                    ax.scatter(v, y + dy, s=46, color=oc[o], edgecolor=COL["surf"], linewidth=1.5, zorder=3)
            ax.axvline(tgt, color=COL["ink2"], lw=1, ls="--")
            ax.text(tgt, len(rows) - 0.4, f" 목표 {tgt:g}", fontsize=7.5, color=COL["ink2"], va="bottom")
            ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
            ax.set_xlabel(lab, fontsize=8.5, color=COL["ink2"])
            ax.set_title(f"{'제품' if reg.startswith('product') else '테두리'} val — {lab}", fontsize=10, loc="left")
            ax.set_ylim(-0.6, len(rows) - 0.1)
    fig.legend(handles=[Patch(color=oc[o], label=f"{o}: " + {"O0": "현행", "O1": "Z_shadow 제외",
                                                            "O2": "Z_invalid 제외"}[o]) for o in OPTS],
               loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("평가 정의 선택지별 val 지표 (같은 고정 자세·변형; 재정합 없음)", fontsize=11)
    plt.tight_layout(rect=(0, 0.04, 0.95, 0.96))
    plt.savefig(_wpath(OUT / "fig2_options_val.png"), dpi=110, facecolor=COL["surf"]); plt.close()

    # fig3: O4 빈 픽셀 거리 프로파일 (부유 비율, 대응 비율) — side 별
    sc = {"-u": COL["c1"], "+u": COL["c2"], "±v": COL["c3"]}
    fig, axs = plt.subplots(2, len(ser), figsize=(5.2 * len(ser), 7.2), facecolor=COL["surf"], squeeze=False)
    for j, s in enumerate(ser):
        prof = M[s]["experiments"]["R12"]["coords"]["eval"]["O4"]["profile_vs_d_miss"]
        for i, (met, lab) in enumerate((("up_gt0p3_frac", "위로 뜬 비율 (p2pl > +0.3 mm)"), ("corr_frac", "대응 비율 (p2s ≤ 0.3)"))):
            ax = axs[i, j]
            _style(ax)
            for nm in SIDE_NAMES.values():
                pts = [(r["d_px"], r[met]) for r in prof[nm] if r["n"] >= 30]
                if pts:
                    x, y = zip(*pts)
                    ax.plot(x, y, color=sc[nm], lw=2, marker="o", ms=4, label=f"빈 쪽 {nm}")
            iv = prof["interior(d>15)"][met]
            ax.axhline(iv, color=COL["ink2"], lw=1, ls=":")
            ax.text(10, iv, " 내부(d>15)", fontsize=7, color=COL["ink2"], va="bottom", ha="right")
            ax.axvspan(0.5, SHADOW_PX + 0.5, color=COL["grid"], alpha=0.5, lw=0)
            ax.set_xlabel("빈 픽셀까지 거리 (px)", fontsize=8.5, color=COL["ink2"])
            ax.set_title(f"{s} R12 — {lab}", fontsize=9.5, loc="left")
            if i == 0 and j == 0:
                ax.legend(fontsize=8, frameon=False)
    fig.suptitle("O4: 빈 픽셀 거리별 오차 특성 (회색 띠 = Z_shadow 핵심 3 px; −u 는 5 px 까지 제외)", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(_wpath(OUT / "fig3_o4_profile.png"), dpi=110, facecolor=COL["surf"]); plt.close()

    # fig4: 테두리 길이 커버리지 (CAD 윤곽, R12 평가점 기준)
    fig, axs = plt.subplots(1, len(ser), figsize=(6.0 * len(ser), 7.6), facecolor=COL["surf"], squeeze=False)
    for ax, s in zip(axs[0], ser):
        d = D[s]
        _style(ax); ax.grid(False)
        tot = M[s]["experiments"]["R12"]["coords"]["eval"]["rim_coverage"]
        for b in (1, 2, 3):
            xz = d[f"contour_xz_b{b}"]
            c0, c2 = d[f"R12_cov_O0_eval_b{b}"], d[f"R12_cov_O2_eval_b{b}"]
            ax.scatter(xz[~c0, 0], xz[~c0, 1], s=1.5, color=COL["kept"], lw=0)
            ax.scatter(xz[c2, 0], xz[c2, 1], s=1.0, color=COL["c1"], lw=0)
            ax.scatter(xz[c0 & ~c2, 0], xz[c0 & ~c2, 1], s=3.0, color=COL["c2"], lw=0)
        ax.set_aspect("equal")
        cb = " / ".join(f"{nm} {tot['O0_eval'][f'body{b}']['coverage']:.0%}→{tot['O2_eval'][f'body{b}']['coverage']:.0%}"
                        for b, nm in ((1, "COVER_REAR"), (2, "TEMPLE_L"), (3, "TEMPLE_R")))
        ax.set_title(f"{s}: 평가점 기준 O0 {tot['O0_eval']['housing_total']['coverage']:.1%} → "
                     f"O1 {tot['O1_eval']['housing_total']['coverage']:.1%} → O2 {tot['O2_eval']['housing_total']['coverage']:.1%}\n"
                     f"대응점 기준 O0 {tot['O0_corr']['housing_total']['coverage']:.1%} → O2 {tot['O2_corr']['housing_total']['coverage']:.1%}\n"
                     f"{cb}", fontsize=8.5, loc="left")
        ax.set_xlabel("X_W (mm)", fontsize=8); ax.set_ylabel("Z_W (mm)", fontsize=8)
    fig.legend(handles=[Patch(color=COL["c1"], label="O2 에서도 덮임"), Patch(color=COL["c2"], label="O2 에서 잃음 (O0 에서만 덮임)"),
                        Patch(color=COL["kept"], label="O0 에서도 평가점 없음")], loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("본딩 테두리: CAD 외곽 윤곽 중 평가점(±0.5 mm)으로 덮인 길이 비율", fontsize=11)
    plt.tight_layout(rect=(0, 0.06, 1, 0.97))
    plt.savefig(_wpath(OUT / "fig4_rim_coverage.png"), dpi=110, facecolor=COL["surf"]); plt.close()

    # fig5: 다른 촬영과 같은 CAD 위치 비교 (hexbin)
    keys = [k for k in ("v4->v6", "v6->v4", "v4->v5") if k in cross_raw]
    if keys:
        fig, axs = plt.subplots(len(keys), 2, figsize=(10, 4.6 * len(keys)), facecolor=COL["surf"], squeeze=False)
        for i, k in enumerate(keys):
            A, B = k.split("->")
            cr = cross_raw[k]
            a, b, match = cr["a"], cr["b"], cr["match"]
            for j, (nm, m) in enumerate((("A Z_invalid", a["inv"]), ("A kept (대조)", ~a["inv"]))):
                ax = axs[i, j]
                _style(ax)
                mm = m & (match >= 0)
                x, y = np.clip(a["p2pl"][mm], -1.5, 1.5), np.clip(b["p2pl"][match[mm]], -1.5, 1.5)
                hb = ax.hexbin(x, y, gridsize=60, bins="log", cmap="Blues", extent=(-1.5, 1.5, -1.5, 1.5), mincnt=1)
                ax.plot([-1.5, 1.5], [-1.5, 1.5], color=COL["ink2"], lw=0.8, ls="--")
                for v in (-0.3, 0.3):
                    ax.axvline(v, color=COL["grid"], lw=0.8); ax.axhline(v, color=COL["grid"], lw=0.8)
                st_ = cross[k][nm]
                ax.set_title(f"{A} {nm.replace('A ', '')} → {B} 측정 유효점 (같은 CAD 위치)\n"
                             f"n={st_['n_matched_to_B_valid']:,}, {A} 부유 {st_.get('A_up_gt0p3_frac', np.nan):.1%}, "
                             f"그중 {B} |p2pl|≤0.3: {st_.get('B_abs_le0p3_given_A_up') or np.nan:.1%}", fontsize=9, loc="left")
                ax.set_xlabel(f"{A} p2pl (mm, ±1.5 절단)", fontsize=8); ax.set_ylabel(f"{B} p2pl (mm)", fontsize=8)
                plt.colorbar(hb, ax=ax, fraction=0.04, label="점 수 (log)")
        fig.suptitle("O4: 제외 영역 점이 다른 촬영에서도 같은 편차를 보이는가 (R12, CAD 최근접점 기준 매칭)", fontsize=11)
        plt.tight_layout(rect=(0, 0, 1, 0.97))
        plt.savefig(_wpath(OUT / "fig5_o4_cross_capture.png"), dpi=100, facecolor=COL["surf"]); plt.close()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("compute", "all"):
        for s in (sys.argv[2:] if cmd == "compute" and len(sys.argv) > 2 else list(SER)):
            compute(s)
    if cmd in ("report", "all"):
        report()
