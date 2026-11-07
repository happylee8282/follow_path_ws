"""F007 진단 D — '정합 가중' 검토: CAD-free 측정 무효 영역을 적합(fit)에서만 빼고, 평가 정의(고정 평가 집합 전체 O0)는 그대로.

질문: 측정 무효 영역(그림자 경계 띠·깊이 단차 실루엣 띠)을 정합 적합에서 제외하면 고정 평가 집합 전체에서 정합이
      실제로 좋아지는가? 평가점 좌표는 바꾸지 않는다. v4 는 원본 PCD 좌표 지표(record.json 의 metrics_rawpcd)가 판정 기준이다.

측정 무효 영역 (CAD·라벨·자세 미사용, 과제 C 와 공통 정의, 결과를 보기 전에 고정):
  원본 PCD(load_pcd) → pixgrid.pixel_grid → 깊이 영상 Z(H,W) (빈 픽셀 NaN)
  d_miss_px, (r*,c*) = distance_transform_edt(~missing, return_indices=True) (픽셀 단위), (dr,dc) = (r*-r, c*-c)
    side = '-u' (|dc|>=|dr| ∧ dc<0), '+u' (|dc|>=|dr| ∧ dc>0), 그 외 '±v'
  Z_shadow  = (d_miss_px <= 3) ∪ (side=='-u' ∧ d_miss_px <= 5)
  Z_sil     = EDT(~step) <= 2 px,  step = 4-이웃 유효 픽셀과 원본 깊이 |Δz| >= 1.0 mm 인 유효 픽셀 (쌍의 양쪽)
  Z_invalid = Z_shadow ∪ Z_sil
  점 인덱스 bool 마스크 → results/f007_diag/fit_weighting_review/<series>/zones.npz (eval_sets 는 통계 집계에만 사용)

절차 (v4, v5; v6 은 하지 않는다):
  W1_<zone>_R12 : piecewise_experiments.piecewise_multistart 의 로직 복제 (p2pl, Tukey 0.3, rigid_experiments.SCHED,
                  levels ((0,0),(1,1),(2,2),(3,3)) × n_per_level 6, seed 7, T_jig 시작). 바꾼 것은 적합 점 하나:
                  dev ∩ label==b ∩ ~zone. 다중 시작 선택 목적함수도 같은 적합 집합의 dev 절단 손실
                  mean(min(p2pl², 0.09)) (p2s>0.3 → 0.09). 교란 회전 중심 c 도 원본 로직대로 적합 집합 무게중심.
  W1_<zone>_Y3  : W1_<zone>_R12 강체 해에서 시작, 시리즈 Y3 선택 cfg (results/f007_<s>/Y3/selection.json) 고정,
                  round4_Y3.fit_body 와 같은 수식 (fit_ffd3d / fit_dgraph, schedule ((0.75,15),(0.5,45)), mu_p2p 0.05,
                  lam0 1e-6, Tukey 0.3, conv_disp 1e-3, round4_Y3._patch 속도 패치 동일). 적합 점만 dev ∩ label==b ∩ ~zone.
                  엄격 수렴, 형상 일관성 (max disp <= 3, strain p99 <= 1 %, 반전 0), 일반화 간격 (제품·테두리
                  val/dev RMSE <= 1.2) 은 round4_Y3.assemble 과 같게 판정해 expt.record 의 converged / shape_ok 로 기록.
  평가          : expt.record (고정 평가 집합 전체, 정의 불변). v4 는 metrics_rawpcd 가 자동 기록된다.
  detail        : 기준(R12, Y3)과 W1 기록을 같은 방식으로 재평가해 body 별·영역 층화 표와 블록 부트스트랩 구간을 만든다.
                  영역 층화는 진단 전용이며 평가 정의가 아니다.

사용 (src 에서, 다른 세션과 CPU 공유 → 비강체 작업자 최대 3):
  SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python fitweight_review_D.py all shadow invalid
  SG_SERIES=v5 ../.venv/bin/python fitweight_review_D.py all invalid shadow
  개별: zones | rigid <zone> | nonrigid <zone ...> | detail | summary
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

SER = os.environ.get("SG_SERIES")
FILT = os.environ.get("SG_PCD_FILTER", "")
assert (SER == "v4" and FILT == "guided1.0") or (SER == "v5" and not FILT), \
    "fitweight_review_D: SG_SERIES=v4 SG_PCD_FILTER=guided1.0 또는 SG_SERIES=v5 (필터 없음)"
assert not os.environ.get("SG_Y3_CANDIDATE") and os.environ.get("SG_RIGID_INIT", "R12_piecewise_tukey_multistart") == \
    "R12_piecewise_tukey_multistart", "SG_Y3_CANDIDATE / SG_RIGID_INIT 를 설정하지 말 것"

from common import PCD_SHA256, RESULTS, ROOT, load_pcd, save_json  # noqa: E402
from pixgrid import pixel_grid  # noqa: E402

OUT = RESULTS / "f007_diag" / "fit_weighting_review" / SER
OUT.mkdir(parents=True, exist_ok=True)
NR_CACHE = OUT / "nonrigid_cache"
ZONE_FILE = OUT / "zones.npz"
ZONES = ("shadow", "invalid")
R12 = "R12_piecewise_tukey_multistart"
Y3 = "Y3_perbody_devsel_trunc"
TAU = 0.3
BODY_IDS = (1, 2, 3, 4, 5)
NPROC = min(3, int(os.environ.get("FW_NPROC", "3")))
# 영역 정의 상수 (사전 고정)
D_MISS, D_MISS_MU, STEP_MM, D_STEP = 3.0, 5.0, 1.0, 2.0
SIDE_NAMES = ("-u", "+u", "±v")
# 다중 시작 설정 (piecewise_experiments.piecewise_multistart 기본값과 동일)
KERNEL, KPARAM = "tukey", 0.3
LEVELS = ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0))
N_PER_LEVEL, SEED = 6, 7
ZONE_DEF = ("Z_shadow = d_miss_px<=3 | (side=='-u' & d_miss_px<=5); Z_sil = EDT(~step)<=2 px, step = valid pixel with a "
            "valid 4-neighbour |dz|>=1.0 mm (raw PCD depth); Z_invalid = Z_shadow | Z_sil; d_miss_px/side from "
            "distance_transform_edt(~missing, return_indices=True) on the raw PCD pixel grid (pixgrid.pixel_grid); "
            "side: |dc|>=|dr| & dc<0 -> '-u', dc>0 -> '+u', else '±v'. No CAD/label/pose used.")


# ============================================================================ 영역 (CAD-free)
def compute_zones():
    t0 = time.time()
    P_raw = load_pcd()
    row, col, ginfo = pixel_grid(P_raw)
    H, W = ginfo["n_rows"], ginfo["n_cols"]
    Z = np.full((H, W), np.nan)
    Z[row, col] = P_raw[:, 2]
    missing = ~np.isfinite(Z)
    d_miss, ind = ndimage.distance_transform_edt(~missing, return_indices=True)
    rr, cc = np.indices((H, W))
    dr, dc = ind[0] - rr, ind[1] - cc
    hor = np.abs(dc) >= np.abs(dr)
    side = np.full((H, W), 2, np.int8)
    side[hor & (dc < 0)] = 0
    side[hor & (dc > 0)] = 1
    Zs = (d_miss <= D_MISS) | ((side == 0) & (d_miss <= D_MISS_MU))
    step = np.zeros((H, W), bool)
    with np.errstate(invalid="ignore"):
        for ax in (0, 1):
            a = [slice(None)] * 2
            b = [slice(None)] * 2
            a[ax] = slice(0, -1)
            b[ax] = slice(1, None)
            za, zb = Z[tuple(a)], Z[tuple(b)]
            s = np.isfinite(za) & np.isfinite(zb) & (np.abs(za - zb) >= STEP_MM)
            step[tuple(a)] |= s
            step[tuple(b)] |= s
    assert step.any()
    d_step = ndimage.distance_transform_edt(~step)
    Zsil = d_step <= D_STEP
    Zinv = Zs | Zsil
    pt = lambda A: A[row, col]
    zs, zl, zi = pt(Zs), pt(Zsil), pt(Zinv)
    np.savez_compressed(ZONE_FILE, zone_shadow=zs, zone_sil=zl, zone_invalid=zi,
                        d_miss_px=pt(d_miss).astype(np.float32), side=pt(side), d_step_px=pt(d_step).astype(np.float32),
                        row=row.astype(np.int32), col=col.astype(np.int32), H=H, W=W, pcd_sha256=PCD_SHA256,
                        definition=ZONE_DEF)
    # 일관성 점검: 하네스 캐시(edge_prep/<s>/prep.npz)의 픽셀 격자와 같은지 (있으면)
    chk = None
    f = RESULTS / "edge_prep" / SER / "prep.npz"
    if f.exists():
        z = np.load(f)
        chk = dict(same_row=bool(np.array_equal(z["row"], row)), same_col=bool(np.array_equal(z["col"], col)))
    # 통계 (평가 점 인덱스로 옮겨 쓸 때만 eval_sets 사용)
    from evaluate import load_sets
    from segment import BODIES
    S = load_sets()
    lab, valid, split, rim = S["label"], S["valid"], S["split"], S["rim"]
    prod = (lab >= 1) & valid
    st = dict(series=SER, pcd_sha256=PCD_SHA256, definition=ZONE_DEF, pixel_grid=ginfo, harness_grid_check=chk,
              n_points=int(len(P_raw)), missing_pixel_fraction=float(missing.mean()), n_step_pixels=int(step.sum()),
              pixel_mm_median=float(np.median(P_raw[:, 2]) * ginfo["pitch_u_rad"]), time_s=time.time() - t0)
    zones = dict(shadow=zs, sil=zl, invalid=zi)
    for zn, zm in zones.items():
        d = dict(all_points=float(zm.mean()))
        for nm_, m in (("product_all", prod), ("product_dev", prod & (split == 0)), ("product_val", prod & (split == 1)),
                       ("rim_val", prod & rim & (split == 1))):
            d[nm_] = dict(n=int(m.sum()), n_in_zone=int((m & zm).sum()), frac=float((m & zm).sum() / max(m.sum(), 1)))
        d["dev_fit_per_body"] = {}
        for b, (nm, _) in BODIES.items():
            m = prod & (split == 0) & (lab == b)
            d["dev_fit_per_body"][nm] = dict(n_dev=int(m.sum()), n_fit=int((m & ~zm).sum()),
                                             excluded_frac=float((m & zm).sum() / max(m.sum(), 1)))
        if zn == "shadow":
            sd = pt(side)
            d["product_val_in_zone_by_side"] = {SIDE_NAMES[k]: int((prod & (split == 1) & zm & (sd == k)).sum()) for k in range(3)}
        st[f"zone_{zn}"] = d
    save_json(st, OUT / "zones.json")
    print(json.dumps({k: v for k, v in st.items() if k.startswith("zone_") or k in ("harness_grid_check",
                                                                                     "missing_pixel_fraction")},
                     indent=1, ensure_ascii=False, default=float)[:3000])
    return st


def load_zone(zone):
    z = np.load(ZONE_FILE)
    assert str(z["pcd_sha256"]) == PCD_SHA256
    return z[f"zone_{zone}"]


def zone_sha():
    return hashlib.sha256(ZONE_FILE.read_bytes()).hexdigest()


def fit_exclusion_params(zone):
    return dict(zone=f"Z_{zone}", definition=ZONE_DEF, zone_file=str(ZONE_FILE.relative_to(ROOT)), zone_file_sha256=zone_sha(),
                fit_set="dev ∩ label==b ∩ ~zone (zone points excluded from fitting only; evaluation set unchanged)")


# ============================================================================ 강체 (R12 다중 시작 복제)
def run_rigid(zone):
    from expt import record
    from icp import MeshTarget, icp
    from piecewise_experiments import dev_objective, perturb
    from rigid_experiments import BSC, DEV, LAB, P, SCHED, SETS, T_JIG
    from scene import transform
    from segment import BODIES
    zm = load_zone(zone)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    body_T, infos = {}, {}
    conv = True
    for b, (nm, _) in BODIES.items():
        idx_dev = DEV[LAB[DEV] == b]
        idx = idx_dev[~zm[idx_dev]]
        c = transform(T_JIG, P[idx]).mean(0)
        cands = []
        for rot, tr in LEVELS:
            for k in range(1 if rot == 0 else N_PER_LEVEL):
                T0 = T_JIG if rot == 0 else perturb(T_JIG, c, rot, tr, rng)
                Tb, info = icp(P[idx], MeshTarget(BSC[b]), T0, mode="p2pl", kernel=KERNEL, kparam=KPARAM, d_schedule=SCHED)
                cands.append(dict(T=Tb, obj=dev_objective(Tb, b, idx), conv=info["converged"], level=(rot, tr)))
        ok = [cd for cd in cands if cd["conv"]] or cands
        best = min(ok, key=lambda cd: cd["obj"])
        body_T[b] = best["T"]
        conv &= best["conv"]
        Xb = transform(best["T"], P[idx])
        disp = [float(np.sqrt(np.mean(np.sum((transform(cd["T"], P[idx]) - Xb) ** 2, 1)))) for cd in cands]
        infos[nm] = dict(n_starts=len(cands), best_level=best["level"], best_dev_obj=best["obj"],
                         jig_start_dev_obj=cands[0]["obj"], jig_start_disp_from_best_mm=disp[0],
                         n_within_0p01mm=int(sum(d < 0.01 for d in disp)), n_converged=int(sum(cd["conv"] for cd in cands)),
                         disp_from_best_mm=disp, dev_obj=[cd["obj"] for cd in cands], levels=[cd["level"] for cd in cands],
                         n_dev=int(len(idx_dev)), n_fit=int(len(idx)), excluded_frac=float(1 - len(idx) / len(idx_dev)),
                         best_full_dev_obj=dev_objective(best["T"], b, idx_dev))
        print(f"  [rigid {zone}] {nm}: n_fit {len(idx)}/{len(idx_dev)} best_level={best['level']} fit_obj={best['obj']:.5f} "
              f"full_dev_obj={infos[nm]['best_full_dev_obj']:.5f} same_sol={infos[nm]['n_within_0p01mm']}/{len(cands)}",
              flush=True)
    fit = dict(converged=bool(conv), time_s=time.time() - t0, per_body=infos,
               selection="fit-set (dev ∩ ~zone) truncated quadratic loss mean(min(r^2, 0.3^2)); val 미사용",
               fit_exclusion=fit_exclusion_params(zone))
    params = dict(model="5 rigid bodies, multi-start (R12 logic replicated)", kernel=KERNEL, kparam=KPARAM, schedule=SCHED,
                  levels=[list(l) for l in LEVELS], n_per_level=N_PER_LEVEL, seed=SEED, selection="fit-set dev objective",
                  fit_exclusion=fit_exclusion_params(zone), baseline=R12)
    return record(f"W1_{zone}_R12", "F004/F007", f"Piecewise rigid multi-start (per body) p2pl kernel={KERNEL}, "
                  f"fit excludes CAD-free invalid zone Z_{zone}", params, P, SETS, body_T, BSC, fit,
                  hypothesis=f"측정 무효 영역 Z_{zone} 을 강체 적합에서만 빼면 고정 평가 집합 전체(O0)의 정합이 좋아진다",
                  notes="평가 정의·평가 집합 불변. 적합 집합만 dev ∩ ~zone. 판정은 v4 원본 좌표(metrics_rawpcd).")


# ============================================================================ 비강체 (Y3 선택 cfg 고정, fit_body 복제)
_W = {}


def _sel():
    doc = json.loads((RESULTS / f"f007_{SER}" / "Y3" / "selection.json").read_text())
    return {int(b): v for b, v in doc["selection"].items()}


def _init_worker(zones):
    import round4_Y3 as Y
    Y._patch()
    from expt import EXP_DIR
    from rigid_experiments import DEV, LAB, P, PARTS, SPLIT, VALID
    T = {}
    for z in zones:
        Tz = np.load(EXP_DIR / f"W1_{z}_R12" / "transforms.npz")
        T[z] = {b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}
    _W.update(P=P, PARTS=PARTS, DEV=DEV, LAB=LAB, VALID=VALID, SPLIT=SPLIT, T=T, zone={z: load_zone(z) for z in zones})


def _nr_task(task):
    zone, b, cfg = task
    import round4_Y3 as Y
    f = NR_CACHE / f"{zone}_{b}_{Y.cfg_key(cfg)}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        return zone, b, meta["res"], z["V"], meta["info"]
    from nonrigid import DeformableBody, fit_dgraph, fit_ffd3d, shape_metrics
    from nonrigid_experiments import MAX_DISP, STRAIN_P99
    from scene import transform
    from segment import BODIES
    P, DEV, LAB, SPLIT, VALID = _W["P"], _W["DEV"], _W["LAB"], _W["SPLIT"], _W["VALID"]
    T = _W["T"][zone][b]
    zm = _W["zone"][zone]
    db = DeformableBody([p for p in _W["PARTS"] if p["name"] in BODIES[b][1]])
    dev_b = DEV[LAB[DEV] == b]
    fit_idx = dev_b[~zm[dev_b]]
    X = transform(T, P[fit_idx])
    t0 = time.time()
    if cfg["model"] == "ffd3d":
        _, info = fit_ffd3d(db, X, cfg["h"], cfg["lam_b"], cfg["lam_m"], Y.LAM0, d_schedule=Y.SCHED, kernel="tukey", kparam=0.3,
                            conv_disp=Y.CONV_DISP, mu_p2p=Y.MU)
    else:
        _, info = fit_dgraph(db, X, cfg["spacing"], cfg["lam_rigid"], cfg["lam_rot"], Y.LAM0, d_schedule=Y.SCHED, kernel="tukey",
                             kparam=0.3, conv_disp=Y.CONV_DISP, mu_p2p=Y.MU)
    sm = shape_metrics(db)
    shape_ok = bool(sm["max_disp_mm"] <= MAX_DISP and sm["strain_p99"] <= STRAIN_P99 and sm["flipped_triangles"] == 0)
    sc = db.scene()
    vidx = np.nonzero((LAB == b) & VALID & (SPLIT == 1))[0]
    res = dict(body=b, zone=zone, cfg=cfg, key=Y.cfg_key(cfg), dev_fit=Y._stats(sc.closest(X)),
               dev_full=Y._stats(sc.closest(transform(T, P[dev_b]))),
               val_posthoc=Y._stats(sc.closest(transform(T, P[vidx]))),
               shape=sm, shape_ok=shape_ok, converged_lib=bool(info["converged"]), converged_strict=Y.strict_conv(info),
               iterations=info["iterations"], final=info["final"], time_s=time.time() - t0, n_dev=int(len(dev_b)),
               n_fit=int(len(fit_idx)), n_params=int(info.get("n_ctrl", 0) * 3 or info.get("n_nodes", 0) * 6))
    info_nh = {k: v for k, v in info.items() if k != "history"}
    NR_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez(tmp, V=db.V, meta=json.dumps(dict(res=res, info=info_nh, history=info["history"]), default=float))
    tmp.rename(f)
    print(f"  [nonrigid {zone}] body{b} {res['key']} conv={res['converged_strict']} shape={shape_ok} "
          f"fit_loss={res['dev_fit']['loss_trunc']:.5f} full_dev_loss={res['dev_full']['loss_trunc']:.5f} "
          f"t={res['time_s']:.0f}s", flush=True)
    return zone, b, res, db.V.copy(), info_nh


def _cost(task):
    zone, b, cfg = task
    size = {1: 4.0, 2: 2.0, 3: 2.0, 4: 0.3, 5: 0.3}[b]
    if cfg["model"] == "dg":
        return size * 0.5
    return size * {3: 30, 5: 8, 8: 2, 12: 1}[cfg["h"]]


def run_nonrigid(zones):
    if not zones:
        return
    sel = _sel()
    tasks = sorted([(z, b, sel[b]["cfg"]) for z in zones for b in BODY_IDS], key=_cost, reverse=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(NPROC, len(tasks)), initializer=_init_worker, initargs=(tuple(zones),)) as pool:
        outs = list(pool.imap_unordered(_nr_task, tasks))
    print(f"[nonrigid] {len(outs)} tasks in {time.time() - t0:.0f}s", flush=True)
    for z in zones:
        assemble(z, {b: (res, V, info) for zz, b, res, V, info in outs if zz == z}, sel)


def assemble(zone, outs, sel):
    from evaluate import metrics
    from expt import BODY_NAMES, EXP_DIR, record
    from nonrigid_experiments import GEN_GAP, MAX_DISP, STRAIN_P99, bodies
    from rigid_experiments import P, SETS
    import round4_Y3 as Y
    Tz = np.load(EXP_DIR / f"W1_{zone}_R12" / "transforms.npz")
    body_T = {b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}
    B = bodies()
    infos, shapes, conv, t_fit, per_body = {}, {}, True, 0.0, {}
    for b in BODY_IDS:
        res, V, info = outs[b]
        B[b].V = V
        nm = BODY_NAMES[b]
        infos[nm] = dict(info, model=sel[b]["cfg"], converged_strict=res["converged_strict"])
        shapes[nm] = res["shape"]
        conv &= res["converged_strict"]
        t_fit += info["time_s"]
        per_body[nm] = dict(n_dev=res["n_dev"], n_fit=res["n_fit"], dev_fit=res["dev_fit"], dev_full=res["dev_full"],
                            shape_ok_body=res["shape_ok"], baseline_grid_dev_loss_full=sel[b]["dev"]["loss_trunc"])
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    fit = dict(converged=bool(conv), time_s=t_fit, per_body=infos,
               convergence_rule="strict: last schedule stage d_max=0.5 reached and disp_rms<1e-3 mm",
               fit_exclusion=fit_exclusion_params(zone))
    extra = dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim,
                 shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP),
                 selection_fixed_from=str((RESULTS / f"f007_{SER}" / "Y3" / "selection.json").relative_to(ROOT)),
                 selection={BODY_NAMES[b]: dict(key=sel[b]["key"], cfg=sel[b]["cfg"]) for b in BODY_IDS},
                 per_body_fit=per_body, nonrigid_cache=str(NR_CACHE.relative_to(ROOT)))
    title = (f"W1 fit excludes Z_{zone}: Rigid(W1_{zone}_R12) + per-body Y3 cfg fixed: "
             + ", ".join(f"{BODY_NAMES[b]}={sel[b]['key']}" for b in BODY_IDS))
    params = dict(model="per-body Y3 selected cfg (fixed, not re-selected)", body_models={BODY_NAMES[b]: sel[b]["cfg"] for b in BODY_IDS},
                  lam_0=Y.LAM0, mu_p2p=Y.MU, schedule=Y.SCHED, kernel="tukey", kparam=0.3, conv_disp=Y.CONV_DISP,
                  rigid_init=f"W1_{zone}_R12", fit_data="dev ∩ ~zone", fit_exclusion=fit_exclusion_params(zone),
                  baseline=Y3, solver_patch="round4_Y3._patch (SPD SuperLU MMD_AT_PLUS_A, cached V0 basis; identical math)")
    rec, R = record(f"W1_{zone}_Y3", "F008/F007", title, params, P, SETS, body_T, scenes, fit,
                    hypothesis=f"측정 무효 영역 Z_{zone} 을 강체·비강체 적합에서만 빼면 고정 평가 집합 전체(O0)의 정합이 좋아진다",
                    notes="평가 정의·평가 집합 불변. Y3 cfg 는 기준 selection 고정(재선택 없음). 판정은 v4 원본 좌표(metrics_rawpcd).",
                    shape_ok=shape_ok, extra=extra, deformed={b: db.deformed_parts() for b, db in B.items()})
    print(f"   [W1_{zone}_Y3] gap prod {gap:.3f} rim {gap_rim:.3f} conv {conv} shape_ok {shape_ok}", flush=True)
    return rec


# ============================================================================ 상세 재평가 (진단 전용)
def _scenes_for(exp_dir):
    from nonrigid_experiments import bodies
    from rigid_experiments import BSC
    f = exp_dir / "deformed_vertices.npz"
    if not f.exists():
        return BSC
    z = np.load(f)
    B = bodies()
    for b, db in B.items():
        db.V = np.vstack([z[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
    return {b: db.scene() for b, db in B.items()}


def _block_ids(idx, body):
    """F002 분할 격자와 같은 10 mm 블록 (라벨링 자세 T_body{b} 의 body 국소 CAD x,z floor). body 별로 고유 id."""
    from rigid_experiments import P, SETS
    from scene import transform
    g = np.full(len(idx), -1, np.int64)
    off = 0
    for b in BODY_IDS:
        m = body == b
        Xs = transform(SETS[f"T_body{b}"], P[idx[m]])
        k = np.c_[np.floor(Xs[:, 0] / 10.0), np.floor(Xs[:, 2] / 10.0)].astype(np.int64)
        _, gi = np.unique(k, axis=0, return_inverse=True)
        g[m] = gi.ravel() + off
        off += int(gi.max()) + 1
    return g


def _st(p2pl, p2s, m):
    n = int(m.sum())
    inl = m & (p2s <= TAU)
    nc = int(inl.sum())
    a = p2pl[inl]
    return dict(n=n, n_corr=nc, ratio=float(nc / n) if n else float("nan"),
                rmse=float(np.sqrt(np.mean(a ** 2))) if nc else float("nan"),
                loss=float(np.mean(np.where(p2s[m] <= TAU, np.minimum(p2pl[m] ** 2, TAU ** 2), TAU ** 2))) if n else float("nan"))


def detail():
    """기준·W1 기록을 같은 방식으로 재평가: 평가 좌표 / 원본 좌표(v4) × 영역·body·분할 층화 (진단 전용)."""
    from evaluate import residuals
    from expt import BODY_NAMES, EXP_DIR
    from rigid_experiments import P, SETS
    zd = np.load(ZONE_FILE)
    zmask = dict(shadow=zd["zone_shadow"], sil=zd["zone_sil"], invalid=zd["zone_invalid"])
    coords = [("eval", P)] + ([("raw", load_pcd())] if FILT else [])
    exps = [e for e in (R12, Y3) + tuple(f"W1_{z}_{t}" for z in ZONES for t in ("R12", "Y3"))
            if (EXP_DIR / e / "record.json").exists()]
    out, resid = {}, {}
    for e in exps:
        d = EXP_DIR / e
        rec = json.loads((d / "record.json").read_text())
        Tz = np.load(d / "transforms.npz")
        body_T = {b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}
        scenes = _scenes_for(d)
        out[e] = dict(converged=rec["converged"], shape_consistency=rec["shape_consistency"],
                      gen_gap_product=rec["extra"].get("generalization_gap_product"),
                      gen_gap_rim=rec["extra"].get("generalization_gap_rim"))
        for cn, PP in coords:
            R = residuals(PP, SETS, body_T, scenes, "product")
            idx, p2pl, p2s, body = R["idx"], R["p2pl"], R["p2s"], R["body"]
            split, rim = SETS["split"][idx], SETS["rim"][idx]
            resid[(e, cn)] = (idx, p2pl, p2s, body)
            T = {}
            for sn, sm in (("all", np.ones(len(idx), bool)), ("dev", split == 0), ("val", split == 1)):
                T[f"product_{sn}"] = _st(p2pl, p2s, sm)
                T[f"rim_{sn}"] = _st(p2pl, p2s, sm & rim)
                for b in BODY_IDS:
                    T[f"body_{BODY_NAMES[b]}_{sn}"] = _st(p2pl, p2s, sm & (body == b))
                    T[f"body_{BODY_NAMES[b]}_rim_{sn}"] = _st(p2pl, p2s, sm & rim & (body == b))
                for zn, zm in zmask.items():
                    zi = zm[idx]
                    T[f"product_{sn}|in_{zn}"] = _st(p2pl, p2s, sm & zi)
                    T[f"product_{sn}|out_{zn}"] = _st(p2pl, p2s, sm & ~zi)
                    T[f"rim_{sn}|in_{zn}"] = _st(p2pl, p2s, sm & rim & zi)
                    T[f"rim_{sn}|out_{zn}"] = _st(p2pl, p2s, sm & rim & ~zi)
                    if sn == "dev":
                        for b in BODY_IDS:
                            T[f"body_{BODY_NAMES[b]}_dev|out_{zn}"] = _st(p2pl, p2s, sm & ~zi & (body == b))
            # 기록 지표와 일치 확인 (재평가 정확성)
            ref = rec["metrics"] if cn == "eval" else rec.get("metrics_rawpcd")
            if ref:
                T["_check_vs_record_max_abs_diff"] = max(
                    abs(T[k]["rmse"] - ref[k]["rmse_p2pl"]) + abs(T[k]["ratio"] - ref[k]["ratio"])
                    for k in ("product_all", "product_val", "rim_all", "rim_val"))
            out[e][cn] = T
        # 강체 자세 변화 (기준 R12 대비, body 제품 점 RMS 이동)
        out[e]["pose_change_vs_R12_rms_mm"] = _pose_change(body_T)
        print(f"[detail] {e} done", flush=True)
    # 짝 블록 부트스트랩: W1 − 기준 (같은 평가 점, 10 mm 블록 재표집) — 평가점 표집 변동만 반영 (적합 변동 미반영)
    boot = {}
    rng = np.random.default_rng(0)
    for t, base in (("R12", R12), ("Y3", Y3)):
        for z in ZONES:
            e = f"W1_{z}_{t}"
            for cn, _ in coords:
                if (e, cn) not in resid or (base, cn) not in resid:
                    continue
                boot[f"{e}|{cn}"] = _paired_boot(resid[(base, cn)], resid[(e, cn)], rng)
    doc = dict(series=SER, input_filter=FILT or None, zone_file_sha256=zone_sha(), experiments=out, paired_block_bootstrap=boot,
               note="영역(in/out) 층화는 진단 전용이며 평가 정의가 아니다. 판정은 고정 평가 집합 전체(product/rim × val) 기준.")
    save_json(doc, OUT / "detail.json")
    return doc


def _pose_change(body_T):
    from expt import EXP_DIR
    from rigid_experiments import DEV, LAB, P
    from scene import transform
    from segment import BODIES
    Tz = np.load(EXP_DIR / R12 / "transforms.npz")
    o = {}
    for b, (nm, _) in BODIES.items():
        idx = DEV[LAB[DEV] == b]
        X0 = transform(Tz[f"T_WC_body{b}"], P[idx])
        X1 = transform(body_T[b], P[idx])
        o[nm] = float(np.sqrt(np.mean(np.sum((X1 - X0) ** 2, 1))))
    return o


def _paired_boot(base, new, rng, n_rep=2000):
    from rigid_experiments import SETS
    idx, p0, s0, body = base
    idx1, p1, s1, _ = new
    assert np.array_equal(idx, idx1)
    out = {}
    split, rim = SETS["split"][idx], SETS["rim"][idx]
    g_all = _block_ids(idx, body)
    for rn, rm in (("product_val", split == 1), ("rim_val", (split == 1) & rim)):
        g = g_all[rm]
        _, g = np.unique(g, return_inverse=True)
        G = int(g.max()) + 1
        agg = lambda v: np.bincount(g, weights=v, minlength=G)
        n = agg(np.ones(rm.sum()))
        i0, i1 = s0[rm] <= TAU, s1[rm] <= TAU
        c0, c1 = agg(i0.astype(float)), agg(i1.astype(float))
        q0, q1 = agg(np.where(i0, p0[rm] ** 2, 0)), agg(np.where(i1, p1[rm] ** 2, 0))
        l0 = agg(np.where(i0, np.minimum(p0[rm] ** 2, TAU ** 2), TAU ** 2))
        l1 = agg(np.where(i1, np.minimum(p1[rm] ** 2, TAU ** 2), TAU ** 2))
        W = rng.multinomial(G, np.full(G, 1 / G), size=n_rep).astype(float)  # (n_rep, G) 블록 재표집 횟수
        N = W @ n
        d_rmse = np.sqrt((W @ q1) / (W @ c1)) - np.sqrt((W @ q0) / (W @ c0))
        d_ratio = (W @ c1 - W @ c0) / N
        d_loss = (W @ l1 - W @ l0) / N
        pt = dict(d_rmse=float(np.sqrt(q1.sum() / c1.sum()) - np.sqrt(q0.sum() / c0.sum())),
                  d_ratio=float((c1.sum() - c0.sum()) / n.sum()), d_loss=float((l1.sum() - l0.sum()) / n.sum()))
        ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
        out[rn] = dict(n_blocks=G, point=pt, ci95=dict(d_rmse=ci(d_rmse), d_ratio=ci(d_ratio), d_loss=ci(d_loss)),
                       frac_blocks_loss_better=float(np.mean((l1 - l0) < 0)), frac_blocks_loss_worse=float(np.mean((l1 - l0) > 0)))
    return out


# ============================================================================ 진단: 다중 시작 국소해 전환 효과 분리
def refine_diag():
    """기준 R12 자세에서 단일 시작으로 적합 집합만 바꿔 재수렴 (R12 설정 p2pl·Tukey 0.3·SCHED). 다중 시작이 다른 국소해로
    넘어가는 효과와 적합 집합 변경 자체의 효과를 가른다. zone='none' 은 전체 dev 로 같은 재수렴 (대조군, R12 유지 기대).
    expt.record 는 호출하지 않는다 (진단 전용, 결과는 OUT/refine_from_R12.json)."""
    from evaluate import metrics
    from expt import BODY_NAMES, EXP_DIR
    from icp import MeshTarget, icp
    from piecewise_experiments import dev_objective
    from rigid_experiments import BSC, DEV, LAB, P, SCHED, SETS
    from scene import transform
    Tz = np.load(EXP_DIR / R12 / "transforms.npz")
    T0 = {b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}
    coords = [("eval", P)] + ([("raw", load_pcd())] if FILT else [])
    keys = ("product_all", "product_dev", "product_val", "rim_all", "rim_val")
    out = {}
    for zone in ("none",) + ZONES:
        zm = np.zeros(len(P), bool) if zone == "none" else load_zone(zone)
        body_T, per = {}, {}
        for b in BODY_IDS:
            idx_dev = DEV[LAB[DEV] == b]
            idx = idx_dev[~zm[idx_dev]]
            Tb, info = icp(P[idx], MeshTarget(BSC[b]), T0[b], mode="p2pl", kernel=KERNEL, kparam=KPARAM, d_schedule=SCHED)
            body_T[b] = Tb
            mv = float(np.sqrt(np.mean(np.sum((transform(Tb, P[idx_dev]) - transform(T0[b], P[idx_dev])) ** 2, 1))))
            per[BODY_NAMES[b]] = dict(converged=bool(info["converged"]), pose_change_vs_R12_rms_mm=mv,
                                      fit_obj=dev_objective(Tb, b, idx), full_dev_obj=dev_objective(Tb, b, idx_dev),
                                      R12_full_dev_obj=dev_objective(T0[b], b, idx_dev), R12_fit_obj=dev_objective(T0[b], b, idx))
        ev = {}
        for cn, PP in coords:
            m, _ = metrics(PP, SETS, body_T, BSC, BODY_NAMES)
            ev[cn] = {k: dict(rmse=m[k]["rmse_p2pl"], ratio=m[k]["ratio"]) for k in keys}
            ev[cn].update({f"body_{BODY_NAMES[b]}": dict(rmse=m[f"body_{BODY_NAMES[b]}"]["rmse_p2pl"],
                                                         ratio=m[f"body_{BODY_NAMES[b]}"]["ratio"]) for b in BODY_IDS})
        out[zone] = dict(per_body=per, metrics=ev)
        print(f"[refine {zone}] " + " ".join(f"{cn}: prod_val {e['product_val']['rmse']:.4f}/{e['product_val']['ratio']:.3f} "
                                             f"rim_val {e['rim_val']['rmse']:.4f}/{e['rim_val']['ratio']:.3f}" for cn, e in ev.items()),
              flush=True)
    rec = json.loads((EXP_DIR / R12 / "record.json").read_text())
    base = {"eval": rec["metrics"]}
    if FILT:
        base["raw"] = rec["metrics_rawpcd"]
    out["R12_record"] = {cn: {k: dict(rmse=m[k]["rmse_p2pl"], ratio=m[k]["ratio"]) for k in keys} for cn, m in base.items()}
    save_json(dict(series=SER, note="진단 전용: 기준 R12 자세 단일 시작 재수렴, 적합 집합만 변경. expt.record 미호출.",
                   zone_file_sha256=zone_sha(), results=out), OUT / "refine_from_R12.json")


# ============================================================================ 요약 표
def summary():
    from expt import BODY_NAMES
    doc = json.loads((OUT / "detail.json").read_text())
    zst = json.loads((OUT / "zones.json").read_text())
    E = doc["experiments"]
    cns = ["eval"] + (["raw"] if FILT else [])
    f = lambda s: f"{s['rmse']:.4f} / {s['ratio']:.3f}"
    L = [f"# 과제 D 정합 가중 검토 — {SER} 표 (자동 생성: fitweight_review_D.py summary)", "",
         f"- 입력: {'guided1.0 필터 PCD (평가 좌표), 원본 좌표 = 같은 변환·변형을 원본 PCD 로 평가' if FILT else '원본 PCD'}",
         "- 칸: RMSE (mm) / 대응점 비율. Δ 는 W1 − 기준. 고정 평가 집합 전체(O0) 기준.", ""]
    L += ["## 영역 크기", "", "| 영역 | 제품 dev 제외 비율 | 제품 val 안 비율 | 테두리 val 안 비율 |", "|---|---|---|---|"]
    for zn in ("shadow", "sil", "invalid"):
        z = zst[f"zone_{zn}"]
        L.append(f"| Z_{zn} | {z['product_dev']['frac']:.3f} | {z['product_val']['frac']:.3f} | {z['rim_val']['frac']:.3f} |")
    L.append("")
    keys = ["product_val", "rim_val", "product_all", "rim_all"]
    for t, base in (("R12", R12), ("Y3", Y3)):
        ws = [f"W1_{z}_{t}" for z in ZONES if f"W1_{z}_{t}" in E]
        if base not in E or not ws:
            continue
        L += [f"## {t}: 기준 대비", "", "| 지표 | 좌표 | 기준 | " + " | ".join(f"{w} | Δ" for w in ws) + " |",
              "|---|---|---|" + "---|---|" * len(ws)]
        for k in keys:
            for cn in cns:
                row = f"| {k} | {cn} | {f(E[base][cn][k])} | "
                for w in ws:
                    s, s0 = E[w][cn][k], E[base][cn][k]
                    row += f"{f(s)} | {s['rmse'] - s0['rmse']:+.4f} / {s['ratio'] - s0['ratio']:+.3f} | "
                L.append(row)
        for cn in cns:
            row = f"| dev 손실 (제품 dev 전체) | {cn} | {E[base][cn]['product_dev']['loss']:.5f} | "
            for w in ws:
                row += f"{E[w][cn]['product_dev']['loss']:.5f} | {E[w][cn]['product_dev']['loss'] - E[base][cn]['product_dev']['loss']:+.5f} | "
            L.append(row)
        for zn in ZONES:
            for cn in cns:
                k = f"product_dev|out_{zn}"
                row = f"| dev 손실 (dev ∩ ~Z_{zn}) | {cn} | {E[base][cn][k]['loss']:.5f} | "
                for w in ws:
                    row += f"{E[w][cn][k]['loss']:.5f} | {E[w][cn][k]['loss'] - E[base][cn][k]['loss']:+.5f} | "
                L.append(row)
        row = f"| 수렴 / 형상 | | {E[base]['converged']} / {E[base]['shape_consistency']} | "
        row += "".join(f"{E[w]['converged']} / {E[w]['shape_consistency']} | | " for w in ws)
        L.append(row)
        if t == "Y3":
            row = f"| 일반화 간격 제품 / 테두리 | | {E[base]['gen_gap_product']:.3f} / {E[base]['gen_gap_rim']:.3f} | "
            row += "".join(f"{E[w]['gen_gap_product']:.3f} / {E[w]['gen_gap_rim']:.3f} | | " for w in ws)
            L.append(row)
        L.append("")
        # 부트스트랩
        L += [f"### {t}: 짝 블록 부트스트랩 (10 mm 블록, 2000회; 평가점 표집 변동만)", "",
              "| 실험 | 좌표 | 영역 | ΔRMSE [95 %] | Δ비율 [95 %] | Δ절단손실 [95 %] | 블록 개선/악화 비율 |", "|---|---|---|---|---|---|---|"]
        for w in ws:
            for cn in cns:
                bb = doc["paired_block_bootstrap"].get(f"{w}|{cn}")
                if not bb:
                    continue
                for rn, r in bb.items():
                    p, c = r["point"], r["ci95"]
                    L.append(f"| {w} | {cn} | {rn} | {p['d_rmse']:+.4f} [{c['d_rmse'][0]:+.4f}, {c['d_rmse'][1]:+.4f}] | "
                             f"{p['d_ratio']:+.4f} [{c['d_ratio'][0]:+.4f}, {c['d_ratio'][1]:+.4f}] | "
                             f"{p['d_loss']:+.5f} [{c['d_loss'][0]:+.5f}, {c['d_loss'][1]:+.5f}] | "
                             f"{r['frac_blocks_loss_better']:.2f} / {r['frac_blocks_loss_worse']:.2f} |")
        L.append("")
        # body 별 val
        cn = cns[-1]
        L += [f"### {t}: body 별 제품 val ({'원본 좌표' if cn == 'raw' else '평가 좌표'}) 와 강체 자세 변화", "",
              "| body | 기준 | " + " | ".join(f"{w} | Δ | 자세 이동 (mm)" for w in ws) + " |", "|---|---|" + "---|---|---|" * len(ws)]
        for b in BODY_IDS:
            nm = BODY_NAMES[b]
            k = f"body_{nm}_val"
            row = f"| {nm} | {f(E[base][cn][k])} | "
            for w in ws:
                s, s0 = E[w][cn][k], E[base][cn][k]
                row += (f"{f(s)} | {s['rmse'] - s0['rmse']:+.4f} / {s['ratio'] - s0['ratio']:+.3f} | "
                        f"{E[w]['pose_change_vs_R12_rms_mm'][nm]:.4f} | ")
            L.append(row)
        L.append("")
        # 영역 층화 (진단)
        L += [f"### {t}: 영역 안/밖 층화 (진단 전용, 평가 정의 아님; 제품 val, {'원본 좌표' if cn == 'raw' else '평가 좌표'})", "",
              "| 층 | 기준 | " + " | ".join(f"{w} | Δ" for w in ws) + " |", "|---|---|" + "---|---|" * len(ws)]
        for zn in ("invalid", "shadow", "sil"):
            for io in ("in", "out"):
                k = f"product_val|{io}_{zn}"
                row = f"| {io} Z_{zn} (n={E[base][cn][k]['n']}) | {f(E[base][cn][k])} | "
                for w in ws:
                    s, s0 = E[w][cn][k], E[base][cn][k]
                    row += f"{f(s)} | {s['rmse'] - s0['rmse']:+.4f} / {s['ratio'] - s0['ratio']:+.3f} | "
                L.append(row)
        L.append("")
    chk = {e: {cn: E[e][cn].get("_check_vs_record_max_abs_diff") for cn in cns} for e in E}
    L += ["## 재평가 검사 (기록 지표와 최대 차이)", "", "```", json.dumps(chk, indent=1, default=float), "```", ""]
    (OUT / "tables.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    zones = [a for a in sys.argv[2:] if a in ZONES] or list(ZONES)
    if cmd == "zones" or (cmd == "all" and not ZONE_FILE.exists()):  # 재생성 시 zip 시각으로 sha 가 바뀌므로 all 은 기존 파일 유지
        compute_zones()
    if cmd == "rigid":
        for z in zones:
            run_rigid(z)
    if cmd == "all":
        from expt import EXP_DIR
        for z in zones:
            if not (EXP_DIR / f"W1_{z}_R12" / "record.json").exists():
                run_rigid(z)
    if cmd in ("nonrigid", "all"):
        from expt import EXP_DIR
        run_nonrigid([z for z in zones if cmd == "nonrigid" or not (EXP_DIR / f"W1_{z}_Y3" / "record.json").exists()])
    if cmd == "refine_diag":
        refine_diag()
    if cmd in ("detail", "all"):
        detail()
    if cmd in ("summary", "all"):
        summary()
