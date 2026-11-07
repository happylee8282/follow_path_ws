"""F007 round4 / Y5: 조합 파이프라인 (Y3 body 별 모델 선택 + Y4 평가 일관 목적함수 [+ Y1 센서 편향 보정]).

가설: Y3(body 별 dev 선택 FFD3D, Tukey IRLS)와 Y4(평가 정의 p2s<=0.3 절단과 일치하는 가중: Welsch GNC / smooth GNC-TLS)는
      서로 다른 축(모델 자유도 vs 데이터 가중)을 개선하므로, body 별로 (모델 설정 × 가중 목적함수) 를 dev 절단 손실로
      함께 고르면 Y3 단독보다 dev/val 잔차가 더 줄어든다. 추가로 Y1 센서 광선 방향 편향 보정(dev 적합)을 앞단에 두면
      비강체가 센서 편향을 형상으로 흡수할 필요가 줄어든다 (단, 점 좌표를 바꾸므로 원본/미보정 지표를 함께 보고).
      Y2 PSF 는 dev 목적함수 개선이 없어(Y2 nonrigid.json: none 0.020128 / g1.0 0.020181 vs N10 0.020139) 제외.

파이프라인 (변형 A, B 두 가지를 각각 기록)
  A: guided1.0 점 (미보정)            → 강체 R12_piecewise_tukey_multistart → body 별 (cfg × 목적함수) dev 선택
  B: guided1.0 점 + Y1 δ (round1, dev 적합 S5_cad14 14 계수, 광선 방향) → 강체 Y1_R12c_r1_S5_cad14 (보정점 dev, R12 설정)
     → body 별 (cfg × 목적함수) dev 선택
  후보 cfg (body 별): Y3 dev 선택 cfg (results/f007_round4/Y3/selection.json, dev 전용) + N10 cfg (FFD3D h5 λb1 λm100)
  후보 목적함수: tukey (N10/Y3 와 동일, schedule (0.75,15),(0.5,45)), welsch_0.25 (Y4 선정, GNC μ 16→1), gnctlss (Y4 smooth
     GNC-TLS, 최종 μ=10 @c=0.3) — 모두 mu_p2p=0.05, lam_0=1e-6, 같은 FFD3D 정규화.
  A 의 tukey 후보는 Y3 grid (동일 코드·데이터·강체) 결과를 그대로 재사용 (재적합 없음, V 는 Y3 기록 실험에서 로드).
  선택: dev 절단 이차 손실 mean(min(p2pl², 0.09), p2s>0.3 → 0.09) 최소, 단 엄격 수렴(마지막 단계 disp_rms<1e-3) ∧ body 형상
     (max disp<=3, strain p99<=1%, 정상 삼각형 반전 0) 만족 후보 중. val 은 *.val.json 에만 저장, 선택 코드는 읽지 않음.
  기록: 선택된 body 별 결과를 조립해 expt.record (gap<=1.2 포함 형상 일관성, 수렴). B 는 extra 에 같은 변환으로
     보정 전 guided / 보정 전 원본 / 보정 원본(같은 δ) 지표 저장 (record 의 metrics_rawpcd = 보정 전 원본).

속도 패치 (수학 동일, Y3 와 같음): SPD SuperLU 직접해, FFD3D.displace(V0) basis 캐시. 다른 src 파일은 수정하지 않는다.

사용 (src 에서): SG_SERIES=v3 SG_PCD_FILTER=guided1.0 SG_RIGID_INIT=R12_piecewise_tukey_multistart \
      ../.venv/bin/python round4_Y5.py [grid|select|assemble|posthoc|all]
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
assert os.environ.get("SG_RIGID_INIT", "R12_piecewise_tukey_multistart") == "R12_piecewise_tukey_multistart"

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "f007_round4" / "Y5"
GRID = OUT / "grid"
SCR = Path("/private/tmp/claude-501/-Users-woojaejoo-Documents-Hardness-smartglass/"
           "319b2bcf-9c07-4a17-8bc2-b11501f9096f/scratchpad/Y5_cache")
Y3_OUT = ROOT / "results" / "f007_round4" / "Y3"
Y1_OUT = ROOT / "results" / "f007_round4" / "Y1"
R12 = "R12_piecewise_tukey_multistart"
N10 = "N10_ffd3d_h5_b1_m100_mu0.05"
Y1_RIGID = "Y1_R12c_r1_S5_cad14"
Y3_EXP = "Y3_perbody_devsel_trunc"
VARIANTS = {
    "A": dict(points="guided1.0 (uncorrected)", rigid=R12, exp_id="Y5_combined_perbody_cfgobj"),
    "B": dict(points="guided1.0 + Y1 along-ray bias correction round1 (dev fit)", rigid=Y1_RIGID,
              exp_id="Y5_combined_y1bias_perbody_cfgobj"),
}
SCHED = ((0.75, 15), (0.5, 45))
MU, LAM0, TAU, CONV_DISP = 0.05, 1e-6, 0.3, 1e-3
BODY_IDS = (1, 2, 3, 4, 5)
OBJECTIVES = ("tukey", "welsch_0.25", "gnctlss")
N10_CFG = dict(model="ffd3d", h=5, lam_b=1, lam_m=100)


def cfg_key(cfg):
    return f"ffd3d_h{cfg['h']}_b{cfg['lam_b']}_m{cfg['lam_m']}"


def y3_selection():
    doc = json.loads((Y3_OUT / "selection.json").read_text())
    return {int(b): v for b, v in doc["selection"].items()}


# 1차 후보에서 COVER_REAR 의 h3 후보가 robust 가중(welsch/gnctlss)·B 변형에서 strain p99>1% 로 무효가 되어
# (dev 쪽 형상 판정만 근거, val 미사용) 더 강한 정규화의 h3 cfg 를 COVER_REAR 에 한해 추가 (Y3 grid 2·3위 + λm300).
EXTRA_CFGS = {1: [dict(model="ffd3d", h=3, lam_b=1, lam_m=100), dict(model="ffd3d", h=3, lam_b=3, lam_m=100),
                  dict(model="ffd3d", h=3, lam_b=3, lam_m=300)]}


def configs(b, extra=True):
    s = y3_selection()[b]["cfg"]
    assert s["model"] == "ffd3d"
    out = [s]
    for c in [N10_CFG] + (EXTRA_CFGS.get(b, []) if extra else []):
        if cfg_key(c) not in {cfg_key(o) for o in out}:
            out.append(c)
    return out


def task_key(cfg, obj):
    return f"{cfg_key(cfg)}__{obj}"


# ----------------------------------------------------------------------------- 속도 패치 (동일 수학)
def _patch():
    import nonrigid
    from scipy.sparse.linalg import splu

    def spsolve_spd(A, b):
        lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        return lu.solve(np.asarray(b, float))

    nonrigid.spsolve = spsolve_spd

    def ffd_displace(self, X, chunk=100000):
        c = getattr(self, "_y5_cache", None)
        if c is None or c[0] is not X:
            self._y5_cache = (X, self.basis(X))
        return self._y5_cache[1] @ self.u

    nonrigid.FFD3D.displace = ffd_displace
    import round4_Y4 as Y4  # 가중 함수/단계 정의 (Y4) — import 시 Y4 OUT 디렉터리는 이미 존재
    Y4.spsolve = spsolve_spd
    return Y4


# ----------------------------------------------------------------------------- 데이터 (작업자 공통)
_W = {}


def corrected_points(P, LAB):
    z = np.load(Y1_OUT / "correction_round1.npz")
    idx = np.nonzero(LAB >= 1)[0]
    assert np.array_equal(z["idx"], idx), "Y1 보정 인덱스 불일치"
    Pc = P.copy()
    d = P[idx] / np.linalg.norm(P[idx], axis=1, keepdims=True)
    Pc[idx] = P[idx] + z["delta"][:, None] * d
    return Pc, z


def _init_worker():
    _W["Y4"] = _patch()
    from expt import EXP_DIR
    from rigid_experiments import DEV, LAB, P, PARTS, SETS, SPLIT, VALID
    Pc, _ = corrected_points(P, LAB)
    pts = {"A": P, "B": Pc}
    bT = {}
    for v, d in VARIANTS.items():
        Tz = np.load(EXP_DIR / d["rigid"] / "transforms.npz")
        bT[v] = {b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}
    _W.update(P=pts, PARTS=PARTS, DEV=DEV, LAB=LAB, VALID=VALID, SPLIT=SPLIT, SETS=SETS, body_T=bT)


def _body(b):
    from nonrigid import DeformableBody
    from segment import BODIES
    return DeformableBody([p for p in _W["PARTS"] if p["name"] in BODIES[b][1]])


def _stats(r):
    p2pl, p2s = r["p2pl"], r["dist"]
    inl = p2s <= TAU
    a = p2pl[inl]
    return dict(n_eval=int(len(p2pl)), n_corr=int(inl.sum()), ratio=float(inl.mean()),
                rmse_p2pl=float(np.sqrt(np.mean(a ** 2))) if len(a) else float("nan"),
                loss_trunc=float(np.mean(np.where(inl, np.minimum(p2pl ** 2, TAU ** 2), TAU ** 2))))


def fit_body(v, b, cfg, obj):
    from nonrigid import fit_ffd3d, shape_metrics
    from nonrigid_experiments import MAX_DISP, STRAIN_P99
    from scene import transform
    Y4 = _W["Y4"]
    P, DEV, LAB = _W["P"][v], _W["DEV"], _W["LAB"]
    db = _body(b)
    X = transform(_W["body_T"][v][b], P[DEV[LAB[DEV] == b]])
    t0 = time.time()
    if obj == "tukey":  # N10/Y3 와 동일 경로
        _, info = fit_ffd3d(db, X, cfg["h"], cfg["lam_b"], cfg["lam_m"], LAM0, d_schedule=SCHED, kernel="tukey", kparam=0.3,
                            conv_disp=CONV_DISP, mu_p2p=MU)
        f = info["history"][-1]
        conv = bool(f["d_max"] == SCHED[-1][0] and f["disp_rms"] < CONV_DISP)
        stages = [dict(gate=g, iters=n, kind="tukey", c=0.3) for g, n in SCHED]
    else:  # Y4 가중 (마지막 단계에서만 수렴 인정 = 엄격 수렴)
        stages = Y4.stages_for(obj, nonrigid=True)
        _, info = Y4.fit_ffd3d_w(db, X, None, stages, h=cfg["h"], lam_b=cfg["lam_b"], lam_m=cfg["lam_m"], lam_0=LAM0, mu_p2p=MU)
        conv = bool(info["converged"])
    sm = shape_metrics(db)
    shape_ok = bool(sm["max_disp_mm"] <= MAX_DISP and sm["strain_p99"] <= STRAIN_P99 and sm["flipped_triangles"] == 0)
    sc = db.scene()
    dev = _stats(sc.closest(X))
    res = dict(variant=v, body=b, cfg=cfg, objective=obj, key=task_key(cfg, obj), dev=dev, shape=sm, shape_ok=shape_ok,
               converged_strict=conv, iterations=info["iterations"], final=info["final"], time_s=time.time() - t0,
               n_dev=int(len(X)), n_params=int(info.get("n_ctrl", 0) * 3), stages=stages,
               disp_history=[h["disp_rms"] for h in info["history"]])
    SPLIT, VALID = _W["SPLIT"], _W["VALID"]
    vidx = np.nonzero((LAB == b) & VALID & (SPLIT == 1))[0]
    val = _stats(sc.closest(transform(_W["body_T"][v][b], P[vidx])))  # 사후 진단 전용
    return res, val, db.V.copy(), {k: x for k, x in info.items() if k != "history"}


def _grid_task(task):
    v, b, cfg, obj = task
    d = GRID / v / str(b)
    k = task_key(cfg, obj)
    f = d / f"{k}.json"
    if f.exists():
        return json.loads(f.read_text())
    try:
        res, val, V, info = fit_body(v, b, cfg, obj)
    except Exception as e:  # 실패도 기록 (선택에서 제외)
        res, val, V, info = dict(variant=v, body=b, cfg=cfg, objective=obj, key=k, error=repr(e)), None, None, None
    d.mkdir(parents=True, exist_ok=True)
    if V is not None:
        (SCR / v / str(b)).mkdir(parents=True, exist_ok=True)
        np.savez(SCR / v / str(b) / f"{k}.npz", V=V, info=json.dumps(info, default=float))
    f.write_text(json.dumps(res, indent=1, default=float))
    if val is not None:
        (d / f"{k}.val.json").write_text(json.dumps(val, indent=1, default=float))
    print(f"[grid] {time.strftime('%H:%M:%S')} {v} body{b} {k} conv={res.get('converged_strict')} shape={res.get('shape_ok')} "
          f"strain={res.get('shape', {}).get('strain_p99', float('nan')):.4f} "
          f"dev_loss={res.get('dev', {}).get('loss_trunc', float('nan')):.5f} t={res.get('time_s', 0):.0f}s", flush=True)
    return res


def all_tasks(only_extra=False):
    T = []
    for v in VARIANTS:
        for b in BODY_IDS:
            base = {cfg_key(c) for c in configs(b, extra=False)}
            for cfg in configs(b):
                if only_extra and cfg_key(cfg) in base:
                    continue
                for obj in OBJECTIVES:
                    if v == "A" and obj == "tukey":
                        continue  # Y3 grid 재사용 (동일 데이터·강체·코드)
                    T.append((v, b, cfg, obj))
    return T


def _cost(task):
    v, b, cfg, obj = task
    size = {1: 4.0, 2: 2.0, 3: 2.0, 4: 0.3, 5: 0.3}[b]
    return size * {3: 30, 5: 8, 8: 2, 12: 1}[cfg["h"]]


def run_grid(nproc=9, only_extra=False):
    tasks = sorted(all_tasks(only_extra), key=_cost, reverse=True)
    print(f"[grid] {len(tasks)} tasks, {nproc} procs", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(nproc, initializer=_init_worker) as pool:
        out = list(pool.imap_unordered(_grid_task, tasks))
    print(f"[grid] {len(out)} tasks in {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- 선택 (dev 전용)
def candidates_dev(v, b):
    """dev 결과만 읽는다 (*.val.json 제외). A 의 tukey 후보는 Y3 grid (dev json) 에서."""
    R = [json.loads(f.read_text()) for f in sorted((GRID / v / str(b)).glob("*.json")) if not f.name.endswith(".val.json")]
    if v == "A":
        for cfg in configs(b):
            f = Y3_OUT / "grid" / str(b) / f"{cfg_key(cfg)}.json"
            r = json.loads(f.read_text())
            r.update(variant="A", objective="tukey", key=task_key(cfg, "tukey"), source=str(f.relative_to(ROOT)))
            R.append(r)
    return R


def select():
    from segment import BODIES
    doc = dict(criterion="per body: min dev mean(min(p2pl^2,0.3^2)) (p2s>0.3 -> 0.3^2) among converged_strict & body shape ok "
                         "(max disp<=3, strain p99<=1%, no flipped non-sliver triangle); val not read",
               timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), variants={})
    for v in VARIANTS:
        sel = {}
        for b in BODY_IDS:
            R = candidates_dev(v, b)
            ok = [r for r in R if "error" not in r and r["converged_strict"] and r["shape_ok"]]
            if not ok:
                raise RuntimeError(f"{v} body {b}: 유효 후보 없음")
            best = min(ok, key=lambda r: r["dev"]["loss_trunc"])
            sel[str(b)] = dict(name=BODIES[b][0], cfg=best["cfg"], objective=best["objective"], key=best["key"], dev=best["dev"],
                               shape={k: best["shape"][k] for k in ("max_disp_mm", "strain_p99", "flipped_triangles")},
                               source=best.get("source", "Y5 grid"),
                               candidates=[dict(key=r["key"], dev_loss=r.get("dev", {}).get("loss_trunc"),
                                                conv=r.get("converged_strict"), shape_ok=r.get("shape_ok"),
                                                strain_p99=r.get("shape", {}).get("strain_p99"), error=r.get("error"))
                                           for r in sorted(R, key=lambda r: r.get("dev", {}).get("loss_trunc", 9))])
            print(f"[select] {v} {BODIES[b][0]}: {best['key']} dev_loss={best['dev']['loss_trunc']:.5f} "
                  f"rmse={best['dev']['rmse_p2pl']:.4f} ratio={best['dev']['ratio']:.4f} valid {len(ok)}/{len(R)}")
        doc["variants"][v] = sel
    (OUT / "selection.json").write_text(json.dumps(doc, indent=1, default=float))
    return doc


# ----------------------------------------------------------------------------- 조립·기록
def _load_V(v, b, s):
    """선택된 후보의 변형 정점. A·tukey 는 Y3 기록 실험(같은 cfg 재적합)에서, 나머지는 Y5 grid 캐시에서."""
    from expt import EXP_DIR
    if v == "A" and s["objective"] == "tukey":
        y3 = y3_selection()[b]
        assert y3["key"] == cfg_key(s["cfg"]), "A tukey 최적은 Y3 선택과 같아야 함"
        rec = json.loads((EXP_DIR / Y3_EXP / "record.json").read_text())
        D = np.load(EXP_DIR / Y3_EXP / "deformed_vertices.npz")
        db = _body(b)
        V = np.vstack([D[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        from segment import BODIES
        info = dict(rec["fit"]["per_body"][BODIES[b][0]], reused_from=Y3_EXP)
        return V, info
    z = np.load(SCR / v / str(b) / f"{s['key']}.npz")
    return z["V"], json.loads(str(z["info"]))


def brief(m):
    keys = ("product_all", "product_dev", "product_val", "rim_all", "rim_dev", "rim_val", "product_all_unfiltered",
            "product_val_unfiltered", "rim_all_unfiltered", "rim_val_unfiltered")
    return {k: dict(rmse=m[k].get("rmse_p2pl"), ratio=m[k]["ratio"], n_corr=m[k]["n_corr"]) for k in keys}


def assemble(v):
    _init_worker()
    from common import load_pcd
    from evaluate import metrics
    from expt import BODY_NAMES, EXP_DIR, record
    from nonrigid import shape_metrics
    from nonrigid_experiments import GEN_GAP, MAX_DISP, STRAIN_P99, bodies
    doc = json.loads((OUT / "selection.json").read_text())
    sel = {int(b): s for b, s in doc["variants"][v].items()}
    P = _W["P"][v]
    SETS = _W["SETS"]
    body_T = _W["body_T"][v]
    B = bodies()
    infos, shapes, conv, t_fit = {}, {}, True, 0.0
    for b, db in B.items():
        V, info = _load_V(v, b, sel[b])
        db.V = V
        nm = BODY_NAMES[b]
        shapes[nm] = shape_metrics(db)
        g = json.loads((Y3_OUT / "grid" / str(b) / f"{cfg_key(sel[b]['cfg'])}.json").read_text()) \
            if (v == "A" and sel[b]["objective"] == "tukey") else \
            json.loads((GRID / v / str(b) / f"{sel[b]['key']}.json").read_text())
        cs = bool(g["converged_strict"])
        infos[nm] = dict(info, model=sel[b]["cfg"], objective=sel[b]["objective"], converged_strict=cs)
        conv &= cs
        t_fit += float(info.get("time_s") or g.get("time_s") or 0.0)
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    valid = bool(shape_ok and conv)
    fit = dict(converged=bool(conv), time_s=t_fit, per_body=infos,
               convergence_rule="strict: final stage reached and disp_rms<1e-3 mm (tukey: d_max=0.5 stage; Y4 objectives: last stage)")
    extra = dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim,
                 shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP),
                 selection={BODY_NAMES[b]: dict(key=sel[b]["key"], cfg=sel[b]["cfg"], objective=sel[b]["objective"],
                                                dev=sel[b]["dev"], source=sel[b]["source"], candidates=sel[b]["candidates"])
                            for b in BODY_IDS},
                 pipeline=VARIANTS[v], grid_dir=str((GRID / v).relative_to(ROOT)),
                 validity="valid" if valid else "INVALID (shape consistency 또는 수렴 실패)")
    notes = "val 은 선택에 미사용. "
    if v == "B":
        Praw = load_pcd()
        Praw_c, _ = corrected_points(Praw, _W["LAB"])
        side = {}
        for nm, Px in (("guided_uncorrected", _W["P"]["A"]), ("raw_uncorrected", Praw), ("raw_corrected_same_delta", Praw_c)):
            side[nm] = brief(metrics(Px, SETS, body_T, scenes, BODY_NAMES)[0])
        ci = json.loads((EXP_DIR / Y1_RIGID / "record.json").read_text())["extra"]["correction"]
        extra.update(metrics_same_transform=side, correction=ci, correction_file=str((Y1_OUT / "correction_round1.npz").relative_to(ROOT)))
        notes += ("P = Y1 센서 모델 보정(dev 적합, 광선 방향 δ) 적용 guided 점. metrics_rawpcd = 보정 전 원본 점. "
                  "extra.metrics_same_transform 에 보정 전 guided/원본, 보정 원본 지표. ")
    if not valid:
        notes += "INVALID: shape consistency/수렴 실패. "
    title = (f"{'Y1 bias-corrected (dev fit) + ' if v == 'B' else ''}Rigid({VARIANTS[v]['rigid']}) + per-body (FFD3D cfg x objective) "
             f"selected on dev trunc-quadratic: " + ", ".join(f"{BODY_NAMES[b]}={sel[b]['key']}" for b in BODY_IDS))
    params = dict(pipeline=VARIANTS[v], body_models={BODY_NAMES[b]: dict(cfg=sel[b]["cfg"], objective=sel[b]["objective"]) for b in BODY_IDS},
                  candidate_cfgs="Y3 dev-selected cfg per body + N10 cfg (h5 b1 m100)", candidate_objectives=list(OBJECTIVES),
                  objective_defs=dict(tukey="Tukey 0.3 IRLS, schedule (0.75,15),(0.5,45) (N10/Y3)",
                                      **{"welsch_0.25": "Y4 Welsch c=0.25 GNC mu 16,8,4,2 (5 it) -> 1 (45 it), gate p2s<0.5",
                                         "gnctlss": "Y4 GNC-TLS c=0.3 mu 0.1..102 (2 it each, gate 0.75) -> smooth GNC-TLS mu=10 (45 it, gate 0.5)"}),
                  lam_0=LAM0, mu_p2p=MU, rigid_init=VARIANTS[v]["rigid"], fit_data="dev split only",
                  selection_criterion="per body min dev mean(min(p2pl^2,0.09)) (p2s>0.3 -> 0.09) among strict-converged & body-shape-ok",
                  solver_patch="SPD SuperLU MMD_AT_PLUS_A (exact direct), cached V0 basis (identical math)")
    hyp = ("Y3 body 별 모델 선택과 Y4 평가 일관 가중을 body 별로 함께 dev 선택하면 Y3/N10 대비 dev/val 개선"
           + (" + Y1 센서 편향 보정이 비강체의 편향 흡수를 줄인다" if v == "B" else ""))
    rec, R = record(VARIANTS[v]["exp_id"], "F007-round4-Y5", title, params, P, SETS, body_T, scenes, fit, hypothesis=hyp,
                    notes=notes.strip(), shape_ok=shape_ok, extra=extra, deformed={b: db.deformed_parts() for b, db in B.items()})
    print(f"   gap prod {gap:.3f} rim {gap_rim:.3f} valid={valid}")
    summ_f = OUT / "summary.json"
    S = json.loads(summ_f.read_text()) if summ_f.exists() else {}
    S[v] = dict(exp_id=VARIANTS[v]["exp_id"], pipeline=VARIANTS[v], converged=conv, shape_ok=shape_ok, valid=valid,
                pass_all=rec["pass_all"], gap=[gap, gap_rim], metrics=brief(rec["metrics"]), metrics_rawpcd=brief(rec["metrics_rawpcd"]),
                metrics_same_transform=extra.get("metrics_same_transform"),
                body_models={BODY_NAMES[b]: sel[b]["key"] for b in BODY_IDS},
                shape={k: {kk: s[kk] for kk in ("max_disp_mm", "strain_p99", "flipped_triangles")} for k, s in shapes.items()})
    summ_f.write_text(json.dumps(S, indent=1, ensure_ascii=False, default=float))
    return rec


# ----------------------------------------------------------------------------- 사후 진단 (val; 선택과 무관)
def posthoc():
    import csv
    rows = []
    for v in VARIANTS:
        for b in BODY_IDS:
            for r in candidates_dev(v, b):
                if "error" in r:
                    continue
                if r.get("source"):
                    vf = Y3_OUT / "grid" / str(b) / f"{cfg_key(r['cfg'])}.val.json"
                else:
                    vf = GRID / v / str(b) / f"{r['key']}.val.json"
                val = json.loads(vf.read_text()) if vf.exists() else {}
                rows.append(dict(variant=v, body=b, key=r["key"], conv=r["converged_strict"], shape_ok=r["shape_ok"],
                                 max_disp=r["shape"]["max_disp_mm"], strain_p99=r["shape"]["strain_p99"],
                                 flip=r["shape"]["flipped_triangles"], iters=r["iterations"], time_s=r["time_s"],
                                 dev_loss=r["dev"]["loss_trunc"], dev_rmse=r["dev"]["rmse_p2pl"], dev_ratio=r["dev"]["ratio"],
                                 val_loss=val.get("loss_trunc"), val_rmse=val.get("rmse_p2pl"), val_ratio=val.get("ratio")))
    with open(OUT / "grid_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"[posthoc] {len(rows)} rows -> grid_table.csv (val 은 사후 진단 전용)")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("grid", "all"):
        run_grid(int(os.environ.get("Y5_NPROC", "9")))
    if cmd == "grid_extra":
        run_grid(int(os.environ.get("Y5_NPROC", "5")), only_extra=True)
    if cmd in ("select", "all"):
        select()
    if cmd in ("assemble", "all"):
        for v in (sys.argv[2:] or list(VARIANTS)):
            assemble(v)
    if cmd in ("posthoc", "all"):
        posthoc()
