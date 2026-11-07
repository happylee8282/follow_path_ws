"""F007 round4 / Y3: body 별 비강체 모델 선택 (dev 전용 기준).

가설: body 마다 형상·크기·관측 밀도가 달라 (COVER_REAR 147 mm 판형, TEMPLE 134 mm 막대형, SPK 14x23 mm 소형 조립체)
      단일 전역 설정(N10: FFD3D h=5, lam_b=1, lam_m=100) 대신 body 별로 물리적으로 유효한 모델을 고르면
      잔차(특히 COVER_REAR/SPK 의 낮은 대응점 비율)가 줄어든다.
방법: body 별 후보 격자
        FFD3D  h ∈ {3,5,8,12} × lam_b ∈ {0.3,1,3} × lam_m ∈ {30,100,300}   (mu_p2p=0.05, schedule ((0.75,15),(0.5,45)))
        DeformationGraph spacing ∈ {5,10} × lam_rigid ∈ {300,1000,3000}, lam_rot=1 (mu_p2p=0.05, 같은 schedule)
      각 후보는 해당 body 의 dev 점(label==b ∧ valid ∧ split==0)만으로 적합.
      선택 기준: dev 절단 이차 손실 mean(min(p2pl², 0.3²)) (p2s>0.3 인 비대응점은 0.3², metrics_table 의 dev_목적함수와 동일)
      을 최소화하는 후보 — 단, 엄격 수렴(마지막 스케일에서 disp_rms<1e-3) ∧ body 형상 일관성
      (max disp<=3mm, strain p99<=1%, 정상 삼각형 반전 0) 을 만족하는 후보 중에서만. val 은 선택에 사용하지 않는다
      (val 지표는 grid/*.val.json 별도 파일에만 기록, 선택 코드는 읽지 않음 → 사후 진단 전용).
      선택된 body 별 모델을 재적합(결정적)해 하나의 실험으로 조립·기록한다 (nonrigid_experiments.run 은 body 별 lam_m/모델
      혼합을 지원하지 않으므로 run() 과 동일한 shape_ok/gap 판정을 이 스크립트에서 재현).
속도 패치(수학적으로 동일): nonrigid.spsolve → SPD 대칭 순서(MMD_AT_PLUS_A) SuperLU 직접해(상대오차 ~1e-13),
      FFD3D/DeformationGraph.displace(V0) 의 basis 를 객체별로 캐시. 다른 src 파일은 수정하지 않는다.

사용: SG_SERIES=v3 SG_PCD_FILTER=guided1.0 SG_RIGID_INIT=R12_piecewise_tukey_multistart python round4_Y3.py [grid|select|assemble|posthoc|all]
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

# v3/v4: guided1.0 필터 PCD (사용자 결정), v5: 신규 median7 PCD 원본, v6: E1 PCD 원본 (필터 없음)
_SER = os.environ.get("SG_SERIES")
assert (_SER in ("v3", "v4", "v8") and os.environ.get("SG_PCD_FILTER") == "guided1.0") or \
    (_SER in ("v5", "v6", "v7") and not os.environ.get("SG_PCD_FILTER")) or \
    (os.environ.get("SG_Y3_CANDIDATE") == "1" and os.environ.get("SG_PCD_FILTER", "").startswith("edge_")), \
    "v3/v4+guided1.0 또는 v5/v6(필터 없음) 또는 경계 전처리 후보(SG_Y3_CANDIDATE=1, SG_PCD_FILTER=edge_*) 환경 필요"
RIGID = os.environ.get("SG_RIGID_INIT", "R12_piecewise_tukey_multistart")
# 경계 전처리 후보 재적합(edge_harness.refit): 후보 PCD 로 다시 맞춘 강체 해(E_*_R12)에서 시작, 기준 선택(selection.json) 고정
assert RIGID == "R12_piecewise_tukey_multistart" or os.environ.get("SG_Y3_CANDIDATE") == "1"

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "f007_round4" / "Y3" if _SER == "v3" else ROOT / "results" / f"f007_{_SER}" / "Y3"
GRID = OUT / "grid"
SCHED = ((0.75, 15), (0.5, 45))
MU = 0.05
LAM0 = 1e-6
TAU = 0.3
CONV_DISP = 1e-3
BODY_IDS = (1, 2, 3, 4, 5)

FFD_H = (3, 5, 8, 12)
FFD_LB = (0.3, 1, 3)
FFD_LM = (30, 100, 300)
DG_S = (5, 10)
DG_LR = (300, 1000, 3000)
DG_LROT = 1.0


def candidates():
    c = [dict(model="ffd3d", h=h, lam_b=lb, lam_m=lm) for h, lb, lm in itertools.product(FFD_H, FFD_LB, FFD_LM)]
    c += [dict(model="dg", spacing=s, lam_rigid=lr, lam_rot=DG_LROT) for s, lr in itertools.product(DG_S, DG_LR)]
    return c


def cfg_key(cfg):
    if cfg["model"] == "rigid":  # 비강체 후보 대체안: R12 자세 그대로 (격자 후보 아님, 변형 결과 비교용)
        return "rigid"
    if cfg["model"] == "ffd3d":
        return f"ffd3d_h{cfg['h']}_b{cfg['lam_b']}_m{cfg['lam_m']}"
    return f"dg_s{cfg['spacing']}_r{cfg['lam_rigid']}_rot{cfg['lam_rot']}"


# ----------------------------------------------------------------------------- 속도 패치 (동일 수학)
def _patch():
    import nonrigid
    from scipy.sparse.linalg import splu

    def spsolve_spd(A, b):
        lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        return lu.solve(np.asarray(b, float))

    nonrigid.spsolve = spsolve_spd

    def ffd_displace(self, X, chunk=100000):
        c = getattr(self, "_y3_cache", None)
        if c is None or c[0] is not X:
            self._y3_cache = (X, self.basis(X))
        return self._y3_cache[1] @ self.u

    def dg_displace(self, X, chunk=100000):
        c = getattr(self, "_y3_cache", None)
        if c is None or c[0] is not X:
            self._y3_cache = (X, self.basis(X))
        return (self._y3_cache[1] @ self.x).reshape(-1, 3)

    nonrigid.FFD3D.displace = ffd_displace
    nonrigid.DeformationGraph.displace = dg_displace


# ----------------------------------------------------------------------------- 작업자
_W = {}


def _init_worker():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    _patch()
    from expt import EXP_DIR
    from rigid_experiments import DEV, LAB, P, PARTS, SETS, SPLIT, VALID
    Tz = np.load(EXP_DIR / RIGID / "transforms.npz")
    _W.update(P=P, PARTS=PARTS, DEV=DEV, LAB=LAB, VALID=VALID, SPLIT=SPLIT, SETS=SETS,
              body_T={b: Tz[f"T_WC_body{b}"] for b in BODY_IDS})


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
                loss_trunc=float(np.mean(np.where(inl, np.minimum(p2pl ** 2, TAU ** 2), TAU ** 2))),  # 선택 기준
                loss_trunc_p2pl_only=float(np.mean(np.minimum(p2pl ** 2, TAU ** 2))))


def strict_conv(info):
    f = info["history"][-1]
    return bool(f["d_max"] == SCHED[-1][0] and f["disp_rms"] < CONV_DISP)


def fit_body(b, cfg, return_V=False):
    from nonrigid import fit_dgraph, fit_ffd3d, shape_metrics
    from nonrigid_experiments import MAX_DISP, STRAIN_P99
    from scene import transform
    P, DEV, LAB = _W["P"], _W["DEV"], _W["LAB"]
    db = _body(b)
    X = transform(_W["body_T"][b], P[DEV[LAB[DEV] == b]])
    t0 = time.time()
    if cfg["model"] == "rigid":  # 변형 없음: strict_conv 판정을 통과하도록 마지막 스케일·이동 0 기록
        info = dict(converged=True, iterations=0, final={}, time_s=0.0, history=[dict(d_max=SCHED[-1][0], disp_rms=0.0)])
    elif cfg["model"] == "ffd3d":
        _, info = fit_ffd3d(db, X, cfg["h"], cfg["lam_b"], cfg["lam_m"], LAM0, d_schedule=SCHED, kernel="tukey", kparam=0.3,
                            conv_disp=CONV_DISP, mu_p2p=MU)
    else:
        _, info = fit_dgraph(db, X, cfg["spacing"], cfg["lam_rigid"], cfg["lam_rot"], LAM0, d_schedule=SCHED, kernel="tukey",
                             kparam=0.3, conv_disp=CONV_DISP, mu_p2p=MU)
    sm = shape_metrics(db)
    shape_ok = bool(sm["max_disp_mm"] <= MAX_DISP and sm["strain_p99"] <= STRAIN_P99 and sm["flipped_triangles"] == 0)
    sc = db.scene()
    dev = _stats(sc.closest(X))
    res = dict(body=b, cfg=cfg, key=cfg_key(cfg), dev=dev, shape=sm, shape_ok=shape_ok, converged_lib=bool(info["converged"]),
               converged_strict=strict_conv(info), iterations=info["iterations"], final=info["final"],
               time_s=time.time() - t0, n_dev=int(len(X)),
               n_params=int(info.get("n_ctrl", 0) * 3 or info.get("n_nodes", 0) * 6))
    # val: 사후 진단 전용 (선택 코드는 읽지 않음)
    SPLIT, VALID = _W["SPLIT"], _W["VALID"]
    vidx = np.nonzero((LAB == b) & VALID & (SPLIT == 1))[0]
    val = _stats(sc.closest(transform(_W["body_T"][b], P[vidx])))
    if return_V:
        return res, val, db.V.copy(), {k: v for k, v in info.items() if k != "history"}, info["history"]
    return res, val


def _grid_task(task):
    b, cfg = task
    d = GRID / str(b)
    f = d / f"{cfg_key(cfg)}.json"
    if f.exists():
        return json.loads(f.read_text())
    try:
        res, val = fit_body(b, cfg)
    except Exception as e:  # 실패도 기록 (선택에서 제외)
        res, val = dict(body=b, cfg=cfg, key=cfg_key(cfg), error=repr(e)), None
    d.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=1, default=float))
    if val is not None:
        (d / f"{cfg_key(cfg)}.val.json").write_text(json.dumps(val, indent=1, default=float))
    print(f"[grid] body{b} {cfg_key(cfg)} conv={res.get('converged_strict')} shape={res.get('shape_ok')} "
          f"dev_loss={res.get('dev', {}).get('loss_trunc', float('nan')):.5f} t={res.get('time_s', 0):.0f}s", flush=True)
    return res


def _cost(task):
    b, cfg = task
    size = {1: 4.0, 2: 2.0, 3: 2.0, 4: 0.3, 5: 0.3}[b]
    if cfg["model"] == "dg":
        return size * 0.5
    return size * {3: 30, 5: 8, 8: 2, 12: 1}[cfg["h"]]


def run_grid(nproc=7):
    tasks = [(b, c) for b in BODY_IDS for c in candidates()]
    tasks.sort(key=_cost, reverse=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(nproc, initializer=_init_worker) as pool:
        out = list(pool.imap_unordered(_grid_task, tasks))
    print(f"[grid] {len(out)} tasks in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------- 선택 (dev 전용)
def load_grid():
    """dev 결과만 읽는다 (*.val.json 제외)."""
    R = {}
    for b in BODY_IDS:
        R[b] = [json.loads(f.read_text()) for f in sorted((GRID / str(b)).glob("*.json")) if not f.name.endswith(".val.json")]
    return R


def select():
    from segment import BODIES
    R = load_grid()
    sel = {}
    for b in BODY_IDS:
        ok = [r for r in R[b] if "error" not in r and r["converged_strict"] and r["shape_ok"]]
        if not ok:
            raise RuntimeError(f"body {b}: 유효 후보 없음")
        best = min(ok, key=lambda r: r["dev"]["loss_trunc"])
        sel[b] = dict(name=BODIES[b][0], cfg=best["cfg"], key=best["key"], dev=best["dev"], shape=best["shape"],
                      n_candidates=len(R[b]), n_valid=len(ok),
                      n_invalid_conv=sum(1 for r in R[b] if "error" not in r and not r["converged_strict"]),
                      n_invalid_shape=sum(1 for r in R[b] if "error" not in r and not r["shape_ok"]),
                      n_error=sum(1 for r in R[b] if "error" in r))
        print(f"[select] {BODIES[b][0]}: {best['key']} dev_loss={best['dev']['loss_trunc']:.5f} "
              f"rmse={best['dev']['rmse_p2pl']:.4f} ratio={best['dev']['ratio']:.4f} valid {len(ok)}/{len(R[b])}")
    doc = dict(criterion="min dev mean(min(p2pl^2,0.3^2)), p2s>0.3 -> 0.3^2; among converged_strict & shape_ok (val not read)",
               timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), selection={str(b): v for b, v in sel.items()})
    (OUT / "selection.json").write_text(json.dumps(doc, indent=1, default=float))
    return sel


# ----------------------------------------------------------------------------- 조립·기록
CACHE = Path(os.environ["SG_Y3_REFIT_CACHE"]) if os.environ.get("SG_Y3_REFIT_CACHE") else OUT / "refit_cache"  # 후보별 분리


def _assemble_task(task):
    """선택된 cfg 재적합 (결정적). refit_cache 에 같은 cfg 의 재적합 결과가 있으면 그대로 사용."""
    b, cfg = task
    f = CACHE / f"{b}_{cfg_key(cfg)}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        return b, meta["res"], z["V"], meta["info"]
    res, val, V, info, hist = fit_body(b, cfg, return_V=True)
    return b, res, V, info


def refit_to_cache(b, key):
    """선택 전 사전 재적합(시간 절약용, 결과는 선택과 무관하게 동일 코드 경로). 사용: refit <b> <key>"""
    _init_worker()
    cfg = next(c for c in candidates() if cfg_key(c) == key)
    res, val, V, info, hist = fit_body(b, cfg, return_V=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / f"{b}_{key}.npz", V=V, meta=json.dumps(dict(res=res, info=info), default=float))
    print(f"[refit] body{b} {key} dev_loss={res['dev']['loss_trunc']:.6f} conv={res['converged_strict']} t={res['time_s']:.0f}s")


def assemble(exp_id="Y3_perbody_devsel_trunc", sel=None, nproc=5, hypothesis=None, note=""):
    _patch()
    from expt import BODY_NAMES, EXP_DIR, record
    from nonrigid_experiments import GEN_GAP, MAX_DISP, STRAIN_P99, bodies
    from evaluate import metrics
    from rigid_experiments import P, SETS
    if sel is None:
        doc = json.loads((OUT / "selection.json").read_text())
        sel = {int(b): v for b, v in doc["selection"].items()}
    Tz = np.load(EXP_DIR / RIGID / "transforms.npz")
    body_T = {b: Tz[f"T_WC_body{b}"] for b in BODY_IDS}
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(nproc, len(sel)), initializer=_init_worker) as pool:
        outs = pool.map(_assemble_task, [(b, sel[b]["cfg"]) for b in BODY_IDS])
    B = bodies()
    infos, shapes, conv, t_fit, repro = {}, {}, True, 0.0, {}
    for b, res, V, info in outs:
        B[b].V = V
        nm = BODY_NAMES[b]
        infos[nm] = dict(info, model=sel[b]["cfg"], converged_strict=res["converged_strict"])
        shapes[nm] = res["shape"]
        conv &= res["converged_strict"]
        t_fit += info["time_s"]
        repro[nm] = dict(grid_dev_loss=sel[b]["dev"]["loss_trunc"], refit_dev_loss=res["dev"]["loss_trunc"])
    scenes = {b: db.scene() for b, db in B.items()}
    m, _ = metrics(P, SETS, body_T, scenes, BODY_NAMES)
    gap = m["product_val"]["rmse_p2pl"] / m["product_dev"]["rmse_p2pl"]
    gap_rim = m["rim_val"]["rmse_p2pl"] / m["rim_dev"]["rmse_p2pl"]
    shape_ok = bool(all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
                        for s in shapes.values()) and gap <= GEN_GAP and gap_rim <= GEN_GAP)
    fit = dict(converged=bool(conv), time_s=t_fit, per_body=infos,
               convergence_rule="strict: last schedule stage d_max=0.5 reached and disp_rms<1e-3 mm")
    extra = dict(shape=shapes, generalization_gap_product=gap, generalization_gap_rim=gap_rim,
                 shape_limits=dict(max_disp=MAX_DISP, strain_p99=STRAIN_P99, gen_gap=GEN_GAP),
                 selection={BODY_NAMES[b]: dict(key=sel[b]["key"], cfg=sel[b]["cfg"], dev=sel[b]["dev"],
                                                n_valid=sel[b]["n_valid"], n_candidates=sel[b]["n_candidates"]) for b in BODY_IDS},
                 refit_reproducibility=repro, grid_dir=str(GRID.relative_to(ROOT)))
    title = "Rigid(R12) + per-body model selected on dev trunc-quadratic: " + ", ".join(
        f"{BODY_NAMES[b]}={sel[b]['key']}" for b in BODY_IDS)
    params = dict(model="per-body selection among FFD3D(h,lam_b,lam_m) / DeformationGraph(spacing,lam_rigid,lam_rot)",
                  body_models={BODY_NAMES[b]: sel[b]["cfg"] for b in BODY_IDS}, lam_0=LAM0, mu_p2p=MU, schedule=SCHED,
                  kernel="tukey", kparam=0.3, rigid_init=RIGID, fit_data="dev split only",
                  selection_criterion="min dev mean(min(p2pl^2,0.09)) (p2s>0.3 -> 0.09) among strict-converged & body-shape-ok",
                  grid=dict(ffd3d=dict(h=FFD_H, lam_b=FFD_LB, lam_m=FFD_LM), dg=dict(spacing=DG_S, lam_rigid=DG_LR, lam_rot=DG_LROT)),
                  solver_patch="SPD SuperLU MMD_AT_PLUS_A (exact direct), cached V0 basis (identical math)")
    hyp = hypothesis or ("body 별로 dev 절단 이차 손실 최소 모델(물리 유효 후보 중)을 고르면 전역 단일 설정(N10) 대비 "
                         "dev/val 모두 RMSE·대응점 비율이 개선된다")
    rec, R = record(exp_id, "F008/F007", title, params, P, SETS, body_T, scenes, fit, hypothesis=hyp,
                    notes=("val 은 선택에 미사용. " + note).strip(), shape_ok=shape_ok, extra=extra,
                    deformed={b: db.deformed_parts() for b, db in B.items()})
    print(f"   gap prod {gap:.3f} rim {gap_rim:.3f} | repro {repro}")
    return rec


# ----------------------------------------------------------------------------- 사후 진단 (val; 선택과 무관)
def posthoc():
    from segment import BODIES
    rows = []
    for b in BODY_IDS:
        for f in sorted((GRID / str(b)).glob("*.json")):
            if f.name.endswith(".val.json"):
                continue
            r = json.loads(f.read_text())
            if "error" in r:
                continue
            vf = f.with_name(f.stem + ".val.json")
            v = json.loads(vf.read_text()) if vf.exists() else {}
            rows.append(dict(body=BODIES[b][0], key=r["key"], conv=r["converged_strict"], shape_ok=r["shape_ok"],
                             max_disp=r["shape"]["max_disp_mm"], strain_p99=r["shape"]["strain_p99"],
                             flip=r["shape"]["flipped_triangles"], iters=r["iterations"], time_s=r["time_s"],
                             dev_loss=r["dev"]["loss_trunc"], dev_rmse=r["dev"]["rmse_p2pl"], dev_ratio=r["dev"]["ratio"],
                             val_loss=v.get("loss_trunc"), val_rmse=v.get("rmse_p2pl"), val_ratio=v.get("ratio")))
    import csv
    with open(OUT / "grid_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summ = {}
    from scipy.stats import spearmanr
    for nm in dict.fromkeys(r["body"] for r in rows):
        rr = [r for r in rows if r["body"] == nm and r["conv"] and r["shape_ok"]]
        dv = np.array([r["dev_loss"] for r in rr]); vv = np.array([r["val_loss"] for r in rr])
        i_dev, i_val = int(np.argmin(dv)), int(np.argmin(vv))
        summ[nm] = dict(n_valid=len(rr), spearman_dev_val=float(spearmanr(dv, vv)[0]),
                        dev_selected=rr[i_dev]["key"], dev_selected_val_loss=float(vv[i_dev]),
                        val_oracle=rr[i_val]["key"], val_oracle_val_loss=float(vv[i_val]),
                        note="사후 진단 전용 — val 은 선택에 사용하지 않음")
    (OUT / "posthoc_val_diagnostic.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(summ, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("grid", "all"):
        run_grid(int(os.environ.get("Y3_NPROC", "7")))
    if cmd in ("select", "all"):
        select()
    if cmd == "assemble_as":  # 사용: assemble_as <exp_id> [note]  (후보 PCD 재적합, 기준 selection 고정)
        assemble(exp_id=sys.argv[2], note=sys.argv[3] if len(sys.argv) > 3 else "")
    if cmd in ("assemble", "all"):
        assemble()
    if cmd in ("posthoc", "all"):
        posthoc()
    if cmd == "refit":
        refit_to_cache(int(sys.argv[2]), sys.argv[3])
