"""E1 후보 독립 반증 검증 (v4, 기준 입력 guided1.0). 기존 파일을 수정하지 않는다. 결과 JSON 은 인자로 받은 디렉터리(세션 scratchpad)에만 쓴다.

실행 (src 에서): SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python edge_verify_E1.py repro|diag|cv|jig <outdir>
  repro : 저장된 후보 PCD 재평가 (eval_fixed R12·Y3, eval_jig 양측·편측, eval_synth S0·SE·SEN·SENA empirical_lift), 재생성 일치, 이동 검사
  diag  : 게이트 라벨 구성(검증 전용 라벨 사용), 지그 이동점, eval_DB>4 이동점, S0 반사실(사양 그대로 / 실측 t_R 고정), 잡음 크기 스윕
  cv    : dev 그리드 선택·body 그룹 교차검증 재실행 (모듈 함수, 파일 쓰기 없음) + dev 구간 재계산 + 제약 없는/사양 그대로 선택 반사실
  jig   : 이동한 지그 점의 지그 CAD 잔차 (입력 대비)
검증 단계이므로 eval_* 배열을 '판정 확인' 용도로 읽는다(후보 알고리즘 경로에는 넣지 않는다).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

import edge_harness as eh
import edge_cand_E1 as E1

CFG = dict(h_min=1.0, mat_gate=True, v=(0.10, 1.25, 0.50), u=(0.10, 0.75, 0.35))
NAME = "edge_E1_h1_g1_vA10m125w050_uA10m075w035"
E1DIR = eh.OUTROOT / "E1"


def J(o):
    return E1._jsonable(o)


def dump(obj, outdir, name):
    p = Path(outdir) / name
    p.write_text(json.dumps(J(obj), ensure_ascii=False, indent=1, default=float))
    print("wrote", p)


def flat_diff(a, b, path=""):
    """두 중첩 dict 의 수치 최대 절대차."""
    worst = (0.0, "")
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b:
                w = flat_diff(a[k], b[k], f"{path}/{k}")
                if w[0] > worst[0]:
                    worst = w
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if np.isfinite(a) and np.isfinite(b):
            return (abs(float(a) - float(b)), path)
    return worst


# ============================================================================ repro
def stage_repro(outdir):
    t0 = time.time()
    D = eh._prep_load()
    inp = eh.get_inputs()
    z = np.load(eh.RESULTS / "f002_v4" / f"pcd_{NAME}.npz")
    Ps = z["P"]
    note = json.loads(str(z["note"]))
    rep = dict(file=f"results/f002_v4/pcd_{NAME}.npz", note_cfg=note.get("cfg"), note_cad_free=note.get("cad_free"),
               sha_ok=bool(str(z["source_sha256"]) == eh.PCD_SHA256))
    Pin = D["P_in"]
    disp = Ps - Pin
    nd = np.linalg.norm(disp, axis=1)
    rh = Pin / np.linalg.norm(Pin, axis=1, keepdims=True)
    along = (disp * rh).sum(1)
    perp = np.linalg.norm(disp - along[:, None] * rh, axis=1)
    rep["integrity"] = dict(shape_ok=bool(Ps.shape == Pin.shape), finite=bool(np.isfinite(Ps).all()), n_points=int(len(Ps)),
                            n_moved_gt_1e6=int((nd > 1e-6).sum()), n_moved_gt_1um=int((nd > 1e-3).sum()),
                            max_disp=float(nd.max()), min_along=float(along.min()), max_perp=float(perp.max()),
                            meta_max_move=note.get("max_move_mm"), meta_n_moved_gt_1um=note.get("n_moved_gt_1um"))
    # 재생성
    M = E1.maps(inp)
    Pr, tp, dp, G = E1.apply_points(inp, M, CFG)
    moved = tp > 1e-6
    rep["regen"] = dict(max_abs_diff_vs_saved=float(np.abs(Pr - Ps).max()), n_moved=int(moved.sum()),
                        max_t=float(tp.max()), max_d_moved=float(dp[moved].max()),
                        n_moved_d_gt4=int((moved & ~(dp <= 4.0)).sum()), min_t=float(tp.min()),
                        otsu=dict((k, v) for k, v in M["otsu"].items() if k not in ("hist", "edges")))
    print("regen", rep["regen"]["max_abs_diff_vs_saved"], time.time() - t0)
    fin = json.loads((E1DIR / "final.json").read_text())
    # 고정 자세
    for model in ("R12", "Y3"):
        o = eh.eval_fixed(Ps, model)
        rep[f"fixed_{model}"] = o
        rep[f"fixed_{model}_maxdiff_vs_report"] = flat_diff(o, fin[f"fixed_{model}"])
        print(model, rep[f"fixed_{model}_maxdiff_vs_report"], time.time() - t0)
    # 지그
    rep["jig_two_sided"] = eh.eval_jig(Ps, one_sided=False)
    rep["jig_one_sided"] = eh.eval_jig(Ps, one_sided=True)["verdict"]
    rep["jig_maxdiff_vs_report"] = flat_diff(rep["jig_two_sided"], fin["jig"])
    print("jig", rep["jig_two_sided"]["verdict"], time.time() - t0)
    # 합성 (CRIT_V2 empirical_lift; S0 필수, 나머지 보고)
    syn = eh.eval_synth(lambda Zm, ii: E1.algorithm(Zm, ii, CFG), conds=("S0", "SE", "SEN", "SENA"),
                        cand_class="empirical_lift")
    cm = eh.CRIT_V2["common"]
    sv = dict(verdict=syn["verdict"])
    for c in ("S0", "SE", "SEN", "SENA"):
        b = syn[c]["product"]["band"]
        sv[c] = dict(moves=syn[c]["moves"], band_in=b["input"]["rms"], band_cand=b["cand"]["rms"],
                     band_ratio=b["cand"]["rms"] / max(b["input"]["rms"], 1e-12), nonharm=eh._nonharm(syn, c, cm),
                     rim_band_in=syn[c]["rim"]["band"]["input"]["rms"], rim_band_cand=syn[c]["rim"]["band"]["cand"]["rms"])
    sv["S0_SEN_maxdiff_vs_report"] = flat_diff({k: syn[k] for k in ("S0", "SEN")}, {k: fin["synth"][k] for k in ("S0", "SEN")})
    rep["synth"] = sv
    print("synth", json.dumps(J(sv["verdict"])), time.time() - t0)
    rep["secs"] = time.time() - t0
    dump(rep, outdir, "verify_E1_repro.json")


# ============================================================================ diag
def _gate_dirs(M, h_min, tR):
    """방향별 게이트 통과 앞면 마스크와 j(배경) 이동 방향."""
    out = []
    R = M["R"]
    for (di, dj), (s, h) in M["steps"].items():
        ok = s & (h >= h_min)
        Rj = E1._shift(R, di, dj, np.nan)
        okm = ok & (R >= tR) & (Rj < tR)
        out.append(((di, dj), ok, okm))
    return out


def stage_diag(outdir):
    t0 = time.time()
    D = eh._prep_load()
    inp = eh.get_inputs()
    LAB, SPL = D["eval_LAB"], D["eval_SPL"]
    M = E1.maps(inp)
    rep = {}
    # (1) 실측 게이트 통과 앞면의 (앞면 라벨, 배경 라벨) 구성
    comp = {}
    for (di, dj), ok, okm in _gate_dirs(M, CFG["h_min"], M["tR"]):
        Lb = E1._shift(LAB, di, dj, -9)
        for tag, m in (("gated", okm), ("all_steps_hmin", ok)):
            for lf, lb in zip(LAB[m], Lb[m]):
                key = f"{tag}|front{'P' if lf >= 1 else ('J' if lf == 0 else str(lf))}->back{'P' if lb >= 1 else ('J' if lb == 0 else str(lb))}"
                comp[key] = comp.get(key, 0) + 1
    rep["real_gate_label_pairs"] = dict(sorted(comp.items()))
    # (2) 이동점 라벨·split·eval_DB, 지그 이동점 위치
    Pr, tp, dp, G = E1.apply_points(inp, M, CFG)
    moved = tp > 1e-6
    r, c = inp["row"], inp["col"]
    lab = LAB[r, c]
    spl = SPL[r, c]
    db = D["eval_DB"][r, c]
    Ed = D["eval_Edist"][r, c]
    rep["moved_by_label_split"] = {f"lab{int(l)}_split{int(s)}": int((moved & (lab == l) & (spl == s)).sum())
                                   for l in np.unique(lab[moved]) for s in np.unique(spl[moved])}
    mj = moved & (lab == 0)
    # 최근접 F 픽셀의 라벨
    nnlab = np.full(lab.shape, -9)
    for gi, g in enumerate(("v", "u")):
        F = G["F"][g]
        if not F.any():
            continue
        _, idx = ndimage.distance_transform_edt(~F, sampling=M["samp"], return_indices=True)
        sel = moved & (G["grp"][r, c] == gi)
        nnlab[sel] = LAB[idx[0][r[sel], c[sel]], idx[1][r[sel], c[sel]]]
    rep["jig_moved"] = dict(n=int(mj.sum()), mean_t=float(tp[mj].mean()), max_t=float(tp[mj].max()),
                            nearest_F_label={str(int(l)): int((mj & (nnlab == l)).sum()) for l in np.unique(nnlab[mj])},
                            in_jig_edge_band_lt2mm=int((mj & (Ed < eh.BAND_MM)).sum()),
                            near_edge_le_0p41mm=int((mj & (Ed <= 1.5 * D["pixel_mm"] + 0.1)).sum()))
    prod_moved = moved & (lab >= 1)
    rep["product_moved_nearest_F_label"] = {str(int(l)): int((prod_moved & (nnlab == l)).sum()) for l in np.unique(nnlab[prod_moved])}
    m4 = moved & (db > 4.0)
    rep["moved_evalDB_gt4"] = dict(n=int(m4.sum()), by_label_split={f"lab{int(l)}_split{int(s)}": int((m4 & (lab == l) & (spl == s)).sum())
                                                                 for l in np.unique(lab[m4]) for s in np.unique(spl[m4])},
                                   max_t=float(tp[m4].max()) if m4.any() else 0.0, max_d_alg=float(dp[m4].max()) if m4.any() else 0.0)
    # 0–0.5 mm (알고리즘 거리) 이동: 설계상 E2 몫(E1 비접촉) 구간
    for lo, hi in ((0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0)):
        m = moved & (dp >= lo) & (dp < hi)
        rep[f"moves_dalg_{lo}-{hi}"] = dict(n=int(m.sum()), mean_t=float(tp[m].mean()) if m.any() else 0.0,
                                            max_t=float(tp[m].max()) if m.any() else 0.0,
                                            n_product=int((m & (lab >= 1)).sum()))
    print("diag real done", time.time() - t0)
    # (3) S0 반사실
    syn = eh.Synth(5)
    Z0 = syn.measure("S0")
    inp0 = dict(inp, Zraw=Z0, Zin=Z0, VALID=syn.M.copy(), P_raw=None, P_in=None)
    cos = D["eval_COS"]
    prod = syn.M & (LAB >= 1) & (D["eval_LR"] == LAB) & D["VALID"]
    band = prod & (D["eval_DB"] < eh.BAND_MM)

    def s0_eval(Zm, Ze, Ztrue):
        e_in = (Zm - Ztrue) * D["RAYN"] * cos
        e_ca = (Ze - Ztrue) * D["RAYN"] * cos
        dz = np.abs(Ze - Zm)
        rms = lambda e, m: float(np.sqrt(np.nanmean(e[m] ** 2)))
        return dict(max_move=float(np.nanmax(dz)), frac_moved_gt_1um=float(np.nanmean(dz > 1e-3)),
                    n_moved_px=int(np.nansum(dz > 1e-6)),
                    band_in=rms(e_in, band & np.isfinite(e_ca)), band_cand=rms(e_ca, band & np.isfinite(e_ca)),
                    n_moved_product_band=int(np.nansum((dz > 1e-6) & band)))

    s0 = {}
    old = E1.R_NOISE_MIN
    try:
        E1.R_NOISE_MIN = 0.0   # 사양 그대로(전역 잡음 검사 없음) — 메모리 안 반사실, 파일 수정 아님
        M0 = E1.maps(inp0)
        G0 = E1.gate(M0, CFG["h_min"], True)
        Ze = E1.algorithm(Z0, inp0, CFG, M=M0)
        s0["spec_literal"] = dict(tR=M0["tR"], material_defined=M0["otsu"]["material_defined"], nF_v=G0["nF_v"], nF_u=G0["nF_u"],
                                  n_elig=G0["n_elig"], **s0_eval(Z0, Ze, syn.Ztrue))
        comp0 = {}
        for (di, dj), ok, okm in _gate_dirs(M0, CFG["h_min"], M0["tR"]):
            Lb = E1._shift(LAB, di, dj, -9)
            for lf, lb in zip(LAB[okm], Lb[okm]):
                key = f"front{'P' if lf >= 1 else ('J' if lf == 0 else str(lf))}->back{'P' if lb >= 1 else ('J' if lb == 0 else str(lb))}"
                comp0[key] = comp0.get(key, 0) + 1
        s0["spec_literal"]["gate_label_pairs"] = comp0
        for h in (2.0,):
            Gh = E1.gate(M0, h, True)
            s0[f"spec_literal_h{int(h)}"] = dict(nF_v=Gh["nF_v"], nF_u=Gh["nF_u"], n_elig=Gh["n_elig"])
    finally:
        E1.R_NOISE_MIN = old
    # 실측 t_R 고정 (형상만으로 게이트가 열리는지)
    M0r = E1.maps(inp0)
    M0r["tR"] = M["tR"]
    G0r = E1.gate(M0r, CFG["h_min"], True)
    Zer = E1.algorithm(Z0, inp0, CFG, M=M0r)
    s0["real_tR_frozen"] = dict(tR=M["tR"], nF_v=G0r["nF_v"], nF_u=G0r["nF_u"], n_elig=G0r["n_elig"], **s0_eval(Z0, Zer, syn.Ztrue))
    comp0 = {}
    for (di, dj), ok, okm in _gate_dirs(M0r, CFG["h_min"], M["tR"]):
        Lb = E1._shift(LAB, di, dj, -9)
        for lf, lb in zip(LAB[okm], Lb[okm]):
            key = f"front{'P' if lf >= 1 else ('J' if lf == 0 else str(lf))}->back{'P' if lb >= 1 else ('J' if lb == 0 else str(lb))}"
            comp0[key] = comp0.get(key, 0) + 1
    s0["real_tR_frozen"]["gate_label_pairs"] = comp0
    # S0 R̂ 분포 at 실측 게이트 통과 앞면 위치와 같은 성격 — 앞면 단차 픽셀의 S0 R̂ 분위수
    st_any = np.zeros(Z0.shape, bool)
    for (di, dj), (s, h) in M0r["steps"].items():
        st_any |= s & (h >= CFG["h_min"])
    Rf = M0r["R"][st_any & np.isfinite(M0r["R"])]
    s0["S0_front_step_Rhat_quantiles_um"] = {f"p{q}": float(np.percentile(Rf, q) * 1e3) for q in (10, 25, 50, 75, 90)}
    s0["S0_front_step_frac_ge_real_tR"] = float(np.mean(Rf >= M["tR"]))
    rep["S0_counterfactual"] = s0
    print("diag S0 done", time.time() - t0)
    # (4) 잡음 크기 스윕: 참(융기 없음) + α·잡음 (평활 없음). α=0 이 S0.
    sweep = {}
    for a in (0.0, 0.03, 0.1, 0.2, 0.3, 0.5, 1.0):
        Zm = syn.Ztrue + a * syn.noise_z
        Zm = np.where(syn.M, Zm, np.nan)
        ia = dict(inp, Zraw=Zm, Zin=Zm, VALID=syn.M.copy(), P_raw=None, P_in=None)
        Ma = E1.maps(ia)
        Ze = E1.algorithm(Zm, ia, CFG, M=Ma)
        ev = s0_eval(Zm, Ze, syn.Ztrue)
        sweep[f"a{a:g}"] = dict(material_defined=Ma["otsu"]["material_defined"], geo_smooth_um=Ma["otsu"]["geo_mean_smooth_mm"] * 1e3,
                                tR_um=(Ma["tR"] * 1e3 if np.isfinite(Ma["tR"]) else None), **ev)
        print("sweep", a, sweep[f"a{a:g}"], time.time() - t0)
    rep["noise_sweep_no_blur"] = sweep
    rep["secs"] = time.time() - t0
    dump(rep, outdir, "verify_E1_diag.json")


# ============================================================================ cv
def stage_cv(outdir):
    t0 = time.time()
    D = eh._prep_load()
    inp = eh.get_inputs()
    M = E1.maps(inp)
    syn = eh.Synth(5)
    Z0 = syn.measure("S0")
    M0 = E1.maps(dict(inp, Zraw=Z0, Zin=Z0, VALID=syn.M.copy(), P_raw=None, P_in=None))
    adm = E1.s0_admissible(M0)
    ev = E1.Evaluator("R12")
    L0 = ev.loss(ev.R0["p2pl"], ev.R0["p2s"])
    cache = {}

    def exact(cfg):
        nm = E1.cfg_name(cfg)
        if nm not in cache:
            P, tp, dp, G = E1.apply_points(inp, M, cfg)
            R = ev.resid(P)
            cache[nm] = ev.loss(R["p2pl"], R["p2s"])
        return cache[nm]

    rep = dict(adm=adm)
    dev = ev.split == 0
    fg = E1.fast_grid(ev, M, dev, adm=adm)
    conf = [dict(name=c["name"], approx=c["approx_loss"], exact=float(exact(c["cfg"])[dev].mean())) for c in fg["top"]]
    rep["main"] = dict(base=fg["base_loss"], confirm=conf, selected=min(conf, key=lambda r: r["exact"])["name"])
    # 제약 없는(게이트 끔 허용) 선택의 정확 dev 손실 — 비교용
    fgu = E1.fast_grid(ev, M, dev, adm=None)
    uconf = [dict(name=c["name"], approx=c["approx_loss"], exact=float(exact(c["cfg"])[dev].mean())) for c in fgu["top"]]
    rep["unconstrained"] = dict(confirm=uconf, selected=min(uconf, key=lambda r: r["exact"])["name"])
    # 사양 그대로(전역 잡음 검사 없음)의 S0 허용 집합 — 반사실
    old = E1.R_NOISE_MIN
    try:
        E1.R_NOISE_MIN = 0.0
        M0s = E1.maps(dict(inp, Zraw=Z0, Zin=Z0, VALID=syn.M.copy(), P_raw=None, P_in=None))
        adm_s = E1.s0_admissible(M0s)
    finally:
        E1.R_NOISE_MIN = old
    fgs = E1.fast_grid(ev, M, dev, adm=adm_s)
    rep["spec_literal_adm"] = adm_s
    rep["spec_literal_constrained_top"] = [(c["name"], c["approx_loss"]) for c in fgs["top"]]
    print("main", rep["main"]["selected"], time.time() - t0)
    folds = {}
    for k, bodies in E1.GROUPS.items():
        others = tuple(b for g, bs in E1.GROUPS.items() if g != k for b in bs)
        tr, te = ev.group_mask(others), ev.group_mask(bodies)
        f = E1.fast_grid(ev, M, tr, adm=adm)
        cf = [dict(name=c["name"], cfg=c["cfg"], exact_train=float(exact(c["cfg"])[tr].mean())) for c in f["top"]]
        b = min(cf, key=lambda r: r["exact_train"])
        L = exact(b["cfg"])
        folds[k] = dict(cfg=b["name"], held_in=float(L0[te].mean()), held_cand=float(L[te].mean()),
                        held_rel=float(L[te].mean() / L0[te].mean() - 1), n_held=int(te.sum()),
                        # 반증용: 빠진 그룹의 val(보고 전용, 선택에는 안 씀)
                        held_val_rel=float(L[ev.group_mask(bodies, 1)].mean() / L0[ev.group_mask(bodies, 1)].mean() - 1))
        print(k, folds[k], time.time() - t0)
    rep["folds"] = folds
    # 선택 cfg dev/val 구간 (eval_DB) 재계산
    Lsel = exact(CFG)
    P, tp, dp, G = E1.apply_points(inp, M, CFG)
    R = ev.resid(P)
    bins = {}
    for sp in (0, 1):
        for lo, hi in zip(eh.DBINS[:-1], eh.DBINS[1:]):
            m = (ev.split == sp) & (ev.db >= lo) & (ev.db < hi)
            a, b = eh._fstats(ev.R0["p2pl"], ev.R0["p2s"], m), eh._fstats(R["p2pl"], R["p2s"], m)
            bins[f"split{sp}|d{lo:g}-{hi:g}"] = dict(in_rmse=a["rmse"], cand_rmse=b["rmse"], d_rmse=b["rmse"] - a["rmse"],
                                                      in_loss=a["loss_trunc"], cand_loss=b["loss_trunc"], n=a["n"])
    rep["bins"] = bins
    # 그리드 경계 확인: A 를 그리드 밖(0.12, 0.14)으로 늘렸을 때 dev 빠른 근사 (보고용 — 선택 변경 아님)
    G1 = E1.gate(M, CFG["h_min"], True)
    rc = ev.rc
    d, grp, el = G1["d"][rc], G1["grp"][rc], G1["elig"][rc]
    cs = M["cos"][rc]
    p2pl, p2s = ev.R0["p2pl"], ev.R0["p2s"]
    tang2 = np.maximum(p2s ** 2 - p2pl ** 2, 0.0)
    ext = {}
    for A in (0.08, 0.10, 0.12, 0.14, 0.16):
        tot = 0.0
        for gi, (Ag, mu, w) in ((0, (A, 1.25, 0.5)), (1, (A, 0.75, 0.35))):
            m = dev & el & (grp == gi)
            dup = Ag * np.exp(-0.5 * ((d[m] - mu) / w) ** 2)
            t = np.clip(dup / cs[m], 0, E1.T_MAX)
            pl2 = p2pl[m] - t * cs[m]
            s2 = np.sqrt(tang2[m] + pl2 ** 2)
            tot += float((ev.loss(pl2, s2) - L0[m]).sum())
        ext[f"A{A:g}"] = tot / int(dev.sum()) + float(L0[dev].mean())
    rep["fast_dev_loss_vs_A_outside_grid"] = ext
    rep["secs"] = time.time() - t0
    dump(rep, outdir, "verify_E1_cv.json")


# ============================================================================ jig (지그 이동점의 지그 CAD 잔차, 검증 전용)
def stage_jig(outdir):
    from cad_io import load_cached
    from evaluate import load_sets
    from scene import CAD_CACHE, CadScene, transform
    D = eh._prep_load()
    S = load_sets()
    z = np.load(eh.RESULTS / "f002_v4" / f"pcd_{NAME}.npz")
    Ps, Pin = z["P"], D["P_in"]
    moved = np.linalg.norm(Ps - Pin, axis=1) > 1e-6
    SJ = CadScene(load_cached(CAD_CACHE), groups=("jig",))
    jm = np.nonzero((S["label"] == 0) & moved)[0]
    jv = np.nonzero((S["label"] == 0) & moved & S["valid"])[0]
    out = dict(n_jig_moved=int(len(jm)), n_jig_moved_valid=int(len(jv)))
    for tag, PP in (("input", Pin), ("cand", Ps)):
        q = SJ.closest(transform(S["T_jig"], PP[jv]))
        inl = q["dist"] <= eh.TAU
        out[tag] = dict(mean_p2pl_inl=float(q["p2pl"][inl].mean()), rms_p2pl_inl=float(np.sqrt(np.mean(q["p2pl"][inl] ** 2))),
                        ratio=float(inl.mean()), loss=float(np.mean(np.where(inl, np.minimum(q["p2pl"] ** 2, eh.TAU ** 2), eh.TAU ** 2))))
    r, c = D["row"][jv], D["col"][jv]
    Ed, top = D["eval_Edist"][r, c], D["eval_top_cad"][r, c]
    out["moved_valid_near_edge"] = int((Ed <= 1.5 * D["pixel_mm"] + 0.1).sum())
    out["moved_valid_near_edge_top"] = int(((Ed <= 1.5 * D["pixel_mm"] + 0.1) & top).sum())
    print(json.dumps(out, indent=1))
    dump(out, outdir, "verify_E1_jig.json")


if __name__ == "__main__":
    {"repro": stage_repro, "diag": stage_diag, "cv": stage_cv, "jig": stage_jig}[sys.argv[1]](sys.argv[2])
