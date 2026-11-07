"""F006: 반복 실험 이력·시각화·최종 산출물.

- index.jsonl 의 모든 실험(실패/디버그 포함) 표와 RMSE/비율 추이 (목표선 포함)
- 비강체 실험의 형상 일관성 v2 재판정 (저장된 변형 정점으로, 동일 기준)
- 정합 전후 중첩 단면, 잔차 색상맵(최선 강체/비강체), 부위별 오차, 변형장(dy) 지도, 잔차 스케일 분해
출력: results/f006/*, results/f006/summary.json
"""
from __future__ import annotations

import json
import shutil

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, SERIES, rdir, save_json  # noqa: E402
from evaluate import RATIO_TARGET, RMSE_TARGET  # noqa: E402
from expt import BODY_NAMES, EXP_DIR  # noqa: E402
from nonrigid import shape_metrics  # noqa: E402
from nonrigid_experiments import GEN_GAP, MAX_DISP, STRAIN_P99, bodies  # noqa: E402
from rigid_experiments import BSC, LAB, P, PARTS, VALID  # noqa: E402
from scene import transform  # noqa: E402

OUT = rdir("f006")
OUT.mkdir(parents=True, exist_ok=True)
KEYS = ("product_all", "product_val", "rim_all", "rim_val")


def load_index():
    recs = {}
    order = []
    for line in open(EXP_DIR / "index.jsonl"):
        r = json.loads(line)
        if r["exp_id"] not in recs:
            order.append(r["exp_id"])
        recs[r["exp_id"]] = r
    return [recs[k] for k in order]


def shape_v2(exp_id, B):
    f = EXP_DIR / exp_id / "deformed_vertices.npz"
    if not f.exists():
        return None
    D = np.load(f)
    rec = json.loads((EXP_DIR / exp_id / "record.json").read_text())
    out = {}
    for b, db in B.items():
        db.V = np.vstack([D[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        out[BODY_NAMES[b]] = shape_metrics(db)
        db.V = db.V0.copy()
    gap = rec["metrics"]["product_val"]["rmse_p2pl"] / rec["metrics"]["product_dev"]["rmse_p2pl"]
    gap_r = rec["metrics"]["rim_val"]["rmse_p2pl"] / rec["metrics"]["rim_dev"]["rmse_p2pl"]
    ok = all(s["max_disp_mm"] <= MAX_DISP and s["strain_p99"] <= STRAIN_P99 and s["flipped_triangles"] == 0
             for s in out.values()) and gap <= GEN_GAP and gap_r <= GEN_GAP
    return dict(per_body=out, gap_product=gap, gap_rim=gap_r, ok=bool(ok))


PASS_KEYS = KEYS + tuple(k + "_unfiltered" for k in KEYS)  # v2: 센서 필터 적용/미적용 모두 충족해야 합격


def passes(m, converged, shape_ok):
    ok = all(m[k].get("rmse_p2pl", 9) <= RMSE_TARGET and m[k]["ratio"] >= RATIO_TARGET and m[k]["n_corr"] >= 500 for k in PASS_KEYS)
    return bool(ok and converged and shape_ok)


def dev_objective(exp_id, tau=0.3):
    """선정 기준(v2): dev 분할 제품점의 절단 제곱 손실 mean(min(p2pl², τ²)) — val 은 선정에 쓰지 않는다."""
    R = np.load(EXP_DIR / exp_id / "residuals.npz")
    split = np.load(rdir("f002") / "eval_sets.npz")["split"][R["idx"]]
    m = split == 0
    e2 = np.where(R["p2s"][m] <= tau, R["p2pl"][m].astype(float) ** 2, tau ** 2)
    return float(np.mean(e2))


def section_plot(best_rigid, best_nr, path):
    """정합 전(초기 정렬) / 후(최선 강체, 최선 비강체) 단면 중첩."""
    T_init = np.load(rdir("f003") / "T_init_J.npy")
    Tr = np.load(EXP_DIR / best_rigid / "transforms.npz")
    Tn = np.load(EXP_DIR / best_nr / "transforms.npz") if best_nr else None
    Dn = np.load(EXP_DIR / best_nr / "deformed_vertices.npz") if best_nr else None
    B = bodies()
    cfg = [(3, 2, 0.0, 0, "TEMPLE_R slice Z_W=0", (36, 58)), (2, 2, 40.0, 0, "TEMPLE_L slice Z_W=40", (-58, -36)),
           (1, 0, -30.0, 2, "COVER_REAR slice X_W=-30", (-90, -70)), (3, 0, 47.0, 2, "TEMPLE_R slice X_W=47 (long.)", (-52, 60))]
    fig, ax = plt.subplots(len(cfg), 1, figsize=(16, 4.2 * len(cfg)))

    def slice_mesh(V, T, axis, val):
        a = V[T][:, :, axis] - val
        s = np.sign(a); m = (s.min(1) < 0) & (s.max(1) > 0)
        segs = []
        for tri, aa in zip(V[T][m], a[m]):
            pts = [tri[i] + aa[i] / (aa[i] - aa[j]) * (tri[j] - tri[i]) for i, j in [(0, 1), (1, 2), (2, 0)] if aa[i] * aa[j] < 0]
            if len(pts) == 2:
                segs.append(pts)
        return np.array(segs)

    for a, (b, axis, val, hor, title, xl) in zip(ax, cfg):
        db = B[b]
        for V, col, lab in [(db.V0, "0.3", "CAD original")] + (
                [(np.vstack([Dn[f"V_body{b}_part{k}"] for k in range(len(db.parts))]), "C2", "CAD non-rigid corrected")] if Dn is not None else []):
            S = slice_mesh(V, db.T, axis, val)
            for k, s in enumerate(S):
                a.plot(s[:, hor], s[:, 1], color=col, lw=0.8, label=lab if k == 0 else None)
        m = (LAB == b) & VALID
        for T, col, lab in [(T_init, "C1", "PCD @ initial alignment"), (Tr[f"T_WC_body{b}"], "C0", f"PCD @ {best_rigid}")] + (
                [(Tn[f"T_WC_body{b}"], "C3", f"PCD @ {best_nr}")] if Tn is not None else []):
            X = transform(T, P[m])
            s = np.abs(X[:, axis] - val) < 0.12
            a.scatter(X[s, hor], X[s, 1], s=2, c=col, label=lab)
        a.set_xlim(xl); a.set_title(title); a.legend(fontsize=8, loc="best"); a.set_aspect("equal", adjustable="datalim")
        a.set_xlabel(("X_W" if hor == 0 else "Z_W") + " (mm)"); a.set_ylabel("Y_W (mm)")
    plt.tight_layout(); plt.savefig(path, dpi=75); plt.close()


def dy_map(best_nr, path):
    D = np.load(EXP_DIR / best_nr / "deformed_vertices.npz")
    B = bodies()
    fig, ax = plt.subplots(1, 2, figsize=(22, 11))
    for b, db in B.items():
        V = np.vstack([D[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
        d = V - db.V0
        sub = slice(None, None, max(1, len(V) // 40000))
        s0 = ax[0].scatter(db.V0[sub, 0], db.V0[sub, 2], c=d[sub, 1], s=0.2, cmap="seismic", vmin=-0.5, vmax=0.5)
        s1 = ax[1].scatter(db.V0[sub, 0], db.V0[sub, 2], c=np.linalg.norm(d[sub], axis=1), s=0.2, cmap="viridis", vmin=0, vmax=0.6)
    plt.colorbar(s0, ax=ax[0], label="non-rigid dy (mm, + = up)"); plt.colorbar(s1, ax=ax[1], label="|displacement| (mm)")
    for a, t in zip(ax, ["non-rigid correction: vertical component (dy)", "non-rigid correction magnitude"]):
        a.set_aspect("equal"); a.set_title(f"{best_nr}: {t}"); a.set_xlabel("X_W"); a.set_ylabel("Z_W")
    plt.tight_layout(); plt.savefig(path, dpi=70); plt.close()


def main():
    rows = load_index()
    B = bodies()
    summary = []
    for r in rows:
        rec = json.loads((EXP_DIR / r["exp_id"] / "record.json").read_text())
        m = rec["metrics"]
        nr = r["exp_id"][0] in "NDC" or r["exp_id"].startswith(("REPRO_D", "REPRO_N"))
        sv2 = shape_v2(r["exp_id"], B) if nr else None
        shape_ok = sv2["ok"] if sv2 else bool(r["shape_consistency"])
        summary.append(dict(exp_id=r["exp_id"], algorithm=r["algorithm"], converged=r["converged"], shape_ok_v2=shape_ok,
                            pass_v2=passes(m, r["converged"], shape_ok), runtime_fit_s=r.get("runtime_fit_s"),
                            debug=r["exp_id"].startswith("N_test"), repro=r["exp_id"].startswith("REPRO_"),
                            dev_objective=dev_objective(r["exp_id"]),
                            **{k: dict(rmse=m[k].get("rmse_p2pl"), ratio=m[k]["ratio"], n_corr=m[k]["n_corr"],
                                       mae=m[k].get("mae_p2pl"), max_p2s_all=m[k].get("max_p2s_all")) for k in PASS_KEYS},
                            shape_v2=sv2))
    main_rows = [s for s in summary if not s["debug"] and not s["repro"]]  # 재현 실험은 원 실험과 동일 → 선정/추이 제외
    rigid = [s for s in main_rows if s["exp_id"][0] in "RP"]
    nonrigid_ok = [s for s in main_rows if s["exp_id"][0] in "NDC" and s["shape_ok_v2"] and s["converged"]]
    nonrigid_all = [s for s in main_rows if s["exp_id"][0] in "NDC"]
    # 선정 규칙(v2): 수렴(+비강체는 형상 일관성) 충족 후보 중 dev 목적함수 최소. val 은 보고·과적합 점검 전용.
    best_rigid = min([s for s in rigid if s["converged"]], key=lambda s: s["dev_objective"])
    best_nr = min(nonrigid_ok, key=lambda s: s["dev_objective"]) if nonrigid_ok else None
    best_nr_any = min(nonrigid_all, key=lambda s: s["dev_objective"]) if nonrigid_all else None
    save_json(dict(series=SERIES, selection_rule="converged (+shape_ok for non-rigid) 중 dev 절단제곱손실 mean(min(p2pl^2,0.3^2)) 최소; val 미사용",
                   pass_rule="product/rim × all/val × (filtered, unfiltered) 모두 RMSE<=0.1, ratio>=0.9, n_corr>=500 + 수렴 + 형상 일관성",
                   experiments=summary, best_rigid=best_rigid["exp_id"], best_nonrigid_valid=best_nr["exp_id"] if best_nr else None,
                   best_nonrigid_any=best_nr_any["exp_id"] if best_nr_any else None,
                   any_pass=any(s["pass_v2"] for s in summary)), OUT / "summary.json")

    # 추이 그래프
    fig, ax = plt.subplots(2, 1, figsize=(max(14, 0.55 * len(main_rows)), 10), sharex=True)
    x = np.arange(len(main_rows))
    for k, mk in zip(KEYS, "os^v"):
        ax[0].plot(x, [s[k]["rmse"] for s in main_rows], mk + "-", label=k)
        ax[1].plot(x, [s[k]["ratio"] for s in main_rows], mk + "-", label=k)
    ax[0].axhline(RMSE_TARGET, c="r", ls="--", label="target 0.1 mm"); ax[1].axhline(RATIO_TARGET, c="r", ls="--", label="target 0.9")
    for i, s in enumerate(main_rows):
        if not s["shape_ok_v2"] or not s["converged"]:
            ax[0].axvspan(i - 0.4, i + 0.4, color="0.9", zorder=-1)
    ax[0].set_ylabel("point-to-plane RMSE (mm)"); ax[1].set_ylabel("correspondence ratio")
    ax[0].set_title("Experiment history (gray band = not converged or shape-consistency fail)"); ax[0].legend(ncol=3); ax[1].legend(ncol=3)
    ax[1].set_xticks(x); ax[1].set_xticklabels([s["exp_id"] for s in main_rows], rotation=75, fontsize=8)
    for a in ax: a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "rmse_trend.png", dpi=80); plt.close()

    # 단계별 비교
    stages = [("R00_jig_referenced", "jig-referenced"), ("R01_A_p2pl", "rigid global p2pl"), (best_rigid["exp_id"], "best rigid (dev-selected)")]
    if best_nr:
        stages.append((best_nr["exp_id"], "best non-rigid (valid, dev-selected)"))
    sm = {s["exp_id"]: s for s in summary}
    fig, ax = plt.subplots(1, 2, figsize=(18, 6))
    w = 0.8 / len(stages)
    for i, (e, lab) in enumerate(stages):
        ax[0].bar(np.arange(4) + i * w, [sm[e][k]["rmse"] for k in KEYS], w, label=f"{lab}: {e}")
        ax[1].bar(np.arange(4) + i * w, [sm[e][k]["ratio"] for k in KEYS], w)
    ax[0].axhline(RMSE_TARGET, c="r", ls="--"); ax[1].axhline(RATIO_TARGET, c="r", ls="--")
    for a, t in zip(ax, ["p2pl RMSE (mm)", "correspondence ratio"]):
        a.set_xticks(np.arange(4) + 0.4 - w / 2); a.set_xticklabels(KEYS); a.set_title(t)
    ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "stage_comparison.png", dpi=80); plt.close()

    # 부위별 오차 (최선 결과)
    target = best_nr["exp_id"] if best_nr else best_rigid["exp_id"]
    rec = json.loads((EXP_DIR / target / "record.json").read_text())
    names = list(BODY_NAMES.values())
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(np.arange(5) - 0.2, [rec["metrics"][f"body_{n}"].get("rmse_p2pl", np.nan) for n in names], 0.4, label="all")
    ax.bar(np.arange(5) + 0.2, [rec["metrics"][f"body_{n}_rim"].get("rmse_p2pl", np.nan) for n in names], 0.4, label="bonding rim")
    ax.axhline(RMSE_TARGET, c="r", ls="--"); ax.set_xticks(range(5)); ax.set_xticklabels(names); ax.legend()
    ax.set_title(f"per-body p2pl RMSE ({target})"); ax.set_ylabel("mm")
    plt.tight_layout(); plt.savefig(OUT / "per_body_rmse.png", dpi=80); plt.close()

    section_plot(best_rigid["exp_id"], best_nr["exp_id"] if best_nr else None, OUT / "overlay_sections.png")
    if best_nr:
        dy_map(best_nr["exp_id"], OUT / "nonrigid_displacement_map.png")
        shutil.copy(EXP_DIR / best_nr["exp_id"] / "residual_map.png", OUT / "residual_map_best_nonrigid.png")
    shutil.copy(EXP_DIR / best_rigid["exp_id"] / "residual_map.png", OUT / "residual_map_best_rigid.png")
    shutil.copy(EXP_DIR / "R00_jig_referenced" / "residual_map.png", OUT / "residual_map_jig_referenced.png")

    # 잔차 스케일 분해 그림
    dec = json.loads((rdir("f005") / "residual_decomposition.json").read_text())
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, v in dec.items():
        d = v.get("product", v.get("jig"))
        sc = [float(s[:-2]) for s in d]
        ax.plot(sc, [d[s]["rmse_high"] for s in d], "o-", label=f"{k} (product)" if k != "jig" else "jig surface (T_jig)")
        if "rim" in v:
            ax.plot(sc, [v["rim"][s]["rmse_high"] for s in v["rim"]], "x--", label=f"{k} (rim)")
    ax.axhline(RMSE_TARGET, c="r", ls="--", label="target 0.1")
    ax.set_xscale("log"); ax.set_xlabel("low-pass scale σ (mm)"); ax.set_ylabel("RMSE of residual components shorter than σ (mm)")
    ax.set_title("Residual energy below spatial scale σ (= floor for smooth correction of resolution σ)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "residual_scale_decomposition.png", dpi=80); plt.close()

    print("best rigid", best_rigid["exp_id"], best_rigid["product_val"], "best nonrigid", best_nr and best_nr["exp_id"],
          best_nr and best_nr["product_val"], "best any", best_nr_any and best_nr_any["exp_id"])
    for s in main_rows:
        print(f"{s['exp_id']:<40} conv={s['converged']!s:<5} shape={s['shape_ok_v2']!s:<5} " + " ".join(
            f"{k}={s[k]['rmse']:.4f}/{s[k]['ratio']:.3f}" for k in KEYS))


if __name__ == "__main__":
    main()
