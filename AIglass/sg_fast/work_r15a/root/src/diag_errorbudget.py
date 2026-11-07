"""F007 진단: 오차 예산 분해 (v2 N10/R12) — 비대응점 원인, 부위·특징·경계별 제곱오차 분담, SPK 하위 부품 오프셋.
출력: results/f007_diag/errorbudget/summary.json"""
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from common import RESULTS, load_pcd, save_json
from evaluate import TAU
from expt import EXP_DIR
from rigid_experiments import LAB, P, PARTS, SETS, T_JIG
from scene import CadScene, transform
from segment import BODIES

OUT = RESULTS / "f007_diag/errorbudget"
OUT.mkdir(parents=True, exist_ok=True)


def main(exp="N10_ffd3d_h5_b1_m100_mu0.05"):
    R = np.load(EXP_DIR / exp / "residuals.npz"); Tz = np.load(EXP_DIR / exp / "transforms.npz")
    idx, p2pl, p2s, body = R["idx"], R["p2pl"].astype(float), R["p2s"].astype(float), R["body"]
    inl = p2s <= TAU
    rep = dict(exp=exp, n_eval=int(len(idx)), n_corr=int(inl.sum()))
    # 1) 비대응점: 지그 점일 가능성 (T_jig 로 옮겨 지그 메쉬 거리)
    SJ = CadScene(PARTS, groups=("jig",))
    dj = SJ.closest(transform(T_JIG, P[idx]))["dist"]
    rep["noncorr"] = {}
    for b, (nm, _) in BODIES.items():
        m = body == b; nc = m & ~inl
        rep["noncorr"][nm] = dict(n_eval=int(m.sum()), n_noncorr=int(nc.sum()), noncorr_frac=float(nc.sum() / m.sum()),
                                  noncorr_within_tau_of_jig=int((nc & (dj <= TAU)).sum()),
                                  noncorr_within_1mm_of_jig=int((nc & (dj <= 1.0)).sum()),
                                  noncorr_p2s_pct=np.percentile(p2s[nc], [25, 50, 75, 95]).round(3).tolist() if nc.any() else None)
    # 2) 제곱오차 분담 (대응점) — body / 경계거리 / CAD 특징 근접
    tot = float((p2pl[inl] ** 2).sum())
    rep["sq_share_by_body"] = {nm: float((p2pl[inl & (body == b)] ** 2).sum() / tot) for b, (nm, _) in BODIES.items()}
    # 경계 거리 (PCD 상면 투영에서 비제품점까지)
    tree_np = cKDTree(P[~(LAB >= 1)][:, :2]); ed, _ = tree_np.query(P[idx][:, :2])
    bins = [0, 0.5, 1, 2, 3, 5, 100]; k = np.digitize(ed, bins)
    rep["by_edge_distance"] = [dict(lo=bins[i - 1], n=int((k == i).sum()), ratio=float((inl & (k == i)).sum() / max((k == i).sum(), 1)),
                                    rmse=float(np.sqrt(np.mean(p2pl[inl & (k == i)] ** 2))) if (inl & (k == i)).any() else None,
                                    sq_share=float((p2pl[inl & (k == i)] ** 2).sum() / tot)) for i in range(1, len(bins))]
    # 3) SPK 하위 부품별 (원 CAD 부품 메쉬, body 변환)
    rep["subparts"] = {}
    for b in (4, 5, 1, 2, 3):
        m = np.nonzero(body == b)[0]
        X = transform(Tz[f"T_WC_body{b}"], P[idx[m]])
        names = BODIES[b][1]
        sc = CadScene(PARTS, groups=("product",), names=names)
        r = sc.closest(X)
        pn = np.array([sc.names[k] for k in r["part"]])
        for nm in names:
            mm = pn == nm
            if mm.sum() < 50:
                continue
            ii = inl[m][mm]
            rep["subparts"][nm] = dict(body=BODIES[b][0], n=int(mm.sum()), ratio=float(ii.mean()),
                                       rmse=float(np.sqrt(np.mean(p2pl[m][mm][ii] ** 2))) if ii.any() else None,
                                       mean_signed=float(np.mean(p2pl[m][mm][ii])) if ii.any() else None,
                                       median_signed_all=float(np.median(r["p2pl"][mm])),
                                       sq_share=float((p2pl[m][mm][ii] ** 2).sum() / tot))
    save_json(rep, OUT / f"summary_{exp.split('_')[0]}.json")
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main(*sys.argv[1:])
