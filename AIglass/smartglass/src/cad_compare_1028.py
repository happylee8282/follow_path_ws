"""CAD 비교: BONDING_FIXING_JIG_1022.step (기존 기준) vs BONDING_FIXING_JIG_1028_1.step (사용자 지시 2026-10-28 신규 기준).

읽기 전용. 신규 CAD 를 기존 f001 과 같은 설정(lin 0.01 mm / ang 0.1 rad)으로 테셀레이션해 부품별로 비교한다.
  - 부품 목록(이름·경로) 차이, bbox, 면적, B-rep face 수
  - 같은 이름 부품의 양방향 표면 거리 (면적 균일 표본 → 상대 메쉬 최근접 거리): 형상 변경 위치·크기
출력: results/cad1028_compare/{compare.json, cad_parts.npz, cad_parts.json(신규 CAD 테셀레이션 캐시), *.png}
사용 (src 에서): ../.venv/bin/python cad_compare_1028.py
"""
from __future__ import annotations

import json
import time

import matplotlib
import numpy as np
import open3d as o3d

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cad_io import load_cached, load_step_parts, mesh_boundary_stats  # noqa: E402
from common import RESULTS, ROOT, save_json, sha256  # noqa: E402

OLD_CACHE = RESULTS / "f001_v2"
NEW_STEP = ROOT / "data/CAD/BONDING_FIXING_JIG_1028_1.step"
OUT = RESULTS / "cad1028_compare"
OUT.mkdir(parents=True, exist_ok=True)
LIN_DEFL, ANG_DEFL = 0.01, 0.1


def group_of(name: str) -> str:  # f001_cad_prep.group_of 와 동일
    if name.startswith("BONDING_FIXING_JIG_PLATE"):
        return "jig"
    if name.startswith("MAGNET_3X5"):
        return "magnet"
    return "product"


def area(V, T):
    return float(np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1).sum() / 2)


def sample(V, T, n, rng):
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    A = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    ti = rng.choice(len(T), n, p=A / A.sum())
    u, w = rng.random(n), rng.random(n)
    f = u + w > 1
    u[f], w[f] = 1 - u[f], 1 - w[f]
    return a[ti] + u[:, None] * (b[ti] - a[ti]) + w[:, None] * (c[ti] - a[ti])


def dist_to(V, T, X):
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(V.astype(np.float32))
    m.triangle.indices = o3d.core.Tensor(T.astype(np.int32))
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(m)
    return sc.compute_distance(o3d.core.Tensor(X.astype(np.float32))).numpy().astype(np.float64)


def main():
    t0 = time.time()
    rep = dict(old=dict(cache=str(OLD_CACHE.relative_to(ROOT)), step=json.loads((OLD_CACHE / "cad_parts.json").read_text())["step"]),
               new=dict(step=str(NEW_STEP.relative_to(ROOT)), sha256=sha256(NEW_STEP)))
    old = load_cached(OLD_CACHE)
    new = load_step_parts(str(NEW_STEP), lin_defl=LIN_DEFL, ang_defl=ANG_DEFL)
    rep["new"]["tessellation_s"] = time.time() - t0
    print("tessellated", f"{time.time() - t0:.0f}s", len(new), "parts")
    arrays, pmeta = {}, []
    for i, p in enumerate(new):
        g = group_of(p["name"])
        arrays[f"v{i}"], arrays[f"t{i}"], arrays[f"f{i}"], arrays[f"s{i}"] = p["vertices"], p["triangles"], p["face_id"], p["surf_type"]
        pmeta.append(dict(idx=i, name=p["name"], path=p["path"], group=g, n_vert=int(len(p["vertices"])), n_tri=int(len(p["triangles"])),
                          n_faces=int(len(p["surf_type"])), retried_faces=p["retried_faces"], failed_faces=p["failed_faces"],
                          boundary=mesh_boundary_stats(p["vertices"], p["triangles"]) if g != "magnet" else None,
                          area_mm2=area(p["vertices"], p["triangles"]),
                          bbox_min=p["vertices"].min(0).round(4).tolist(), bbox_max=p["vertices"].max(0).round(4).tolist()))
    np.savez_compressed(OUT / "cad_parts.npz", **arrays)
    save_json(dict(step=NEW_STEP.name, sha256=rep["new"]["sha256"], unit="mm", lin_defl=LIN_DEFL, ang_defl=ANG_DEFL, parts=pmeta),
              OUT / "cad_parts.json")

    on = {p["name"]: p for p in old}
    nn = {p["name"]: p for p in new}
    rep["only_in_old"] = [dict(name=k, path=on[k]["path"], group=on[k]["group"]) for k in on if k not in nn]
    rep["only_in_new"] = [dict(name=k, path=nn[k]["path"], group=group_of(k)) for k in nn if k not in on]
    rng = np.random.default_rng(0)
    rows = {}
    figs = []
    for k in on:
        if k not in nn:
            continue
        po, pn = on[k], nn[k]
        Vo, To, Vn, Tn = po["vertices"], po["triangles"], pn["vertices"], pn["triangles"]
        r = dict(group=po["group"], path_old=po["path"], path_new=pn["path"], area_old=area(Vo, To), area_new=area(Vn, Tn),
                 n_faces_old=int(len(po["surf_type"])), n_faces_new=int(len(pn["surf_type"])),
                 bbox_old=[Vo.min(0).round(3).tolist(), Vo.max(0).round(3).tolist()],
                 bbox_new=[Vn.min(0).round(3).tolist(), Vn.max(0).round(3).tolist()])
        if po["group"] == "magnet" and k != "MAGNET_3X5:1":
            r["bbox_center_shift"] = float(np.linalg.norm((Vn.min(0) + Vn.max(0) - Vo.min(0) - Vo.max(0)) / 2))
            rows[k] = r
            continue
        ns = 60000 if po["group"] != "magnet" else 5000
        Xn, Xo = sample(Vn, Tn, ns, rng), sample(Vo, To, ns, rng)
        dn, do = dist_to(Vo, To, Xn), dist_to(Vn, Tn, Xo)  # new→old, old→new
        for nm, d in (("new_to_old", dn), ("old_to_new", do)):
            r[nm] = dict(max=float(d.max()), p99=float(np.percentile(d, 99)), p95=float(np.percentile(d, 95)),
                         rms=float(np.sqrt(np.mean(d ** 2))), frac_gt_0p01=float((d > 0.01).mean()),
                         frac_gt_0p05=float((d > 0.05).mean()), frac_gt_0p2=float((d > 0.2).mean()))
        r["changed"] = bool(max(dn.max(), do.max()) > 0.02)
        rows[k] = r
        if r["changed"] and po["group"] == "product":
            figs.append((k, Xn, dn, Xo, do))
        print(k, "changed" if r["changed"] else "same", f"max {max(dn.max(), do.max()):.4f}", f"{time.time() - t0:.0f}s")
    rep["parts"] = rows
    rep["runtime_s"] = time.time() - t0
    save_json(rep, OUT / "compare.json")
    for k, Xn, dn, Xo, do in figs:
        fig, ax = plt.subplots(1, 2, figsize=(18, 8))
        for a, X, d, t in ((ax[0], Xn, dn, "new 표본 → old 메쉬 거리"), (ax[1], Xo, do, "old 표본 → new 메쉬 거리")):
            o = np.argsort(d)
            s = a.scatter(X[o, 0], X[o, 2], c=d[o], s=0.5, cmap="viridis", vmin=0, vmax=max(0.05, np.percentile(d, 99.5)))
            plt.colorbar(s, ax=a, label="mm")
            a.set_aspect("equal"); a.set_xlabel("X_W"); a.set_ylabel("Z_W"); a.set_title(f"{k}: {t}")
            a.invert_yaxis()
        plt.tight_layout()
        plt.savefig(OUT / f"diff_{k.replace(':', '_')}.png", dpi=70)
        plt.close()
    print("saved", OUT / "compare.json")




# ============================================================================ 영향 추정 (재적합 없음)
def impact():
    """기존 Y3/R12 자세·변형을 그대로 두고 삭제된 FPCB/PAD 부품만 뺀 CAD 로 고정 평가(v2 평가 집합, guided1.0 PCD).
    진단값이며 정합 결과가 아니다 (expt.record 미호출). 실행: SG_SERIES=v3 SG_PCD_FILTER=guided1.0 ... impact"""
    import os
    assert os.environ.get("SG_SERIES") == "v3" and os.environ.get("SG_PCD_FILTER") == "guided1.0"
    from common import load_points
    from evaluate import load_sets, metrics
    from scene import CAD_CACHE, CadScene
    from segment import BODIES
    removed = {r["name"] for r in json.loads((OUT / "compare.json").read_text())["only_in_old"]}
    parts = load_cached(CAD_CACHE)
    P, S = load_points(), load_sets()
    names = {b: n for b, (n, _) in BODIES.items()}
    out = {}
    for exp in ("Y3_perbody_devsel_trunc", "R12_piecewise_tukey_multistart"):
        d = RESULTS / "experiments_v3" / exp
        Tz = np.load(d / "transforms.npz")
        D = np.load(d / "deformed_vertices.npz") if (d / "deformed_vertices.npz").exists() else None
        T = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
        res = {}
        for variant in ("old_cad", "new_cad"):
            sc = {}
            for b, (_, nm) in BODIES.items():
                bparts = [p for p in parts if p["group"] == "product" and p["name"] in nm]
                keep = [k for k, p in enumerate(bparts) if variant == "old_cad" or p["name"] not in removed]
                V = None if D is None else [D[f"V_body{b}_part{k}"] for k in keep]
                sc[b] = CadScene(parts, groups=("product",), names=tuple(bparts[k]["name"] for k in keep), vertices_override=V)
                assert len(sc[b].parts) == len(keep)
            m, _ = metrics(P, S, T, sc, names)
            res[variant] = {k: dict(rmse=m[k].get("rmse_p2pl"), ratio=m[k]["ratio"], n_corr=m[k]["n_corr"])
                            for k in ("product_all", "product_val", "rim_all", "rim_val", "body_SPK_R", "body_SPK_L",
                                      "product_val_unfiltered")}
        out[exp] = res
    out["removed_parts"] = sorted(removed)
    out["note"] = "재적합 없이 CAD 부품만 제거한 평가. v4(신규 CAD) 정식 결과가 아니다."
    save_json(out, OUT / "impact_no_refit.json")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    import sys
    impact() if sys.argv[1:] == ["impact"] else main()
