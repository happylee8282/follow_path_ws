"""F005/F008: 지그 기준 제품 변형 분석 (측정값). 가정(최대 ~2mm 상방 휨)과 분리하여 기록.

1) 지그 기준 자세(T_jig)에서 제품 상면(CAD 법선 n_y>0.8)의 법선 방향 편차 → 상방(+) 돌출 지도 및 길이방향 프로파일
2) 부품별 강체 자세(R11) - 지그 자세 차이 → 부품 배치 편차(이동/회전)
3) 비강체 변형장(선정 실험)의 변위 분포 (dy 상방 성분)
주의: 지그 자체가 지그 ICP 후 ±0.2~0.5mm 의 계통 편차를 보이므로(f001 jig_residual_map), 지그 기준 측정값의
      불확도는 동일 수준이다.
"""
from __future__ import annotations

import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from common import RESULTS, rdir, save_json  # noqa: E402
from expt import EXP_DIR  # noqa: E402
from rigid_experiments import BSC, LAB, P, T_JIG, VALID  # noqa: E402
from scene import transform  # noqa: E402
from segment import BODIES  # noqa: E402

OUT = rdir("f005")
OUT.mkdir(parents=True, exist_ok=True)


def main(rigid_exp="R11_piecewise_tukey", nonrigid_exp=None):
    rep = dict(note="지그 기준 측정값. 지그 자체 계통편차(±0.2~0.5mm)만큼의 불확도 포함.", rigid_exp=rigid_exp)
    Tz = np.load(EXP_DIR / rigid_exp / "transforms.npz")
    fig, ax = plt.subplots(1, 2, figsize=(22, 11))
    allX, allU = [], []
    rep["upward_offset_vs_jig"] = {}
    rep["placement_vs_jig"] = {}
    for b, (nm, _) in BODIES.items():
        m = (LAB == b) & VALID
        X = transform(T_JIG, P[m])
        r = BSC[b].closest(X)
        top = (r["n"][:, 1] > 0.8) & (r["dist"] < 3.0)
        up = r["p2pl"][top] * np.sign(r["n"][top, 1])  # + = CAD 대비 위(카메라 쪽)
        Xt = X[top]
        allX.append(Xt); allU.append(up)
        axis = 2 if nm.startswith("TEMPLE") or nm.startswith("SPK") else 0
        bins = np.arange(np.floor(Xt[:, axis].min()), Xt[:, axis].max() + 5, 5.0)
        k = np.digitize(Xt[:, axis], bins)
        prof = [(float(bins[i - 1] + 2.5), float(np.median(up[k == i])), int((k == i).sum())) for i in range(1, len(bins)) if (k == i).sum() > 50]
        rep["upward_offset_vs_jig"][nm] = dict(n=int(top.sum()), median=float(np.median(up)), p05=float(np.percentile(up, 5)),
                                               p95=float(np.percentile(up, 95)), max=float(up.max()), min=float(up.min()),
                                               profile_axis="Z_W" if axis == 2 else "X_W", profile_5mm=prof)
        if prof:
            ax[1].plot([p[0] for p in prof], [p[1] for p in prof], "o-", label=f"{nm} (along {'Z' if axis == 2 else 'X'}_W)")
        # 배치 편차
        Tb = Tz[f"T_WC_body{b}"]
        D = Tb @ np.linalg.inv(T_JIG)  # W 에서 지그 기준 → body 강체 기준 보정 변환
        c = X.mean(0)
        shift = transform(D, c[None])[0] - c
        rep["placement_vs_jig"][nm] = dict(centroid_W=c.tolist(), centroid_shift_mm=shift.tolist(),
                                           rotation_deg=float(np.degrees(Rotation.from_matrix(D[:3, :3]).magnitude())),
                                           rotvec_deg=np.degrees(Rotation.from_matrix(D[:3, :3]).as_rotvec()).tolist())
    X = np.vstack(allX); U = np.concatenate(allU)
    s = ax[0].scatter(X[:, 0], X[:, 2], c=U, s=0.2, cmap="seismic", vmin=-1.0, vmax=1.0)
    plt.colorbar(s, ax=ax[0], label="upward offset vs CAD in jig frame (mm)")
    ax[0].set_aspect("equal"); ax[0].set_title("Measured product top-surface offset relative to CAD (jig-referenced pose)")
    ax[1].axhline(0, c="k", lw=0.5); ax[1].axhline(2.0, c="r", ls="--", lw=1, label="assumed max +2mm")
    ax[1].set_xlabel("position (mm)"); ax[1].set_ylabel("median upward offset (mm)"); ax[1].legend(); ax[1].grid()
    ax[1].set_title("5mm-bin median profiles")
    plt.tight_layout(); plt.savefig(OUT / "upward_offset_vs_jig.png", dpi=80); plt.close()

    if nonrigid_exp:
        rec = json.loads((EXP_DIR / nonrigid_exp / "record.json").read_text())
        rep["nonrigid"] = dict(exp=nonrigid_exp, shape=rec["extra"].get("shape"))
    save_json(rep, OUT / "deformation_report.json")
    print(json.dumps({k: {kk: (vv if kk != "profile_5mm" else len(vv)) for kk, vv in v.items()} for k, v in rep["upward_offset_vs_jig"].items()}, indent=1))
    print(json.dumps(rep["placement_vs_jig"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
