"""본딩 경로 label 번호를 실제 촬영 2D 위에 그리기 (사용자 요청 2026-11-01: «본딩 경로 뽑을 때 라벨 번호 보여줘봐»).

보정 경로 CSV(로봇 좌표, 노즐 끝 = 비드 점, standoff 0)를 그 시리즈의 T_jig 로 카메라 좌표에 되돌려, viz_pcd_2d_clean 과 같은 각도 격자
(0.415 mrad, 격자 흔적 한 칸 빈틈만 이웃 평균) 깊이 그림 위에 label 마다 다른 색 선 + 큰 번호(시작점, ▶ = 진행 방향)로 그린다.
오른쪽 표: label 별 길이(s_mm 끝값), 노즐 높이 중앙(TCP 값 기준 노즐 끝 − 반경 0.4 mm 실측 최고점, nozzle 점검과 같은 정의).
출력: <CSV 폴더>/path<N>_labels_2d.png
사용 (src 에서): SG_SERIES=s1101_154957 ../.venv/bin/python viz_path_labels_2d.py <pathN.csv> <PCD 이름> [TCP, 기본 6.2]
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import viz_pcd_2d_clean as V  # noqa: E402
from common import RESULTS, ROOT, SERIES, load_pcd  # noqa: E402
from path_from_registration import BEAD, C_W2Z, parse_csv  # noqa: E402
from scene import transform  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    csvf, pcdname = Path(sys.argv[1]), sys.argv[2]
    tcp = float(sys.argv[3]) if len(sys.argv) > 3 else 6.2
    T = np.load(RESULTS / f"f002_{SERIES}" / "eval_sets.npz")["T_jig"]
    Pc = load_pcd(ROOT / "data/PCD" / pcdname)
    Pc = Pc[np.isfinite(Pc).all(1)]
    g = V.grid(Pc)
    Z = V.depth(Pc, g)
    m, fill = V.thin_gaps(Z)
    Z = np.where(m, fill, Z)

    C = parse_csv(csvf)
    H = {h: j for j, h in enumerate(C["header"])}
    rows = C["rows"]
    lab = np.array([int(r[H["label"]]) for r in rows])
    typ = np.array([r[H["type"]] for r in rows])
    P = np.array([[float(r[H[k]]) for k in "xyz"] for r in rows])
    N = np.array([[float(r[H[k]]) for k in ("nx", "ny", "nz")] for r in rows])
    S = np.array([float(r[H["s_mm"]]) if r[H["s_mm"]] not in ("", None) else np.nan for r in rows])
    RY = C["R"] @ C_W2Z
    W = (P - C["t"]) @ RY                                   # 비드 점 (W)
    Ti = np.linalg.inv(T)
    Q = W @ Ti[:3, :3].T + Ti[:3, 3]                        # 카메라 좌표
    u0, v0, _, _ = g
    col = (Q[:, 0] / Q[:, 2] - u0) / V.PITCH
    row = (Q[:, 1] / Q[:, 2] - v0) / V.PITCH
    bead = np.isin(typ, BEAD)

    # 노즐 높이 (nozzle_csv 와 같은 정의)
    Y = transform(T, Pc)
    Y = Y[Y[:, 1] > 12]
    tr = cKDTree(Y[:, [0, 2]])
    Tip = W + (tcp - 6.5) * (N @ RY)
    labels = sorted(set(lab[bead]))
    info = {}
    for L in labels:
        idx = np.nonzero(bead & (lab == L))[0]
        gh = []
        for i in idx:
            nb = [j for j in tr.query_ball_point(Tip[i, [0, 2]], 0.4) if abs(Y[j, 1] - Tip[i, 1]) < 6]
            if len(nb) >= 3:
                gh.append(Tip[i, 1] - Y[nb, 1].max())
        info[L] = dict(idx=idx, length=float(np.nanmax(S[idx])), noz=float(np.median(gh)) if len(gh) >= 3 else np.nan)

    pad = 110
    r0, r1 = int(row[bead].min()) - pad, int(row[bead].max()) + pad
    c0, c1 = int(col[bead].min()) - pad, int(col[bead].max()) + pad
    crop = Z[max(r0, 0):r1, max(c0, 0):c1]
    cm = plt.get_cmap("Greys").copy()                     # z_C 작을수록(높을수록) 밝게
    cm.set_bad("#ffffff")
    lo, hi = np.nanpercentile(crop, [1, 99])
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#0b3d91",
              "#e6194b", "#3cb44b", "#f58231", "#911eb4", "#008080", "#9a6324"]
    fig = plt.figure(figsize=(22, 9.5))
    ax = fig.add_axes([0.01, 0.04, 0.74, 0.86])
    ax.imshow(Z, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_xlim(c0, c1)
    ax.set_ylim(r1, r0)
    cen = np.array([col[bead].mean(), row[bead].mean()])
    for k, L in enumerate(labels):
        idx = info[L]["idx"]
        cc = colors[k % len(colors)]
        ax.plot(col[idx], row[idx], "-", color=cc, lw=3.2, solid_capstyle="round")
        ax.plot(col[idx[0]], row[idx[0]], "o", ms=9, mfc="white", mec=cc, mew=2.5)
        j = min(len(idx) - 1, max(3, len(idx) // 3))   # 진행 방향 화살표
        ax.annotate("", xy=(col[idx[j]], row[idx[j]]), xytext=(col[idx[j - 3]], row[idx[j - 3]]),
                    arrowprops=dict(arrowstyle="-|>", color=cc, lw=2.5, mutation_scale=22))
        p0 = np.array([col[idx[0]], row[idx[0]]])
        d = p0 - cen
        d = d / (np.linalg.norm(d) + 1e-9)
        tx = p0 + d * 60
        ax.annotate(str(L), xy=p0, xytext=tx, fontsize=20, fontweight="bold", color=cc, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=cc, lw=2),
                    arrowprops=dict(arrowstyle="-", color=cc, lw=1.5), annotation_clip=False)
        info[L]["color"] = cc
    # 시작점이 70 px 안에 3개 이상 몰린 곳은 확대 그림 (아래 구석, 지그 영역)
    st0 = {L: np.array([col[info[L]["idx"][0]], row[info[L]["idx"][0]]]) for L in labels}
    groups, used = [], set()
    for L in labels:
        if L in used:
            continue
        gset = {L}
        grow = True
        while grow:
            grow = False
            for M in labels:
                if M not in gset and min(np.linalg.norm(st0[M] - st0[K]) for K in gset) < 70:
                    gset.add(M)
                    grow = True
        used |= gset
        if len(gset) >= 3:
            groups.append(sorted(gset))
    for gi, gset in enumerate(groups[:2]):
        cen_g = np.mean([st0[L] for L in gset], axis=0)          # 시작점 무리 가운데 ± 90 px (≈ ±16 mm) 고정 창
        side = 180.0
        cx0, cy0 = cen_g - side / 2
        ins = ax.inset_axes([0.005 + gi * 0.25, 0.005, 0.24, 0.42])
        ins.imshow(Z, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        ins.set_xlim(cx0, cx0 + side)
        ins.set_ylim(cy0 + side, cy0)
        for k2, L in enumerate(gset):
            idx = info[L]["idx"]
            cc = info[L]["color"]
            ins.plot(col[idx], row[idx], "-", color=cc, lw=3)
            ins.plot(col[idx[0]], row[idx[0]], "o", ms=8, mfc="white", mec=cc, mew=2)
            if len(idx) > 4:
                j = len(idx) // 2
                ins.annotate("", xy=(col[idx[j]], row[idx[j]]), xytext=(col[idx[j - 2]], row[idx[j - 2]]),
                             arrowprops=dict(arrowstyle="-|>", color=cc, lw=2, mutation_scale=18))
            ang = 2 * np.pi * k2 / len(gset) + 0.6
            ins.annotate(str(L), xy=(col[idx[0]], row[idx[0]]), xytext=(col[idx[0]] + 0.22 * side * np.cos(ang), row[idx[0]] + 0.22 * side * np.sin(ang)),
                         fontsize=16, color=cc, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=cc, lw=2),
                         arrowprops=dict(arrowstyle="-", color=cc, lw=1.2), annotation_clip=False)
        ins.set_xticks([])
        ins.set_yticks([])
        for sp_ in ins.spines.values():
            sp_.set_edgecolor("#ffcc00")
            sp_.set_linewidth(2.5)
        ins.set_title("확대: label " + "·".join(map(str, gset)), fontsize=11, color="#ffcc00", pad=2, backgroundcolor="#333")
        ax.add_patch(plt.Rectangle((cx0, cy0), side, side, fill=False, ec="#ffcc00", lw=2))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{csvf.parent.parent.name}/{csvf.name} — label 번호 (○ = 시작점, ▶ = 진행 방향), 배경 = 촬영 {pcdname} 깊이(밝을수록 높음)", fontsize=13)

    tx = fig.add_axes([0.765, 0.06, 0.225, 0.84])
    tx.axis("off")
    tx.text(0.0, 1.0, f"label   길이 mm   노즐 높이 mm (TCP {tcp:g})", fontsize=13, fontweight="bold", va="top", family="AppleGothic")
    for k, L in enumerate(labels):
        y = 0.94 - k * 0.062
        tx.add_patch(plt.Rectangle((0.0, y - 0.022), 0.06, 0.04, color=info[L]["color"], transform=tx.transAxes))
        noz = info[L]["noz"]
        tx.text(0.08, y, f"{L:>3}      {info[L]['length']:6.1f}        {'측정점 부족' if np.isnan(noz) else f'{noz:+.2f}'}",
                fontsize=13, va="center", family="AppleGothic")
    tx.text(0.0, 0.94 - len(labels) * 0.062 - 0.02,
            "노즐 높이 = 노즐 끝 − 반경 0.4 mm 안 실측 최고점 (중앙)\n− = 표면보다 아래(옆 벽이 잡혔을 수 있음), + = 위\n"
            "label 3·9·15 는 경로 원본에서 뺀 것(번호 유지)", fontsize=10.5, va="top", color="#444")
    out = csvf.parent / f"{csvf.stem}_labels_2d.png"
    fig.savefig(out, dpi=90)
    print("saved", out)
    for L in labels:
        print(f"label {L:>2}: 길이 {info[L]['length']:6.1f} mm, 노즐 높이 {info[L]['noz']:+.2f}")


if __name__ == "__main__":
    main()
