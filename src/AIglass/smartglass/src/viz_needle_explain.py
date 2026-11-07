"""설명 그림: A안(명목 본딩 경로를 정합 결과로 옮김)을 쓰면 왜 니들이 지그와 간섭하는가 (사용자 요청 2026-10-29).

읽기만 한다: 1026 경로 사본(jet-desktop path_div/bonding_path1026/path1.csv 를 조사 때 복사한 것), 1028_1 CAD 메시 캐시,
R12 정합 결과(T_WC_body1)와 지그 정합(T_jig). 경로를 W(1028_1 CAD 월드)로 되돌린 뒤 A안 강체 보정 M = T_jig·T_WC_body1⁻¹ 을 적용한다.
 ① 위에서 본 COVER_REAR 와 지그(−Y 방향 raycast), 명목·보정 경로, 지그와 0.36 mm(니들 반경) 안으로 붙는 보정 점
 ② 최악 점 주변 확대: 명목 배치 vs 정합된(실제) 배치에서 경로점과 니들 끝 원(반경 0.36 mm)
 ③ 최악 점을 지나는 단면(법선 n 과 '가장 가까운 지그 점' 방향이 만드는 평면): 지그·부품 단면과 니들
출력: results/bonding_path_interface/needle_explain_<series>.{png,json}
사용 (src 에서): ../.venv/bin/python viz_needle_explain.py v7 <path1.csv 경로>
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("SG_SERIES", "v4")   # CAD 메시 캐시 f001_v4 (1028_1)
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Patch, Polygon  # noqa: E402

from cad_io import load_cached  # noqa: E402
from common import RESULTS, ROOT  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
R_Y = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)   # 1028_1 W(Y-up) → robot base 회전 (1026 헤더 R_Z 의 W 표현)
T_B = np.array([-640.0, 0, 10])
NEEDLE_R = 0.36                                                 # 1026 헤더 needOD 0.72 / 2
C_JIG, C_PROD, C_PROD2 = (0.78, 0.78, 0.78), (0.99, 0.90, 0.74), (0.96, 0.80, 0.55)
OUT = ROOT / "results" / "bonding_path_interface"


def mesh_scene(V, T):
    sc = o3d.t.geometry.RaycastingScene()
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(V.astype(np.float32)); m.triangle.indices = o3d.core.Tensor(T.astype(np.int32))
    sc.add_triangles(m)
    return sc


def topdown(scenes, xs, zs):
    """+Y 위에서 −Y 로 raycast: 픽셀마다 처음 맞는 물체 번호(-1 없음)."""
    X, Z = np.meshgrid(xs, zs, indexing="xy")
    o = np.c_[X.ravel(), np.full(X.size, 200.0), Z.ravel()]
    d = np.tile([0, -1.0, 0], (len(o), 1))
    rays = o3d.core.Tensor(np.c_[o, d].astype(np.float32))
    best = np.full(len(o), np.inf); who = np.full(len(o), -1)
    for k, sc in enumerate(scenes):
        t = sc.cast_rays(rays)["t_hit"].numpy()
        u = t < best; best[u] = t[u]; who[u] = k
    return who.reshape(X.shape)


def slice_mesh(V, T, p0, nrm, e_u, e_v, rad):
    """평면(p0, 법선 nrm) 과 메시의 교선 → (u, v) 선분 목록. p0 에서 rad 안의 삼각형만."""
    c = V[T].mean(1)
    keep = np.linalg.norm(c - p0, axis=1) < rad
    tri = V[T[keep]]
    s = (tri - p0) @ nrm
    segs = []
    for tr, sd in zip(tri, s):
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if sd[a] * sd[b] < 0:
                w = sd[a] / (sd[a] - sd[b]); pts.append(tr[a] + w * (tr[b] - tr[a]))
        if len(pts) == 2:
            segs.append([((q - p0) @ e_u, (q - p0) @ e_v) for q in pts])
    return segs


def main():
    ser = sys.argv[1] if len(sys.argv) > 1 else "v7"
    src = Path(sys.argv[2])
    parts = load_cached(RESULTS / "f001_v4"); names = [p["name"] for p in parts]
    jig, cr = parts[0], parts[names.index("AG_COVER_REAR:1")]
    rows = list(csv.DictReader(l for l in open(src) if not l.startswith("#")))
    P = np.array([[float(r[k]) for k in "xyz"] for r in rows]); N = np.array([[float(r[k]) for k in ("nx", "ny", "nz")] for r in rows])
    disp = np.array([int(r["dispense"]) for r in rows]) == 1; lab = np.array([int(r["label"]) for r in rows])
    S = (P - T_B) @ R_Y; NW = N @ R_Y                          # p_W = R_Yᵀ(p_B − t) (standoff 0)
    TT = np.load(RESULTS / f"experiments_{ser}" / "R12_piecewise_tukey_multistart" / "transforms.npz")
    Tj = np.load(RESULTS / f"f002_{ser}" / "eval_sets.npz")["T_jig"]
    M = Tj @ np.linalg.inv(TT["T_WC_body1"])                     # A안 강체 보정: 설계 위치 → 정합된 실제 위치 (지그 기준)
    S2 = S @ M[:3, :3].T + M[:3, 3]; N2 = NW @ M[:3, :3].T
    Vc2 = cr["vertices"] @ M[:3, :3].T + M[:3, 3]
    js = mesh_scene(jig["vertices"], jig["triangles"])

    def clear(X):
        q = js.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))["points"].numpy()
        return np.linalg.norm(X - q, axis=1), q
    d0, q0 = clear(S); d1, q1 = clear(S2)
    bad = disp & (d1 < NEEDLE_R)
    # 정합 위치대로 놓은 COVER_REAR 가 지그 속으로 들어간 정도 (실물로는 불가능 → 정합·CAD 불일치의 지표)
    jm = o3d.t.geometry.TriangleMesh(); jm.vertex.positions = o3d.core.Tensor(jig["vertices"].astype(np.float32))
    jm.triangle.indices = o3d.core.Tensor(jig["triangles"].astype(np.int32))
    occ_sc = o3d.t.geometry.RaycastingScene(); occ_sc.add_triangles(jm)

    def inside(X):
        o = occ_sc.compute_occupancy(o3d.core.Tensor(X.astype(np.float32))).numpy() > 0.5
        dd_ = occ_sc.compute_signed_distance(o3d.core.Tensor(X.astype(np.float32))).numpy()
        m_ = o & (dd_ < -0.05)
        return int(m_.sum()), float(-dd_[m_].min()) if m_.any() else 0.0
    pen0, pen1 = inside(cr["vertices"]), inside(Vc2)
    i = int(np.argmin(np.where(disp, d1, np.inf)))
    move = S2[i] - S[i]; toward = (q1[i] - S2[i]) / np.linalg.norm(q1[i] - S2[i])

    # ================================================================ 그림
    fig = plt.figure(figsize=(21, 15))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.28, wspace=0.18)

    # ① 전체 위에서 본 그림 (명목 배치) + 경로
    a = fig.add_subplot(gs[0, 0:2])
    xs = np.arange(-80, 80, 0.25); zs = np.arange(-90, -36, 0.25)
    who = topdown([js, mesh_scene(cr["vertices"], cr["triangles"])], xs, zs)
    img = np.ones(who.shape + (3,)); img[who == 0] = C_JIG; img[who == 1] = C_PROD
    a.imshow(img, extent=(xs[0], xs[-1], zs[-1], zs[0]), interpolation="nearest")
    a.plot(S[disp, 0], S[disp, 2], ".", ms=1.5, color="#6b7280", label="원래(명목) 경로")
    a.plot(S2[disp, 0], S2[disp, 2], ".", ms=1.5, color="#2563eb", label="A안 보정 경로 (부품과 같이 옮김)")
    a.plot(S2[bad, 0], S2[bad, 2], "o", ms=4, mfc="none", mec="#dc2626", mew=1.2, label=f"지그와 {NEEDLE_R} mm 안으로 붙는 점 ({bad.sum()}개)")
    for L in sorted(set(lab[bad].tolist())):
        m = bad & (lab == L)
        a.annotate(f"label {L}", (S2[m, 0].mean(), S2[m, 2].mean()), xytext=(0, -16), textcoords="offset points", ha="center",
                   fontsize=12, color="#b91c1c", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    a.add_patch(plt.Rectangle((S2[i, 0] - 3, S2[i, 2] - 3), 6, 6, fill=False, ec="k", lw=2))
    a.set_aspect("equal"); a.set_xlabel("W x (mm)"); a.set_ylabel("W z (mm)")
    a.legend(loc="lower right", fontsize=11, framealpha=0.95, markerscale=4)
    a.set_title(f"① 위에서 본 COVER_REAR(살구)와 지그(회색), path1 경로 — 빨간 원 = A안으로 옮긴 뒤 지그에 너무 붙는 곳 (검은 상자 = ②·③ 위치)",
                fontsize=13, loc="left")

    # ② 확대: 명목 배치 vs 정합 배치 (위에서)
    for j, (nm, Vc, pt, dd) in enumerate((("원래(명목) 배치", cr["vertices"], S[i], d0[i]), ("정합된(실제) 배치 + A안 보정", Vc2, S2[i], d1[i]))):
        ax = fig.add_subplot(gs[1, j])
        xs2 = np.arange(pt[0] - 2.5, pt[0] + 2.5, 0.02); zs2 = np.arange(pt[2] - 2.5, pt[2] + 2.5, 0.02)
        w2 = topdown([js, mesh_scene(Vc, cr["triangles"])], xs2, zs2)
        im2 = np.ones(w2.shape + (3,)); im2[w2 == 0] = C_JIG; im2[w2 == 1] = C_PROD if j == 0 else C_PROD2
        ax.imshow(im2, extent=(xs2[0], xs2[-1], zs2[-1], zs2[0]), interpolation="nearest")
        ax.add_patch(Circle((pt[0], pt[2]), NEEDLE_R, fill=False, ec="#dc2626" if dd < NEEDLE_R else "#16a34a", lw=3))
        ax.plot(pt[0], pt[2], "o", color="#2563eb" if j else "#374151", ms=7)
        qq = q0[i] if j == 0 else q1[i]
        ax.annotate("", xy=(qq[0], qq[2]), xytext=(pt[0], pt[2]), arrowprops=dict(arrowstyle="<->", color="k", lw=1.6))
        ax.text(pt[0], pt[2] + 1.2, f"노즐 끝 ↔ 지그 {dd:.2f} mm\n(니들 반경 {NEEDLE_R} mm)", ha="center", fontsize=12.5,
                color="#b91c1c" if dd < NEEDLE_R else "#166534", bbox=dict(fc="white", ec="none", alpha=0.85))
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.plot([xs2[0] + 0.2, xs2[0] + 1.2], [zs2[-1] - 0.3, zs2[-1] - 0.3], color="k", lw=4)
        ax.text(xs2[0] + 0.7, zs2[-1] - 0.45, "1 mm", ha="center", fontsize=11)
        ax.set_title(f"② {nm} (위에서 확대, 원 = 니들 끝 Ø0.72)", fontsize=12.5, loc="left")

    # ③ 단면 (법선 + 지그 방향 평면)
    ax = fig.add_subplot(gs[0, 2])
    e_v = NW[i] / np.linalg.norm(NW[i])
    e_u = toward - (toward @ e_v) * e_v; e_u /= np.linalg.norm(e_u)
    pn = np.cross(e_u, e_v)
    for V_, T_, col, ls, lw in ((jig["vertices"], jig["triangles"], "#4b5563", "-", 2.2), (cr["vertices"], cr["triangles"], "#9ca3af", "--", 1.6),
                                (Vc2, cr["triangles"], "#b45309", "-", 2.2)):
        for sgm in slice_mesh(V_, T_, S2[i], pn, e_u, e_v, 6.0):
            ax.plot(*np.array(sgm).T, color=col, ls=ls, lw=lw)
    for pt, nn, col, txt in ((S[i], NW[i], "#6b7280", "원래 노즐"), (S2[i], N2[i], "#2563eb", "A안 노즐")):
        nn = nn / np.linalg.norm(nn)
        c = np.array([(pt - S2[i]) @ e_u, (pt - S2[i]) @ e_v]); ax_ = np.array([nn @ e_u, nn @ e_v]); perp = np.array([-ax_[1], ax_[0]])
        poly = [c + perp * NEEDLE_R, c + perp * NEEDLE_R + ax_ * 3.0, c - perp * NEEDLE_R + ax_ * 3.0, c - perp * NEEDLE_R]
        ax.add_patch(Polygon(poly, closed=True, fc=col, alpha=0.35, ec=col, lw=1.5))
        ax.text(*(c + ax_ * 3.15 + perp * (0.55 if col == "#6b7280" else -0.55)), txt, ha="center", fontsize=11.5, color=col)
    ax.annotate(f"정합 위치대로면 부품이\n지그 벽 속으로 들어감\n(실물로는 불가능)", xy=(0.2, -0.6), xytext=(0.55, -1.75), fontsize=11, color="#b91c1c",
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.4), bbox=dict(fc="white", ec="none", alpha=0.85))
    ax.set_aspect("equal"); ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.0, 4.0)
    ax.set_xlabel("← 부품 안쪽 | 가장 가까운 지그 쪽 → (mm)", fontsize=11); ax.set_ylabel("표면 법선 방향 (mm, ↑ 니들 쪽)", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(handles=[plt.Line2D([], [], color="#4b5563", lw=2.2, label="지그 판 단면 (안 움직임)"),
                       plt.Line2D([], [], color="#9ca3af", ls="--", lw=1.6, label="COVER_REAR 설계 위치"),
                       plt.Line2D([], [], color="#b45309", lw=2.2, label="COVER_REAR 정합된 위치"),
                       Patch(fc="#6b7280", alpha=0.35, label="원래 니들"), Patch(fc="#2563eb", alpha=0.35, label="A안 니들")],
              loc="lower left", fontsize=10, framealpha=0.95)
    ax.set_title("③ 같은 점의 단면", fontsize=12.5, loc="left")

    # 설명 패널
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
    rot = float(np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1))))
    txt = (f"왜 A안에서 니들이 지그에 닿나?  (예: {ser}, label {lab[i]})\n\n"
           f"1. 경로 생성기는 설계 위치의 부품과 지그를 보고\n    노즐 끝을 지그에서 {d0[i]:.2f} mm 떨어지게 경로를 만들었다.\n\n"
           f"2. 정합해 보니 실제 COVER_REAR 는 설계보다 {rot:.2f}° 기울고 옮겨져,\n    이 자리에서 지그 쪽으로 {move @ toward:.2f} mm 다가가 있다.\n\n"
           f"3. A안은 경로를 '부품과 같이' 옮긴다. 지그는 그대로다.\n    → 남는 여유 {d1[i]:.2f} mm < 니들 반경 {NEEDLE_R} mm\n    → 니들 끝 테두리가 지그에 걸린다 (지그에 접착제·충돌).\n\n"
           f"4. 같은 일이 지그와 맞닿는 가장자리 label {', '.join(map(str, sorted(set(lab[bad].tolist()))))}\n    의 {bad.sum()}개 점에서 생긴다. 원래 경로에서는 0개였다.\n\n"
           "핵심: 생성기가 확보한 '지그와의 여유'는 설계 배치 기준이다.\n"
           "A안은 부품이 지그에 대해 움직인 만큼 그 여유를 그대로 잃는다.\n\n"
           f"그런데 정합 위치대로 놓으면 COVER_REAR 꼭짓점 {pen1[0]:,}개({pen1[0] / len(Vc2):.0%})가\n"
           f"지그 속으로 최대 {pen1[1]:.2f} mm 들어간다 (설계 위치: {pen0[0]:,}개, {pen0[1]:.2f} mm).\n"
           "실물은 지그를 파고들 수 없으므로, 이 '지그 쪽 이동'의 상당 부분은\n"
           "정합(지그 대비 부품 위치) 오차나 CAD-실물 차이로 봐야 한다.\n"
           "A안은 그 오차까지 그대로 경로에 옮긴다.\n\n"
           "→ A안에는 보정 뒤 지그·자석 여유 검사가 필수이고,\n    부족한 label 은 안쪽으로 밀거나 재생성(C안)해야 한다.")
    ax.text(0.0, 1.0, txt, va="top", fontsize=12.5, linespacing=1.45)

    fig.suptitle(f"A안(경로 보정)을 쓰면 왜 니들 간섭이 생기나 — bonding_path1026 path1(COVER_REAR) · {ser} R12 정합", fontsize=16, y=0.96)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"needle_explain_{ser}.png"
    fig.savefig(f, dpi=100, bbox_inches="tight"); plt.close(fig)
    rec = dict(series=ser, source=str(src), worst_seq=i, label=int(lab[i]), clear_nominal_mm=float(d0[i]), clear_corrected_mm=float(d1[i]),
               move_mm=move.tolist(), move_toward_jig_mm=float(move @ toward), M_rot_deg=rot, n_bad=int(bad.sum()),
               labels_bad=sorted(set(lab[bad].tolist())), cover_rear_inside_jig_nominal=pen0, cover_rear_inside_jig_registered=pen1)
    f.with_suffix(".json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    print(f, rec)


if __name__ == "__main__":
    main()
