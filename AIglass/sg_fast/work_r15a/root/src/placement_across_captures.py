"""촬영별 부품 배치오차 비교 (지그 기준, R12 부품별 강체 자세).

배치오차 = 지그에 놓인 실제 부품 자세 − 설계(CAD) 자세. 각 촬영의 지그 정합(T_jig)으로 W 를 잡고,
부품별 강체 정합(R12, T_body)에서 A = inv(T_body · inv(T_jig)) 가 설계 위치 → 실제 위치 변환이다.
부품 표면점 p 의 배치오차 벡터 = A(p) − p.  W: X = 좌우, Y = 위(+), Z = 앞(−)/뒤(+, 템플 끝).

출력: results/placement_all/{placement.json, placement_topview.png, placement_summary.png}
실행: ../.venv/bin/python placement_across_captures.py   (시리즈 환경변수 불필요)
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("SG_SERIES", "v4")  # CAD 메쉬(f001_v4)만 쓴다. 촬영별 입력은 아래에서 직접 읽는다.

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from cad_io import load_cached  # noqa: E402
from common import RESULTS  # noqa: E402
from segment import BODIES  # noqa: E402

OUT = RESULTS / "placement_all"
OUT.mkdir(parents=True, exist_ok=True)

# 독립 놓임(촬영) 하나당 시리즈 하나. 같은 PCD 를 쓰는 중복 시리즈(v4/v6/v10)는 뺀다.
CAPTURES = [
    ("v8", "10-27 11:59", "zivid_20261027_115940", "참고용 촬영(렌즈 위 뜬 점)"),
    ("v5", "10-27 22:30", "1027_median7_2230", "7장 중첩·저해상도(점 간격 0.73 mm) → 정확도 낮음"),
    ("v7", "10-28 16:26", "E1_1028_1626", ""),
    ("v9", "10-29 23:11", "zivid_20261029_231121", "스피커 없음"),
    ("v11", "10-29 23:23", "zivid_20261029_232304", "스피커 없음"),
    ("v12", "10-30 10:28", "zivid_20261030_102829", "스피커 없음"),
    ("v13", "10-30 12:55", "zivid_20261030_125510", "새 촬영"),
]
HOUSINGS = (1, 2, 3)
SPK = (4, 5)
SPK_MIN_PTS = 4000  # 이보다 적으면 스피커가 지그에 없는 촬영으로 본다 (없는 촬영 346–1472 점, 있는 촬영 5811–7568 점)
KO = {"COVER_REAR": "앞테(COVER_REAR)", "TEMPLE_L": "왼 템플(TEMPLE_L)", "TEMPLE_R": "오른 템플(TEMPLE_R)",
      "SPK_R": "오른 스피커", "SPK_L": "왼 스피커"}

# 팔레트 (dataviz 기준 팔레트: 텍스트 토큰, 순차 = 파랑 한 색상, 범주 1–3)
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
CIRC = "①②③④⑤⑥⑦⑧⑨"
BODY_COL = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#e3eefb", "#9cc3ef", "#4c8fdf", "#2a78d6", "#1b4f91", "#0e2b52"])


def _font():
    p = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURF,
                         "axes.facecolor": SURF, "savefig.facecolor": SURF})


def tr(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


def sample_surface(V, F, n, rng):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    k = rng.choice(len(F), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    f = u + v > 1
    u[f], v[f] = 1 - u[f], 1 - v[f]
    return a[k] + u[:, None] * (b[k] - a[k]) + v[:, None] * (c[k] - a[k])


def load_geometry():
    parts = load_cached(RESULTS / "f001_v4")
    rng = np.random.default_rng(0)
    S = {}
    for b, (nm, names) in BODIES.items():
        ps = [p for p in parts if p["name"] in names]
        S[b] = np.vstack([sample_surface(p["vertices"], p["triangles"], 120_000 if b in HOUSINGS else 30_000, rng) for p in ps])
    jig = [p for p in parts if p["group"] == "jig"]
    J = np.vstack([sample_surface(p["vertices"], p["triangles"], 40_000, rng) for p in jig])
    return S, J


def compute(S):
    rows = []
    for s, when, pcd, note in CAPTURES:
        e = np.load(RESULTS / f"f002_{s}" / "eval_sets.npz")
        Tj, lab, val = e["T_jig"], e["label"], e["valid"]
        Tz = np.load(RESULTS / f"experiments_{s}" / "R12_piecewise_tukey_multistart" / "transforms.npz")
        r = dict(series=s, when=when, pcd=pcd, note=note, bodies={})
        for b, (nm, _) in BODIES.items():
            npts = int(((lab == b) & val).sum())
            if b in SPK and npts < SPK_MIN_PTS:
                continue
            A = np.linalg.inv(Tz[f"T_WC_body{b}"] @ np.linalg.inv(Tj))
            D = tr(A, S[b]) - S[b]
            c = D.mean(0)
            rv = np.degrees(Rotation.from_matrix(A[:3, :3]).as_rotvec())
            mag = np.linalg.norm(D, axis=1)
            r["bodies"][nm] = dict(
                n_points=npts, A=A.tolist(),
                centroid_shift_mm=dict(x=float(c[0]), y_up=float(c[1]), z=float(c[2]),
                                       planar=float(np.hypot(c[0], c[2]))),
                rotation_deg=float(np.linalg.norm(rv)), yaw_deg=float(rv[1]),
                tilt_deg=float(np.hypot(rv[0], rv[2])),
                surface_disp_mm=dict(mean=float(mag.mean()), p95=float(np.percentile(mag, 95)), max=float(mag.max()),
                                     planar_max=float(np.hypot(D[:, 0], D[:, 2]).max()),
                                     up_max=float(D[:, 1].max()), up_min=float(D[:, 1].min())))
        rows.append(r)
    return rows


def anchors(P, nm):
    """화살표를 그릴 기준점: 긴 축을 따라 양 끝과 가운데."""
    ax = 0 if nm == "COVER_REAR" else 2
    other = 2 - ax
    lo, hi = np.percentile(P[:, ax], [6, 94])
    out = []
    for t in (lo, 0.5 * (lo + hi), hi):
        m = np.abs(P[:, ax] - t) < 1.5
        q = P[m]
        out.append(q[np.argmin(np.abs(q[:, other] - np.median(q[:, other])))])
    return np.array(out)


def raster(P, val, res=0.6, ext=(-80, 80, -90, 90)):
    nx, nz = int((ext[1] - ext[0]) / res), int((ext[3] - ext[2]) / res)
    ix = ((P[:, 0] - ext[0]) / res).astype(int)
    iz = ((P[:, 2] - ext[2]) / res).astype(int)
    G = np.full((nz, nx), np.nan)
    ok = (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz)
    G[iz[ok], ix[ok]] = val[ok]
    return G


def fig_topview(rows, S, J):
    EXT = (-80, 80, -90, 90)
    VMAX = 1.5
    ARROW = 15.0  # 1 mm 배치오차 → 그림에서 15 mm 화살표
    from scipy.ndimage import binary_closing, binary_fill_holes
    jig = raster(J, np.ones(len(J)), 0.6, EXT)
    jig = np.where(binary_fill_holes(binary_closing(~np.isnan(jig), iterations=3)), 0.0, np.nan)
    n = len(rows)
    fig, axs = plt.subplots(2, 4, figsize=(20, 14.5), gridspec_kw=dict(hspace=0.2))
    axs = axs.ravel()
    for k, r in enumerate(rows):
        ax = axs[k]
        ax.imshow(jig, extent=EXT, origin="lower", cmap=ListedColormap([GRID]), interpolation="nearest")
        for b, (nm, _) in BODIES.items():
            if nm not in r["bodies"]:
                if b in SPK:
                    G = raster(S[b], np.zeros(len(S[b])), 0.6, EXT)
                    ax.imshow(np.where(np.isnan(G), np.nan, 1.0), extent=EXT, origin="lower", cmap="Greys", vmin=0,
                              vmax=4, interpolation="nearest")
                continue
            A = np.array(r["bodies"][nm]["A"])
            D = tr(A, S[b]) - S[b]
            G = raster(S[b], np.linalg.norm(D, axis=1), 0.6, EXT)
            im = ax.imshow(G, extent=EXT, origin="lower", cmap=SEQ, vmin=0, vmax=VMAX, interpolation="nearest")
            if b in HOUSINGS:
                P0 = anchors(S[b], nm)
                d = tr(A, P0) - P0
                ax.quiver(P0[:, 0], P0[:, 2], d[:, 0] * ARROW, d[:, 2] * ARROW, angles="xy", scale_units="xy", scale=1,
                          color="#d03b2c", width=0.006, headwidth=4, headlength=4.5, zorder=5)
                ax.scatter(P0[:, 0], P0[:, 2], s=10, c=INK, zorder=6)
        tot = max(v["surface_disp_mm"]["max"] for nm_, v in r["bodies"].items() if nm_ in ("COVER_REAR", "TEMPLE_L", "TEMPLE_R"))
        ax.set_title(f"{CIRC[k]} {r['when']}  ({r['series']})\n본딩 부품 최대 {tot:.2f} mm" + (f"\n{r['note']}" if r["note"] else ""),
                     fontsize=12.5, color=INK, loc="left")
        ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[3], EXT[2])  # 앞테(−Z)가 위
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
    # 마지막 칸: 범례·설명
    ax = axs[n]
    ax.axis("off")
    ax.text(0, 1.0, "읽는 법", fontsize=15, weight="bold", va="top", transform=ax.transAxes)
    ax.text(0, 0.90,
            "• 위에서 내려다본 지그 판(연회색)과 부품.\n"
            "• 부품 색 = 그 자리 표면이 설계 위치에서\n   벗어난 거리(3D, 실제 mm).\n"
            "• 빨간 화살표 = 수평 방향 벗어남\n   (길이 ×15 확대, 아래 1 mm 기준).\n"
            "• 회색 부품 = 그 촬영에 없던 스피커.\n"
            "• 기준: 각 촬영의 지그 정합 좌표,\n   부품별 강체 정합(R12).",
            fontsize=12, va="top", color=INK2, transform=ax.transAxes, linespacing=1.55)
    ax.annotate("", xy=(0.05 + ARROW / 160 * 1.0, 0.18), xytext=(0.05, 0.18), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="#d03b2c", lw=2))
    ax.text(0.05 + ARROW / 160 + 0.03, 0.18, "= 1 mm", va="center", fontsize=12, transform=ax.transAxes)
    cax = ax.inset_axes([0.05, 0.05, 0.8, 0.04])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max")
    cb.set_label("설계 위치에서 벗어난 거리 (mm)", fontsize=11, color=INK2)
    cb.outline.set_visible(False)
    for a in axs[n + 1:]:
        a.axis("off")
    fig.suptitle("촬영별 부품 배치오차 — 지그 기준, 설계(CAD) 대비 실제 놓인 위치", fontsize=19, x=0.01, ha="left", y=0.985)
    fig.text(0.01, 0.95, "위쪽 = 앞테, 아래쪽 = 템플 끝. 화살표 시작점(검은 점) = 각 부품의 양 끝과 가운데.", fontsize=12, color=INK2)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.03, top=0.88, wspace=0.06)
    plt.savefig(OUT / "placement_topview.png", dpi=110)
    plt.close()


def fig_summary(rows):
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], hspace=0.38, wspace=0.22)
    # 1행: 부품 중심 이동 산점도 (위에서 본 방향)
    for j, b in enumerate(HOUSINGS):
        nm = BODIES[b][0]
        ax = fig.add_subplot(gs[0, j])
        for rr in (0.5, 1.0):
            ax.add_patch(plt.Circle((0, 0), rr, fill=False, ls="--", lw=1, color=MUTED))
            ax.text(rr * 0.71, -rr * 0.71, f"{rr:g} mm", fontsize=10, color=MUTED, ha="left", va="top")
        ax.axhline(0, color=GRID, lw=1, zorder=0); ax.axvline(0, color=GRID, lw=1, zorder=0)
        xs = [r["bodies"][nm]["centroid_shift_mm"]["x"] for r in rows]
        zs = [r["bodies"][nm]["centroid_shift_mm"]["z"] for r in rows]
        for k, (r, x, z) in enumerate(zip(rows, xs, zs)):
            weak = r["series"] in ("v5",)
            ax.scatter(x, z, s=330, facecolor=SURF if weak else BODY_COL[b], edgecolor=BODY_COL[b] if weak else SURF,
                       lw=2, zorder=3, alpha=0.95)
            ax.text(x, z, str(k + 1), ha="center", va="center", fontsize=10, weight="bold",
                    color=BODY_COL[b] if weak else "white", zorder=4)
        g = [k for k, r in enumerate(rows) if r["series"] != "v5"]
        mx, mz = np.mean([xs[k] for k in g]), np.mean([zs[k] for k in g])
        sx, sz = np.std([xs[k] for k in g], ddof=1), np.std([zs[k] for k in g], ddof=1)
        ax.text(0.02, 0.98, f"평균(②제외) X {mx:+.2f}, Z {mz:+.2f} mm\n흔들림 σ  X {sx:.2f}, Z {sz:.2f} mm",
                transform=ax.transAxes, fontsize=10.5, color=INK, va="top")
        ax.scatter(mx, mz, marker="+", s=200, c=INK, lw=2, zorder=4)
        ax.scatter(0, 0, marker="x", s=60, c=MUTED, zorder=2)
        ax.set_xlim(-1.2, 1.2); ax.set_ylim(1.4, -1.0); ax.set_aspect("equal")
        ax.set_xlabel("좌우 이동 X (mm)"); ax.set_ylabel("앞뒤 이동 Z (mm, 위 = 뒤쪽 +)")
        ax.set_title(f"{KO[nm]} 중심이 놓인 위치", fontsize=14, loc="left")
        ax.grid(False)
    # 2행: 촬영별 지표 (점 = 촬영, 부품별 색)
    labels = [r["when"] for r in rows]
    xk = np.arange(len(rows))
    specs = [("부품 표면 최대 벗어남 (mm)", lambda v: v["surface_disp_mm"]["max"]),
             ("중심 높이 이동 (mm, + = 지그에서 뜸)", lambda v: v["centroid_shift_mm"]["y_up"]),
             ("회전 크기 (°)", lambda v: v["rotation_deg"])]
    for j, (ttl, f) in enumerate(specs):
        ax = fig.add_subplot(gs[1, j])
        for i, b in enumerate(HOUSINGS):
            nm = BODIES[b][0]
            y = [f(r["bodies"][nm]) for r in rows]
            off = (i - 1) * 0.18
            for k, r in enumerate(rows):
                weak = r["series"] in ("v5",)
                ax.scatter(xk[k] + off, y[k], s=55, facecolor="none" if weak else BODY_COL[b], edgecolor=BODY_COL[b],
                           lw=1.8, zorder=3, label=KO[nm] if k == 0 else None)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(xk); ax.set_xticklabels([f"{CIRC[k]}\n{l.replace(' ', chr(10))}" for k, l in enumerate(labels)], fontsize=9.5)
        ax.set_title(ttl, fontsize=14, loc="left")
        ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if j == 0:
            ax.legend(frameon=False, fontsize=11, loc="upper right")
    fig.suptitle("배치오차 요약 — 촬영 7회(독립 놓임), 본딩 부품 3개", fontsize=19, x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.955, "점 안 숫자 = 촬영 번호(아래 축). 속이 빈 점 ② = 7장 중첩 저해상도 촬영(정확도 낮음). 중심 그림의 × = 설계 위치. 스피커는 촬영마다 있고 없음이 달라 표 파일에만 기록.",
             fontsize=12, color=INK2)
    plt.savefig(OUT / "placement_summary.png", dpi=110, bbox_inches="tight")
    plt.close()


def fig_direction(rows):
    """방향 일관성: 축별 중심 이동(촬영 6회, ②제외) — 늘 같은 쪽인지, 놓임마다 바뀌는지."""
    good = [(k, r) for k, r in enumerate(rows) if r["series"] != "v5"]
    axes_ = [("x", "좌우 X\n(+ = 오른쪽)"), ("z", "앞뒤 Z\n(+ = 뒤쪽)"), ("y_up", "높이\n(+ = 뜸)")]
    fig, axs = plt.subplots(1, 4, figsize=(20, 6.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.9], wspace=0.28))
    for j, b in enumerate(HOUSINGS):
        nm = BODIES[b][0]
        ax = axs[j]
        ax.axhspan(-0.05, 0.05, color=GRID, zorder=0)
        ax.axhline(0, color=MUTED, lw=1)
        for i, (key, lab) in enumerate(axes_):
            v = np.array([r["bodies"][nm]["centroid_shift_mm"][key] for _, r in good])
            xs = i + np.linspace(-0.22, 0.22, len(v))
            ax.scatter(xs, v, s=210, c=BODY_COL[b], edgecolor=SURF, lw=1.5, zorder=3)
            for (k, _), x_, y_ in zip(good, xs, v):
                ax.text(x_, y_, str(k + 1), ha="center", va="center", fontsize=9, color="white", weight="bold", zorder=4)
            npos, nneg = int((v > 0.05).sum()), int((v < -0.05).sum())
            n = len(v)
            if min(npos, nneg) == 0 and max(npos, nneg) >= n - 1:
                verdict_, strong = "늘 같은 쪽", True
            elif min(npos, nneg) <= 1 and max(npos, nneg) >= n - 1:
                verdict_, strong = "대체로 같은 쪽", True
            else:
                verdict_, strong = "놓임마다 바뀜", False
            ax.text(i, 1.0, verdict_ + f"\n+{npos} / -{nneg}", ha="center", va="top",
                    fontsize=11.5, weight="bold" if strong else "normal", color=INK if strong else MUTED)
            ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color=INK, lw=2, zorder=5)
        ax.set_xticks(range(3)); ax.set_xticklabels([a[1] for a in axes_], fontsize=11)
        ax.set_ylim(-0.6, 1.02); ax.set_ylabel("부품 중심 이동 (mm)")
        ax.set_title(KO[nm], fontsize=14, loc="left")
        ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax = axs[3]
    ax.axhline(0, color=MUTED, lw=1)
    for j, b in enumerate(HOUSINGS):
        nm = BODIES[b][0]
        v = np.array([r["bodies"][nm]["yaw_deg"] for _, r in good])
        xs = j + np.linspace(-0.22, 0.22, len(v))
        ax.scatter(xs, v, s=210, c=BODY_COL[b], edgecolor=SURF, lw=1.5, zorder=3)
        for (k, _), x_, y_ in zip(good, xs, v):
            ax.text(x_, y_, str(k + 1), ha="center", va="center", fontsize=9, color="white", weight="bold", zorder=4)
        # 회전이 부품 끝에서 만드는 수평 이동 (반 길이 × 각)
        half = 73.5 if nm == "COVER_REAR" else 67.0
        ax.text(j, 0.62, f"끝 ±{np.radians(np.abs(v).max()) * half:.2f} mm", ha="center", fontsize=10.5, color=INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels(["앞테", "왼 템플", "오른 템플"], fontsize=11)
    ax.set_ylim(-0.6, 0.72); ax.set_ylabel("수평 회전 yaw (°)")
    ax.set_title("수평 회전 — 부호가 놓임마다 바뀜", fontsize=14, loc="left")
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.suptitle("어느 방향이 늘 같고, 어느 방향이 놓일 때마다 바뀌나 — 촬영 6회(②제외), 숫자 = 촬영 번호, 가로 막대 = 평균",
                 fontsize=16, x=0.01, ha="left", y=1.06)
    fig.text(0.01, 0.975, "회색 띠(±0.05 mm) 안은 0 으로 셈. 위 그림의 끝 화살표는 '중심 이동 + 수평 회전'의 합이라, 회전 부호가 바뀌면 방향이 제각각으로 보인다.",
             fontsize=11.5, color=INK2)
    plt.savefig(OUT / "placement_direction.png", dpi=110, bbox_inches="tight")
    plt.close()


def main():
    _font()
    S, J = load_geometry()
    rows = compute(S)
    for r in rows:
        print(r["when"], r["series"], {nm: (round(v["centroid_shift_mm"]["x"], 2), round(v["centroid_shift_mm"]["y_up"], 2),
                                            round(v["centroid_shift_mm"]["z"], 2), round(v["rotation_deg"], 2),
                                            round(v["surface_disp_mm"]["max"], 2)) for nm, v in r["bodies"].items()})
    stats = {}
    for b in HOUSINGS:
        nm = BODIES[b][0]
        good = [r for r in rows if r["series"] != "v5"]
        C = np.array([[r["bodies"][nm]["centroid_shift_mm"][k] for k in ("x", "y_up", "z")] for r in good])
        stats[nm] = dict(n=len(good), mean=C.mean(0).tolist(), std=C.std(0, ddof=1).tolist(),
                         surface_max_max=max(r["bodies"][nm]["surface_disp_mm"]["max"] for r in good),
                         surface_max_median=float(np.median([r["bodies"][nm]["surface_disp_mm"]["max"] for r in good])))
    json.dump(dict(definition=__doc__.split("\n\n")[1], captures=rows, stats_excluding_v5=stats),
              open(OUT / "placement.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    fig_topview(rows, S, J)
    fig_summary(rows)
    fig_direction(rows)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["direction"]:  # 저장된 placement.json 으로 방향 그림만
        _font()
        fig_direction(json.load(open(OUT / "placement.json"))["captures"])
    else:
        main()
