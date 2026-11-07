"""실제 비드 위치(사용자 사진) vs 본딩 경로 vs 정합 — 원인 판정 그림 (사용자 요청 2026-10-30, v13 path4 왼 템플 끝).

사진: 사용자가 파랑(실제 비드)·빨강(원하는 위치)을 그린 IMG_0202 (13:39 촬영, 13:31–13:33 토출).
축척: 사진의 부품 외곽 폭 ↔ 정합 CAD 폭으로 약 185 px/mm (원근·손그림 때문에 ±15 %).
판정 단면: 템플 끝 축(d) 과 가로(u) 단면에서 정합 CAD(R14b)·실측 PCD(v13, 지그 좌표)·보정 경로점·사진 비드 추정 위치.
사용 (src 에서): ../.venv/bin/python bead_offset_check.py <사진 PNG 경로>
"""
import os
import sys

os.environ.setdefault("SG_SERIES", "v13")
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

from cad_io import load_cached  # noqa: E402
from common import RESULTS, ROOT, load_pcd  # noqa: E402
from path_from_registration import C_W2Z, parse_csv  # noqa: E402
from scene import CadScene, transform  # noqa: E402

OUT = RESULTS / "bead_offset_v13_path4"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
PXMM = 185.0
# 사진 측정 (원본 4032×3024 픽셀): 템플 끝 외곽 y 3815, 빨강 y 3740, 파랑 y 3445 / 오른쪽(행 2800) 외곽 x 1400, 빨강 1310, 파랑 1130
PH_TIP = dict(edge=3815, red=3740, blue=3445)
PH_SIDE = dict(edge=1400, red=1310, blue=1130)


def font():
    p = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                         "savefig.facecolor": SURF, "axes.edgecolor": MUTED, "text.color": INK})


def path_W(f):
    d = parse_csv(f)
    R_Y = d["R"] @ C_W2Z
    H = d["header"]
    P = np.array([[float(r[H.index(k)]) for k in "xyz"] for r in d["rows"]])
    typ = np.array([r[H.index("type")] for r in d["rows"]])
    return ((P - d["t"]) @ R_Y)[np.isin(typ, ["start", "path", "end"])]


def main(photo):
    font()
    E = np.load(RESULTS / "f002_v13" / "eval_sets.npz")
    Tj = E["T_jig"]
    X = transform(Tj, load_pcd())[E["valid"]]
    Tb = np.load(RESULTS / "experiments_v13" / "R14b_contact_rigid_face" / "transforms.npz")["T_WC_body2"]
    A = np.linalg.inv(Tb @ np.linalg.inv(Tj))
    parts = load_cached(RESULTS / "f001_v4")
    tl = [q for q in parts if q["name"] == "AG_TEMPLE_LOWER_LEFT:1"][0]
    sc = CadScene(parts=[dict(tl, group="product", vertices=transform(A, tl["vertices"]))], groups=("product",))
    scj = CadScene(parts=[q for q in parts if q["group"] == "jig"], groups=("jig",))
    nom = path_W(ROOT / "data/bonding_path/aiglass_ws_bonding_path1029/path4.csv")
    cor = path_W(RESULTS / "moveit_check_232304/v13/path4/path4.csv")  # 실제 실행 파일
    o = np.array([-70.09, 0.0, 80.0])  # 템플 끝 기준점 (MAGNET_3X5:14 축, 템플 바닥 아래)
    d = np.array([-0.6, 0, 0.8]); d /= np.linalg.norm(d)  # 끝 방향
    u = np.array([0.8, 0, 0.6])  # 사진 오른쪽(+x 쪽 옆면)

    def section(v, w, t):
        O = o[None] + t[:, None] * v[None]; O[:, 1] = 80
        dn = np.tile([0, -1.0, 0], (len(t), 1))
        r1, rj = sc.raycast(O, dn), scj.raycast(O, dn)
        q = X - o
        m = (np.abs(q @ w) < 0.3) & (np.abs(q @ v) < 12)
        pc = cor - o; pn = nom - o
        mc, mn = np.abs(pc @ w) < 0.4, np.abs(pn @ w) < 0.4
        return (np.where(r1["hit"], 80 - r1["t"], np.nan), np.where(rj["hit"], 80 - rj["t"], np.nan),
                (q[m] @ v, X[m, 1]), (pc[mc] @ v, cor[mc, 1]), (pn[mn] @ v, nom[mn, 1]))

    fig = plt.figure(figsize=(21, 13))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.25, 1.25], height_ratios=[1, 1], wspace=0.22, hspace=0.38)
    # (1) 사진
    ax = fig.add_subplot(gs[:, 0])
    im = Image.open(photo).convert("RGB").crop((150, 2350, 1550, 3900))
    ax.imshow(im, extent=(150, 1550, 3900, 2350))
    for y, c, lab in ((PH_TIP["edge"], INK, "부품 끝"), (PH_TIP["red"], "#e34948", "원하는 위치"), (PH_TIP["blue"], "#2a78d6", "실제 비드")):
        ax.axhline(y, xmin=0.25, xmax=0.62, color=c, lw=1.2, ls="--")
    def mm(a, b): return abs(a - b) / PXMM
    ax.annotate("", xy=(880, PH_TIP["blue"]), xytext=(880, PH_TIP["edge"]), arrowprops=dict(arrowstyle="<->", color="#2a78d6", lw=2))
    ax.text(900, (PH_TIP["blue"] + PH_TIP["edge"]) / 2, f"실제 비드: 끝에서\n{mm(PH_TIP['blue'], PH_TIP['edge']):.1f} mm 안", color="white",
            fontsize=12, weight="bold", va="center", bbox=dict(fc="#2a78d6", ec="none", alpha=0.85))
    ax.text(420, 3870, f"원하는 위치(빨강): 끝에서 {mm(PH_TIP['red'], PH_TIP['edge']):.1f} mm 안   계획 경로: 0.8 mm 안",
            fontsize=11.5, color=INK, va="center", bbox=dict(fc="white", ec="none", alpha=0.85))
    ax.annotate("", xy=(PH_SIDE["blue"], 2800), xytext=(PH_SIDE["edge"], 2800), arrowprops=dict(arrowstyle="<->", color="#2a78d6", lw=2))
    ax.text(1150, 2730, f"옆면: 비드 {mm(PH_SIDE['blue'], PH_SIDE['edge']):.1f} mm 안\n(빨강 {mm(PH_SIDE['red'], PH_SIDE['edge']):.1f}, 계획 0.8)",
            fontsize=11.5, color="white", weight="bold", ha="center", va="bottom", bbox=dict(fc="#2a78d6", ec="none", alpha=0.85))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("① 사진 (왼 템플 끝, 13:31 토출) — 외곽 폭으로 축척 ≈185 px/mm", fontsize=13.5, loc="left")

    def draw(ax, t, res, bead_lat, title, xl):
        h1, hj, (pl, py), (cl, cy), (nl, ny) = res
        ax.plot(t, hj, color="#b9b8b3", lw=2.5, label="지그 CAD")
        ax.plot(t, h1, color="#2a78d6", lw=2.2, label="템플 CAD (정합 위치 R14b)")
        ax.scatter(pl, py, s=5, c=INK, label="실측 PCD (v13 촬영)", zorder=3)
        ax.scatter(nl, ny, marker="o", s=70, facecolor="none", edgecolor=MUTED, lw=1.6, zorder=4, label="명목 경로점 (CAD 추출)")
        ax.scatter(cl, cy, marker="v", s=110, c="#e34948", zorder=5, label="보정 경로점 (실제 실행 CSV)")
        for b in bead_lat:
            ax.axvspan(b - 0.2, b + 0.2, color="#2a78d6", alpha=0.18, zorder=0)
            ax.text(b, 27.3, "사진 속\n실제 비드", ha="center", fontsize=10.5, color="#1b4f91", va="top")
        ax.set_xlim(*xl); ax.set_ylim(18.5, 27.5)
        ax.set_xlabel("mm"); ax.set_ylabel("높이 Y (mm)")
        ax.grid(color=GRID, lw=1); ax.set_axisbelow(True)
        ax.set_title(title, fontsize=13.5, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        return h1

    # (2) 끝 방향 단면
    t = np.arange(-8, 8, 0.02)
    res = section(d, u, t)
    end = t[~np.isnan(res[0])].max()
    ax = fig.add_subplot(gs[0, 1:])
    draw(ax, t, res, [end - PH_TIP["edge"] / PXMM + PH_TIP["blue"] / PXMM], "② 템플 끝 방향 단면 (오른쪽 = 끝)", (-6, 7))
    ax.legend(loc="lower left", fontsize=10.5, ncol=2, frameon=False)
    cpt = res[3][0].max()
    ax.annotate("", xy=(end, 25.6), xytext=(cpt, 25.6), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.3))
    ax.text((end + cpt) / 2, 25.75, f"경로 → 끝 {end - cpt:.1f} mm", ha="center", fontsize=11)
    # (3) 가로 단면 (끝에서 4.3 mm)
    t2 = np.arange(-6, 6, 0.02)
    res2 = section(u, d, t2)
    hit = ~np.isnan(res2[0])
    edge_r = t2[hit].max()
    ax = fig.add_subplot(gs[1, 1:])
    draw(ax, t2, res2, [edge_r - (PH_SIDE["edge"] - PH_SIDE["blue"]) / PXMM], "③ 가로 단면 (오른쪽 = 사진의 오른쪽 옆면, 왼쪽 옆면은 카메라 그림자)", (-6, 5))
    fig.suptitle("왼 템플 path4 비드 어긋남 — 경로 추출·정합은 맞고, 실제 비드만 약 1–1.3 mm 앞쪽(경첩 쪽)으로 밀림",
                 fontsize=18, x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.955,
             "판정: 경로점(빨강 ▼)은 CAD 테두리 위(끝에서 0.8 mm 안)에 있고, 정합 CAD(파랑 선)는 실측 PCD(검은 점) 테두리와 0.2–0.3 mm 안에서 겹친다. "
             "실제 비드(파랑 띠)만 그보다 1.2 mm(끝)·0.6 mm(옆) 안쪽 → 경로 CSV 이후 단계(로봇–지그 좌표, 노즐 TCP) 의심.",
             fontsize=12, color=INK2, wrap=True)
    plt.savefig(OUT / "bead_offset_diagnosis.png", dpi=100, bbox_inches="tight")
    plt.close()
    print("tip: path→end", round(end - cpt, 2), "edge_r", round(edge_r, 2))


if __name__ == "__main__":
    main(sys.argv[1])
