"""침투·휨 위치 확대 3D 그림 (Y3NP 등 휨 정합 결과 설명용, 사용자 요청 2026-10-29: 침투 위치와 크게 휜 위치를 쉽게).

구역마다 한 장(2×2): (a) 강체 정합 직후 — 지그 쪽에서 본 부품 접촉면(지그는 숨김), 색 = 휜 지그 속 깊이
                 (b) 휨(비침투 적합) 후 — 같은 시점, 남은 침투 깊이
                 (c) 휨 후 형상 — 국소 변형률(색) + 강체 위치 형상(반투명 파랑), 위·바깥에서 비스듬히
                 (d) 단면 — 최심 침투점을 지나는 수직 단면에서 지그 / 강체 위치 / 휨 후 / 설계 위치 윤곽선
+ 전체 위치 지도(위에서 본 변형률, 구역 상자).
좌표: 지그 기준 W (mm). 강체 = G·v, 휨 후 = G·(v + d), G = T_jig·T_WC_b⁻¹. 침투 깊이 = 휜 지그(jig_warp) 부호 거리의 음수.
변형률 = shape_metrics 와 같은 변 길이 변화율(꼭짓점별 인접 변 최대). 렌더: Open3D OffscreenRenderer.
사용 (src 에서): SG_SERIES=v8 SG_PCD_FILTER=guided1.0 ../.venv/bin/python viz_pen_bend_3d.py <EXP_ID>
출력: EXP_DIR/<EXP_ID>/pen_bend/{overview.png, region{k}.png, regions.json}
"""
from __future__ import annotations

import json
import sys

import matplotlib
import numpy as np
import open3d as o3d
import open3d.visualization.rendering as rendering

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from cad_io import load_cached  # noqa: E402
from common import rdir  # noqa: E402
from expt import BODY_NAMES, EXP_DIR  # noqa: E402
from jig_warp import signed_distance, warp_vertices, warped_jig_scene  # noqa: E402
from nonrigid import DeformableBody  # noqa: E402
from scene import CAD_CACHE, transform  # noqa: E402
from segment import BODIES  # noqa: E402
from viz_3d_html import vertex_strain_flip  # noqa: E402

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

TOL = 0.1
# 구역: (이름, 중심 W, 반폭 xyz, 주 body) — 강체 침투 영역과 휨 변형률 핫스팟(Y3NP_R12_selv4 분석)이 겹치는 곳
REGIONS = [
    ("TEMPLE_L 경첩 쪽 끝", (-46.0, 25.5, -46.5), (10.0, 7.0, 9.0), 2),
    ("COVER_REAR 아래 가운데 (좌우 벽)", (0.5, 25.5, -52.0), (21.0, 7.5, 12.0), 1),
    ("TEMPLE_R 경첩 쪽 끝", (47.5, 24.5, -49.0), (8.0, 6.5, 8.0), 3),
    ("TEMPLE_L 끝 (다리 끝)", (-71.0, 22.5, 81.0), (7.0, 6.0, 8.0), 2),
]
DEPTH_CM = LinearSegmentedColormap.from_list("depth", ["#fee08b", "#fc8d59", "#d73027", "#67000d"])
STRAIN_CM = LinearSegmentedColormap.from_list("strain", ["#fee08b", "#fc8d59", "#d73027", "#67000d"])
BASE = np.array([0.60, 0.71, 0.86])
DEPTH_MAX = 0.8
STRAIN_LO, STRAIN_HI = 0.01, 0.30


def depth_colors(dep):
    c = np.tile(BASE, (len(dep), 1))
    m = dep > TOL
    c[m] = DEPTH_CM(np.clip((dep[m] - TOL) / (DEPTH_MAX - TOL), 0, 1))[:, :3]
    return c


def strain_t(s):
    return np.clip(np.log10(np.maximum(s, 1e-6) / STRAIN_LO) / np.log10(STRAIN_HI / STRAIN_LO), 0, 1)


def strain_colors(s):
    c = np.tile(BASE, (len(s), 1))
    m = s > STRAIN_LO
    c[m] = STRAIN_CM(strain_t(s[m]))[:, :3]
    return c


def crop(V, T, lo, hi, any_vertex=False):
    """상자 안 삼각형만. any_vertex=True 면 꼭짓점 하나라도 안이면 통째로 유지(긴 삼각형이 빠져 생기는 톱니 잔상 방지)."""
    inb = np.all((V >= lo) & (V <= hi), axis=1)
    keep = inb[T].any(1) if any_vertex else inb[T].all(1)
    Tk = T[keep]
    used = np.unique(Tk)
    remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    return used, remap[Tk]


def o3d_mesh(V, T, colors=None):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(T.astype(np.int32)))
    m.compute_triangle_normals()
    m = m.compute_vertex_normals()
    if colors is not None:
        m.vertex_colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))
    return m


def render(objs, center, eye, up, size=(1000, 760), fov=28.0):
    r = rendering.OffscreenRenderer(*size)
    r.scene.set_background([1, 1, 1, 1])
    r.scene.show_skybox(False)
    vd = np.asarray(center, float) - np.asarray(eye, float); vd /= np.linalg.norm(vd)
    r.scene.set_lighting(rendering.Open3DScene.LightingProfile.SOFT_SHADOWS, (0.6 * vd + 0.4 * np.array([0.3, -1.0, 0.2])).tolist())
    for k, (g, mat) in enumerate(objs):
        r.scene.add_geometry(f"g{k}", g, mat)
    r.setup_camera(fov, list(center), list(eye), list(up))
    img = np.asarray(r.render_to_image())
    del r
    return img


def mat_lit():
    m = rendering.MaterialRecord(); m.shader = "defaultLit"; m.base_roughness = 0.75
    return m


def mat_glass(alpha=0.32):
    m = rendering.MaterialRecord(); m.shader = "defaultLitTransparency"
    m.base_color = [0.62, 0.66, 0.72, alpha]; m.base_roughness = 0.9
    return m


def mat_ghost(alpha=0.28):
    m = rendering.MaterialRecord(); m.shader = "defaultLitTransparency"
    m.base_color = [0.15, 0.35, 0.85, alpha]; m.base_roughness = 0.8
    return m


def mat_line(color, width=1.2):
    m = rendering.MaterialRecord(); m.shader = "unlitLine"; m.line_width = width; m.base_color = list(color) + [1.0]
    return m


def slice_segments(V, T, p0, nrm):
    """평면(p0, nrm)과 메쉬의 교선 선분 (k, 2, 3)."""
    s = (V - p0) @ nrm
    sT = s[T]
    cross = (sT.min(1) < 0) & (sT.max(1) > 0)
    segs = []
    for tri, st in zip(T[cross], sT[cross]):
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if (st[i] < 0) != (st[j] < 0):
                t = st[i] / (st[i] - st[j])
                pts.append(V[tri[i]] + t * (V[tri[j]] - V[tri[i]]))
        if len(pts) == 2:
            segs.append(pts)
    return np.array(segs).reshape(-1, 2, 3)


def main(exp):
    d = EXP_DIR / exp
    out = d / "pen_bend"; out.mkdir(exist_ok=True)
    cad = load_cached(CAD_CACHE)
    wz = np.load(rdir("f002") / "jig_warp.npz"); coef, deg = wz["coef"], int(wz["degree"])
    JW = warped_jig_scene(cad, coef, deg)
    jig = [p for p in cad if p["group"] == "jig"][0]
    Vj = warp_vertices(jig["vertices"], coef, deg); Tj = jig["triangles"]
    T_jig = np.load(rdir("f002") / "eval_sets.npz")["T_jig"]
    Tz = np.load(d / "transforms.npz"); Dz = np.load(d / "deformed_vertices.npz")

    def sd(Y):
        return signed_distance(JW, Y)

    B = {}
    for b in (1, 2, 3, 4, 5):
        parts_b = [p for p in cad if p["name"] in BODIES[b][1]]
        db = DeformableBody(parts_b)
        V = np.vstack([Dz[f"V_body{b}_part{k}"] for k in range(len(parts_b))])
        G = T_jig @ np.linalg.inv(Tz[f"T_WC_body{b}"])
        Yr, Yb = transform(G, db.V0), transform(G, V)
        sr, nr = sd(Yr); sb, _ = sd(Yb); sn, _ = sd(db.V0)
        vs, flip, _ = vertex_strain_flip(db.V0, V, db.T)
        B[b] = dict(T=db.T, V0=db.V0, Yr=Yr, Yb=Yb, dep_r=np.maximum(0, -sr), dep_b=np.maximum(0, -sb), dep_n=np.maximum(0, -sn),
                    nr=nr, strain=vs, bend=np.linalg.norm(V - db.V0, axis=1))
        print(f"{BODY_NAMES[b]} 준비", flush=True)

    # ---- 전체 위치 지도 (위에서 본 X–Z, 휨 후 변형률) ----
    fig, ax = plt.subplots(figsize=(9, 10.5))
    rng = np.random.default_rng(0)
    jsel = rng.choice(len(Vj), 60000, replace=False)
    ax.scatter(Vj[jsel, 0], Vj[jsel, 2], s=0.3, c="#d5d8dd", lw=0, rasterized=True)
    for b in (1, 2, 3, 4, 5):
        Y, s = B[b]["Yb"], B[b]["strain"]
        o = np.argsort(s)
        sel = o[:: max(1, len(o) // 40000)]
        sel = np.unique(np.r_[sel, o[-3000:]])
        col = strain_colors(s[sel])
        ax.scatter(Y[sel, 0], Y[sel, 2], s=0.8, c=col, lw=0, rasterized=True)
    for k, (nm, c, h, _) in enumerate(REGIONS, 1):
        ax.add_patch(Rectangle((c[0] - h[0], c[2] - h[2]), 2 * h[0], 2 * h[2], fill=False, ec="#1f4fd1", lw=2))
        ax.text(c[0] - h[0], c[2] - h[2] - 1.5, f"{k}", color="#1f4fd1", fontsize=15, fontweight="bold", va="top")
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xlabel("X (mm)"); ax.set_ylabel("Z (mm)")
    ax.set_title(f"휨(비침투) 후 국소 변형률 — 위에서 본 전체 ({exp})\n파란 상자 = 확대 구역, 회색 = 지그", fontsize=12)
    sm = plt.cm.ScalarMappable(cmap=STRAIN_CM, norm=matplotlib.colors.LogNorm(STRAIN_LO * 100, STRAIN_HI * 100))
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02); cb.set_label("국소 변형률 (%) — 1 % 미만은 파랑(정상)")
    cb.set_ticks([1, 2, 5, 10, 20, 30]); cb.set_ticklabels(["1", "2", "5", "10", "20", "30"])
    fig.tight_layout(); fig.savefig(out / "overview.png", dpi=130); plt.close(fig)

    info = []
    for k, (nm, c, h, bmain) in enumerate(REGIONS, 1):
        c = np.array(c); h = np.array(h)
        lo, hi = c - h, c + h
        lo_c, hi_c = lo - 1.0, hi + 1.0
        # 구역 안 최심 강체 침투점 (주 body 우선)
        best = None
        for b in (bmain,) + tuple(x for x in (1, 2, 3, 4, 5) if x != bmain):   # 주 body 안에 점이 있으면 그 body 에서
            Yr = B[b]["Yr"]; inb = np.nonzero(np.all((Yr >= lo) & (Yr <= hi), axis=1))[0]
            if len(inb):
                j = inb[np.argmax(B[b]["dep_r"][inb])]
                if best is None or B[b]["dep_r"][j] > best[2]:
                    best = (b, j, B[b]["dep_r"][j])
                if b == bmain:
                    break
        bp, jp, dmax = best
        p0 = B[bp]["Yr"][jp]; nwall = B[bp]["nr"][jp]
        dist = np.linalg.norm(h) * 2.6
        # 시점 1: 지그 쪽에서 부품 접촉면을 바로 봄 (지그는 그리지 않음) — 침투면이 보이도록
        v_in = -nwall / np.linalg.norm(nwall)
        up_in = [0, 0, -1] if abs(v_in[1]) > 0.9 else [0, 1, 0]
        eye_in = c + v_in * dist
        # 시점 2: 위 + 벽 바깥쪽에서 비스듬히 — 찌그러진 형상이 보이도록
        eye_dir = nwall * np.array([1, 0, 1]); eye_dir = eye_dir / max(np.linalg.norm(eye_dir), 1e-9)
        eye_dir = 0.75 * eye_dir + np.array([0, 1.0, 0]); eye_dir /= np.linalg.norm(eye_dir)
        eye_out = c + eye_dir * dist
        uj, Tjc = crop(Vj, Tj, lo_c, hi_c)
        jmesh = o3d_mesh(Vj[uj], Tjc)
        stats = dict(region=nm, center=c.tolist())
        layers = {"rigid_pen": [], "bent_pen": [], "bent_strain": []}
        lo_v, hi_v = c - 1.6 * h, c + 1.6 * h        # 부품 표시 범위 (화면 밖까지 넉넉히, 꼭짓점 하나라도 안이면 유지)
        for b in (1, 2, 3, 4, 5):
            ur, Tr = crop(B[b]["Yr"], B[b]["T"], lo_v, hi_v, any_vertex=True)
            ub, Tb_ = crop(B[b]["Yb"], B[b]["T"], lo_v, hi_v, any_vertex=True)
            if len(Tr):
                layers["rigid_pen"].append((o3d_mesh(B[b]["Yr"][ur], Tr, depth_colors(B[b]["dep_r"][ur])), mat_lit()))
            if len(Tb_):
                layers["bent_pen"].append((o3d_mesh(B[b]["Yb"][ub], Tb_, depth_colors(B[b]["dep_b"][ub])), mat_lit()))
                layers["bent_strain"].append((o3d_mesh(B[b]["Yb"][ub], Tb_, strain_colors(B[b]["strain"][ub])), mat_lit()))
            if len(Tr):   # 강체 위치 형상 (반투명 파랑) — 휨 전후 비교
                layers["bent_strain"].append((o3d_mesh(B[b]["Yr"][ur], Tr), mat_ghost()))
            inb = np.all((B[b]["Yr"] >= lo) & (B[b]["Yr"] <= hi), axis=1)
            if inb.any():
                stats.setdefault("bodies", {})[BODY_NAMES[b]] = dict(
                    depth_rigid_max=float(B[b]["dep_r"][inb].max()), n_pen_rigid=int((B[b]["dep_r"][inb] > TOL).sum()),
                    depth_bent_max=float(B[b]["dep_b"][inb].max()), n_pen_bent=int((B[b]["dep_b"][inb] > TOL).sum()),
                    depth_design_max=float(B[b]["dep_n"][inb].max()),
                    strain_max=float(B[b]["strain"][inb].max()), bend_max=float(B[b]["bend"][inb].max()))
        imgs = [render(layers["rigid_pen"], c, eye_in, up_in),          # 지그는 빼고 접촉면을 바로 봄 (지그 위치는 (d) 단면)
                render(layers["bent_pen"], c, eye_in, up_in),
                render(layers["bent_strain"], c, eye_out, [0, 1, 0])]
        # 단면
        if abs(nwall[1]) > 0.9:
            pn = np.array([1.0, 0, 0]) if h[0] < h[2] else np.array([0, 0, 1.0])
        else:
            pn = np.cross(nwall, [0, 1, 0]); pn /= np.linalg.norm(pn)
        uax = np.cross([0, 1, 0], pn); uax /= np.linalg.norm(uax)
        win = 5.0

        def to2d(S):
            return np.stack([(S - p0) @ uax, (S - p0)[..., 1]], -1)

        def local(S):
            q = to2d(S)
            return S[np.all(np.abs(q).max(1) < win * 1.6, axis=1)] if len(S) else S

        lo_s, hi_s = p0 - 9, p0 + 9
        uj2, Tj2 = crop(Vj, Tj, lo_s, hi_s)
        sj = local(slice_segments(Vj[uj2], Tj2, p0, pn))
        fig_s = []
        for b in (1, 2, 3, 4, 5):
            for key in ("V0", "Yr", "Yb"):
                Y = B[b][key]
                u, Tc = crop(Y, B[b]["T"], lo_s, hi_s)
                if len(Tc):
                    S = local(slice_segments(Y[u], Tc, p0, pn))
                    if len(S):
                        fig_s.append((b, key, S))

        # ---- 조립 (2 × 2) ----
        fig = plt.figure(figsize=(17, 14.5))
        gs = fig.add_gridspec(2, 2, wspace=0.03, hspace=0.16, left=0.01, right=0.99, top=0.92, bottom=0.08)
        ax1, ax2, ax4, ax3 = (fig.add_subplot(gs[i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
        main_b = stats.get("bodies", {}).get(BODY_NAMES[bmain], {})
        ax1.imshow(imgs[0]); ax1.axis("off")
        ax1.set_title(f"(a) 강체 정합 직후 — 지그 쪽에서 본 부품 접촉면 (지그는 숨김), 빨강 = 지그 속으로 들어간 부분\n"
                      f"{BODY_NAMES[bmain]} 최대 {main_b.get('depth_rigid_max', 0):.2f} mm (설계 위치 그대로여도 {main_b.get('depth_design_max', 0):.2f} mm)",
                      fontsize=12)
        ax2.imshow(imgs[1]); ax2.axis("off")
        ax2.set_title(f"(b) 휨(비침투) 후 — 같은 시점, 남은 침투\n{BODY_NAMES[bmain]} 최대 {main_b.get('depth_bent_max', 0):.2f} mm "
                      f"(허용 0.1 mm 넘는 꼭짓점 {main_b.get('n_pen_rigid', 0):,} → {main_b.get('n_pen_bent', 0):,})", fontsize=12)
        ax4.imshow(imgs[2]); ax4.axis("off")
        ax4.set_title(f"(c) 휨(비침투) 후 형상 — 색 = 국소 변형률, 반투명 파랑 = 강체 위치 원래 형상\n"
                      f"{BODY_NAMES[bmain]} 최대 변형률 {main_b.get('strain_max', 0) * 100:.0f} %, 최대 휨 {main_b.get('bend_max', 0):.2f} mm "
                      f"(정상 범위 ≤ 1 %)", fontsize=12)
        # 단면 그림
        for S in sj:
            q = to2d(S); ax3.plot(q[:, 0], q[:, 1], color="#555c66", lw=1.6, solid_capstyle="round")
        sty = {"V0": dict(color="#9aa3ad", lw=1.0, ls=(0, (2, 2))), "Yr": dict(color="#1f4fd1", lw=1.6), "Yb": dict(color="#e07b00", lw=1.6)}
        for b, key, S in fig_s:
            q = to2d(S)
            for seg, qq in zip(S, q):
                ax3.plot(qq[:, 0], qq[:, 1], **sty[key])
            if key == "Yr":   # 지그 속(허용 0.1 mm 초과) 부분 빨강
                mid = S.mean(1); s_mid, _ = sd(mid)
                bad = s_mid < -TOL
                for qq in q[bad]:
                    ax3.plot(qq[:, 0], qq[:, 1], color="#d7191c", lw=3.2, solid_capstyle="round")
        q0 = to2d(p0[None])[0]
        ax3.annotate(f"최심 {dmax:.2f} mm", xy=q0, xytext=(q0[0] + 1.2, q0[1] + 2.2), fontsize=10.5, color="#d7191c",
                     arrowprops=dict(arrowstyle="->", color="#d7191c"))
        ax3.set_xlim(-win, win); ax3.set_ylim(-win, win); ax3.set_aspect("equal")
        ax3.grid(alpha=0.25); ax3.set_xlabel("단면 가로 (mm)"); ax3.set_ylabel("높이 Y (mm)")
        from matplotlib.lines import Line2D
        ax3.legend(handles=[Line2D([], [], color="#555c66", lw=1.6, label="지그 (휜 지그)"),
                            Line2D([], [], color="#1f4fd1", lw=1.6, label="부품: 강체 정합 위치"),
                            Line2D([], [], color="#d7191c", lw=3.2, label="  └ 지그 속 (0.1 mm 초과)"),
                            Line2D([], [], color="#e07b00", lw=1.6, label="부품: 휨(비침투) 후"),
                            Line2D([], [], color="#9aa3ad", lw=1.0, ls=(0, (2, 2)), label="부품: 설계 위치")],
                   loc="lower left", fontsize=9, framealpha=0.9)
        ax3.set_title("(d) 가장 깊은 침투점을 지나는 수직 단면", fontsize=12)
        # 색 막대
        cax1 = fig.add_axes([0.08, 0.035, 0.34, 0.012]); cax2 = fig.add_axes([0.58, 0.035, 0.34, 0.012])
        cb1 = fig.colorbar(plt.cm.ScalarMappable(cmap=DEPTH_CM, norm=plt.Normalize(TOL, DEPTH_MAX)), cax=cax1, orientation="horizontal")
        cb1.set_label("(a)(b) 침투 깊이 (mm) — 0.1 mm 이하는 파랑(정상)", fontsize=10.5)
        cb2 = fig.colorbar(plt.cm.ScalarMappable(cmap=STRAIN_CM, norm=matplotlib.colors.LogNorm(STRAIN_LO * 100, STRAIN_HI * 100)), cax=cax2,
                           orientation="horizontal")
        cb2.set_ticks([1, 2, 5, 10, 20, 30]); cb2.set_ticklabels(["1", "2", "5", "10", "20", "30"])
        cb2.set_label("(c) 국소 변형률 (%) — 1 % 미만은 파랑(정상, 플라스틱 한계 ~1 %)", fontsize=10.5)
        fig.suptitle(f"구역 {k}. {nm}   (좌표 = 지그 기준 W, mm)", fontsize=15, y=0.985)
        fig.savefig(out / f"region{k}.png", dpi=110); plt.close(fig)
        stats.update(deepest=dict(body=BODY_NAMES[bp], depth=float(dmax), point=p0.tolist(), wall_normal=nwall.tolist()))
        info.append(stats)
        print(f"구역 {k} {nm}: {json.dumps(stats.get('bodies', {}), ensure_ascii=False)}", flush=True)
    (out / "regions.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Y3NP_R12_selv4")
