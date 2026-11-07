"""실제 템플(안경다리) 길이 vs CAD — 끝 경계 직접 비교 (사용자 요청 2026-10-30: 왼쪽 다리가 CAD 보다 짧은지).

길이 = 경첩 쪽 끝(직선 끝면, CAD z −50.29) ↔ 귀 쪽 끝 꼭지점(CAD z 최대) 거리 (부품 설계 좌표 z 방향, 상면 투영).
- 각 촬영의 R12 부품 자세로 PCD 를 부품 설계 좌표로 옮긴다. 길이 차 = (귀 끝 차) + (경첩 끝 차) 라서 R12 의 길이 방향
  위치 오차(약구속)는 상쇄된다.
- PCD 끝 = 끝 방향 선(가로 띠 ±0.12 mm)마다 그 다리 라벨 점의 가장 바깥 두 번째 점. (높이로 판정하는 안은 귀 쪽 끝이
  지그 받침 위 1 mm 안팎이라 지그·자석 점이 섞여 버렸다.)
- CAD 끝 = 실제 카메라 위치(부품 좌표의 카메라 원점)에서 쏜 광선으로 CAD 를 가상 촬영하되, 실측과 같은 점 간격으로 찍어
  같은 추정(바깥에서 두 번째 점)을 적용한 값(12회 평균). 점 간격 때문에 끝이 안쪽으로 잡히는 치우침이 양쪽에서 상쇄된다.
  입사각 상한(75°/90°)으로 급경사 모따기가 안 찍히는 경우를 함께 본다. 끝 차 = 선별 차의 중앙값.
- 끝 근처 1 mm 안에 PCD 점이 있는 선이 60 % 미만이면 그 끝은 측정 불가(점 손실·그림자)로 둔다.
- 대조: 오른쪽 다리(같은 설계 거울상), 지그 카운터보어 구멍 10개 중심 간 거리(카메라 또는 지그 자체 축척).
출력: results/temple_length/{temple_length.json, temple_length.png}
실행 (src 에서): ../.venv/bin/python temple_length_check.py
"""
from __future__ import annotations

import os

os.environ.setdefault("SG_SERIES", "v13")  # CAD 메쉬(f001_v4)만 공유. 촬영별 입력은 아래에서 직접 읽는다.

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from cad_io import load_cached  # noqa: E402
from common import _INPUTS, RESULTS, load_pcd, save_json  # noqa: E402
from scene import CadScene, transform  # noqa: E402

OUT = RESULTS / "temple_length"
OUT.mkdir(parents=True, exist_ok=True)
CAPTURES = [("v7", "10-28 16:26"), ("v9", "10-29 23:11"), ("v11", "10-29 23:23"), ("v12", "10-30 10:28"),
            ("v13", "10-30 12:55 (path4 본딩)"), ("v14", "10-30 13:56"), ("v15", "10-30 14:32"), ("v8", "10-27 11:59 (참고)")]
BODY = {2: ("TEMPLE_L", "AG_TEMPLE_LOWER_LEFT:1", -1), 3: ("TEMPLE_R", "AG_TEMPLE_LOWER_RIGHT:1", 1)}
THC = (75, 90)       # 가상 촬영 입사각 상한 (deg)
BAND = 0.12          # mm: 선 가로 띠 반폭 (점 간격 0.18 mm)
COVER_MIN = 0.6      # 끝 근처(1 mm) PCD 점이 있는 선 비율 하한
HOLES = [(x, z) for x in (-75, 75) for z in (105, 45, -45, -105)] + [(-15, 105), (15, 105)]
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
COL = {2: "#2a78d6", 3: "#eb6834"}

PARTS = load_cached(RESULTS / "f001_v4")
JIG_PARTS = [p for p in PARTS if p["group"] == "jig"]  # 구멍 축척 대조용


def sim_hits(sc, cam, xr, zr, ytgt, step=0.03):
    """카메라 원점에서 (x, ytgt, z) 격자로 광선 → CAD 맞은 점과 입사각."""
    xs, zs = np.arange(*xr, step), np.arange(*zr, step)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    D = np.c_[X.ravel(), np.full(X.size, ytgt), Z.ravel()] - cam
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    r = sc.raycast(np.tile(cam, (len(D), 1)), D)
    h = r["hit"]
    H = cam + D[h] * r["t"][h, None]
    inc = np.degrees(np.arccos(np.clip(np.abs((r["n"][h] * -D[h]).sum(1)), 0, 1)))
    return H, inc


def term_est(Q, lines, sgn_out):
    """선마다 끝 위치 추정 (PCD·가상 촬영 공통): 띠 안 점의 바깥에서 두 번째 점. 점이 5개 미만이면 NaN."""
    out = []
    for x in lines:
        s = np.sort(sgn_out * Q[np.abs(Q[:, 0] - x) < BAND, 2])
        out.append(s[-2] if len(s) >= 5 else np.nan)
    return np.array(out)


def cad_terms(sc, cam, xr, zr, ytgt, lines, sgn_out, pitch, rng, trials=12):
    """CAD 끝: (a) 조밀 가상 촬영의 가장 바깥 점 = 그림용 CAD 경계, (b) 실측과 같은 점 간격(pitch, 무작위 회전·위치 격자)으로
    가상 촬영해 term_est 를 똑같이 적용한 값의 평균 = 비교 기준 (점 간격 때문에 끝이 안쪽으로 잡히는 치우침을 상쇄)."""
    H, inc = sim_hits(sc, cam, xr, zr, ytgt)
    dense = {t: np.array([(sgn_out * H[(np.abs(H[:, 0] - x) < 0.015) & (inc < t), 2]).max(initial=-np.inf) for x in lines])
             for t in THC}
    est = {t: [] for t in THC}
    for _ in range(trials):
        a = rng.uniform(0, np.pi / 2)
        Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        c = np.array([(xr[0] + xr[1]) / 2, (zr[0] + zr[1]) / 2])
        rr = np.hypot(xr[1] - xr[0], zr[1] - zr[0]) / 2
        g = np.arange(-rr, rr, pitch) + rng.uniform(0, pitch)
        G = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2) @ Rm.T + c
        G = G[(G[:, 0] > xr[0]) & (G[:, 0] < xr[1]) & (G[:, 1] > zr[0]) & (G[:, 1] < zr[1])]
        D = np.c_[G[:, 0], np.full(len(G), ytgt), G[:, 1]] - cam
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        r = sc.raycast(np.tile(cam, (len(D), 1)), D)
        h = r["hit"]
        Hs = cam + D[h] * r["t"][h, None]
        incs = np.degrees(np.arccos(np.clip(np.abs((r["n"][h] * -D[h]).sum(1)), 0, 1)))
        for t in THC:
            est[t].append(term_est(Hs[incs < t], lines, sgn_out))
    return {t: np.where(np.isfinite(v), v, np.nan) for t, v in dense.items()}, {t: np.nanmean(v, 0) for t, v in est.items()}


def pitch_of(Q):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(Q[:, [0, 2]]).query(Q[:, [0, 2]], k=2)
    return float(np.median(d[:, 1]))


def measure_capture(series):
    P = load_pcd(_INPUTS[series][1][0])
    E = np.load(RESULTS / f"f002_{series}" / "eval_sets.npz")
    Tz = np.load(RESULTS / f"experiments_{series}" / "R12_piecewise_tukey_multistart" / "transforms.npz")
    valid, lab = E["valid"], E["label"]
    out = dict(holes=hole_scale(transform(E["T_jig"], P[valid])))
    for b, (nm, part, sgn) in BODY.items():
        T = Tz[f"T_WC_body{b}"]
        cam = T[:3, 3]
        tp = [p for p in PARTS if p["name"] == part]
        sc = CadScene(parts=tp, groups=("product",))
        V = tp[0]["vertices"]
        Yt = transform(T, P[valid & (lab == b)])
        res = {}
        rng = np.random.default_rng(0)
        # 경첩 끝 (−z 바깥): 끝면에 나란한 선 22개, 선별 차의 중앙값 (자석 그늘 선은 중앙값이 걸러냄)
        xl = sgn * np.arange(38.75, 49.5, 0.5)
        Qh = Yt[(Yt[:, 2] < -44) & (Yt[:, 2] > -53)]
        ph = pitch_of(Qh)
        p_ = term_est(Qh, xl, -1)
        dense, ref = cad_terms(sc, cam, (min(xl) - 0.5, max(xl) + 0.5), (-52.5, -44.0), 26.0, xl, -1, ph, rng)
        cov = float(np.mean(p_ > dense[90] - 1.0))
        res["hinge"] = dict(x=xl, pcd=-p_, cad={t: -v for t, v in dense.items()}, cad_ref={t: -v for t, v in ref.items()},
                            cover=cov, pitch=ph,
                            d={t: float(np.nanmedian(p_ - v)) if cov >= COVER_MIN else np.nan for t, v in ref.items()})
        # 귀 끝 꼭지점 (+z 바깥): 꼭지점 ±1 mm 선 9개 (꼭지점 부근은 윤곽이 평평 → 가로 위치 오차에 둔감), 선별 차의 중앙값
        xa = V[np.argmax(V[:, 2]), 0]
        xl2 = xa + np.arange(-1.0, 1.01, 0.25)
        Qt = Yt[(Yt[:, 2] > 74) & (Yt[:, 2] < 87)]
        pt = pitch_of(Qt)
        p2 = term_est(Qt, xl2, 1)
        dense2, ref2 = cad_terms(sc, cam, (xa - 2, xa + 2), (78.0, 85.5), 24.5, xl2, 1, pt, rng)
        cov2 = float(np.mean(p2 > dense2[90] - 1.0))
        res["tip"] = dict(x=xl2, pcd=p2, cad=dense2, cad_ref=ref2, cover=cov2, pitch=pt,
                          d={t: float(np.nanmedian(p2 - v)) if cov2 >= COVER_MIN else np.nan for t, v in ref2.items()})
        res["dL"] = {t: res["hinge"]["d"][t] + res["tip"]["d"][t] for t in THC}
        res["L_cad"] = float(V[:, 2].max() - V[:, 2].min())
        out[nm] = res
        print(f"{series} {nm}: hinge d75={res['hinge']['d'][75]:+.3f} (cover {cov:.2f})  tip d75={res['tip']['d'][75]:+.3f} "
              f"(cover {cov2:.2f})  ΔL75={res['dL'][75]:+.3f}  ΔL90={res['dL'][90]:+.3f} mm", flush=True)
    h = out["holes"]
    print(f"{series} jig holes n={h['n']}: scale x {h['sx_pct']:+.3f}%  z {h['sz_pct']:+.3f}%", flush=True)
    return out


def _rim(Q, c, ylev, rmin, nb=72):
    d = Q[:, [0, 2]] - c
    r, a = np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0])
    k = (np.abs(Q[:, 1] - ylev) < 0.4) & (r < 7.0) & (r > rmin)
    bins = np.linspace(-np.pi, np.pi, nb + 1)
    pts = []
    for i in range(nb):
        m = k & (a >= bins[i]) & (a < bins[i + 1])
        if m.sum() >= 3:
            pts.append(Q[np.argmin(np.where(m, r, np.inf)), [0, 2]])
    return np.array(pts)


def _circle(pts, c0, r0):
    f = lambda p: np.hypot(*(pts - p[:2]).T) - p[2]  # noqa: E731
    return least_squares(f, [c0[0], c0[1], r0], loss="soft_l1", f_scale=0.05).x


_HOLE_CAD = {}


def hole_scale(X):
    """지그 카운터보어 테두리 원 중심: PCD(지그 좌표) vs CAD. 중심 배치의 2D 선형 변환 대각 = 축척."""
    if not _HOLE_CAD:
        scj = CadScene(parts=JIG_PARTS, groups=("jig",))
        for (x, z) in HOLES:
            xs, zs, Hm, _, _ = scj.topview((x - 8, x + 8), (z - 8, z + 8), 0.03)
            Xg, Zg = np.meshgrid(xs, zs, indexing="ij")
            Q = np.c_[Xg.ravel(), Hm.ravel(), Zg.ravel()]
            Q = Q[np.isfinite(Q[:, 1])]
            yl = np.median(Q[np.hypot(Q[:, 0] - x, Q[:, 2] - z) > 6.5, 1])
            _HOLE_CAD[(x, z)] = _circle(_rim(Q, np.array([x, z]), yl, 0.0, 144), (x, z), 6.0)
    C, M = [], []
    for pc in _HOLE_CAD.values():
        Q = X[(np.abs(X[:, 0] - pc[0]) < 9) & (np.abs(X[:, 2] - pc[1]) < 9)]
        rr = np.hypot(Q[:, 0] - pc[0], Q[:, 2] - pc[1])
        ring = Q[(rr > pc[2] + 1) & (rr < pc[2] + 3)]
        if len(ring) < 200:
            continue
        pts = _rim(Q, pc[:2], np.median(ring[:, 1]), pc[2] - 0.8)  # 구멍 속 볼트 머리 제외
        if len(pts) < 40:
            continue
        C.append(pc[:2]); M.append(_circle(pts, pc[:2], pc[2])[:2])
    C, M = np.array(C), np.array(M)
    A = np.linalg.lstsq(C - C.mean(0), M - M.mean(0), rcond=None)[0].T
    return dict(n=len(C), A=A, sx_pct=100 * (A[0, 0] - 1), sz_pct=100 * (A[1, 1] - 1))


def _font():
    p = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF,
                         "savefig.facecolor": SURF})


def plot(R):
    _font()
    fig = plt.figure(figsize=(20, 12.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.42, wspace=0.25)
    # (1) 촬영별 길이 차
    ax = fig.add_subplot(gs[0, :])
    names = [s for s, _ in CAPTURES]
    xs = np.arange(len(names))
    for j, (b, (nm, _, _)) in enumerate(BODY.items()):
        lo = np.array([min(R[s][nm]["dL"][75], R[s][nm]["dL"][90]) for s in names])
        hi = np.array([max(R[s][nm]["dL"][75], R[s][nm]["dL"][90]) for s in names])
        xo = xs + (j - 0.5) * 0.22
        ok = np.isfinite(lo)
        ax.vlines(xo[ok], lo[ok], hi[ok], color=COL[b], lw=7, alpha=0.9,
                  label=("왼쪽 다리 (TEMPLE_L)" if b == 2 else "오른쪽 다리 (TEMPLE_R, 대조)"))
        for x_, l_, h_ in zip(xo[ok], lo[ok], hi[ok]):
            ax.text(x_, l_ - 0.07, f"{(l_ + h_) / 2:+.2f}", ha="center", va="top", fontsize=10.5, color=COL[b])
        for x_ in xo[~ok]:
            ax.text(x_, 0.05, "측정\n불가", ha="center", va="bottom", fontsize=9.5, color=MUTED)
    jz = np.array([R[s]["holes"]["sz_pct"] for s in names]) / 100 * 134.2
    ax.plot(xs, jz, "_", color=INK, ms=30, mew=2.2, label="지그 구멍 배치로 본 같은 길이(134 mm)의 겉보기 차 (카메라 또는 지그 축척)")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(xs, [f"{s}\n{w}" for s, w in CAPTURES], fontsize=10.5)
    ax.set_ylabel("실물 길이 - CAD 길이 (mm)")
    ax.set_ylim(-2.1, 1.2)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper left", fontsize=10.5, frameon=False, ncol=3)
    ax.set_title("① 촬영별 템플 길이 차 (막대 = CAD 모따기 보임/안 보임 가정 범위, 숫자 = 가운데 값)", loc="left", fontsize=14)
    # (2) v13 왼쪽 다리 양 끝 경계
    r = R["v13"]["TEMPLE_L"]
    for col, (k, title) in enumerate((("hinge", "② v13 왼쪽 다리 경첩 쪽 끝"), ("tip", "③ v13 왼쪽 다리 귀 쪽 끝"))):
        ax = fig.add_subplot(gs[1, col])
        e = r[k]
        ax.plot(e["x"], e["cad"][90], color=MUTED, lw=2.4, label="CAD 끝 (카메라 가상 촬영, 조밀)")
        ax.plot(e["x"], e["cad_ref"][75], color=MUTED, lw=1.4, ls="--", label="CAD 끝을 실측 점 간격으로 잰 값 (비교 기준)")
        ax.plot(e["x"], e["pcd"], "o-", color=COL[2], ms=4, lw=1.4, label="실측 PCD 끝")
        ax.set_xlabel("가로 위치 x (mm, 부품 좌표)"); ax.set_ylabel("끝 위치 z (mm)")
        ax.grid(color=GRID); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(f"{title}: 실측이 CAD 보다 {-e['d'][75]:.2f} mm 안쪽" if e["d"][75] < 0 else
                     f"{title}: 실측이 CAD 보다 {e['d'][75]:.2f} mm 바깥", loc="left", fontsize=12.5)
        ax.legend(fontsize=10, frameon=False)
    # (3) 표
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
    good = [s for s, _ in CAPTURES if s != "v8"]
    L = np.array([np.mean([R[s]["TEMPLE_L"]["dL"][t] for t in THC]) for s in good])
    Rr = np.array([np.mean([R[s]["TEMPLE_R"]["dL"][t] for t in THC]) for s in good])
    J = np.array([R[s]["holes"]["sz_pct"] for s in good]) / 100 * 134.2
    lines = [("왼쪽 다리 ΔL (실측-CAD)", L), ("오른쪽 다리 ΔL", Rr), ("지그 축척 환산 (134 mm)", J),
             ("왼쪽 ΔL - 지그 축척분", L - J)]
    y = 0.95
    ax.text(0, y, "요약 (v8 제외 7촬영, mm)", fontsize=13, weight="bold"); y -= 0.12
    for lab_, v in lines:
        v = v[np.isfinite(v)]
        ax.text(0, y, lab_, fontsize=11.5, color=INK2)
        ax.text(0.62, y, f"중앙 {np.median(v):+.2f}  [{v.min():+.2f}, {v.max():+.2f}]  n={len(v)}" if len(v) else "측정 불가", fontsize=11.5)
        y -= 0.1
    fig.suptitle("왼쪽 안경다리 실물 길이 vs CAD — 양 끝 경계 직접 비교", fontsize=18, x=0.01, ha="left", y=0.995)
    plt.savefig(OUT / "temple_length.png", dpi=100, bbox_inches="tight")
    plt.close()


def main():
    R = {s: measure_capture(s) for s, _ in CAPTURES}

    def js(o):
        if isinstance(o, dict):
            return {str(k): js(v) for k, v in o.items()}
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o
    save_json(dict(method=__doc__, captures=dict(CAPTURES), result=js(R)), OUT / "temple_length.json")
    plot(R)


if __name__ == "__main__":
    main()
