"""실험별 정합 오차 상면(top view) 히트맵: <exp_dir>/topview_heatmap.png

이미 저장된 record.json / residuals.npz / transforms.npz 만 읽는다(정합·평가 재실행 없음).
- 좌표: X_W 가로(왼→오 증가), Z_W 세로(아래로 증가, invert) = +Y 위에서 내려다본 실제 상면.
  전면 프레임 COVER_REAR(Z_W≈-80)가 위, 템플 끝(Z_W≈+80)이 아래.
- 색: 대응점(p2s<=0.3)은 |p2pl|, 대응점 없음(p2s>0.3)은 최대색(빨강). 0 녹색 → 0.1 노랑 → 0.2 주황 → 0.3 빨강.
  작은 오차를 먼저, 큰 오차를 위에 그린다.
- 수치: record.json 값을 그대로 표시(RMSE/최대 오차 소수 4자리 mm, 대응점 비율 소수 3자리).
  최대 오차 = max_p2s_all (고정 평가 집합 전체의 point-to-surface 최대값).

사용: cd src && SG_SERIES=v2 ../.venv/bin/python viz_topview.py [--all] [--force] [EXP ...]
expt.record() 종료 시 save_topview(d, force=True) 로 자동 저장된다.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import matplotlib

if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from common import load_pcd, rdir  # noqa: E402
from scene import transform  # noqa: E402
from segment import BODIES  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # AppleGothic bold 대체 경고 억제

PNG_NAME = "topview_heatmap.png"
TAU = 0.3            # 대응점 판정 거리 (evaluate.TAU 와 동일)
VMAX = 0.3
TARGET = 0.1
RMSE_TARGET, RATIO_TARGET = 0.1, 0.9   # evaluate.RMSE_TARGET / RATIO_TARGET (표시 색상용)
FIGSIZE, DPI = (18, 11), 100           # 1800x1100 px
CAD_GRAY = (0.85, 0.85, 0.85, 1.0)
REQUIRED = ("record.json", "residuals.npz", "transforms.npz")
BODY_NAMES = {b: n for b, (n, _) in BODIES.items()}

RC = {"font.family": ["AppleGothic", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 12,
      "axes.titlesize": 14, "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10}

CMAP = LinearSegmentedColormap.from_list(
    "err_g_y_o_r", [(0.0, "#1a9850"), (0.1 / VMAX, "#fee08b"), (0.2 / VMAX, "#fc8d59"), (1.0, "#d73027")], N=256)
CMAP.set_over("#d73027")
CMAP.set_under("#1a9850")
NORM = Normalize(vmin=0.0, vmax=VMAX, clip=True)

REGIONS = (("product_all", "제품 전체 (product_all)"), ("product_val", "제품 검증 (product_val)"),
           ("rim_all", "본딩 림 전체 (rim_all)"), ("rim_val", "본딩 림 검증 (rim_val)"))

_CACHE: dict = {}


# ----------------------------------------------------------------------------- 캐시 (모듈 수준)
def _pcd(P=None):
    if P is not None:
        return P
    if "P" not in _CACHE:
        from common import load_points  # v3: 평가에 쓴 필터 PCD 좌표 (기본은 원본)
        _CACHE["P"] = load_points()
    return _CACHE["P"]


def _rim(sets=None):
    if sets is not None:
        return np.asarray(sets["rim"]).astype(bool)
    if "rim" not in _CACHE:
        E = np.load(rdir("f002") / "eval_sets.npz")
        _CACHE["rim"] = E["rim"].astype(bool)
    return _CACHE["rim"]


def _footprint():
    """CAD 상면 캐시(cad_topview_0.25.npz)에서 product 그룹 부품이 보이는 격자 = 회색 배경."""
    if "fp" not in _CACHE:
        f001 = rdir("f001")
        t = np.load(f001 / "cad_topview_0.25.npz")
        xs, zs, Pm = t["xs"], t["zs"], t["P"]
        # 부품 순서/그룹 = cad_io.load_cached(CAD_CACHE) 와 동일(cad_parts.json parts 순서). 메쉬 npz 해제 생략.
        meta = json.loads((f001 / "cad_parts.json").read_text())
        groups = np.array([p["group"] for p in meta["parts"]])
        prod = np.nonzero(groups == "product")[0]
        mask = np.isin(Pm, prod)                       # (nx, nz), indexing="ij"
        rgba = np.zeros(mask.T.shape + (4,))
        rgba[mask.T] = CAD_GRAY
        h = 0.5 * float(xs[1] - xs[0])
        ext = (xs[0] - h, xs[-1] + h, zs[0] - h, zs[-1] + h)
        ii, jj = np.nonzero(mask)
        bbox = (xs[ii].min(), xs[ii].max(), zs[jj].min(), zs[jj].max())
        _CACHE["fp"] = (rgba, ext, bbox)
    return _CACHE["fp"]


# ----------------------------------------------------------------------------- 데이터
def is_complete(exp_dir) -> bool:
    d = Path(exp_dir)
    return all((d / f).exists() for f in REQUIRED)


def is_fresh(exp_dir) -> bool:
    """PNG 가 residuals.npz(및 record/transforms)보다 새로우면 True."""
    d = Path(exp_dir)
    png = d / PNG_NAME
    if not png.exists() or not is_complete(d):
        return False
    return png.stat().st_mtime > max((d / f).stat().st_mtime for f in REQUIRED)


def _load(d: Path, P, rim_all):
    rec = json.loads((d / "record.json").read_text())
    with np.load(d / "residuals.npz") as R:
        idx, p2pl, p2s, body = R["idx"], R["p2pl"].astype(np.float64), R["p2s"].astype(np.float64), R["body"].astype(int)
    with np.load(d / "transforms.npz") as T:
        Ts = {k: T[k] for k in T.files}
    m = rec["metrics"]
    # 파일 간 일관성 확인 (동시 기록 중인 폴더 방지). 표시 수치는 record.json 값을 그대로 쓴다.
    if m["product_all"]["n_eval"] != len(idx):
        raise ValueError(f"record.json n_eval={m['product_all']['n_eval']} != residuals {len(idx)} (기록 중?)")
    corr = p2s <= TAU
    if abs(int(corr.sum()) - m["product_all"]["n_corr"]) > 3:
        raise ValueError(f"record.json n_corr={m['product_all']['n_corr']} != residuals {int(corr.sum())}")
    X = np.full((len(idx), 3), np.nan)
    for b in np.unique(body):
        k = f"T_WC_body{b}"
        if k not in Ts:
            continue
        mb = body == b
        X[mb] = transform(Ts[k], P[idx[mb]])
    cval = np.where(corr, np.abs(p2pl), VMAX)          # 대응점 없음 -> 최대색
    return rec, dict(X=X, cval=np.minimum(cval, VMAX), corr=corr, body=body, rim=rim_all[idx])


# ----------------------------------------------------------------------------- 그림
def _fmt(v, nd):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def _yn(v):
    return "해당없음" if v is None else ("예" if bool(v) else "아니오")


def _metrics_block(fig, rec):
    m = rec["metrics"]
    flt = rec.get("pcd_filter")
    import textwrap
    title = f"{rec.get('exp_id', '?')} — {rec.get('algorithm', '?')}" + (f"   [필터 PCD 평가: {flt}]" if flt else "")
    if len(title) > 120:  # 긴 설명은 2줄로 줄바꿈하고 글자를 줄인다 (잘림 방지)
        lines = textwrap.wrap(title, 150)[:2]
        if len(lines) == 2 and len(title) > sum(len(l) for l in lines) + 2:
            lines[1] = lines[1][:146] + " …"
        fig.text(0.5, 0.985, "\n".join(lines), ha="center", va="top", fontsize=11, fontweight="bold")
    else:
        fig.text(0.5, 0.975, title, ha="center", va="top", fontsize=17 if not flt else 15, fontweight="bold")
    cols = (0.05, 0.27, 0.42, 0.57, 0.74)
    heads = ("영역", "RMSE (mm, 목표≤0.1)", "대응점 비율 (목표≥0.9)", "최대 오차 (mm, max p2s)", "대응 / 평가 점수")
    y0, dy = 0.935, 0.024
    for x, h in zip(cols, heads):
        fig.text(x, y0, h, fontsize=11.5, fontweight="bold", color="#333333", va="top")
    good, bad = "#1a7a3a", "#b2182b"
    for r, (key, label) in enumerate(REGIONS):
        s = m.get(key, {})
        y = y0 - (r + 1) * dy
        rmse, ratio = s.get("rmse_p2pl"), s.get("ratio")
        fig.text(cols[0], y, label, fontsize=12.5, va="top")
        fig.text(cols[1], y, _fmt(rmse, 4), fontsize=12.5, va="top", fontweight="bold",
                 color=good if rmse is not None and rmse <= RMSE_TARGET else bad)
        fig.text(cols[2], y, _fmt(ratio, 3), fontsize=12.5, va="top", fontweight="bold",
                 color=good if ratio is not None and ratio >= RATIO_TARGET else bad)
        fig.text(cols[3], y, _fmt(s.get("max_p2s_all"), 4), fontsize=12.5, va="top", fontweight="bold")
        fig.text(cols[4], y, f"{s.get('n_corr', 0):,} / {s.get('n_eval', 0):,}", fontsize=12.5, va="top")
    pu, ru = m.get("product_all_unfiltered", {}), m.get("rim_all_unfiltered", {})
    y = y0 - 5 * dy - 0.004
    fig.text(cols[0], y,
             f"센서 필터 미적용(unfiltered) — 제품 전체: RMSE {_fmt(pu.get('rmse_p2pl'), 4)} mm, 대응점 비율 {_fmt(pu.get('ratio'), 3)}"
             f"   |   본딩 림 전체: RMSE {_fmt(ru.get('rmse_p2pl'), 4)} mm, 대응점 비율 {_fmt(ru.get('ratio'), 3)}"
             f"   (합격은 필터 적용·미적용 모두 충족 필요)", fontsize=10.5, va="top", color="#444444")
    passed = rec.get("pass_all")
    fig.text(cols[0], y - 0.021,
             f"수렴(converged): {_yn(rec.get('converged'))}    형상 일관성(shape_consistency): {_yn(rec.get('shape_consistency'))}"
             f"    합격(pass_all): {_yn(passed)}", fontsize=11.5, va="top", fontweight="bold",
             color=good if passed else bad)
    raw = rec.get("metrics_rawpcd")
    if flt and raw:  # v3: 같은 변환·변형을 원본(필터 미적용) PCD 에 적용한 지표 (RMSE / 비율)
        f2 = lambda k: f"{_fmt(raw[k].get('rmse_p2pl'), 4)}/{_fmt(raw[k].get('ratio'), 3)}"
        fig.text(cols[0], y - 0.040,
                 f"원본 PCD 기준(같은 변환, RMSE/비율): 제품 {f2('product_all')} · 제품검증 {f2('product_val')}"
                 f" · 림 {f2('rim_all')} · 림검증 {f2('rim_val')}", fontsize=10.5, va="top", color="#1f4e9c")


def _limits(X, bbox, margin=7.0):
    x0, x1, z0, z1 = bbox
    ok = np.isfinite(X).all(1)
    if ok.any():
        lo = np.percentile(X[ok][:, [0, 2]], 0.1, axis=0)
        hi = np.percentile(X[ok][:, [0, 2]], 99.9, axis=0)
        x0, x1, z0, z1 = min(x0, lo[0]), max(x1, hi[0]), min(z0, lo[1]), max(z1, hi[1])
    return (x0 - margin, x1 + margin), (z0 - margin, z1 + margin)


def _panel(ax, D, mask, title, fp, xlim, zlim, s, body_labels=False):
    rgba, ext, _ = fp
    ax.imshow(rgba, extent=ext, origin="lower", interpolation="nearest", zorder=0)
    X, c = D["X"][mask], D["cval"][mask]
    ok = np.isfinite(X).all(1)
    X, c = X[ok], c[ok]
    o = np.argsort(c, kind="stable")                   # 작은 오차 먼저, 큰 오차가 위
    ax.scatter(X[o, 0], X[o, 2], c=c[o], cmap=CMAP, norm=NORM, s=s, marker="s", linewidths=0, zorder=2,
               rasterized=True)
    if body_labels:
        for b, nm in BODY_NAMES.items():
            mb = (D["body"][mask][ok] == b)
            if not mb.any():
                continue
            xb, zb = np.median(X[mb, 0]), X[mb, 2]
            if b == 1:   # 전면 프레임: 위쪽 바깥
                ax.text(xb, zb.min() - 1.5, nm, ha="center", va="bottom", fontsize=9.5, color="#222222", zorder=3)
            else:        # 템플/스피커: 아래쪽 바깥
                ax.text(xb, zb.max() + 1.5, nm, ha="center", va="top", fontsize=9.5, color="#222222", zorder=3)
    ax.set_xlim(*xlim)
    ax.set_ylim(zlim[1], zlim[0])                      # Z_W 아래로 증가 (invert)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X_W (mm)")
    ax.set_ylabel("Z_W (mm, 아래로 증가)")
    ax.set_title(title, fontsize=13.5)
    ax.grid(True, lw=0.3, color="#bbbbbb", zorder=1)


def _colorbar(fig, cax):
    cb = fig.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, extend="max")
    ticks = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    cb.set_ticks(ticks)
    cb.set_ticklabels(["0", "0.05", "목표 0.1", "0.15", "0.2", "0.25", "0.3 이상\n+ 대응점 없음"])
    cb.ax.axhline(TARGET, color="black", lw=2.5)
    cb.set_label("오차 |point-to-plane| (mm)")
    return cb


def render(exp_dir, out_path, P=None, sets=None):
    d = Path(exp_dir)
    P = _pcd(P)
    rim_all = _rim(sets)
    fp = _footprint()
    rec, D = _load(d, P, rim_all)
    xlim, zlim = _limits(D["X"], fp[2])
    allm = np.ones(len(D["cval"]), bool)
    with plt.rc_context(RC):
        fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
        _metrics_block(fig, rec)
        ax1 = fig.add_axes([0.045, 0.085, 0.42, 0.635])
        ax2 = fig.add_axes([0.49, 0.085, 0.42, 0.635])
        cax = fig.add_axes([0.905, 0.13, 0.012, 0.54])
        n1, c1 = int(allm.sum()), int(D["corr"].sum())
        n2, c2 = int(D["rim"].sum()), int((D["corr"] & D["rim"]).sum())
        _panel(ax1, D, allm, f"제품 전체 평가점 상면 (평가 {n1:,} / 대응 {c1:,})", fp, xlim, zlim, s=1.6, body_labels=True)
        _panel(ax2, D, D["rim"], f"본딩 림 평가점 상면 (평가 {n2:,} / 대응 {c2:,})", fp, xlim, zlim, s=3.0)
        _colorbar(fig, cax)
        fig.legend(handles=[Patch(color="#d73027", label="대응점 없음(>0.3mm) = 빨강"),
                            Patch(color=CAD_GRAY, label="회색 = CAD 상면(평가점 없음)")],
                   loc="upper right", bbox_to_anchor=(0.995, 0.775), fontsize=10, frameon=True, ncol=2)
        fig.text(0.5, 0.008, "상면도(+Y에서 내려다봄): 전면 프레임 위, 템플 끝 아래. 색 = 대응점 |p2pl|, 대응점 없음(p2s>0.3mm)은 빨강. "
                 "작은 오차를 먼저, 큰 오차를 위에 그림. 수치 = record.json.", fontsize=9.5, color="#555555", ha="center")
        tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
        try:
            fig.savefig(tmp, dpi=DPI, format="png")
            os.replace(tmp, out_path)                  # 원자적 교체 (동시 쓰기 대비)
        finally:
            plt.close(fig)
            if tmp.exists():
                tmp.unlink()
    return out_path


def save_topview(exp_dir, P=None, sets=None, force=False):
    """<exp_dir>/topview_heatmap.png 저장. 필수 파일이 없으면 None. force=False 이고 최신이면 기존 경로 반환."""
    d = Path(exp_dir)
    if not is_complete(d):
        return None
    out = d / PNG_NAME
    if not force and is_fresh(d):
        return out
    return render(d, out, P=P, sets=sets)


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="실험별 정합 오차 상면 히트맵(topview_heatmap.png) 생성")
    ap.add_argument("--all", action="store_true", help="rdir('experiments') 의 완료된 모든 실험")
    ap.add_argument("--force", action="store_true", help="PNG 가 최신이어도 다시 생성")
    ap.add_argument("exps", nargs="*", help="실험 id 또는 폴더 경로")
    a = ap.parse_args(argv)
    root = rdir("experiments")
    dirs = []
    if a.all:
        dirs += sorted(p for p in root.iterdir() if p.is_dir())
    for e in a.exps:
        p = Path(e)
        dirs.append(p if p.is_dir() else root / e)
    if not dirs:
        ap.error("--all 또는 EXP 를 지정하세요")
    n_ok = n_skip = n_err = 0
    t_all = time.time()
    for d in dict.fromkeys(dirs):
        if not is_complete(d):
            print(f"[{d.name}] skip: 미완료 (record/residuals/transforms 없음)")
            n_skip += 1
            continue
        if not a.force and is_fresh(d):
            print(f"[{d.name}] skip: 최신 PNG 존재")
            n_skip += 1
            continue
        t0 = time.time()
        try:
            out = render(d, d / PNG_NAME)
            print(f"[{d.name}] saved {out.relative_to(root.parent.parent)} ({time.time() - t0:.1f}s)")
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"[{d.name}] error: {type(e).__name__}: {e}")
            n_err += 1
    print(f"done: saved={n_ok} skipped={n_skip} errors={n_err} total={time.time() - t_all:.1f}s")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
