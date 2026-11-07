"""PCD 파일 자체의 2D 깊이 그림 — 격자 흔적(얇은 흰 실선) 없는 판 (사용자 요청 2026-11-01: «얇은 실 같은 것이 알고리즘이 만든 거라면 없애 줘»).

정합·분할·필터 없이 PCD 점을 카메라 각도 격자(u = x/z, v = y/z)에 모아 칸마다 가장 가까운 깊이 z_C 로 그린다.
viz_pcd_file_2d.py 는 jet 2장 합성 PCD 에서 픽셀이 겹쳐 멈추고, 예전 각도 격자(피치 0.4013 mrad)는 실제 픽셀 간격(렌즈 왜곡 때문에
화면 위치마다 0.397–0.410 mrad, results/cap2d/zivid_20261030_185944_0.npz 정렬 점으로 측정)보다 좁은 곳에서 칸이 한 줄씩 비어
얇은 흰 곡선이 생겼다. 여기서는 피치를 실제 최대 간격보다 조금 큰 0.415 mrad 로 잡아, 연속된 면이면 모든 칸에 점이 들어가게 한다
해상도는 약 3 % 낮아진다. 같은 촬영 안에서도 간격이 조금씩 달라 남는 한 칸짜리 빈 줄(피치를 바꾸면 위치가 옮겨 다님 = 격자 흔적,
2026-11-01 확인)은, 좌우 또는 위아래 이웃이 둘 다 있고 깊이 차가 0.3 mm 안인 한 칸만 이웃 평균으로 메운다(그림 전용, --raw 로 끔).
두 칸 이상 빈 곳은 그대로 흰색 = 실제로 점이 없는 곳.
비교 PCD 를 주면 세 번째 칸에 깊이 차(새 − 비교, + = 새 촬영이 카메라 쪽으로 높음)를 그린다. 촬영 사이 지그·카메라가 움직이면 모서리가 갈라진다.
출력: results/pcd2d/<stem>_2d_clean.png 또는 <stem>_2d_clean_vs<비교 시각>.png
사용 (src 에서): ../.venv/bin/python viz_pcd_2d_clean.py [--raw] ../data/PCD/zivid_20261101_154957.pcd [../data/PCD/zivid_20261030_191648.pcd]
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, load_pcd  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
PITCH = 0.415e-3          # rad — 실제 픽셀 간격 최대(p99.9 0.4095 mrad)보다 약간 크게


def grid(P0):
    u, v = P0[:, 0] / P0[:, 2], P0[:, 1] / P0[:, 2]
    u0, v0 = u.min(), v.min()
    return u0, v0, int((u.max() - u0) / PITCH) + 2, int((v.max() - v0) / PITCH) + 2


def depth(P, g):
    u0, v0, W, H = g
    c = np.clip(np.floor((P[:, 0] / P[:, 2] - u0) / PITCH).astype(int), 0, W - 1)
    r = np.clip(np.floor((P[:, 1] / P[:, 2] - v0) / PITCH).astype(int), 0, H - 1)
    Z = np.full(H * W, np.inf)
    np.minimum.at(Z, r * W + c, P[:, 2])
    Z[np.isinf(Z)] = np.nan
    return Z.reshape(H, W)


def thin_gaps(Z, tol=0.3):
    """한 칸 빈틈: 좌우 또는 위아래 이웃이 둘 다 있고 깊이 차가 tol 안인 빈 칸 → (표시, 이웃 평균)."""
    e = np.isnan(Z)
    fill = np.full(Z.shape, np.nan)
    lr = e[:, 1:-1] & np.isfinite(Z[:, :-2]) & np.isfinite(Z[:, 2:]) & (np.abs(Z[:, :-2] - Z[:, 2:]) < tol)
    fill[:, 1:-1][lr] = 0.5 * (Z[:, :-2] + Z[:, 2:])[lr]
    ud = e[1:-1] & np.isfinite(Z[:-2]) & np.isfinite(Z[2:]) & (np.abs(Z[:-2] - Z[2:]) < tol)
    sub = fill[1:-1]
    sub[ud & np.isnan(sub)] = 0.5 * (Z[:-2] + Z[2:])[ud & np.isnan(sub)]
    return np.isfinite(fill), fill


def main():
    raw = "--raw" in sys.argv
    fs = [Path(f) for f in sys.argv[1:] if f != "--raw"]
    Ps = [load_pcd(f) for f in fs]
    Ps = [P[np.isfinite(P).all(1)] for P in Ps]
    g = grid(Ps[0])
    Zs = [depth(P, g) for P in Ps]
    for i, Z in enumerate(Zs):
        m, fill = thin_gaps(Z)
        left = int(thin_gaps(np.where(m, fill, Z))[0].sum()) if not raw else int(m.sum())
        print(f"{fs[i].name}: 한 칸 빈틈 {int(m.sum())}" + ("" if raw else f" → 메움, 남은 한 칸 빈틈 {left}"))
        if not raw:
            Zs[i] = np.where(m, fill, Z)
    lo, hi = np.nanpercentile(Zs[0], [1, 99.5])
    cm = plt.get_cmap("turbo_r").copy()
    cm.set_bad("#ffffff")
    n = len(Zs) + (1 if len(Zs) > 1 else 0)
    H, W = Zs[0].shape
    fig, axs = plt.subplots(1, n, figsize=(9 * n, 9 * H / W + 1.4))
    axs = np.atleast_1d(axs)
    for ax, f, P, Z in zip(axs, fs, Ps, Zs):
        m = ax.imshow(Z, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(f"{f.name}\n{len(P):,}점, 빈 칸 {100 * np.isnan(Z).mean():.1f} %", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(m, ax=ax, fraction=0.035, pad=0.01).set_label("깊이 z_C (mm, 작을수록 카메라에 가까움)")
        print(f"{f.name}: {H}x{W}, 빈 칸 {100 * np.isnan(Z).mean():.2f} %")
    if len(Zs) > 1:
        m = axs[-1].imshow(Zs[1] - Zs[0], cmap="RdBu_r", vmin=-0.6, vmax=0.6, interpolation="nearest")
        axs[-1].set_title(f"{fs[0].stem[-6:]} − {fs[1].stem[-6:]} (+ = 새 촬영이 카메라 쪽으로 높음, mm)", fontsize=11)
        axs[-1].set_xticks([])
        axs[-1].set_yticks([])
        plt.colorbar(m, ax=axs[-1], fraction=0.035, pad=0.01)
    fig.suptitle(f"PCD 파일 자체 — 정합·분할·필터 없음 (카메라 각도 격자 {PITCH * 1e3:.3f} mrad, 색 = 깊이, 흰색 = 점 없음"
                 + (")" if raw else ", 격자 흔적 한 칸 빈틈만 이웃 평균)"), fontsize=12)
    plt.tight_layout()
    out = RESULTS / "pcd2d" / (f"{fs[0].stem}_2d_clean{'_raw' if raw else ''}" + (f"_vs{fs[1].stem[-6:]}" if len(fs) > 1 else "") + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=80)
    print("saved", out)


if __name__ == "__main__":
    main()
