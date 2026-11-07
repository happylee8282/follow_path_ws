"""지그 판 휨 모델 (사용자 확인 2026-10-29: 실제 지그는 약간 휘어 있다).

T_jig 로 옮긴 지그 측정점의 CAD 지그 윗면 대비 높이 차(위를 향한 면, n_y > 0.9, |r| < 0.6 mm)를
판 위치 (x, z) 의 다항식 높이 변화 f(x, z) 로 강건(Tukey 0.3) 최소제곱 적합한다. 상수·1차 항이 T_jig 의 높이·기울기 오차를 흡수한다.
휜 지그 = CAD 지그 꼭짓점의 y 에 f(x, z) 를 더한 메시. 휨 적합 이후의 비침투 제약(nonpen_nonrigid)의 경계로 쓴다.
검증: 측정된 제품 점 중 지그 속(0.15 mm 초과)에 있는 비율이 CAD 지그 대비 줄어야 한다.
출력: rdir("f002")/jig_warp.npz (coef, degree, 통계), jig_warp.json
사용 (src 에서): SG_SERIES=v7 ../.venv/bin/python jig_warp.py [degree]
"""
from __future__ import annotations

import json
import sys

import numpy as np

from cad_io import load_cached
from common import RESULTS, load_points, rdir
from icp import kernel_weights
from scene import CadScene, transform

DEG = 3          # 기본 차수 (명령행 인자로 바꿈, 모듈 import 시에는 인자를 읽지 않음)
SCALE = 100.0   # mm: 다항식 좌표 정규화


def poly_terms(x, z, deg=DEG):
    u, v = x / SCALE, z / SCALE
    return np.stack([u ** i * v ** j for i in range(deg + 1) for j in range(deg + 1 - i)], 1)


def warp_vertices(V, coef, deg):
    W = V.copy()
    W[:, 1] += poly_terms(V[:, 0], V[:, 2], deg) @ coef
    return W


FACE_INTERIOR = 0.7   # 침투 인정: −s ≥ 0.7·거리 (최근접점이 면 내부 투영). 모서리 최근접의 법선 성분 오판 제거


_RAY_DIRS = np.array([[0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [1, 1, 1]], float)
_RAY_DIRS /= np.linalg.norm(_RAY_DIRS, axis=1, keepdims=True)


def occupied(scene, Y):
    """광선 교차 홀짝 다수결(7 방향 중 4 이상 홀수) 점유 판정 — 비수밀 메시 근사."""
    import open3d as o3d
    votes = np.zeros(len(Y), int)
    for dv in _RAY_DIRS:
        rays = np.c_[Y, np.tile(dv, (len(Y), 1))].astype(np.float32)
        votes += scene.scene.count_intersections(o3d.core.Tensor(rays)).numpy() % 2
    return votes >= 4


def signed_distance(scene, Y):
    """지그 부호 거리 s (음수 = 지그 속)와 최근접 면 법선. 최근접 삼각형 법선 성분 s_raw = (Y−q)·n 은 최근접점이
    모서리·꼭짓점일 때 바깥 점도 음수가 될 수 있다(검증 2026-10-29: R12 TEMPLE_L 판정 침투의 36 % 가 가짜, 광선 교차 점유도와 대조).
    속 판정 = −s_raw ≥ FACE_INTERIOR·거리(면 내부 투영) 그리고 광선 점유도 '속'. 나머지는 s = +거리.
    (면 내부 기준만으로도 점유도와 99.7–100 % 일치하나 TEMPLE_R 아래 향한 면의 1.64 mm 오판 3 점이 남아 점유도로 확정)"""
    c = scene.closest(Y)
    s = ((Y - c["q"]) * c["n"]).sum(1)
    inside = (s < 0) & (-s >= FACE_INTERIOR * c["dist"])
    if inside.any():
        idx = np.nonzero(inside)[0]
        inside[idx[~occupied(scene, Y[idx])]] = False
    return np.where(inside, s, c["dist"]), c["n"]


def warped_jig_scene(parts, coef, deg):
    jig = [p for p in parts if p["group"] == "jig"]
    return CadScene(parts, groups=("jig",), vertices_override=[warp_vertices(p["vertices"], coef, deg) for p in jig])


def main(deg=DEG):
    parts = load_cached(RESULTS / "f001_v4")
    J = CadScene(parts, groups=("jig",))
    E = np.load(rdir("f002") / "eval_sets.npz")
    P = load_points()
    lab, val = E["label"], E["valid"]
    Yj = transform(E["T_jig"], P[(lab == 0) & val])
    c = J.closest(Yj)
    r = ((Yj - c["q"]) * c["n"]).sum(1)
    up = (c["n"][:, 1] > 0.9) & (np.abs(r) < 0.6)
    X, R = Yj[up], r[up]                       # 높이 차 ≈ y 방향 차 (윗면, 법선 ≈ +y)
    A = poly_terms(X[:, 0], X[:, 2], deg)
    coef = np.zeros(A.shape[1])
    for _ in range(20):                        # Tukey IRLS
        res = R - A @ coef
        w = kernel_weights(res, "tukey", 0.3)
        coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], R * np.sqrt(w), rcond=None)[0]
    res = R - A @ coef
    Jw = warped_jig_scene(parts, coef, deg)

    def inside_frac(scene, Y, tol=0.15):
        cc = scene.closest(Y); s = ((Y - cc["q"]) * cc["n"]).sum(1)
        return float((s < -tol).mean()), int((s < -tol).sum()), float(max(0, -s.min()))
    rep = dict(degree=deg, n_jig_pts=int(up.sum()), coef=coef.tolist(),
               jig_up_resid_before=dict(rmse=float(np.sqrt(np.mean(R ** 2))), mad=float(np.median(np.abs(R)))),
               jig_up_resid_after=dict(rmse=float(np.sqrt(np.mean(res ** 2))), mad=float(np.median(np.abs(res)))))
    xs, zs = np.meshgrid(np.linspace(-85, 85, 35), np.linspace(-115, 115, 47))
    fgrid = poly_terms(xs.ravel(), zs.ravel(), deg) @ coef
    rep["warp_range_mm"] = dict(min=float(fgrid.min()), max=float(fgrid.max()), p2v=float(fgrid.max() - fgrid.min()))
    for b, nm in ((1, "COVER_REAR"), (2, "TEMPLE_L"), (3, "TEMPLE_R"), (4, "SPK_R"), (5, "SPK_L")):
        Yp = transform(E["T_jig"], P[(lab == b) & val])
        rep[f"prod_inside_{nm}"] = dict(cad_jig=inside_frac(J, Yp), warped_jig=inside_frac(Jw, Yp))
    out = rdir("f002")
    np.savez(out / "jig_warp.npz", coef=coef, degree=deg, scale=SCALE)
    (out / "jig_warp.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else DEG)
