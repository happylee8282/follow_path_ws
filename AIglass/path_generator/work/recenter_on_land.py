#!/usr/bin/env python3
"""Move dispensing strokes of an exported path CSV to the middle of the land they run on.

2026-10-30: path5 (AG_TEMPLE_LOWER_RIGHT) was the mirror of path4 and sat 0.15 mm from the
inner edge of its 0.68 mm land (path4 0.26 mm) — the bead hung over the inner edge, most at the
U turn. This puts every stroke point in the middle of the narrow land (equal margins).

For each start/path/end point the part's CAD triangles are cut by the plane through the point
spanned by the surface normal n and the sideways direction left = n x tangent. That gives the
exact top-surface profile h(x) across the path (x = sideways, + = left). The land edges are the
first x on each side where the surface drops more than --drop below the point, rises more than
--rise above it (a wall), or ends. A point is «on a land» when both edges are found, the width
is within --width and the stroke does not turn more than --corner-deg within ±0.6 mm there (in a
corner the cut runs diagonally across the land and its middle is not the land's middle).
A point on a wider land (both edges found, wider than --width, not in a corner) keeps its place
(shift 0): only the narrow land, where the bead overhangs an edge, is centred. Its shift is (left - right) / 2, median-filtered over --median mm
to drop short features (holes, notches). The other points (wide areas, corners where the cut
runs diagonally, stroke ends) take the shift interpolated from their neighbours, held constant
past the first/last narrow point, so the moved stroke is a smooth parallel offset of the original
(no sideways jog in a corner); then the shift is smoothed along the stroke (Gaussian --sigma) and
limited to --max-shift. The moved point is put back on the surface along n (keeping the original
nozzle standoff); the normal is kept. approach/retract rows move with their stroke end.
A stroke with fewer than --min-narrow narrow points is left where it is.

  python3 recenter_on_land.py <in.csv> <out.csv> [--labels 2] [--part AG_TEMPLE_LOWER_LEFT]

Coordinates: the CSV's first line «R=[[..]]  t=(..)» (robot = R·CAD + t, mm) maps to the CAD mesh
brep_mesh_jig1015.npz (--mesh) / brep_meta_jig1015.json (--meta).
"""
import argparse
import csv
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
COLUMNS = ["seq", "label", "type", "x", "y", "z", "nx", "ny", "nz", "s_mm", "speed_mm_s", "dispense"]
STROKE = ("start", "path", "end")
HEIGHT_MEDIAN_MM = 1.0     # half window of the along-stroke median of the surface-follow height
HEIGHT_OUTLIER_MM = 0.03   # a point whose height step differs more from that median takes the median


def read_csv(path):
    comments, body = [], []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            (comments if line.lstrip().startswith("#") else body).append(line)
    return comments, list(csv.DictReader(body))


def frame_of(comments):
    """(R, t) with robot = R·CAD + t from the CSV header."""
    for line in comments:
        m = re.search(r"R=(\[\[.*?\]\])\s+t=\(([^)]*)\)", line)
        if m:
            R = np.array(json.loads(m.group(1)), float)
            t = np.array([float(v) for v in m.group(2).split(",")])
            return R, t
    raise ValueError("CSV header has no «R=[[..]]  t=(..)» frame")


class Land:
    """Top-surface cross-sections of one part's CAD triangles."""

    def __init__(self, mesh, meta, part):
        m = np.load(mesh)
        self.VP = m["VP"].astype(float)
        tri = m["TRI"]
        meta = json.loads(Path(meta).read_text())
        keep = np.array([meta[str(f)]["part"] == part for f in m["VF"][tri[:, 0]]])
        if not keep.any():
            raise ValueError(f"no triangles of part {part!r}")
        self.T = self.VP[tri[keep]]                                  # (n, 3, 3)
        self.centre = self.T.mean(1)
        self.reach = float(np.linalg.norm(self.T - self.centre[:, None], axis=2).max())
        self.tree = cKDTree(self.centre)

    def profile(self, p, n, left, half=2.5, step=0.005):
        """x grid and top height h(x) (nan where no surface) of the cut through p across the path."""
        tangent = np.cross(left, n)
        idx = self.tree.query_ball_point(p, half + self.reach)
        x = np.arange(-half, half + step / 2, step)
        h = np.full_like(x, np.nan)
        if not idx:
            return x, h
        V = self.T[idx] - p
        vx, vy, vh = V @ left, V @ tangent, V @ n                    # (k, 3) each
        cross = (vy.min(1) <= 0) & (vy.max(1) >= 0) & (vx.max(1) >= -half) & (vx.min(1) <= half)
        for ax, ay, ah in zip(vx[cross], vy[cross], vh[cross]):
            pts = []
            for i, j in ((0, 1), (1, 2), (2, 0)):
                if (ay[i] <= 0 <= ay[j]) or (ay[j] <= 0 <= ay[i]):
                    d = ay[j] - ay[i]
                    u = 0.5 if abs(d) < 1e-12 else -ay[i] / d
                    pts.append((ax[i] + u * (ax[j] - ax[i]), ah[i] + u * (ah[j] - ah[i])))
            if len(pts) < 2:
                continue
            (x0, h0), (x1, h1) = min(pts), max(pts)
            sel = (x >= x0) & (x <= x1)
            if not sel.any():
                continue
            hh = h0 if x1 - x0 < 1e-9 else h0 + (x[sel] - x0) / (x1 - x0) * (h1 - h0)
            h[sel] = np.fmax(h[sel], hh)
        return x, h


def edges(x, h, drop, rise):
    """Distances (left, right) from x=0 to where the land ends, or None if it never ends."""
    h0 = h[np.argmin(np.abs(x))]
    if np.isnan(h0):
        return None, None, np.nan
    out = []
    for sign in (1, -1):
        order = np.flatnonzero(sign * x >= 0)
        order = order[np.argsort(np.abs(x[order]))]
        found = None
        for k in order:
            v = h[k] - h0
            if np.isnan(h[k]) or v < -drop or v > rise:
                found = abs(x[k])
                break
        out.append(found)
    return out[0], out[1], h0


def stroke_frames(P, N):
    n = N / np.linalg.norm(N, axis=1)[:, None]
    T = np.gradient(P, axis=0)
    T -= np.sum(T * n, 1)[:, None] * n
    T /= np.linalg.norm(T, axis=1)[:, None]
    return n, np.cross(n, T)


def corner_mask(P, n, limit_deg, reach_mm=0.6):
    """True where the stroke heading changes more than limit_deg between ±reach_mm."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    out = np.zeros(len(P), bool)
    for k in range(len(P)):
        a = int(np.searchsorted(s, s[k] - reach_mm)); b = int(np.searchsorted(s, s[k] + reach_mm))
        a, b = max(0, min(a, k - 1)), min(len(P) - 1, max(b, k + 1))
        if a >= k or b <= k:
            continue
        t0 = P[k] - P[a]; t1 = P[b] - P[k]
        t0 -= (t0 @ n[k]) * n[k]; t1 -= (t1 @ n[k]) * n[k]
        c = t0 @ t1 / max(np.linalg.norm(t0) * np.linalg.norm(t1), 1e-12)
        out[k] = np.degrees(np.arccos(np.clip(c, -1, 1))) > limit_deg
    return out


def fill_and_smooth(s, raw, median, sigma, limit, min_narrow):
    """Median-filter the narrow-land shifts, interpolate the rest (constant past the ends),
    Gaussian-smooth along s, clip. Too few narrow points -> no move."""
    ok = ~np.isnan(raw)
    if ok.sum() < min_narrow:
        return np.zeros_like(raw)
    sv, rv = s[ok], raw[ok]
    med = np.array([np.median(rv[np.abs(sv - v) <= median / 2]) for v in sv])
    out = np.interp(s, sv, med)
    w = np.exp(-0.5 * ((s[:, None] - s[None, :]) / sigma) ** 2)
    out = (w @ out) / w.sum(1)
    return np.clip(out, -limit, limit)


def recenter(rows, comments, land_for, labels, opt, report):
    R, t = frame_of(comments)
    to_cad = lambda P: (P - t) @ R                                     # CAD = R^T (p - t)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(int(r["label"]), []).append(i)
    for label, idx in groups.items():
        if labels and label not in labels:
            continue
        st = [i for i in idx if rows[i]["type"] in STROKE]
        P = to_cad(np.array([[float(rows[i][k]) for k in "xyz"] for i in st]))
        N = np.array([[float(rows[i]["n" + k]) for k in "xyz"] for i in st]) @ R
        land = land_for(P)
        n, left = stroke_frames(P, N)
        turning = corner_mask(P, n, opt.corner_deg)
        narrow = np.zeros(len(P), bool)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        raw, L, Rr, profiles = np.full(len(P), np.nan), np.full(len(P), np.nan), np.full(len(P), np.nan), []
        for k in range(len(P)):
            x, h = land.profile(P[k], n[k], left[k])
            a, b, h0 = edges(x, h, opt.drop, opt.rise)
            profiles.append((x, h, h0))
            if a is not None and b is not None:
                L[k], Rr[k] = a, b
                if opt.width[0] <= a + b <= opt.width[1] and not turning[k]:
                    raw[k] = (a - b) / 2.0
                    narrow[k] = True
                elif a + b > opt.width[1] and not turning[k]:
                    raw[k] = 0.0                                       # wide land: stay where it was
        shift = fill_and_smooth(s, raw, opt.median, opt.sigma, opt.max_shift, opt.min_narrow)
        dh = np.zeros(len(P))
        for k in range(len(P)):
            x, h, h0 = profiles[k]
            hs = h[np.argmin(np.abs(x - shift[k]))]
            dh[k] = 0.0 if np.isnan(hs) or np.isnan(h0) else hs - h0
        # A moved point can land in a small hole or notch beside the land; follow the surface
        # only as its along-stroke median does (±HEIGHT_MEDIAN_MM), never a single dip.
        med = np.array([np.median(dh[np.abs(s - v) <= HEIGHT_MEDIAN_MM]) for v in s])
        bad = np.abs(dh - med) > HEIGHT_OUTLIER_MM
        dh[bad] = med[bad]
        moved = (shift[:, None] * left + dh[:, None] * n) @ R.T       # back to robot frame
        for k, i in enumerate(st):
            for a, key in enumerate("xyz"):
                rows[i][key] = f"{float(rows[i][key]) + moved[k][a]:.5f}"
        for end, k in ((idx[0], 0), (idx[-1], -1)):                     # approach / retract
            if rows[end]["type"] in ("approach", "retract"):
                for a, key in enumerate("xyz"):
                    rows[end][key] = f"{float(rows[end][key]) + moved[k][a]:.5f}"
        Q = np.array([[float(rows[i][k]) for k in "xyz"] for i in st])
        s_new = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        for k, i in enumerate(st):
            rows[i]["s_mm"] = f"{s_new[k]:.4f}"
        valid = ~np.isnan(raw)
        wide = valid & ~narrow
        report[label] = {
            "points": len(P), "narrow": int(narrow.sum()), "wide": int(wide.sum()),
            "inner_before": L, "outer_before": Rr, "shift": shift, "s": s,
            "width_median": float(np.nanmedian(L + Rr)) if np.isfinite(L + Rr).any() else float("nan"),
        }
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv_in")
    ap.add_argument("csv_out")
    ap.add_argument("--labels", default="", help="labels to move, e.g. 2 or 1,3 (default: all)")
    ap.add_argument("--part", default=None, help="CAD part name (default: the part under most stroke points)")
    ap.add_argument("--mesh", default=str(HERE / "brep_mesh_jig1015.npz"))
    ap.add_argument("--meta", default=str(HERE / "brep_meta_jig1015.json"))
    ap.add_argument("--drop", type=float, default=0.15, help="mm below the point where the land ends")
    ap.add_argument("--rise", type=float, default=0.35, help="mm above the point that counts as a wall")
    ap.add_argument("--width", default="0.45,0.8", help="narrow-land width range in mm (wider: keep place)")
    ap.add_argument("--corner-deg", type=float, default=15.0,
                    help="points where the stroke turns more than this within ±0.6 mm take neighbours' shift")
    ap.add_argument("--median", type=float, default=3.0, help="median filter of the narrow-land shift (mm)")
    ap.add_argument("--sigma", type=float, default=1.5, help="smoothing along the stroke (mm)")
    ap.add_argument("--min-narrow", type=int, default=20, help="fewest narrow-land points for a stroke to move")
    ap.add_argument("--max-shift", type=float, default=0.3, help="largest sideways move (mm)")
    opt = ap.parse_args(argv)
    opt.width = tuple(float(v) for v in opt.width.split(","))
    labels = {int(v) for v in opt.labels.split(",") if v.strip()}
    comments, rows = read_csv(opt.csv_in)
    meta = json.loads(Path(opt.meta).read_text())
    lands = {}

    def land_for(P_cad):
        part = opt.part
        if part is None:
            m = np.load(opt.mesh)
            _, i = cKDTree(m["VP"]).query(P_cad)
            part = Counter(meta[str(f)]["part"] for f in m["VF"][i]).most_common(1)[0][0]
        if part not in lands:
            lands[part] = Land(opt.mesh, opt.meta, part)
            print(f"part {part}: {len(lands[part].T)} triangles")
        return lands[part]

    report = {}
    rows = recenter(rows, comments, land_for, labels, opt, report)
    notes = []
    for label, r in report.items():
        sh = r["shift"]
        inner = np.nanmedian(r["inner_before"]); outer = np.nanmedian(r["outer_before"])
        line = (f"label {label}: {r['points']} 점 중 좁은 랜드 {r['narrow']} (가운데로) · 넓은 랜드 {r['wide']} (제자리) "
                f"(폭 중앙 {r['width_median']:.2f} mm), "
                f"옮기기 전 왼쪽/오른쪽 여유 중앙 {inner:.2f}/{outer:.2f} mm, 옆 이동 중앙 {np.median(sh):+.3f} "
                f"[{sh.min():+.3f}..{sh.max():+.3f}] mm (+ = 진행 방향 왼쪽)")
        print(line)
        notes.append(line)
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows({k: r[k] for k in COLUMNS} for r in rows)
    head = comments + [f"# recenter_on_land.py: 스트로크를 CAD 랜드 가운데로 옮김 (원본 {Path(opt.csv_in).name}) | " + " | ".join(notes)]
    Path(opt.csv_out).parent.mkdir(parents=True, exist_ok=True)
    Path(opt.csv_out).write_text("\n".join(head) + "\n" + text.getvalue(), encoding="utf-8")
    print(f"wrote {opt.csv_out}")
    return report


if __name__ == "__main__":
    main()
