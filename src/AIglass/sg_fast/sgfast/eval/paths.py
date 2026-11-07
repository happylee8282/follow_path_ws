"""Items 4 (+ helpers for 2): corrected path CSVs.

compare_csv(ref, cand): CSV structure identity and per-path / per-segment (CSV label) deviations
  (extends tools/compare_paths.py: same row pairing, |dxyz|, normal angle, |ds|, p95 index rule; adds per-label stats,
  bead-only stats, header/comment checks). The tool itself is not changed.
sg_gates(...): SG's own gates (path_from_registration.py:300-325) for a candidate CSV:
  - regen: SG's path math (path_from_registration.main lines 199-311, same helper functions) re-run on the candidate's
    registration -> SG's gate values exactly as SG computes them + whether the CSV equals SG's regenerated rows;
  - csv: the gates evaluated on the CSV as written (only_xyz_n_s_changed exact; on_registered_surface with SG's 1e-3 mm;
    rigid_exact with SG's 1e-6 mm + 2e-5 mm for the 5-decimal rounding);
  - robot loader re-read (SG logic: path_preview_data.load_path on nominal and candidate, same metadata and labels).
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

from .sg import BODY_OF_PATH, SG_DATA, Ctx

KEEP = ("seq", "label", "type", "speed_mm_s", "dispense")
BEAD = ("start", "path", "end")
GEN_PREFIX = ("# registered=", "# 보정:")
RIGID_CSV_ROUND_TOL = 2e-5     # mm, added to SG's 1e-6 when rigid_exact is judged from the 5-decimal CSV


def read_csv(path) -> dict:
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    comments = [ln for ln in lines if ln.lstrip().startswith("#")]
    body = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    rows = list(csv.reader(body))
    return dict(path=str(path), comments=comments, header=rows[0], rows=rows[1:])


def _num(v):
    return float(v) if v not in ("", None) else None


def _stats(dx, ang, ds):
    if not len(dx):
        return dict(n=0)
    sdx = sorted(dx)
    return dict(n=len(dx), max_dxyz_mm=max(dx), mean_dxyz_mm=sum(dx) / len(dx), p95_dxyz_mm=sdx[min(len(sdx) - 1, int(0.95 * len(sdx)))],
                max_normal_deg=max(ang), mean_normal_deg=sum(ang) / len(ang), max_ds_mm=max(ds) if ds else 0.0)


def compare_csv(ref_path, cand_path) -> dict:
    A, B = read_csv(ref_path), read_csv(cand_path)
    out = dict(ref=str(ref_path), cand=str(cand_path), rows_ref=len(A["rows"]), rows_cand=len(B["rows"]))
    nominal_a = [c for c in A["comments"] if not c.lstrip().startswith(GEN_PREFIX)]
    nominal_b = [c for c in B["comments"] if not c.lstrip().startswith(GEN_PREFIX)]
    st = dict(header_equal=A["header"] == B["header"], rows_equal=len(A["rows"]) == len(B["rows"]),
              nominal_comments_equal=nominal_a == nominal_b, keep_cols_mismatch_rows=None, s_mm_presence_mismatch=None)
    out["structure"] = st
    if not (st["header_equal"] and st["rows_equal"]):
        st["identical"] = False
        out["why"] = "header differs" if not st["header_equal"] else "row count differs"
        return out
    H = {k: j for j, k in enumerate(A["header"])}
    a = [dict(zip(A["header"], r)) for r in A["rows"]]
    b = [dict(zip(B["header"], r)) for r in B["rows"]]
    keep_bad = [j for j, (ra, rb) in enumerate(zip(a, b)) if any(ra.get(k) != rb.get(k) for k in KEEP)]
    dx, ang, ds, s_bad = [], [], [], 0
    for ra, rb in zip(a, b):
        pa = [_num(ra[k]) for k in "xyz"]
        pb = [_num(rb[k]) for k in "xyz"]
        dx.append(math.dist(pa, pb))
        na = [_num(ra[k]) for k in ("nx", "ny", "nz")]
        nb = [_num(rb[k]) for k in ("nx", "ny", "nz")]
        cr_ = (na[1] * nb[2] - na[2] * nb[1], na[2] * nb[0] - na[0] * nb[2], na[0] * nb[1] - na[1] * nb[0])
        ang.append(math.degrees(math.atan2(math.hypot(*cr_), sum(u * v for u, v in zip(na, nb)))))   # exactly 0 for equal normals
        sa, sb = _num(ra.get("s_mm")), _num(rb.get("s_mm"))
        if sa is not None and sb is not None:
            ds.append(abs(sa - sb))
        elif (sa is None) != (sb is None):
            s_bad += 1
            ds.append(float("nan"))
        else:
            ds.append(None)
    st["keep_cols_mismatch_rows"] = len(keep_bad)
    st["keep_cols_mismatch_first"] = keep_bad[:5]
    st["s_mm_presence_mismatch"] = s_bad
    st["identical"] = bool(st["header_equal"] and st["rows_equal"] and not keep_bad and not s_bad)
    lab = [int(r["label"]) for r in a]
    typ = [r["type"] for r in a]
    bead = [t in BEAD for t in typ]

    def sel(mask):
        idx = [j for j, m in enumerate(mask) if m]
        return _stats([dx[j] for j in idx], [ang[j] for j in idx], [ds[j] for j in idx if ds[j] is not None])
    out["all_rows"] = sel([True] * len(a))
    out["bead_rows"] = sel(bead)
    out["per_label"] = {}
    for L in sorted(set(lab)):
        out["per_label"][str(L)] = dict(rows=sel([x == L for x in lab]), bead=sel([x == L and bb for x, bb in zip(lab, bead)]))
    out["per_row"] = dict(dxyz=dx, normal_deg=ang, label=lab, bead=bead)
    # compare_paths.py-compatible summary
    out["max_dxyz_mm"], out["mean_dxyz_mm"] = out["all_rows"]["max_dxyz_mm"], out["all_rows"]["mean_dxyz_mm"]
    out["p95_dxyz_mm"], out["max_normal_deg"] = out["all_rows"]["p95_dxyz_mm"], out["all_rows"]["max_normal_deg"]
    out["max_ds_mm"] = out["all_rows"]["max_ds_mm"]
    out["other_columns_differ"] = len(keep_bad) + s_bad
    return out


# ----------------------------------------------------------------------------------------------- SG gates
class PathGeom:
    """Per-session constants of SG's path step: design body scenes (sc0) for SG's body selection, robot loader."""

    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.pfr = ctx.m.pfr
        self._sc0 = {}
        self._loader = None
        self._nominal = {}

    def body_mesh(self, b):
        V0, T, off = [], [], 0
        for p in self.ctx.body_parts(b):
            V0.append(p["vertices"])
            T.append(p["triangles"] + off)
            off += len(p["vertices"])
        return np.vstack(V0).astype(np.float64), np.vstack(T)

    def sc0(self, b):
        if b not in self._sc0:
            V0, T = self.body_mesh(b)
            self._sc0[b] = (V0, T, self.pfr.scene_of(V0, T))
        return self._sc0[b]

    def loader(self):
        if self._loader is None:
            sys.dont_write_bytecode = True          # the loader lives on the read-only SG SSD
            self._loader = self.pfr.load_robot_loader()
        return self._loader

    def loader_read(self, path):
        ppd, defaults = self.loader()
        return self.pfr.loader_read(ppd, defaults, Path(path))

    def nominal(self, nominal_csv):
        """SG main() lines 200-221: parse, frame, bead mask, SG's body selection (cached per nominal file)."""
        key = str(nominal_csv)
        if key in self._nominal:
            return self._nominal[key]
        pfr = self.pfr
        C = pfr.parse_csv(Path(nominal_csv))
        assert np.allclose(C["R"], pfr.R_Z_EXPECT)
        R_Y, t, so = C["R"] @ pfr.C_W2Z, C["t"], C["standoff"]
        H = {k: j for j, k in enumerate(C["header"])}
        rows = C["rows"]
        typ = np.array([r[H["type"]] for r in rows])
        P = np.array([[float(r[H[k]]) for k in "xyz"] for r in rows])
        Nn = np.array([[float(r[H[k]]) for k in ("nx", "ny", "nz")] for r in rows])
        bead = np.isin(typ, pfr.BEAD)
        pW, nW = (P - t) @ R_Y, Nn @ R_Y
        sW = pW - so * nW
        dist = {}
        for b in self.ctx.m.BODIES:
            _, _, q = pfr.closest(self.sc0(b)[2], sW[bead])
            dist[b] = np.linalg.norm(sW[bead] - q, axis=1)
        D = np.array([dist[b] for b in self.ctx.m.BODIES])
        best = np.array(list(self.ctx.m.BODIES))[D.argmin(0)]
        b = int(np.bincount(best).argmax())
        assert (best == b).all()
        lab = np.array([int(r_[H["label"]]) for r_ in rows])
        res = dict(C=C, R_Y=R_Y, t=t, so=so, H=H, rows=rows, typ=typ, P=P, Nn=Nn, bead=bead, pW=pW, nW=nW, sW=sW, body=b, lab=lab,
                   dist_to_body=dist[b])
        self._nominal[key] = res
        return res


def sg_path_regen(geom: PathGeom, nominal_csv, T_jig, T_b, Vd_parts):
    """SG path_from_registration.main() core for one path (lines 199-311), same helper functions and arithmetic.
    Returns new_rows (strings), pB, nB, s1 (W), and SG's checks dict."""
    pfr = geom.pfr
    N = geom.nominal(nominal_csv)
    b = N["body"]
    V0, T, sc0 = geom.sc0(b)
    Vd = np.vstack(Vd_parts).astype(np.float64) if Vd_parts is not None else V0
    assert Vd.shape == V0.shape
    G = T_jig @ np.linalg.inv(T_b)
    deformed = bool(np.abs(Vd - V0).max() > 0)
    scf = pfr.scene_of(pfr.transform(G, Vd), T)
    C, H, rows, typ, P, bead, pW, nW, sW, so = (N[k] for k in ("C", "H", "rows", "typ", "P", "bead", "pW", "nW", "sW", "so"))
    R_Y, t = N["R_Y"], N["t"]
    idx = np.nonzero(bead)[0]
    pid, uv, _ = pfr.closest(sc0, sW[idx])
    q0, tri0 = pfr.bary(V0, T, pid, uv)
    qd, trid = pfr.bary(Vd, T, pid, uv)
    r = sW[idx] - q0
    n0, nd = pfr.tri_normal(tri0), pfr.tri_normal(trid)
    good = np.isfinite(n0).all(1) & np.isfinite(nd).all(1)
    RG = G[:3, :3]

    def Qapply(x, k):
        y = x.copy()
        y[good[k]] = pfr.rot_apply(n0[k][good[k]], nd[k][good[k]], x[good[k]])
        return y @ RG.T

    allk = np.arange(len(idx))
    s1 = pfr.transform(G, qd) + Qapply(r, allk)
    n1 = pfr.unit(Qapply(nW[idx], allk))
    p1 = np.full_like(pW, np.nan)
    n1_all = np.full_like(nW, np.nan)
    p1[idx] = s1 + so * n1
    n1_all[idx] = n1
    pos = {j: k for k, j in enumerate(idx)}
    for j in np.nonzero(~bead)[0]:
        anc = j + 1 if typ[j] == "approach" else j - 1
        assert typ[j] in ("approach", "retract") and typ[anc] in (("start",) if typ[j] == "approach" else ("end",))
        k = np.array([pos[anc]])
        off = pW[j] - pW[anc]
        p1[j] = p1[anc] + Qapply(off[None], k)[0]
        n1_all[j] = pfr.unit(Qapply(nW[j][None], k))[0]
    pB, nB = p1 @ R_Y.T + t, pfr.unit(n1_all @ R_Y.T)
    lab = N["lab"]
    s_new = np.full(len(rows), np.nan)
    for L_ in np.unique(lab):
        kk = np.nonzero((lab == L_) & bead)[0]
        s_new[kk] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pB[kk], axis=0), axis=1))]
    new_rows = []
    for j, r_ in enumerate(rows):
        r2 = list(r_)
        for c, v in zip(("x", "y", "z"), pB[j]):
            r2[H[c]] = f"{v:.5f}"
        for c, v in zip(("nx", "ny", "nz"), nB[j]):
            r2[H[c]] = f"{v:.5f}"
        if bead[j]:
            r2[H["s_mm"]] = f"{s_new[j]:.4f}"
        new_rows.append(r2)
    chk = {}
    changed_cols = {C["header"][c] for j, r_ in enumerate(rows) for c in range(len(r_)) if r_[c] != new_rows[j][c]}
    chk["only_xyz_n_s_changed"] = changed_cols <= set(pfr.CHANGED)
    if not deformed:
        chk["rigid_exact_max_mm"] = float(np.abs(s1 - pfr.transform(G, sW[idx])).max())
        chk["rigid_exact"] = chk["rigid_exact_max_mm"] <= 1e-6
    _, _, qf = pfr.closest(scf, s1)
    dd = np.abs(np.linalg.norm(s1 - qf, axis=1) - np.linalg.norm(r, axis=1))
    chk["on_registered_surface_max_mm"] = float(dd.max())
    chk["on_registered_surface"] = chk["on_registered_surface_max_mm"] <= 1e-3
    return dict(body=b, deformed=deformed, G=G, scf=scf, r=r, idx=idx, new_rows=new_rows, pB=pB, nB=nB, s1=s1, checks=chk,
                lift=[float((qd - q0)[:, 1].min()), float((qd - q0)[:, 1].max())] if deformed else None)


def loader_check(geom: PathGeom, nominal_csv, cand_csv) -> dict:
    """SG path_from_registration.py:314-324 logic on the candidate CSV as written."""
    chk = {}
    try:
        Ln, Lc = geom.loader_read(nominal_csv), geom.loader_read(cand_csv)
        meta = lambda L: [{k: m[k] for k in KEEP} for m in L["point_metadata"]]  # noqa: E731
        chk["robot_loader_ok"] = True
        chk["robot_loader_same_labels_meta"] = bool(meta(Ln) == meta(Lc) and list(Ln["available_labels"]) == list(Lc["available_labels"]))
        chk["labels"] = [int(x) for x in Lc["available_labels"]]
    except Exception as e:  # noqa: BLE001
        chk["robot_loader_ok"] = False
        chk["robot_loader_error"] = str(e)
    return chk


def sg_gates(geom: PathGeom, nominal_csv, cand_csv, reg=None) -> dict:
    """reg: dict(T_jig, T_b, Vd_parts) of the registration that produced cand_csv (None -> registration-free gates only)."""
    pfr = geom.pfr
    N = geom.nominal(nominal_csv)
    B = read_csv(cand_csv)
    out = dict(nominal=str(nominal_csv), body=N["body"])
    rows, H, C = N["rows"], N["H"], N["C"]
    csvg = {}
    if B["header"] != C["header"] or len(B["rows"]) != len(rows):
        csvg["only_xyz_n_s_changed"] = False
        csvg["why"] = "header or row count differs from the nominal CSV"
    else:
        changed = {C["header"][c] for j, r_ in enumerate(rows) for c in range(len(r_)) if r_[c] != B["rows"][j][c]}
        csvg["only_xyz_n_s_changed"] = changed <= set(pfr.CHANGED)
        csvg["changed_columns"] = sorted(changed)
    if reg is not None and csvg.get("only_xyz_n_s_changed"):
        g = sg_path_regen(geom, nominal_csv, reg["T_jig"], reg["T_b"], reg["Vd_parts"])
        out["regen"] = dict(g["checks"], deformed=g["deformed"], lift=g["lift"])
        cand_rows = B["rows"]
        diff_cells = sum(1 for j in range(len(rows)) for c in range(len(rows[j])) if g["new_rows"][j][c] != cand_rows[j][c])
        pc = np.array([[float(r[H[k]]) for k in "xyz"] for r in cand_rows])
        nc = np.array([[float(r[H[k]]) for k in ("nx", "ny", "nz")] for r in cand_rows])
        out["csv_vs_sg_regen"] = dict(cells_differ=int(diff_cells), equal=diff_cells == 0,
                                      max_dxyz_mm=float(np.linalg.norm(pc - g["pB"], axis=1).max()),
                                      max_dn=float(np.abs(nc - g["nB"]).max()))
        # gates evaluated on the CSV as written
        idx, bead = g["idx"], N["bead"]
        pW, nW = (pc - N["t"]) @ N["R_Y"], nc @ N["R_Y"]
        s1c = (pW - N["so"] * nW)[idx]
        _, _, qf = pfr.closest(g["scf"], s1c)
        dd = np.abs(np.linalg.norm(s1c - qf, axis=1) - np.linalg.norm(g["r"], axis=1))
        csvg["on_registered_surface_max_mm"] = float(dd.max())
        csvg["on_registered_surface"] = csvg["on_registered_surface_max_mm"] <= 1e-3
        if not g["deformed"]:
            csvg["rigid_exact_max_mm"] = float(np.abs(s1c - pfr.transform(g["G"], N["sW"][idx])).max())
            csvg["rigid_exact"] = csvg["rigid_exact_max_mm"] <= 1e-6 + RIGID_CSV_ROUND_TOL
        assert bead[idx].all()
    csvg.update(loader_check(geom, nominal_csv, cand_csv))
    out["csv"] = csvg
    gates = [v for k, v in csvg.items() if isinstance(v, bool)]
    if "regen" in out:
        gates += [v for k, v in out["regen"].items() if isinstance(v, bool) and k != "deformed"]
    out["pass"] = bool(all(gates))
    return out


def nominal_csv_for(path_n: int, src_set: str | None = None, ref_csv=None) -> Path:
    if src_set is None and ref_csv is not None and (SG_DATA / "bonding_path" / Path(ref_csv).parent.name).is_dir():
        src_set = Path(ref_csv).parent.name
    return SG_DATA / "bonding_path" / (src_set or "aiglass_ws_bonding_path1030") / f"path{path_n}.csv"


def path_body(path_n: int) -> int:
    return BODY_OF_PATH[path_n]
