"""sgfast.front.paths: in-process core of SG's path_from_registration.py (paths 1/4/5).

Same arithmetic and operand order as path_from_registration.main(); SG's own module functions are used directly
(parse_csv, unit, rot_apply, scene_of, closest, bary, tri_normal, load_robot_loader, loader_read, needle_clearance).

Once per session (PathSet, nominal + CAD only):
  CSV parse, W-frame nominal points (pW, nW, sW), the body choice (closest on the design meshes of all 5 bodies, with
  SG's 'all bead points pick the same body' assert), the design correspondences (pid, uv, q0, tri0, r, n0), the nominal
  s_mm reproduction and approach-offset report values, SOURCES.txt, the robot-loader import and the nominal loader read.
Per capture (correct()):
  Vd of the body (deformed_vertices of its R15 experiment), G = T_jig . T_WC_b^-1, (qd, trid, nd), the corrected rows
  (approach/retract rows one by one, exactly as SG), s_mm, CSV text (SG's two extra comment lines), SG's gates
  (only x,y,z,n,s_mm changed; rigid exactness; on the registered surface; robot-loader re-read with the same
  labels/metadata) and the write (only when every gate passes, as SG). report.json per experiment as SG (no figure/md).
  Needle clearance (reporting only in SG, needs the warped-jig ExactSD) is optional: needle=True.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from pathlib import Path

from . import sgenv

sgenv.setup()
import numpy as np  # noqa: E402

import path_from_registration as PFR  # noqa: E402  (SG, unmodified)
from scene import transform  # noqa: E402
from segment import BODIES  # noqa: E402

SRC_1030 = sgenv.SG_SSD / "data/bonding_path/aiglass_ws_bonding_path1030"
FINAL_EXPS = {1: "R15opt_lift_CR_h15_lb1", 2: "R15opt_lift_CR_h15_lb1_b2", 3: "R15opt_lift_CR_h15_lb1_b3"}
PATH_BODY = {1: 1, 4: 2, 5: 3}       # path -> body (asserted from the nominal geometry at load)
OFF_CAD_MM = 0.03    # nominal bead point farther than this from its body's design mesh = moved off the CAD surface (field adjust);
                     # SG's 1029 set is within 0.03 mm (path_from_registration.py docstring)


def _body_mesh(parts, b, Dz=None):
    """== path_from_registration.main body mesh assembly (parts order, per-part deformed vertices if present)."""
    nm, names = BODIES[b]
    ps = [p for p in parts if p["name"] in names]
    V0, Vd, T, off = [], [], [], 0
    for k, p in enumerate(ps):
        V0.append(p["vertices"])
        key = f"V_body{b}_part{k}"
        Vd.append(Dz[key] if Dz is not None and key in Dz else p["vertices"])
        assert Vd[-1].shape == p["vertices"].shape, key
        T.append(p["triangles"] + off)
        off += len(p["vertices"])
    return nm, np.vstack(V0).astype(np.float64), np.vstack(Vd).astype(np.float64), np.vstack(T)


class PathSet:
    """Nominal paths + design correspondences, parsed once per session."""

    def __init__(self, parts, src=SRC_1030, paths=(1, 4, 5), loader=True):
        t0 = time.perf_counter()
        self.parts = parts
        self.src = Path(src).resolve()
        self.sources = {}
        sfile = self.src.parent / "SOURCES.txt"
        if sfile.exists():
            for ln in sfile.read_text().splitlines():
                f = ln.split()
                if len(f) >= 4 and len(f[0]) == 64:
                    self.sources.setdefault(f[0], f[3])
        self.design = {}
        for b in BODIES:
            nm, V0, _, T = _body_mesh(parts, b)
            self.design[b] = dict(name=nm, V0=V0, T=T, sc0=PFR.scene_of(V0, T))
        self.ppd, self.defaults = PFR.load_robot_loader() if loader else (None, None)
        self.nom = {i: self._nominal(i) for i in paths}
        self.load_s = time.perf_counter() - t0

    def _nominal(self, i):
        f = self.src / f"path{i}.csv"
        C = PFR.parse_csv(f)
        assert np.allclose(C["R"], PFR.R_Z_EXPECT), f"{f.name}: header R differs from R_Z {C['R'].tolist()}"
        R_Y, t, so = C["R"] @ PFR.C_W2Z, C["t"], C["standoff"]
        H = {k: j for j, k in enumerate(C["header"])}
        rows = C["rows"]
        typ = np.array([r[H["type"]] for r in rows])
        P = np.array([[float(r[H[k]]) for k in "xyz"] for r in rows])
        Nn = np.array([[float(r[H[k]]) for k in ("nx", "ny", "nz")] for r in rows])
        bead = np.isin(typ, PFR.BEAD)
        pW, nW = (P - t) @ R_Y, Nn @ R_Y
        sW = pW - so * nW
        dist = {}
        for b, B in self.design.items():
            _, _, q = PFR.closest(B["sc0"], sW[bead])
            dist[b] = np.linalg.norm(sW[bead] - q, axis=1)
        D = np.array([dist[b] for b in self.design])
        best = np.array(list(self.design))[D.argmin(0)]
        b = int(np.bincount(best).argmax())
        assert (best == b).all(), f"{f.name}: bead points span several bodies {np.unique(best, return_counts=True)}"
        B = self.design[b]
        idx = np.nonzero(bead)[0]
        pid, uv, _ = PFR.closest(B["sc0"], sW[idx])
        q0, tri0 = PFR.bary(B["V0"], B["T"], pid, uv)
        r = sW[idx] - q0
        n0 = PFR.tri_normal(tri0)
        approach_dev, anchors = [], []
        for j in np.nonzero(~bead)[0]:
            anc = j + 1 if typ[j] == "approach" else j - 1
            assert typ[j] in ("approach", "retract") and typ[anc] in (("start",) if typ[j] == "approach" else ("end",)), (f.name, j)
            off = pW[j] - pW[anc]
            approach_dev.append(float(np.degrees(np.arccos(np.clip(PFR.unit(off) @ PFR.unit(nW[anc]), -1, 1)))))
            anchors.append((int(j), int(anc), off))
        lab = np.array([int(r_[H["label"]]) for r_ in rows])
        s_rep = []
        for L_ in np.unique(lab):
            kk = np.nonzero((lab == L_) & bead)[0]
            s_old = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[kk], axis=0), axis=1))]
            s_rep.append(float(np.abs(s_old - np.array([float(rows[j][H["s_mm"]]) for j in kk])).max()))
        src_sha = hashlib.sha256(f.read_bytes()).hexdigest()
        Ln = PFR.loader_read(self.ppd, self.defaults, f) if self.ppd is not None else None
        meta_n = None if Ln is None else [{k: m[k] for k in ("seq", "label", "type", "speed_mm_s", "dispense")} for m in Ln["point_metadata"]]
        return dict(file=f, C=C, R_Y=R_Y, t=t, so=so, H=H, rows=rows, typ=typ, P=P, Nn=Nn, bead=bead, pW=pW, nW=nW, sW=sW,
                    dist_b=dist[b], b=b, idx=idx, pid=pid, uv=uv, q0=q0, tri0=tri0, r=r, n0=n0, anchors=anchors,
                    approach_dev=approach_dev, lab=lab, s_rep=s_rep, src_sha=src_sha, Ln=Ln, meta_n=meta_n,
                    labels_n=None if Ln is None else list(Ln["available_labels"]))

    # ------------------------------------------------------------------------------------------------ per capture
    def correct(self, i, T_jig, T_WC_b, Dz=None, inputs=None, series="", exp="", out_dir=None, created=None, write=True,
                check_loader=True, needle=None, needle_len=12.7, off_cad=None):
        """Corrected path i. Dz: mapping with V_body{b}_part{k} (deformed vertices) or None (rigid).
        inputs: dict(pcd, pcd_sha256, cad, cad_sha256[, pcd_filter]) as in SG's record.json.
        needle: None, or dict(SW=ExactSD warped jig, SM=ExactSD accepted magnets or None) for SG's clearance report.
        off_cad: None = SG's on-registered-surface gate (all bead points <= 1e-3 mm). A tolerance (mm) = points whose nominal is
        more than OFF_CAD_MM off the design mesh (field-adjusted off the CAD surface) are held to it instead, with a flag
        (dashboard, user decision 2026-11-03: path5 1103 field_adjust, 21 points 0.03 mm)."""
        tm = {}
        t0 = time.perf_counter()
        N = self.nom[i]
        b = N["b"]
        nm, V0, Vd, T = _body_mesh(self.parts, b, Dz)
        G = T_jig @ np.linalg.inv(T_WC_b)
        deformed = bool(np.abs(Vd - V0).max() > 0)
        C, R_Y, t, so, H, rows, typ = N["C"], N["R_Y"], N["t"], N["so"], N["H"], N["rows"], N["typ"]
        P, Nn, bead, pW, nW, sW, idx = N["P"], N["Nn"], N["bead"], N["pW"], N["nW"], N["sW"], N["idx"]
        pid, uv, q0, r, n0 = N["pid"], N["uv"], N["q0"], N["r"], N["n0"]
        qd, trid = PFR.bary(Vd, T, pid, uv)
        nd = PFR.tri_normal(trid)
        good = np.isfinite(n0).all(1) & np.isfinite(nd).all(1)
        RG = G[:3, :3]

        def Qapply(x, k):
            y = x.copy()
            y[good[k]] = PFR.rot_apply(n0[k][good[k]], nd[k][good[k]], x[good[k]])
            return y @ RG.T

        allk = np.arange(len(idx))
        s1 = transform(G, qd) + Qapply(r, allk)
        n1 = PFR.unit(Qapply(nW[idx], allk))
        p1 = np.full_like(pW, np.nan)
        n1_all = np.full_like(nW, np.nan)
        p1[idx] = s1 + so * n1
        n1_all[idx] = n1
        pos = {j: k for k, j in enumerate(idx)}
        for j, anc, off in N["anchors"]:
            k = np.array([pos[anc]])
            p1[j] = p1[anc] + Qapply(off[None], k)[0]
            n1_all[j] = PFR.unit(Qapply(nW[j][None], k))[0]
        pB, nB = p1 @ R_Y.T + t, PFR.unit(n1_all @ R_Y.T)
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
        tm["correct"] = time.perf_counter() - t0
        inputs = inputs or {}
        created = created or time.strftime("%Y-%m-%d %H:%M")
        src_sha = N["src_sha"]
        ang = np.degrees(np.arccos(np.clip((np.trace(RG) - 1) / 2, -1, 1)))
        dB = pB - P
        dbead = np.linalg.norm(dB[bead], axis=1)
        lift = None
        if deformed:
            w = (qd - q0)
            lift = [float(w[:, 1].min()), float(w[:, 1].max())]
        cB = V0.mean(0)
        trans_B = (transform(G, cB[None])[0] - cB) @ R_Y.T
        f = N["file"]
        extra = [f"# registered=src/path_from_registration.py {created}  series={series}  exp={exp}  scan={Path(inputs.get('pcd', '')).name} "
                 f"(sha256 {inputs.get('pcd_sha256', '')[:12]})  filter={inputs.get('pcd_filter') or '없음'}  cad={Path(inputs.get('cad', '')).name} "
                 f"({inputs.get('cad_sha256', '')[:8]})  원본={self.sources.get(src_sha, str(f))} (sha256 {src_sha[:12]})  "
                 f"| 행·seq·label·type·speed_mm_s·dispense 원본 그대로, x·y·z·n·s_mm 만 바뀜 — 다시 보정하지 말 것",
                 f"# 보정: body={nm}  G 회전 {ang:.3f}°  body 중심 이동(로봇) ({trans_B[0]:+.3f},{trans_B[1]:+.3f},{trans_B[2]:+.3f}) mm"
                 + (f"  들뜸 휨 {lift[0]:+.3f}~{lift[1]:+.3f} mm" if lift else "  (강체)")
                 + f"  | 비드 점 이동 중앙 {np.median(dbead):.3f} / 최대 {dbead.max():.3f} mm"]
        buf = io.StringIO()
        w_ = csv.writer(buf, lineterminator="\n")
        w_.writerow(C["header"])
        w_.writerows(new_rows)
        text = "\n".join(C["comments"] + extra) + "\n" + buf.getvalue()
        if not C["trailing_newline"]:
            text = text.rstrip("\n")
        tm["csv_text"] = time.perf_counter() - t0 - tm["correct"]
        # ---- SG gates
        t1 = time.perf_counter()
        chk = {}
        changed_cols = {C["header"][c] for j, r_ in enumerate(rows) for c in range(len(r_)) if r_[c] != new_rows[j][c]}
        chk["only_xyz_n_s_changed"] = changed_cols <= set(PFR.CHANGED)
        if not deformed:
            chk["rigid_exact_max_mm"] = float(np.abs(s1 - transform(G, sW[idx])).max())
            chk["rigid_exact"] = chk["rigid_exact_max_mm"] <= 1e-6
        scf = PFR.scene_of(transform(G, Vd), T)
        _, _, qf = PFR.closest(scf, s1)
        dd = np.abs(np.linalg.norm(s1 - qf, axis=1) - np.linalg.norm(r, axis=1))
        chk["on_registered_surface_max_mm"] = float(dd.max())
        chk["on_registered_surface"] = chk["on_registered_surface_max_mm"] <= 1e-3
        far = N["dist_b"] > OFF_CAD_MM
        off_flag = None
        if off_cad is not None and far.any():
            chk["on_registered_surface_on_cad_max_mm"] = float(dd[~far].max()) if (~far).any() else 0.0
            chk["off_cad_points"] = int(far.sum())
            chk["off_cad_nominal_max_mm"] = float(N["dist_b"][far].max())
            chk["off_cad_surface_max_mm"] = float(dd[far].max())
            chk["off_cad_tol_mm"] = float(off_cad)
            chk["on_registered_surface"] = chk["on_registered_surface_on_cad_max_mm"] <= 1e-3 and chk["off_cad_surface_max_mm"] <= off_cad
            off_flag = (f"CAD 면 밖 점 {chk['off_cad_points']} 개 (명목이 CAD 에서 최대 {chk['off_cad_nominal_max_mm']:.2f} mm, 현장 조정) — "
                        f"정합 형상 위 거리 오차 최대 {chk['off_cad_surface_max_mm']:.4f} mm (허용 {off_cad} mm)")
        tilt = lambda n_:float(np.degrees(np.arccos(np.clip(PFR.unit(n_)[:, 2].min(), -1, 1))))  # noqa: E731
        chk["normal_tilt_max_deg_nominal"], chk["normal_tilt_max_deg_corrected"] = tilt(Nn), tilt(nB)
        tm["gates_geom"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        out = Path(out_dir) if out_dir else None
        Lc = None
        if check_loader and self.ppd is not None:
            tmp = (out if out is not None else sgenv.PKG_DIR.parent.parent / "work_front") / f".check_path{i}_{id(self)}.csv"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(text, encoding="utf-8")
            try:
                Lc = PFR.loader_read(self.ppd, self.defaults, tmp)
                meta_c = [{k: m[k] for k in ("seq", "label", "type", "speed_mm_s", "dispense")} for m in Lc["point_metadata"]]
                chk["robot_loader_ok"] = True
                chk["robot_loader_same_labels_meta"] = bool(N["meta_n"] == meta_c and N["labels_n"] == list(Lc["available_labels"]))
                chk["labels"] = [int(x) for x in Lc["available_labels"]]
            except Exception as e:  # noqa: BLE001
                chk["robot_loader_ok"] = False
                chk["robot_loader_error"] = str(e)
                Lc = None
            tmp.unlink(missing_ok=True)
        else:
            chk["robot_loader_ok"] = False
            chk["robot_loader_error"] = "not checked (check_loader=False)"
        tm["gates_loader"] = time.perf_counter() - t1
        ok = all(v for k, v in chk.items() if isinstance(v, bool))
        info = dict(body=nm, source=self.sources.get(src_sha, str(f)), source_sha256=src_sha, rows=len(rows), bead_points=int(bead.sum()),
                    labels=sorted({int(x) for x in lab}), standoff_mm=so, need_od=C["need_od"],
                    nominal_to_cad_mm=dict(median=float(np.median(N["dist_b"])), max=float(N["dist_b"].max())),
                    nominal_s_mm_reproduction_max=float(max(N["s_rep"])), approach_offset_vs_normal_deg_max=float(max(N["approach_dev"])),
                    G_rotation_deg=float(ang), body_center_shift_robot_mm=trans_B.tolist(), lift_mm=lift,
                    move_bead_mm=dict(median=float(np.median(dbead)), p95=float(np.percentile(dbead, 95)), max=float(dbead.max()),
                                      mean_vec_robot=dB[bead].mean(0).tolist()),
                    flags=[m for m, c in ((f"이동 > {PFR.FLAG_MOVE} mm", dbead.max() > PFR.FLAG_MOVE), (f"회전 > {PFR.FLAG_ROT}°", ang > PFR.FLAG_ROT),
                                          (off_flag, off_flag is not None)) if c],
                    checks=chk, ok=ok)
        info["need_od_used"] = C["need_od"] or PFR.NEED_OD_DEFAULT
        if needle is not None and Lc is not None and N["Ln"] is not None:
            t1 = time.perf_counter()
            rad = info["need_od_used"] / 2
            per = {}
            for tag, Ld, pp in (("nominal", N["Ln"], P), ("corrected", Lc, pB)):
                pos_mm = np.asarray(Ld["positions"]) * 1000.0
                ax = np.asarray(Ld["tool_axes_base"])
                assert np.allclose(pos_mm, pp, atol=1e-4), "loader positions differ from the CSV"
                cj = PFR.needle_clearance(needle["SW"], R_Y, t, pos_mm[bead], ax[bead], rad, needle_len)
                SM = needle.get("SM")
                cm = PFR.needle_clearance(SM, R_Y, t, pos_mm[bead], ax[bead], rad, needle_len) if SM else None
                per[tag] = dict(jig_min=float(cj.min()), jig_n_lt0=int((cj < 0).sum()), jig_n_lt01=int((cj < 0.1).sum()),
                                magnet_min=None if cm is None else float(cm.min()), magnet_n_lt0=None if cm is None else int((cm < 0).sum()),
                                by_label={int(L_): float(cj[lab[bead] == L_].min()) for L_ in np.unique(lab[bead])},
                                max_tilt_deg=float(Ld["orientation_metrics"]["max_tilt_deg"]))
            info["needle"] = per
            tm["needle"] = time.perf_counter() - t1
        written = None
        if write and out is not None and ok:
            out.mkdir(parents=True, exist_ok=True)
            written = out / f"path{i}.csv"
            written.write_text(text, encoding="utf-8")
        tm["total"] = time.perf_counter() - t0
        return dict(path=i, body=b, ok=ok, text=text, file=str(written) if written else None, info=info, pB=pB, nB=nB,
                    timings={k: round(v, 4) for k, v in tm.items()})


_PS = {}


def preload_paths(parts, src=SRC_1030, paths=(1, 4, 5)):
    key = (str(Path(src).resolve()), tuple(paths))
    if key not in _PS:
        _PS[key] = PathSet(parts, src, paths)
    return _PS[key]


def needle_sds(parts, jig_warp, f002_report):
    """SG's needle-clearance distance fields (reporting only): warped jig ExactSD and accepted jig-plate magnets."""
    from contact_rigid import ExactSD, is_jig_plate_magnet
    jig = [p for p in parts if p["group"] == "jig"][0]
    SW = ExactSD([(jig["vertices"], jig["triangles"])], jig_warp["coef"], int(jig_warp["degree"]), name="jig(warped)")
    frep = (f002_report or {}).get("magnet_fit", {})
    acc = {k: np.asarray(v["shift_mm"], float) for k, v in frep.items() if v.get("accepted") and is_jig_plate_magnet(k)}
    mags = [(p["vertices"] - acc[p["name"]], p["triangles"]) for p in parts if p["group"] == "magnet" and p["name"] in acc]
    SM = ExactSD(mags, None, 0, name="magnets(accepted)") if mags else None
    return dict(SW=SW, SM=SM, accepted=sorted(acc))


def write_report(out_dir, series, exp, src, inputs, results, created, t_s):
    """SG-layout report.json for one experiment's output dir (figure/report.md are not produced)."""
    src = Path(src).resolve()
    rep = dict(created=created, series=series, exp=exp, scan=inputs.get("pcd"), scan_sha256=inputs.get("pcd_sha256"),
               pcd_filter=inputs.get("pcd_filter"), cad=inputs.get("cad"), cad_sha256=inputs.get("cad_sha256"),
               source_dir=str(src.relative_to(sgenv.SG_SSD)) if src.is_relative_to(sgenv.SG_SSD) else str(src),
               needle_len_mm=12.7, files={f"path{r['path']}.csv": r["info"] for r in results},
               checks=dict(all_ok=bool(all(r["ok"] for r in results))), time_s=round(t_s, 3), producer="sgfast.front.paths")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
    return rep


def run_paths(ps, series, results_root, T_jig, per_path, inputs, created=None, write=True, needle=None, src_name=None, off_cad=None):
    """per_path: {i: dict(exp=..., T_WC_b=4x4, Dz=mapping or None)}. Writes <results_root>/path_from_reg/<series>_<exp>/<src>/pathI.csv
    + report.json per experiment, as SG's script run once per experiment with --paths I."""
    created = created or time.strftime("%Y-%m-%d %H:%M")
    src_name = src_name or ps.src.name
    out = {}
    for i, d in per_path.items():
        t0 = time.perf_counter()
        od = Path(results_root) / "path_from_reg" / f"{series}_{d['exp']}" / src_name
        r = ps.correct(i, T_jig, d["T_WC_b"], d.get("Dz"), inputs=inputs, series=series, exp=d["exp"], out_dir=od, created=created,
                       write=write, needle=needle, off_cad=off_cad)
        if write:
            write_report(od, series, d["exp"], ps.src, inputs, [r], created, time.perf_counter() - t0)
        r["out_dir"] = str(od)
        out[i] = r
    return out


def from_results(ps, results_root, series, exps=None, paths=(1, 4, 5), out_root=None, write=True, needle=False, created=None,
                 off_cad=None):
    """Read SG-layout stage outputs (f002 + R15 experiments) from results_root and run paths (validation / pipeline use)."""
    R = Path(results_root)
    exps = exps or {i: FINAL_EXPS[PATH_BODY[i]] for i in paths}
    E = np.load(R / f"f002_{series}" / "eval_sets.npz")
    T_jig = E["T_jig"]
    per, inputs = {}, None
    for i in paths:
        ed = R / f"experiments_{series}" / exps[i]
        Tz = np.load(ed / "transforms.npz")
        Dz = dict(np.load(ed / "deformed_vertices.npz")) if (ed / "deformed_vertices.npz").exists() else None
        rec = json.loads((ed / "record.json").read_text())
        inputs = dict(rec["inputs"], pcd_filter=rec.get("pcd_filter"))
        per[i] = dict(exp=exps[i], T_WC_b=Tz[f"T_WC_body{ps.nom[i]['b']}"], Dz=Dz)
    nd = None
    if needle:
        wz = np.load(R / f"f002_{series}" / "jig_warp.npz")
        frep = json.loads((R / f"f002_{series}" / "f002_report.json").read_text())
        nd = needle_sds(ps.parts, dict(coef=wz["coef"], degree=wz["degree"]), frep)
    return run_paths(ps, series, out_root or R, T_jig, per, inputs, created=created, write=write, needle=nd, off_cad=off_cad)


def main():
    """CLI: python -m sgfast.front.paths --results ROOT --series S [--paths 1,4,5] [--exps EXP_b1,EXP_b2,EXP_b3] [--out ROOT]
    [--needle] [--json F]. Reads SG-layout f002 + R15 outputs from ROOT/results (or ROOT if it is a results dir)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--series", required=True)
    ap.add_argument("--paths", default="1,4,5")
    ap.add_argument("--exps", default=",".join(FINAL_EXPS[b] for b in (1, 2, 3)), help="R15 experiment ids for bodies 1,2,3")
    ap.add_argument("--src", default=str(SRC_1030))
    ap.add_argument("--out", default=None)
    ap.add_argument("--needle", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--off-cad", type=float, default=None, help="tolerance (mm) for bead points moved off the CAD surface (see correct())")
    a = ap.parse_args()
    t0 = time.perf_counter()
    from cad_io import load_cached
    res_root = sgenv.results_dir(a.results)
    parts = load_cached(sgenv.IMPORT_ROOT / "results" / "f001_v4")
    pp = tuple(int(x) for x in a.paths.split(","))
    ps = preload_paths(parts, a.src, pp)
    t1 = time.perf_counter()
    eb = dict(zip((1, 2, 3), a.exps.split(",")))
    exps = {i: eb[ps.nom[i]["b"]] for i in pp}
    res = from_results(ps, res_root, a.series, exps=exps, paths=pp, out_root=sgenv.results_dir(a.out) if a.out else None, needle=a.needle,
                       off_cad=a.off_cad)
    t2 = time.perf_counter()
    summ = dict(session_s=round(t1 - t0, 3), paths_s=round(t2 - t1, 3), all_ok=all(r["ok"] for r in res.values()),
                files={i: r["file"] for i, r in res.items()}, timings={i: r["timings"] for i, r in res.items()},
                checks={i: {k: v for k, v in r["info"]["checks"].items() if isinstance(v, bool)} for i, r in res.items()})
    print(json.dumps(summ, ensure_ascii=False))
    if a.json:
        Path(a.json).write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    raise SystemExit(0 if summ["all_ok"] else 1)


if __name__ == "__main__":
    main()
