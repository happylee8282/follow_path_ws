"""Item 3: feasibility = SG's own penetration check of a body against the warped jig.

Exactly contact_lift.fit_start's final evaluation (contact_lift.py:290-303), with SG's unchanged contact_rigid functions:
  G = T_jig · T_b⁻¹;  sv = ExactSD_warped.query(G·V)  (V = deformed vertices, or the CAD vertices for a rigid body)
  vertex: max_depth = max(0, -min sv), max_excess = max(0, max(-sv - a_v)), n_over_tol = #(-sv - TOL > REPORT_EXCESS)
          with a_v = design_allowance(V0) (flat-jig overlap at the design pose, >= TOL)
  faces : contact_rigid.face_scan(V, Tri, emax(V0), G) -> face_max_depth / face_max_excess / face_n_over_tol / hot_capped
  feasible = max_excess <= FEAS (0.005) and face_max_excess <= FEAS_FACE (0.01)
  lift = (V - V0)_y range.
Checked with the run's own jig model (its f002 T_jig + jig_warp coef) and with the reference's.

Speed (SG's face_scan is ~30 s wall / 110 CPU-s per body on this Jetson: 4-5 M face samples x closest + 7-ray parity):
  * face_scan_dedup = SG's face_scan minus its one redundant query (design_allowance of the coarse samples is computed
    twice; the queries are pointwise, so reusing it is bit-identical — verified against SG's face_scan / record.json).
  * engine 'cpu' = SG's Open3D/Embree ExactSD (exact SG numbers); engine 'gpu' = the same ExactSD logic with the
    Open3D scene swapped for prof_gpu's Warp scene (float32; parity identical on the reference bodies, see
    phase2/eval.json). Default 'auto' = gpu when warp is importable (PYTHONPATH=/home/jet/aiglass_ws/sg_fast/prof_gpu/pylib).
  * per-body results are cached on disk by a hash of (engine, body, V, T_b, T_jig, coef, SG contact_rigid.py).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from .sg import Ctx, sha256_file

CACHE = Path("/home/jet/aiglass_ws/sg_fast/work_eval/cache")
ALLOW_CACHE = CACHE
GPU_PYLIB = "/home/jet/aiglass_ws/sg_fast/prof_gpu/pylib"
FEAS_VERSION = "feas-v2"          # cpu results: identical numbers since v2 (validated against record.json)
FEAS_VERSION_GPU = "feas-gpu-v3"  # gpu: fused parity kernel
_GPU_OK = None


def gpu_available() -> bool:
    global _GPU_OK
    if _GPU_OK is None:
        try:
            if GPU_PYLIB not in sys.path:
                sys.path.append(GPU_PYLIB)
            import warp  # noqa: F401
            _GPU_OK = True
        except Exception:  # noqa: BLE001
            _GPU_OK = False
    return _GPU_OK


def resolve_engine(engine: str | None) -> str:
    e = (engine or os.environ.get("SGFAST_FEAS_ENGINE") or "auto").lower()
    if e == "auto":
        return "gpu" if gpu_available() else "cpu"
    if e == "gpu" and not gpu_available():
        raise RuntimeError(f"feasibility engine 'gpu' needs warp ({GPU_PYLIB})")
    return e


def _gpu_flat(ctx: Ctx):
    """The flat-jig ExactSD with its Open3D scene replaced by the Warp scene (same welded triangles)."""
    if "sf_gpu" not in ctx._body_cache:
        import open3d as o3d
        from . import gpu_rc
        cr = ctx.m.cr
        gs = gpu_rc.GpuRaycastingScene()
        for V, T in ctx.jig_meshes():
            Vw, Tw = cr.weld(np.asarray(V, np.float64), np.asarray(T))
            m = o3d.t.geometry.TriangleMesh()
            m.vertex.positions = o3d.core.Tensor(Vw.astype(np.float32))
            m.triangle.indices = o3d.core.Tensor(Tw.astype(np.int32))
            gs.add_triangles(m)
        sf = copy.copy(ctx.SF())
        sf.scene = gs
        sf.name = "jig (flat CAD, gpu)"
        sf._is_gpu = True
        ctx._body_cache["sf_gpu"] = sf
    return ctx._body_cache["sf_gpu"]


def engine_sd(ctx: Ctx, engine: str, coef, deg):
    """(SW, SF) ExactSD pair for the engine."""
    if engine == "cpu":
        return ctx.SW(coef, deg), ctx.SF()
    sf = _gpu_flat(ctx)
    key = ("sw_gpu", int(deg), np.asarray(coef, np.float64).tobytes())
    if key not in ctx._body_cache:
        sw = copy.copy(sf)
        sw.coef, sw.deg, sw.name = np.asarray(coef, np.float64), int(deg), "jig (warped, analytic, gpu)"
        ctx._body_cache[key] = sw
    return ctx._body_cache[key], sf


_VK = {}


def _votes_kernel():
    if "k" not in _VK:
        from . import gpu_rc
        wp = gpu_rc._warp()

        @wp.kernel
        def k_votes(mesh: wp.uint64, O: wp.array(dtype=wp.vec3), D: wp.array(dtype=wp.vec3), nd: int, out: wp.array(dtype=wp.int32)):
            i = wp.tid()
            v = int(0)
            for k in range(nd):
                c = wp.mesh_query_ray_count_intersections(mesh, O[i], D[k])
                v += c % 2
            out[i] = v
        _VK["k"], _VK["wp"] = k_votes, wp
    return _VK["k"], _VK["wp"]


def gpu_votes(sd, Yq):
    """Same as ExactSD.votes(Yq) on the Warp scene (one launch for the 7 directions; float32 origins/directions as SG)."""
    k, wp = _votes_kernel()
    gs = sd.scene
    if gs._mesh is None:
        gs._build()
    O = wp.array(np.ascontiguousarray(Yq.astype(np.float32)), dtype=wp.vec3, device=gs.device)
    D = wp.array(np.ascontiguousarray(sd.D.astype(np.float32)), dtype=wp.vec3, device=gs.device)
    out = wp.empty(len(Yq), dtype=wp.int32, device=gs.device)
    if len(Yq):
        wp.launch(k, dim=len(Yq), inputs=[gs._mesh.id, O, D, len(sd.D)], outputs=[out], device=gs.device)
    return out.numpy().astype(int)


def sd_query(sd, Y, parity_max=None):
    """ExactSD.query(Y, parity_max) without the gradient: (s, d, votes) with the same arithmetic as SG."""
    Y = np.asarray(Y, np.float64)
    Yq = sd.unwarp(Y)
    r = sd.scene.compute_closest_points(sd.o3c.Tensor(Yq.astype(np.float32)))
    q = r["points"].numpy().astype(np.float64)
    d = np.linalg.norm(Yq - q, axis=1)
    vt = np.zeros(len(Y), int)
    idx = np.arange(len(Y)) if parity_max is None else np.nonzero(d < parity_max)[0]
    if len(idx):
        vt[idx] = gpu_votes(sd, Yq[idx]) if getattr(sd, "_is_gpu", False) else sd.votes(Yq[idx])
    inside = vt * 2 > len(sd.D)
    return np.where(inside, -d, d), d, vt


def allowance(ctx: Ctx, SF, X):
    """contact_rigid.design_allowance(X)[0] with SF = the flat-jig ExactSD of the engine."""
    cr = ctx.m.cr
    s, _, _ = sd_query(SF, X, parity_max=cr.CAND_R)
    return np.maximum(cr.TOL, np.maximum(0.0, -s))


def design_allowance_cached(ctx: Ctx, b: int):
    """a_v = contact_rigid.design_allowance(V0) — depends only on the CAD; cached on disk by CAD hash (computed on cpu)."""
    key = f"allow_{ctx.cad_sha[:16]}_b{b}"
    if key in ctx._body_cache:
        return ctx._body_cache[key]
    f = ALLOW_CACHE / f"{key}.npz"
    if f.exists():
        z = np.load(f)
        val = (z["a"], float(z["design_overlap"]))
    else:
        cr = ctx.m.cr
        cr._W["SF"] = ctx.SF()
        a, ov = cr.design_allowance(ctx.body_V0(b))
        ALLOW_CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(f, a=a, design_overlap=ov)
        val = (a, float(ov))
    ctx._body_cache[key] = val
    return val


def face_scan_dedup(ctx: Ctx, V, Tri, emax, G, SW=None, SF=None, max_hot=None):
    """contact_rigid.face_scan with the same samples, thresholds and arithmetic, minus work that cannot change the result:
    the design allowance of the coarse samples is reused instead of queried a second time (SG: aS = design_allowance(
    vstack(S, S2)); here r_[a_coarse, allowance(S2)]; the queries are pointwise) and ExactSD gradients are not computed."""
    cr = ctx.m.cr
    SW = cr._W["SW"] if SW is None else SW
    SF = cr._W["SF"] if SF is None else SF
    transform = ctx.m.scene.transform
    max_hot = cr.FACE_MAX_HOT if max_hot is None else max_hot
    _, d0, _ = sd_query(SW, transform(G, V), parity_max=0.0)
    dmin = d0[Tri].min(1)
    near = np.nonzero(dmin < cr.FACE_NEAR + emax / 2)[0]
    S, ti = cr.tri_samples(V, Tri[near], cr.FACE_COARSE)
    if not len(S):
        return dict(max_depth=0.0, max_excess=0.0, n_samples=0, n_over_tol=0, worst=np.zeros((0, 3)), worst_a=np.zeros(0))
    s, _, _ = sd_query(SW, transform(G, S), parity_max=cr.FACE_NEAR + 0.5)
    a_coarse = allowance(ctx, SF, S)
    hot_mask = (-s - a_coarse) > -0.06
    hot_depth = {}
    for t, dd in zip(near[ti[hot_mask]], -s[hot_mask]):
        if dd > hot_depth.get(t, -1.0):
            hot_depth[t] = dd
    hot = np.array(sorted(hot_depth, key=lambda t: -hot_depth[t]), dtype=int)
    capped = len(hot) > max_hot
    hot = hot[:max_hot]
    aS = a_coarse
    if len(hot):
        S2, _ = cr.tri_samples(V, Tri[hot], cr.FACE_FINE)
        s2, _, _ = sd_query(SW, transform(G, S2), parity_max=cr.FACE_NEAR + 0.5)
        S, s, aS = np.vstack([S, S2]), np.r_[s, s2], np.r_[a_coarse, allowance(ctx, SF, S2)]
    ex = -s - aS
    return dict(max_depth=float(max(0.0, -s.min())), max_excess=float(max(0.0, ex.max())), n_samples=int(len(S)),
                n_over_tol=int((-s - cr.TOL > cr.REPORT_EXCESS).sum()), n_bad=int((ex > cr.FEAS).sum()), hot_capped=bool(capped),
                n_hot=int(len(hot_depth)))


def _key(*arrs, extra=""):
    h = hashlib.sha1(extra.encode())
    for a in arrs:
        h.update(np.ascontiguousarray(np.asarray(a, np.float64)).view(np.uint8))
    return h.hexdigest()


_CR_SHA = {}


def check_body(ctx: Ctx, b: int, T_b, Vd_parts, T_jig, jig, engine="cpu", faces=True, sg_face_scan=False, cache=True) -> dict:
    cr = ctx.m.cr
    assert abs(jig["scale"] - cr.POLY_SCALE) < 1e-9
    V0 = ctx.body_V0(b)
    V = np.vstack(Vd_parts).astype(np.float64) if Vd_parts is not None else V0
    if "cr" not in _CR_SHA:
        _CR_SHA["cr"] = sha256_file(Path(cr.__file__))[:16]
    def kf(eng, fc):
        return CACHE / ("feas_" + _key(V, T_b, T_jig, jig["coef"], extra=f"{FEAS_VERSION if eng == 'cpu' else FEAS_VERSION_GPU}|{eng}|b{b}|deg{jig['degree']}|faces{fc}|"
                                                                          f"sg{sg_face_scan}|{_CR_SHA['cr']}|{ctx.cad_sha[:16]}") + ".json")
    cf = kf(engine, faces)
    if cache:       # an exact (cpu) result for identical inputs is preferred, e.g. the reference's own bodies
        for c in ([kf("cpu", True), kf("cpu", faces)] if engine != "cpu" else [kf("cpu", True)]) + [cf]:
            if c.exists():
                r = json.loads(c.read_text())
                r["cached"] = True
                return r
    t0 = time.time()
    SW, SF = engine_sd(ctx, engine, jig["coef"], jig["degree"])
    cr._W["SW"], cr._W["SF"] = SW, SF
    Tri, emax = ctx.body_tris(b)
    a_v, overlap = design_allowance_cached(ctx, b)
    G = T_jig @ np.linalg.inv(T_b)
    sv, _, vt = sd_query(SW, ctx.m.scene.transform(G, V))
    inf = dict(split=(vt > 0) & (vt < len(SW.D)))
    ex_v = -sv - a_v
    r = dict(engine=engine, max_depth=float(max(0.0, -sv.min())), max_excess=float(max(0.0, ex_v.max())),
             n_over_tol=int((-sv - cr.TOL > cr.REPORT_EXCESS).sum()), n_excess=int((ex_v > cr.FEAS).sum()),
             split_votes=int(inf["split"].sum()), design_overlap_flat=overlap, vertex_feasible=bool(ex_v.max() <= cr.FEAS))
    if faces:
        fc = cr.face_scan(V, Tri, emax, G) if sg_face_scan else face_scan_dedup(ctx, V, Tri, emax, G, SW, SF)
        r.update(face_max_depth=fc["max_depth"], face_max_excess=fc["max_excess"], face_n_over_tol=fc["n_over_tol"],
                 face_hot_capped=fc.get("hot_capped"), face_samples=fc["n_samples"],
                 feasible=bool(ex_v.max() <= cr.FEAS and fc["max_excess"] <= cr.FEAS_FACE))
    else:
        r.update(face_max_depth=None, face_max_excess=None, face_n_over_tol=None, feasible=None)
    r["time_s"] = round(time.time() - t0, 2)
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(r))
    r["cached"] = False
    return r


REC_KEYS = ("max_depth", "max_excess", "n_over_tol", "face_max_depth", "face_max_excess", "face_n_over_tol", "feasible", "lift_min", "lift_max")
LIFT_TOL = 1e-9      # mm: (V_def - V0)_y vs SG's B c (float rounding only)


def run_feas(ctx: Ctx, data: dict, ref_data: dict, which=("own_jig", "ref_jig"), engine="cpu", ref_jig_faces=True,
             sg_face_scan=False) -> dict:
    out = {}
    for b in (1, 2, 3):
        e = data["exps"].get(b)
        if e is None:
            continue
        Vd = e["deformed"].get(b)
        V0 = ctx.body_V0(b)
        r = dict(exp=e["exp"], deformed=Vd is not None)
        if Vd is not None:
            dV = np.vstack(Vd).astype(np.float64) - V0
            r.update(lift_min=float(dV[:, 1].min()), lift_max=float(dV[:, 1].max()),
                     non_vertical_max=float(np.abs(dV[:, [0, 2]]).max()))
        else:
            r.update(lift_min=0.0, lift_max=0.0)
        own_T_jig = data["T_jig"] if data["T_jig"] is not None else ref_data["T_jig"]
        own_jig = data["jig"] if data["jig"] is not None else ref_data["jig"]
        if "own_jig" in which:
            r["own_jig"] = check_body(ctx, b, e["T"][b], Vd, own_T_jig, own_jig, engine=engine, sg_face_scan=sg_face_scan)
            r["own_jig"]["jig_from"] = "own f002" if data["jig"] is not None else "reference f002 (run has no own front)"
        if "ref_jig" in which:
            same = np.array_equal(own_T_jig, ref_data["T_jig"]) and np.array_equal(own_jig["coef"], ref_data["jig"]["coef"])
            r["ref_jig"] = dict(r["own_jig"], same_as_own=True) if (same and "own_jig" in r) else \
                check_body(ctx, b, e["T"][b], Vd, ref_data["T_jig"], ref_data["jig"], engine=engine, faces=ref_jig_faces,
                           sg_face_scan=sg_face_scan)
        rec = (e.get("record") or {}).get("fit") or {}
        best = rec.get("best_start")
        if best and best in rec.get("runs", {}):
            run = rec["runs"][best]
            rr = {k: run.get(k) for k in REC_KEYS}
            r["record_best_start"] = dict(start=best, **rr)
            if "own_jig" in r and data["jig"] is not None:
                mine = dict(r["own_jig"], lift_min=r["lift_min"], lift_max=r["lift_max"])
                rep = {}
                for k in REC_KEYS:
                    if rr[k] is None or mine.get(k) is None:
                        continue
                    if k.startswith("lift"):
                        rep[k] = abs(mine[k] - rr[k]) <= LIFT_TOL
                    else:
                        rep[k] = mine[k] == rr[k]
                r["record_reproduced"] = rep
                r["record_max_abs_diff"] = max((abs(float(mine[k]) - float(rr[k])) for k in rep), default=None)
        out[str(b)] = r
    return out


def evaluate_feas(ctx: Ctx, ref_data: dict, cand_data: dict, opts: dict, ref_cached=None) -> dict:
    engine = resolve_engine(opts.get("feas_engine"))
    ref_engine = opts.get("feas_ref_engine") or "cpu"         # the reference side is computed once, exactly, then cached
    t0 = time.time()
    ref = ref_cached if ref_cached is not None else run_feas(ctx, ref_data, ref_data, which=("own_jig",), engine=ref_engine)
    t1 = time.time()
    cand = run_feas(ctx, cand_data, ref_data, engine=engine, ref_jig_faces=opts.get("feas_ref_jig_faces", True))
    cr = ctx.m.cr
    return dict(engine=dict(cand=engine, ref=ref_engine), ref=ref, cand=cand, time_s=dict(ref=round(t1 - t0, 2), cand=round(time.time() - t1, 2)),
                constants=dict(TOL=cr.TOL, FEAS=cr.FEAS, FEAS_FACE=cr.FEAS_FACE, REPORT_EXCESS=cr.REPORT_EXCESS, FACE_MAX_HOT=cr.FACE_MAX_HOT))
