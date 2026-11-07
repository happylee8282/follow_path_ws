"""Glue to SG's own, unchanged code (private copy in ./sgroot/src) plus result-root loaders.

All SG functions are imported from the private copy `sgroot/src` (rsync of the SG SSD src, verified equal to
ref_base/src). Nothing in SG is modified. Paths are always passed explicitly, so the module-level SG_SERIES of
SG's `common` does not influence any number computed here.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PKG = Path(__file__).resolve().parent
SGROOT = Path(os.environ.get("SGFAST_EVAL_SGROOT", PKG / "sgroot"))
SG_SSD = Path("/home/jet/aiglass_ws/smartglass")
SG_DATA = SG_SSD / "data"
DEFAULT_SRC_SET = "aiglass_ws_bonding_path1030"
BODY_OF_PATH = {1: 1, 4: 2, 5: 3}          # corrected path n -> body b (path1 COVER_REAR, path4 TEMPLE_L, path5 TEMPLE_R)
PATH_OF_BODY = {b: n for n, b in BODY_OF_PATH.items()}
BODY_NAME = {1: "COVER_REAR", 2: "TEMPLE_L", 3: "TEMPLE_R", 4: "SPK_R", 5: "SPK_L"}
SG_MODULES = ("common", "scene", "cad_io", "evaluate", "contact_rigid", "segment", "nonrigid", "path_from_registration", "icp",
              "align_init")

_M = None


def sgm(series: str | None = None) -> SimpleNamespace:
    """Import SG modules (unchanged) from the private copy. Raises if a different SG copy is already imported."""
    global _M
    if _M is not None:
        return _M
    if series and "SG_SERIES" not in os.environ:
        os.environ["SG_SERIES"] = series
    os.environ.setdefault("MPLBACKEND", "Agg")
    src = SGROOT / "src"
    for name in SG_MODULES:
        mod = sys.modules.get(name)
        if mod is not None and Path(getattr(mod, "__file__", "")).resolve().parent != src.resolve():
            raise RuntimeError(f"SG module '{name}' is already imported from {mod.__file__}; run sgfast.eval in its own process "
                               f"(python -m sgfast.eval ...) so it uses its unchanged SG copy {src}")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import cad_io  # noqa: E402
    import common  # noqa: E402
    import contact_rigid  # noqa: E402
    import evaluate  # noqa: E402
    import nonrigid  # noqa: E402
    import path_from_registration  # noqa: E402
    import scene  # noqa: E402
    import segment  # noqa: E402
    _M = SimpleNamespace(common=common, scene=scene, cad_io=cad_io, evaluate=evaluate, cr=contact_rigid, segment=segment,
                         nonrigid=nonrigid, pfr=path_from_registration, BODIES=segment.BODIES,
                         BODY_NAMES={b: n for b, (n, _) in segment.BODIES.items()})
    return _M


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def results_dir(root, series: str | None = None) -> Path:
    """Accept an SG root (with results/) or a results dir itself."""
    root = Path(root).expanduser().resolve()
    if series and (root / f"experiments_{series}").is_dir():
        return root
    if (root / "results").is_dir():
        return root / "results"
    return root


def cad_cache_dir(series: str) -> Path:
    m = sgm(series)
    name = m.common._SHARED.get(series, {}).get("f001", series)
    return SGROOT / "results" / ("f001" if name == "v1" else f"f001_{name}")


def pcd_path(series: str) -> tuple[Path, str]:
    m = sgm(series)
    if series not in m.common._INPUTS:
        raise KeyError(f"series {series!r} is not in SG common._INPUTS")
    (_, _), (p, sha) = m.common._INPUTS[series]
    return Path(p), sha


class MemoScene:
    """SG CadScene with a memo on closest(X): identical X (bytes) -> identical result (no new Embree query).
    The result is bit-identical by construction; SG's metrics() only calls .closest()."""

    def __init__(self, cad_scene, key: str):
        self.cs, self.key, self._memo = cad_scene, key, {}

    def closest(self, X):
        X = np.ascontiguousarray(X)
        k = (X.shape, hashlib.sha1(X.view(np.uint8)).hexdigest())
        r = self._memo.get(k)
        if r is None:
            r = self.cs.closest(X)
            self._memo[k] = r
        return r

    def __getattr__(self, a):
        return getattr(self.cs, a)


class Ctx:
    """Per-series context: CAD parts, PCD points, scenes (memoized), flat jig ExactSD."""

    def __init__(self, series: str):
        self.series = series
        self.m = sgm(series)
        self.cad_dir = cad_cache_dir(series)
        self.parts = self.m.cad_io.load_cached(self.cad_dir)
        self.cad_sha = sha256_file(self.cad_dir / "cad_parts.npz")
        self.pcd_file, self.pcd_sha_expected = pcd_path(series)
        self.P = self.m.common.load_pcd(self.pcd_file)
        self._scenes = {}
        self._sf = None
        self._sw = {}
        self._body_cache = {}

    # ---------------- bodies
    def body_parts(self, b):
        return [p for p in self.parts if p["name"] in self.m.BODIES[b][1]]

    def body_V0(self, b):
        """SG contact_rigid.body_vertices(b) semantics (float64 stack of the body's parts)."""
        return np.vstack([p["vertices"] for p in self.body_parts(b)]).astype(np.float64)

    def body_tris(self, b):
        """SG contact_rigid.body_tris(b) semantics: (Tri, emax of the undeformed body)."""
        if ("tris", b) not in self._body_cache:
            tris, off = [], 0
            for p in self.body_parts(b):
                tris.append(np.asarray(p["triangles"]) + off)
                off += len(p["vertices"])
            Tri = np.vstack(tris)
            V = self.body_V0(b)
            e = [np.linalg.norm(V[Tri[:, (k + 1) % 3]] - V[Tri[:, k]], axis=1) for k in range(3)]
            self._body_cache[("tris", b)] = (Tri, np.max(np.stack(e, 1), 1))
        return self._body_cache[("tris", b)]

    def scene(self, b, Vparts=None) -> MemoScene:
        """Body scene exactly as SG builds it: rigid = rigid_experiments.BSC[b]; deformed = contact_lift.run override."""
        if Vparts is None:
            key = f"b{b}:rigid"
        else:
            h = hashlib.sha1()
            for v in Vparts:
                h.update(np.ascontiguousarray(v).view(np.uint8))
            key = f"b{b}:def:{h.hexdigest()}"
        if key not in self._scenes:
            names = self.m.BODIES[b][1]
            if Vparts is None:
                cs = self.m.scene.CadScene(self.parts, groups=("product",), names=names)
            else:
                cs = self.m.scene.CadScene(self.body_parts(b), groups=("product",), names=names, vertices_override=list(Vparts))
            self._scenes[key] = MemoScene(cs, key)
        return self._scenes[key]

    # ---------------- jig (SG ExactSD; the flat Embree scene is shared, the warp only changes the query mapping)
    def jig_meshes(self):
        return [(p["vertices"], p["triangles"]) for p in self.parts if p["group"] == "jig"]

    def SF(self):
        if self._sf is None:
            self._sf = self.m.cr.ExactSD(self.jig_meshes(), None, 0, name="jig (flat CAD)")
        return self._sf

    def SW(self, coef, deg):
        import copy
        key = (int(deg), np.asarray(coef, np.float64).tobytes())
        if key not in self._sw:
            sw = copy.copy(self.SF())
            sw.coef = np.asarray(coef, np.float64)
            sw.deg = int(deg)
            sw.name = "jig (warped, analytic)"
            self._sw[key] = sw
        return self._sw[key]


def load_sets(f002_dir: Path) -> dict:
    E = np.load(Path(f002_dir) / "eval_sets.npz")
    return {k: E[k] for k in E.files}


def load_jig_warp(f002_dir: Path):
    f = Path(f002_dir) / "jig_warp.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return dict(coef=np.asarray(z["coef"], np.float64), degree=int(z["degree"]), scale=float(z["scale"]))


def load_exp(root: Path, series: str, exp: str, nparts: dict) -> dict:
    """Read one SG experiment folder: transforms (T_WC_body1..5), deformed vertices per body (list of parts), record."""
    d = Path(root) / f"experiments_{series}" / exp
    if not (d / "transforms.npz").exists():
        raise FileNotFoundError(f"{d}/transforms.npz")
    Tz = np.load(d / "transforms.npz")
    T = {int(k[len("T_WC_body"):]): np.asarray(Tz[k], np.float64) for k in Tz.files if k.startswith("T_WC_body")}
    deformed = {}
    if (d / "deformed_vertices.npz").exists():
        Dz = np.load(d / "deformed_vertices.npz")
        for b, n in nparts.items():
            keys = [f"V_body{b}_part{k}" for k in range(n)]
            if all(k in Dz.files for k in keys):
                deformed[b] = [np.asarray(Dz[k]) for k in keys]
            elif any(k in Dz.files for k in keys):
                raise ValueError(f"{d}: body {b} has only some deformed parts")
    rec = json.loads((d / "record.json").read_text()) if (d / "record.json").exists() else None
    coef_f = Path(root) / f"experiments_{series}" / f"{exp}_lift_coef.npz"
    return dict(exp=exp, dir=str(d), T=T, deformed=deformed, record=rec, lift_coef=str(coef_f) if coef_f.exists() else None)
