"""Environment and SG-module access for sgfast.front.

SG modules are imported, unmodified, from a pristine copy of the smartglass src at IMPORT_ROOT/src
(IMPORT_ROOT = sgfast/front/_sgroot: src copy, data -> SG data, results/f001_v4 copy). Several SG modules create
directories under <IMPORT_ROOT>/results at import time (rdir); they never write into an output root.

Nothing in sgfast.front reads SG's module-level series state (common.SERIES / RESULTS / PCD_PATH). The series
configuration (sensor radius, magnet bodies, CAD) is resolved per call by series_config(), from SG's own tables.

setup() must run before numpy is imported for the BLAS thread setting to take effect. OPENBLAS_NUM_THREADS=1 is
NOT allowed (it breaks bit-identity of the TEMPLE_L ICP, Phase 1); 2 is the validated value.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import sys
import types
from pathlib import Path

SG_SSD = Path("/home/jet/aiglass_ws/smartglass")
PKG_DIR = Path(__file__).resolve().parent
IMPORT_ROOT = Path(os.environ.get("SGFAST_SG_ROOT", str(PKG_DIR / "_sgroot")))
IMPORT_SERIES = "t191648"          # a v7-config series; only fixes SG module constants at import time
BLAS_THREADS = "2"
_DONE = {}


def setup():
    """Set BLAS/OMP threads (before numpy import), put the SG src copy on sys.path, stub cad_io's OCP import."""
    if _DONE.get("setup"):
        return
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        if os.environ.get(k) in (None, "", "1"):
            os.environ[k] = BLAS_THREADS
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("NUMBA_CACHE_DIR", "/home/jet/aiglass_ws/sg_fast/work_front/numba_cache")
    _DONE["numpy_preimported"] = "numpy" in sys.modules
    src = str(IMPORT_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    if "cad_io" not in sys.modules:
        sys.modules["cad_io"] = _cad_io_stub(IMPORT_ROOT / "src" / "cad_io.py")
    old = os.environ.get("SG_SERIES")
    os.environ["SG_SERIES"] = IMPORT_SERIES
    try:
        import common  # noqa: F401  (reads SG_SERIES once)
        import scene  # noqa: F401
        import icp  # noqa: F401
        import align_init  # noqa: F401
        import segment  # noqa: F401
    finally:
        if old is None:
            os.environ.pop("SG_SERIES", None)
        else:
            os.environ["SG_SERIES"] = old
    _DONE["setup"] = True


def _cad_io_stub(real_path):
    """cad_io imports OCP (1.4 s) at module level, but the pipeline only needs load_cached. The stub provides
    load_cached (verbatim copy) and loads the real module on first access of any other name (PEP 562)."""
    m = types.ModuleType("cad_io")
    m.__file__ = str(real_path)
    m.__doc__ = "sgfast stub of SG cad_io (load_cached only; other names load the real module lazily)"

    def load_cached(cache_dir):
        import json
        import numpy as np
        cache_dir = Path(cache_dir)
        meta = json.loads((cache_dir / "cad_parts.json").read_text())
        d = np.load(cache_dir / "cad_parts.npz")
        parts = []
        for mm in meta["parts"]:
            i = mm["idx"]
            parts.append(dict(name=mm["name"], path=mm["path"], group=mm["group"], vertices=d[f"v{i}"],
                              triangles=d[f"t{i}"], face_id=d[f"f{i}"], surf_type=d[f"s{i}"]))
        return parts

    def __getattr__(name):
        spec = importlib.util.spec_from_file_location("_sg_cad_io_real", str(real_path))
        real = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(real)
        return getattr(real, name)

    m.load_cached = load_cached
    m.__getattr__ = __getattr__
    return m


def sg(name):
    """Import an SG module by name (after setup)."""
    setup()
    return __import__(name)


# ----------------------------------------------------------------------------- series configuration
def _sg_tables():
    if "tables" in _DONE:
        return _DONE["tables"]
    tree = ast.parse((IMPORT_ROOT / "src" / "common.py").read_text())
    radius, radius_default, magnets = None, None, None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
            if nm == "SENSOR_RADIUS_MM":       # {...}.get(SERIES, 0.6)
                radius = ast.literal_eval(node.value.func.value)
                radius_default = ast.literal_eval(node.value.args[1])
            elif nm == "MAGNET_BODIES":        # SERIES in (...)
                magnets = ast.literal_eval(node.value.comparators[0])
    _DONE["tables"] = (radius, radius_default, tuple(magnets))
    return _DONE["tables"]


def series_config(series):
    """SG's per-series configuration, resolved without importing common for that series.
    Unknown series (new captures) get the v7 production settings (radius 0.53 mm, magnets on, CAD 1028_1, f001_v4),
    which every SG series since v7 uses; config_source records which rule applied."""
    common = sg("common")
    radius, radius_default, magnets = _sg_tables()
    known = series in common._INPUTS
    if known:
        (cad_path, cad_sha), (pcd_path, pcd_sha) = common._INPUTS[series]
        cfg = dict(series=series, config_source="sg_tables", sensor_radius_mm=radius.get(series, radius_default),
                   magnet_bodies=series in magnets, cad_path=str(cad_path), cad_sha256=cad_sha, pcd_path_sg=str(pcd_path),
                   pcd_sha256_sg=pcd_sha)
    else:
        cad_path, cad_sha = common._CAD_1028_1
        cfg = dict(series=series, config_source="default_v7", sensor_radius_mm=0.53, magnet_bodies=True, cad_path=str(cad_path),
                   cad_sha256=cad_sha, pcd_path_sg=None, pcd_sha256_sg=None)
    shared = common._SHARED.get(series, {"f001": "v4"} if not known else {})
    cfg["f001"] = shared.get("f001", series)
    cfg["pcd_filter"] = None
    return cfg


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_to_sg_root(path):
    """SG records input paths relative to its ROOT ('data/PCD/x.pcd'); keep that form when the file is under SG data."""
    p = Path(path).resolve()
    for root in (SG_SSD, IMPORT_ROOT):
        try:
            return str(p.relative_to(Path(root).resolve()))
        except ValueError:
            pass
    try:
        return "data/" + str(p.relative_to((SG_SSD / "data").resolve()))
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------- runnable SG roots for outputs
def make_sg_root(root, copy_src=True):
    """Make <root> a runnable SG root (src copy, data link, results/f001_v4), so that SG's own scripts
    (SG_SERIES=<series>) read the stage outputs sgfast writes into <root>/results."""
    import shutil
    import subprocess
    root = Path(root)
    (root / "results").mkdir(parents=True, exist_ok=True)
    if copy_src and not (root / "src").exists():
        subprocess.run(["rsync", "-a", "--exclude", "__pycache__", str(IMPORT_ROOT / "src") + "/", str(root / "src") + "/"], check=True)
    if not (root / "data").exists():
        (root / "data").symlink_to(SG_SSD / "data")
    if not (root / "results" / "f001_v4").exists():
        shutil.copytree(IMPORT_ROOT / "results" / "f001_v4", root / "results" / "f001_v4")
    return root


def results_dir(out_root):
    """Outputs go to <out_root>/results (SG layout). An out_root that already is a 'results' dir is used as is."""
    out_root = Path(out_root)
    return out_root if out_root.name == "results" else out_root / "results"


# ----------------------------------------------------------------------------- numpy OpenBLAS thread control (runtime)
_BLAS = {}


def _blas_lib():
    if "lib" not in _BLAS:
        import ctypes
        import glob
        import numpy as np
        lib, fset, fget = None, None, None
        for path in sorted(glob.glob(str(Path(np.__file__).parent.parent / "numpy.libs" / "libscipy_openblas64_*.so*"))):
            try:
                lib = ctypes.CDLL(path)
            except OSError:
                continue
            for nm in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads_64_", "openblas_set_num_threads64_",
                       "openblas_set_num_threads"):
                if hasattr(lib, nm):
                    fset = getattr(lib, nm)
                    break
            for nm in ("scipy_openblas_get_num_threads64_", "scipy_openblas_get_num_threads_64_", "openblas_get_num_threads64_",
                       "openblas_get_num_threads"):
                if hasattr(lib, nm):
                    fget = getattr(lib, nm)
                    break
            if fset is not None:
                break
        if fset is not None:
            fset.argtypes = [ctypes.c_int]
            fset.restype = None
        if fget is not None:
            fget.restype = ctypes.c_int
        _BLAS["lib"] = (fset, fget)
    return _BLAS["lib"]


def blas_get_threads():
    _, fget = _blas_lib()
    return int(fget()) if fget is not None else None


def blas_set_threads(n):
    fset, _ = _blas_lib()
    if fset is None:
        raise RuntimeError("numpy OpenBLAS thread control not found")
    fset(int(n))


class blas_threads:
    """Context manager: numpy's OpenBLAS uses n threads inside (SG's default environment = all cores: os.cpu_count()).
    Phase 2 finding: the 80k-point jig ICP is 1-ulp sensitive to the BLAS thread count (2 vs 12); SG runs with the default."""

    def __init__(self, n):
        self.n = int(n) if n else None

    def __enter__(self):
        if self.n:
            self.old = blas_get_threads()
            blas_set_threads(self.n)
        return self

    def __exit__(self, *a):
        if self.n and self.old:
            blas_set_threads(self.old)
        return False
