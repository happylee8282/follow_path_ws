"""Result-root conventions (see README.md): a run = SG-layout results dir + series + EXP_b1..b3 + path CSVs."""
from __future__ import annotations

from pathlib import Path

from .sg import DEFAULT_SRC_SET, PATH_OF_BODY, results_dir, sha256_file

DEFAULT_EXPS = ("R15opt_lift_CR_h15_lb1", "R15opt_lift_CR_h15_lb1_b2", "R15opt_lift_CR_h15_lb1_b3")
FALLBACK_EXPS = ("R15_lift_CR_h15_lb1", "R15_lift_CR_h15_lb1_b2", "R15_lift_CR_h15_lb1_b3")


def parse_exps(s):
    """'A,B,C' -> {1: A, 2: B, 3: C}; '-' or '' marks a body that the run does not provide."""
    if s is None:
        return None
    parts = [p.strip() for p in s.split(",")]
    if len(parts) == 1:
        parts = parts * 3
    if len(parts) != 3:
        raise ValueError(f"--exps needs 1 or 3 comma-separated EXP ids: {s!r}")
    return {b: (p if p not in ("", "-", "none", "None") else None) for b, p in zip((1, 2, 3), parts)}


def default_exps(root: Path, series: str):
    d = root / f"experiments_{series}"
    for cand in (DEFAULT_EXPS, FALLBACK_EXPS):
        if all((d / e / "transforms.npz").exists() for e in cand):
            return dict(zip((1, 2, 3), cand))
    raise FileNotFoundError(f"{d}: neither R15opt nor R15 b1-b3 experiments found; pass --exps")


def find_path_csv(d: Path, n: int, prefer_set=DEFAULT_SRC_SET):
    d = Path(d)
    if d.is_file():
        return d
    if (d / f"path{n}.csv").is_file():
        return d / f"path{n}.csv"
    hits = sorted(p for p in d.rglob(f"path{n}.csv") if not p.name.startswith("."))
    if len(hits) > 1:
        pref = [h for h in hits if h.parent.name == prefer_set]
        if len(pref) == 1:
            return pref[0]
        raise ValueError(f"{d}: {len(hits)} candidates for path{n}.csv: {[str(h) for h in hits[:6]]}")
    return hits[0] if hits else None


def default_paths(root: Path, series: str, exps: dict):
    out = {}
    for b, n in PATH_OF_BODY.items():
        e = exps.get(b)
        if e is None:
            out[n] = None
            continue
        d = root / "path_from_reg" / f"{series}_{e}"
        out[n] = find_path_csv(d, n) if d.is_dir() else None
    return out


def make_run(root, series: str, exps=None, paths_dir=None, label=None, f002=None) -> dict:
    rd = results_dir(root, series)
    exps = parse_exps(exps) if isinstance(exps, str) else exps
    if exps is None:
        exps = default_exps(rd, series)
    if paths_dir:
        paths = {n: find_path_csv(Path(paths_dir), n) for n in PATH_OF_BODY.values()}
    else:
        paths = default_paths(rd, series, exps)
    fd = Path(f002) if f002 else rd / f"f002_{series}"
    own = fd if (fd / "eval_sets.npz").exists() else None
    return dict(label=label or str(rd), root=str(rd), series=series, exps=exps, paths={n: (str(p) if p else None) for n, p in paths.items()},
                f002=str(own) if own else None)


def run_fingerprint(run: dict) -> list:
    """(path, size, mtime) of every input file of a run; used to cache reference evaluations."""
    rd = Path(run["root"])
    files = []
    if run.get("f002"):
        files += [Path(run["f002"]) / "eval_sets.npz", Path(run["f002"]) / "jig_warp.npz"]
    for b, e in run["exps"].items():
        if e:
            d = rd / f"experiments_{run['series']}" / e
            files += [d / "transforms.npz", d / "deformed_vertices.npz", d / "record.json"]
    files += [Path(p) for p in run["paths"].values() if p]
    fp = []
    for f in files:
        if f.exists():
            s = f.stat()
            fp.append([str(f), s.st_size, int(s.st_mtime)])
    return fp


def eval_sets_sha(f002_dir) -> str:
    return sha256_file(Path(f002_dir) / "eval_sets.npz")
