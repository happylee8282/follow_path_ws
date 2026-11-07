"""STEP CAD loader: XCAF assembly traversal + per-part fine tessellation.

원본 STEP 파일은 읽기만 하며 수정하지 않는다. 출력 단위는 mm (STEP length unit = MILLI METRE).
각 삼각형에 B-rep face id 와 surface type 을 기록하고, B-rep 곡면으로의 정확 투영을 이용해
테셀레이션 chord 오차를 검증할 수 있게 한다.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.gp import gp_Pnt
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

SURF_TYPES = {0: "plane", 1: "cylinder", 2: "cone", 3: "sphere", 4: "torus", 5: "bezier", 6: "bspline",
              7: "revolution", 8: "extrusion", 9: "offset", 10: "other"}


def _label_name(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return ""


def _tessellate(shape, lin_defl: float, ang_defl: float):
    BRepMesh_IncrementalMesh(shape, lin_defl, False, ang_defl, True)
    verts, tris, fids = [], [], []
    faces, stypes = [], []
    retried, failed = [], []
    off = 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        fi = len(faces)
        faces.append(face)
        stypes.append(int(BRepAdaptor_Surface(face).GetType()))
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            # 전역 메싱에서 삼각분할이 생성되지 않은 face: 해당 face 만 완화된 deflection 으로 재시도.
            # (v1 에서는 경고 없이 누락됨 → TEMPLE_L face 122(평면 162 mm²) 구멍. 평면 face 는 chord 오차 0.)
            for lin_r, ang_r in ((lin_defl * 2, ang_defl * 2), (lin_defl * 5, ang_defl * 5), (lin_defl * 10, ang_defl * 5)):
                BRepMesh_IncrementalMesh(face, lin_r, False, ang_r, False)
                loc = TopLoc_Location()
                tri = BRep_Tool.Triangulation_s(face, loc)
                if tri is not None:
                    retried.append(dict(face=fi, lin_defl=lin_r, ang_defl=ang_r, surf_type=stypes[-1]))
                    break
            if tri is None:
                failed.append(dict(face=fi, surf_type=stypes[-1]))
        if tri is not None:
            trsf = loc.Transformation()
            n = tri.NbNodes()
            v = np.empty((n, 3))
            for i in range(1, n + 1):
                p = tri.Node(i).Transformed(trsf)
                v[i - 1] = (p.X(), p.Y(), p.Z())
            m = tri.NbTriangles()
            t = np.empty((m, 3), dtype=np.int64)
            for i in range(1, m + 1):
                a, b, c = tri.Triangle(i).Get()
                t[i - 1] = (a - 1, b - 1, c - 1)
            if face.Orientation() == TopAbs_REVERSED:
                t = t[:, [0, 2, 1]]
            verts.append(v)
            tris.append(t + off)
            fids.append(np.full(m, fi, dtype=np.int32))
            off += n
        exp.Next()
    if not verts:
        return dict(vertices=np.zeros((0, 3)), triangles=np.zeros((0, 3), dtype=np.int64),
                    face_id=np.zeros(0, np.int32), surf_type=np.zeros(0, np.int8), faces=faces,
                    retried_faces=retried, failed_faces=failed)
    return dict(vertices=np.vstack(verts), triangles=np.vstack(tris), face_id=np.concatenate(fids),
                surf_type=np.array(stypes, np.int8), faces=faces, retried_faces=retried, failed_faces=failed)


def mesh_boundary_stats(V, T, tol=1e-5):
    """정점 용접(tol mm) 후 경계 edge(1개 삼각형에만 속함) 수와 비매니폴드 edge 수 — 메쉬 구멍 점검."""
    key = np.round(V / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    F = inv[T]
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    E = E[E[:, 0] != E[:, 1]]
    _, cnt = np.unique(E, axis=0, return_counts=True)
    return dict(boundary_edges=int((cnt == 1).sum()), nonmanifold_edges=int((cnt > 2).sum()), n_edges=int(len(cnt)))


def chord_error_check(part: dict, n_samples: int = 2000, seed: int = 0):
    """메쉬 삼각형 위 무작위 점을 소속 B-rep face 의 곡면에 정확 투영하여 거리(chord 오차) 측정."""
    rng = np.random.default_rng(seed)
    V, T, F = part["vertices"], part["triangles"], part["face_id"]
    if len(T) == 0:
        return None
    A = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 2
    ti = rng.choice(len(T), n_samples, p=A / A.sum())
    r1, r2 = rng.random(n_samples), rng.random(n_samples)
    s = np.sqrt(r1)
    bary = np.c_[1 - s, s * (1 - r2), s * r2]
    X = (V[T[ti]] * bary[:, :, None]).sum(1)
    surf_cache = {}
    d = np.full(n_samples, np.nan)
    for k in range(n_samples):
        fi = int(F[ti[k]])
        if fi not in surf_cache:
            surf_cache[fi] = BRep_Tool.Surface_s(part["faces"][fi])
        proj = GeomAPI_ProjectPointOnSurf(gp_Pnt(*X[k]), surf_cache[fi])
        if proj.NbPoints() > 0:
            d[k] = proj.LowerDistance()
    d = d[np.isfinite(d)]
    return dict(n=int(len(d)), mean=float(d.mean()), p95=float(np.percentile(d, 95)), max=float(d.max()),
                rms=float(np.sqrt((d ** 2).mean())))


def load_step_parts(step_path: str, lin_defl: float = 0.01, ang_defl: float = 0.1):
    """Return list of dict(name, path, vertices, triangles, face_id, surf_type, faces) in assembly coords (mm)."""
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(step_path)) != IFSelect_RetDone:
        raise RuntimeError(f"STEP read failed: {step_path}")
    reader.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    parts = []

    def visit(label: TDF_Label, loc: TopLoc_Location, path: str):
        name = _label_name(label)
        ref = TDF_Label()
        if XCAFDoc_ShapeTool.IsReference_s(label) and XCAFDoc_ShapeTool.GetReferredShape_s(label, ref):
            loc = loc.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(label))
            label = ref
            name = name or _label_name(label)
        cur = f"{path}/{name}" if path else name
        if XCAFDoc_ShapeTool.IsAssembly_s(label):
            comps = TDF_LabelSequence()
            XCAFDoc_ShapeTool.GetComponents_s(label, comps, False)
            for i in range(1, comps.Length() + 1):
                visit(comps.Value(i), loc, cur)
        else:
            shape = XCAFDoc_ShapeTool.GetShape_s(label).Moved(loc)
            tess = _tessellate(shape, lin_defl, ang_defl)
            parts.append(dict(name=name, path=cur, **tess))

    roots = TDF_LabelSequence()
    st.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        visit(roots.Value(i), TopLoc_Location(), "")
    return parts


def load_cached(cache_dir) -> list[dict]:
    """f001 에서 저장한 테셀레이션 캐시(npz+json) 로딩. faces(B-rep) 는 포함하지 않는다."""
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / "cad_parts.json").read_text())
    d = np.load(cache_dir / "cad_parts.npz")
    parts = []
    for m in meta["parts"]:
        i = m["idx"]
        parts.append(dict(name=m["name"], path=m["path"], group=m["group"], vertices=d[f"v{i}"],
                          triangles=d[f"t{i}"], face_id=d[f"f{i}"], surf_type=d[f"s{i}"]))
    return parts


if __name__ == "__main__":
    step, out = sys.argv[1], Path(sys.argv[2])
    lin = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    parts = load_step_parts(step, lin_defl=lin)
    print("tessellation time", time.time() - t0)
    for p in parts:
        print(p["path"], len(p["triangles"]))
