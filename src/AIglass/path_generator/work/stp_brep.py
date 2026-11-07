# -*- coding: utf-8 -*-
"""STP -> brep_mesh_<tag>.npz / brep_meta_<tag>.json

면(ADVANCED_FACE) 단위로 테셀레이션하고 면별 메타(종류/면적/중심/법선/반경/축/부품명)를 뽑는다.
조립체(STP)는 XCAF로 읽어 부품 이름과 배치(location)를 그대로 가져온다.

  python stp_brep.py <input.stp> <tag>
    -> brep_mesh_<tag>.npz, brep_meta_<tag>.json   (work 폴더에 저장)
  env: LIN=선편차 mm (기본 0.04)   ANG=각편차 rad (기본 0.25)
       UP=z  → 모델을 X축으로 +90° 돌려 STEP 의 +Y(위)를 +Z 로 (y,z) → (-z,y). 기본 y = STEP 좌표 그대로

필요: pip install cadquery-ocp numpy
"""
import os, re, sys, json, time
import numpy as np

from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString, TCollection_AsciiString
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_Label
from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence
from OCP.TDataStd import TDataStd_Name
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopoDS import TopoDS
from OCP.TopLoc import TopLoc_Location
from OCP.gp import gp_Trsf, gp_Ax1, gp_Pnt, gp_Dir
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.GeomAbs import (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere,
                         GeomAbs_Torus, GeomAbs_BezierSurface, GeomAbs_BSplineSurface,
                         GeomAbs_SurfaceOfRevolution, GeomAbs_SurfaceOfExtrusion,
                         GeomAbs_OffsetSurface, GeomAbs_OtherSurface)
from OCP.GeomLProp import GeomLProp_SLProps
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib


def log(*a):
    print('[stp]', *a, flush=True)


TYPE = {GeomAbs_Plane: 'plane', GeomAbs_Cylinder: 'cylinder', GeomAbs_Cone: 'cone',
        GeomAbs_Sphere: 'sphere', GeomAbs_Torus: 'torus', GeomAbs_BezierSurface: 'bezier',
        GeomAbs_BSplineSurface: 'bspline', GeomAbs_SurfaceOfRevolution: 'revolution',
        GeomAbs_SurfaceOfExtrusion: 'extrusion', GeomAbs_OffsetSurface: 'offset',
        GeomAbs_OtherSurface: 'other'}

SRC = sys.argv[1]
TAG = sys.argv[2]
LIN = float(os.environ.get('LIN', 0.04))
ANG = float(os.environ.get('ANG', 0.25))
UP = os.environ.get('UP', 'y').lower()
W = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()

# ---------- read with assembly structure / names ----------
app = XCAFApp_Application.GetApplication_s()
doc = TDocStd_Document(TCollection_ExtendedString('d'))
app.NewDocument(TCollection_ExtendedString('MDTV-XCAF'), doc)
rd = STEPCAFControl_Reader()
rd.SetNameMode(True)
rd.SetColorMode(False)
rd.SetLayerMode(False)
if rd.ReadFile(SRC) != 1:
    raise SystemExit('read failed: ' + SRC)
rd.Transfer(doc)
st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
log('read', os.path.basename(SRC), round(time.time() - t0, 1), 's')


def lbl_name(lab):
    a = TDataStd_Name()
    if lab.FindAttribute(TDataStd_Name.GetID_s(), a):
        return TCollection_AsciiString(a.Get()).ToCString()
    return ''


def walk(lab, out, loc=None):
    """리프(부품)마다 (인스턴스 이름, 조립 위치가 적용된 shape) 를 out 에 추가.
    loc = 위쪽 조립체들의 배치를 누적한 것. 하위 조립체(예: 스피커 모듈 ASM) 안의 부품은
    자기 배치만으로는 하위 조립체 기준 좌표라, 하위 조립체의 배치를 곱해야 제자리에 온다."""
    loc = loc or TopLoc_Location()
    tgt = lab
    if st.IsReference_s(lab):
        ref = TDF_Label()
        if st.GetReferredShape_s(lab, ref):
            tgt = ref
    if st.IsAssembly_s(tgt):
        sub = loc.Multiplied(st.GetLocation_s(lab))   # 이 조립체 인스턴스의 배치를 누적
        comps = TDF_LabelSequence()
        st.GetComponents_s(tgt, comps)
        for i in range(1, comps.Length() + 1):
            walk(comps.Value(i), out, sub)
    else:
        name = lbl_name(lab) or lbl_name(tgt) or 'PART_%d' % (len(out) + 1)
        name = re.sub(r':\d+$', '', name)        # 인스턴스 번호(MAGNET_3X5:21 등)는 떼서 같은 부품끼리 한 이름으로
        out.append((name, st.GetShape_s(lab).Moved(loc)))   # GetShape(인스턴스 라벨) = 자기 배치 포함, 위 조립체 배치는 Moved 로


free = TDF_LabelSequence()
st.GetFreeShapes(free)
parts = []
ROOT = TopLoc_Location()
if UP == 'z':                                   # STEP(Creo)의 +Y 위 → +Z 위: X축 기준 +90°
    _r = gp_Trsf(); _r.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), np.pi / 2)
    ROOT = TopLoc_Location(_r)
    log('UP=z: X축 +90° 회전 (STEP +Y → +Z)')
for i in range(1, free.Length() + 1):
    walk(free.Value(i), parts, ROOT)
parts = [(n, s) for n, s in parts if not s.IsNull()]
log('parts', [p[0] for p in parts])

# ---------- tessellate per face ----------
VPs, VNs, VFs, TRIs, areas, meta = [], [], [], [], [], {}
nv = 0
fid = 0
nfail = 0
nfix = 0
for pname, shp in parts:
    bb = Bnd_Box()
    BRepBndLib.Add_s(shp, bb)
    lo, hi = bb.CornerMin(), bb.CornerMax()
    log(pname, 'bbox', [round(v, 2) for v in (lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z())])
    BRepMesh_IncrementalMesh(shp, LIN, False, ANG, True)
    ex = TopExp_Explorer(shp, TopAbs_FACE)
    while ex.More():
        f = TopoDS.Face(ex.Current())
        ex.Next()
        rev = (f.Orientation() == TopAbs_REVERSED)
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        gp = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, gp)
        area = gp.Mass()
        sa = BRepAdaptor_Surface(f, True)
        ty = TYPE.get(sa.GetType(), 'other')
        d = dict(id=fid, type=ty, part=pname, reversed=bool(rev), area_raw=float(area))

        if tri is None:
            # 파라미터화가 깨진 면: 그 면만 상대 편차 모드로 다시 메시
            for rel in (0.005, 0.05, 0.2, 0.5):
                BRepMesh_IncrementalMesh(f, rel, True, ANG, False)
                tri = BRep_Tool.Triangulation_s(f, loc)
                if tri is not None:
                    break
            if tri is None:
                nfail += 1
                log('  ! no mesh: face', fid, ty, pname)
            else:
                log('  recovered (relative mesh): face', fid, ty, pname)
        n_nodes = 0 if tri is None else tri.NbNodes()
        P = np.empty((n_nodes, 3), np.float64)
        N = np.zeros((n_nodes, 3), np.float64)
        trsf = loc.Transformation()
        srf = BRep_Tool.Surface_s(f)
        for k in range(1, n_nodes + 1):
            p = tri.Node(k).Transformed(trsf)
            P[k - 1] = (p.X(), p.Y(), p.Z())
        if n_nodes and tri.HasUVNodes() and srf is not None:
            props = GeomLProp_SLProps(srf, 1, 1e-7)
            for k in range(1, n_nodes + 1):
                uv = tri.UVNode(k)
                props.SetParameters(uv.X(), uv.Y())
                if props.IsNormalDefined():
                    nn = props.Normal()      # Surface_s(f) 는 이미 배치(location)가 적용된 곡면 → 다시 변환하면 안 된다
                    N[k - 1] = (nn.X(), nn.Y(), nn.Z())
        T = np.zeros((0, 3), np.int64)
        if n_nodes:
            tl = []
            for k in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(k).Get()
                tl.append((a - 1, b - 1, c - 1))
            T = np.asarray(tl, np.int64).reshape(-1, 3)
            if rev and len(T):
                T = T[:, [0, 2, 1]]
        # 법선 보강: UV 법선이 없거나 특이점이면 인접 삼각형 법선 합
        fn = np.zeros((0, 3))
        if len(T):
            fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
            bad = np.linalg.norm(N, axis=1) < 1e-9
            if bad.any():
                acc = np.zeros((n_nodes, 3))
                for j in range(3):
                    np.add.at(acc, T[:, j], fn)
                N[bad] = -acc[bad] if rev else acc[bad]   # 아래에서 rev 면 다시 뒤집으므로 상쇄
        if rev:
            N = -N
        ln = np.linalg.norm(N, axis=1, keepdims=True)
        N = np.where(ln > 1e-12, N / np.maximum(ln, 1e-12), 0.0)
        # 검증: 정점 법선이 삼각형 법선과 어긋나면(파라미터화 이상 등) 삼각형 기반 법선으로 대체
        if len(T):
            acc = np.zeros((n_nodes, 3))
            for j in range(3):
                np.add.at(acc, T[:, j], fn)
            la = np.linalg.norm(acc, axis=1, keepdims=True)
            accn = np.where(la > 1e-12, acc / np.maximum(la, 1e-12), 0.0)
            if ((N * accn).sum(1) < 0.3).mean() > 0.3:
                N = accn
                nfix += 1

        # 해석 곡면 파라미터
        try:
            if ty == 'plane':
                ax = sa.Plane().Axis().Direction()
                v = np.array([ax.X(), ax.Y(), ax.Z()])
                d['normal'] = (-v if rev else v).tolist()
            elif ty == 'cylinder':
                cy = sa.Cylinder()
                d['radius'] = cy.Radius()
                a_ = cy.Axis().Direction(); o_ = cy.Axis().Location()
                d['axis'] = [a_.X(), a_.Y(), a_.Z()]
                d['axis_pt'] = [o_.X(), o_.Y(), o_.Z()]
            elif ty == 'cone':
                co = sa.Cone()
                d['half_angle'] = co.SemiAngle(); d['radius'] = co.RefRadius()
                a_ = co.Axis().Direction(); d['axis'] = [a_.X(), a_.Y(), a_.Z()]
                o_ = co.Apex(); d['apex'] = [o_.X(), o_.Y(), o_.Z()]
            elif ty == 'sphere':
                sp = sa.Sphere()
                d['radius'] = sp.Radius()
                o_ = sp.Location(); d['sphere_center'] = [o_.X(), o_.Y(), o_.Z()]
            elif ty == 'torus':
                to = sa.Torus()
                d['major_radius'] = to.MajorRadius(); d['minor_radius'] = to.MinorRadius()
                a_ = to.Axis().Direction(); d['axis'] = [a_.X(), a_.Y(), a_.Z()]
                o_ = to.Location(); d['torus_center'] = [o_.X(), o_.Y(), o_.Z()]
        except Exception as e:
            log('  param fail', fid, ty, e)
        d['center'] = P.mean(0).tolist() if len(P) else [0.0, 0.0, 0.0]

        # 면적은 메시 기준 (GProp 은 파라미터화가 깨진 B-spline 에서 터무니없는 값을 내므로 fallback 으로만)
        mesh_area = float(0.5 * np.linalg.norm(fn, axis=1).sum()) if len(T) else 0.0
        area = mesh_area if mesh_area > 0 else abs(area)
        d['area_mesh'] = mesh_area
        VPs.append(P.astype(np.float32)); VNs.append(N.astype(np.float32))
        VFs.append(np.full(n_nodes, fid, np.int32))
        TRIs.append((T + nv).astype(np.int32))
        areas.append(float(area)); meta[str(fid)] = d
        nv += n_nodes; fid += 1
        if fid % 400 == 0:
            log('  faces', fid, 'verts', nv, round(time.time() - t0, 1), 's')

VP = np.concatenate(VPs); VN = np.concatenate(VNs); VF = np.concatenate(VFs)
TRI = np.concatenate(TRIs) if TRIs else np.zeros((0, 3), np.int32)
FA = np.asarray(areas, np.float32)
log('faces', fid, 'verts', len(VP), 'tris', len(TRI), 'area %.1f mm2' % FA.sum(), 'no-mesh', nfail, 'normal-fix', nfix)
np.savez_compressed(os.path.join(W, 'brep_mesh_%s.npz' % TAG),
                    VP=VP, VN=VN, VF=VF, TRI=TRI, face_area=FA)
json.dump(meta, open(os.path.join(W, 'brep_meta_%s.json' % TAG), 'w', encoding='utf-8'),
          ensure_ascii=False)
log('wrote brep_mesh_%s.npz / brep_meta_%s.json' % (TAG, TAG), round(time.time() - t0, 1), 's')
