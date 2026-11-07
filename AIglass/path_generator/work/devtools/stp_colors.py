# -*- coding: utf-8 -*-
"""색이 칠해진 STP(고객의 본딩 면 표시)에서 «면에 직접 칠해진 색»을 뽑는다. 면 번호는 stp_brep.py 와 같은 순서
(부품 순회 → TopExp_Explorer)로 매기고, 대시보드 메타(brep_meta_*.json)와 같은 번호 체계인지 부품명·종류·면적으로 대조한다.

  python devtools/stp_colors.py ../../관련자료/1001/BONDING_area.STP brep_meta_jig.json red_faces_jig.json
    -> {"colored": {"<부품>|<r,g,b>": [면 번호, ...]}, "index_mismatch": <대조 불일치 수>}
       (불일치는 면적 수치 오차로 10개 안팎이 정상. 부품·종류가 어긋나면 번호 체계가 다른 것)

필요: pip install cadquery-ocp
"""
import os, sys, json
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString, TCollection_AsciiString
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorSurf, XCAFDoc_ColorGen
from OCP.TDF import TDF_Label
from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence
from OCP.TDataStd import TDataStd_Name
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
from OCP.GeomAbs import (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere,
                         GeomAbs_Torus, GeomAbs_BezierSurface, GeomAbs_BSplineSurface,
                         GeomAbs_SurfaceOfRevolution, GeomAbs_SurfaceOfExtrusion,
                         GeomAbs_OffsetSurface, GeomAbs_OtherSurface)

TYPE = {GeomAbs_Plane: 'plane', GeomAbs_Cylinder: 'cylinder', GeomAbs_Cone: 'cone',
        GeomAbs_Sphere: 'sphere', GeomAbs_Torus: 'torus', GeomAbs_BezierSurface: 'bezier',
        GeomAbs_BSplineSurface: 'bspline', GeomAbs_SurfaceOfRevolution: 'revolution',
        GeomAbs_SurfaceOfExtrusion: 'extrusion', GeomAbs_OffsetSurface: 'offset',
        GeomAbs_OtherSurface: 'other'}
SRC, METAF, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

app = XCAFApp_Application.GetApplication_s()
doc = TDocStd_Document(TCollection_ExtendedString('d'))
app.NewDocument(TCollection_ExtendedString('MDTV-XCAF'), doc)
rd = STEPCAFControl_Reader()
rd.SetNameMode(True); rd.SetColorMode(True); rd.SetLayerMode(False)
if rd.ReadFile(SRC) != 1:
    raise SystemExit('read failed: ' + SRC)
rd.Transfer(doc)
st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())


def lbl_name(lab):
    a = TDataStd_Name()
    if lab.FindAttribute(TDataStd_Name.GetID_s(), a):
        return TCollection_AsciiString(a.Get()).ToCString()
    return ''


def walk(lab, out):
    tgt = lab
    if st.IsReference_s(lab):
        ref = TDF_Label()
        if st.GetReferredShape_s(lab, ref):
            tgt = ref
    if st.IsAssembly_s(tgt):
        comps = TDF_LabelSequence()
        st.GetComponents_s(tgt, comps)
        for i in range(1, comps.Length() + 1):
            walk(comps.Value(i), out)
    else:
        name = lbl_name(lab) or lbl_name(tgt) or 'PART_%d' % (len(out) + 1)
        out.append((name, st.GetShape_s(lab), st.GetShape_s(tgt), lab, tgt))


def rgb(qc):
    v = qc.Values(Quantity_TOC_sRGB)          # 파일에 적힌 sRGB 값으로 되돌린다
    return [round(float(x), 3) for x in v]


def color_of(shape):
    qc = Quantity_Color()
    for ty in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
        if ct.GetColor(shape, ty, qc):
            return rgb(qc)
    return None


def label_color(lab):
    qc = Quantity_Color()
    for ty in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
        if ct.GetColor_s(lab, ty, qc):
            return rgb(qc)
    return None


free = TDF_LabelSequence()
st.GetFreeShapes(free)
parts = []
for i in range(1, free.Length() + 1):
    walk(free.Value(i), parts)
parts = [p for p in parts if not p[1].IsNull()]

meta = json.load(open(METAF, encoding='utf-8'))
faces, fid, mism = [], 0, 0
for pname, shp, proto, lab, tgt in parts:
    pc = label_color(tgt) or label_color(lab) or color_of(proto)
    ex, ep = TopExp_Explorer(shp, TopAbs_FACE), TopExp_Explorer(proto, TopAbs_FACE)
    n0 = fid
    while ex.More():
        f, fp = TopoDS.Face(ex.Current()), TopoDS.Face(ep.Current())
        ex.Next(); ep.Next()
        gp = GProp_GProps(); BRepGProp.SurfaceProperties_s(f, gp)
        ty = TYPE.get(BRepAdaptor_Surface(f, True).GetType(), 'other')
        c = color_of(fp)
        m = meta.get(str(fid))
        same = bool(m) and m['part'] == pname and m['type'] == ty and abs(m['area_raw'] - gp.Mass()) <= 1e-6 * max(1.0, abs(gp.Mass()))
        mism += (not same)
        faces.append(dict(id=fid, part=pname, type=ty, color=c, part_color=pc, area_raw=float(gp.Mass())))
        fid += 1
    print('[part] %-26s faces %4d..%4d  part color %s' % (pname, n0, fid - 1, pc), flush=True)

print('faces', fid, '| meta faces', len(meta), '| index mismatch vs dashboard meta:', mism)
from collections import Counter
cnt = Counter((f['part'], tuple(f['color']) if f['color'] else None) for f in faces)
for (p, c), n in sorted(cnt.items(), key=lambda kv: (kv[0][0], -kv[1])):
    print('  %-26s color %-22s %5d faces' % (p, c, n))
red = {}
for f in faces:
    if f['color']:                       # 면에 직접 칠해진 색만 (부품 기본색은 제외)
        red.setdefault('%s|%s' % (f['part'], ','.join('%g' % v for v in f['color'])), []).append(f['id'])
json.dump(dict(source=os.path.basename(SRC), index_mismatch=mism, colored=red), open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('wrote', OUT)
