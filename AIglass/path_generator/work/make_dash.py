# -*- coding: utf-8 -*-
import numpy as np, json, gzip, base64, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcdseg import read_pcd, log

W       = os.path.dirname(os.path.abspath(__file__))
PCD     = sys.argv[1]
ASSIGN  = sys.argv[2]
OUTHTML = sys.argv[3]
TARGET  = int(os.environ.get('TARGET', 620000))
MINPTS  = int(os.environ.get('MINPTS', 45))
# 기본값은 본딩 지그 조립체(tag=jig). 다른 모델은 환경변수로 바꾼다.
TITLE   = os.environ.get('TITLE', 'BONDING FIXING JIG ASM — 면 선택 대시보드')
MESH    = os.environ.get('MESH', os.path.join(W,'brep_mesh_jig.npz'))      # stp_brep.py 산출물
METAF   = os.environ.get('META', os.path.join(W,'brep_meta_jig.json'))
SUMMARY = os.environ.get('SUMMARY', os.path.join(W,'faces_summary_jig.json'))
VIEW    = os.environ.get('VIEW', '0.9,1.6,1.3')      # 초기 카메라 방향 'x,y,z' (bbox 반경 배수)
UP      = os.environ.get('UP', '')        # 카메라 up 벡터 'x,y,z' (기본 0,1,0)
PRESETS = os.environ.get('PRESETS', '')   # 기본 «저장한 선택» JSON {이름: [면 번호]} (예: presets_jig1015.json) — 대시보드 목록에 (기본) 으로 나온다

t0=time.time()
a = np.load(ASSIGN)
labels = a['labels'].astype(np.int32); cnt = a['count']; dist = a['dist']
NF = len(cnt)
mesh = np.load(MESH)
VP, VN, VF, TRI, FA = mesh['VP'], mesh['VN'], mesh['VF'], mesh['TRI'], mesh['face_area']
meta = json.load(open(METAF, encoding='utf-8'))
arr, fields = read_pcd(PCD)
n = arr.shape[0]
log('points', n, 'faces', NF, 'mesh verts', len(VP))

# 양자화 범위는 메시만으로 정한다 — PCD 를 바꿔도 메시 좌표(→ 경로 계산)가 한 비트도 바뀌지 않게.
# PCD 점이 이 범위(+0.2% 여유, 지그 약 0.4mm) 밖이면 범위 끝으로 잘린다 (아래 로그에 개수가 나온다)
bmin = VP.min(0).astype(np.float64)
bmax = VP.max(0).astype(np.float64)
pad = (bmax - bmin) * 0.002 + 1e-3
bmin -= pad; bmax += pad
scale = (bmax - bmin) / 65535.0
def q(P):
    return np.clip(np.round((P - bmin) / scale), 0, 65535).astype(np.uint16)
def qn(N):
    return np.clip(np.round(N * 127.0), -127, 127).astype(np.int8)

# ---------- point subsample ----------
order = np.argsort(labels, kind='stable')
ls = labels[order]
bnd = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
be = np.r_[bnd[1:], len(ls)]
present = ls[bnd]
tot = cnt.sum()
sel_parts = []
for k, f in enumerate(present):
    ix = order[bnd[k]:be[k]]
    nf = len(ix)
    want = max(min(nf, MINPTS), int(round(TARGET * nf / tot)))
    want = min(want, nf)
    if want >= nf: sel_parts.append(ix)
    else:
        step = nf / want
        sel_parts.append(ix[np.floor(np.arange(want) * step).astype(np.int64)])
sel = np.concatenate(sel_parts)
sel.sort()
log('display points', len(sel), round(time.time()-t0,1))
blk = np.asarray(arr[sel])   # gather
_out = int(((blk[:, :3] < bmin) | (blk[:, :3] > bmax)).any(1).sum())
if _out: log('표시 점 중 메시 범위 밖이라 잘린 점', _out)
p_pos = q(blk[:, :3].astype(np.float64))
p_nrm = qn(blk[:, 3:6].astype(np.float64))
p_fid = labels[sel].astype(np.uint16)
del blk

mv_pos = q(VP.astype(np.float64)); mv_nrm = qn(VN.astype(np.float64))
mv_fid = VF.astype(np.uint16); m_idx = TRI.astype(np.uint32).ravel()

# ---------- face table ----------
sumx = np.zeros((NF,3)); 
np.add.at(sumx, labels, np.asarray(arr[:, :3], dtype=np.float64)) if False else None
# centroid per face from subsample (cheap + accurate enough)
cx = np.zeros((NF,3)); cn = np.zeros(NF)
pp = (p_pos.astype(np.float64) * scale) + bmin
np.add.at(cx, p_fid.astype(np.int64), pp)
np.add.at(cn, p_fid.astype(np.int64), 1.0)
cen = cx / np.maximum(cn,1)[:,None]

part_names = []   # 조립체 부품 이름 (등장 순서) — 단일 파트 모델이면 비어 있음
faces = []
for i in range(NF):
    m = meta[str(i)]
    if 'part' in m:
        if m['part'] not in part_names: part_names.append(m['part'])
    c = cen[i].tolist() if cn[i] > 0 else m.get('center', [0,0,0])
    d = dict(t=m['type'], a=round(float(FA[i]), 5), n=int(cnt[i]),
             c=[round(v,4) for v in c])
    if 'normal' in m: d['nr'] = [round(v,5) for v in m['normal']]
    if 'radius' in m: d['r'] = round(float(m['radius']), 5)
    if 'major_radius' in m: d['R'] = round(float(m['major_radius']), 5); d['r'] = round(float(m['minor_radius']),5)
    if 'axis' in m: d['ax'] = [round(v,5) for v in m['axis']]
    if 'half_angle' in m: d['ha'] = round(float(m['half_angle']), 6)
    if 'part' in m: d['p'] = part_names.index(m['part'])
    faces.append(d)

# ---------- blob ----------
parts = [('mv_pos', mv_pos, 'u16'), ('mv_nrm', mv_nrm, 'i8'), ('mv_fid', mv_fid, 'u16'),
         ('m_idx', m_idx, 'u32'), ('p_pos', p_pos, 'u16'), ('p_nrm', p_nrm, 'i8'),
         ('p_fid', p_fid, 'u16')]
buf = bytearray(); arrays = {}
for name, a_, dt in parts:
    b = a_.tobytes()
    align = {'u16':2,'i8':1,'u32':4}[dt]
    while len(buf) % align: buf.append(0)
    arrays[name] = dict(off=len(buf), len=int(a_.size), dtype=dt)
    buf += b
raw = bytes(buf)
gz = gzip.compress(raw, 9)
log('blob %.2f MB -> gz %.2f MB' % (len(raw)/1e6, len(gz)/1e6))
b64 = base64.b64encode(gz).decode('ascii')

ok = labels >= 0
stats = dict(npts_total=int(n), npts_shown=int(len(sel)), nfaces=int(NF),
             mesh_tris=int(len(TRI)),
             dist_mean=float(dist[ok].mean()), dist_p99=float(np.percentile(dist[ok],99)),
             dist_max=float(dist[ok].max()))
META = dict(source=os.path.basename(PCD), labels=os.path.basename(ASSIGN), faces=faces, parts=part_names, arrays=arrays,
            bbox=dict(min=bmin.tolist(), max=bmax.tolist()),
            quant=dict(scale=scale.tolist(), offset=bmin.tolist()), stats=stats)
if VIEW: META['view'] = [float(v) for v in VIEW.split(',')]
if UP:   META['up']   = [float(v) for v in UP.split(',')]
if PRESETS:
    META['presets'] = {k: [int(i) for i in v] for k, v in json.load(open(PRESETS, encoding='utf-8')).items()}
    log('presets', {k: len(v) for k, v in META['presets'].items()})

tpl = open(os.path.join(W,'template.html'), encoding='utf-8').read()
import hashlib
META['tpl'] = hashlib.md5(tpl.encode('utf-8')).hexdigest()[:8]   # 템플릿 판 — 내보낸 CSV 첫 줄 build= 에 남아 어느 판으로 만든 경로인지 안다
three = open(os.path.join(W,'three.min.js'), encoding='utf-8').read()
orbit = open(os.path.join(W,'OrbitControls.js'), encoding='utf-8').read()
html = (tpl.replace('__TITLE__', TITLE)
           .replace('__THREE__', three)
           .replace('__ORBIT__', orbit)
           .replace('__DATA__', b64)
           .replace('__META__', 'const META = ' + json.dumps(META, ensure_ascii=False, separators=(',',':')) + ';'))
open(OUTHTML, 'w', encoding='utf-8').write(html)
log('wrote', OUTHTML, '%.2f MB' % (os.path.getsize(OUTHTML)/1e6))
json.dump(dict(faces=faces, parts=part_names, stats=stats), open(SUMMARY,'w', encoding='utf-8'), ensure_ascii=False)
log('done', round(time.time()-t0,1))
