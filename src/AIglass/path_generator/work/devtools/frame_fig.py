# -*- coding: utf-8 -*-
"""CAD(Y-up) 좌표 확인 + 로봇 베이스(Z-up) 기준으로 지그를 x=300mm 에 둘 때 4가지 놓는 방향 그림.

  cd path_generator/work && python3 devtools/frame_fig.py      → devtools/out/ui_check/로봇좌표_지그배치.png
"""
import io, json, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family'] = 'Noto Sans CJK JP'
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # path_generator/work
OUT = os.path.join(W, 'devtools', 'out', 'ui_check', '로봇좌표_지그배치.png')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
d = np.load(W + '/brep_mesh_jig.npz'); VP, VF, TRI = d['VP'], d['VF'], d['TRI']
meta = json.load(io.open(W + '/brep_meta_jig.json', encoding='utf-8'))
red = json.load(io.open(W + '/red_faces_jig.json', encoding='utf-8'))['colored']
redset = set(i for k, v in red.items() if k.startswith('AG_') for i in v)
partOf = {int(k): v['part'] for k, v in meta.items()}
C = (VP[TRI[:, 0]] + VP[TRI[:, 1]] + VP[TRI[:, 2]]) / 3
fid = VF[TRI[:, 0]]
part = np.array([partOf[int(f)] for f in fid])
isred = np.isin(fid, list(redset))
rng = np.random.default_rng(0)
sub = rng.random(len(C)) < 0.35
COL = {'BONDING_FIXING_JIG_PLATE': '#b8c0cc', 'AG_COVER_REAR': '#4a7fd0', 'AG_TEMPLE_LOWER_LEFT': '#3aa36b', 'AG_TEMPLE_LOWER_RIGHT': '#d08a2a'}
T = np.array([300.0, 0.0, 0.0])
OPT = [('A  안경 앞(커버)이 로봇 쪽', np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])),
       ('B  안경 앞이 로봇 반대쪽', np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])),
       ('C  안경 앞이 로봇 왼쪽(+Y)', np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])),
       ('D  안경 앞이 로봇 오른쪽(−Y)', np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]]))]
fig = plt.figure(figsize=(19, 10.5))
# ---- 1) 지금 CAD/PCD 좌표 그대로 (Z 가 위인 뷰어에서 보면) ----
ax = fig.add_subplot(2, 3, 1, projection='3d')
for p, c in COL.items():
    m = sub & (part == p) & ~isred
    ax.scatter(C[m, 0], C[m, 1], C[m, 2], s=0.3, c=c, alpha=0.5, linewidths=0)
m = sub & isred; ax.scatter(C[m, 0], C[m, 1], C[m, 2], s=0.6, c='#e0283c', linewidths=0)
for v, lab, c in (((60, 0, 0), 'X', 'r'), ((0, 60, 0), 'Y (CAD 위)', 'g'), ((0, 0, 60), 'Z', 'b')):
    ax.quiver(0, 0, 0, *v, color=c, lw=2); ax.text(*(np.array(v) * 1.15), lab, color=c, fontsize=11)
sq = np.array([[-100, 0, -100], [100, 0, -100], [100, 0, 100], [-100, 0, 100], [-100, 0, -100]]); ax.plot(sq[:, 0], sq[:, 1], sq[:, 2], color='#777', lw=1.5)
ax.text(100, 0, 100, '플레이트 바닥 (Y=0)', color='#555', fontsize=9)
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z'); ax.view_init(elev=18, azim=-60)
ax.set_box_aspect((1, 1, 1)); ax.set_xlim(-110, 110); ax.set_ylim(-110, 110); ax.set_zlim(-110, 110)
ax.set_title('지금 PCD/CSV 좌표 그대로 (Z 를 위로 보는 뷰어)\n플레이트가 XZ 평면, 위쪽이 +Y → 세워져 보임', fontsize=12)
# ---- 2) 옆에서 본 단면: Y 가 높이 ----
ax = fig.add_subplot(2, 3, 4)
for p, c in COL.items():
    m = sub & (part == p); ax.scatter(C[m, 2], C[m, 1], s=0.3, c=c, linewidths=0)
m = isred; ax.scatter(C[m, 2], C[m, 1], s=0.5, c='#e0283c', linewidths=0)
ax.axhline(0, color='k', lw=0.8); ax.set_aspect('equal'); ax.set_xlabel('CAD Z (mm)'); ax.set_ylabel('CAD Y (mm) = 높이')
ax.set_title('CAD 옆모습 (X 방향에서 봄): 플레이트 바닥 Y=0, 부품은 +Y 쪽 위\n빨강 = 본딩 면', fontsize=12)
ax.set_ylim(-15, 60)
# ---- 3~6) 로봇 베이스 좌표 (Z 위) 위에서 본 모습 ----
slots = [2, 3, 5, 6]
for (name, R), sl in zip(OPT, slots):
    ax = fig.add_subplot(2, 3, sl)
    P = C @ R.T + T
    for p, c in COL.items():
        m = sub & (part == p) & ~isred; ax.scatter(P[m, 0], P[m, 1], s=0.3, c=c, linewidths=0)
    m = isred; ax.scatter(P[m, 0], P[m, 1], s=0.5, c='#e0283c', linewidths=0)
    sq = np.array([[-100, 0, -100], [100, 0, -100], [100, 0, 100], [-100, 0, 100], [-100, 0, -100]]) @ R.T + T
    ax.plot(sq[:, 0], sq[:, 1], color='#777', lw=1.2)
    ax.add_patch(plt.Circle((0, 0), 60, color='#555', alpha=0.25)); ax.text(0, -85, '로봇 베이스', ha='center', fontsize=10)
    ax.annotate('', xy=(120, 0), xytext=(0, 0), arrowprops=dict(color='r', width=2, headwidth=9)); ax.text(125, 6, '+X', color='r')
    ax.annotate('', xy=(0, 120), xytext=(0, 0), arrowprops=dict(color='g', width=2, headwidth=9)); ax.text(6, 125, '+Y', color='g')
    ax.plot([300], [0], 'k+', ms=14); ax.text(300, -122, 'CAD 원점 → (300, 0, 0)', ha='center', fontsize=9)
    for nm, q, c in (('커버(앞)', np.array([0, 25, -62]), '#4a7fd0'), ('L', np.array([-55, 28, 60]), '#3aa36b'), ('R', np.array([55, 28, 60]), '#d08a2a')):
        r = R @ q + T; ax.text(r[0], r[1], nm, color=c, fontsize=11, fontweight='bold', ha='center', va='center',
                               bbox=dict(fc='white', ec=c, alpha=0.85, pad=1.5))
    ax.set_aspect('equal'); ax.set_xlim(-90, 430); ax.set_ylim(-140, 140); ax.grid(alpha=0.3)
    ax.set_xlabel('로봇 X (mm)'); ax.set_ylabel('로봇 Y (mm)')
    rs = '  '.join('[%s]' % ','.join('%2d' % v for v in row) for row in R)
    ax.set_title('%s\nR = %s' % (name, rs), fontsize=12)
fig.suptitle('CAD 는 Y-up (Creo 기본) — 로봇(Z-up) 좌표로 바꾸면: 로봇 = R·CAD + (300, 0, h)   ·   위에서 본 모습, L/R = 좌/우 템플', fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT, dpi=90); print('ok', OUT)
