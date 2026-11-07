"""F001 보조: CAD 상면(+Y→-Y 직교투영) 높이맵/가시 부품맵 생성 (초기 정합 NCC 입력). 출력: results/f001/cad_topview_0.25.npz"""
import numpy as np

from common import rdir
from scene import CadScene

if __name__ == "__main__":
    S = CadScene()
    xs, zs, H, Pm, N = S.topview((-90, 90), (-120, 120), res=0.25)
    np.savez_compressed(rdir("f001") / "cad_topview_0.25.npz", xs=xs, zs=zs, H=H, P=Pm)
    print(H.shape, np.nanmin(H), np.nanmax(H))
