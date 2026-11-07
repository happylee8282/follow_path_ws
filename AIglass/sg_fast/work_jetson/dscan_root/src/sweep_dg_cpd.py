"""F008/F007: Deformation Graph 및 CPD 스윕. 모든 적합은 dev 분할만 사용.

가설:
 D: 국소 강체성(λ_rigid)을 강하게 두고 회전 평활(λ_rot)을 낮출수록 휨 자유도↑ → dev↓, val 은 2~3mm 이하 성분 때문에 정체.
 C: CPD 는 GMM 확률 대응으로 경계/부분관측에 강건할 수 있으나 point-to-point 성격상 p2pl 잔차 개선은 제한적일 것.
"""
import sys

from cpd_experiments import run as run_cpd
from nonrigid_experiments import run

SCHED = [(0.75, 15), (0.5, 45)]
DG = [
    ("D02_dgraph_s10_rig1e3_rot1_mu0.05", 10, 1e3, 1, "D: 10mm 노드 → 저주파 휨/배치만"),
    ("D03_dgraph_s3_rig1e3_rot1_mu0.05", 3, 1e3, 1, "D: 3mm 노드 → 국소 형상까지 (과적합 경계 확인)"),
    ("D04_dgraph_s5_rig1e3_rot0.1_mu0.05", 5, 1e3, 0.1, "D: 회전 평활 약화 → 휨 자유도 증가"),
    ("D05_dgraph_s5_rig1e3_rot10_mu0.05", 5, 1e3, 10, "D: 회전 평활 강화 → 거의 강체"),
    ("D06_dgraph_s5_rig1e1_rot1_mu0.05", 5, 1e1, 1, "D: 국소 강체성 약화 → 면내 늘어남 허용 시 변형률 제약 위반 여부"),
]
CPD = [
    ("C01_cpd_b20_a2", 20, 2.0, "C: 넓은 커널(20mm) 저주파 변형"),
    ("C02_cpd_b10_a2", 10, 2.0, "C: 10mm 커널"),
    ("C03_cpd_b5_a2", 5, 2.0, "C: 5mm 커널 (국소)"),
    ("C04_cpd_b10_a0.5", 10, 0.5, "C: 약한 평활(α=0.5)"),
]
if __name__ == "__main__":
    sel = set(sys.argv[1:])
    for eid, s, lr, lw, hyp in DG:
        if not sel or eid[:3] in sel:
            run(eid, s, lr, lam_m=lw, model="dg", mu_p2p=0.05, sched=SCHED, hypothesis=hyp)
    for eid, beta, alpha, hyp in CPD:
        if not sel or eid[:3] in sel:
            run_cpd(eid, beta, alpha)
