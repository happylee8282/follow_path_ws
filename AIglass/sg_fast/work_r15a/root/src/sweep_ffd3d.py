"""F008/F007 FFD3D 스윕 (가설: 스케일 h 감소 시 dev 는 계속 감소하나 val 은 2~3mm 이하 성분 때문에 정체/악화)."""
import sys
from nonrigid_experiments import run

CONFIGS = [
    # S1 스케일 스윕 (약한 정규화)
    ("N01_ffd3d_h20_b0.1_m10", 20, 0.1, 10, "S1: 큰 스케일(20mm) 휨만 허용 → 지그 고정 휨(저주파) 성분 효과"),
    ("N02_ffd3d_h10_b0.1_m10", 10, 0.1, 10, "S1: 10mm 스케일"),
    ("N03_ffd3d_h5_b0.1_m10", 5, 0.1, 10, "S1: 5mm 스케일 → 5~10mm 잔차 성분 흡수 기대"),
    ("N04_ffd3d_h3_b0.1_m10", 3, 0.1, 10, "S1: 3mm 스케일 → dev 과적합/val 정체 예상"),
    # S2 곡률 정규화 스윕 (h=5)
    ("N05_ffd3d_h5_b10_m10", 5, 10, 10, "S2: 강한 곡률 정규화"),
    ("N06_ffd3d_h5_b0.01_m10", 5, 0.01, 10, "S2: 약한 곡률 정규화"),
    # S3 변형률 정규화 스윕 (h=5)
    ("N07_ffd3d_h5_b0.1_m1000", 5, 0.1, 1000, "S3: 강한 변형률 페널티(거의 국소 강체)"),
    ("N08_ffd3d_h5_b0.1_m0.1", 5, 0.1, 0.1, "S3: 약한 변형률 페널티 → 변형률 제약 위반 여부"),
]
if __name__ == "__main__":
    sel = sys.argv[1:]
    for eid, h, lb, lm, hyp in CONFIGS:
        if sel and eid.split("_")[0] not in sel:
            continue
        run(eid, h, lb, lam_m=lm, model="3d", hypothesis=hyp)
