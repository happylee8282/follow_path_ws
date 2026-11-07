# 실험 지표 표 (experiments_s1101_170235)

생성: 2026-11-02 17:08:36 · 실험 4개 (record.json + residuals.npz 가 있는 완료 실험, 실패 실험 포함) · 순서: index.jsonl 최초 등록 순

범례

- RMSE = 대응점(p2s ≤ 0.3 mm) point-to-plane RMSE (mm)
- 대응점비율 = 대응점 수 / 고정 평가 집합 크기
- 최대오차 = 고정 평가 집합 전체의 point-to-surface 최대값 (mm, 대응점 없음 포함)
- 목표: RMSE ≤ 0.1 mm · 대응점비율 ≥ 0.9 (product·rim 각각 all·val, 필터 적용·미적용(unfiltered) 모두) + 수렴 + 형상 일관성 → 합격
- dev_목적함수 = dev 분할 product 점의 mean(min(p2pl², 0.3²)) (mm², p2s > 0.3 인 점은 0.3²)
- ★ = 수렴·형상 일관성을 만족한 실험 중 dev_목적함수 최소 (강체: R*·P*, 비강체: N*·D*·C*; REPRO_*·N_test* 제외)
- 수렴/형상일관성/합격: O = 예, X = 아니오

선정: ★ 강체 = R15aF_lift_CR_h15_lb1_b3

| exp_id | 알고리즘 | 수렴 | 형상일관성 | 합격 | product_all RMSE(mm) | product_all 대응점비율 | product_all 최대오차(mm) | product_all 대응점수 | product_val RMSE(mm) | product_val 대응점비율 | product_val 최대오차(mm) | product_val 대응점수 | rim_all RMSE(mm) | rim_all 대응점비율 | rim_all 최대오차(mm) | rim_all 대응점수 | rim_val RMSE(mm) | rim_val 대응점비율 | rim_val 최대오차(mm) | rim_val 대응점수 | product_all_unfiltered RMSE(mm) | product_all_unfiltered 대응점비율 | rim_all_unfiltered RMSE(mm) | rim_all_unfiltered 대응점비율 | dev_목적함수 | topview 이미지 |
|:---|:---|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| R15aF_lift_CR_h15_lb1_b2 | [R15-Optimized] [r15a fast (gjig,qpcg,lpcg)] TEMPLE_L rigid + lift bending + jig non-penetration | O | O | X | 0.1257 | 0.838 | 3.0602 | 107559 | 0.1293 | 0.826 | 3.0602 | 52593 | 0.1458 | 0.761 | 2.9212 | 39021 | 0.1463 | 0.740 | 2.4958 | 18497 | 0.1274 | 0.807 | 0.1468 | 0.736 | 0.026296 | [R15aF_lift_CR_h15_lb1_b2/topview_heatmap.png](R15aF_lift_CR_h15_lb1_b2/topview_heatmap.png) |
| ★ R15aF_lift_CR_h15_lb1_b3 | [R15-Optimized] [r15a fast (gjig,qpcg,lpcg)] TEMPLE_R rigid + lift bending + jig non-penetration | O | O | X | 0.1251 | 0.849 | 2.9780 | 108969 | 0.1290 | 0.843 | 2.9780 | 53676 | 0.1459 | 0.783 | 2.6949 | 40144 | 0.1459 | 0.778 | 2.5506 | 19445 | 0.1270 | 0.818 | 0.1471 | 0.755 | 0.025712 | [R15aF_lift_CR_h15_lb1_b3/topview_heatmap.png](R15aF_lift_CR_h15_lb1_b3/topview_heatmap.png) |
| R15aF_lift_CR_h15_lb1 | [R15-Optimized] [r15a fast (gjig,qpcg,lpcg)] COVER_REAR rigid + lift bending + jig non-penetration | O | O | X | 0.1248 | 0.831 | 3.1680 | 106748 | 0.1293 | 0.816 | 3.1680 | 51938 | 0.1440 | 0.750 | 2.9212 | 38488 | 0.1475 | 0.726 | 2.5506 | 18136 | 0.1267 | 0.800 | 0.1452 | 0.724 | 0.026130 | [R15aF_lift_CR_h15_lb1/topview_heatmap.png](R15aF_lift_CR_h15_lb1/topview_heatmap.png) |
| R12_piecewise_tukey_multistart | Piecewise rigid multi-start (per body) p2pl kernel=tukey | O | O | X | 0.1268 | 0.834 | 3.0602 | 107078 | 0.1297 | 0.824 | 3.0602 | 52418 | 0.1471 | 0.753 | 2.9212 | 38625 | 0.1467 | 0.736 | 2.5506 | 18382 | 0.1285 | 0.804 | 0.1481 | 0.729 | 0.027023 | - |
