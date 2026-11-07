# 실험 지표 표 (experiments_s1101_154957)

생성: 2026-11-02 17:12:17 · 실험 4개 (record.json + residuals.npz 가 있는 완료 실험, 실패 실험 포함) · 순서: index.jsonl 최초 등록 순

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
| R15aF_lift_CR_h15_lb1_b2 | [R15-Optimized] [r15a fast (gjig,qpcg,lpcg)] TEMPLE_L rigid + lift bending + jig non-penetration | O | O | X | 0.1274 | 0.848 | 3.0158 | 110894 | 0.1312 | 0.829 | 3.0158 | 53656 | 0.1433 | 0.801 | 2.1577 | 42567 | 0.1448 | 0.775 | 2.1577 | 20002 | 0.1288 | 0.821 | 0.1444 | 0.784 | 0.025230 | [R15aF_lift_CR_h15_lb1_b2/topview_heatmap.png](R15aF_lift_CR_h15_lb1_b2/topview_heatmap.png) |
| ★ R15aF_lift_CR_h15_lb1_b3 | [R15-Optimized] [r15a fast (gjig,qpcg,lpcg)] TEMPLE_R rigid + lift bending + jig non-penetration | O | O | X | 0.1253 | 0.862 | 3.0088 | 112746 | 0.1294 | 0.853 | 3.0088 | 55233 | 0.1420 | 0.828 | 2.2694 | 44031 | 0.1424 | 0.821 | 2.2694 | 21191 | 0.1267 | 0.834 | 0.1429 | 0.809 | 0.024368 | [R15aF_lift_CR_h15_lb1_b3/topview_heatmap.png](R15aF_lift_CR_h15_lb1_b3/topview_heatmap.png) |
| R15aF_lift_CR_h15_lb1 | [R15-Optimized] [r15a fast (gjig,qpcg,lpcg)] COVER_REAR rigid + lift bending + jig non-penetration | O | O | X | 0.1267 | 0.842 | 3.0158 | 110043 | 0.1318 | 0.821 | 3.0158 | 53168 | 0.1413 | 0.794 | 2.2694 | 42206 | 0.1450 | 0.768 | 2.2694 | 19812 | 0.1283 | 0.814 | 0.1428 | 0.776 | 0.025219 | [R15aF_lift_CR_h15_lb1/topview_heatmap.png](R15aF_lift_CR_h15_lb1/topview_heatmap.png) |
| R12_piecewise_tukey_multistart | Piecewise rigid multi-start (per body) p2pl kernel=tukey | O | O | X | 0.1283 | 0.842 | 3.0158 | 110134 | 0.1318 | 0.825 | 3.0158 | 53409 | 0.1442 | 0.794 | 2.2694 | 42213 | 0.1449 | 0.772 | 2.2694 | 19920 | 0.1296 | 0.815 | 0.1452 | 0.777 | 0.026038 | - |
