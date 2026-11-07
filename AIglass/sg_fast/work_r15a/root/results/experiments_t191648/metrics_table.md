# 실험 지표 표 (experiments_t191648)

생성: 2026-11-02 17:01:16 · 실험 11개 (record.json + residuals.npz 가 있는 완료 실험, 실패 실험 포함) · 순서: index.jsonl 최초 등록 순

범례

- RMSE = 대응점(p2s ≤ 0.3 mm) point-to-plane RMSE (mm)
- 대응점비율 = 대응점 수 / 고정 평가 집합 크기
- 최대오차 = 고정 평가 집합 전체의 point-to-surface 최대값 (mm, 대응점 없음 포함)
- 목표: RMSE ≤ 0.1 mm · 대응점비율 ≥ 0.9 (product·rim 각각 all·val, 필터 적용·미적용(unfiltered) 모두) + 수렴 + 형상 일관성 → 합격
- dev_목적함수 = dev 분할 product 점의 mean(min(p2pl², 0.3²)) (mm², p2s > 0.3 인 점은 0.3²)
- ★ = 수렴·형상 일관성을 만족한 실험 중 dev_목적함수 최소 (강체: R*·P*, 비강체: N*·D*·C*; REPRO_*·N_test* 제외)
- 수렴/형상일관성/합격: O = 예, X = 아니오

선정: ★ 강체 = R15ag1_lift_CR_h15_lb1_b2

| exp_id | 알고리즘 | 수렴 | 형상일관성 | 합격 | product_all RMSE(mm) | product_all 대응점비율 | product_all 최대오차(mm) | product_all 대응점수 | product_val RMSE(mm) | product_val 대응점비율 | product_val 최대오차(mm) | product_val 대응점수 | rim_all RMSE(mm) | rim_all 대응점비율 | rim_all 최대오차(mm) | rim_all 대응점수 | rim_val RMSE(mm) | rim_val 대응점비율 | rim_val 최대오차(mm) | rim_val 대응점수 | product_all_unfiltered RMSE(mm) | product_all_unfiltered 대응점비율 | rim_all_unfiltered RMSE(mm) | rim_all_unfiltered 대응점비율 | dev_목적함수 | topview 이미지 |
|:---|:---|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| R15ag1_lift_CR_h15_lb1 | [R15-Optimized] [r15a gjig,gdata,emb_sel] COVER_REAR rigid + lift bending + jig non-penetration | O | O | X | 0.1257 | 0.854 | 3.0822 | 112677 | 0.1297 | 0.844 | 3.0822 | 55016 | 0.1437 | 0.793 | 2.1450 | 42462 | 0.1474 | 0.772 | 2.0851 | 20000 | 0.1273 | 0.824 | 0.1449 | 0.772 | 0.025015 | [R15ag1_lift_CR_h15_lb1/topview_heatmap.png](R15ag1_lift_CR_h15_lb1/topview_heatmap.png) |
| R15ag1_lift_CR_h15_lb1_b3 | [R15-Optimized] [r15a gjig,gdata,emb_sel] TEMPLE_R rigid + lift bending + jig non-penetration | O | O | X | 0.1247 | 0.857 | 2.8535 | 113002 | 0.1278 | 0.854 | 2.8535 | 55643 | 0.1426 | 0.806 | 2.1450 | 43128 | 0.1427 | 0.806 | 2.0851 | 20881 | 0.1261 | 0.828 | 0.1434 | 0.787 | 0.025355 | [R15ag1_lift_CR_h15_lb1_b3/topview_heatmap.png](R15ag1_lift_CR_h15_lb1_b3/topview_heatmap.png) |
| ★ R15ag1_lift_CR_h15_lb1_b2 | [R15-Optimized] [r15a gjig,gdata,emb_sel] TEMPLE_L rigid + lift bending + jig non-penetration | O | O | X | 0.1241 | 0.857 | 3.0822 | 112997 | 0.1276 | 0.851 | 3.0822 | 55439 | 0.1429 | 0.804 | 2.5369 | 43037 | 0.1447 | 0.797 | 2.0605 | 20654 | 0.1255 | 0.828 | 0.1435 | 0.786 | 0.024919 | [R15ag1_lift_CR_h15_lb1_b2/topview_heatmap.png](R15ag1_lift_CR_h15_lb1_b2/topview_heatmap.png) |
| R15ag2_lift_CR_h15_lb1_b3 | [R15-Optimized] [r15a gjig,qpcg,lpcg] TEMPLE_R rigid + lift bending + jig non-penetration | O | O | X | 0.1248 | 0.858 | 2.7694 | 113140 | 0.1280 | 0.855 | 2.7694 | 55698 | 0.1427 | 0.808 | 2.1450 | 43265 | 0.1430 | 0.807 | 2.0851 | 20929 | 0.1261 | 0.829 | 0.1434 | 0.790 | 0.025232 | [R15ag2_lift_CR_h15_lb1_b3/topview_heatmap.png](R15ag2_lift_CR_h15_lb1_b3/topview_heatmap.png) |
| R15ag2_lift_CR_h15_lb1_b2 | [R15-Optimized] [r15a gjig,qpcg,lpcg] TEMPLE_L rigid + lift bending + jig non-penetration | O | O | X | 0.1235 | 0.855 | 3.0822 | 112708 | 0.1266 | 0.849 | 3.0822 | 55307 | 0.1428 | 0.798 | 2.4959 | 42721 | 0.1443 | 0.789 | 2.0787 | 20462 | 0.1250 | 0.825 | 0.1436 | 0.780 | 0.025035 | [R15ag2_lift_CR_h15_lb1_b2/topview_heatmap.png](R15ag2_lift_CR_h15_lb1_b2/topview_heatmap.png) |
| R15ag2_lift_CR_h15_lb1 | [R15-Optimized] [r15a gjig,qpcg,lpcg] COVER_REAR rigid + lift bending + jig non-penetration | O | O | X | 0.1255 | 0.856 | 3.0822 | 112867 | 0.1296 | 0.846 | 3.0822 | 55158 | 0.1433 | 0.796 | 2.1450 | 42612 | 0.1467 | 0.776 | 2.0851 | 20101 | 0.1272 | 0.825 | 0.1447 | 0.774 | 0.024925 | [R15ag2_lift_CR_h15_lb1/topview_heatmap.png](R15ag2_lift_CR_h15_lb1/topview_heatmap.png) |
| R15aapi_lift_CR_h15_lb1_b2 | [R15-Optimized] [r15a: SG SQP + gjig,qpcg,lpcg] TEMPLE_L rigid + lift bending + jig non-penetration | O | O | X | 0.1235 | 0.855 | 3.0822 | 112748 | 0.1266 | 0.849 | 3.0822 | 55326 | 0.1429 | 0.799 | 2.4999 | 42753 | 0.1442 | 0.790 | 2.0753 | 20475 | 0.1250 | 0.826 | 0.1436 | 0.781 | 0.025016 | [R15aapi_lift_CR_h15_lb1_b2/topview_heatmap.png](R15aapi_lift_CR_h15_lb1_b2/topview_heatmap.png) |
| R15aF_lift_CR_h15_lb1_b2 | [R15-Optimized] [r15a fast (gjig,qpcg,lpcg)] TEMPLE_L rigid + lift bending + jig non-penetration | O | O | X | 0.1235 | 0.855 | 3.0822 | 112708 | 0.1266 | 0.849 | 3.0822 | 55307 | 0.1428 | 0.798 | 2.4959 | 42721 | 0.1443 | 0.789 | 2.0787 | 20462 | 0.1250 | 0.825 | 0.1436 | 0.780 | 0.025035 | [R15aF_lift_CR_h15_lb1_b2/topview_heatmap.png](R15aF_lift_CR_h15_lb1_b2/topview_heatmap.png) |
| R15aF_lift_CR_h15_lb1_b3 | [R15-Optimized] [r15a fast (gjig,qpcg,lpcg)] TEMPLE_R rigid + lift bending + jig non-penetration | O | O | X | 0.1248 | 0.858 | 2.7694 | 113140 | 0.1280 | 0.855 | 2.7694 | 55698 | 0.1427 | 0.808 | 2.1450 | 43265 | 0.1430 | 0.807 | 2.0851 | 20929 | 0.1261 | 0.829 | 0.1434 | 0.790 | 0.025232 | [R15aF_lift_CR_h15_lb1_b3/topview_heatmap.png](R15aF_lift_CR_h15_lb1_b3/topview_heatmap.png) |
| R15aF_lift_CR_h15_lb1 | [R15-Optimized] [r15a fast (gjig,qpcg,lpcg)] COVER_REAR rigid + lift bending + jig non-penetration | O | O | X | 0.1255 | 0.856 | 3.0822 | 112867 | 0.1296 | 0.846 | 3.0822 | 55158 | 0.1433 | 0.796 | 2.1450 | 42612 | 0.1467 | 0.776 | 2.0851 | 20101 | 0.1272 | 0.825 | 0.1447 | 0.774 | 0.024925 | [R15aF_lift_CR_h15_lb1/topview_heatmap.png](R15aF_lift_CR_h15_lb1/topview_heatmap.png) |
| R12_piecewise_tukey_multistart | Piecewise rigid multi-start (per body) p2pl kernel=tukey | O | O | X | 0.1263 | 0.850 | 3.0822 | 112148 | 0.1287 | 0.847 | 3.0822 | 55220 | 0.1443 | 0.792 | 2.1450 | 42407 | 0.1448 | 0.789 | 2.0851 | 20447 | 0.1276 | 0.821 | 0.1451 | 0.774 | 0.026313 | [R12_piecewise_tukey_multistart/topview_heatmap.png](R12_piecewise_tukey_multistart/topview_heatmap.png) |
