# 정합 보정 본딩 경로 — s1101_170235 / R15aF_lift_CR_h15_lb1

- 생성 2026-11-02 17:08 · 촬영 `data/PCD/zivid_20261101_170235.pcd` (sha256 01fcabca7914) · PCD 필터 없음
- 원본 경로 세트 `/media/jet/새 볼륨/smartglass/data/bonding_path/aiglass_ws_bonding_path1030` · CAD `data/CAD/BONDING_FIXING_JIG_1028_1.step` · 수용 실물 자석 MAGNET_3X5:15, MAGNET_3X5:2, MAGNET_3X5:5, MAGNET_3X5:6, MAGNET_3X5:8
- 행·seq·label·type·speed_mm_s·dispense 는 원본 그대로, x·y·z·n·s_mm 만 바뀜. label YAML 은 원본 part 폴더 그대로 사용.

| 파일 | body | label | 이동 중앙 / 최대 (mm) | 평균 이동 (로봇 x,y,z) | 회전 (°) | 들뜸 (mm) | 니들–지그 최소 여유 명목 → 보정 (mm) | 간섭 점 (보정) | 검사 |
|---|---|---|---|---|---|---|---|---|---|
| path1.csv | COVER_REAR | 1,2,4,5,6,7,8,10,11,12,13,14 | 0.561 / 1.860 | (-0.008, -0.020, +0.595) | 0.255 | -0.94 ~ +1.09 | 0.058 → 0.094 | 0 | 통과 |

## 검사

- `path1.csv`: only_xyz_n_s_changed=True, on_registered_surface_max_mm=3.8071819132084463e-05, on_registered_surface=True, normal_tilt_max_deg_nominal=94.98703056203347, normal_tilt_max_deg_corrected=94.7841167027842, robot_loader_ok=True, robot_loader_same_labels_meta=True

## 주의

- 실행 직전 같은 배치에서 찍은 촬영으로 만든 경로만 실기에 쓴다. preview(`part:=N csv_file:=… label_path_dir:=…`) → execute check_only → 디스펜서 끈 시운전 순서.
- label YAML 의 현장 조정 tcp_z_mm 는 명목 경로 기준으로 맞춘 값이다. 보정 경로의 z 이동과 겹치는지(이중 보정) 확인이 필요하다.
- 니들 여유는 니들 원통만 본다(허브·시린지 제외). 이동(retract → approach) 구간 간섭은 검사하지 않는다.