# bonding_path1103 — 11-02·03 현장에서 맞춘 본딩 경로 5개 (2026-11-03)

오차 보정(AIglass 보정 대시보드)에 쓰는 기준 경로. 로봇 작업 공간 `~/unicon` 의 `bonding_path1030` 을 11-02·03 에 손으로 고친 것과
숫자까지 같다(행 구성 같음, 숫자 열 차이 0). 손으로 고친 순서는 AIglass `path_generator/work/field_1103.yaml`(현장 조정 규칙)에 적혀 있고,
대시보드 출력(`bonding_path1029`)에서 이 폴더를 다시 만드는 명령은 아래와 같다.

```bash
cd ~/unicon/src/AIglass
python3 -s path_generator/work/field_adjust.py path_generator/work/field_1103.yaml /tmp/p1103 \
    --check frcobot_ros2/fairino5_v6_moveit2_config/path_div/bonding_path1103
```

| 경로 | label | 도포 길이 | 대시보드 출력(1029)에서 바뀐 것 |
|---|---|---|---|
| path1 | 1 2 4 5 6 7 8 10 11 12 13 14 | 486.5 mm | label 5·7·8 (양 끝 ㄷ자) x·y = 11-01 20:38 스캔 보정 후처리 모양, label 7 바깥 +0.5 · label 8 바깥 +0.1 mm 더 (둘 다 합 0.6); 노즐 높이 구간 자리(label 6 s 11–60·83–131, 10 s 25–56, 12 s 20–63, 14 s 34–67)를 −x 0.3 mm (앞뒤 3 mm 서서히, 11-03 오후) |
| path2 | 1 | 45.7 mm | 그대로 |
| path3 | 1 | 45.1 mm | 그대로 |
| path4 | 1~6 | 313.0 mm | 좁은 랜드 가운데로 · U자·ㄱ자 코너 가운데서 끊기(10-30), label 4 시작을 label 3 을 따라 1 mm 더 아래(−x)에서(겹침 약 1.5 mm), U자 쪽(x ≤ −617) 모양 그대로 −x 0.5 mm |
| path5 | 1~4 | 313.3 mm | 좁은 랜드 가운데로 · 코너 끊기(10-30), U자 쪽 +y 0.5 mm(11-02), U자 쪽 모양 그대로 −x 1.0 mm |

- 각 CSV 머리글 둘째 줄부터 단계마다 한 줄씩 무엇을 했는지 적혀 있다 (`field_adjust.py …`).
- `label_yaml/partN/` = 이 경로에 맞는 label YAML (11-03 `~/unicon` 의 `partN_path/yaml_file` 사본). `speed_zones` 의 s 는 이 경로 모양 기준이라
  (path4·5 의 2 mm/s 구간은 U자를 옮길 때 같은 자리에 오게 다시 맞춤) 옛 1030 YAML 과 섞어 쓰면 안 된다. path1 속도는 양쪽 ㄷ자(label 5·7·8) 2 mm/s, 나머지 3 mm/s 균일·감속 구간 없음 (11-03 오후 사용자 지시로 어제 설정에 되돌림; 11-02 안 B 2~5, 11-03 잠깐 2~4 mm/s 였음).
- path4·5 는 거울 짝인데 조정값이 서로 다르다 (실제 부품·지그에 맞춘 값).

## label 별 오프셋 (11-03 오후부터)

이 폴더의 pathN.csv 는 이제 aiglass_ws `path_div/post_process/apply.py` 가 쓴다 — `post_process/pathN.yaml` 의 label 별 오프셋을 `post_process/base/pathN.csv`(위 표의 11-03 경로)에 적용한 결과. 오프셋을 바꿀 때는 이 CSV 가 아니라 `post_process/pathN.yaml` 을 고치고 apply.py 를 돌린다 (post_process/README.md).
11-03 오후: path1 label 6 시작을 옆벽 끝까지 3.1 mm 늘림(field_1103.yaml extend_start_surface) — base 에 들어 있음.
