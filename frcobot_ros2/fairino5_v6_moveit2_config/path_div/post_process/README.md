# post_process — 1103 경로 label 별 오프셋 (2026-11-03)

보정 대시보드(aiglass_ws)에서 1103 경로를 시험하면서 label 마다 오프셋을 맞추는 곳. **`pathN.yaml` 만 고치고 `apply.py` 를 돌린다.**

```bash
cd ~/aiglass_ws/src/frcobot_ros2/fairino5_v6_moveit2_config/path_div
python3 -s post_process/apply.py 4          # path4 만 (여러 개: 1 4 5, 전부: all)
python3 -s post_process/apply.py 4 --fig    # base 와 비교 그림 post_process/out/path4.png 도
```

- 입력: `base/pathN.csv` = 11-03 기준 경로 (AIglass `path_generator/work/field_1103.yaml` 로 대시보드 출력에서 만든 것, 그때 ~/unicon `bonding_path1030` 과 숫자 같음). 고치지 않는다.
- ~/unicon(bond_runner)에는 반영하지 않는다 — 여기서 맞춘 값을 로봇 작업 공간에도 쓰려면 따로 옮긴다.
- 규칙: `pathN.yaml` 의 label 별 `side`(위에서 볼 때 진행 방향 왼쪽 +), `dx` `dy`(로봇 좌표), `dz`(높이만), `zones`(label 일부 s 구간만, 앞뒤 `ramp` mm 서서히). 단위 mm.
  label 마다 side + 가 그림(가로 −로봇 y, 세로 로봇 x)에서 어느 쪽인지 주석에 적혀 있다. 매번 base 에 처음부터 적용하므로 몇 번 돌려도 결과가 같고, 0 으로 되돌리면 base 그대로.
- 출력: `../bonding_path1103/pathN.csv` — 보정 대시보드의 경로이자 로봇 승인 기준(aiglass_ws `preview_execute.launch.py part:=N`). 머리글 끝 줄에 적용한 오프셋이 적힌다. `../bonding_path1103/label_yaml/` 사본도 같이 맞춘다.
- 경로 길이가 바뀐 label 은 `../partN_path/yaml_file/label_K.yaml` 의 `speed_zones`·`tcp_z_zones` s 를 같은 자리로 다시 맞춘다 (속도·TCP 값은 그대로 — 그 값은 YAML 에서 직접 고친다).
- 대시보드는 새로고침하면 바뀐 경로가 보인다. 그 전에 대시보드에서 그 경로로 보정해 둔 결과는 원본이 바뀌어 승인이 거절된다 — 다시 보정한다.
- 로봇 경로 실행(미리보기·실행)이 돌고 있으면 아무것도 쓰지 않고 멈춘다. 바꾼 뒤 다음 실행이 경로를 다시 계획한다.
- side·dx·dy 로 옮길 때 z 는 표면 기울기를 따라 맞춘다. 벽처럼 거의 선 면(법선 z < 0.5, path1 label 5·7 등)은 z 를 그대로 둔다.
- 2026-11-05 규칙 둘 더 (apply.py 머리말): `normal_max_tilt: 85` — label 법선을 수직에서 85° 안으로 (path1 label 5·7 벽: 법선 95° 라 로봇 로더가 뒤집어 검증 «TCP 축–법선 편차 > 95°»·C11 «반구» 실패),
  `tcp_bake: {tcp_z_mm, tcp_z_zones, ref_mm: 6.5}` — label TCP·구간 TCP 를 실행기와 같은 식으로 노즐 축 방향 위치로 (path4: 예전 «내 설정» TCP 를 경로에 — 대시보드 기본 TCP 6.5 로 같은 자리).
  path4 는 `part4_path/yaml_file_user` = `yaml_file` (TCP 6.5·구간 없음) — 예전 TCP 를 YAML 에 다시 넣으면 두 번 내려간다. TCP 를 바꾸려면 path4.yaml 의 tcp_bake 를 고치고 apply.py 4.
