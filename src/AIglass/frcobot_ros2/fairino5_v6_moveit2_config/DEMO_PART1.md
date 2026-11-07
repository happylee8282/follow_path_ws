# FR5 dispenser demo / part1 CSV

`demo_gripper.launch.py`의 기본 `read_only` 모드는 연결된 FR5가 있으면 실제 관절
피드백을 사용하고, 연결되지 않으면 `initial_positions_dispenser.yaml` 자세로 시작한다.
MoveIt 계획과 RViz 궤적은 두 경우 모두 확인할 수 있으며 로봇 운동 명령은 보내지 않는다.
관련 launch는 모두 ROS 도메인 119를 사용한다.

## 좌표계

- `base_yaw_deg` 기본값은 +90도이다. `world -> base_link`는 +90도,
  `base_link -> fr5_base_native`는 -90도이다. 기존 로봇 형상의 월드 위치와 관절값을
  유지하면서 Base 좌표축을 변경한다. 같은 물리적 점은 `(x,y,z) -> (y,-x,z)`가 된다.
- 기존 관절/메시 좌표는 `fr5_base_native`에 보존한다. MoveIt planning chain의 시작은
  `base_link`, 끝은 `fr5_tool_tcp`이다. TCP는 현재 모델의 `dispenser_tcp`와 일치한다.
- 케이스의 기존 월드 위치를 유지하기 위해 `case_obstacle.yaml`의 상대 yaw는
  기존 90도에서 0도로 환산했다. 새 Base에서 중심은 `[-0.3, 0, 0]`이다.
- CSV의 `x/y/z`는 **새 base_link 기준 mm 값**으로 해석한다. 첫 점을 저장된 TCP로
  이동시키지 않는다. 이전 Base로 생성한 CSV를 같은 물리적 위치에 유지하려면
  위치와 법선 모두 새 좌표계로 별도 환산해야 한다.
- `start_pose_file: ''`, `orientation_mode: surface_normal`,
  `start_orientation: surface_normal`, `roll_reference_mode: base_vector` 조합에서는
  별도 `capture_start`가 필요 없다. 저장 자세를 쓰는 옵션으로 바꾸면 캡처 파일이 필요하다.

## 실행 순서

기존 demo가 실행 중이면 종료한 뒤 다시 시작한다. 각 터미널에서 준비한다.

```bash
cd ~/fairino_ws
source install/setup.bash
```

터미널 1에서 계속 실행:

```bash
ros2 launch fairino5_v6_moveit2_config demo_gripper.launch.py
```

터미널 2에서 케이스 등록 완료 후 미리보기:

```bash
ros2 launch fairino5_v6_moveit2_config case_obstacle.launch.py
ros2 launch fairino5_v6_moveit2_config preview_path.launch.py
```

미리보기 결과가 **PLANNED**일 때만 다음으로 진행한다. RViz 표시를 유지하려면
미리보기는 켜 둔 채 터미널 3에서 검사한다.

```bash
ros2 launch fairino5_v6_moveit2_config execute_path.launch.py check_only:=true
```

실제 실행 전에는 read_only launch를 종료하고 `demo_gripper.launch.py mode:=real`로 다시
시작한 뒤 케이스를 다시 등록하고 `check_only:=true`를 한 번 더 실행한다.

```bash
ros2 launch fairino5_v6_moveit2_config demo_gripper.launch.py mode:=real
ros2 launch fairino5_v6_moveit2_config case_obstacle.launch.py
ros2 launch fairino5_v6_moveit2_config execute_path.launch.py check_only:=true
ros2 launch fairino5_v6_moveit2_config execute_path.launch.py
```

미리보기는 선택한 label 경로만 표시하며 `captures/initial_pose.yaml`을 사용하지 않는다.
실제 실행기는 현재 자세에서 경로 시작점으로 직접 충돌 회피 접근하고, 선택한 작업
경로가 끝난 위치에서 종료한다. 경로 시작점에 도착한 뒤에는 Enter를 기다린다.

## 설정과 결과

- 입력/속도/자세: `config/path_preview.yaml`
- 실행 Reference/대기 자세: `config/path_execution.yaml`
- 케이스 크기/위치: `config/case_obstacle.yaml`
- 미리보기 기록: `~/fairino_ws/captures/path_preview_part1/<실행 ID>/result.json`
- 성공한 Reference: `~/fairino_ws/captures/reference_part1/latest.json`
- 검사/실행 기록: `~/fairino_ws/captures/path_execution/<실행 ID>/result.json`

현재 파일은 1,688점, 20개 작업 구간이며 연결 이동을 포함한 TCP 경로 길이는
767.485 mm이다. 속도는 YAML의 `target_tcp_speed_mm_s: 3.3`으로 재배분한다.
CSV의 행별 `speed_mm_s`와 `dispense` 신호는 아직 실행하지 않는다.

## 2026-10-19 검증 결과

2026-10-19 당시 격리된 가상 환경에서 케이스 등록과 경로 검사를 수행했다.
현재 CSV/자세 설정의 전체 미리보기는 **INCOMPLETE (25.95%)**이다.
`label=2`, `seq=438` 후보 위치 `[-559.45727, 63.45536, 32.56494] mm`에서
IK는 존재하지만, `wrist2_link`와 `fr5_case` 바닥의 충돌이 검출됐다
(이 IK 후보에서 겹침 깊이 약 0.480 mm).
따라서 전체 실행 가능한 Reference는 생성되지 않았고, 경로 이동은 실행하지 않았다.
공구의 축 주변 회전/접근 자세 또는 실제 지그 배치에 맞는 경로 위치를 조정한 뒤
전체 경로에 대해 충돌 검사를 다시 통과해야 한다. 충돌 검사나 허용오차를 해제하지 않는다.

워크스페이스 `docs/validation/demo_part1_20261019/preview/`에 검증 결과를 저장했다.
이 미완료 결과를 `check_only:=true`로 검사했으며, 전체 PLANNED Reference가 필요하다는
오류로 거부됐다. `check/` 결과의 `goal_sent`와 `approach_goal_sent`는 모두 `false`이다.
미완료 경로의 `result.json`에는 `partial_path_diagnostic`으로 검사한 위치, CSV label,
충돌 링크 및 겹침 깊이가 기록된다. 해당 IK 후보는 진단용이며 실행에 사용하지 않는다.
