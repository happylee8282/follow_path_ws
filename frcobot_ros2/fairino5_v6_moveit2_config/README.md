# FR5 디스펜서 경로 운용 매뉴얼

이 패키지는 FR5 + 디스펜서 TCP(`fr5_tool_tcp`)를 기준으로 AIglass CSV 경로를 검증하고 실행한다. 모든 launch와 실행 노드는 ROS 2 Domain ID `119`를 사용한다.

## 구성과 실행 흐름

```mermaid
flowchart LR
  A[demo_gripper<br/>read_only 또는 real] --> B[MoveIt / RViz]
  T[tf_connect] --> B
  O[case_obstacle] --> B
  C[part1_path.csv<br/>label_1~20] --> P[preview_path]
  Y[yaml_file/label_N.yaml] --> P
  B --> P
  P -->|id:=all| L[fin_json/latest.json]
  P -->|id_real:=N-M| R[fin_json/run/result.json]
  L --> E[execute_path]
  R --> E
  E --> X[check_only 결과 또는 실제 실행 결과]
```

`preview_path`는 절대로 로봇 동작 명령을 보내지 않는다. `execute_path`만 실제 접근 및 저장된 관절 궤적을 전송한다.

## 1. 공통 준비

아래 명령은 새 터미널마다 실행한다.

```bash
cd /home/jet/unicon
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=119
```

소스 변경 뒤에만 다시 빌드한다.

```bash
cd /home/jet/unicon
source /opt/ros/humble/setup.bash
colcon build --packages-select fairino_hardware_v3_9_7 fairino5_v6_moveit2_config --symlink-install
source install/setup.bash
```

## 2. 로봇과 RViz 시작

### 읽기 전용 / 시뮬레이션 확인

```bash
ros2 launch fairino5_v6_moveit2_config demo_gripper.launch.py mode:=read_only
```

`read_only`는 로봇이 UART로 연결되어 있으면 실제 `/joint_states`를 사용한다. 연결되지 않았으면 `initial_positions_dispenser.yaml`의 초기 관절값으로 시작한다. 이 모드에서는 실행 컨트롤러가 비활성화되므로 실제 관절 명령은 전송되지 않는다.

### 실제 로봇 실행 모드

```bash
ros2 launch fairino5_v6_moveit2_config demo_gripper.launch.py \
  mode:=real controller_ip:=192.168.58.2
```

`mode:=real`은 `fairino5_controller`를 활성화한다. 같은 Domain에 `read_only`와 `real`을 동시에 띄우지 말고, 읽기 전용 launch를 종료한 뒤 실제 모드를 시작한다. 기본 `base_yaw_deg:=0`은 `base_link +X=로봇 뒤`, `+Y=로봇 우측`인 native FR5 축을 사용한다. 이 축을 바꾸지 말고 실행한다.

### E-stop 후 복구 (`mode:=real`)

`demo_gripper.launch.py mode:=real`은 처음 한 번 실행한다. E-stop 또는 관절 피드백/ServoJ 오류로 `ros2_control_node`가 종료되면 `move_group`의 이전 실행도 취소하고 자동 재시작하지 않는다. `/fr5/estop_released`와 `/fr5/robot_enabled` (`std_msgs/Bool`)는 제어 중에는 하드웨어 인터페이스가, 제어가 멈춘 뒤에는 복구용 `ros2_cmd_server`가 발행한다. 두 SDK 세션을 동시에 열지 않는다. 복구 서버는 100 ms 주기로 상태를 읽고, 읽지 못하면 두 토픽 모두 `false`를 발행한다. `/fr5/recovery/ready`는 E-stop 해제, 자동 모드, Enable, 오류 없음과 최근 피드백을 모두 확인한 경우에만 `true`다. 복구 서버가 `/fr5/safety_stop_clear` (`std_msgs/Bool`)를 발행하면 SI0/SI1 안전정지 입력이 해제된 것도 확인한다.
`/fr5/recovery/ready`는 제어가 멈춘 동안 복구 서버가 확인한 재시작 준비 상태다. 정상 제어 중에는 복구 서버가 닫히므로 이 토픽은 `false`일 수 있다.

제어 노드가 20초 안에 컨트롤러 활성화를 마치지 못하면 그 시도를 종료하고 복구 서버를 시작한다. 종료는 SIGINT로 먼저 요청해 드라이버가 서보 세션을 닫게 하고, 10초 안에 끝나지 않으면 강제 종료한다. 이때도 자동으로 새 MoveIt 세션을 반복 생성하지 않는다.
복구 서버가 연결되지 않거나 상태 피드백이 끊긴 경우에는 Enter 한 번으로 서버를 다시 열고, 상태가 돌아온 뒤 Enter를 다시 눌러 복구를 시도한다.

같은 launch 터미널에서 **Enter**를 누르면 `/fr5/recovery/request`에 `true`가 발행되어 한 번 복구를 시도한다. 터미널 입력을 받을 수 없다면 다른 터미널에서 `ros2 topic pub --once /fr5/recovery/request std_msgs/msg/Bool '{data: true}'`를 사용한다. E-stop이 해제된 뒤 필요한 경우에만 `ResetAllError()`, `Mode(0)`, `RobotEnable(1)`을 순서대로 호출하고 상태 피드백을 다시 확인한다. 한 번의 시도에서 각 명령은 최대 한 번만 보내며, 해결한 조건이 다시 나타나면 그 시도는 실패로 끝난다. 성공하면 복구 서버를 종료하고 SDK 연결이 닫힌 것을 확인한 다음 새 `ros2_control_node`, 컨트롤러, `move_group`, 케이스 장애물을 시작한다. 실패하면 자동으로 반복하지 않으므로 원인을 해결하고 Enter를 다시 누른다. **중단된 궤적은 재개하지 않는다.** 도포 실행은 실패로 끝나며 새 실행 요청을 해야 한다.

UI나 다른 프로그램에서는 `/fr5/recovery/trigger` (`std_srvs/srv/Trigger`)로 같은 복구 시도를 한 번 요청한다. 작업자가 E-stop 버튼을 풀고 상태를 확인한 뒤에만 호출한다. 응답은 시도를 시작했는지만 알려 준다. `success=false`이면 `message`에 거부 이유가 들어 있다. 거부되는 경우는 E-stop=1, 재부팅 알람, fault 6/2, 오래된 피드백, 이미 진행 중인 시도, 제어 실행 중이다. 최종 결과는 `/fr5/recovery/status`에서 확인한다.

```bash
ros2 service call /fr5/recovery/trigger std_srvs/srv/Trigger
```

`/fr5/recovery/status` (`std_msgs/String`, JSON, 10 Hz) 필드:

| 필드 | 의미 |
|---|---|
| `phase` | `idle`, `check`, `calling_reset`/`await_reset`, `calling_mode`/`await_mode`, `calling_enable`/`await_enable` |
| `busy` | 복구 시도 진행 중 |
| `ready` | `/fr5/recovery/ready`와 같은 조건 |
| `control_running` | `ros2_control_node`의 `fr5_hardware_status`가 Enable 상태를 발행하고 복구 서버가 닫혀 있음 |
| `feedback_fresh` | 복구 서버 상태와 Enable 상태를 2초 안에 모두 받음 |
| `estop`, `reboot_alarm`, `robot_mode`, `main_error_code`, `sub_error_code` | 복구 서버의 `/nonrt_state_data` 값. 2초 넘게 받지 못하면 `null` |
| `enabled` | `/fr5/robot_enabled` 값. 2초 넘게 받지 못하면 `null` |
| `last_result` | `none`, `accepted`, `rejected`, `failed`, `ready` |
| `message` | 마지막 결과의 이유 |

`last_result=ready`이면 launch가 복구 서버를 닫고 새 제어 세션을 시작한다. 이어서 `control_running=true`가 되고 컨트롤러가 active가 된 뒤 새 실행을 요청한다.

물리 E-stop을 풀어도 제어기에 안전정지 알람이 남을 수 있다. Enter는 활성 E-stop이나 재시작 알람을 강제로 해제하지 않는다. `ServoMoveStart failed: 99`는 안전정지이고, `14`는 SDK의 일반적인 명령 실행 실패다. 뒤따르는 로그의 `E-stop`, `reboot alarm`, `safety inputs`, `enabled`, `fault` 값으로 남은 상태를 확인한다. `reboot alarm`이 켜졌다면 제어기에서 요구하는 재시작 절차를 따른다. 제어 노드가 내려갈 때 `move_group`은 대기 중인 실행을 버리기 위해 강제 종료되므로 launch에 `exit code -9`가 표시될 수 있다.

각 재시도에서 `E-stop=0`, `enabled=1`, `fault=0/0`을 모두 확인한 후 `Controller ready`를 기록하고 새 서보 세션을 시작한다. 상태를 읽지 못하거나 어느 하나라도 충족하지 못하면 서보를 시작하지 않는다. 이때 중단된 MoveIt 궤적은 자동 재개하지 않으므로 준비 완료 뒤 새 실행을 요청해야 한다.

`E-stop=1`이면 제어기가 아직 비상정지 입력을 감지 중이다. 컨트롤박스에서 릴레이 소리가 나더라도 이 값이 0으로 바뀌기 전에는 서보를 시작하지 않는다. V3.9.7 매뉴얼에서 `fault=6/2`는 슬레이브 상태 불일치이며 리셋 불가 오류로 분류된다. `ResetAllError()`로 강제 해제하지 말고 WebApp 알람과 안전 입력 상태를 확인하고 제조사 복구 절차를 따른다. 하드웨어 활성화 실패 때 나타나는 `ros2_control_node exit code -6`은 ros2_control이 해당 활성화 오류로 종료된 결과이며, Enter를 누르기 전에는 재시도하지 않는다.

```bash
ros2 control list_hardware_components
ros2 control list_controllers
ros2 topic echo --once /joint_states
```

E-stop 복구 시나리오는 가짜 SDK 및 launch 구성으로만 테스트했다. 실기에서 E-stop과 알람 해제 뒤 컨트롤러가 다시 active가 되는지 확인해야 한다.

## 3. 카메라 TF 연결

별도 터미널에서 실행한다.

```bash
ros2 launch fairino5_v6_moveit2_config tf_connect.launch.py
```

이 노드는 `urdf/fr5_bonding_cell.urdf`에 정의된 고정 TF를 읽어서 다음을 `/tf_static`에 발행한다.

| 부모 | 자식 |
| --- | --- |
| `base_link` | `camera_mount_link` |
| `base_link` | `zivid_link` |
| `zivid_link` | `zivid_optical_frame` |

확인 명령:

```bash
ros2 run tf2_ros tf2_echo base_link zivid_link
```

카메라 보정값 또는 URDF가 바뀌면 TF를 재시작하고, 그 상태에서 경로 미리보기를 다시 만든다.

## 4. 케이스 및 카메라 기둥 장애물 추가

`demo_gripper`를 시작한 뒤 별도 터미널에서 실행한다.

```bash
ros2 launch fairino5_v6_moveit2_config case_obstacle.launch.py
```

이 명령은 MoveIt Planning Scene에 `fr5_case` 충돌 물체를 넣는다. 케이스 벽, 바닥, 천장과 카메라 상단 지지부가 포함된다. 현재 카메라 기둥 설정은 [config/case_obstacle.yaml](config/case_obstacle.yaml)에 있다.

| 항목 | 현재 값 | 의미 |
| --- | ---: | --- |
| `camera_column_center_xy_m` | `[-0.710, 0.0]` m | 기둥 중심의 `base_link` XY |
| `camera_column_size_xy_m` | `[0.10002, 0.10002]` m | 원래 60.02 mm 영역의 각 XY 방향에 20 mm 여유를 더한 100.02 mm 영역 |
| `camera_column_bottom_z_m` | `0.466021` m | 기둥 충돌체의 하단 Z |
| `roof_top_z_m` | `1.0` m | 기둥 충돌체의 상단 Z |

새 `move_group`를 시작한 뒤에는 장애물을 다시 추가한다. RViz에 파란 물체가 보여도 아래 명령의 `Planning Scene verified` 로그로 등록 상태를 확인한다.

장애물을 지우려면 다음을 사용한다.

```bash
ros2 launch fairino5_v6_moveit2_config case_obstacle.launch.py operation:=remove
```

장애물 YAML을 바꾸었거나 장애물을 다시 추가·제거했다면 이전 궤적은 실행하지 않는다. `preview_path`를 다시 성공시켜 새 실행 묶음을 만든다. `execute_path`는 미리보기 당시와 현재 Planning Scene의 장애물 형상이 다르면 실행을 중단한다.

## 5. CSV와 label별 YAML

기본 입력 CSV는 다음 파일이다.

```text
path_div/bonding_path1030/path1.csv
```

CSV는 `seq,label,type,x,y,z,nx,ny,nz,...` 열을 사용한다. 현재 설정은 `base_link_absolute`이므로 CSV의 XYZ를 mm 절대좌표로 읽는다. 현재 경로 CSV는 작업 지그/native FR5 `base_link` 방향과 일치하므로 `csv_to_base_yaw_deg: 0.0`이다. 이 값은 CSV 전체를 +Z 기준으로 회전하며, 양수는 반시계 방향이다. 위치·표면 법선·TCP roll 기준을 함께 변환한다. `type`은 각 label 안에서 다음 단계를 뜻한다.

| CSV type | 적용 속도 |
| --- | --- |
| `approach`, `start` | `approach_speed_m_s` |
| `path`, `end` | `work_speed_m_s` |
| `retract` | `retreat_speed_m_s` |

label별 설정 파일은 다음에 있다.

```text
path_div/part1_path/yaml_file/label_1.yaml
...
path_div/part1_path/yaml_file/label_20.yaml
```

예시는 다음과 같다.

```yaml
id: 1
work_speed_m_s: 0.0033
approach_speed_m_s: 0.005
retreat_speed_m_s: 0.0010
target_max_tilt_deg: 1
max_tilt_deg: 2
max_surface_normal_deviation_deg: 80
```

| 설정 | 역할 |
| --- | --- |
| `target_max_tilt_deg` | 자세를 생성할 때 `fr5_tool_tcp +Z`를 `base_link -Z` 근처로 제한하는 목표 한계 |
| `max_tilt_deg` | MoveIt IK와 시간 재분배 뒤 실제 FK 궤적에 적용하는 절대 검사 한계 |
| `max_surface_normal_deviation_deg` | 생성된 TCP +Z와 가장 가까운 CSV 표면 법선 사이의 최대 허용 편차 |
| `tcp_z_zones` (선택) | `[{s_from_mm, s_to_mm, lift_mm}]` 도포 구간 일부에서 노즐을 label 높이보다 lift_mm만큼 더 듦(음수면 내림, ±3 mm). 구간 앞뒤 3 mm는 0으로 직선 복귀. 겹치면 안 됨 |
| `skip` (선택) | `true`면 N-M/all/`part:=N` 실행에서 이 label을 뺀다. 앞 label의 retract에서 다음 label의 approach로 바로 간다. 단일 label(`id:=N`) 미리보기는 그대로 된다 |
| `dispense_on_dwell_sec` (선택) | 이 label 시작점에서 토출 ON 확인 뒤 출발 전 정지 시간(초, 0~10). 본딩액이 먼저 표면에 붙게 한다. `null`이면 실행 설정 `dispense_on_dwell_sec`(`path_execution.yaml`, 런치 인자)을 쓴다 |

`target_max_tilt_deg`는 `max_tilt_deg`보다 작거나 같아야 한다. 예를 들어 실제 한계를 2°로 보장하려면 목표를 1°로 두고 최종 검사를 2°로 둔다.

### U자·ㄱ자 코너 가운데서 획 끊기 (`split_path_strokes.py`)

급한 코너(U자·ㄱ자)에서는 비드가 노즐을 뒤따라오며 코너 안쪽으로 당겨져 원하는 자리에 붙지 않는다. 코너 **가운데(꺾임 각의 절반이 지난 지점)** 에서
획을 끊으면 각 획이 «직선 + 반 코너» 로 끝나고 시작해 직선을 최대한 유지한다: 앞 획이 코너 가운데서 멈추고(end → 토출 OFF → 법선 방향 2 mm retract),
뒤 획이 그 자리 0.5 mm 앞에서 approach → start → 토출 ON → `dispense_on_dwell_sec` 만큼 멈춰 본딩액을 먼저 붙인 뒤 나머지 반 코너와 직선을 잇는다.
코너 범위는 label YAML `speed_zones` 와 같은 s(도포 시작점부터 mm)로 적는다.

2026-10-30 `bonding_path1030/path4.csv`·`path5.csv` 는 두 단계로 만들었다.

1. **좁은 랜드 가운데로** — AIglass `path_generator/work/recenter_on_land.py`: CAD 메시(지그 1015)를 경로 점마다 진행 방향에 수직으로 잘라
   랜드 양쪽 가장자리를 찾고, 폭 0.8 mm 이하 좁은 랜드에서는 가운데로 옆으로 옮긴다(넓은 랜드·코너는 제자리·이웃 값, 표면 높이 따라 다시 붙임).
   path5 는 path4 의 거울이라 오른쪽 템플 랜드 안쪽 가장자리에서 0.11 mm(U자 0.07 mm)밖에 안 떨어져 비드가 넘쳤다 → 바깥쪽으로 0.16~0.23 mm,
   path4 는 0.04~0.11 mm 옮겨 둘 다 양쪽 여유 약 0.31 mm (U자 최소 0.25 mm). 결과(끊기 전)는 `bonding_path1030/centered_unsplit/`.
2. **코너 가운데서 끊기** — 아래 `split_path_strokes.py` 를 1의 결과에 `--parent-csv` (옮기기 전 1029 경로)로 돌린다:
   path4 옛 label 2 → 2~4 (U자 s 145.1 · ㄱ자 s 291.1), path5 옛 label 1 → 1~3 (ㄱ자 s 11.1 · U자 s 157.2).

```bash
cd src/frcobot_ros2/fairino5_v6_moveit2_config/path_div
RC=~/unicon/src/AIglass/path_generator/work/recenter_on_land.py
python3 -s $RC bonding_path1029/path4.csv bonding_path1030/centered_unsplit/path4.csv --labels 2
python3 -s $RC bonding_path1029/path5.csv bonding_path1030/centered_unsplit/path5.csv --labels 1
python3 ../scripts/split_path_strokes.py bonding_path1030/centered_unsplit/path4.csv --parent-csv bonding_path1029/path4.csv \
    --label 2 --mid-of 140.1-149.4,286.5-292.8 --out bonding_path1030/path4.csv \
    --yaml-dir part4_path/yaml_file --parent-yaml-dir part4_path/yaml_file/before_split_bonding_path1029
python3 ../scripts/split_path_strokes.py bonding_path1030/centered_unsplit/path5.csv --parent-csv bonding_path1029/path5.csv \
    --label 1 --mid-of 0-13.7,150.8-160.1 --out bonding_path1030/path5.csv \
    --yaml-dir part5_path/yaml_file --parent-yaml-dir part5_path/yaml_file/before_split_bonding_path1029
```

- `--mid-of a-b,…`: 범위 안에서 XY 진행 방향이 전체 변화의 절반만큼 돈 지점에서 한 번 끊는다(1 mm 평활, 20° 미만이면 거절). `--cut-at s,…` 는 그 자리에서 그냥 끊고,
  `--zones a-b,…` 는 범위 자체를 별도 label 로 떼어 낸다(코너를 따로 한 획으로 — 2026-10-30 첫 시도, 사용자가 가운데 끊기로 바꿈).
- `--parent-csv`: 입력이 그 CSV 를 행 그대로 옮긴 사본일 때(예: `recenter_on_land.py` 결과), label YAML 의 s 와 `--zones`·`--mid-of`·`--cut-at` 의 s 를
  그 CSV 위에서 잰 값으로 보고 행 단위로 입력 위의 s 로 바꾼다 (옮기면 획 길이가 조금 바뀐다 — path4 +0.4 mm, path5 +0.8 mm).
- `--overlap-mm`(기본 0.5): 끊은 뒤 획은 끊은 자리보다 이만큼 앞에서 시작한다. `--lift-mm`(기본 CSV 머리글 `lift_mm`, 없으면 2): 새로 생긴 approach/retract 높이.
- `--yaml-dir`: 그 폴더의 `label_N.yaml` 을 새 번호로 다시 쓴다. 모든 조각은 옛 label 의 설정을 물려받고, 끊은 자리에서 다시 시작하는 획(과 `--zones` label)은
  `--hold-sec`(기본 0.5 s) 의 `dispense_on_dwell_sec` 를 받는다. `speed_zones`·`tcp_z_zones` 는 조각마다 s 를 다시 재서 나눠 갖고(코너 감속 2 mm/s 는 양쪽 반 코너에 남는다),
  효과 없는 것은 뺀다. `--fixed-speed-m-s 0.003` 을 주면 다시 쓰는 모든 label 이 3 mm/s 고정·`speed_zones` 없음이 된다. 2026-10-30 path4·5 는 한때 이것으로 3 mm/s 고정했다가 사용자 지시로 감속 구간을 되살렸다 — 지금은 이 옵션 없이 만든 것(직선 3 mm/s · 코너 앞뒤 2 mm/s, 코너 전체 label 은 2 mm/s). 원본 YAML 은 처음 돌릴 때 `<yaml-dir>/before_split_<CSV 폴더>/` 에 복사되며, 다시 돌릴 때는 `--parent-yaml-dir` 로 그 폴더를 준다
  (도구가 만든 파일은 부모로 쓰지 않는다). 새 번호 범위 밖에 남는 옛 `label_N.yaml` 은 알려 주기만 하므로 직접 지운다.
- 나머지 label 은 파일 순서대로 1..M 으로 번호가 바뀐다. 매핑은 CSV 둘째 주석 줄과 각 YAML 첫 줄에 적힌다. 바꾼 뒤에는 `preview_execute.launch.py part:=N` 이 새 미리보기를 만든다.

## 6. 시뮬레이션 미리보기

다음 모든 명령은 `demo_gripper.launch.py mode:=read_only`가 실행 중이고 장애물이 추가된 상태에서 실행한다.

### 단일 label 튜닝

```bash
ros2 launch fairino5_v6_moveit2_config preview_path.launch.py id:=2
```

단일 label이 성공하면 해당 label의 자세가 포함된 CSV가 다음에 갱신된다.

```text
path_div/part1_path/qun_path/path_2.csv
```

### 여러 label을 화면에서만 확인

```bash
ros2 launch fairino5_v6_moveit2_config preview_path.launch.py id:=2-4
```

범위 `N-M`은 확인 전용이다. `yaml_file`과 `qun_path`를 변경하지 않는다. label 하나가 끝나면 터미널에서 Enter를 눌러 다음 label을 재생한다.

### 전체 label 검증

```bash
ros2 launch fairino5_v6_moveit2_config preview_path.launch.py id:=all
```

모든 label의 재생과 검증이 성공하면 `qun_path/path_1.csv`부터 `path_20.csv`까지 갱신되고, 전체 실제 실행 묶음도 생성된다.

### RViz에서 경로와 진행 위치 보기

RViz의 **Displays**에서 다음 항목을 사용한다.

| Display | 용도 |
| --- | --- |
| `CSV Path Preview` | label별 서로 다른 색의 선, START/END, 노란 TCP 진행 공 표시 |
| `CSV Full Path` | 노란 공 속도에 맞춰 천천히 움직이는 단일 로봇 모델 표시 |
| `MotionPlanning` → `Planned Path` | 빠르게 반복되는 반투명 계획 로봇 표시 |

노란 공과 동기화된 로봇만 보고 싶으면 `MotionPlanning` Display의 체크를 끄고 `CSV Full Path`, `CSV Path Preview`만 켠다. 노란 TCP 진행 공의 지름은 7 mm이다.

## 7. 실행 묶음 생성과 선택

성공한 실행 묶음은 다음 폴더에 저장된다.

```text
path_div/fin_json/
├── latest.json
└── <실행시각_난수>/
    ├── result.json
    ├── execution_trajectory.json
    ├── effective_parameters.yaml
    ├── reference_joint_trajectory.json
    ├── reference_tcp.csv
    └── reference_path.csv
```

`execution_trajectory.json`에는 j1~j6의 위치, 속도, 가속도, 각 점의 `time_from_start`가 들어 있다. label YAML의 단계별 속도는 이 시간 궤적을 만들 때 이미 반영된다.

### 전체 실행용 묶음

```bash
ros2 launch fairino5_v6_moveit2_config preview_path.launch.py id:=all
```

전체 검증이 성공한 경우에만 `fin_json/latest.json`이 이번 전체 묶음의 `result.json`을 가리키도록 갱신된다.

### 일부 label 실행용 묶음

```bash
ros2 launch fairino5_v6_moveit2_config preview_path.launch.py id_real:=1
```

`id_real:=N` 또는 `id_real:=N-M`은 지정 label의 실행 묶음을 만들되 `fin_json/latest.json`을 바꾸지 않는다. 성공하면 재생을 기다리지 않고 완료 로그에 출력되는 `fin_json/<실행시각_난수>/result.json` 경로를 기록한다.

실행기에는 `execution_trajectory.json`을 직접 주지 않는다. 같은 묶음의 `result.json`을 주어야 CSV, label YAML, 장애물 형상, 해시, 관절 궤적이 함께 검증된다.

## 8. `check_only` 최종 검증

전체 최신 묶음을 검증만 하려면 다음을 실행한다.

```bash
ros2 launch fairino5_v6_moveit2_config execute_path.launch.py check_only:=true
```

부분 묶음을 검증하려면 해당 `result.json`을 명시한다.

```bash
ros2 launch fairino5_v6_moveit2_config execute_path.launch.py \
  check_only:=true \
  preview_result:=src/frcobot_ros2/fairino5_v6_moveit2_config/path_div/fin_json/<실행시각_난수>/result.json
```

`check_only`는 현재 실제 관절 상태, 관절 corridor, 동역학 제한, 충돌, TCP 시작·끝점, 자세 한계, 현재 장애물 형상, 시작점 접근 경로를 검사한다. 어떠한 로봇 관절 명령도 보내지 않는다.

검증 결과는 다음에 저장된다.

```text
path_div/fin_json/execution_runs/<실행시각_난수>/result.json
```

## 9. 실제 로봇 실행

실제 실행 전에는 로봇이 사람이 접근하지 않는 안전한 상태인지, 디스펜서와 지그의 실제 위치가 미리보기 모델 및 장애물 설정과 일치하는지 확인한다. `mode:=real`에서만 다음 명령을 사용한다.

전체 `latest.json` 실행:

```bash
ros2 launch fairino5_v6_moveit2_config execute_path.launch.py
```

부분 실행 묶음 실행:

```bash
ros2 launch fairino5_v6_moveit2_config execute_path.launch.py \
  preview_result:=src/frcobot_ros2/fairino5_v6_moveit2_config/path_div/fin_json/<실행시각_난수>/result.json
```

실행 순서는 다음과 같다.

1. 저장된 실행 묶음과 현재 로봇 모델·CSV·label YAML·장애물 형상을 다시 검증한다.
2. 현재 관절값에서 저장된 첫 경로점으로 충돌 검사된 접근 경로를 실행한다. 이 접근 속도/가속도 배율은 [config/path_execution.yaml](config/path_execution.yaml)의 `approach_scale`이다.
3. TCP 시작점 정밀 보정 및 허용오차 검사를 수행한다.
4. 기본값에서는 로봇이 시작점에서 멈추고 터미널에 Enter 요청을 표시한다.
5. Enter를 누르면 저장된 `execution_trajectory.json`을 전송한다.

실제 경로 전송 중에는 약 1초마다 아래 형식의 로그가 출력된다.

```text
EXEC label 3 (3/4) | phase=path | label 42.1% (12.2s remaining) |
total 55.4% (47.1s remaining) | target TCP 3.300 mm/s
```

`target TCP`는 현재 label과 phase에 해당하는 YAML 기반 목표 속도다. 실제 실행이 끝나면 결과와 추적 자료가 다음에 저장된다.

```text
path_div/fin_json/execution_runs/<실행시각_난수>/
├── result.json
├── tracking_samples.csv
└── tracking_metrics.json
```

`tracking_samples.csv`에는 TF 및 컨트롤러 TCP 샘플이, `tracking_metrics.json`에는 경로 추종·속도 통계가 기록된다.

## 10. 초기 관절 자세 저장 및 이동

초기 관절값을 기록만 하려면 로봇을 정지한 상태에서 실행한다.

```bash
ros2 run fairino5_v6_moveit2_config initial_pose_save
```

결과는 `captures/initial_pose.yaml`과 `captures/history/`에 저장된다. 현재 경로 미리보기와 `execute_path`는 이 초기 자세를 자동으로 왕복 경로에 넣지 않는다.

저장한 초기 자세로 실제 이동하려면 `mode:=real`에서만 다음 명령을 사용한다.

```bash
ros2 run fairino5_v6_moveit2_config initial_pose_move
```

읽기 전용에서는 계획만 확인할 수 있다.

```bash
ros2 run fairino5_v6_moveit2_config initial_pose_move --plan-only
```

## 11. 자주 보는 실패 원인

| 로그 또는 증상 | 확인할 항목 |
| --- | --- |
| `Execution disabled in read_only mode` | 실제 이동 명령은 `demo_gripper.launch.py mode:=real`에서만 가능하다. |
| `Case obstacle differs from the preview Planning Scene` | `case_obstacle.launch.py`를 다시 적용하고 같은 장면에서 `preview_path`를 다시 실행한다. |
| `TCP speed profile exceeds jN acceleration limit` | 해당 label의 속도, 특히 `approach_speed_m_s` 또는 `retreat_speed_m_s`를 낮춘 뒤 다시 미리본다. 로그의 `label`, `seq`, `type`이 원인을 가리킨다. |
| `planned trajectory tilt ... exceeds max_tilt_deg` | 해당 label YAML에서 `target_max_tilt_deg`와 `max_tilt_deg` 관계, 곡률과 자세 제한을 확인한다. 목표 한계는 실제 한계보다 작게 둔다. |
| `Only ...% of the path was planned` | 표시된 `csv_label`, `seq`, `type`의 IK, joint corridor, 충돌 장애물을 확인한다. |
| `No fresh six-joint feedback` | 컨트롤러 연결, `/joint_states`, ROS Domain ID 119가 같은지 확인한다. |

## 12. 운용 원칙

1. 장애물 또는 TF/URDF/CSV/label YAML을 바꾸면 그 상태에서 미리보기를 다시 성공시킨다.
2. 실제 실행 전에는 같은 `result.json`으로 `check_only:=true`를 먼저 통과시킨다.
3. 실제 실행은 `result.json`으로 선택한다. `execution_trajectory.json`만 단독으로 선택하지 않는다.
4. 전체 최신 결과만 실행할 때는 인자 없이 `execute_path.launch.py`를 실행하고, 부분 실행 결과는 항상 `preview_result:=.../result.json`으로 지정한다.

## 구현과 데이터 형식

1. [path_preview_data.py](scripts/path_preview_data.py)와 [label_path_config.py](scripts/label_path_config.py)가 경로 행과 label별 설정을 읽는다. 작업 좌표계 및 mm 값을 ROS Pose의 m 단위와 자세로 바꿀 때 [path_preview_orientation.py](scripts/path_preview_orientation.py)의 자세 구성을 사용한다.
2. [preview_path.py](scripts/preview_path.py)는 시작 포즈의 `/compute_ik`와 `/compute_cartesian_path`를 호출한다. [kinematics.yaml](config/kinematics.yaml)은 KDL IK 플러그인을 지정한다. 경로 충족 여부, 충돌 및 노즐 기울기를 검토하고 관절 궤적과 작업 구간 정보를 실행 묶음에 저장한다.
3. [execute_path.py](scripts/execute_path.py)는 실행 묶음과 현재 로봇 상태를 대조하고, 도포 구간을 나눠 `FollowJointTrajectory` action을 실행한다. 설정에 따라 토출 명령과 로봇 피드백을 기록한다. `check_only` 단계에서는 실행 전 검증 결과를 확인한다.
4. 반복 실험은 [repeat_path.py](scripts/repeat_path.py)와 [path_repeatability.py](scripts/path_repeatability.py)의 반복 및 궤적 분석 흐름을 참조한다.

입력은 경로 CSV, label YAML, 초기 관절·TCP/TF·장애물 설정이다. 출력은 RViz 미리보기, 관절 궤적 묶음, 검증 결과와 실기 실행 기록이다. 실기 명령 전에는 기존 문서의 `mode:=read_only` 및 `check_only:=true` 절차를 사용한다.
