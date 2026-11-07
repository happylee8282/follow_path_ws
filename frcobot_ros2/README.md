# FR5 V6 / V3.9.8 ROS 2 workspace packages

현재 남아 있는 패키지는 `fairino_description`,
`fairino_hardware_v3_9_7`, `fairino5_v6_moveit2_config`, `fairino_msgs`입니다.
기존 `ros2_cmd_server`를 복원했으며 서비스 제어에는 별도 토픽 브리지가 필요하지 않습니다.
Jetson ARM64용 SDK 2.3.8(제어박스 소프트웨어 v3.9.8용)을 하드웨어 패키지에 포함했습니다. 패키지 이름 `fairino_hardware_v3_9_7`은 launch·의존성 호환을 위해 그대로 둡니다.

작업공간 루트에서:

```bash
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
ros2 launch fairino5_v6_moveit2_config demo.launch.py
```

데모는 mock 하드웨어입니다. 실제 로봇의 읽기 전용 상태 확인은
`robot.launch.py`를 사용합니다. `mode:=real`은 실제 위치 명령을 활성화하며
실제 이동은 아직 검증하지 않았습니다.

RViz 없이 관절/EE 목표를 보내는 노드도 포함합니다.
`ros2 run fairino5_v6_moveit2_config fr5_goal_bridge.py`는 계획만 수행하고,
`--execute` 옵션은 현재 구동부에 실행을 요청합니다.
입력은 `/fr5/joint_goal`(`sensor_msgs/msg/JointState`)과
`/fr5/ee_goal`(`geometry_msgs/msg/PoseStamped`)이며 자세한 예제는 아래 README에 있습니다.

자세한 사용법 및 검증 제한은 [작업공간 README](../../README.md),
삭제 이유는 [삭제 기록](../../docs/DELETIONS.md)을 참고하세요.

## 패키지별 기술 문서

| 패키지 | 입력 | 처리·출력 |
| --- | --- | --- |
| [fairino_description](fairino_description/README.md) | URDF 및 STL, 관절 상태 | FR5·공구 기하와 링크 좌표 |
| [fairino_msgs](fairino_msgs/README.md) | 로봇 상태와 원격 명령 | 드라이버와 클라이언트 간 ROS 메시지·서비스 |
| [fairino_hardware_v3_9_7](fairino_hardware_v3_9_7/README.md) | 관절 목표와 로봇 상태 | ros2_control ↔ FR5 ServoJ·피드백 |
| [fairino5_v6_moveit2_config](fairino5_v6_moveit2_config/README.md) | CSV, label 설정, 모델, 초기 자세 | 미리보기, 검증, 관절 궤적 실행, 기록 |

공정 데이터 흐름은 CSV → MoveIt IK·Cartesian 경로 → FollowJointTrajectory → ros2_control → FR5 SDK다. 토출 출력은 [fairino_dispense](../fairino_dispense/README.md)가 담당한다.
