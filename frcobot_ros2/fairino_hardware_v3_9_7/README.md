# FR5 SDK와 ros2_control 연결

[fairino_hardware_interface.cpp](src/fairino_hardware_interface.cpp)는 ros2_control 하드웨어 인터페이스다. 활성화 시 서보 세션을 준비하고, `read()`에서 제어기 피드백을 ROS 관절 상태로 제공한다. `write()`는 관절 위치 목표를 ServoJ로 변환하고, 명령 간 스텝·제어 주기·큐 상태를 검사한다. E-stop, 연결 실패와 비활성화에 대한 처리 경로가 별도로 있다.

| 방향 | 데이터 |
| --- | --- |
| ROS → 장비 | 관절 위치 명령, 로봇 연결과 서보 설정 |
| 장비 → ROS | 관절 피드백, 연결과 정지 상태 |
| 별도 명령 경로 | [command_server.cpp](src/command_server.cpp)와 [fairino_msgs](../fairino_msgs/README.md)의 원격 인터페이스 |

ServoJ 주기와 controller update rate를 함께 맞춘다. 실행 구성을 바꿀 때는 [ros2_controllers.yaml](../fairino5_v6_moveit2_config/config/ros2_controllers.yaml), 장비 연결 파라미터와 운용 매뉴얼을 확인한다.
