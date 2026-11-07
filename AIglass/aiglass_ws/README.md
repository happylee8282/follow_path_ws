# 현장 워크스페이스와 자동 실행

[WORKSPACE.md](WORKSPACE.md)는 통합 이력, 현장 경로, 패키지와 프로세스 연결을 기록한다. [autostart.sh](autostart.sh)는 로봇, 카메라, 대시보드 프로세스를 시작하는 실행 계층이다. 자동 시작 입력은 ROS overlay, 현장 설정과 작업 경로다. 출력은 로봇·촬영·대시보드 프로세스 및 로그다.

- 로봇은 최상위의 [FR5 운용 문서](../../frcobot_ros2/README.md), 카메라는 [Zivid 드라이버](../../zivid_camera/README.md), 토출은 [DO 노드](../../fairino_dispense/README.md)에 대응한다.
- [fastdds_discovery.xml](fastdds_discovery.xml)은 DDS 발견 설정 자료다. [security](security/README.md)는 현장 접근 관련 구성의 설명이다.
- 배포 환경의 경로와 ROS domain은 스크립트와 WORKSPACE에 정의돼 있다. 별도 PC에서는 해당 경로와 설치된 의존성을 대조한다.
