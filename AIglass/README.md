# 스마트글라스 본딩 경로 생성·보정

공정의 기준은 CAD 위에서 선택한 도포면이다. 경로를 먼저 만든 뒤 Zivid 스캔을 이용해 지그와 부품의 실제 배치를 추정하고, 수정된 경로를 FR5 실행 계층으로 넘긴다.

| 단계 | 입력 | 처리와 결과 |
| --- | --- | --- |
| 경로 설계 | STEP/PCD, 면 ID, 니들, 속도·이격 설정 | [path_generator](path_generator/README.md)가 외곽 오프셋 또는 중심선 기반 도포 CSV를 생성 |
| 현장 보정 | CAD, 경로 CSV, 실측 PCD | [error_compensator](error_compensator/README.md)가 지그 및 부품 정합 후 좌표와 법선을 보정하고 리포트를 저장 |
| 휨 모델 비교 | 원본 스캔·CAD, 변형 모델과 정합 설정 | [smartglass](smartglass/README.md)의 실험 및 [sg_fast](sg_fast/README.md)의 R12/R15 실행 파이프라인 |
| 현장 운영 | 촬영·보정 요청, 작업 이력, FR5 상태 | [dashboard](dashboard/README.md)가 작업 제어와 검토 화면 제공, [aiglass_ws](aiglass_ws/README.md)가 배포 구성 관리 |

`COLCON_IGNORE`가 이 폴더의 ROS 사본을 빌드 검색에서 제외한다. 이 저장소에서는 최상위의 [frcobot_ros2](../frcobot_ros2/README.md), [fairino_dispense](../fairino_dispense/README.md), [zivid_camera](../zivid_camera/README.md)를 빌드 대상으로 본다. 내부 사본의 문서는 [로봇](frcobot_ros2/README.md), [토출](fairino_dispense/README.md), [카메라](zivid_camera/README.md)에 있다. 실험 및 공정 변경 경위는 [HANDOFF.md](HANDOFF.md)에 있다.
