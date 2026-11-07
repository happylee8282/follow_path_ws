# Zivid ROS 카메라 드라이버 overlay

[zivid_camera.cpp](src/zivid_camera.cpp)는 Zivid SDK로 장비를 연결하고 ROS 서비스 요청에 따라 2D·3D 프레임을 획득한다. 촬영 결과를 PointCloud2, 영상 및 카메라 정보로 변환해 발행한다. 상태 수집용 `camera_state`와 점검용 `camera_health` 서비스가 현장 overlay에 포함돼 있다.

| 방향 | 주요 인터페이스 |
| --- | --- |
| 입력 | 촬영 설정, `capture`, `capture_and_save`, `capture_2d` 서비스 |
| 점군 출력 | `points/xyz`, `points/xyzrgba`, `normals/xyz` |
| 영상 출력 | `color/image_color`, `depth/image`, `snr/image` |
| 상태 출력 | `is_connected`, `camera_state`, `camera_health` 응답 |

토픽은 상대 이름이어서 런치의 namespace에 따라 전체 이름이 정해진다. 설치와 overlay 순서는 [OVERLAY_README.md](OVERLAY_README.md)를 따른다. 지그 ROI·두 노출 융합·PCD 가공은 별도 촬영 워크스페이스에서 드라이버 점군을 구독해 수행한다.
