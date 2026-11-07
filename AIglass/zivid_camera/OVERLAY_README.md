# zivid_overlay — 카메라 상태를 더 알려 주는 zivid_camera 드라이버 (unicon, 2026-10-30)

`~/zivid_ws/src/zivid-ros/zivid_camera` (f726e71) 를 그대로 복사해 아래만 더했다. zivid_ws 는 고치지 않는다.

- 서비스 `/camera_state` (std_srvs/Trigger): 답 message = YAML 꼴 글 — 지금 상태(온도 DMD·General·LED·Lens·PCB, 연결),
  카메라 정보(모델·일련번호·펌웨어), SDK 버전, 현장 보정(infield correction) 여부·시각, 마지막 촬영의 FrameInfo·촬영 순간 상태,
  마지막 자체 점검 결과. 기록을 남기지 않아 자주 불러도 된다.
- 서비스 `/camera_health` (std_srvs/Trigger): `checkHealth()` (연결·온도·팬·메모리·현장 검증 상태) — 부를 때만 점검한다.
- 촬영마다 노드 기록 한 줄: `Frame state: DMD .. General .. LED .. Lens .. PCB .. C; capture .. ms, acquisition .. ms, throttling .. ms; packet loss ..`
  → `~/.ros/log/zivid_camera_<pid>_*.log` 에 남아 대시보드 «카메라» 화면이 온도 추이로 읽는다.

빌드 (zivid_ws 위에 겹쳐 빌드):

    cd ~/unicon/zivid_overlay
    source /opt/ros/humble/setup.bash && source ~/zivid_ws/install/setup.bash
    colcon build --packages-select zivid_camera --cmake-args -DCMAKE_BUILD_TYPE=Release

이 드라이버로 카메라 대기 launch 띄우기 (zivid_ws 를 source 한 «뒤에» 이 overlay 를 source — launch·예열 노드는 zivid_ws 그대로):

    source /opt/ros/humble/setup.bash && source ~/zivid_ws/install/setup.bash && source ~/unicon/zivid_overlay/install/setup.bash
    ROS_DOMAIN_ID=119 ros2 launch zivid_bringup 1_camera_warmup_fast.launch.py

zivid_ws 만 source 하고 띄우면 원래 드라이버 — 대시보드 카메라 화면은 온도 칸만 비고 나머지는 그대로 보인다.
