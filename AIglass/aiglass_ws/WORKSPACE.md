# aiglass_ws — 로봇·카메라·디스펜서·오차보정 대시보드 통합 작업 공간

2026-11-04 부터 현장 시스템 전체가 이 작업 공간 하나에서 돈다. `~/unicon` 은 예전 사본으로 남겨 두었고 더 이상 띄우지 않는다.

| 무엇 | 어디 | 띄우는 것 |
|---|---|---|
| FR5 드라이버·경로 미리보기/실행·bond_runner | `src/frcobot_ros2` (패키지 4개) | tmux `aiglass:0` — `demo_gripper.launch.py mode:=real use_rviz:=false` |
| 카메라 드라이버 (상태·온도 서비스 overlay) | `src/zivid_camera` (`OVERLAY_README.md`) — `~/zivid_ws` 위에 얹힘 | tmux `aiglass:1` — `zivid_bringup 1_camera_warmup_fast.launch.py` |
| 디스펜서 DO 노드 | `src/fairino_dispense` | systemd `dispense.service` |
| 오차보정 대시보드 (git `UNICON-ROBOT/AIglass`) | `src/AIglass` (`COLCON_IGNORE`, colcon 이 건드리지 않음) | tmux `aiglass:2` — `error_compensator/dashboard.py --lan --port 8770` |
| 정합 2번(C11) 상주 서버 | `sg_fast/` (sgfast 코드·venv·venv_gpu·캐시), `smartglass/` (SG 원본 src·data/CAD·bonding_path·temp) | 대시보드 작업이 `c8_correct.py --ensure-server` 로 띄움 — 결과·기록은 SSD `AIglass_dashboard/c11_server/` |
| 대시보드 GPU 최근접점 (Warp) | `pylib/` (warp), `warpcache/` (커널 캐시) | `error_compensator/gpu_nn.py` |

2026-11-05 사용자 «SSD 는 로깅만, 코드는 aiglass_ws»: 위 C11·GPU 실행 코드를 SSD(`/media/jet/새 볼륨/sg_fast`·`smartglass`·`AIglass_dashboard/pylib`·`warpcache`)에서
이 작업 공간으로 옮겼다 (`~/sg_fast` 링크 없앰, sgfast·venv 안의 경로와 링크를 새 자리로). 옮긴 뒤 상주 서버·콜드 실행 모두 이전 결과와 비트 단위로 같음
(SSD `AIglass_dashboard/analysis/move_check_20261105/`). 남은 eMMC 쓰기: 새 스캔마다 R15 캐시 `sg_fast/work_r15a/cache/avc_*.npz` 몇 MB (정합 단계, 로봇이 쉴 때).

- 자동 시작: `~/.config/autostart/aiglass-autostart.desktop` → `~/aiglass_ws/autostart.sh` (tmux 세션 `aiglass`, 보기 `tmux attach -t aiglass`).
  하나만 다시 켜기 `~/aiglass_ws/autostart.sh robot|camera|dashboard`. 바탕화면 «오차보정 대시보드» → `~/aiglass_ws/open_dashboard.sh`.
- `~/.bashrc` 도 `~/unicon/install` 대신 이 작업 공간을 source 한다. lite6_ws 는 뺐다 (사용자: 이제 안 씀 — 그 `setup.bash` 는 빌드 때 깔린 `~/unicon/install` 을 끌고 와 이 작업 공간의 fairino 패키지를 덮었다, 2026-11-04).

## 통합 (2026-11-04)

- `~/unicon` 에서 가져온 것: `src/fairino_dispense` (코드는 같음), `zivid_overlay/src/zivid_camera` → `src/zivid_camera`, `captures/` 의 자세 YAML·history,
  E-stop 자동 복구(`launch/demo_gripper.launch.py` `estop_auto_recovery`, `scripts/fr5_recovery_operator.py` — 11-03 unicon 에만 있던 것).
  바꾸기 전 파일은 `backup/integrate_20261104/`.
- `~/unicon/src/AIglass` 를 `src/AIglass` 로 옮김 (mv, git 그대로). 예전 자리에는 심볼릭 링크를 남김 (호환용).
  `~/sg_fast` 가 그 경로로 CAD·라벨 파일을 읽던 곳(sgfast/ag/core.py·cadframe.py `AG_ROOT`, jet_moveit_check.py 사본들 — sgfast/eval/sgroot·sgfast/front/_sgroot·
  work_jetson/dscan_root·work_r15a·SSD c11_server/src)은 같은 날 `~/aiglass_ws/src/AIglass` 로 바꾸고 C11 서버를 다시 띄웠다 (바꾸기 전 파일 `backup/integrate_20261104/sg_fast/`).
- 경로 기준은 이 작업 공간의 `bonding_path1103` (11-02·03 현장 조정). unicon 에만 있거나 달랐던 것(`bonding_path1026`, unicon `bonding_path1030` —
  path1·4·5 손 수정본과 before_* 백업, part1~5 라벨 YAML)은 `path_div/from_unicon_20261104/` 에 보관. unicon 의 예전 실행 기록 `fin_json`(1.6 GB)은 unicon 에 둠.
- 대시보드: `--home-ws` 기본값 `~/aiglass_ws` (홈 복귀·토출 테스트도 여기서), «설정 차이» 는 홈 복귀 작업 공간과 비교 — 같은 작업 공간이면 비교 안 함.
  촬영 도우미는 zivid_ws 의 `local_setup.bash` 만 source (zivid_ws `setup.bash` 는 빌드 때 깔린 `~/unicon/install`·lite6_ws 까지 끌고 온다).
- 빌드 체인: `/opt/ros/humble` + `~/zivid_ws/install` (local_setup 만) + 이 작업 공간. `~/unicon`·lite6_ws 는 안 들어간다.

```bash
cd ~/aiglass_ws && env -i HOME=$HOME USER=$USER PATH=/usr/bin:/bin LANG=C.UTF-8 MAKEFLAGS=-j2 bash --noprofile --norc -c '
source /opt/ros/humble/setup.bash && source ~/zivid_ws/install/local_setup.bash &&
nice -n 15 colcon build --symlink-install --parallel-workers 2 --packages-skip zivid_camera --cmake-args -DBUILD_TESTING=OFF &&
nice -n 15 colcon build --symlink-install --packages-select zivid_camera --allow-overriding zivid_camera --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF'
```

  zivid_camera 1분 15초. 테스트: `test_demo_gripper_recovery_launch.py`·`test_fr5_recovery_operator.py` 15건 실패는 `~/unicon` 원본에서도 똑같이 실패 (테스트가 launch 를 못 따라감, 통합과 무관).

## 처음 만든 방법 (2026-10-29 — 보정 경로 실행용 별도 작업 공간이던 때)

- `~/unicon/src/frcobot_ros2` 에서 패키지 4개를 복사: `fairino5_v6_moveit2_config`, `fairino_description`, `fairino_hardware_v3_9_7`, `fairino_msgs`
  (`path_div/fin_json` 실행 기록, `__pycache__`, `.pytest_cache` 는 빼고, 빈 `fin_json` 으로 시작). `fairino_dispense` 는 복사하지 않음 — 디스펜서는 systemd `dispense.service` 를 함께 쓴다.
- 이 사본에서만 고친 것 (원래는 `~/unicon` 을 이름으로 가리킴):
  - `scripts/bond_runner.py`: `PACKAGE_SRC = Path(__file__).resolve().parents[1]`, `WORKSPACE = PACKAGE_SRC.parents[2]`
  - `scripts/path_error_report.py`: `PACKAGE_SRC = Path(__file__).resolve().parents[1]`
  - `test/test_bond_runner.py`: home 이동 cwd 기대값을 `bond_runner.WORKSPACE` 로
- 빌드 (`.bashrc` 의 `~/unicon/install`·lite6_ws·zivid_ws 가 섞이지 않게 깨끗한 셸에서, 기본 패키지별 설치 — `--merge-install` 쓰면 안 됨):

```bash
cd ~/aiglass_ws && env -i HOME=$HOME USER=$USER PATH=/usr/bin:/bin LANG=C.UTF-8 bash --noprofile --norc -c \
  'source /opt/ros/humble/setup.bash && nice -n 15 colcon build --symlink-install --parallel-workers 2 --cmake-args -DBUILD_TESTING=OFF'
```

  38초. `ros2 pkg prefix` 로 4개 모두 `~/aiglass_ws/install` 을 가리키는지 확인. 테스트 159 통과 / 1 실패 (`test_demo_base_frame` respawn — `~/unicon` 에서도 같은 실패).

## 쓰는 법

- 보통은 대시보드가 알아서 부른다 (`ros2 launch --noninteractive` 를 이 작업 공간 환경으로, 새 프로세스 그룹으로).
- 손으로 쓸 때: 2026-11-04 부터 보통 셸(.bashrc)도 이 작업 공간을 source 한다. 다른 작업 공간이 섞이지 않게 하려면 깨끗한 셸에서:

```bash
env -i HOME=$HOME USER=$USER PATH=/usr/bin:/bin LANG=C.UTF-8 bash --noprofile --norc
source /opt/ros/humble/setup.bash && source ~/aiglass_ws/install/setup.bash && cd ~/aiglass_ws
```

- 로봇 드라이버: 2026-11-04 부터 이 작업 공간의 `demo_gripper.launch.py mode:=real` (tmux `aiglass:0`). 그 전에는 `~/unicon` 에서 띄운 것을 함께 썼다.
  **로봇 드라이버는 어느 작업 공간이든 한 번에 하나만** (로봇 SDK 연결이 하나뿐, ROS 도메인 119 에서 이름도 겹친다). `dispense.service` 는 두 번 띄우지 말 것.
- ROS_DOMAIN_ID 는 119 그대로 (env-hook·launch·스크립트에 박혀 있음).

## 데이터

- 보정 경로 승인: `src/frcobot_ros2/fairino5_v6_moveit2_config/path_div/corrected/pathN/<승인 ID>/` (N = 보정 결과의 원본 CSV 로 정한 part, 2026-10-29 밤부터 1~5)
  2026-11-01 부터 새 승인·검증·실행 기록은 SSD `/media/jet/data/AIglass_dashboard/robot_runs/pathN/<승인 ID>/` (대시보드가 줌, SSD 가 없으면 위 자리). 그 전 승인은 위 자리에 그대로 있고 목록에 같이 나온다.
  2026-11-06 SSD 자리를 `/media/jet/새 볼륨` → `/media/jet/data` 로 옮김 (볼륨 이름도 data, `~/bin/ssd_to_data.sh`). 지난 기록에 적힌 예전 절대 경로가 열리도록 `/media/jet/새 볼륨` 은 `data` 를 가리키는 링크로 남김.
  - `pathN.csv` 승인본 (읽기 전용) · `approval.json` · `labels/` («손 높이 보정 구간 빼기» 로 승인했을 때의 라벨 사본)
  - `preview/` 미리보기 · `bundle/` 실행 번들 · `check/` 실행 전 검사 · `run/` 실제 실행 기록 · `verify_*.log`·`run_*.log` · `job.json` (돌고 있는 작업의 프로세스 그룹)
- **path1 은 label 3·9·15 를 CSV 에서 뺐다** (2026-10-29 22:47, 사용자 요청 — 그 전엔 label YAML `skip: true` 로 건너뜀): 1695 → 1645 행, 경로 15 → 12개 (1·2·4~8·10~14).
  라벨 번호는 그대로 두었다 (label YAML·«label 6» 같은 이름이 그대로 맞게). 원래 파일: `~/aiglass_ws/backup/bonding_path1029/path1_15labels_20261029.csv`.
  2026-10-30 (사용자 요청) `~/unicon` 의 path1 도 같은 12개 파일로 바꾸고, `~/unicon` 의 `launch/preview_execute.launch.py` `part_labels` 도 아래처럼 `all` 을 돌려주게 고쳤다 (bond_runner `part:=1` 이 그대로 되게).
  번호가 이어지지 않으면 범위(`id_real:=N-M`)로 고를 수 없어서, 이 사본(과 2026-10-30 부터 `~/unicon`)의 `launch/preview_execute.launch.py` `part_labels` 는 그때 `all`(CSV 의 라벨 전부)을 돌려준다
  (원래는 «not contiguous» 오류). 대시보드 검증도 `id_real:=all` 로 부르고, 승인할 때 라벨 YAML 을 승인 폴더 `labels/` 로 복사해 미리보기가 쓰는 `qun_path/` 도 거기에만 생긴다.
- 경로 세트 `path_div/bonding_path1029`, 라벨 `path_div/partN_path`, 설정 `config/*.yaml` 은 2026-10-29 사본 — `~/unicon` 에서 바꿔도 따라오지 않는다
  (대시보드 «설정 차이» 표시가 `init_set.yaml`·실행/미리보기 설정·part1 라벨이 달라졌는지 알려 준다).
- **path2·path3 를 새 파일로 바꿈** (2026-10-30, 사용자가 올린 `part2.csv`·`path3.csv`, `~/aiglass_ws`·`~/unicon` 둘 다): 둘 다 label 1 개(loop, gauge 24, 토출 3.3 mm/s).
  예전 path2 는 label 2 개(1026 과 같은 파일) — 예전 파일: `~/aiglass_ws/backup/bonding_path1029/path2_before_20261030.csv`·`path3_before_20261030.csv`.
  `part2_path/yaml_file` 의 label_2~4.yaml 은 CSV 에 없는 라벨이라 쓰이지 않는다. 이제 bonding_path1029 의 path2·3 은 1026 과 다르다.
- **`~/unicon` 노즐 TCP(URDF) 6.7 → 6.5 mm** (2026-10-30, 사용자 요청): `urdf/fr5_dispenser_tool.urdf` `nozzle_mount_to_tcp` z, path1 label 6·10·14 의
  `tcp_z_zones` lift 1.3 → 1.5 (구간 높이 8.0 mm 유지). 예전 파일: `~/aiglass_ws/backup/unicon_tcp_20261030/`.
  같은 날 사용자 요청으로 **이 작업 공간(aiglass_ws)도 똑같이** 6.5 · lift 1.5 (예전 파일 `backup/aiglass_tcp_20261030/`) — 두 작업 공간 URDF·part1 라벨이 다시 같다.
  로봇 드라이버(demo_gripper)는 띄울 때의 URDF 를 쓰고, 미리보기는 자기 URDF 와 다르면 «restart demo_gripper» 로 거절하므로 바꾼 뒤 드라이버를 다시 띄워야 한다.
  그 전에 6.7 로 계획한 번들(승인 검증·다른 시험)은 다시 검증해야 한다.
