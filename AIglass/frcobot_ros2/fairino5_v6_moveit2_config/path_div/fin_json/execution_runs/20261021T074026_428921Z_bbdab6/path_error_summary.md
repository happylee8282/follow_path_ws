# CSV 경로 대비 TCP 오차 (도포 구간)

실제 TCP = 관절 엔코더 값(/joint_states)의 FK. 높이 = CSV 법선 방향(+는 표면 위), 횡방향 = 진행 방향 기준 좌우.
계획 = 계획 궤적 TCP와 CSV의 차이(계획 오차). 단위 mm.

## path3.csv (SUCCEEDED)

- 실행: `/home/jet/unicon/src/frcobot_ros2/fairino5_v6_moveit2_config/path_div/fin_json/execution_runs/20261021T074026_428921Z_bbdab6`
- 도포 구간 샘플 153개, 간격 0.050 s, 실제 TCP: TF base_link->fr5_tool_tcp (no URDF reproduces the planned TCP)
- 전체: 거리 평균 0.054 / p95 0.115 / 최대 0.211, 높이 평균 -0.020 / p95 0.110, 횡방향 p95 0.065, 계획 오차 최대 0.071

| label | 길이 | 샘플 | 거리 평균 | 거리 p95 | 거리 최대 | 높이 평균 | 높이 p95 | 횡 p95 | 계획 최대 | 시작점 | 끝점 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 38.2 | 153 | 0.054 | 0.115 | 0.211 | -0.020 | 0.110 | 0.065 | 0.071 | 0.155 | - |

