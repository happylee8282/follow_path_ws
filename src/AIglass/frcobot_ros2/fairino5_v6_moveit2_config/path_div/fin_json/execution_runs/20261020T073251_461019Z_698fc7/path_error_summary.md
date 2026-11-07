# CSV 경로 대비 TCP 오차 (도포 구간)

실제 TCP = 관절 엔코더 값(/joint_states)의 FK. 높이 = CSV 법선 방향(+는 표면 위), 횡방향 = 진행 방향 기준 좌우.
계획 = 계획 궤적 TCP와 CSV의 차이(계획 오차). 단위 mm.

## part3_path.csv (SUCCEEDED)

- 실행: `/home/jet/unicon/src/frcobot_ros2/fairino5_v6_moveit2_config/path_div/fin_json/execution_runs/20261020T073251_461019Z_698fc7`
- 도포 구간 샘플 173개, 간격 0.050 s, 실제 TCP: TF base_link->fr5_tool_tcp (no URDF reproduces the planned TCP)
- 전체: 거리 평균 0.049 / p95 0.114 / 최대 0.205, 높이 평균 -0.004 / p95 0.112, 횡방향 p95 0.068, 계획 오차 최대 0.060

| label | 길이 | 샘플 | 거리 평균 | 거리 p95 | 거리 최대 | 높이 평균 | 높이 p95 | 횡 p95 | 계획 최대 | 시작점 | 끝점 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 38.2 | 173 | 0.049 | 0.114 | 0.205 | -0.004 | 0.112 | 0.068 | 0.060 | 0.107 | - |

