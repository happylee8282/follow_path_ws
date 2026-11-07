# yaml_file_user — 대시보드 «내 설정» (TCP·속도)

대시보드 «TCP·속도: 내 설정» 을 고르면 승인 사본이 이 폴더의 label YAML 을 그대로 쓴다 (robot_exec.approve label_set='user').
기본 «통일» 은 `yaml_file` 을 쓰고 모든 라벨 TCP 를 6.5 로 맞추며 tcp_z_zones 를 비운다 — 이 폴더는 쓰지 않는다.

- 만든 곳: 2026-11-04 사용자 «그대로 만들어» — 그때의 `yaml_file/label_*.yaml` 을 그대로 복사 (label 별 TCP·구간 TCP·속도 그대로).
- s 는 `bonding_path1103/path1.csv` (11-04 12:08 post_process 적용본) 기준. label 1·2 는 그 경로에서 빠져 쓰이지 않는다.
- `yaml_file` 을 고치면 여기는 저절로 바뀌지 않는다 (post_process/apply.py 도 이 폴더를 맞추지 않는다) — 같이 고칠 것.

```
label 1: tcp_z_mm None · tcp_z_zones [] · work 3 mm/s · speed_zones []
label 2: tcp_z_mm None · tcp_z_zones [] · work 3 mm/s · speed_zones []
label 3: tcp_z_mm None · tcp_z_zones [] · work 3 mm/s · speed_zones []
label 4: tcp_z_mm None · tcp_z_zones [] · work 3 mm/s · speed_zones []
label 5: tcp_z_mm 6 · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 6: tcp_z_mm None · tcp_z_zones [{'s_from_mm': 14.14, 's_to_mm': 63.14, 'lift_mm': 1.0}, {'s_from_mm': 85.86, 's_to_mm': 133.86, 'lift_mm': 1.0}] · work 3 mm/s · speed_zones []
label 7: tcp_z_mm 6.5 · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 8: tcp_z_mm 6.5 · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 9: tcp_z_mm 6 · tcp_z_zones [] · work 3 mm/s · speed_zones []
label 10: tcp_z_mm None · tcp_z_zones [{'s_from_mm': 24.95, 's_to_mm': 55.95, 'lift_mm': 1.0}] · work 3 mm/s · speed_zones []
label 11: tcp_z_mm 6 · tcp_z_zones [] · work 3 mm/s · speed_zones []
label 12: tcp_z_mm 7 · tcp_z_zones [{'s_from_mm': 19.74, 's_to_mm': 62.74, 'lift_mm': -0.5}] · work 3 mm/s · speed_zones [{'s_from_mm': 0, 's_to_mm': 4.4, 'speed_m_s': 0.002}, {'s_from_mm': 76.4, 's_to_mm': 80.83, 'speed_m_s': 0.002}]
label 13: tcp_z_mm None · tcp_z_zones [] · work 3 mm/s · speed_zones []
label 14: tcp_z_mm None · tcp_z_zones [{'s_from_mm': 33.91, 's_to_mm': 66.91, 'lift_mm': 1.0}] · work 3 mm/s · speed_zones []
label 15: tcp_z_mm None · tcp_z_zones [] · work 3 mm/s · speed_zones []
label 16: tcp_z_mm 7 · tcp_z_zones [] · work 1.5 mm/s · speed_zones []
label 17: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 18: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 19: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 20: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 21: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 22: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 23: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 24: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 25: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 26: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 27: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 28: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 29: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
label 30: tcp_z_mm None · tcp_z_zones [] · work 2 mm/s · speed_zones []
```
