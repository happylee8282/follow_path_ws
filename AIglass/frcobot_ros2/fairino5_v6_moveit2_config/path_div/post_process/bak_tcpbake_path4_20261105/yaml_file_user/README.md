# yaml_file_user — 대시보드 «내 설정» (TCP·속도), path4

대시보드 «TCP·속도: 내 설정» 을 고르면 승인 사본이 이 폴더의 label YAML 을 그대로 쓴다 (robot_exec.approve label_set='user').
기본 «통일» 은 `yaml_file` 을 쓰고 모든 라벨 TCP 를 6.5 로 맞추며 tcp_z_zones 를 비운다 — 이 폴더는 쓰지 않는다.

- 2026-11-04 (사용자 «path4도 path5처럼», «결과가 13:37 실행과 같게»): 13:37 실행 (s1104_121113, SUCCEEDED) 의 label YAML 그대로
  (`~/smartglass_c8/moveit/s1104_121113_c11v13p6/path4/labels_tcp6.3_disp_zones/yaml_file`). label_src = part4_0280 (10-30 18:39 label + ③ 끝 감속
  118.3–146.48), 모든 label tcp_z_mm 6.3 → TCPZ ② 5.7 · ④ 5.6 · ⑤ 5.6 · ⑥ 5.5, 구간 TCP ② 0–63.08 5.6 · 69.23–107.09 6.0 · 115.24–146.9 6.0 /
  ③ 0–5.67 6.2 · 73.98–115.99 5.8 · 143.89–149.44 5.8, 2 mm/s 구간 ② 140.74–146.86 · ③ 0.6–5.67 · ③ 119.67–149.35 · ④ 0.36–3.25.
- s 는 13:37 실행 경로(정합 후) 기준. 경로 = `bonding_path1103/path4.csv` (post_process/path4.yaml: 13:37 경로를 그 정합으로 역산한 경로를 base 대비 행마다
  dx·dy·dz) 를 정합 2번(C11)으로 보정한 것 — 12:11 스캔이면 13:37 경로와 같고, 다른 스캔도 s 는 거의 같다 (정합은 거의 강체).
- 그 전 (11-04 11:36, build_user_labels.py 로 s1103_201501 값을 그때 bonding_path1103 에 맞춘 것): `~/aiglass_ws/backup/path4_post_20261104/part4_yaml_file_user/`
- `yaml_file` 을 고치거나 post_process/path4.yaml 을 다시 만들면 여기는 저절로 바뀌지 않는다 — 같이 고칠 것.

- 17:19 ② 시작 0.5 mm 늘림(post_process ext_start) 에 맞춰 label_2 구간 s +0.5 (0 시작 구간은 0 그대로). label_3 ③ 2 mm/s 구간 119.67–149.35 → 141–149.35 (사용자 그림 동그라미 «3mm/s», ③ s 약 122–141).
