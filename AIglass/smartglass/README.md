# 스캔·CAD 정합 연구 코드

`data/`에 CAD·본딩 경로 등 입력 자료, `src/`에 정합과 평가를 위한 독립 실행 코드가 있다. 이 영역은 여러 초기화·표면 접촉·변형 모델을 비교한 연구 코드다. 각 스크립트에서 사용하는 시리즈와 출력 경로는 소스의 인자 및 설정을 기준으로 한다.

| 작업 | 입력 | 출력 |
| --- | --- | --- |
| CAD·스캔 준비 | CAD, 실측 점군 | 읽어들인 부품 기하 및 초기 정렬 자료. [cad_io.py](src/cad_io.py), [align_init.py](src/align_init.py) |
| 접촉·휨 분석 | 초기 정합, 부품 및 지그 기하 | 강체·국소 변형 후보. [contact_rigid.py](src/contact_rigid.py), [contact_lift_opt.py](src/contact_lift_opt.py), [deformation_analysis.py](src/deformation_analysis.py) |
| 실험 비교 | 모델별 정합과 변형 결과 | RMS, 경계, 변형 차이 진단. [compare_series_rms.py](src/compare_series_rms.py), [evaluate.py](src/evaluate.py) |

현장 재현용 R12/R15 조합 실행은 [sg_fast](../sg_fast/README.md)를 사용한다. 연구 스크립트의 진단 결과와 운영 대시보드의 승인 상태는 서로 다른 출력이다.
