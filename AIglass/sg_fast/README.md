# 스마트글라스 고속 정합 파이프라인

[sgfast/pipeline.py](sgfast/pipeline.py)는 스캔 한 장의 처리 단계를 조합한다. 입력은 PCD, 실험 시리즈, 조합 이름, CAD·경로 기준 데이터다.

1. **Front**에서 분할, 지그 ICP, 부품 라벨링·자석 처리, 지그 변형, R12를 수행한다. R12는 조합에 따라 강건 Tukey 모델의 다중 초기값을 전체 평가하거나 후보를 간략화해 평가한다.
2. **R15**에서 접촉 및 변형을 최적화한다. exact 경로는 SQP 기반이며, fast 경로는 별도 초기화 후 정제한다. 조합에 따라 GPU 기하 계산이나 CPU 경로를 선택한다. C11은 배치 GPU R12와 exact R15 구성을 조합한다.
3. **Paths**는 정합 결과를 본딩 경로에 적용한다. 출력 루트에는 `record.json`, `transforms.npz`, `deformed_vertices.npz`, 단계별 시간 JSON과 path1·4·5 보정 CSV가 생성된다.

```bash
cd AIglass/sg_fast
python -m sgfast.run --help
python -m sgfast.run --pcd /path/to/scan.pcd --series SERIES --combo C1 --out /path/to/results
```

[run.py](sgfast/run.py)의 `--front-from`은 기존 Front 산출물을 재사용해 R15만 비교할 때 쓴다. `ref_scans/`는 참조 스캔, `work_r15a/`·`work_jetson/`은 실행과 평가를 지원하는 자료다. 현장 경로 및 GPU 환경은 [aiglass_ws](../aiglass_ws/README.md)에서 확인한다.
