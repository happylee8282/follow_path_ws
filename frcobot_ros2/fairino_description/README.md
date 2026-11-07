# FR5 기구 모델

[URDF](urdf/fairino5_v6.urdf)는 FR5 링크, 관절 및 링크 간 원점을 정의한다. [그리퍼 모델](urdf/fr5_gripper.urdf)과 `meshes/`의 STL은 공구와 로봇의 기하를 제공한다. 이 패키지는 로봇 모델을 설치해 MoveIt과 상태 발행 노드가 링크 변환, 시각화 및 충돌 검사를 계산할 수 있게 한다.

입력은 URDF·STL 및 소비 노드가 받는 관절 상태다. 결과는 링크 기하 및 관절값에 따른 링크 좌표다. TCP·공구 구성이 달라졌을 때는 [MoveIt 설정](../fairino5_v6_moveit2_config/README.md)의 프레임과 함께 대조한다.
