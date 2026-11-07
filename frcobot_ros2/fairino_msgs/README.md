# FR5 ROS 메시지와 원격 서비스

| 정의 | 입력·출력 |
| --- | --- |
| [RobotNonrtState.msg](msg/RobotNonrtState.msg) | 드라이버의 비실시간 로봇 상태 필드 |
| [RemoteCmdInterface.srv](srv/RemoteCmdInterface.srv) | 원격 명령 요청과 명령 처리 응답 |
| [RemoteScriptContent.srv](srv/RemoteScriptContent.srv) | 원격 스크립트 내용 요청과 처리 응답 |

[CMakeLists.txt](CMakeLists.txt)는 이 정의에서 ROS 인터페이스를 생성한다. 실행 알고리즘과 로봇 전송 책임은 [하드웨어 패키지](../fairino_hardware_v3_9_7/README.md)에 있다. 서비스 요청과 응답을 작성할 때 실제 필드 이름은 각 정의 파일을 기준으로 한다.
