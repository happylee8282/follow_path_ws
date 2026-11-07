# fairino_dispense

FR5 제어박스 DO(기본 DO1)로 Musashi ML-6000X 디스펜서를 ON/OFF 하는 ROS 2 노드다.
기존 USB 릴레이 노드(`unicon/src/dispense`)를 대체하며 토픽·서비스·동작이 같다.

| 인터페이스 | 타입 | 의미 |
| --- | --- | --- |
| `dispense/cmd` (구독) | `std_msgs/Bool` | true=ON 유지, false=OFF |
| `dispense/set` (서비스) | `std_srvs/SetBool` | 같은 명령. 성공 여부와 사유를 돌려받는다 |
| `dispense/state` (발행, latched) | `std_msgs/Bool` | 제어박스에 마지막으로 정상 전송된 상태 |

true가 계속 들어오는 동안만 ON이다. 마지막 true 이후 `cmd_timeout`(기본 0.5 s) 동안 true가 없으면 OFF.
시작·재연결·종료 시 OFF를 보낸다.

## E-stop (2026-11-01)

E-stop 을 눌러도 토출이 이어지던 문제 때문에 넣었다. FR5 하드웨어(ros2_control)는 E-stop 을 보면 `/fr5/estop_released=false` 를 한 번 보내고
ros2_control 을 통째로 내린다 → `/joint_states` 가 끊기고, 실행기는 그걸 알아챌 때까지(0.5~4 s) `dispense/cmd` true 를 계속 보낼 수 있다.

| 신호 | 동작 |
| --- | --- |
| `/fr5/estop_released` = false, 또는 `/fr5/recovery/status` 의 `estop` = 1 | 바로 OFF, E-stop 이 풀렸다는 신호(`estop_released`=true 또는 `estop`=0)가 올 때까지 ON 거절 (`dispense/set` 은 실패와 사유를 돌려줌) |
| 드라이버가 떠 있을 때 켠 ON 인데 `/fr5/estop_released` 가 `driver_stale_sec`(0.5 s) 넘게 끊김 | OFF (차단은 안 함) |
| 차단 상태 | `dispense/interlock` (std_msgs/String, latched) `{"estop", "reason", "since", "driver_alive"}` — 대시보드 «FR5» 화면이 보여 준다 |

**한계**: 제어박스 XML-RPC(20003)가 닫혀 있으면 OFF 도 보낼 수 없다. 2026-11-01 17:59·19:28 에 제어박스 명령 서비스가 죽어
몇 분~전원 재시작까지 닫혀 있었다 (처음엔 E-stop 탓, 다음엔 «ServoJ 중 스스로»로 잘못 적었다 — 둘 다 그 1초 전에 20003 에 `system.listMethods` 를 부른 탓이었다.
이 제어박스는 listMethods 를 받으면 명령 서비스가 4~10분 꺼진다: 11-01·02 끊김 7번 모두 같았다. 부르지 말 것).
포트가 살아 있어도 마찬가지다: 2026-11-01 20:26 과 11-02 13:17~13:29 토출 중 E-stop 에서 OFF 는 E-stop 플래그 뒤 4 ms 안에 나가 SetDO 가 0(성공)을 돌려줬지만,
토출은 E-stop 을 풀어야 멈췄다 — 제어박스가 E-stop 중에는 DO 명령을 출력에 반영하지 않는다. E-stop 을 더 빨리 읽어도 소용없다(드라이버는 이미 8 ms 마다 읽는다).
DO1 이 켜진 채 E-stop 이 걸리면 이 노드로는 못 끈다. 제어박스 웹 화면 «초기 설정 → I/O 설정 → 출력 재설정»의 «정지/일시 정지 후 컨트롤 박스 DO 리셋»
(SDK `SetOutputResetCtlBoxDO(1, 0)`)도 E-stop 에는 듣지 않았다 (11-02 표가 «리셋»·복원 «아니요» 인 채로 위 5번 모두 토출 유지).
E-stop 용 설정은 따로 있다: 웹 화면 «시스템 설정 → 유지 관리 모드»(비밀번호) → «비상 정지 후 제어 상자 DO 출력 모드 설정»
(DO 출력 모드 = 유지 / 끄기 / 켜기, 배선 방식 = NPN·PNP; 웹이 보내는 명령 `SetEStopCtrlIOState(mode, wiring)`, 읽기 `GetEStopCtrlIOState()` —
제어박스 웹 스크립트에서 확인, 우리 SDK v3.9.7 에는 없다). «비상 정지 후 출력 끄기» + NPN 으로 두고 토출 중 E-stop 으로 시험한다 (11-02 기준 아직 안 함).
그래도 안 되면 디스펜서 START 선(DO1 → ML-6000X 2번)에 E-stop 때 열리는 접점을 직렬로 넣는다: 설정형 출력(CO)을 «비상정지 출력 신호 (Safety)»
(SDK `SetDOConfig` 기능 20/21)로 두고 24 V 릴레이를 구동하거나, E-stop 버튼의 남는 b접점(NC)을 쓴다.

## 배선

| FR5 제어박스 아래쪽 단자대 | 라벨 | ML-6000X D-sub25 |
| --- | --- | --- |
| 윗줄 2번 | DO1 | 2번 |
| 아랫줄 5번 | E-0V | 13번 |

제어박스 DO는 NPN(싱크)이다. DO1 ON이면 DO1 단자가 E-0V와 연결되어 ML-6000X 2번↔13번이
DO 트랜지스터를 통해 이어진다. 두 핀을 쇼트하면 토출되는 ML-6000X(NPN, 무전압 접점 입력)에 맞는 배선이다.
전류 방향 때문에 2번 쪽 전위가 13번보다 높아야 한다. 자세한 확인 절차는
[docs/DISPENSER_DO.md](../../docs/DISPENSER_DO.md)에 있다.

## 제어 방식

제어박스 XML-RPC(포트 20003)의 `SetDO(id, status, smooth, block)`를 직접 호출한다.
Fairino SDK가 쓰는 것과 같은 호출이며 별도 SDK 설치나 `ros2_cmd_server`가 필요 없다.
연결 확인은 읽기 전용 `GetControllerIP()`로 한다.

## 파라미터 ([config/dispense.yaml](config/dispense.yaml))

| 이름 | 기본 | 설명 |
| --- | --- | --- |
| `robot_ip` | `192.168.58.2` | 제어박스 IP |
| `do_id` | `1` | DO 번호 (단자 라벨 DO1 = 1) |
| `cmd_timeout` | `0.5` | true 없이 이 시간이 지나면 OFF [s] |
| `reconnect_interval` | `1.0` | 연결 확인/재연결 주기 [s] |
| `rpc_timeout` | `1.0` | RPC 한 번의 최대 대기 [s] |
| `do_block` | `1` | SetDO block 인자. 0=블로킹, 1=논블로킹. 실기 ServoJ 중 블로킹 호출이 응답하지 않아 1 사용 |

## 빌드·실행

```bash
cd /home/jet/aiglass_ws && colcon build --packages-select fairino_dispense && source install/setup.bash   # 2026-11-04 부터 aiglass_ws (그 전 ~/unicon)
```

```bash
ros2 launch fairino_dispense dispense.launch.py
```

수동 시험:

```bash
ros2 service call /dispense/set std_srvs/srv/SetBool "{data: true}"
```

```bash
ros2 topic pub -r 10 /dispense/cmd std_msgs/msg/Bool "{data: true}"
```

## systemd 서비스

[system/dispense.service](system/dispense.service)가 부팅 시 launch를 띄운다.

```bash
sudo /home/jet/aiglass_ws/src/fairino_dispense/system/install.sh
```

로그: `journalctl -u dispense.service -f`

## 경로 실행기와의 데이터 흐름

[dispense_node.py](fairino_dispense/dispense_node.py)는 토출 요청·최근 true 수신 시간·로봇 인터록·마지막 전송 상태를 관리한다. 실행기는 도포 구간에서 `dispense/cmd=true`를 반복 발행하고 구간 종료 시 false를 보낸다. 노드는 연결 확인 후 XML-RPC `SetDO`로 출력을 요청하고, 성공한 전송 상태와 인터록 상태를 구분해 발행한다. `dispense/state`는 마지막 정상 전송을 뜻하며 실제 토출 유량의 측정값은 아니다.

입력 기본값과 시작 절차는 [설정](config/dispense.yaml), [런치](launch/dispense.launch.py)에 있다. 움직임·토출 구간의 상위 제어는 [MoveIt 실행 패키지](../frcobot_ros2/fairino5_v6_moveit2_config/README.md)에 있다.
