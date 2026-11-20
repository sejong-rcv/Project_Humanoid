# Data Collection 도구

## Windows → Mac → Quest 연결

Windows ZMQ 송신기를 켜고 Quest를 USB로 연결한 뒤 `UMI/VR_Unity`에서 실행한다.

```bash
WINDOWS_HOST=192.168.0.65 bash Tools/DataCollection/connect_quest_usb.sh
```

기본 연결은 Windows `192.168.0.65:5555` → Mac `socat` → Quest 입력 `5555`이며, Quest 출력 `5557`은 Mac에 전달한다. Mac의 `npx`, `socat`, `nc`, `lsof`, `awk`, `pkill`이 필요하다. Quest 제어는 `npx -y @meta-quest/hzdb`를 사용한다.

Quest 앱은 일반 실행에서도 USB 수신 주소 `tcp://127.0.0.1:5555`를 기본으로 사용한다. 재실행·재설치 후 `vive_tracker_usb=true`를 다시 전달할 필요가 없으며, 이 스크립트는 Mac 중계와 USB 포트 연결을 설정할 때 실행한다. `vive_tracker_usb=false`를 명시하면 씬에 설정된 네트워크 주소를 사용한다.

같은 명령을 다시 실행하면 새 Windows 주소의 TCP 접속과 Quest USB 연결을 확인한 뒤 기존 중계와 그 실행 스크립트를 종료한다. 기존 스크립트의 정리가 끝나면 새 주소로 중계를 만들고 USB 포트를 다시 연결한다. 동일한 형식의 수동 `socat` 중계도 교체한다. 다른 프로그램이 해당 포트를 사용 중이면 PID를 표시하고 중단한다. 새 주소에 접속할 수 없으면 기존 중계를 유지한다.

스크립트는 앱을 USB 모드로 재시작하므로 미저장 샘플은 초기화된다. 저장 파일은 유지된다. 터미널을 켜 둔 채 Quest에서 필요한 씬을 선택하고 `VIVE LIVE`를 확인한다. 종료는 `Ctrl+C`다. 종료 시 로컬 중계와 그 연결을 정리하며 USB 포트 매핑은 다음 실행에서 재사용한다.

주소를 바꾸려면 `WINDOWS_HOST=192.168.0.10 bash Tools/DataCollection/connect_quest_usb.sh`처럼 실행한다. `--help`로 나머지 설정을 확인할 수 있다.

## Windows와 Wi-Fi로 통신

Windows와 Mac을 같은 Wi-Fi에 연결하고, Windows의 `ipconfig`에서 **무선 LAN 어댑터 Wi-Fi의 IPv4 주소**를 확인한다. 아래 예시 주소를 그 주소로 바꿔 실행한다.

```bash
WINDOWS_HOST=172.30.1.100 bash Tools/DataCollection/connect_quest_usb.sh --wifi
```

`--wifi`는 TCP 접속 검사와 실제 중계 소켓을 Mac의 Wi-Fi 인터페이스에 고정한다. 랜선이 꽂혀 있어도 Windows 통신에 Wi-Fi를 사용하며 시스템 경로나 서비스 순서는 바꾸지 않는다. Windows 유선 어댑터의 IP를 그대로 넣으면 Wi-Fi에서는 접속되지 않을 수 있다. Wi-Fi IPv4가 없거나 Windows 접속에 실패하면 기존 중계를 유지한다. 재실행 시 `--wifi`로 실행한 기존 중계도 자동으로 교체한다.

연결은 **Windows → Wi-Fi → Mac → USB → Quest → USB → Mac EE pose 수신**이다. Quest는 계속 USB로 연결한다. Windows 송신기는 Wi-Fi에서도 접근 가능한 주소(예: `0.0.0.0:5555`)에서 수신해야 하며, Windows 방화벽에서 해당 Wi-Fi 네트워크의 TCP `5555` 접속을 허용해야 한다.

## IP가 맞는데 연결되지 않을 때

`WINDOWS_HOST`는 이미 실행 중인 프로세스의 목적지를 변경하지 않는다. 변경한 IP로 위 명령을 다시 실행해야 한다. 예전 스크립트는 기존 중계의 포트 점유 때문에 새 IP 검사 전에 종료했지만, 현재 스크립트는 접속 확인 후 기존 중계를 교체한다.

IP가 맞아도 Mac의 해당 내부망 연결과 Windows의 `5555` TCP 수신이 필요하다. 옵션을 생략하면 스크립트는 대상과 직접 연결된 IPv4 대역의 Mac 주소를 찾아 TCP 검사와 중계에 같은 출발 주소를 사용한다. Wi-Fi를 인터넷 우선 서비스로 둔 상태에서도 내부망 소켓의 출발 주소를 지정하며, 시스템의 기본 경로나 서비스 순서는 바꾸지 않는다. 실행 로그에서 대상 IP, 선택한 Mac 주소, 링크 상태, 경로, TCP 오류를 확인할 수 있다. `--wifi`에서는 Wi-Fi에 한정한 경로를 표시한다. TCP 접속 검사는 연결당 최대 3초, 최대 3회 시도한다.

TCP 연결 성공은 Windows 포트가 열려 있다는 확인이다. Quest EE pose 수집에는 Quest의 보정 및 Data Collection 씬 진입과 ZMQ 송신도 필요하다. Windows 주소를 고정하려면 해당 내부망 공유기에서 DHCP 예약을 설정한다.

## 시각화·입출력

`view_zmq_poses.py`는 수신한 pose를 표시한다. [VIVE 시각화](VIVE_VISUALIZATION.md)와 [씬·산출물 규칙](../../docs/SCENE_ARTIFACTS.md)을 참고한다. `convert_gmr_pkl_to_joint_trajectory.py`는 기존 joint trajectory 변환 도구다. ZMQ 프로토콜과 변환 계산은 씬 이름 변경으로 바뀌지 않는다.
