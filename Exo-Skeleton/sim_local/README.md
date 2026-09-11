# TOW3 중계기 실행 디렉터리

준비·실행은 [Exo-Skeleton 안내](../README.md), 소스 구조는 [코드 안내](tow3_relay/README.md)를 참고한다.
미완료 작업은 [개발 상태](docs/relay-status.md)에 구분했다.

현재 기본은 `start_single_sim.sh <TOW3_IP>`이며, `validation`은 두 번째 Sim이 아닌
Relay/PyRoki용 SDK runtime 컨테이너다. Target Sim의 HOME/RESET bringup → low-level walkmode →
SDK runtime/PyRoki Unix socket → Relay 순서로 실행한다.

이 디렉터리에 과거 GMR/SONIC 실행기는 복사하지 않았다. 관련 항목은 코드 안내에서 역사적 범위로만 읽는다.
