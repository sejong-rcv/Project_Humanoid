# IGRIS 작업 공간

이 폴더는 IGRIS-C의 모델, 상체 IK·텔레옵, SDK·실행 환경, 보행/전신 추종 학습, 모션·LeRobot 수집 코드를 함께 보관한다.

- [전체 코드 지도 — 폴더별 역할·계층·실행 흐름·정리안](docs/igris_code_map_2026-09-14.md)
- [명령·실행 계층 구조도](docs/architecture/igris-runtime.html)
- [학습 계보와 정책 계약 구조도](docs/architecture/igris-learning.html)

현재 상체 실행의 주요 진입점은 [igris_curobo](igris_curobo/README.md)와 [real_client](real_client/README.md), native PyRoki는 [igris_pyroki](igris_pyroki/README.md), 새 보행 학습은 [igris-c-wbc-base](igris-c-wbc-base/README.md)다. 공통 Python API는 폴더 밖 [igris-core/igris_core](../igris-core/igris_core/INTEGRATION.md)에 있다.

시뮬레이션은 [sim_local](sim_local/README.md), 제조사 배포 기준선은 [igris_c_vanilla](igris_c_vanilla/README.md), 데이터 수집은 [igris-lerobot](igris-lerobot/README.md)를 따른다. 모듈별 Python·Isaac·ROS·Docker 환경은 서로 다르다. 코드 지도는 2026-09-14 로컬 작업 트리 기준이며, 원본 데이터·진행 중 수정·기존 실행 설정을 일괄 이동하거나 삭제하지 않았다.
