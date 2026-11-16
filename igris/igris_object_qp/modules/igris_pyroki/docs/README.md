# Docs

README는 설치와 첫 실행에 필요한 내용만 담고, 기능별 계약과 실행 경계는 이
디렉터리에서 관리합니다.

- [Getting started](GETTING_STARTED.md): 설치, 환경 선택, smoke test, 문제 해결
- [API guide](API.md): 공개 객체·solver·result의 사용 계약
- [Features](FEATURES.md): IK, palm, grasp geometry, object QP, box skill, collision
- [Coordinate systems](COORDINATE_SYSTEMS.md): SDK/PyRoki joint order와 frame convention
- [Runtime workflows](WORKFLOWS.md): offline, Viser, VR, SDK read-only 실행 순서
- [Safety and validation](SAFETY_AND_VALIDATION.md): command 경계와 검증 한계
- [Object-centric QP](OBJECT_CENTRIC_QP.md): pure-NumPy object QP 상세

## 문서 읽는 순서

1. [Getting started](GETTING_STARTED.md)에서 계산 API를 설치하고 예제를 실행합니다.
2. [Coordinate systems](COORDINATE_SYSTEMS.md)에서 31축 SDK 순서와 pose convention을 확인합니다.
3. 필요한 기능을 [API guide](API.md)와 [Features](FEATURES.md)에서 선택합니다.
4. Viser·VR·SDK 입력이 필요할 때만 [Runtime workflows](WORKFLOWS.md)를 읽습니다.
5. 실제 로봇과 연결하기 전 [Safety and validation](SAFETY_AND_VALIDATION.md)를 확인합니다.

experiments/의 스크립트와 CURRENT_PROGRESS.md의 기록은 현재 공개 API 문서와
동일한 안정성 계약으로 취급하지 않습니다.
