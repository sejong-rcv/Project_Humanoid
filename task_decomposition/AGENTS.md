# Task Decomposition 작업 규칙

구조·환경·실행은 [README.md](README.md). 이 파일은 코드를 고칠 때 지킬 것만 적는다.

## 코드

- 필요한 코드만 짧게 쓴다. 한 번만 쓰는 추상화, 요청 없는 옵션·예외 처리는 넣지 않는다.
- 기준값·경로·토픽은 코드에 두지 않고 `configs/*.yaml`(OmegaConf)에 둔다.
- 주석은 핵심 줄 위에 짧게 한국어로 단다. 주변 코드의 이름·스타일을 따른다.
- offline은 단계마다 폴더를 나누고 `*_probe.py`(데이터 읽기·반복·저장) + 판정 규칙 파일 + `visualize.py`로 둔다.
- 판정 규칙은 과거 값만 쓴다 (실시간에도 쓰기 위해). 미래 프레임을 보는 규칙을 넣지 않는다.
- `online/src/joint_live/events/`는 offline `stage1_perception/joint/events/`의 사본이다. 한쪽을 고치면 다른 쪽도 같게 맞춘다.

## 실행·환경

- 결과는 각 폴더의 `output/` 아래에만 쓰고 git에 넣지 않는다. 데이터셋·가중치·`.venv`·`third_party` 외부 저장소도 넣지 않는다.
- 삭제는 직접 만든 정확한 경로만 한다. `output/` 아래를 와일드카드로 지우지 않는다 (다른 사람 실행 결과가 섞여 있다).
- GPU는 공용이다. 쓰기 전에 `nvidia-smi`로 빈 GPU를 확인한다 (offline은 `configs/data.yaml`의 `gpu`).
- 4090에서는 `online/.venv`만 쓴다. lerobot `.venv`와 다른 사람 환경에 설치하지 않는다.
- 토큰·비밀번호를 파일에 쓰지 않는다.

## 로봇

- online 코드는 DDS 토픽을 구독만 한다. 로봇에 명령(LowCmd)을 보내는 코드를 넣지 않는다.
- 결과를 보고할 때 검증 수준을 구분한다 (오프라인 데이터 / 로봇 연결 실측).
