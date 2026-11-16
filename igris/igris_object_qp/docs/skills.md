# IGRIS 동작 스킬

현재 등록된 스킬은 `ready`입니다. 이름으로 궤적을 로드하고 기존 오프라인
재생기에서 확인할 수 있습니다. 로드·조회는 로봇 명령을 보내지 않습니다.

## ready

- 입력 조건: 31축 모두 0인 HOME. 로봇 초기 HOME이 0이라는 사용자 확인에 따릅니다.
- 동작: Shoulder Roll은 좌·우 각각 `±5°`만 유지하고, Shoulder Pitch를 `+59°`로 뒤로
  굽힌 뒤 Elbow를 `−40° → −114°`로 접는다. Elbow를 유지한 채 Shoulder Pitch만 `0°`로
  복귀한다. 즉, 장애물 회피의 주 동작은 roll 벌림이 아니라 pitch 후방 굴곡이다.
- 길이: 10초, 100 Hz, 1,001개 샘플, SDK 순서 31축, rad.
- 생성 기준: `src/igris_object_qp/ready_pitch.py:pitch_trajectory`.
- 등록본: `skills/ready/trajectory.json`. SHA-256으로 무결성을 확인합니다.
- 마지막 샘플은 이후 `box_approach`의 기준 자세입니다. 실행 시에는 목표에 도달한
  실제 관절 상태를 확인한 뒤 다음 스킬로 넘겨야 합니다.

저장소 루트에서:

```bash
.venv/bin/python -m igris_object_qp.skill_library list
.venv/bin/python -m igris_object_qp.skill_library show ready
.venv/bin/python -m igris_object_qp.skill_preview --offline --load skills/ready/trajectory.json
```

```python
from igris_object_qp.skill_library import load_skill

ready = load_skill('ready')
samples = ready.recording['samples']  # 전체 t_s / q31 궤적
ready_endpoint = ready.end_q31
# executor에서 사용할 때: tolerance_rad는 실행 측 기준으로 지정합니다.
# ready.check_start(observed_q31, tolerance_rad=...)
```

기본 라이브러리는 이 checkout의 `skills/`입니다. 다른 폴더를 사용하려면
Python의 `library=` 또는 CLI의 `--library`를 지정합니다. 이 단계에서는
wheel에 스킬 데이터를 패키징하지 않습니다.

기존 전방 테이블 근사 검사에서는 최소 여유가 약 −10.5 cm로 실패했습니다.
이 결과를 오판으로 간주하지 않습니다. 실제 삼각형 장애물은 모델에 포함되지 않았으며
자기충돌과 연속 충돌도 검증되지 않았습니다. 경로 확인 전 실기 실행에 사용하지 마세요.

팔을 접은 후 Roll을 벌리는 후보는 별도 파일로 생성해 비교할 수 있습니다.
마지막에는 기존 READY의 Roll ±5°로 복귀하며 등록 READY는 교체하지 않습니다.

```bash
uv run python -m igris_object_qp.ready_pitch --directory outputs/ready_pitch --clearance-roll-deg 30
```

## 다음 스킬

`box_approach` → `box_clamp` → `box_lift_retract` → `turn_to_rolltainer` →
`box_place` → `box_release` → `return_to_ready` 순서로 개별 구현을 연결할 예정입니다.
현재 이 이름들은 등록되지 않았으며 호출하면 오류를 반환합니다.

`return_to_ready`는 작업 후 자세에서 시작하므로 HOME에서 시작하는 `ready`와
구분합니다. 접근·압착·회전은 QP 입력과 완료 조건을 각각 정의해야 하며,
이 궤적 로더를 추가한 것만으로 구현되지는 않습니다.
