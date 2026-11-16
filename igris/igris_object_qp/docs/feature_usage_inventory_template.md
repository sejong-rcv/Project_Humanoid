# 기능 사용 현황 목록

코드 정리 전에 현재 실제 사용하는 기능을 구분하기 위한 작성용 템플릿입니다.

## 작성 기준

- 상태는 `사용 중`, `가끔 사용`, `미사용`, `모름`, `보류(아직 미실험)` 중 하나로 적어주세요.
- `사용 중`은 지금 실제 조작 흐름에서 쓰는 기능을 뜻합니다. 코드나 테스트가 있다는 것만으로 사용 중으로 보지 않습니다.
- 잘 모르겠으면 비워두거나 `모름`으로 남겨도 됩니다.
- 지우기보다 먼저 **현재 실행 경로에서 필요한지**를 확인합니다.

## 가장 쉬운 답변 방법

아래처럼 채팅에 번호와 상태만 적어 보내도 됩니다. 문서의 표를 편집할 필요는 없습니다.
현재 알려준 상태를 요약했습니다. 바뀐 내용이 있으면 고쳐주세요.

```text
사용: 1, 2, 3, 4, 6, 7, 8, 16
가끔: 5, 9, 10
미사용: 11, 12, 14, 15
보류(아직 미실험): 13
개발/디버깅용 유지: 17
실행 명령/버튼(기억나는 것만): ...
꼭 유지할 것: ...
```

확실하지 않으면 `모름`으로 두면 제가 코드에서 실행 경로를 추적하겠습니다.
번호와 기능의 대응은 아래 목록에 있습니다.

## 1. 현재 실제 사용하는 기능

각 행의 상태와 실제 사용하는 방법을 채워주세요.

| 기능 | 관련 코드·문서 후보 | 상태 | 어떻게 실행/조작하나요? 버튼·명령 포함 | 계속 유지해야 할 동작/주의점 |
|---|---|---|---|---|
| 1. TOW3 연결 및 입력 수신 | `tow3_adapter.py`, `tow3_handover.py`, `real_tow3_buttons.py` | **사용 중** |  |  |
| 2. TOW3 제어권 인계·복귀 | `hoist_session.py`, `integrated_handover.py`, `hoist_authority.py` | **사용 중** |  |  |
| 3. 양팔 Arm Hold | `hoist_hold.py`, `hoist_session.py`, `operator_panel.py` | **사용 중** |  |  |
| 4. 허리 조작 및 입력 보간 | `tow3_continuous.py`, `tow3_adapter.py` | **사용 중** |  |  |
| 5. READY 자세 취득·좌우 시퀀스 병합 | `ready_pose_capture.py`, `ready_sequence.py`, `scripts/capture_ready_sequence.py`, `scripts/align_ready_sequences.py` | **가끔 사용** |  |  |
| 6. READY 변환·재생·복귀 | `ready_conversion.py`, `ready_pipeline.py`, `ready_trial.py`, `scripts/convert_ready_sequence.py` | **사용 중** |  |  |
| 7. RCV Hand 연결·초기 자세·토크 조작 | `hand.py`, `modules/rcv_hand/`, `docs/hand-setup.md` | **사용 중** |  |  |
| 8. Viser 조작 GUI와 상태 확인 | `operator_gui.py`, `operator_panel.py`, `console_panel.py`, `walk_low_panel.py` | **사용 중** |  |  |
| 9. 실행 중 로그·텔레메트리 저장 | `hoist_session.py`, `telemetry_recording_panel.py` | **가끔 사용** |  |  |
| 10. 제조사 SIM 실행·연결 | `simulator_worker.py`, `simulator_ipc.py`, `scripts/run_vendor_sim.py` | **가끔 사용** |  |  |

## 2. 현재 미사용으로 확인된 기능

아래 두 항목은 현재 대화 기준으로 미사용입니다. 범위가 더 좁거나 넓으면 고쳐주세요.

| 기능 | 관련 코드 후보 | 상태 | 정리 의견: 활성 경로에서 분리 / 숨김 / 보존 / 삭제 검토 | 범위 메모 |
|---|---|---|---|---|
| 11. Object-centric QP | `controller.py`, `object_handover.py`, `phased_tracking.py`, `tow3_handover.py` | **실기 버튼 미사용 — 운영 worker에서 분리** | 오프라인 분석/독립 프리뷰용 모듈은 보존 | 실제 TOW3/READY worker는 QP를 생성하지 않으며, 오른쪽 A도 QP 전환을 하지 않음 |
| 12. GUI 팔 입력 오프셋 보정 | `arm_calibration.py`, `arm_calibration_panel.py` | **미사용 — 제거** |  | 고정 TOW3 pitch/roll 입력 매핑(`tow3_calibration.py`)은 활성 경로이므로 보존 |

## 3. 실험·보조 기능 현황

`사용 / 가끔 사용 / 미사용 / 모름 / 보류 / 개발용 유지`로 표시합니다. 개발용 도구는 사용자가 실행하지 않아도 보존합니다.

| 기능 | 관련 코드 후보 | 상태 | 언제/어떻게 쓰나요? | 정리 의견/메모 |
|---|---|---|---|---|
| 13. 추정 토크 기반 팔 움직임 억제 (부하 증가 방향의 추가 위치 명령을 줄임; 토크 직접 제어는 아님, 기본 OFF) | `tow_load_governor.py`, `tow_load_live.py`, `tow_load_shadow.py`, `tow_load_panel.py` | **보류: 아직 미실험** |  |  |
| 14. TOW 손목 방향 보정 | `tow_wrist_level.py` | **미사용 — 제거** |  | 토크 기반 부하 추정에 쓰는 공용 PJS 계산(`wrist_pjs_numpy.py`)은 기능 13 때문에 보존 |
| 15. 충돌 구체·허리 경로 미리보기 | `collision_preview.py` | **미사용 — 제거** |  | 오프라인 QP 계산의 `core_limits.py` 및 QP 내부 충돌 제약은 별도 기능이므로 보존 |
| 16. 힘/토크 모니터링 | `endpoint_wrench.py`, `live_wrench.py`, `wrench_monitor.py` | **사용 중** |  |  |
| 17. 오프라인 알고리즘 시험·로그 분석 (저장 기록 또는 합성 입력; 로봇 명령 없음; READY 재생·실시간 모니터 제외) | `compare_continuous_tracking.py`, `check_phased_tracking.py`, `check_continuous_grasp.py`, `analyze_tow_load_shadow.py`, `verify_tow_load_governor.py` | **개발/디버깅용 · 유지** | 운영자 실행 불필요 | 현재 실기 조작 경로에는 연결하지 않고, 오프라인 검증 도구로 보존 |
| 18. 그 외: ____________________ |  |  |  |  |

## 4. 정리할 때 보존할 것

- 계속 쓸 기능인데 현재 GUI/CLI에서 찾기 어렵거나 실행이 복잡한 부분:
  - (작성)
- 제거하면 안 되는 설정, 데이터, 로그, 실행 명령:
  - (작성)
- 코드 정리와 별도로 다뤄야 할 동작 변경 또는 안전 제약:
  - (작성)

## 5. 마지막 결정

- 이번 정리에서 **활성 경로에서 분리만** 할 미사용 기능:
  - (작성)
- 별도 확인 후 **삭제까지 검토**할 기능:
  - (작성)
- 판단을 보류할 기능:
  - (작성)
