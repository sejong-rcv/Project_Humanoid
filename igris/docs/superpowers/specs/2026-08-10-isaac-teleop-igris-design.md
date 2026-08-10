# IGRIS-C 상체 Teleoperation (IsaacTeleop + Meta Quest 3) 설계

- 날짜: 2026-08-10
- 상태: 승인됨 (구현 계획 작성 전)
- 목표: Isaac Sim 안의 IGRIS-C 휴머노이드를 하체 고정 상태로 두고, Meta Quest 3 컨트롤러로 상체(양팔 + 허리 + 목 + 핸드)를 teleoperation 하며, 시연 데이터를 LeRobot v3 포맷으로 수집한다.

## 1. 배경 및 환경 검증

로컬 워크스테이션(Ubuntu 22.04.5, RTX 4090 24GB, 드라이버 580.95.05, RAM 62GB)에서 IsaacTeleop 실행 요구사항을 모두 충족함을 확인했다.

채택 스택 (접근법 B — 이미 설치 완료 상태):

| 구성요소 | 버전 / 위치 |
|---|---|
| Isaac Sim | 6.0.0-rc.59 (`~/isaacsim`, 내장 Python 3.12.13) |
| Isaac Lab | 3.0.0 (`~/IsaacLab`, isaaclab 6.1.5 editable로 내장 Python에 설치됨) |
| isaacteleop | 1.3.107rc1 (내장 Python에 설치됨) |
| isaaclab_teleop | 0.5.1 (Isaac Lab 3.0 네이티브 IsaacTeleop 통합, editable) |
| IK 스택 | pin-pink 3.1.0, libpinocchio 4.0.0, dex_retargeting 0.5.0 |
| Quest 3 연결 | CloudXR 런타임(워크스테이션) + 헤드셋 브라우저 WebXR 클라이언트(WiFi), APK 사이드로드 불필요 |

기각한 대안:
- **A. Isaac Lab 2.3.2 + Sim 5.1**: igris 에셋은 무수정으로 쓸 수 있으나 `isaaclab_teleop` 통합 패키지가 없어 CloudXR 세션·XR 앵커·디바이스 연결 글루를 전부 수작업해야 함.
- **C. IsaacTeleop 없는 경량 브리지**: 목표(IsaacTeleop 구현)에서 벗어나고 CloudXR 몰입 뷰를 포기하게 됨.

## 2. 확정 요구사항

1. 범위: **Sim teleop + LeRobot 데이터 수집** (실기 연동은 후속 사이클).
2. 입력: **Quest 3 컨트롤러 + 그립 트리거** (핸드트래킹·손가락 리타겟은 범위 외).
3. 제어 DOF: **양팔(7×2) + 허리(3) + 목(2) + 핸드 open/close**. 하체 12관절은 고정.
4. 허리 제어: **HMD 상대 회전을 허리 3DOF에 직접 매핑** (IK 자동 해결 방식 대신 조작자가 의도적으로 제어).
5. 데이터 포맷: **LeRobot v3** (기존 UMI rollout recorder 관례 재사용).
6. 태스크: 당장은 **자유 조작**. 검증 후 기존 UMI 태스크 유사 동작(허리 활용)으로 확장.

> **수정 (2026-08-10, 구현 중 사용자 결정):** 소스 URDF(`igris_c_v2_wrist_hand_isaac.urdf`)의 목 2관절이 `fixed`로 확인되어 **목 제어는 범위에서 제외**한다. 요구사항 3의 DOF는 양팔(7×2) + 허리(3) + 핸드 open/close로, §3·§4의 목 관련 항목(revolute 전환, HMD 잔여회전 매핑)은 무효로 한다. HMD는 허리 3DOF만 구동한다. 핸드 close 자세는 관절 상한의 80%로 확정. 세부 반영은 구현 계획(`../plans/2026-08-10-igris-c-teleop.md`) 참조.

## 3. 아키텍처

```
Meta Quest 3 (브라우저 WebXR 클라이언트, WiFi)
   │  컨트롤러 포즈 ×2, 트리거/버튼, HMD 포즈
   ▼
CloudXR 런타임 (워크스테이션, 별도 터미널)
   ▼
isaacteleop (teleop_session_manager / deviceio)
   ▼
isaaclab_teleop (IsaacTeleopDevice)
   ▼
신규 igris_c teleop 환경 (Isaac Lab 3.0 manager-based env)
   ├─ PinkIK 액션: 좌/우 손목 EE 타겟 2개, IK 체인 = 양팔 14관절
   ├─ 허리 3DOF: HMD 상대 회전 직접 매핑 (스케일·리밋·필터)
   ├─ 목 2DOF: HMD 방향 − 허리 기여분의 잔여 회전
   ├─ 핸드: 그립 트리거 → open/close 관절 타겟
   └─ 하체 12DOF: fixed base + 다리 관절 초기자세 홀드
   ▼
Isaac Lab RecorderManager (HDF5) → 후처리 변환 → LeRobot v3
```

핵심 결정:
1. **템플릿 기반 구현**: Isaac Lab 3.0의 `fixed_base_upper_body_ik_g1_env_cfg.py`(하체 고정 + 상체 IK)와 `pickplace_gr1t2_waist_enabled_env_cfg.py` 패턴을 IGRIS-C용으로 복제·수정한다. 환경을 밑바닥부터 만들지 않는다.
2. **코드 위치**: 신규 Isaac Lab 3.0 확장 `Project_Humanoid/igris/igris_c_teleop/`. 기존 `igris_c_isaacsim_public`(Sim 5.1 pin)은 수정하지 않고 USD 에셋과 액추에이터 게인 값만 가져온다.
3. **로봇 변형**: 기존 `extras/teleop` USD(목 있음, 손목·핸드 없음)와 `extras/wrist_hand_independent` USD(손목·핸드 있음, 목 없음)를 합친 **`teleop_full` 변형 USD**를 새로 만든다. 우선 URDF에서 재생성하고, 생성 도구가 없으면 USD 레이어 편집으로 대체한다.

## 4. 컴포넌트

### A. 로봇 에셋 (`teleop_full` USD + ArticulationCfg)
- 관절 구성: 다리 12(고정) + 허리 3 + 팔 4×2 + 손목 3×2 + 목 2 + 핸드 22.
- 액추에이터: robros_lab의 검증된 게인 재사용 — 팔·허리 explicit, 목·손목·핸드 implicit.
- 하체 고정: fixed base(articulation root 고정) + 다리 관절 위치 홀드. G1 fixed-base 템플릿과 동일 방식.

### B. Isaac Lab 확장 (`igris_c_teleop` 패키지)
- 씬: 로봇 + 바닥 + 조명 + (선택) 테이블. 자유 조작 단계라 물체는 옵션.
- 액션 항목: ① PinkIK(양팔 14관절, EE 프레임 태스크 좌/우 손목 + null-space 자세 태스크), ② 허리 3DOF 관절 위치, ③ 목 2DOF 관절 위치, ④ 핸드 open/close.
- 관측 항목: 관절 위치/속도, EE 포즈, head 시점 카메라 RGB 1개(데이터셋용).
- 허리·목이 움직여도 팔 IK가 월드 기준으로 정확히 풀리도록, 매 스텝 허리 관절 상태를 pinocchio 모델에 반영한 뒤 IK를 푼다.

### C. 디바이스 → 리타게팅 매핑

| Quest 3 입력 | 로봇 출력 | 처리 |
|---|---|---|
| 좌/우 컨트롤러 포즈 | 좌/우 손목 EE 절대 타겟 | XR 앵커 기준 캘리브레이션 + 워크스페이스 스케일 팩터 |
| 그립 트리거 | 핸드 open/close | 임계값 기반 바이너리 (기존 hand controller의 distal 타겟 생성 방식 재활용) |
| HMD 상대 회전 | 허리 3DOF (pitch/roll/yaw) | 세션 시작 시 중립 포즈 캘리브레이션, 스케일·데드밴드·rate limit·low-pass |
| HMD 방향 − 허리 기여분 | 목 2DOF (yaw/pitch) | 잔여 회전 매핑으로 시선 유지 |
| 컨트롤러 버튼 | engage/disengage(클러치), 에피소드 시작/성공/폐기 | isaaclab_teleop control_events 활용 |

### D. 녹화 및 변환
- Isaac Lab RecorderManager로 HDF5 에피소드 저장 (관측 + 액션 + EE 타겟 + 관절 상태 + 카메라 RGB).
- 후처리 스크립트로 LeRobot v3 데이터셋 변환. fps(15Hz)·키 구조는 기존 UMI rollout recorder 관례를 따른다.
- isaacteleop의 mcap 원시 디바이스 스트림 녹화는 후속 옵션.

## 5. 에러 처리 / 안전

기존 UMI 파이프라인에서 겪은 IK 불연속(관절 속도 급증) 문제를 반영한다.

- **클러치**: disengage 시 마지막 관절 타겟 홀드. 재-engage 시 현재 EE 위치 기준으로 앵커 재정렬하여 점프 방지.
- **IK 실패/특이점**: pink QP 실패 시 이전 해 유지 + 경고 로그. EE 타겟은 도달 가능 워크스페이스로 클램프.
- **급변 방지**: EE 타겟·허리·목 매핑 모두 rate limit + low-pass 필터. 허리는 데드밴드 추가(작은 머리 움직임 무시).
- **CloudXR 끊김**: 디바이스 타임아웃 감지 시 현재 자세 정지 유지. 재접속 시 재캘리브레이션 후 재개.
- **에피소드 관리**: 컨트롤러 버튼으로 시작/성공/폐기 마킹.

## 6. 검증 마일스톤

각 마일스톤은 독립 실행 가능한 검증 게이트다.

| # | 내용 | 성공 기준 |
|---|---|---|
| M1 | env 단독: Quest 없이 env 로드, 키보드 SE3 디바이스로 양팔 IK 구동 | 하체 고정 안정(로봇 전도 없음), EE가 타겟 추종 |
| M2 | Quest 연결 단독: isaacteleop 예제로 CloudXR↔Quest 3 연결 | 양손 컨트롤러 포즈·트리거 스트림 수신 확인 |
| M3 | 통합 자유 조작: 양팔+허리+목+핸드 전체 teleop | 조작자 판단으로 지연이 조작에 지장 없는 수준, IK 점프 없음, 10분 세션 안정 |
| M4 | 녹화 파이프라인: 에피소드 3개 → HDF5 → LeRobot v3 변환 | `lerobot`으로 로드 성공, fps·키 구조가 UMI 관례와 일치 |

## 7. 범위 외 (후속 사이클)

- 실기 IGRIS-C 연동 (igris_c_sdk_public 경유)
- 핸드트래킹 입력·손가락 단위 리타게팅
- UMI 유사 태스크 씬 구성 및 본격 데이터 수집
- Isaac Lab Mimic 데이터 증강, Televiz 센서 피드 스트리밍, mcap 녹화

## 8. 리스크

| 리스크 | 대응 |
|---|---|
| Isaac Sim 6.0이 RC 버전 | M1에서 에셋 로드·물리 안정성을 먼저 검증. 심각한 문제 시 접근법 A로 회귀 가능 |
| `teleop_full` USD 생성 도구가 리포에 없을 가능성 | URDF 재생성 실패 시 USD 레이어 편집으로 대체 (3장 결정 3) |
| robros_lab 게인이 Lab 3.0/새 USD에서 다르게 거동 | M1 스모크 테스트에서 자세 홀드·추종 성능 확인 |
| isaacteleop 1.3.107rc1(설치본)과 문서(1.5.x) 버전 차이 | 설치본 기준으로 구현하고, API 불일치 시에만 업그레이드 검토 |
