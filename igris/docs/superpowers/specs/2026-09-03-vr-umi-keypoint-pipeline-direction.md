# 사람-only VR 시연 → 3 keypoint → IK → lowcmd 파이프라인: 중간 방향 (2026-09-03)

- 상태: 중간 방향 확정 제안(실측 근거 첨부). 최종 결정 항목은 §0 표의 "결정" 열.
- 전제: 로봇은 `LOW_LEVEL_WALKMODE_ON`(WALK_LOW)로 다리를 스스로 잡고, 상체(허리 3 + 팔 14 + 목 2 = 19축)는 우리가 `rt/lowcmd` 로 명령한다. 데이터는 로봇 없이 사람이 Quest HMD + 양손 컨트롤러(UMI 형 그리퍼에 장착)로 모은다. 사람은 로봇처럼 제자리에 선다.
- 선행 문서: `2026-09-02-igris-robot-monitor-design.md`(모니터·브리지), `igris_c_sdk_public/docs/WHOLE_BODY_VLA_PIPELINE_REQUESTS.md`(2026-08-05, WBC 전제 — 본 문서는 WBC 대신 벤더 walker 를 쓰는 축소 경로), `igris_c_sdk_public/HuMI/`(벤더가 동봉한 HuMI 풀스택, arXiv 2602.06643).

## 0. 결정 요약

| 항목 | 결정 | 근거 |
|---|---|---|
| 하체 | 벤더 walker(WALK_LOW) 그대로. 다리 12축은 명령하지 않는다(게인 0 으로 보내도 무시됨) | §1-1 실측 |
| 상체 소유 | 허리·팔·목 19축 = 우리 lowcmd. 중력 보상은 컨트롤러가 해 준다 | §1-1, §1-4 |
| keypoint | **head(HMD) + left_TCP + right_TCP**, 각 6-DoF, + 그리퍼 스칼라 2개. 프레임은 **중력 정렬 pelvis 프레임**(원점 pelvis, z 위, yaw = 정면). 절대 좌표, 스케일 없음 | §3 |
| 앵커 | 사람 쪽 pelvis 는 트래커가 없으므로 **세션 시작 캘리브레이션 때 HMD 로 한 번 고정**(위치 xy + yaw). 이후 HMD 가 움직여도 앵커는 고정 | §4-1 |
| 사람→로봇 크기 차 | 스케일링하지 않는다. 대신 수집 중 온라인 IK(viser ghost)로 도달성·잔차를 실시간 피드백하고 사람이 로봇 포락선 안에서 시연한다(HuMI 와 같은 방식) | §3-3 |
| head 의 로봇 매핑 | **목 고정. HMD 방향 = 몸통 방향** → IK 가 head 방향을 허리 3축으로 실현, 손은 몸통과 같이 돌아 팔 관절 유지. 허리 yaw IK 한계 ±80° 로 확장 | §3-4 |
| 배포 실행 계층 | 액션 청크 → **시각 기반 waypoint 스케줄러**가 50 Hz 로 Cartesian 보간(pos 선형, rot slerp) → IK(50 Hz, p99 9.8 ms) → 슬루는 안전 한계로만 → lowcmd `q, dq(보간 미분), kp, kd`, tau=0 | §5 |
| 액션 표현 | 청크(예: 10 Hz × 16 스텝) 의 절대 pose(pos 3 + rot 6D) × 3 + 그리퍼 2. delta 표현은 쓰지 않는다(앵커가 고정이라 절대가 단순) | §3-2 |
| 관측 | 손목 카메라 2개(사람: 그리퍼 장착, 로봇: `sensor/rcv_wrist_{left,right}`), TCP 대비 외부 파라미터를 양쪽 동일하게. 머리 카메라는 2단계 | §4-4 |
| 그리퍼 | 1차: 컨트롤러 트리거 값(0–1)을 그리퍼 액션으로. RCV 핸드는 `rt/handcmd` q 0–1 로 열림/닫힘 1축 매핑 | §1-6 |

## 0-1. 2026-09-03 추가 결정·실측 (사용자 질문 4건)

| 항목 | 결정/실측 |
|---|---|
| 골반 트래커 | 쓰지 않는다. Quest 는 컨트롤러 2개뿐이고 Body Tracking 의 골반은 추정값이다. 사람은 제자리에 서고 목 고정이라 HMD = 몸통이므로 골반은 세션당 1회 캘리브레이션으로 충분. 전신(스텝·스쿼트)으로 갈 때 HuMI 식 Vive 트래커를 다시 검토 |
| EE = 손목 | 손가락 명령이 없으므로 keypoint 를 TCP 가 아니라 **손목**으로. 로봇: `l/r_wrist_connector`(= `hand_root` 와 고정 오프셋 (0, 0.011, −0.024), IK tool frame 은 그대로). 사람: 컨트롤러 grip pose → 손목 중심 고정 오프셋 `T_grip→wrist`(자로 1회, ~0.07 m). 피벗 캘리브레이션 불필요, 검증은 컨트롤러를 지그에 꽂아서. 핸드 형상 차이는 정책이 볼 수 없는 고정 갭으로 남는다(정밀 접촉 작업이 생기면 TCP 매핑으로 복귀) |
| WALK_STANDBY 프리셋 | sim 실측: 기립(HIGH) → `preset:WALK_STANDBY` 는 이번엔 무너지지 않음(z 0.861) → `sim reset` 뒤 standby 자세(hip −0.43, knee 0.64, ankle −0.31, shoulder pitch +0.13) z **0.867** → `mode lowwalk`: 가라앉음은 동일(0.866 → 0.843 / 63 s; hip −0.39→−0.19, ankle −0.35→−0.56, knee 일정, x 불변 = 뒤로 주저앉는 드리프트). 즉 standby 시작이 sim 의 가라앉음을 고치지 않는다. 실기 절차는 이 순서(standby → lowwalk)로 맞추되, 가라앉음은 벤더 질문 유지 |
| pelvis z 기준 | sim 기립 높이는 HOME·WALK_STANDBY 모두 **0.865 ± 0.003 m** (viser/IK 의 0.891 은 URDF 공칭값, 2.6 cm 높음). 세션 프레임 z 원점은 **실기 WALK_LOW 진입 직후의 pelvis 높이**로 하고, 실기에는 base odom 이 없으므로 다리 관절 FK(발바닥 접지)로 계산해 모니터에 표시한다(후속 구현) |
| IK 시드 | 구현돼 있음: 솔버가 직전 해·속도를 내부 warm-start 시드로 유지, 매 solve 속도 soft 한계(팔 4 / 허리 1.5 / 목 3 rad/s × dt), 글로벌 재해석은 첫 프레임과 5 회 연속 로컬 실패 때만. 튀는 곳은 그 글로벌 복구 한 곳(무제한, README 경고)이며 모니터 슬루가 명령을 1 rad/s 로 막는다. 주의: `control_dt_s` 기본 1/90 s 인데 모니터는 20~30 Hz 로 풀어 실효 속도 한계가 0.9~1.3 rad/s 로 준다 → 배포 실행기는 `control_dt_s=1/50` 으로 맞춘다 |

## 1. 열 가지 결핍 항목의 답 (실측·코드 근거)

### 1-1. WALK_LOW 의 lowcmd 병합 규칙 — 답 나옴
sim(`igris-sim`) 실측 2026-09-03, 스크립트 `~/.claude/jobs/c644ff6f/tmp/walklow_merge_probe.py`:

| 조건 | 결과 |
|---|---|
| 다리·허리·목 kp=kd=0, 팔만 벤더 게인 → lowwalk 20 s | 기립 유지(z 0.857→0.846, 명령 없을 때와 같은 속도). 다리는 walker 가 소유하고 외부 다리 명령은 무시 |
| 허리 kp=0 | waist_pitch 가 +0.083 rad 로 떠다님 → **허리는 walker 가 잡지 않는다. 우리 소유** |
| 허리 벤더 게인 + waist_yaw +0.3 / waist_pitch −0.15 램프 | 정확히 추종(+0.300 / −0.150), 기립 유지 |
| 목 kp 30 / kd 3 + neck_yaw +0.3 | +0.291 추종 |
| cmd_vel 0 을 50 Hz 송신 | 컨트롤러 `Joy: 50 Hz` 수신. 가라앉음이 약간 느려질 뿐(0.867→0.856 / 48 s) 계속됨 |

결론: **명령 계약 = 상체 19축만 게인과 함께 송신, 다리 12축은 q=측정값·kp=kd=0.** 이렇게 하면 다리 홀드와 walker 의 약한 간섭(이전 실측 hip pitch 0.05 rad, z −1 cm)도 사라진다.

### 1-2. 허리·목 소유권 — 답 나옴
둘 다 우리가 명령할 수 있다(위 표). 관절 한계(URDF): neck yaw ±70°, pitch ±30°; waist yaw ±90°, pitch −50..+16.5°, roll ±18°(IK 는 ±45°/−20..+10°/±8° 로 좁혀 씀).
- 배포: 목은 고정(사용자 결정, §3-4). HMD 방향 → 허리 3축(IK), 손은 몸통과 같이. 목은 kp=kd=0 이 아니라 **홀드 게인으로 0 에 고정**해 보낸다(게인 0 이면 떠다닐 수 있음). **IK 가 쓰는 관절은 전부 명령해야** ghost 와 실기가 겹친다(허리를 IK 에 열고 명령은 안 보내면 0.22 rad 어긋남 실측).

### 1-3. 시각 기반 스케줄러 + dq — 설계 확정, 구현 필요
지금은 IK 해를 슬루(1 rad/s)로 따라가고 dq=0, tau=0 이다. 정책 청크(10 Hz 안팎)를 그대로 넣으면 100 ms 계단이 생기고 속도 프로파일이 데이터와 달라진다. `RobotCommand` 에 시각을 붙인 waypoint 버퍼를 두고 제어 스레드가 50 Hz 마다 "지금 시각의 목표"를 Cartesian 보간해 IK 를 푼다. 보간 미분을 dq 로 넣는다(MotorCmd 에 `dq, tau` 필드 있음). 슬루는 안전 한계로만 남긴다. HuMI 배포 클라이언트도 같은 구조(청크 → per-step 보간).

### 1-4. 팔 중력 보상 — 불필요(컨트롤러가 함)
팔을 앞으로 뻗은 홀드(run 3 CSV)에서 어깨 pitch 토크 −13.85 N·m 인데 명령−측정 처짐 0.006 rad(kp 121 만이면 0.114 rad). 팔꿈치 −7.55 N·m 에 0.015 rad. 즉 WALK_LOW 컨트롤러가 상체 중력을 보상한다. tau 피드포워드는 페이로드가 붙은 뒤 재측정 전까지 보류.

### 1-5. 캘리브레이션 — §4 에 절차. TCP 오프셋은 아직 미확정(피벗 캘리브레이션 필요).

### 1-6. 핸드 명령 경로 — 구조 확인, 송신 미검증
`rt/handcmd` = `HandCmd{header, vector<MotorCmd>}`(id 11–16 R / 21–26 L, q 0–1 정규화), `rt/handstate` = `HandState{header, vector<MotorState>, imu}`. ROS 메시지는 없고 네이티브 DDS 뿐(IDL 은 `igris-lerobot/messages/igris_c_msgs_generated.py` 에 이미 있음). LowCmd 는 네이티브 타입이 거부됐지만 핸드 노드는 별개 프로세스라 **sim(HandDummyNode, comm_mode=both) 에서 송신 수용 여부를 먼저 재야 한다.** RCV 핸드 URDF 는 손당 dof 관절 4개(cmc, mcp_thumb, mcp, dip)이고 SDK 는 6 id → 매핑표는 벤더 확인.

### 1-7. 정책 타깃 소스 — 소규모
`ZmqPoseSubscriber` 와 같은 `TrackerSample` 인터페이스로 정책 출력을 넣는 어댑터 + 1-3 의 스케줄러. `RealtimeIKSession` 이 소스를 추상화해 둬서 작다.

### 1-8. 데이터 기록기 — §6 스키마. 로봇이 없으므로 igris-lerobot 이 아니라 **수집 PC 의 독립 기록기**(Quest ZMQ + 카메라 + 온라인 IK 결과).

### 1-9. 실기 브리지 — 하드웨어 전까지 보류. 사전 점검 체크리스트(README) 그대로.

### 1-10. WALK_LOW 가라앉음 — 원인 미해결, 벤더 질문
외부 명령·cmd_vel 과 무관하게 1 분에 3~4 cm 씩 가속하며 내려가고 10 분이면 넘어진다(sim). 수집에는 영향 없음(로봇 없음). 배포에서 30 s 넘는 에피소드의 차단 요인. 실기도 그런지가 첫 하드웨어 런의 측정 항목. 벤더 질문: "LOW_LEVEL_WALK_MODE 에서 정지 시 base 높이가 유지되는가, idle 명령이 따로 있는가".

## 2. 아키텍처

```
[수집: 로봇 없음]                                  [배포: 로봇 WALK_LOW]
Quest HMD + 컨트롤러×2 (UMI형 그리퍼 장착)          손목캠×2 + lowstate(FK)
   │ ZMQ 30 Hz  head/left/right pose, trigger           │ 30 Hz 관측
   ▼                                                    ▼
세션 프레임 변환(§4-1) ──▶ 온라인 IK(viser ghost,     정책(청크: 3 keypoint pose + 그리퍼 2)
   │   도달성·잔차 피드백)                              │ 10 Hz 안팎
   ▼                                                    ▼
기록기(§6): keypoint·트리거·손목캠·IK q·잔차     waypoint 스케줄러(50 Hz 보간, dq)
                                                        ▼
                                              UpperBodyIK(neck ik, waist 한계) 50 Hz
                                                        ▼
                                              ArmController(19축 게인, 다리 kp0) → 브리지 게이트 → rt/lowcmd
                                                        + rt/handcmd(0–1)
```

## 3. keypoint 정의

### 3-1. 무엇을 (2026-09-03 정정: 세 번째 keypoint 는 head 가 아니라 torso)
- `torso`: 허리 3축 위의 `torso` 링크(URDF: pelvis → waist_pitch → waist_roll → waist_yaw → **torso**, 원점 pelvis 기준 (−0.05, 0, 0.066); 어깨는 torso + (0, ±0.171, 0.266), 목은 torso + (0, 0, 0.357)). HMD 는 이 링크의 센서다(목 고정이므로 머리 = torso + 상수). IK 에는 torso **방향만**(위치 가중치 0 — 사람 몸통 길이가 달라 위치는 쓰지 않고, 위치는 허리 기구학이 정한다). IK 모델에 `torso` tool frame 이 이미 있어(현재 yaw 힌트용) 가중치를 (0,0,0,1,1,1) 로 켜고 head 가중치를 0 으로 두면 된다. HuMI 의 root keypoint 에 대응하는 자리이며, 루트(pelvis)는 고정 프레임이라 keypoint 가 아니다.
  **구현(2026-09-03, bb4c683 + cbed27b)**: `IKConfig.third_keypoint="torso"` 기본(neck fixed 에서만; neck ik 면 "head"), `UpperBodyTargets.torso`(head 만 주면 목 lock 회전을 보정해 torso 로 변환, 왕복 오차 < 1e-6 rad), `forward()` 가 torso pose 반환, 모니터 세 번째 기즈모 = torso(가슴 높이, 방향만), CLI `--keypoint head|torso`, ZMQ `head/hmd` → torso 방향. sim 스모크: torso 타깃 yaw +30°(세계 z, 왼쪽) → 허리 조인트 −30.6° 추종(램프 중 0.029 rad, 홀드 0.003 rad), 복귀 0.0°. 165 passed.
  **viser-sim 재검증(torso keypoint, 영상 `sim_local/videos/waist_turn_torso_viser_sim.mp4`)**: 같은 시퀀스(나란히 → 오른쪽 60° → 팔 내림 → 왼쪽 60° → 복귀)를 torso 타깃으로 재실행. IK 실패 0/333, 손 오차 ≤ 7.9 mm(팔 뻗음)·≤ 2.2 mm(팔 내림), 허리 측정 +59.6° / −59.4°, IK−측정 허리 ≤ 0.014 rad, z 0.858~0.869, 트립 0. head keypoint 런(armsfwd4)과 동등 → 이 기준으로 캘리브레이션 고도화 진행.
- `left_tcp`, `right_tcp`: UMI 형 그리퍼의 TCP(두 손가락 끝 사이 중점, z 축 = 물체 방향, y 축 = 손가락 여닫는 방향). 컨트롤러 pose × 고정 오프셋(§4-2).
- `gripper_left/right`: 0(닫힘)–1(열림) 스칼라. 1차는 컨트롤러 트리거(연속값).
- HuMI 는 root(골반)+양손을 3 keypoint 로 쓰고 발까지 5 로 확장한다. 우리는 골반 대신 head 를 넣고 root 는 캘리브레이션으로 고정한다. 발·골반 이동은 범위 밖(서 있는 작업만).

### 3-2. 어느 프레임에
**중력 정렬 pelvis 프레임**(VLA 문서 P1.1 제안과 동일): 원점 = pelvis, z = 중력 반대, yaw = 정면, pitch/roll 제거. 로봇 pelvis 는 기립 시 지면 0.89 m. 사람 쪽은 세션 시작에 HMD 로 앵커를 잡아 `(HMD_x, HMD_y, 0.89 m)` 에 원점을 두고 yaw 만 HMD 에서 딴다. 이렇게 하면 **세계 높이(테이블·물체 높이)가 그대로 보존**되고 delta 표현이 필요 없다. 회전은 6D(rot6d) 로 학습.

### 3-3. 크기 차이를 어떻게 흡수하나
IGRIS-C 는 사람 크기다: pelvis 0.89 m, 어깨는 pelvis 위 0.33 m(지면 1.22 m), 어깨→hand_root 0.51 m. 사람(1.75 m)은 어깨 1.43 m, 팔 0.55~0.6 m. 어깨 기준 스케일링을 하면 테이블 접촉 높이가 깨지므로(계산: 0.75 m 테이블이 로봇에서 0.62 m 로 내려감) 스케일링하지 않고 **사람이 로봇 포락선 안에서 시연**한다. 수집 도구가 온라인 IK 로 ghost 를 띄우고 잔차 > 8 mm 또는 자기충돌이면 경고음을 낸다(HuMI 도 웹 뷰어로 같은 피드백을 준다). 도달성 포락선은 IK 샘플링으로 미리 만들어 뷰어에 반투명으로 그린다(VLA 문서 P2.2).

### 3-4. HMD 와 허리의 관계 — 목 고정, HMD 방향 = 몸통 방향 (2026-09-03 결정)

사용자 결정: **로봇 목은 고정**한다. 사람은 UMI 스타일로 시연할 때 **몸통과 팔을 한 덩어리로 허리 축에서 돌리고**, 로봇도 팔 관절은 유지한 채 허리로 돈다. 그러면 HMD 방향 = 몸통 방향이고 IK 는 head 방향 타깃을 허리 3축으로 실현한다. 손 타깃은 몸통과 같이 돌아 있으므로 팔 관절은 그대로가 정확한 해다.

IK 실측(neck fixed, 손은 몸통과 같이 회전, 팔은 작업 자세 shoulder −0.6/elbow −0.8, 100 회 수렴):

| 사람 동작 | 허리 yaw 한계 ±45°(현 기본) | 허리 yaw 한계 ±80° |
|---|---|---|
| 몸통 yaw 0.5 | 허리 0.50, 팔 변화 0.043 rad, 손 1.3 mm | 허리 0.49, 팔 0.107 rad |
| 몸통 yaw 1.0(57°) | **허리 0.77 에서 포화, 실패**(손 6.8 mm, 머리 13°, 팔 0.475 rad 비틀림) | 허리 0.99, 팔 0.085 rad, 손 2.4 mm |
| yaw 0.5 + 숙임 −0.3 | 허리 pitch −0.29(한계 −20° 안) | 동일 |
| yaw 0.5 + roll 0.2 | 허리 roll 0.14(=한계 ±8°), 팔이 나머지 보상 | 동일 |

결정:
- `neck_mode="fixed"`(현 기본) 유지. head 축 가중치도 기본(roll 포함) 유지 — roll 을 빼면 허리 roll 이 떠서 팔 변화가 오히려 커진다(0.043 → 0.111 rad).
- **허리 yaw IK 한계를 ±45° → ±80°** 로 넓힌다(URDF ±90°). 사람의 몸통 회전 범위를 덮어야 팔이 비틀리지 않는다. WALK_LOW 에서 큰 yaw 의 균형 여부는 아래 sim 실측 참조.
- pitch −20..+10°, roll ±8° 는 유지. 시연자는 몸통을 20° 넘게 숙이지 않는다(넘으면 팔이 보상해 자세가 달라짐).
- head 위치 가중치는 쓰지 않는다(목 고정이면 방향이 허리를 완전히 결정하고, 위치를 넣으면 몸통 길이 차이 때문에 충돌만 생긴다).
- 시연 규칙: **고개만 따로 돌리지 않는다**(HMD = 몸통). 기록기는 HMD yaw 변화와 양손 중점의 pelvis 축 회전을 비교해, HMD 만 돌고 손은 안 돈 프레임을 "neck-only" 로 표시한다(학습 필터용).
- 참고: URDF 축이 waist_yaw −z, neck_yaw +z 라 관절값 부호가 반대다.

**sim 실측 — WALK_LOW 에서 허리 yaw ±1.0 rad 스윕(2026-09-03)**: 팔을 작업 자세(shoulder −0.6, elbow −0.8)로 든 채 허리 yaw 0 → +1.0(1.5 s) → 홀드 3 s → −1.0(2 s) → 홀드 → 0. 허리 측정 +1.000 / −1.000 정확 추종(램프 중 지연 0.08~0.10 rad), 팔 관절 변화 0.001 rad, base z 0.866 → 0.863(평소 가라앉음), hip pitch −0.30~−0.41 로 walker 가 보상, 넘어짐 없음. 즉 ±57° 몸통 회전은 균형·추종 모두 문제없다.

**구현·데모(2026-09-03, 68e402b)**: IKConfig 기본 허리 한계를 SDK(URDF) 한계 −2° 로 확장(yaw ±88°, pitch −48..+14.5°, roll ±16°). 모니터 `--command-waist`(`ControlConfig(command_waist=True)`)로 허리 3축도 IK 해로 슬루 명령(게이트·STOP 포함). 데모 영상 `sim_local/videos/waist_turn_viser_sim.mp4`(나란히 3 s → 오른쪽 60° 2.5 s → 팔 내림 3 s → 왼쪽 60° 4 s → 복귀): IK 실패 0/358, 손 오차 ≤ 8.0 mm(팔 뻗은 구간)·≤ 0.9 mm(팔 내린 구간), 허리 측정 +59.6° / −59.4°, IK−측정 허리 ≤ 0.017 rad·팔 ≤ 0.10 rad(램프), z 0.858~0.868, 트립 0. 남은 것: IKConfig 가 URDF 한계를 넘는 값을 클램프하지 않음(후속), GMR 벤치마크의 실패율을 넓힌 허리로 재측정.

## 3-5. 외부 피드백 검토 — "참조를 pelvis 링크가 아니라 중력에 두자" (2026-09-03)

**피드백 요지**: (A) 로봇 pelvis 링크 `P` 는 walker 의 CoM 보상 때문에 부하와 상관된 기울기(bias)를 가지므로, torso/EE 타깃의 참조는 pelvis IMU 로 얻는 중력 정렬 프레임 `G` 여야 하고 실행 직전에 `R^P = (R^G_P(IMU_now))ᵀ R^G` 로 되돌려 IK 에 넣는다. 사람 쪽 라벨은 Quest 월드가 이미 중력 정렬이라 pitch/roll 은 중력 기준이고 yaw 만 dock(stance frame `S`)에서 온다. (B) 액션 표현은 관측 시각 t 의 chest-cam 프레임 `C_t` 상대 델타(`T^{C_t}_E(t+k)`, `ΔR_k`), 절대 torso 자세 `R^G_C(t)` 는 입력·QA 용. (C) torso 위치는 IK 타깃에서 제외(우리와 동일).

**sim 실측(armsfwd5.npz, base 쿼터니언)** — 피드백의 전제 확인:

| 구간 | pelvis roll | pelvis pitch | pelvis yaw |
|---|---|---|---|
| HIGH 스탠바이 | +0.98° | +2.86° | −7.1° |
| 팔 앞으로 홀드 | +1.35° | −0.11° | −9.5° |
| 오른쪽 60° 홀드(팔 앞) | −0.87° | −0.96° | −11.5° |
| 팔 내리고 오른쪽 홀드 | +0.38° | +1.31° | −3.5° |
| 왼쪽 60° 홀드(팔 내림) | +1.12° | **+6.10°** | −2.5° |
| 복귀 | +0.86° | +5.77° | −3.7° |

pitch 가 −1.0 ~ +6.1°(7° 폭), roll ±1.7°, 부하·자세와 상관. 0.5 m 도달에서 6° ≈ 5 cm. 피드백의 1~3° 보다 크다. **결론: (A) 는 채택해야 한다.** 추가로 pelvis yaw 도 런 중 9° 흘렀다(walker 의 발 회전). IMU 로는 yaw 를 못 잡으므로 `G` 의 yaw = pelvis yaw 로 두고, 세계 기준 절대 위치가 아니라 관측 프레임 상대 표현((B))이 yaw 드리프트에도 강하다.

**현 설계와의 차이·유불리**

| 항목 | 현 설계 | 피드백 | 판단 |
|---|---|---|---|
| 로봇 참조 | pelvis 링크 `P`(IK 루트) 그대로 | `G` = IMU 로 중력 정렬한 `P`(yaw 는 `P`) → 실행 직전 `P` 로 되돌림 | 채택. IK 루트는 그대로 두고 타깃만 회전(행렬곱 1회). 사람 라벨과의 비대칭 제거, 부하 bias 제거. 비용: 브리지 상태에 IMU 쿼터니언 추가(LowState.imu_state 에 quaternion/rpy 있음, 현재 미전달), 모니터 상태에 `R^G_P` 노출 |
| 사람 참조 | 세션 프레임(Quest 바닥, yaw = HMD 앵커) | 동일(중력) + yaw 는 dock | 동일. dock(물리 지그)이 있으면 yaw 재현성이 HMD 앵커보다 좋다 — 하드웨어 생기면 채택 |
| torso 채널 | `R_torso = (R_hmd R_hmd0⁻¹) R_torso0`, pelvis 기준 절대 | 관측 시각 대비 델타 `ΔR_k` + 절대 `R^G_C(t)` 는 입력 | 학습 표현의 문제. 기록은 절대(`G` 기준)로 남기면 델타는 오프라인에서 만들 수 있다 |
| EE 채널 | 세션 프레임 절대 pose | `C_t` 상대 pose | 상대 표현은 앵커·yaw 드리프트에 무관하고 관측(카메라) 프레임과 일치. 대신 `C` 를 사람·로봇에 동일하게 정의해야 함(§ 아래) |
| chest cam `C` | 없음(손목캠 2 + 로봇 head stereo) | 액션 프레임 = chest-cam | 목 고정이면 로봇 head stereo = torso 고정 프레임이라 `C` 로 쓸 수 있다. 사람은 HMD 카메라가 아니라 **몸통에 고정한 카메라**가 필요(HMD 는 고개만 돌리면 깨짐) |
| 실행 중 보상 | 없음 | chunk 실행 중 pelvis 가 기울면 허리가 반대로 보상해 chest 가 중력 자세 유지 | 채택하되 sim 에서 walker 와의 상호작용(진동) 검사 |
| torso 위치 | 가중치 0 | 동일 | 일치 |
| EE 정의 | 손목(우리 결정) | TCP | 표기 차이. 손목 결정 유지 |

**적용 제안(순서)**: ① 브리지 상태에 `imu_quat`(pelvis→중력) 추가 → 모니터·실행기가 `R^G_P` 보유. ② 실행기: 타깃(torso 방향·EE)을 `G` 에서 받아 `R^P = (R^G_P)ᵀ R^G` 로 변환해 IK 투입(옵션 플래그, 기본 on). ③ sim 검증: 팔 앞으로 뻗어 pelvis 를 기울인 상태에서 chest 가 중력 수평을 유지하는지, walker 와 진동이 없는지. ④ 데이터 스키마: 절대(`G`)와 `C_t` 상대를 둘 다 저장(상대는 절대에서 파생 가능), 액션 표현은 학습 때 결정. ⑤ chest-cam 프레임 `C` 정의: 로봇 = head stereo(torso 고정), 사람 = 몸통 고정 카메라 — 하드웨어 결정 필요.

**결정(2026-09-03, 사용자)**: ①②③ 진행. 사람 쪽 chest-cam 은 **조끼형 chest mount** 로 몸통에 고정하고, 로봇 카메라(torso 고정 head stereo) 와 최대한 같은 상대 위치가 되도록 사용자마다 마운트 위치를 조절한다 → 캘리브레이션 항목에 "chest-cam ↔ torso 링크 외부 파라미터(사용자별 1회)" 추가.

**IMU 규약(sim 실측 + 벤더 코드)**: `LowState.imu_state.quaternion` 은 wxyz, IMU 사이트(base_link 에 y 축 +90° 장착, MJCF `base_link_imu_site quat=(0.7071, 0, 0.7071, 0)`)의 세계 자세. 벤더 `state_handler.cpp:36` 은 `R_base = R_imu · R_y(−π/2)` 로 되돌린 뒤 projected gravity 를 만든다. sim 표본 `q_imu=(−0.537, 0.488, −0.523, −0.448)` → `g_P=(0.022, 0.056, −0.998)`, base_odom 과 0.01 이내 일치. `rpy` 필드는 sim 에서 무의미.

**구현·sim 검증(2026-09-03, 75ee334)**: 브리지 상태에 `imu_quat/imu_gyro/imu_acc` 추가, `realtime/gravity.py`(`base_rotation_from_imu`, `tilt_rotation`, `targets_gravity_to_pelvis/…_to_gravity`, `pelvis_tilt_deg`), 모니터 `gravity_align=True` 기본(`--no-gravity-align`): 기즈모는 G 좌표, solve 직전 최신 IMU 로 P 로 회전, viser 는 `/igris/pelvis` 자식 프레임에 실제 기울기를 실어 그림, 패널에 pelvis tilt 표시, CSV 끝에 imu 4열. 176 passed.
검증(팔을 앞으로 뻗어 walker 가 pelvis 를 기울이게 하고 G 타깃을 고정, 스크립트 `~/.claude/jobs/c644ff6f/tmp/gravity_verify.py`):

| | pelvis pitch(홀드) | torso 세계 pitch: 시작 → 홀드 | 손목 세계 z 오차(홀드) | 허리 명령 std | 트립 |
|---|---|---|---|---|---|
| align OFF | +4.6±1.4° | +2.5° → **+8.0±1.1°** (5.5° 드리프트) | **−23 mm** | 0.65° | 0 |
| align ON | +3.0±1.2° | +3.4° → +4.2±1.5° (목표 +3.4°, 팔 올리는 순간 −4° 과도 후 복귀) | **−4 mm** | 1.58° | 0 |

즉 보상이 작동하고(torso 5.5° → ~1°, 손 높이 23 → 4 mm) walker 와의 발산·진동은 없다(허리 명령 활동은 2.4배 증가, 팔을 빨리 올릴 때 1 s 과도). yaw 는 보정하지 않는다(pelvis yaw = G 의 yaw).

**데모 영상·설명 페이지**: 중력 정렬 버전 viser-sim 영상 `sim_local/videos/waist_turn_gravity_viser_sim.mp4`(나란히 → ±60° 회전, IK 실패 0/227, 손 오차 ≤ 8.0 mm, 허리 오차 ≤ 0.020 rad, pelvis tilt 0.4~4.4°, 트립 0). 변경점·프레임·IK 파이프라인·viser 동기화 구조를 정리한 아티팩트: https://claude.ai/code/artifact/70078424-463e-4c93-88bf-c7c457e8c8bb (템플릿 `~/.claude/jobs/c644ff6f/tmp/artifact/gravity_ik_template.html`).

**유보/반론**: "비용은 없다" 는 거의 맞지만 세 가지가 남는다 — 실기 IMU 자세의 드리프트·지연(벤더 필터 품질), 보상 루프와 walker 균형의 상호작용(sim 으로 확인), yaw 는 여전히 무참조(상대 표현으로 흡수).

## 4. 캘리브레이션 절차 (구체안, 2026-09-03)

### 4-0. 기준은 "로봇 pelvis 프레임"이고, 사람 쪽은 두 컨트롤러로 잡는다
- 로봇 기준: IK 루트 = `pelvis` 링크 원점(URDF `base_link` 와 동일). x 앞, y 왼쪽, z 위. 기립 home 자세에서 지면 위 **0.891 m**, 양 고관절이 원점에서 (−0.012, ±0.090, −0.140), 어깨가 원점 위 0.33 m. 로봇은 바닥 마커 위에 pelvis 를 두고 +x 를 작업 방향으로 세운다. 발·머리·가슴이 아니라 **pelvis 원점이 마커 위, pelvis x 축이 정면**이다.
- 사람 기준: 골반 트래커가 없으므로 **양손 컨트롤러(TCP)로 원점 xy 와 yaw 를, 바닥으로 z 를** 잡는다. HMD 는 yaw 교차 검증과 head 방향의 기준 자세로만 쓴다. 머리 위치로 골반을 추정하면 HMD 가 머리 중심보다 8~10 cm 앞에 있는 것과 사람마다 다른 목 길이 때문에 오차가 크다.
- 세션 프레임 정의: 원점 = (양손 TCP 중점 xy, 바닥 + 0.891 m), z = 중력 반대(Quest 바닥 프레임이 이미 중력 정렬), x = 정면(양손을 잇는 벡터에 수직, HMD yaw 와 일치 확인). 이 프레임의 좌표가 곧 로봇 pelvis 프레임 좌표다. 스케일링 없음.

### 4-0-1. 앵커는 HMD 로 잡되, 잡은 뒤에는 고정한다 (2026-09-03 결정)

사용자 제안대로 세션 프레임(가상 pelvis)은 **HMD 로 정의**한다: `origin = (HMD_x − d·x̂, HMD_y − d·ŷ_fwd, 0.86)`, `yaw = HMD yaw`, z 는 바닥 위 **pelvis 기립 높이 상수**(sim 0.865, 실기 값으로 교체, 캘리브레이션 JSON 에 저장). `d` 는 똑바로 섰을 때 HMD 가 골반보다 앞에 있는 수평 거리(≈ 0.10 m, 시연자당 1회: 팔을 내린 자세에서 양손 중점과 HMD 의 x 차로 잰다). 양손 중점 방식(4-3-2)은 이 `d` 를 재는 교차 검증으로만 쓴다.

**앵커는 캘리브레이션 순간에 한 번 잡고 에피소드 동안 고정한다.** HMD 를 계속 따라가게 하면 두 신호가 사라진다:
- 몸통을 60° 돌리면 HMD yaw 도 60° 돌아 프레임이 같이 돌고, 프레임 안에서 손·머리는 제자리 → 로봇 허리가 돌지 않는다(§3-4 요구와 정면 충돌).
- 앞으로 숙이면 HMD 가 30 cm 앞으로 가며 프레임 원점이 따라가 손이 30 cm 뒤로 물러난 것으로 기록된다 → 로봇은 숙이는 대신 손을 당긴다.

시연자 편의는 앵커를 "언제든 다시 잡을 수 있게" 해서 얻는다: 컨트롤러 버튼 길게 누르기 = 재앵커, 그리고 에피소드 시작 전 **자동 재앵커**(양손이 내려가 있고 HMD 가 수평이며 1.5 s 정지하면 그 순간 HMD 로 앵커 갱신, 기록기에 `anchor_reset` 이벤트). 그래서 바닥 마커에 정확히 서지 않아도 되고 에피소드 사이에 자리를 옮겨도 된다. 작업대와의 상대 위치만 유지하면 된다(작업대 기준 좌표가 필요하면 작업대에 마커를 두고 앵커 시 HMD 로 한 번 보는 절차를 추가).

### 4-1. Quest 퍼블리셔 계약 (앱 쪽에서 해 줄 것)
1. **원시 트래킹 좌표계로 보낸다.** 앱에서 "pelvis 상대" 같은 변환을 하지 말 것. 캘리브레이션은 PC 에서 한다(0902 실측에서 앱 변환이 축을 뒤섞어 손이 +y, 머리가 −x 를 보는 스트림이 왔다).
2. 좌표 변환은 하나만: Unity(왼손, y 위) → 로봇(오른손, z 위). 위치 `(x_r, y_r, z_r) = (z_u, −x_u, y_u)`, 쿼터니언은 같은 축 치환 + 손잡이 반전(`q_r = (w, −z_u... )` 식으로 하지 말고 회전행렬을 치환한 뒤 다시 쿼터니언으로). 바닥 = z 0(가디언 floor level). 세션 중 자동 리센터 금지, 리센터가 일어나면 `recentered=true` 플래그 1 프레임.
3. 컨트롤러 pose 는 OpenXR **grip pose** 로 통일(aim pose 아님)하고 필드명에 명시. 좌우는 물리 손 그대로(JSON left = 왼손), 교차 매핑은 퍼블리셔가 고친다. 왼손 EE 프레임이 자기 z축 180° 돌아 오는 건 우리 쪽 `--hand-mapping left-z180` 이 흡수하지만 기본은 회전 없음.
4. 필드: `seq, t_capture, hmd{pos,quat}, left{pos,quat,trigger,grip}, right{...}, tracking_ok{hmd,left,right}` — 트래킹 상실 프레임은 버리지 말고 플래그로 보낸다(기록 필터용). 30 Hz 이상, xyzw 쿼터니언.

### 4-2. TCP 오프셋 (그리퍼 1대당 1회, 30분)
- 대상: 컨트롤러 grip 프레임 → UMI 형 그리퍼 TCP(손가락 끝 사이 중점). 회전은 CAD 로 확정(TCP 축 규약: **z = 손가락 방향(물체 쪽), x = 손가락 여닫는 방향(엄지↔검지), y = z × x**), 위치는 피벗 캘리브레이션으로 잰다.
- 피벗: TCP 끝을 바닥 마커의 핀에 댄 채 손을 6 방향 이상으로 굴리며 40~60 프레임 기록 → `p_pin = R_i·t + p_i` 최소자승으로 `t`(grip→TCP 위치). 잔차 RMS < 3 mm 면 합격. 좌우 그리퍼 따로.
- 로봇 쪽 대응: `hand_root` 프레임의 **+z 가 손가락 방향**이다(URDF 에서 손가락 끝 링크가 hand_root 기준 (0, 0, 0.14~0.17)). 로봇 TCP = `hand_root` 에서 z 로 `d_tcp` 만큼(핀치 자세에서 엄지·검지 끝 사이 중점까지, 실측 초기값 0.15 m) 이동 + 축을 위 규약에 맞춘 고정 회전. 이것이 `--tcp-offset` 이고, 모델 출력(TCP pose) → `T_hand_root = T_tcp · T_hand_root→tcp⁻¹` 로 IK 타깃을 만든다. 핀치 자세는 handcmd 로 고정해 두고 잰다.

### 4-3. 세션 캘리브레이션 (매 세션, 1분)
1. **준비**: 바닥에 마커(십자 테이프). 마커 앞 작업대는 로봇 쪽과 같은 배치로(마커 기준 거리·높이를 자로 재서 기록). 사람은 마커 위에 서서 +x(작업대)를 본다. HMD 를 쓰고 가디언 바닥이 실제 바닥과 맞는지 확인.
2. **Home 자세 5 s(150 프레임)**: 팔을 내리고 그리퍼를 자연스럽게 쥔 채 정지. 도구가 계산: 원점 xy = 양손 TCP 중점의 평균, y 축 = (왼손 − 오른손) 단위벡터의 수평 성분, x = y × z. HMD yaw 와 비교해 8° 넘게 어긋나면 다시. 이 순간의 HMD 자세 `R_hmd0` 를 head 기준으로 저장(로봇 head home 자세 `R_head0` 에 대응).
3. **앞으로 나란히 5 s**: 양손 TCP 를 어깨 높이·정면으로. 도구가 어깨 위치·팔 길이(TCP 까지)·어깨 폭을 역산해 로봇(어깨 z +0.33 m, 팔 0.51 m + d_tcp, 폭 0.34 m)과의 비율을 표시. 팔 비율 > 1.25 면 작업 범위를 좁힌다. 같은 프레임을 IK 에 넣어 잔차·자기충돌을 보고 통과 여부 표시.
4. **T-pose 5 s**: 양손 벡터가 x 에 수직인지(yaw 재확인, > 5° 면 2 번부터), 어깨 폭 재확인, TCP 축 규약 확인(팔을 옆으로 뻗고 손바닥 아래면 TCP z = ±y, x = −z 이어야 함 — 아니면 4-2 의 회전이 틀린 것).
5. **검증 점 터치**: 마커 기준 좌표를 아는 고정점(예: 작업대 모서리 핀, 마커에서 (0.45, 0.20, 0.75 m) 처럼 자로 잰 곳)에 TCP 를 댄다. 도구가 세션 프레임 TCP 좌표를 표시. 오차 < 2 cm 면 합격(그리퍼 오프셋 + 세션 프레임의 종단 검증).
6. **저장**: `calib_<session>.json` = {origin_xy, yaw, z_origin 0.891, R_hmd0, T_grip→tcp L/R, 사람 지표(팔 길이·어깨 폭·HMD 높이), 검증점 오차, 시각}. 에피소드마다 이 파일을 참조. HMD 를 벗었거나 `recentered` 플래그가 오면 2 번부터 다시.

### 4-4. 런타임 매핑 (수집 뷰어와 배포에서 동일)
- 손: `T_tcp(세션) = T_session⁻¹ · T_grip(트래킹) · T_grip→tcp` → 그대로 IK 손 타깃(hand_root 로 변환). 위치·방향 모두 절대.
- torso(HMD 로 캘리브레이션): 위치는 쓰지 않고 방향만. `R_torso_target = (R_hmd · R_hmd0⁻¹)_session · R_torso0` — 똑바로 선 캘리브레이션 자세의 HMD 방향 `R_hmd0` 를 로봇 torso home 방향 `R_torso0`(pelvis 프레임에서 항등) 에 대응시키고, 이후 HMD 회전 변화량을 곱한다. HMD 축 규약을 몰라도 되고 앉은키·목 길이 차이도 무관. roll 포함(허리 roll ±16°).
- 그리퍼: `trigger`(0~1) → 기록. 배포에서는 `handcmd q` 로 열림/닫힘 1축 매핑(실기 2점 캘리브레이션).
- 사람의 골반이 로봇보다 높아도(0.95~1.0 m) 원점을 바닥 + 0.891 m 로 두므로 **작업대·물체 높이는 세계 좌표 그대로 보존**된다. 대신 사람 어깨가 로봇보다 ~0.2 m 높아서 낮은 물체는 로봇이 더 팔을 뻗어야 한다 — 3 번의 IK 검사가 이걸 잡는다.

### 4-5. 로봇 쪽 대응 절차 (배포 전 1회)
1. 로봇을 마커 위에 세우고(pelvis 투영 = 마커, x = 정면) 작업대를 같은 배치로.
2. 검증 점: 모니터로 TCP 를 4-3-5 의 고정점으로 보내 실제 TCP 가 닿는지 자로 확인. 오차 > 2 cm 면 `d_tcp`/회전 또는 로봇 세움 위치를 조정.
3. WALK_LOW 에서 골반이 기울면 lowstate IMU 자세로 타깃을 한 번 회전시켜 중력 정렬을 유지(옵션, sim 은 기울기 작음).

### 4-6. 카메라·시각
- 손목 카메라는 사람 그리퍼와 로봇 `rcv_wrist_{left,right}` 에서 **TCP 기준 같은 위치·방향**에. 로봇 손목캠의 TCP 대비 pose 를 CAD/체커보드로 구해 사람 그리퍼 마운트를 맞춘다(벤더 질문 §8).
- 시각: `t_capture`(HMD 시계)와 PC 수신 시각의 오프셋을 세션 시작에 추정(선형 회귀 30 s), 카메라는 PC 시계. GoPro 면 UMI QR 타임코드.

## 5. 배포 실행 계층 (변경점)

- `ControlConfig` 에 명령 축 = 허리 3 + 팔 14 + 목 2, 다리는 q=측정·kp=kd=0.
- `TargetScheduler`: `(t_abs, head, left, right, grip)` waypoint 버퍼. 50 Hz 틱에서 pos 선형·rot slerp 보간, 버퍼가 비면 마지막 waypoint 홀드. 보간 미분을 관절 속도 dq 로 변환해 lowcmd 에 넣는다(IK 야코비안 또는 연속 두 해의 차분).
- IK: `neck_mode="fixed"`, waist yaw 한계 ±80°(pitch/roll 유지), `rest_weight` 등 튜닝값 불변. IK 는 50 Hz, 정책은 별도 스레드.
- 게이트: 기존(추종 오차 0.5 rad, 잔차 30 프레임, 자기충돌, 상태 끊김) + keypoint 작업공간 상자 + 속도 한계.
- WALK_LOW 창: 30 s 넘는 에피소드는 실기 가라앉음 확인 전까지 보류.

## 6. 데이터 스키마(LeRobot v3, 30 Hz)

| feature | 내용 |
|---|---|
| `observation.images.wrist_left/right` | 480×640 JPEG, TCP 기준 외부 파라미터 §4-4 |
| `observation.state` | head pose(3+6D), left/right TCP pose(3+6D)×2, gripper×2 — 세션 프레임 |
| `observation.robot_ik` | 온라인 IK q(19축), 잔차 mm, collision_free, 로봇 FK TCP pose(로봇이 실제 도달할 값) |
| `action` | 다음 스텝의 head/left/right pose + gripper×2(청크는 학습 시 구성) |
| meta | 세션 앵커(HMD pose), TCP 오프셋, 카메라 외부 파라미터, 시연자 팔 길이 비율, 지연 실측값 |

`observation.robot_ik` 를 남기는 이유: 학습 시 "사람 keypoint" 와 "로봇이 도달 가능한 keypoint" 중 무엇을 액션으로 쓸지 나중에 고를 수 있고(HuMI 는 오프라인 IK 로 재계산), 도달 불가 프레임을 필터할 수 있다.

## 7. 다음 작업(순서·크기)

1. 수집 도구 v0(중): Quest ZMQ 구독기(있음) + 세션 캘리브레이션(§4-1) + 온라인 IK ghost·경고(모니터 재사용) + 기록기(§6, 카메라 제외). 로봇 불필요. **바로 시작 가능.**
2. 핸드 경로 sim 검증(소): 네이티브 DDS HandCmd 송신 → HandDummyNode 수용 여부.
3. 명령 계약 반영(소): ArmController 를 19축+다리 kp0 로, `neck_mode="ik"` 기본 검토, README·spec 갱신.
4. TargetScheduler + dq(중): 1-3. 테스트는 FakeRobot 로 계단 vs 보간 추종 비교.
5. TCP 오프셋·카메라 마운트(하드웨어, 중): 그리퍼 제작 뒤 §4-2·4-4.
6. 실기 첫 런(중): 브리지 pixi, WALK_LOW 가라앉음 실측, 팔 추종.
7. 정책 어댑터(소): 1-7.

## 8. 벤더에 물을 것
- WALK_LOW 정지 시 base 높이 유지 여부, idle 명령 유무(1-10).
- HandCmd 6 id ↔ RCV 핸드 4 dof 매핑, 네이티브 DDS 수용 여부(1-6).
- 손목 카메라의 TCP 대비 pose(CAD 값) — 4-4.
- WALK_LOW 에서 허리·목 명령이 실기에서도 허용되는지(sim 은 허용).
