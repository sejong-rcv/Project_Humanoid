# S0: 얼린 G1 MotionBricks 플래너 + 출력 코덱 Φ → 기존 IGRIS-C 트래커 (설계)

- 날짜: 2026-08-26
- 상태: 설계 승인 대기. 상위 전략 `2026-08-25-sonic-codec-transfer-igris-c-strategy.md` 4.1 의 S0 구체화.
- 결정(사용자): 범위 = **B** — 스크립트 명령 시퀀스로 게이트 통과 + 키보드 인터랙티브 조종. 보행은 가능하다는 전제. 학습 0.
- 기준 모델: pelvis-base (`igris_c_rcv_hand_pelvis.urdf`, GMR MJCF `igris_c_v2_pelvis.xml`). 트래커: sim_local 의 `student_130.onnx`(torso 규약).

## 1. 확인된 사실 (설계 근거)

| 사실 | 근거 |
|---|---|
| 상류 플래너는 운용 중 컨텍스트를 **자기 모션 시퀀스**에서 뽑는다(`gen_frame+2` 부터 30 Hz 4 샘플, 루트 quat/pos·관절). 로봇 상태는 초기화 때 관절 29 만 쓰고 위치 (0,0,0.7887)·yaw 0 은 정준값 | `gear_sonic_deploy/.../localmotion_kplanner.hpp:591-668` |
| 재계획 규칙: 모드/헤딩/높이 변경 시 항상; 비정적 모드는 속도·방향 변경 또는 주기 타이머(달리기 0.1 s, 기기 0.2 s, 그 외 1.0 s, 속도≠0 일 때); 새 플랜은 8 프레임 크로스페이드; 30→50 Hz 리샘플(pos 선형·quat slerp·속도 유한차분) | `docs/source/references/planner_onnx.md` "Deployment Integration" |
| 플래너 ONNX(V2) 계약: 입력 `context_mujoco_qpos[1,4,36]`(월드 프레임, G1 MuJoCo 트리 순서 29), `target_vel`(≤0 = 모드 기본), `mode`(0–26), `movement_direction[1,3]`, `facing_direction[1,3]`, `height`(<0 비활성), `random_seed`, `has_specific_target[1,1]`, `specific_target_positions[1,4,3]`, `specific_target_headings[1,4]`, `allowed_pred_num_tokens[1,11]`; 출력 `mujoco_qpos[1,N,36]`, `num_pred_frames`(24–64) | 같은 문서 |
| `student_130` 관측은 `motion_root_state`(로봇·레퍼런스 **양쪽 yaw 제거** 후 상대 회전 6D), `motion_body_pos`(앵커 로컬 14 바디), `motion_anchor_height`, 앵커 바디프레임 선/각속도, 관절 pos/vel — 레퍼런스 월드 xy·yaw 미사용 | `igris_c_gmt_public/config/obs.yaml:22-28`, `include/utils/obs_functions.h:339-363` |
| ROS 페이로드 필수 필드: `dof_pos`(31, SDK 순서), `dof_vel`, `keybody_pos_local`, `link_body_list`, `root_pos`, `root_rot`(wxyz), `root_vel`, `root_angvel`(월드) ; 14 관측 바디 = `base_link, Left_Hand, Right_Hand, Link_Ankle_Roll_*, Link_Elbow_Pitch_*, Link_Shoulder_Pitch_*, Link_Knee_Pitch_*, Link_Hip_Pitch_*, Link_Neck_Pitch`(이름 선택, 누락·중복 시 실패) | `igris_c_gmt_public/README.md`, `src/motion/ros_receiver.cpp:315`, `include/utils/obs_functions.h:23-38` |
| 컨테이너의 `redis_to_ros2_bridge.py` 는 Redis `action_retarget_frame_{robot}` 의 프레임 dict 를 그대로 `/gmr/teleop/retarget_frame` 으로 중계; 생산자는 `Twist2RedisPublisher(host, robot).publish_action(..., qpos=, retarget_frame=)` | `retargeting/GMR/scripts/redis_to_ros2_bridge.py:143-160,268-278`, `general_motion_retargeting/utils/twist2_redis.py:112-136` |
| 페이로드 조립 선례: `gmr_pkl_pub.py`(AMASS pkl → dof 29→31 이름 매핑·목 0 패딩, root_rot xyzw→wxyz, 속도 유한차분, `local_body_pos`→`keybody_pos_local`) | `sim_local/tools/gmr_pkl_pub.py` |
| torso 모델 ↔ pelvis 모델 바디 대응: 옛 `base_link`(몸통) ≡ 새 `Link_Waist_Yaw`; 사지 `Link_*` 프레임 4 mm 이내 동일 | pelvis 설계 스펙, `retargeting/tests/test_pelvis_model.py` |
| 허리 체인: IGRIS-C 골반→WP(`0 −1 0`)→WR(`−1 0 0`)→WY(`0 0 −1`)→몸통, G1 골반→WY(`+z`)→WR(`+x`)→WP(`+y`)→몸통 | 전략 spec 3.1 |
| 리타게팅 샤드는 `--src_folder` 아래 npz 를 재귀 열거, `--robot` 임의; 첫 프레임 재시작은 `process_file(..., first_frame_restarts=N)` 에 있으나 샤드 CLI 에는 없음 | `retargeting/retarget_shard.py:60-101`, `GMR/scripts/smplx_to_robot_dataset.py:111-140` |

## 2. 구조

```
[키보드 | --script]  intent = (mode, speed_igris, move_dir, face_dir, height_igris)
        │  v_g1 = speed_igris / s ;  h_g1 = (height_igris − β)/α
        ▼
planner 스레드(10 Hz): 컨텍스트 = 서빙 버퍼(G1 공간) gen_frame+2 부터 30 Hz 4 샘플 → planner_sonic.onnx → G1 qpos[N,36]
        ▼  30→50 Hz 리샘플, 8 프레임 블렌드 → 서빙 버퍼 갱신 (G1 공간, 50 Hz)
serve 루프(50 Hz): 프레임 → Φ_dec → IGRIS-C qpos(골반 루트 + 29) → igris_c_v2_pelvis.xml FK → torso 규약 페이로드 → Redis
        ▼
(컨테이너, 무수정) redis_to_ros2_bridge.py → /gmr/teleop/retarget_frame → igris_c_gmt_public + student_130 → LowCmd
```

- **플래너 루프는 끝까지 G1 공간.** Φ_enc 는 루프에 없다(1 절 첫 행). 초기 컨텍스트 = G1 기립 기본자세(`gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_sonic_model12.yaml` `DEFAULT_DOF_ANGLES`: hip_pitch −0.1, knee 0.3, ankle_pitch −0.2, 나머지 0; 골반 z = 상류 `default_height` 0.78874, yaw 0) 4 프레임 복제 — 상류의 "로봇 현재 관절" 대신 정준값. 후속 옵션 `--init-from-robot`(23 관절 역아핀 1회)은 범위 밖.
- 헤딩·위치: 플래너 월드는 자기 프레임(초기 yaw 0). 트래커가 yaw·xy 를 관측하지 않으므로 정렬 불필요(회전은 앵커 각속도로 전달).
- 실행 위치: 호스트 `gmr` conda env(mujoco·redis-py 사용 중) + `onnxruntime-gpu`(CUDA EP, 4090). 컨테이너는 `start_gmr_bridge.sh` 그대로.

## 3. 계수표 `retargeting/phi/phi_igris.json`

### 3.1 페어 코퍼스 (`retargeting/tools/pair_corpus.py`)
1. 선정: `retargeting/qc/segments.jsonl` 통과 AMASS clip 중 CMU·ACCAD 의 보행/회전/스쿼트 60 개(이름 패턴 + 루트 xy 경로길이 > 1 m 우선, 정지·바닥 동작 제외). 목록은 `retargeting/phi/pair_clips.txt` 로 고정.
2. 심링크 폴더 `retargeting/phi/src/` 에 npz 모음 → `retarget_shard.py --robot robros_igris_c_v2_pelvis --tgt_folder phi/igris` 와 `--robot g1_29dof_with_hand --restarts 16 --tgt_folder phi/g1`(샤드 병렬은 기존 스크립트 방식).
3. 정합 검사: 두 pkl 의 프레임 수·fps(50) 일치, `dof_pos` 폭 29 / 43, 루트 점프(프레임 간 > 0.2 m) 0.

### 3.2 적합 (`retargeting/tools/phi_fit.py`)
- 관절: 정책 23 을 이름으로 G1 에 대응(전략 spec 3.2 표). 허리 3 제외한 20 관절에 프레임 전체 최소제곱 `q_igris = a·q_g1 + b`, R² 기록. 팔꿈치는 부호 반전이 적합으로 나와야 함(검증 항목).
- 허리 3: **닫힌형** — G1 `R = R_z(q_WY)R_x(q_WR)R_y(q_WP)` 에서 IGRIS-C `R = R_y(−q'_WP)R_x(−q'_WR)R_z(−q'_WY)` 의 Euler 재추출(y-x-z 순, 부호 반전). 페어에서 잔차 RMS 를 아핀과 비교해 기록(닫힌형 채택, 아핀은 참고).
- 루트: `s` = 보행 clip 골반 xy 경로길이비(IGRIS/G1) 중앙값; `z_igris = α·z_g1 + β` 최소제곱(전 프레임). 발 높이 통계(부유)는 기록만, 보정하지 않음.
- 게이트: 팔 4 관절 R² ≥ 0.95, 관절 상관 < 0.9 인 clip 은 분기 플립으로 제외 후 재적합, 제외 목록 기록.
- 출력: `{"format":"igris-phi/1", "joints":[{"igris","g1","a","b","r2"}], "waist":{"mode":"closed_form","affine_ref":[...]}, "root":{"s_xy","z_a","z_b"}, "intent":{"v_scale":1/s_xy}, "wrists":"keyframe_default", "fit_report":{...}, "sha256_of_tables"}`.

## 4. 브릿지 (`sim_local/tools/planner_bridge.py`)

| 부분 | 내용 |
|---|---|
| 플래너 | onnxruntime 세션(CUDA EP, intra-op 1). V2 11 입력 조립. `allowed_pred_num_tokens` 전부 1, `random_seed` 고정(스크립트 재현성). 모드 표는 상류 V2(0–26) 그대로 |
| 재계획 | 1 절 규칙 그대로. `gen_frame = current + 2`. 새 플랜 도착 시 8 프레임 선형/slerp 블렌드 |
| 서빙 버퍼 | G1 공간 50 Hz 프레임: root p(3), quat wxyz(4), 관절 29(MuJoCo 순서). 끝에 도달하면 마지막 프레임 유지 |
| Φ_dec | 관절: `phi_igris.json` 아핀 + 허리 닫힌형, 손목 6 = `igris_c_v2_pelvis.xml` keyframe 기본, 목 0. 루트: `p_xy·s`, `α·z+β`, quat 통과. 클리핑 없음(감사만) |
| FK·페이로드 | `mujoco.mj_kinematics`(pelvis MJCF, qpos = 골반 루트 7 + 29 pelvis-MJCF 순서). 앵커 = `Link_Waist_Yaw`. `link_body_list` = 14 관측 바디(옛 이름, `base_link` ← `Link_Waist_Yaw` 포즈), `keybody_pos_local = R_aᵀ(p_b − p_a)`. `dof_pos` 31 SDK 순서(이름 매핑), `dof_vel`·`root_vel`·`root_angvel` 50 Hz 유한차분(월드), `root_pos/root_rot/root_height` = 앵커 |
| 발행 | `Twist2RedisPublisher(host, "robros_igris_c_v2").publish_action(body, hand_left, hand_right, neck=None, qpos=[root7+dof31], retarget_frame=payload)` 50 Hz — `body/hand_*` 는 필수 위치 인자라 빈 배열 더미. 컨테이너 브릿지는 `start_gmr_bridge.sh` 그대로(`--robot robros_igris_c_v2 --poll_hz 100`) |
| 키보드 | `termios` raw + `select`(의존성 없음). 상류 바인딩(플래너는 기동 즉시 idle 로 가동하므로 ENTER 불필요): `1/2/3` slowWalk/walk/run, `N/P` 모션 세트 순환, `W/S` 전/후, `A/D` 헤딩+진행 방향 ±, `,`/`.` 스트레이프, `Q/E` 제자리 회전 ±π/6, `9/0` 속도 −/+, `-/=` 높이, `R` 정지(속도 0), `O` 종료. 모멘텀은 생략(키 = 즉시 설정) |
| `--script` | YAML 리스트 `[{t: 0, mode: 0}, {t: 5, mode: 1, speed: 0.3, dir: [1,0]}, …]`, 시각순 적용 |
| `--audit` | 발행 대신 서빙 프레임(IGRIS-C)을 npz 로 저장하고 통계 출력: URDF 한계 위반 수, 발 geom 최저 z(관통·부유), 관절 저크 p95, 명령 vs 실현 루트 속도, 플랜 이음새 스텝 최대치 |

## 5. 파일

| 파일 | 상태 |
|---|---|
| `retargeting/tools/pair_corpus.py` | 신규 |
| `retargeting/tools/phi_fit.py` | 신규 |
| `retargeting/retarget_shard.py` | `--restarts N` 인자 1개 추가 |
| `sim_local/tools/planner_bridge.py` | 신규 |
| `sim_local/start_planner.sh` | 신규(모델 경로·Redis 호스트·env) |
| `retargeting/tests/test_phi_fit.py` | 신규: 합성 페어에서 a,b 복원(1e-6), 허리 닫힌형 왕복(1e-9), 루트 s/α/β 복원 |
| `sim_local/tools/test_planner_bridge.py` | 신규: 가짜 플랜(G1 기립 + 정현파) → Φ_dec → FK → 페이로드 형태(31/14/wxyz)·개명·앵커 = `Link_Waist_Yaw` 검증, ONNX 불필요 |

## 6. 게이트·순서

0. (병행, 전제 검증) AMASS 보행 pkl 을 `gmr_pkl_pub.py` 로 sim_local 재생 → `student_130` 이 걷는지. 못 걸으면 S0 병목은 트래커(전략 spec 3.6) — 브릿지 작업은 계속하되 게이트 4 는 보류.
1. `python GR00T-WholeBodyControl/download_from_hf.py`(플래너 ONNX 774 MB) → 1 회 추론 지연 측정(CUDA/CPU).
2. 페어 코퍼스 → `phi_igris.json` + 적합 리포트(R², s, α, β, 제외 clip).
3. `--audit --script` (G-K): 한계 위반 0, 관통 0, 부유 +1~2 cm 대, 이음새 스텝 ≤ 0.13 rad(② 의 S0 수준).
4. sim_local 폐루프 (G-C): `--script` idle 60 s → slowWalk 0.3 → walk 0.5 → 제자리 회전 → idle. 지표: 생존, 골반 z, 계획 외 접촉(회복 스텝), 실현/명령 속도 ≥ 0.8. 기록은 `sim_local/tools/state_recorder.py`.
5. 키보드 인터랙티브 5 분 운전(테이프 저장 → 이후 G-T 기준).

## 7. 범위 밖·리스크
- 범위 밖: IMU yaw 정렬, 게임패드, 잔차 헤드(S1), `--init-from-robot`, pelvis 기준 재학습 학생(개명 맵 한 줄 뒤집기), 모멘텀 감속.
- 리스크: (a) Redis 폴링 지연·지터 → 실측 후 컨테이너 내 rclpy 직발행(`gmr_pkl_pub.py` 방식)으로 대체 가능. (b) 플래너 CPU 추론이 100 ms 초과 → CUDA EP 필수. (c) `student_130` 이 단일 프레임 레퍼런스라 look-ahead 없음 → 플래너 출력의 빠른 방향 전환에 뒤처질 수 있음(S0 지표로 관찰). (d) 허리 닫힌형이 페어와 안 맞으면(SDK 부호 규약이 URDF 축과 다를 경우) 아핀으로 폴백 — `phi_fit` 이 둘 다 기록.
