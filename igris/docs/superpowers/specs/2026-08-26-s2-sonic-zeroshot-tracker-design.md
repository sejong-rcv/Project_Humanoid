# S2 — SONIC 트래커 zero-shot + 코덱 MuJoCo 검증 설계

**작성** 2026-08-26. **동반**: 전략 `2026-08-25-sonic-codec-transfer-igris-c-strategy.md`(사다리 S0–S3), S0 설계 `2026-08-26-s0-planner-bridge-design.md`, 코덱 유도 `2026-08-26-igris-codec-derivation.md`.

## 0. 목표

얼린 SONIC 트래커(GEAR-SONIC encoder+decoder, G1 학습)를 **재학습 없이(zero-shot)** IGRIS-C 에 코덱으로 감싸 MuJoCo(sim_local, IGRIS SDK 백엔드)에서 돌려, **트래킹이 어디까지 가는지 갭을 측정**한다. 성공 기준은 "깔끔한 보행"이 아니라 **정량 갭 + 원인 진단**. 첫 게이트는 **기립 트래킹**.

- 플래너(kplanner) + 코덱: S0 것 재사용(플래너는 G1 공간에서 그대로 돌림).
- SONIC: **정책으로 zero-shot** 활용(얼림, 학습 0).
- 제어 백엔드: 기존 IGRIS SDK(`sim_local`, MuJoCo 300 Hz PD, redis→ros2 브릿지).

## 1. 핵심 아이디어 — 코덱이 트래커 출력으로 이동

S0: `플래너(G1) → 코덱 Φ_dec → IGRIS 페이로드 → student_130(IGRIS 네이티브 트래커)`. 인코더 불필요.
S2: 트래커가 **G1 학습 피드백 정책**이라 로봇 proprio 를 G1 로 번역하는 **인코더 Φ_enc 가 필수**. 코덱은 **트래커 출력(G1 액션)** 을 IGRIS 로 내리는 데 쓴다. 플래너 출력은 코덱을 안 거치고 **G1 모션 레퍼런스로 SONIC 인코더에 직접** 들어간다(둘 다 G1).

```
플래너(G1, 10Hz) ──50Hz 리샘플──▶ 모션 레퍼런스 버퍼(G1 qpos 프레임)
                                          │(current→future 윈도우)
SONIC tracker node (50 Hz):
  enc_obs(1762, g1 모드)  = assemble_encoder(모션 레퍼런스 + 로봇 앵커)
  tokens(64)             = encoder(enc_obs)
  proprio(G1)            = Φ_enc(IGRIS 상태)                 # 역코덱 + 루트 정렬
  dec_obs(994)           = assemble_decoder(tokens, proprio 이력)
  action(29, IsaacLab)   = decoder(dec_obs)
  q_g1(29, MuJoCo)       = G1_default + action·G1_scale       # hardware 순서
  q_igris(29)            = codec.decode(q_g1)                 # Φ_dec, 29-dof
  → redis(action_retarget_frame) → ros2 브릿지 → IGRIS SDK
```

## 2. SONIC 런타임 계약 (deploy 레퍼런스에서 확정 — 정확값)

출처: `GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/` + `policy/release/observation_config.yaml`. 두 ONNX = `model_encoder.onnx`([1,1762]→[1,64]), `model_decoder.onnx`([1,994]→[1,29]).

### 2.1 디코더 obs (994) — concat 순서
| # | 항목 | dim | 출처 | 프레임/단위 |
|---|---|---|---|---|
| 1 | token_state | 64 | 인코더 출력(이번 tick) | latent |
| 2 | his_base_angular_velocity ×10 | 30 | proprio | base 자이로 rad/s (base 프레임), 3/frame |
| 3 | his_body_joint_positions ×10 | 290 | proprio | **default 상대** rad, IsaacLab 순서, 29/frame |
| 4 | his_body_joint_velocities ×10 | 290 | proprio | dq rad/s(오프셋 없음), IsaacLab |
| 5 | his_last_actions ×10 | 290 | proprio | 원 액션(pre-scale), IsaacLab |
| 6 | his_gravity_dir ×10 | 30 | proprio | base 프레임 투영중력 단위벡터 |

- 이력 순서 **oldest→newest**(frame0=가장 오래됨, frame9=현재), stride = 1 control step = 0.02 s. 블록 배치 `[f0 전관절][f1 전관절]…`.
- gravity = `conj(base_quat) ⊗ (0,0,−1)` 단위화. base_quat/ang_vel = IMU.

### 2.2 인코더 obs (1762) — g1 모드는 4블록만 채우고 나머지 0
| off | 항목 | dim | 채움(g1) |
|---|---|---|---|
| 0 | encoder_mode_4 = `[mode_id,0,0,0]`(one-hot 아님, g1=0) | 4 | ✔ |
| 4 | motion_joint_positions_10frame_step5 | 290 | ✔ (절대 rad, IsaacLab, 29×10 미래) |
| 294 | motion_joint_velocities_10frame_step5 | 290 | ✔ (미재생 시 0) |
| 584 | motion_root_z_position_10frame_step5 | 10 | 0 |
| 594 | motion_root_z_position | 1 | 0 |
| 595 | motion_anchor_orientation | 6 | 0 |
| 601 | motion_anchor_orientation_10frame_step5 | 60 | ✔ (6/frame×10) |
| 661 | …lowerbody pos/vel, vr 3point, smpl, wrists 등 | 1101 | 0 |

- 모션 레퍼런스 순서 **current→future**, step5 = 5×(1/50)=0.1 s 간격, 10프레임 = now…+0.9 s.
- motion_anchor_orientation(6D) = `R = quat_to_mat( conj(left_quat) ⊗ (apply_delta_heading ⊗ ref_root_quat) )` 의 **앞 2열 row-wise flatten** `[R00,R01,R10,R11,R20,R21]`. release 는 left_quat = **로봇 base 전체 quat**(mode 0). delta-heading 은 로봇↔레퍼런스 헤딩 재앵커.
- 레퍼런스 관절 = **절대**(default 미차감) — proprio(§2.1 #3)와 반대.

### 2.3 케이던스
control(트래커) **50 Hz** — 매 tick **인코더+디코더 둘 다** 실행(토큰 캐싱/블렌딩 없음). 플래너 10 Hz. 레퍼런스는 새 클립 도착 시 **8프레임 선형 크로스페이드** 후 매 tick current_frame +1.

### 2.4 액션 → 타깃
```
hardware i(0..28):  q_target[i] = default_angles[i] + action[isaaclab_to_mujoco[i]] · g1_action_scale[i]
last_action[i] = action[i]  (원값 저장)
```
default/scale/kp/kd 는 **hardware 순서**. G1 값(정확):
- default(rad): 다리 `hip_pitch −0.312, knee 0.669, ankle_pitch −0.363` 좌우 동일, 허리 0, 어깨 pitch 0.2·roll ±0.2·elbow 0.6·손목 0.
- action_scale = `0.25·effort/stiffness`: 5020≈0.4386, 7520_14≈0.5475, 7520_22≈0.3506, 4010(wrist p/y)≈0.0745.

### 2.5 관절 순서 (29)
hardware(MuJoCo) `G1JointIndex`: 다리 L(0-5)·R(6-11)·허리 yaw/roll/pitch(12-14)·L팔(15-21: sh_p,sh_r,sh_y,elbow,wr_r,wr_p,wr_y)·R팔(22-28). IsaacLab 순서(액션·proprio 관절) = `mujoco_to_isaaclab` 치환. 두 치환 배열 정확값은 `policy_parameters.hpp:100-104`(스펙 §부록에 복사).

### 2.6 플래너 I/O (kplanner V2)
`planner_sonic.onnx`: in `context_mujoco_qpos[4,36]`,`target_vel`,`mode`,`movement_direction[3]`,`facing_direction[3]`,`random_seed`; out `mujoco_qpos[64,36]`,`num_pred_frames`. per-frame 36 = `[root_pos3, root_quat4(wxyz), 29 관절(MuJoCo)]`, **30 Hz**. 50 Hz 리샘플: pos 선형·quat slerp·관절 선형(+ MuJoCo→IsaacLab remap)·속도 유한차분×50. lookahead 2프레임. **이 부분은 S0 planner_bridge 에 이미 구현**(resample_30_to_50) — 재사용.

## 3. Φ_enc — IGRIS 상태 → G1 proprio

디코더 obs 의 proprio(§2.1 #2~6)를 IGRIS 상태에서 만든다.

1. **관절 위치/속도(G1, IsaacLab)** = 역코덱(IGRIS→G1). 두 방법 중 **B 채택**:
   - A: 코덱 forward 의 해석적 역(아핀 `q_g1=(q_igris−b)/a`, 닫힌형은 회전 재합성 역).
   - **B(채택): 역아핀을 페어에서 직접 적합**(X2 의 `encode_g1_from_x2` 와 동형). 대칭·간단하고 이미 가진 페어 데이터로 즉시. 손목 포함 29. → `phi_igris_enc.json`(IGRIS→G1). *디코더 proprio 는 default 상대이므로 역코덱 결과에서 G1_default 차감.*
2. **base 각속도·gravity dir** = 골반 루트 공통 → **정렬 검증 후 항등 가정**(sim_local `/mujoco/base_odom`·IMU 프레임이 G1 pelvis 규약과 축 일치하는지 게이트에서 확인; 불일치 시 고정 회전 1개).
3. **last_actions** = 디코더가 낸 **G1 액션**(코덱 이전) — 원래 G1 공간, 변환 불필요. 노드가 자체 이력 보관.
4. **token** = 매 tick 인코더 출력.

## 4. 컴포넌트 (파일)

- `retargeting/tools/fit_phi_enc.py` — 역아핀(IGRIS→G1, 29) 적합 → `retargeting/phi/phi_igris_enc.json`. 페어 재사용, OLS. (역방향이라 닫힌형 불필요; 손목 포함 전 관절 아핀 + R² 리포트.)
- `sim_local/tools/sonic_tracker.py` — 50 Hz 노드. 입력: 플래너 레퍼런스 버퍼 + IGRIS 상태(redis/ros2) . obs 조립(994/1762, §2 계약 그대로), onnxruntime enc/dec, default+scale, 코덱, redis 발행. `StateLogger` 10프레임 링버퍼(oldest→newest). CPU/CUDA EP(스레드 1, S0 함정).
- `sim_local/tools/planner_bridge.py` — `--reference` 모드 추가: 코덱 디코드 대신 **G1 qpos 프레임(50Hz)** 을 레퍼런스 채널(redis 별 키)로 발행.
- `sim_local/tools/g1_selfcheck.py` — **G1-자체 MuJoCo 하네스**: `GR00T-WholeBodyControl/gear_sonic/data/robots/g1/scene_29dof_mujoco.xml` 로드, obs 조립+enc/dec 로 G1 을 정지/보행 레퍼런스에 추종. 코덱·IGRIS 없이 **obs 계약 정확성만** 격리 검증.
- 코덱(`igris_codec.py` PhiDecoder, 29-dof)·planner_bridge resample·start_stack/bringup·rt_physics: 재사용.

## 5. 검증 사다리 (게이트)

**G0. G1-자체 재현 (obs 계약)** — `g1_selfcheck.py`: G1 이 자기 MuJoCo 에서 정지 레퍼런스를 z 유지·낙상 0 로 추종하면 통과. *obs 조립·enc/dec·액션식이 deploy 와 일치한다는 증명.* 실패 시 §2 함정부터 디버그(코덱/동역학 배제).

**G1. IGRIS 기립 zero-shot** (첫 목표) — 정지 레퍼런스, Φ_enc+코덱+SDK. **통과 = z 0.88±0.03 를 ≥30 s 유지, 낙상 0, action_hz=50, 물리 300 Hz.** 트래킹 지표: 정책 23관절 RMS(레퍼런스 대비) 기록.

**G2. IGRIS 보행 zero-shot** (측정) — s0_walk 레퍼런스. **게이트가 아니라 측정**: 트래킹 RMS·생존시간·낙상 지점·실현속도 산출. 무너져도 정상(S2 목적).

**종료**: G1 통과 + G2 갭 리포트(정량 + 원인 진단: obs? 동역학? 게인/스케일?) 작성 후 종료. S3(LoRA) 착수는 별도 판단.

## 6. 리스크 & 기대

- **동역학 갭**(질량 1.6×, 게인·구동 상이): zero-shot 보행은 무너질 공산. 기립은 버틸 가능성. — S2 는 이 갭을 재는 것.
- **게인/스케일 불일치**: 트래커는 G1 default+scale 로 위치 타깃을 만들고 IGRIS SDK 는 IGRIS PD 로 추종. 같은 타깃 편차가 IGRIS 에선 다른 운동 → 갭 원인 후보. 코덱이 default 도 매핑(codec(G1_default)=IGRIS default)해 일관.
- **obs 조립 정확성**: §2 함정 6종. G0 로 선검증해 격리.
- **루트 프레임 정렬**: sim_local IMU/odom 축이 G1 pelvis 규약과 다르면 gravity/angvel 오염 → G1 은 정상인데 IGRIS 만 실패로 오판 가능. G1 에서 정렬 상수 먼저 확정.

## 7. 함정 체크리스트 (deploy 계약에서)

1. proprio 관절 = **default 상대**, 레퍼런스 관절 = **절대**. 같은 변환 금지.
2. proprio 이력 = **oldest→newest**(stride 1), 레퍼런스 = **current→future**(step5). 방향 반대.
3. `encoder_mode_4` = `[mode,0,0,0]`(g1=0), one-hot 아님.
4. 인코더 1762 전체 always 전송, g1 모드는 offset 0-4·4-294·294-584·601-661 만 채우고 나머지 0.
5. 방향 obs = 회전행렬 **앞 2열 row-wise** 6D(쿼터니언 아님).
6. 내부 double, ONNX 경계에서만 float.
7. 액션 IsaacLab→hardware 는 `isaaclab_to_mujoco` 로 scatter, proprio hardware→IsaacLab 는 `mujoco_to_isaaclab`.

## 8. 스코프 밖 (이번 아님)
- S3 LoRA 학습. teleop/smpl 인코더 모드. VR 3-point. 실기(하드웨어). 손 손가락 제어.

## 부록 A. 치환 배열·게인 (구현 시 `policy_parameters.hpp` 에서 정확 복사)
`mujoco_to_isaaclab`, `isaaclab_to_mujoco`(`:100-104`), default_angles(`:210-240`), action_scale 4종(`:106-139`), kp/kd(`:143-207`). *구현 태스크가 원본에서 그대로 옮겨 단위테스트로 왕복 항등 검증.*
