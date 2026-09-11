# S2 — SONIC zero-shot 트래커 + 코덱 MuJoCo 검증 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development. 구현 모델 = **opus**(사용자 지시). 스텝은 `- [ ]` 체크박스.

**Goal:** 얼린 SONIC 트래커(encoder+decoder)를 코덱으로 감싸 IGRIS-C sim_local(MuJoCo, IGRIS SDK 백엔드)에서 zero-shot 실행 → 기립 게이트 통과 + 보행 갭 측정.

**Architecture:** 플래너(G1) → SONIC encoder; SONIC decoder action(G1) → default+scale → 코덱 Φ_dec → IGRIS 관절 타깃 → IGRIS SDK lowcmd. IGRIS proprio 는 Φ_enc(역아핀)로 G1 obs 로 번역. IGRIS 를 "G1 인 척" 감쌈.

**Tech Stack:** Python(gmr/컨테이너), onnxruntime 1.20.1, cyclonedds-python, MuJoCo 3.2.7, rclpy(jazzy), redis.

**Spec:** `docs/superpowers/specs/2026-08-26-s2-sonic-zeroshot-tracker-design.md` (SONIC 런타임 계약 §2, Φ_enc §3, 게이트 §5, 함정 §7 — 모든 태스크가 이 계약을 정본으로 삼는다).

## Global Constraints

- **관절 순서 2종** (spec §2.5, `policy_parameters.hpp`):
  - `isaaclab_to_mujoco = [0,3,6,9,13,17,1,4,7,10,14,18,2,5,8,11,15,19,21,23,25,27,12,16,20,22,24,26,28]`
  - `mujoco_to_isaaclab = [0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,16,23,5,11,17,24,18,25,19,26,20,27,21,28]`
  - 두 배열은 서로 역치환(단위테스트로 검증). hardware(MuJoCo) 순서 = `G1JointIndex`(다리 L0-5·R6-11·허리12-14·L팔15-21·R팔22-28).
- **액션식**: `q_target_g1[hw i] = default_angles[i] + action[isaaclab_to_mujoco[i]] * g1_action_scale[i]` (hardware 순서, radians).
  - `default_angles`(hw, 29) = spec §부록 값(다리 hip_pitch −0.312·knee 0.669·ankle_pitch −0.363, 허리 0, 어깨 pitch 0.2·roll ±0.2·elbow 0.6·손목 0).
  - `g1_action_scale[i] = 0.25 * effort_limit[i] / stiffness[i]`, `stiffness = armature*ω²`, ω=10·2π. armature: 5020=0.003609725, 7520_14=0.010177520, 7520_22=0.025101925, 4010=0.00425. 관절별 armature 는 `policy_parameters.hpp:106-139` 주석 그대로.
- **obs 계약**: 디코더 994 / 인코더 1762(g1 모드 4블록만). 함정 6종(spec §7): proprio=default상대·ref=절대 / proprio=oldest→newest·ref=current→future(step5) / encoder_mode_4=[0,0,0,0] (g1 mode_id 0) / g1 모드 offset 0-4·4-294·294-584·601-661 만 채움 / 방향=회전행렬 앞2열 row-wise 6D / 내부 double.
- **코덱**: `retargeting/phi/phi_igris_29dof.json` (Φ_dec, G1→IGRIS 29) + 신규 `phi_igris_enc.json` (Φ_enc, IGRIS→G1 29).
- **IGRIS SDK 백엔드 필수**: lowcmd(`igris_c_001/rt/lowcmd`, SDK CycloneDDS) → 컨트롤러. `/mujoco/joint_command` 직결(SDK 우회) 금지.
- **실행 위치**: `igris-sim` 컨테이너 내부(rclpy·onnxruntime·redis 존재). ONNX 세션 스레드 1(S0 함정 4).
- **손목/목**: 코덱 29 에 손목 포함. 목(neck)·hold 슬롯은 기존 action_builder 관례(wrist kp30/kd3, neck kp0). SDK 31 매핑 = `kActionsToSystemJointMapping`.
- 새 파일은 `git add -f`(retargeting/.gitignore=*). 커밋은 사용자 지시 시에만.

---

### Task 1: Φ_enc 역아핀 (IGRIS→G1) 적합

**Files:**
- Create: `retargeting/tools/fit_phi_enc.py`, `retargeting/phi/phi_igris_enc.json`(산출)
- Test: `retargeting/tests/test_phi_enc.py`

**Interfaces:**
- Consumes: `phi/pairs.json`(현 pelvis xml 페어), `motion_common.mjcf_joint_names`, `phi_fit.fit_affine/_corr`.
- Produces: `phi_igris_enc.json` = `{"format":"igris-phi-enc/1","joints":[{"g1":<name>,"igris":<name>,"a","b","r2"} ×29]}` — **G1 = a·IGRIS + b** (역방향). 손목 포함 29(G1 hardware 이름 기준).

- [ ] **Step 1: 실패 테스트** — `test_phi_enc.py`: 적합 후 로드해 (a) 29개 관절 전부 존재, (b) 팔꿈치·무릎 R²≥0.9, (c) 왕복 근사: 페어의 한 clip 에 대해 `q_g1_pred = a·q_igris+b` 가 실제 q_g1 과 RMS<0.1 rad. 파일 없으면 FAIL.

```python
def test_phi_enc_roundtrip():
    import json, numpy as np, pickle, sys; sys.path.insert(0,"tools")
    import motion_common as mc
    d = json.load(open("phi/phi_igris_enc.json"))
    assert d["format"] == "igris-phi-enc/1" and len(d["joints"]) == 29
    # 무릎·팔꿈치 R2
    r2 = {e["g1"]: e["r2"] for e in d["joints"]}
    assert r2["left_knee_joint"] >= 0.9 and r2["left_elbow_joint"] >= 0.9
```

- [ ] **Step 2: 실패 확인** — `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_phi_enc.py -q` → FAIL(파일 없음).
- [ ] **Step 3: 구현** — `fit_phi_enc.py`: pairs 로드, IGRIS 29 관절(mjcf 순서)·G1 29 관절(g1 xml 순서, `mc.load_model(phi_fit.G1_XML)`)을 프레임 정렬, 관절별 `fit_affine(q_igris_j, q_g1_j)` (x=IGRIS, y=G1). 손목 포함 전 29. G1 관절 대응은 이름 매핑(다리·허리·어깨·팔꿈치는 G1_OF 역, 손목은 phi_igris_29dof 의 손목 g1 소스 역). `phi_igris_enc.json` 기록 + R² 리포트.
- [ ] **Step 4: 통과 확인** — pytest PASS. `--float` 등 게이트 불필요(역방향은 obs 용, 물리 판정 아님).
- [ ] **Step 5: 커밋 보류** (사용자 지시 시).

---

### Task 2: obs 조립 + 상수 모듈 (`sonic_obs.py`)

**Files:**
- Create: `sim_local/tools/sonic/sonic_obs.py`, `sim_local/tools/sonic/sonic_const.py`
- Test: `sim_local/tools/sonic/test_sonic_obs.py`

**Interfaces:**
- Produces:
  - `sonic_const.py`: `ISAACLAB_TO_MUJOCO`, `MUJOCO_TO_ISAACLAB`(29), `DEFAULT_ANGLES`(29 hw), `ACTION_SCALE`(29 hw), `G1_HW_NAMES`(29), `G1_ISAACLAB_NAMES`(29).
  - `sonic_obs.py`:
    - `class StateLog` — 10프레임 링버퍼, `push(joint_pos_rel, joint_vel, base_angvel, gravity, last_action)`, `stack(field)->[oldest..newest] flatten`.
    - `assemble_decoder_obs(tokens64, statelog) -> np.float32[994]` (순서: token, base_angvel×10, jpos×10, jvel×10, lastact×10, gravity×10; 전부 IsaacLab 관절순서, oldest→newest).
    - `assemble_encoder_obs(motion_ref_window) -> np.float32[1762]` (g1 모드: encoder_mode_4=[0,0,0,0], motion_joint_positions_step5[290], motion_joint_velocities_step5[290], motion_anchor_orientation_step5[60] at offset 601; 나머지 0).
    - `anchor6(robot_base_quat, ref_root_quat) -> [6]` (회전행렬 앞2열 row-wise; delta-heading 재앵커 포함).
    - `action_to_qtarget_g1(action29_isaaclab) -> q29_hw` (default+scale).

- [ ] **Step 1: 실패 테스트** — 치환 배열 역치환 항등; obs 차원(994/1762); anchor6 이 단위쿼터니언쌍에 대해 `[1,0,0,1,0,0]`; action_to_qtarget(0)==default; oldest→newest 순서(마지막 push 가 뒤쪽).

```python
def test_perm_inverse():
    from sonic_const import ISAACLAB_TO_MUJOCO as A, MUJOCO_TO_ISAACLAB as B
    assert all(B[A[i]] == i for i in range(29))
def test_obs_dims():
    from sonic_obs import assemble_decoder_obs, assemble_encoder_obs, StateLog
    # ... 994, 1762 assert
```

- [ ] **Step 2: 실패 확인** — pytest FAIL.
- [ ] **Step 3: 구현** — spec §2.1/§2.2/§2.4 계약 그대로. anchor6 는 `conj(base_quat)⊗(delta_heading⊗ref_root_quat)` → mat → 앞2열 row-wise. delta-heading 은 로봇 base yaw 와 ref yaw 차의 heading quat(spec §2.2). double 계산 후 float32 캐스트.
- [ ] **Step 4: 통과 확인** — pytest PASS(치환·차원·anchor·액션·순서).
- [ ] **Step 5: 커밋 보류.**

---

### Task 3: SONIC 엔진 + 트래커 스텝 (`sonic_engine.py`)

**Files:**
- Create: `sim_local/tools/sonic/sonic_engine.py`
- Test: `sim_local/tools/sonic/test_sonic_engine.py`

**Interfaces:**
- Consumes: `sonic_obs`, onnxruntime, `igris_codec.PhiDecoder`(Φ_dec 29), `phi_igris_enc`(Φ_enc).
- Produces:
  - `class SonicEngine(enc_onnx, dec_onnx, providers)` — `encode(enc_obs)->tokens64`, `decode(dec_obs)->action29`. 세션 스레드 1.
  - `class SonicStep(engine, phi_dec, phi_enc, statelog)` — `step(motion_ref_window, robot_proprio) -> q_target_igris29`:
    1. `proprio_g1 = phi_enc(robot_proprio)` (관절 위치/속도 IGRIS→G1; base_angvel/gravity 는 정렬변환).
    2. `jpos_rel = proprio_g1.jpos_isaaclab − DEFAULT_ANGLES_isaaclab`; statelog.push(...).
    3. `tokens = engine.encode(assemble_encoder_obs(motion_ref_window))`.
    4. `action = engine.decode(assemble_decoder_obs(tokens, statelog))`.
    5. `q_g1_hw = action_to_qtarget_g1(action)`; `q_igris = phi_dec.joints(q_g1_mujoco29)`; last_action=action.
  - `phi_enc(robot_proprio)`: 관절 역아핀 + base_angvel/gravity 정렬(초기엔 항등, 정렬상수 주입 가능).

- [ ] **Step 1: 실패 테스트** — enc/dec ONNX 로드·shape(1762→64, 994→29); `step` 한 번 호출 시 q_target_igris 29 반환·NaN 없음·관절 한계 내(soft limit); 정지 레퍼런스+정지 proprio 로 5스텝 돌려 발산 없음.
- [ ] **Step 2: 실패 확인** — FAIL.
- [ ] **Step 3: 구현** — ONNX 경로 = `GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/model_{encoder,decoder}.onnx`. providers CUDA→CPU 폴백(스레드 1). 초기 statelog 는 첫 proprio 로 10프레임 채움.
- [ ] **Step 4: 통과 확인** — pytest PASS(오프라인, sim 불필요).
- [ ] **Step 5: 커밋 보류.**

---

### Task 4: G0 — G1-자체 MuJoCo 재현 (obs 계약 검증 게이트)

**Files:**
- Create: `sim_local/tools/sonic/g1_selfcheck.py`
- Test: (스크립트 자체가 게이트; 소형 assert 포함)

**Interfaces:**
- Consumes: `sonic_engine`(단, **Φ_enc/Φ_dec 우회** — G1 상태를 직접 obs 로), G1 MJCF `GR00T-WholeBodyControl/gear_sonic/data/robots/g1/scene_29dof_mujoco.xml`(nq36/nu29), 정지 레퍼런스(planner idle 또는 G1 keyframe).
- Produces: G0 판정(z 유지·낙상0) + 트래킹 RMS 로그.

- [ ] **Step 1: 하네스** — scene_29dof_mujoco.xml 로드, keyframe/standing qpos 로 초기화. 매 스텝: MuJoCo 상태 → G1 proprio(직접, 역아핀 없음) → obs 조립 → enc/dec → `q_target_g1 = default+action*scale`(29 hw) → MuJoCo actuator ctrl(위치 타깃, G1 게인). 50Hz, 물리 여러 스텝.
- [ ] **Step 2: 정지 레퍼런스 게이트** — 정지(현재 자세 유지) 레퍼런스로 10s: base z 가 초기±0.03 유지, 낙상 없음 → **G0 PASS**. 실패 시 spec §7 함정 순차 점검(순서·부호·default상대·anchor6·mode4)., 코덱/IGRIS 는 배제됨(격리).
- [ ] **Step 3: 보행 레퍼런스(강검증)** — s0_walk 계획을 G1 qpos 로 받아(planner_bridge --reference) G1 이 추종·전진하면 obs 계약 강건. 미달이면 로그만 남기고 G1 게이트로 진행(정지 통과가 최소 조건).
- [ ] **Step 4: 결과 기록** — `logs/g0_g1_selfcheck.json`(z 추이·RMS·판정).
- [ ] **Step 5: 커밋 보류.**

---

### Task 5: 명령 경로 스파이크 (cyclonedds-python → lowcmd)

**Files:**
- Create: `sim_local/tools/sonic/lowcmd_pub.py`, `sim_local/tools/sonic/spike_hold.py`
- Modify: `sim_local/Dockerfile`(cyclonedds-python 설치 — 실패 시 폴백 문서화)

**Interfaces:**
- Produces: `class LowCmdPublisher` — cyclonedds-python 로 `igris_c_001/rt/lowcmd`(SDK IDL `igris_c_sdk/msg/LowCmd`, best_effort) 발행. `send(q31, dq31, kp31, kd31, kinematic_modes=PJS)`. `class LowStateSub`(선택; 상태는 `/mujoco/*` rclpy 로도 가능).

- [ ] **Step 1: cyclonedds-python 설치** — 컨테이너에 `pip install cyclonedds`(eclipse). `import cyclonedds` + 기존 `igris_c_sdk/msg`(python3.12 바인딩) 로드 확인. **실패 시 Ruling**: 폴백 = igris_c_gmt_public 에 `policy_source:external`(플레인 ROS2 토픽 `/sonic/policy_action` 구독→action_builder→lowcmd) C++ 모드 추가(별 태스크로 분기, 원장 기록).
- [ ] **Step 2: 정적 hold 스파이크** — bringup 후(로봇 LOW 기립), `spike_hold.py`: 현재 관절자세를 타깃으로 lowcmd 를 50Hz 발행(kp/kd = wrist_hold 설정) → **로봇이 그 자세 유지(z≈0.88, 낙상0, action_hz≈50)** 면 명령 경로 검증. student_130(igris_c_gmt_public)은 이때 정지.
- [ ] **Step 3: 판정** — lowcmd 가 컨트롤러에 도달·물리 반응 확인(sim.log MotorStatus/Control 300Hz 유지). 실패 시 Step1 폴백.
- [ ] **Step 4: SDK 관절매핑 확정** — 23/29 policy → SDK 31 매핑(`kActionsToSystemJointMapping`)·hold 슬롯(손목 kp30, neck kp0) 재현, 단위 assert.
- [ ] **Step 5: 커밋 보류.**

---

### Task 6: SONIC 트래커 노드 (`sonic_tracker.py`)

**Files:**
- Create: `sim_local/tools/sonic/sonic_tracker.py`, `sim_local/start_sonic.sh`
- Test: 드라이런(sim 없이 모듈 조립) + 통합은 Task 8.

**Interfaces:**
- Consumes: `SonicStep`(T3), `LowCmdPublisher`(T5), 상태=`/mujoco/joint_states`+`/mujoco/imu`(rclpy), 모션ref=`phi/…` planner --reference(redis 키 또는 신규 토픽).
- Produces: 50Hz 루프. student_130 자리 교체(igris_c_gmt_public 미기동).

- [ ] **Step 1: 상태 수신** — rclpy 로 `/mujoco/joint_states`(name·position·velocity → 23/29 policy 관절 이름매핑)·`/mujoco/imu`(quat WXYZ·gyro). state_handler 의 IMU −90°Y·base_link 변환·LPF(선택) 재현(spec §Φ_enc, deploy state_handler 참조).
- [ ] **Step 2: 모션 레퍼런스** — planner --reference(T7)의 G1 qpos 프레임 버퍼(current→future step5 윈도우 10). 없으면 정지 레퍼런스(현 자세) 폴백.
- [ ] **Step 3: 루프** — 50Hz: 상태→proprio, SonicStep.step→q_target_igris29 → SDK 31 매핑 → LowCmdPublisher.send(kp/kd=wrist_hold). action_hz 로깅.
- [ ] **Step 4: start_sonic.sh** — 컨테이너 내 실행(taskset 정책코어, 스레드1, cyclonedds xml). start_stack 는 igris_c_gmt_public 대신 이걸 띄우는 옵션.
- [ ] **Step 5: 드라이런** — sim 없이 더미 상태로 루프 1s(발산·shape 확인). 커밋 보류.

---

### Task 7: 플래너 레퍼런스 모드 (`planner_bridge --reference`)

**Files:**
- Modify: `sim_local/tools/planner_bridge.py`

**Interfaces:**
- Consumes: 기존 OnnxPlanner/Serving(S0).
- Produces: `--reference` 플래그 시 코덱 디코드 대신 **G1 qpos 프레임(50Hz 리샘플)** 을 redis 키 `sonic_g1_reference`(또는 신규)로 발행. per-frame `[root_pos3, root_quat4, q29_mujoco]`(planner 원 포맷). `record_meta.unix_ms` 스탬프.

- [ ] **Step 1: 실패 테스트** — `--reference` 로 s0_walk 스크립트 실행 시 redis 키에 36-dim G1 qpos 프레임이 50Hz 로 쌓이고 관절 29(MuJoCo 순서)·root 7 임을 확인(오프라인, StubPlanner 가능).
- [ ] **Step 2: 실패 확인** — FAIL.
- [ ] **Step 3: 구현** — Serving.frame() 의 G1 qpos(코덱 이전)를 그대로 발행하는 ReferenceSink 추가. resample_30_to_50 재사용.
- [ ] **Step 4: 통과 확인** — pytest/스크립트 PASS.
- [ ] **Step 5: 커밋 보류.**

---

### Task 8: G1 게이트 — IGRIS 기립 zero-shot (통합)

**Files:**
- Create: `sim_local/tools/sonic/s2_metrics.py`
- Modify: `sim_local/README.md`(S2 실행법·게이트 결과)

**Interfaces:**
- Consumes: start_stack(sim+브릿지, **정책은 sonic_tracker**), bringup, planner --reference(정지), s2_metrics.

- [ ] **Step 1: 스택 기동** — start_stack 로 sim+브릿지, **igris_c_gmt_public 대신 sonic_tracker** 기동. planner --reference 정지 레퍼런스. bringup(rt_physics 포함).
- [ ] **Step 2: 기립 게이트 측정** — 30s: base z 0.88±0.03 유지·낙상0·action_hz=50·물리300Hz → **G1 PASS**. `s2_metrics.py`: z 추이, 정책 23관절 트래킹 RMS(레퍼런스 대비), 생존시간.
- [ ] **Step 3: 루트 정렬 확정** — G1(G0)은 정상인데 IGRIS 기립이 흔들리면 IMU/odom 축 정렬 상수 점검(spec §6). 정렬 상수 1개 주입으로 해결 시 sonic_engine.phi_enc 에 반영.
- [ ] **Step 4: 결과 기록** — `logs/g1_standing.json` + README 절.
- [ ] **Step 5: 커밋 보류.**

---

### Task 9: G2 — 보행 갭 측정 + 리포트 (게이트 아님)

**Files:**
- Create: `docs/superpowers/specs/2026-08-26-s2-gap-report.md`
- Modify: `sim_local/README.md`

**Interfaces:**
- Consumes: 기립 통과 스택, planner --reference(s0_walk), s2_metrics.

- [ ] **Step 1: 보행 측정** — s0_walk 레퍼런스로 sonic_tracker 구동. 트래킹 RMS·생존시간·낙상 지점·실현속도 산출(무너져도 정상).
- [ ] **Step 2: 원인 진단** — 갭을 obs/코덱/동역학/게인 중 어디로 귀속하는지 근거(G0 통과 = obs 배제, 왕복항등 = 코덱 배제 → 잔여 = 동역학/게인). 통제 관점 유지(오귀속 금지).
- [ ] **Step 3: 리포트** — `s2-gap-report.md`: 정량 지표 + 진단 + S3(LoRA) 착수 권고 여부. 메모리 `sonic-codec-transfer-igris-strategy` 갱신.
- [ ] **Step 4: 최종 리뷰** — 전 브랜치 리뷰(subagent-driven 종결 절차).
- [ ] **Step 5: 커밋 보류.**
