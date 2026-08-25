# IGRIS-C 전신 모션 트래킹 학습 환경 + 교사/학생 학습 설계 (GMT 재학습 경로 A, 서브프로젝트 ②③)

- 날짜: 2026-08-25
- 상태: 승인됨 (사용자 승인 2026-08-25 — MVP 액추에이터는 암시 PD, 학습은 백그라운드 자율 실행, 스펙 검토 게이트 생략)
- 선행: ① `2026-08-25-teleop-motion-to-training-npz-design.md` (완료 — `retargeting/npz/box_pickup_clean.npz`, `amass_qc20.npz`)
- 목표: BeyondMimic `whole_body_tracking`(Isaac Lab 2.1)을 IGRIS-C / Isaac Lab 3.0 으로 포팅해 (1) 교사 PPO 학습 env,
  (2) 로브로스 배포 계약(관측 1601·액션 23·ONNX `obs`→`actions`)을 그대로 따르는 학생 증류, (3) ONNX 내보내기 →
  `sim_local` MuJoCo 재생 검증까지 한 번에 돌아가는 파이프라인을 만든다. 첫 산출물은 **`box_pickup_clean.npz` 단일 clip 으로
  학습·증류한 학생 ONNX 와 그 재생 영상**, 이어서 AMASS 서브셋 혼합 학습.

## 1. 확인된 사실 (설계 근거)

| 항목 | 사실 | 출처 |
|---|---|---|
| 로컬 환경 | Isaac Lab 3.0.0(`isaaclab` 6.1.5, `isaaclab_rl` 0.5.3), rsl-rl-lib 5.0.1, torch 2.10+cu128, Isaac Sim 6.0, 인터프리터 `~/IsaacLab/isaaclab.sh -p`(콜드 스타트 20~40 s), RTX 4090 24 GB | 실측 |
| rsl_rl 증류 | `rsl_rl.algorithms.Distillation` + `rsl_rl.runners.DistillationRunner` 존재. PPO 체크포인트(`actor_state_dict`)를 `runner.load()` 하면 교사로 자동 로드(`distillation.py:189-212`). 체크포인트 키: PPO `actor_state_dict/critic_state_dict/optimizer_state_dict/iter/infos`, 증류 `student_state_dict/teacher_state_dict/...`. `StudentTeacher` 모듈은 삭제됨 → `RslRlDistillationRunnerCfg(student=RslRlMLPModelCfg, teacher=RslRlMLPModelCfg, algorithm=RslRlDistillationAlgorithmCfg)`. `obs_groups` 필수(PPO `actor/critic`, 증류 `student/teacher`). RND/symmetry 와 호환 불가 | `~/IsaacLab/source/isaaclab_rl/isaaclab_rl/rsl_rl/distillation_cfg.py`, anymal_d 예제 |
| 3.0 API | 쿼터니언 **xyzw**(`isaaclab.utils.math` 전부·`asset.data.*quat*`), `asset.data.X` 는 `ProxyArray` → `.torch` 로 접근, `quat_rotate_inverse`→`quat_apply_inverse`, `sim.physx`→`sim.physics=PhysxCfg(...)`(PhysX 기본), 관측 히스토리는 `CircularBuffer` per-term 연속 블록(oldest→newest), `RslRlVecEnvWrapper` 는 `TensorDict` 반환 | 조사 보고 |
| BeyondMimic | 로봇 종속 지점 5곳(`base_com` 바디, `undesired_contacts` 정규식, `ee_body_pos` 바디, `anchor_body_name`, `body_names[0]`=루트). 단일 clip 전용. wandb 는 스크립트에만. 보상·종료·DR·PPO 값은 §6 표 | `~/workspace/ref/whole_body_tracking` |
| 배포 계약 | 학생 obs 1601 = 히스토리 5항×20 [joint_pos_rel 460, joint_vel 460, projected_gravity 60, base_ang_vel 60, actions 460] + 모션 7항 [motion_joint_pos 23, motion_joint_vel 23, motion_anchor_pos_z 1, motion_anchor_ori_b 6(yaw 제거 상대 6D), motion_body_pos_b 42(14바디, 레퍼런스 앵커 프레임), motion_anchor_lin_vel_b 3, motion_anchor_ang_vel_b 3]. 관절 순서 `STUDENT_JOINT_NAMES`(23, 팔/허리 교차), 액션 scale 0.25 + default offset, 정책 50 Hz(dt 0.005×4). ONNX: 입력 `obs`[1,1601], 출력 `actions`[1,23], opset 18, 정규화 포함(Sub/Div/Gemm/Elu), 메타데이터 키 `run_path, joint_names, joint_stiffness, joint_damping, default_joint_pos, command_names, observation_group_names, observation_names, observation_history_lengths, action_scale, anchor_body_name, body_name_patterns, resolved_body_names` | `robros_lab/tasks/motion_tracking/observations.py`, `student_130.onnx` 실측 |
| 14 추적 바디 순서 | `base_link, Left_Hand, Right_Hand, Link_Ankle_Roll_Left/Right, Link_Elbow_Pitch_Left/Right, Link_Shoulder_Pitch_Left/Right, Link_Knee_Pitch_Left/Right, Link_Hip_Pitch_Left/Right, Link_Neck_Pitch` = C++ `kMotionBodyNames` | `obs_functions.h`, ONNX `resolved_body_names` |
| C++ 관측 필터 | q_dot LPF 16 Hz, IMU 각속도 LPF 50 Hz, 레퍼런스 관절속도·앵커 선/각속도 LPF 8 Hz | `params_teleop*.yaml` |
| 배포 자산 | `…/from_urdf/usd/extras/wrist_hand_independent/igris_c.usd`: 56 바디(34 + 손가락 22), 51 회전관절(정책 23 + 손목 6 + 손가락 22), 목·손 용접, articulation root `base_link`. 3.0 용 ArticulationCfg 는 `igris_c_teleop/igris_c_teleop/assets/igris_c.py`(ImplicitActuator, 게인 = 로브로스 explicit 값, `activate_contact_sensors=False`, init z 0.961) | pxr 실측, 조사 보고 |
| 로브로스 액추에이터 | `DelayedDCMotorWithSlack`(지연 10, 슬랙, 점성마찰) — 3.0 에 없음. **MVP 범위 밖(후속)** | `robros_lab/assets/robots/robros.py` |
| NPZ(①) | `fps 50, joint_pos/vel (T,23) STUDENT 순서, body_pos_w/quat_w(wxyz)/lin_vel_w/ang_vel_w (T,34,·), body_*_b (base_link 프레임), joint_names, body_names, clip_offsets/names/weights, local_frame_body_name` | ① 스펙 |

## 2. 범위

포함: 확장 패키지 `igris/igris_c_wbt/`(env·MDP·다중 clip 모션 커맨드·PPO/증류 cfg·스크립트·내보내기·테스트), 단일 clip 교사→학생→ONNX→sim_local 검증(③ 1단계), AMASS 혼합 학습 실행(③ 2단계, 1단계 결과 후 가중 결정).
제외: DC모터+지연+슬랙 액추에이터 포팅(후속 스펙), 실기 배포, 손목/핸드 보조채널, wandb, `igris_c_isaacsim_public`·`igris_c_teleop` 수정(자산 cfg 는 복제).

## 3. 패키지 구조 (`igris/igris_c_wbt/`, `igris_c_teleop` 패턴)

```
setup.py                                   # pip install -e (isaac python)
igris_c_wbt/__init__.py                    # PKG_ROOT, EXPORT_DIR
igris_c_wbt/assets/igris_c.py              # ArticulationCfg (teleop 복제 + activate_contact_sensors=True), STUDENT_JOINT_NAMES, TRACK_BODY_NAMES
igris_c_wbt/motion/npz_motion.py           # MultiClipMotion: NPZ 로드·이름 매핑·xyzw 변환·clip 테이블 (torch, sim 비의존)
igris_c_wbt/motion/sampler.py              # AdaptiveClipSampler (torch, sim 비의존)
igris_c_wbt/tasks/tracking/mdp/{commands,observations,rewards,terminations,events,filters}.py
igris_c_wbt/tasks/tracking/tracking_env_cfg.py
igris_c_wbt/tasks/tracking/config/igris_c/{__init__,flat_env_cfg}.py
igris_c_wbt/tasks/tracking/config/igris_c/agents/{rsl_rl_ppo_cfg,rsl_rl_distillation_cfg}.py
igris_c_wbt/utils/exporter.py              # 학생 ONNX + 로브로스 메타데이터
scripts/{smoke_env,replay_npz,train,play,export_student}.py
tests/{test_npz_motion,test_sampler,test_obs_formulas,test_exporter}.py   # sim 비의존(torch/numpy)
exports/                                    # ONNX 산출 (미커밋)
logs/rsl_rl/<experiment>/<run>/             # 체크포인트 (미커밋)
```
gym id: `Igris-Tracking-Flat-v0` (`env_cfg_entry_point`, `rsl_rl_cfg_entry_point`, `rsl_rl_distillation_cfg_entry_point`).
실행은 `cd ~/IsaacLab && ./isaaclab.sh -p <script>`; 설치 `./isaaclab.sh -p -m pip install -e /home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt`.

## 4. 모션 데이터: `MultiClipMotion` + `MotionCommand`

### 4.1 `MultiClipMotion(npz_path, robot_joint_names, robot_body_names, track_body_names, device)`
- `np.load` → `joint_names`(23) 를 `robot_joint_names` 로 이름 매핑해 **로봇 관절 인덱스 `joint_ids`(23)** 보관(관절 23개만; 손목·손가락은 레퍼런스 없음).
- `body_names`(34) 중 `track_body_names`(14) 를 이름으로 골라 `body_pos_w/quat_w/lin_vel_w/ang_vel_w` 를 `(T,14,·)` 로 슬라이스하고 로봇 바디 인덱스 `body_ids`(14, `find_bodies(track_body_names, preserve_order=True)`) 보관.
- 쿼터니언 `wxyz → xyzw` (`isaaclab.utils.math.convert_quat(q, to="xyzw")`) 로드 시 1회.
- 추가 파생(학생 관측용, 레퍼런스 앵커 프레임): `anchor_idx = track_body_names.index("base_link")`, `body_pos_b = quat_apply_inverse(q_anchor, p_body − p_anchor)` (T,14,3), `anchor_lin_vel_b = quat_apply_inverse(q_anchor, v_anchor)`, `anchor_ang_vel_b = quat_apply_inverse(q_anchor, ω_anchor)`. NPZ 의 `body_*_b` 는 34 바디 기준이라 쓰지 않고 14 바디에서 재계산(같은 정의).
- clip 테이블: `clip_offsets`(K+1), `clip_weights`(K) 정규화, `clip_of_frame`(T) → 프레임 t 의 clip 끝 `clip_end[t]`.
- 검증: `fps == 50`(env 정책 Hz 와 일치, 아니면 예외), 관절 이름 23개 전부 로봇에 존재, 14 바디 존재.

### 4.2 `AdaptiveClipSampler(clip_offsets, clip_weights, bin_seconds=1.0, fps=50, uniform_ratio=0.1, alpha=0.001, kernel_size=1, lambda_=0.8)`
- 전역 프레임 축을 clip 별로 1 초 bin 으로 나눈다(clip 경계를 넘지 않음). `bin_of_frame`(T), `bin_clip`(B), `bin_start/end`.
- 실패 카운트 EMA: `fail_ema ← alpha·current_fail + (1−alpha)·fail_ema` (BeyondMimic 과 동일).
- 샘플 확률: `p_b ∝ w_clip(b)/n_bins(clip(b)) × (fail_ema_b + uniform_ratio / B)` → clip 가중치는 프레임 수 배율(`clip_weights`)을 존중하면서 실패 bin 이 더 자주 뽑힌다. kernel 스무딩은 clip 내부에서만(`kernel_size=1` 기본 = 없음).
- `sample(n) → frame_idx`: bin 다항 샘플 후 bin 안에서 균일.
- `record_failures(frame_idx_of_failed)`; 지표 `entropy, top1_prob, top1_bin` (BeyondMimic 과 동일 정의).

### 4.3 `MotionCommand(CommandTerm)` — BeyondMimic 이식 + 다중 clip
- cfg: `MotionCommandCfg(asset_name, motion_file, anchor_body_name="base_link", body_names=TRACK_BODY_NAMES, pose_range, velocity_range, joint_position_range=(-0.1,0.1), adaptive_*, resampling_time_range=(1e9,1e9))`.
- `time_steps`(전역 프레임). `_update_command`: `time_steps += 1`; `time_steps ≥ clip_end[time_steps−1]` 인 env 는 `_resample_command`(clip 끝 → 새 샘플; BeyondMimic 의 "clip 끝 리샘플" 과 동일). 이어서 재앵커:
  ```
  delta_pos_w = robot_anchor_pos_w;  delta_pos_w.z = anchor_pos_w.z
  delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w, quat_inv(anchor_quat_w)))
  body_quat_relative_w = quat_mul(delta_ori_w, body_quat_w)
  body_pos_relative_w  = delta_pos_w + quat_apply(delta_ori_w, body_pos_w − anchor_pos_w)
  ```
- `_resample_command(env_ids)`: 샘플러로 `time_steps` 갱신 → 루트 상태 = `body_names[0]`(= base_link = articulation root = 앵커) 의 레퍼런스 포즈/속도 + U(pose_range)·U(velocity_range), 관절 = `joint_pos + U(joint_position_range)` 를 23 관절에만 쓰고 나머지(손목·손가락)는 default → `write_joint_state_to_sim`, `write_root_state_to_sim`(root_pose (N,7)=[pos, quat xyzw], root_vel (N,6)).
- 실패 기록: `env.termination_manager.terminated`(타임아웃 제외) 인 env 의 `time_steps` 를 샘플러에 전달.
- 프로퍼티(BeyondMimic 동일 이름): `command`(46 = joint_pos‖joint_vel), `joint_pos/vel`, `body_pos_w/quat_w/lin_vel_w/ang_vel_w`(+env_origins), `anchor_*_w`, `robot_joint_pos/vel`(23 관절만, `joint_ids`), `robot_body_*_w`(14), `robot_anchor_*_w`, `body_pos_relative_w/quat_relative_w`, **추가** `anchor_pos_z`, `body_pos_b`(레퍼런스 앵커 프레임 14×3), `anchor_lin_vel_b`, `anchor_ang_vel_b`, `time_steps`, `clip_ids`.
- 지표 `metrics/*`: BeyondMimic 것 + `sampling_*`.

## 5. 관측 그룹 (정확한 항·차원)

`env.cfg.observations` 의 그룹 3개. 관절 관련 항은 전부 `SceneEntityCfg("robot", joint_names=STUDENT_JOINT_NAMES, preserve_order=True)` 로 **23 관절만** 선택(자산은 51 관절).

| 그룹 | 항(순서) | 차원 | 노이즈(균일, ±) | 비고 |
|---|---|---|---|---|
| `policy` (교사, 130) | `command`(46), `motion_anchor_pos_b`(3), `motion_anchor_ori_b`(6), `base_lin_vel`(3), `base_ang_vel`(3), `joint_pos_rel`(23), `joint_vel_rel`(23), `actions`(23) | 130 | 0.25 / 0.05 / 0.5 / 0.2 / 0.01 / 0.5 / — | BeyondMimic PolicyCfg 그대로. `motion_anchor_*_b` 는 재앵커 전 전역 레퍼런스 대비(BeyondMimic 정의) |
| `critic` (특권, 256) | `policy` 항 + `robot_body_pos_b`(42) + `robot_body_ori_b`(84) | 256 | 없음 | |
| `student` (배포, 1601) | `joint_pos_rel`(H20), `joint_vel_lpf16`(H20), `projected_gravity`(H20), `base_ang_vel_lpf50`(H20), `actions`(H20), `motion_joint_pos`(23), `motion_joint_vel_lpf8`(23), `motion_anchor_pos_z`(1), `motion_anchor_ori_b_yawfree`(6), `motion_body_pos_b`(42), `motion_anchor_lin_vel_b_lpf8`(3), `motion_anchor_ang_vel_b_lpf8`(3) | 1601 | 0.01 / 0.5 / 0.05 / 0.2 / — / 모션 항 없음 | 히스토리 항은 `history_length=20, flatten_history_dim=True`(그룹 `history_length=None`). `enable_corruption=True`, `concatenate_terms=True` |

- `motion_anchor_ori_b_yawfree`(학생) = 로브로스 `motion_anchor_ori_b` = C++ `MotionRootState`:
  `q_ref_local = yaw_quat(q_ref)⁻¹ ⊗ q_ref`, `q_rob_local = yaw_quat(q_rob)⁻¹ ⊗ q_rob`, `R = matrix_from_quat(q_rob_local⁻¹ ⊗ q_ref_local)`, 출력 `[R00, R01, R10, R11, R20, R21]`(첫 두 열, 행 우선 → C++ `root_state(0,0),(0,1),(1,0),(1,1),(2,0),(2,1)` 과 동일 순서).
- `motion_anchor_ori_b`(교사) = BeyondMimic: `subtract_frame_transforms(p_rob, q_rob, p_ref, q_ref)` 의 상대 회전을 6D 로.
- LPF 항 `filters.LowPassObs(ManagerTermBase)`: 1차 IIR `y ← y + α(x − y)`, `α = 1 − exp(−2π f_c · step_dt)`, reset 시 `y ← x`. 입력은 각각 `joint_vel`(23), `base_ang_vel`, `motion_joint_vel`, `anchor_lin/ang_vel_b`. `joint_pos_rel` = `joint_pos − default_joint_pos`(23).
- 교사 학습 시 `student` 그룹은 계산 비용만 들므로 PPO env cfg(`IgrisTrackingFlatEnvCfg`)는 `observations.student = None`, 증류 env cfg(`IgrisTrackingFlatDistillEnvCfg`)는 `observations.critic = None`.

## 6. 액션·보상·종료·이벤트·씬

- 액션: `JointPositionActionCfg(asset_name="robot", joint_names=STUDENT_JOINT_NAMES, preserve_order=True, scale=0.25, use_default_offset=True)`. 손목·손가락 관절은 액션 없음 → default 목표 유지(USD 저작 게인의 ImplicitActuator).
- 자산: `IGRIS_C_WBT_CFG` = teleop cfg 복제 + `activate_contact_sensors=True`, `prim_path="{ENV_REGEX_NS}/Robot"`, `soft_joint_pos_limit_factor=0.98`, 자기충돌 on, solver 8/4, init z 0.961.
- 씬: 평면 지형(마찰 1.0), DistantLight 3000 + DomeLight 1000, `ContactSensorCfg("{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)`, `num_envs=4096, env_spacing=2.5`.
- 시뮬: `dt=0.005, decimation=4, episode_length_s=10, render_interval=4, sim.physics=PhysxCfg(gpu_max_rigid_patch_count=10*2**15)`.

| 보상 | 함수 | 가중 | 파라미터 |
|---|---|---|---|
| motion_global_anchor_pos | anchor pos 오차² exp | 0.5 | std 0.3 |
| motion_global_anchor_ori | anchor ori 오차² exp | 0.5 | std 0.4 |
| motion_body_pos | 재앵커 바디 pos 평균 오차² exp | 1.0 | std 0.3 |
| motion_body_ori | 재앵커 바디 ori 평균 오차² exp | 1.0 | std 0.4 |
| motion_body_lin_vel | 바디 선속도 평균 오차² exp | 1.0 | std 1.0 |
| motion_body_ang_vel | 바디 각속도 평균 오차² exp | 1.0 | std 3.14 |
| action_rate_l2 | | −0.1 | |
| joint_limit | `joint_pos_limits`(23 관절) | −10.0 | |
| undesired_contacts | 허용 외 바디 접촉 | −0.1 | 허용 = `Link_Ankle_Roll_(Left|Right)`, `Left_Hand`, `Right_Hand`, `[lr]_(thumb|index|middle|ring|little)_.*`; threshold 1.0 |

종료: `time_out`, `bad_anchor_pos_z_only`(0.25 m), `bad_anchor_ori`(0.8), `bad_motion_body_pos_z_only`(0.25 m, 바디 `Link_Ankle_Roll_Left/Right, Left_Hand, Right_Hand`).
이벤트: `physics_material`(startup, 정지마찰 0.3–1.6, 동마찰 0.3–1.2, 반발 0–0.5, 64 buckets), `randomize_joint_default_pos`(startup ±0.01, `default_joint_pos_nominal` 저장 — 내보내기가 읽음), `base_com`(startup, `base_link`, x ±0.025 y/z ±0.05), `push_robot`(interval 1–3 s, BeyondMimic VELOCITY_RANGE).

## 7. 학습 설정

- PPO (`IgrisTrackingPPORunnerCfg`): `num_steps_per_env=24`, `max_iterations=3000`(1단계), `save_interval=250`, `experiment_name="igris_c_tracking"`, `obs_groups={"actor":["policy"],"critic":["critic"]}`, `actor=RslRlMLPModelCfg(hidden_dims=[512,256,128], activation="elu", obs_normalization=True, distribution_cfg=GaussianDistributionCfg(init_std=1.0))`, `critic` 동일(분포 없음), algorithm `value_loss_coef 1.0, clip_param 0.2, entropy_coef 0.005, epochs 5, mini_batches 4, lr 1e-3 adaptive, gamma 0.99, lam 0.95, desired_kl 0.01, max_grad_norm 1.0`, `clip_actions=None`.
- 증류 (`IgrisTrackingDistillationRunnerCfg`): `num_steps_per_env=24`, `max_iterations=1500`, `save_interval=250`, `obs_groups={"student":["student"],"teacher":["policy"]}`, `student=RslRlMLPModelCfg([512,512,256,128], "elu", obs_normalization=True, GaussianDistributionCfg(init_std=0.1))`, `teacher=RslRlMLPModelCfg([512,256,128], "elu", obs_normalization=True, GaussianDistributionCfg(init_std=0.0))`(PPO actor 와 동일 구조여야 `actor_state_dict` 로드), algorithm `num_learning_epochs=2, learning_rate=1e-3, gradient_length=15, loss_type="mse"`. 실행: `train.py --task Igris-Tracking-Flat-v0 --distill --load_run <PPO run> --checkpoint model_3000.pt`.
- 학습 스크립트 `scripts/train.py`: Isaac Lab `train_rsl_rl.py` 흐름(hydra 없이 `load_cfg_from_registry`), `--motion_file`(필수, NPZ 절대경로) → `env_cfg.commands.motion.motion_file`, `--num_envs`, `--max_iterations`, `--seed`, `--distill`(증류 cfg 선택), `--load_run/--checkpoint`, `--headless`. 로그 `igris_c_wbt/logs/rsl_rl/<experiment>/<timestamp>_<run_name>/`, tensorboard.
- 백그라운드 실행: `nohup setsid ~/IsaacLab/isaaclab.sh -p scripts/train.py ... > logs/<run>.out 2>&1 &`; 진행은 tensorboard 스칼라(`Train/mean_reward`, `Episode_Termination/*`, `Metrics/motion/*`)를 `scripts/tail_tb.py`(tensorboard 로그 → 표) 로 확인.

## 8. 내보내기 `scripts/export_student.py` / `utils/exporter.py`

- 입력: 증류 체크포인트(`student_state_dict`) + env(메타데이터용). 그래프: `obs_normalizer`(Sub mean, Div std) → MLP(Gemm/Elu) → `actions`; `torch.onnx.export(opset 18, input_names=["obs"], output_names=["actions"], dynamic_axes={})`, 입력 shape (1,1601).
- 메타데이터(`onnx.StringStringEntryProto`, 리스트는 소수 3자리 CSV): `run_path, joint_names(23), joint_stiffness/joint_damping(23, 액추에이터 cfg 값 — 로브로스는 0.000 이었음, 우리는 실제 게인), default_joint_pos(nominal 23), command_names="motion", observation_group_names="student", observation_names(12), observation_history_lengths(20×5, 1×7), action_scale="0.25", anchor_body_name="base_link", body_name_patterns, resolved_body_names(14)`.
- 산출 `igris_c_wbt/exports/<run>/student.onnx`; sim_local 용 `sim_local/params_teleop_wbt.yaml`(`policy.onnx_path: /igris/igris_c_wbt/exports/<run>/student.onnx`, 나머지는 `params_teleop_wristhold.yaml` 과 동일). 검증: `--check` 로 onnx 로드·입출력 이름·shape 확인, 무작위 obs 에 대해 torch 학생과 ONNX(onnxruntime 있으면) 출력 일치 < 1e-4.

## 9. ③ 학습 단계

1. **1단계 단일 clip**: `box_pickup_clean.npz` → PPO 3000 iter(4096 env; OOM 시 2048) → 증류 1500 iter → ONNX → sim_local 재생(`gmr_pkl_pub.py --pkl box_pickup.clean.pkl`) → `replay_metrics.py`·영상. 성공 기준 §10.
2. **2단계 혼합**: `pkl_to_npz.py --segments qc/segments.jsonl --max-clips <N> --weight box_pickup.clean=10 …`(N 은 1단계 학습 속도로 결정, 초기 100 clip) + box_pickup → PPO 10000+ iter → 증류 → ONNX → box_pickup + AMASS 회귀 재생. 2단계 세부(N·가중·iter)는 1단계 결과로 정하고 계획에 후속 태스크로 둔다.

## 10. 검증과 완료 조건

| 단계 | 기준 |
|---|---|
| 유닛(sim 비의존, `~/IsaacLab/isaaclab.sh -p -m pytest tests`) | NPZ 이름 매핑·xyzw 변환·`body_pos_b` 재계산이 NPZ 의 34바디 `body_pos_b` 와 일치(<1e-4); 샘플러 확률이 clip 가중·실패 EMA 를 반영(합성 실패 후 해당 bin 확률 상승, 균일 바닥 유지); `motion_anchor_ori_b_yawfree` 가 C++ `MotionRootState` 의 numpy 재구현과 일치(무작위 쿼터니언 100개, <1e-5, wxyz↔xyzw 경계 포함); 학생 obs 항 순서·차원 표가 §5 와 일치; 내보내기 그래프 입출력 이름/shape |
| env 스모크 | `smoke_env.py --num_envs 16 --headless --motion_file box_pickup_clean.npz`: 200 step 무작위 액션 예외 없음, 그룹 차원 policy 130 / critic 256 / student 1601 출력, 종료율 로그 |
| 운동학 재생 | `replay_npz.py`: 레퍼런스를 `write_*_to_sim` 으로 구동하며 `robot_body_pos_b`(sim FK, 앵커 프레임) 와 `motion_body_pos_b`(NPZ) 차이 평균 < 1 cm, 최대 < 3 cm → 3.0 의 관절/바디 순서·프레임 규약이 NPZ 와 정합함을 증명 |
| 교사 스모크 | 300 iter: `Train/mean_reward` 상승, `Episode_Termination/anchor_pos+anchor_ori+ee_body_pos` 합 하락 |
| 교사 1단계 | 3000 iter 후 play 100 env: clip 끝까지 생존 ≥ 80 %, `Metrics/motion/error_body_pos` 평균 < 0.10 m, `error_anchor_pos` < 0.15 m |
| 증류 | 1500 iter 후 학생 play: 생존 ≥ 70 %, 학생-교사 액션 MSE(정규화 액션) < 0.05 |
| 배포 검증 | C++ 노드가 ONNX 로드(`action_hz=50`), sim_local 에서 기립 유지(z>0.7) 하며 box_pickup 정제본 재생 완주(낙상 없음); `replay_metrics.py`: 발 들림(>2 cm) 이벤트 ≥ 2 **또는** yaw 추종률 ≥ 50 %(−41° 기준). 미달이면 원인(교사 성능/증류 gap/sim 차이)을 리포트하고 2단계로 |

## 11. 리스크

| 리스크 | 대응 |
|---|---|
| xyzw/ProxyArray 함정 | 모든 `asset.data.*` 접근에 `.torch`, NPZ 경계에서 `convert_quat`, 유닛테스트로 6D 공식 검증 |
| 4096 env + 손가락 22 관절/충돌로 OOM·느림 | `--num_envs 2048`; 여전히 느리면 손가락 자기충돌 필터링(후속) |
| 교사가 잰걸음(3–4 cm, 0.3 s)을 못 배움 | 1단계 지표로 판단, 2단계에서 스텝 있는 AMASS 클립 혼합 |
| 증류 gap(히스토리 학생이 교사 못 따라감) | gradient_length·iter 조정, 학생 노이즈 축소 |
| C++ 필터 vs 학습 LPF 불일치 | 같은 차단주파수·1차 IIR 로 맞춤, sim_local 재생으로 확인 |
| 암시 PD 액추에이터 ≠ 로브로스 DC모터 | MVP 는 MuJoCo sim_local(위치 액추에이터) 검증이 목표. 실기 전 후속 스펙 |
| 클립 끝 리샘플로 에피소드 중 텔레포트 | BeyondMimic 동일 동작(학습엔 무해). 재생/play 는 `--no_resample` 플래그로 끝에서 홀드 |
