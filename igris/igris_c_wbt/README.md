# igris_c_wbt — IGRIS-C 전신 모션 트래킹 학습 (교사 PPO → 학생 증류 → 배포 ONNX)

BeyondMimic `whole_body_tracking` 의 Isaac Lab 3.0 / IGRIS-C 이식. 학생은 로브로스 배포 계약(관측 1601·액션 23·
ONNX `obs`→`actions`)을 그대로 따르므로 `igris_c_gmt_public` C++ 노드에 바로 꽂힌다.
설계: `../docs/superpowers/specs/2026-08-25-igris-c-wbt-training-design.md`, 계획: `../docs/superpowers/plans/2026-08-25-igris-c-wbt-training.md`.

## 설치 / 실행 환경

```bash
cd ~/IsaacLab && ./isaaclab.sh -p -m pip install -e /home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt   # 1회
IL=~/IsaacLab/isaaclab.sh            # Isaac Lab 3.0 (isaaclab 6.1.5, rsl-rl-lib 5.0.1, Isaac Sim 6.0)
NPZ=/home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz   # retargeting/tools/pkl_to_npz.py 산출
```

| 명령 | 역할 |
|---|---|
| `$IL -p -m pytest tests -q` | sim 비의존 테스트(쿼터니언·NPZ 로더·샘플러·ONNX 내보내기) |
| `$IL -p scripts/smoke_env.py --headless --num_envs 16 --motion_file $NPZ [--task Igris-Tracking-Flat-v0]` | env 스모크: 관측 차원 policy 130 / critic 256 / student 1601 |
| `$IL -p scripts/replay_npz.py --headless --motion_file $NPZ` | NPZ 운동학 재생 → sim FK 와 앵커 프레임 바디 위치 비교 |
| `$IL -p scripts/train.py --headless --task Igris-Tracking-Flat-v0 --motion_file $NPZ --run_name <name>` | 교사 PPO (4096 env, 3000 iter 기본) |
| `$IL -p scripts/train.py --headless --distill --task Igris-Tracking-Flat-Distill-v0 --motion_file $NPZ --load_run <교사 run> --load_checkpoint model_3000.pt --run_name <name>` | 학생 DAgger 증류 (교사 체크포인트 자동 로드) |
| `$IL -p scripts/play.py --headless --motion_file $NPZ --checkpoint <pt> [--distill] [--export exports/<run>/student.onnx]` | 평가(clip 처음부터 결정적 재생, 생존율·오차) + 학생 ONNX 내보내기 |
| `$IL -p scripts/tail_tb.py logs/rsl_rl/<experiment>/<run> [--every 250]` | tensorboard 스칼라 표 (백그라운드 학습 모니터) |

백그라운드 학습: `nohup setsid $IL -p scripts/train.py ... > logs/<name>.out 2>&1 < /dev/null &`.
배포 재생: `exports/<run>/student.onnx` → `sim_local/params_teleop_wbt.yaml`(`policy.onnx_path`) → `sim_local/README.md` 재생 절차.

## 구조

| 경로 | 내용 |
|---|---|
| `igris_c_wbt/assets/igris_c.py` | 배포 USD(56 바디/51 관절) + 암시 PD 액추에이터(teleop cfg 게인), `STUDENT_JOINT_NAMES`(23)·`TRACK_BODY_NAMES`(14) |
| `igris_c_wbt/motion/{quat,npz_motion,sampler}.py` | xyzw 쿼터니언·6D 표현 / 다중 clip NPZ 로더(이름 매핑, wxyz→xyzw) / clip 가중 적응 샘플러 |
| `igris_c_wbt/tasks/tracking/mdp/` | `MotionCommand`(재앵커·리셋·clip 끝 리샘플), 교사/학생 관측, C++ 필터 재현 LPF, 보상·종료·이벤트 |
| `igris_c_wbt/tasks/tracking/tracking_env_cfg.py` | 관측 그룹 policy/critic/student, BeyondMimic 보상·DR 값 |
| `igris_c_wbt/tasks/tracking/config/igris_c/` | `Igris-Tracking-Flat-v0`(PPO), `-Distill-v0`, `-Eval-v0` + rsl_rl cfg |
| `igris_c_wbt/utils/exporter.py` | 학생 ONNX(정규화 포함, opset 18, 로브로스 메타데이터 13 키) |

## 3.0 포팅에서 실제로 걸린 것

- 관측 매니저는 클래스 항의 `__call__` 시그니처로 파라미터를 검증한다 → `**kwargs` 불가, 서브클래스마다 명시적 시그니처.
- clip 끝 리샘플 시 `time_steps` 가 이미 범위 밖 → 실패 기록에 쓰면 CUDA device-side assert. clip 끝은 실패가 아니므로 기록 생략.
- 리셋 직후 첫 스텝의 종료/보상은 `_update_command` 전에 계산된다 → 리셋 시 재앵커 버퍼를 레퍼런스로 초기화(안 하면 첫 스텝 전 env 종료).
- 접촉 센서 `Robot/.*` 는 조인트 prim 도 잡아 경고를 낸다(무해). 센서 바디 56 = 로봇 바디 56 확인.
- 정책 관절 23 의 로브로스 "교차" 순서는 곧 Isaac Lab 의 articulation 관절 순서(BFS)라 매핑이 항등이다.

## 검증 결과

| 항목 | 결과 |
|---|---|
| pytest | 16 passed |
| env 스모크 (Eval / PPO env) | policy 130 / critic 256 / student 1601, 800 스텝 완주 |
| 운동학 재생 (`replay_npz.py`, box_pickup_clean) | body_pos_b 오차 mean 0.15 cm / max 0.88 cm, joint 오차 mean 0.007 rad |
| 교사 PPO 스모크 300 iter (4096 env, box_pickup_clean) | mean reward −1.1→17.4, 에피소드 길이 18→393 스텝, 10 s 완주율 2%→48%, 48k fps, 2.0–2.4 s/iter (3000 iter ≈ 1.75 h) |
| 교사 PPO 3000 iter (`box_teacher`, 1h43m) | 학습 말 mean reward 33.7, 10 s 완주율 97.4 %, body_pos 오차 4.4 cm, anchor_pos 0.136 m. **평가(100 env, clip 처음부터): 생존 100 %, anchor_pos 5.9 cm, body_pos 3.3 cm, joint 오차 노름 0.74 rad** |
| 학생 증류 1500 iter (`box_student`, 51 min) | behavior loss 2.5→0.018, 10 s 완주율 97.9 %. **평가: 생존 100 %, anchor_pos 7.3 cm, body_pos 3.5 cm.** ONNX `obs[1,1601]→actions[1,23]` opset 18, 메타 13 키 |
| **sim_local 재생 (C++ 노드 + MuJoCo, 학습 게인 학생)** | C++ 로드 OK(`action_hz=51`)이나 **LOW 인계 직후 붕괴**(z 0.885→0.16). 원인: `action.yaml` 배포 kp/kd 가 학습 stiffness 의 절반(허리 yaw·고관절 yaw·팔 60.8 vs 121.5, 허리 roll/pitch 100 vs 660/231, 발목 55 vs 93/78). **같은 학생을 Isaac Lab 에서 배포 게인(`Igris-Tracking-Flat-Eval-Deploy-v0`)으로 평가하면 생존 100 % → 5 %** → 게인 불일치로 확정. 대응: 배포 게인 env(`*-Deploy-v0`)로 교사·학생 재학습 |
| C++ 추론 로그 vs Isaac 관측 대조 (`params_teleop_wbt_log.yaml`, `scripts/dump_obs.py`) | 기립 구간에서 12 항 전부 정합: 6D 상대회전 ≈ 항등, 투영중력 (0,0,−1), 모션 항 동일, 히스토리 순서 oldest→newest 동일. 주의: C++ 는 HIGH 모드(홀드)에서도 정책을 계산해 인계 순간 `actions` 히스토리에 미적용 액션(±15)이 남아 있음 |
| 교사 PPO 3000 iter **배포 게인** (`box_teacher_deploy`, 2h13m) | 학습 말 mean reward 31.0, 10 s 완주율 94.7 %, body_pos 5.8 cm. **평가: 생존 100 %, anchor_pos 5.4 cm, body_pos 4.2 cm** |
| 학생 증류 **배포 게인** (`box_student_deploy`, 52 min) | behavior loss 0.022. **평가(배포 게인 env): 생존 100 %, anchor 5.8 cm, body 4.1 cm.** 그러나 sim_local 에서는 여전히 인계 직후 붕괴 |
| 원인 좁히기 (`play.py --start_default / --action_delay`) | HOME 자세에서 시작: 생존 **100 %**(초기 자세 아님). 액션 지연 2 스텝(40 ms): 95 %, **5 스텝(100 ms): 0 %** → **지연 취약**이 원인. sim 컨트롤러 중력보상 OFF 는 HOME 기립 자체가 안 돼 실험 불가 |
| 대응 | `*-Delay-v0`: 배포 게인 explicit PD(`DelayedPDActuatorCfg`, τ=kp·e−kd·q̇, effort 클리핑) + env 별 지연 0~20 물리스텝(0~100 ms) 무작위화로 교사·학생 재학습 (로브로스도 DelayedDCMotor 0~10 스텝) |

## ③1단계 종합 (2026-08-26 02:20) — 학습은 되나 배포 sim 갭이 남음

| 구성 | Isaac 평가 (100 env, 생존율) | sim_local (C++ 노드 + MuJoCo) |
|---|---|---|
| 교사 PPO 학습게인 (암시 PD) | **100 %** (body 3.3 cm) | — |
| 학생 증류 학습게인 | 100 % (body 3.5 cm) | 인계 직후 붕괴 z 0.16 |
| 학생 증류 배포게인(action.yaml kp/kd) | 100 % (body 4.1 cm) | 붕괴 z 0.12 |
| 학생 증류 배포게인+지연강건(explicit PD, 0~100 ms) | 96 % (body 6.2 cm) | 붕괴 z 0.13 |

**진단(모두 실측):** ① 관측 규약은 C++ 추론 로그와 Isaac 관측이 기립 구간 12 항 전부 정합 → 관측 아님.
② `--start_default`(HOME 자세 시작) Isaac 생존 100 % → 초기 자세 아님. ③ Isaac `--action_delay 5스텝(100 ms)`
생존 0 % 였으나, 지연 0~100 ms 무작위화로 재학습한 학생도 sim_local 은 여전히 붕괴 → 지연 단독 아님.
**남은 원인 = Isaac 의 (암시/explicit) PD 액추에이터가 배포 동역학과 다르다**: sim_local 은 C++ 300 Hz 컨트롤러
+ 중력보상 + MuJoCo `<position kp=2000>` 경로. 로브로스 배포 정책은 `DelayedDCMotorWithSlack`(지연 10 스텝
+ 슬랙 + 점성마찰 + 토크-속도 포락선)으로 학습됐다 — MVP 의 암시 PD 로는 이 sim-to-sim 갭을 못 메운다
(설계 스펙 §11 리스크 "암시 PD ≠ 로브로스 DC모터, 실기 전 후속 스펙"의 실현).

**결론:** 학습 env·교사 PPO·학생 증류·ONNX·C++ 로드까지 파이프라인 전부 검증. Isaac 안에서는 잘 추종(생존
94~100 %). 남은 것은 배포 sim 과의 동역학 일치(액추에이터 모델) — 별도 후속 작업. box_pickup 클립엔 스텝 회전이
없어 2단계(AMASS 혼합)로 스텝을 가르치는 건 이 갭 해결 후가 효율적.

## 기존 배포 정책(student_130) 대비 검토 (2026-08-26 02:30)

같은 C++ 노드·같은 pkl·같은 관측 계약에서 기존 student_130(sim_local 6분+ 안정 검증됨)을 재생·로깅해 우리 학생과 대조.

**1. 네트워크 크기가 작다.** 배포 student_130 = MLP `(1024, 512, 512, 256, 128)` 6층, 우리 = `(512, 512, 256, 128)` 5층.
로브로스 공개 코드 `student_policy.py` 의 `STUDENT_HIDDEN_DIMS=(512,512,256,128)` 를 따랐으나 실제 배포 ONNX 는 첫 층이 1024.
정규화 상수도 우리 쪽이 더 극단적(mean max 4.78 vs 2.58, std min 0.010 vs 0.027 — 분산 0에 가까운 관측 차원 증폭 위험).

**2. 관측·정책은 문제 없다(OOD 아님).** student_130 이 sim_local 에서 **실제로 서 있는** 322행 관측을 우리 정책에 먹이면
액션 |mean| 0.75(s130 자신은 1.32) — 우리 정책은 그 안정 상태를 이상하게 보지 않고 작은 액션(=현 자세 유지)을 낸다.
관측 항별 통계도 두 로그가 기립 구간에서 거의 동일(jp_rel·proj_grav·base_ang_vel·motion 항 전부 일치).

**3. 핵심 = 학습 동역학이 배포와 다르다(균형점 불일치).**
- student_130: 로브로스가 **배포와 같은 `DelayedDCMotorWithSlack`**(지연 10스텝+슬랙+점성마찰+토크·속도 포락선)로 학습 →
  큰 팔 액션(LEP 3.2·REP 3.7)을 내도 배포 sim 에서 그게 **균형점**이라 안정적으로 선다.
- 우리 학생: Isaac 암시/explicit PD 로 학습 → **작은 액션(0.75)으로 default 근처를 유지하려 하지만, 그 자세가 배포
  동역학(C++ 300 Hz 컨트롤러 + 중력보상 + MuJoCo `<position kp=2000>`)에서는 균형점이 아니라** 인계 즉시 넘어진다.
- 즉 정책의 공격성/관측이 아니라, **두 정책이 서로 다른 동역학의 균형을 배웠다.** 액션은 우리가 오히려 더 작다.

**결론 = sim-to-sim 갭의 원인은 액추에이터 모델.** 해결책은 로브로스 `DelayedDCMotorWithSlack`(igris_c_isaacsim_public
/robros_lab/actuators/) 을 Isaac Lab 3.0 으로 재구현해 교사·학생을 그 동역학으로 재학습하는 것. 부차적으로 학생 폭을
`(1024,512,512,256,128)` 로 키운다. (설계 스펙 §11 "암시 PD ≠ 로브로스 DC모터" 리스크의 구체적 해결 경로)

## DC모터 동역학 재학습 + 교차검증 (2026-08-26 06:30)

로브로스 `DelayedDCMotorWithSlack`(student_130 이 학습된 액추에이터, 게인 원본)으로 교사·학생 재학습.

| 평가 | 생존 | body 오차 |
|---|---|---|
| DC 교사 3000 iter (DC env) | 100 % | 3.5 cm |
| DC 학생 증류 1500 iter (DC env) | 100 % | 3.6 cm |
| DC 학생 → **sim_local(C++ 노드+MuJoCo)** | **붕괴 z 0.18** | — |

### 교차검증 (`scripts/play_onnx.py`) — 원인을 좁힘

임의 ONNX 를 Isaac env 에서 정책으로 재생:

| 정책 | Isaac DC env | Isaac 암시PD env | sim_local |
|---|---|---|---|
| **배포 student_130** | **생존 100 %** (body 5.4 cm) | 생존 100 % | **선다**(실측, z 0.88) |
| 우리 DC 학생 | 생존 100 % | — | 붕괴 z 0.18 |

**결론: 우리 Isaac env 는 정상이다.** 배포 정책 student_130 이 우리 env(DC·암시 게인 무관)에서 100 % 생존하므로
관측 계약·바디 순서·env 구성은 배포와 정합한다. 그런데 **같은 두 정책이 sim_local(MuJoCo + C++ 컨트롤러)에서는
student_130 만 서고 우리 학생은 무너진다.** → 남은 갭은 **우리 Isaac(PhysX) 학습 sim ↔ sim_local(MuJoCo+C++) 사이의
sim-to-sim transfer 강건성**이며, 세부 후보:
1. **C++ 중력보상**: sim_local 은 `GravityCompensationModule` 로 정책 토크 + 중력보상 토크를 더한다(robot.yaml). 우리
   Isaac 학습엔 중력보상이 없어, 배포에서 예상 못한 토크가 더해진다(중력보상 OFF 시 HOME 기립 자체가 안 돼 대조 실험은 불가했음).
2. **물리엔진 차이**: PhysX(학습) vs MuJoCo 3.2.7(배포) — 접촉·마찰·적분.
3. **DR 강도**: student_130 은 이 transfer 에 강건(로브로스가 더 넓은 DR 또는 실기 튜닝), 우리 정책은 Isaac 동역학에 과적합.

즉 **액추에이터 게인·지연·슬랙을 맞춰도(맞췄다) 부족**하며, 배포 sim 자체(중력보상 포함 제어 경로 + MuJoCo)를 학습에
반영하거나 DR 을 대폭 강화해야 한다. 이건 로브로스가 실기 배포까지 튜닝한 부분의 재현 — 며칠 규모 연구 작업.

## 다음 단계: 중력보상 반영 (설계 확정, 미구현 — 2026-08-26 06:45)

sim_local C++ 컨트롤러 중력보상 = **RBDL 중력 토크 g(q) × 관절별 gain**(`configs/controller/params.yaml:335` gravity_comp_gain):
허리3 + 양팔14 + 목2 = **19관절 1.0, 다리12 = 0.0**. 정책 23관절 기준 **팔·허리 11관절만** 중력보상(다리 없음).
우리 정책은 이 관절들에서 PD 로 직접 중력을 이기도록 학습 → sim_local 에서 중력보상이 더해지면 과잉 토크로 튕김.

**구현 방법(확정, Isaac Lab pink IK 액션 항 패턴 그대로):**
- `articulation.data.gravity_compensation_forces.torch` → g(q) **양수**(= 중력을 상쇄하는 FF, 그대로 더함). shape
  `(N, num_base_dofs + num_joints)`, floating base 는 `num_base_dofs=6` 이므로 `[:, num_base_dofs + joint_ids]` 로 슬라이스.
- **ActionTerm 으로 구현**(권장): `apply_actions()` 가 decimation 서브스텝마다 호출됨(`manager_based_rl_env.py:217`).
  매 서브스텝 g(q) 재계산 → `set_joint_effort_target_index(target=g[:, arm_waist_ids], joint_ids=arm_waist_ids)`
  (effort_target 버퍼는 explicit 액추에이터의 PD 출력에 **더해지는** FF, 덮어쓰기 semantics지만 정책이 effort 를
  안 쓰므로 무해). 템플릿: `isaaclab/envs/mdp/actions/pink_task_space_actions.py:304-343`(`_apply_gravity_compensation`).
- gain 은 팔·허리 1.0, 다리 0.0 → `set_joint_effort_target_index` 를 팔·허리 관절 id 로만 호출. RBDL↔Isaac 관절 순서
  매핑 주의(`find_joints`), 부호는 C++ 가 `+g` 를 더하는지 확인 필요.

**검증 순서:** 중력보상 env(`*-GC-v0`) 만든 뒤 (1) 기존 학생/우리 학생을 그 env 에서 `play_onnx.py` 로 평가 —
우리 학생(중력보상 없이 학습)이 무너지고 student_130 이 서면 가설 확정, (2) 교사·학생 재학습 → sim_local.
Newton 백엔드는 `gravity_compensation_forces` 미구현이나 우리는 PhysX 라 무관.

## 2026-08-26 14:30 재검증 — sim_local 붕괴는 스택 결함이었다, 남은 건 클립 끝 홀드

06:08 까지의 "모든 학생이 sim_local 인계 즉시 붕괴"는 sim_local 스택 결함(GMT 노드 ORT 스레드 폭주 + MuJoCo 물리 스레드 SCHED_OTHER) 아래서 측정된 것.
스택 수정(`igris_c_gmt_public/src/modules/onnx_runner.cpp` 1스레드 + `sim_local/rt_physics.sh` 물리 스레드 FIFO 50, `sim_local/README.md` 참고) 뒤
같은 ONNX·같은 params·같은 컨트롤러/MuJoCo 바이너리로 `sim_local/run_replay.sh` 재실행(06:08 런과의 차이는 그 둘뿐, `git diff` 로 확인).
런 중 물리 스레드 FF 50, Control 300 Hz, action_hz 50, 추론 0.2 ms 확인. 로그는 `sim_local/logs/reval_0826/`, 영상·npz 는 `sim_local/videos/*_v2|v3*`.

| 정책 (`params_teleop_*.yaml`) | 06:08 (패치 전) | 재검증 (패치 후) | 비고 |
|---|---|---|---|
| student_130 (대조, `wristhold`) | 선다 | 선다, z 최소 0.73, yaw −1°, 스텝 0 | 정제 A/B 표와 동일 재현 → 파이프라인 정상 |
| **DC 학생 `box_student_dc` (`wbt_dc`)** | 붕괴 z 0.10 (t=0) | **클립 15 s 생존 ×2** (z 최소 0.67 / 0.78, 스쿼트 추종, yaw 추종 93 %, 스텝 3~10 cm) | 낙상은 클립 종료 후 홀드 구간(18.0 s / 20.6 s) |
| 학습게인 학생 `box_student` (`wbt`) | 붕괴 | 붕괴 z 0.09 (인계 즉시) | 암시 PD·학습 게인 |
| 배포게인 학생 `box_student_deploy` (`wbt_deploy`) | 붕괴 | 인계는 버팀(z 0.87) → 11 s 낙상 | 암시 PD·배포 게인 |
| 지연강건 학생 `box_student_delay2000` (`wbt_delay`) | 붕괴 | 붕괴 ×2 (인계 +1~3 s) | 두 런 모두 인계 직후 8~10 s 간 Control 2~6 Hz 동반 — 인과 미확정 |

**결론:** 액추에이터(DC) 재학습과 스택 수정 **둘 다** 필요했다. DC 학생은 sim_local(중력보상 포함 C++ 경로 + MuJoCo)에서 이미 서므로
"다음 단계: 중력보상 반영" 가설의 전제(우리 학생은 중력보상이 더해지면 튕긴다)는 약해졌다 — 우선순위 하락.
06:08 런의 컨테이너 로그도 LOW 구간 Control 300 Hz·LowCmd 50 Hz 였으므로, 붕괴 기전은 평균 Hz 저하가 아니라 ORT 스핀 스레드(코어 고정 24개)가
정책 노드 타이밍에 준 영향으로 추정(미확정; 확정하려면 패치 하나씩 되돌린 A/B 필요).

### 남은 문제: 클립 종료 후 홀드 구간 낙상 — 미학습·미평가 구간 (Isaac 재현)

`gmr_pkl_pub.py --no-loop` 는 클립이 끝나면 마지막 프레임을 반복 발행한다. DC 학생은 정확히 이 구간에서 넘어졌다(클립 끝 17.9 s → 낙상 18.0 s / 20.6 s).
학습 env 는 클립 끝에서 다른 프레임으로 재샘플(텔레포트, `mdp/commands.py _update_command`)하고, 평가 env 는 홀드하지만 `episode_length = 클립 길이`라
홀드 구간이 학습·평가 어디서도 나온 적이 없다. `scripts/play_onnx.py --hold_s N`(추가) 으로 Isaac `Eval-DC-v0` 에서 확인:

| 정책 | hold 0 s | **hold 5 s** |
|---|---|---|
| student_130 | 100 % | **100 %** |
| DC 학생 | 100 % (body 3.6 cm) | **12 %** (body 4.9 cm) |

**다음 단계(우선):** 학습 에피소드에 클립 끝 홀드 N 초를 포함(끝 프레임 정지 구간을 `time_steps` 클램프로 유지, 재샘플 지연)하거나
NPZ 끝에 정지 프레임을 덧붙여 재학습 → `play_onnx.py --hold_s 5` 로 게이트(≥ student_130) → `run_replay.sh` 로 sim_local 확인.
부차: 배포게인 학생이 인계는 버티고 11 s 에 넘어진 것은 DC 동역학 없이도 스택 수정만으로 인계 붕괴가 사라졌다는 뜻 → 게인/지연 실험을 다시 해석할 것.
