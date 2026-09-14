# GMT 계열 Isaac Lab 학습 → MuJoCo sim2sim 검증 인계

작성/파일 대조: 2026-09-10. 대상 실험: 2026-08-25~26 `igris_c_wbt` 교사 PPO → 학생 증류 → GMT C++ 배포 노드 → MuJoCo. 이 문서는 기존 로그·설정·NPZ를 조사한 결과이며, 이번 작성 과정에서 학습이나 시뮬레이션을 다시 실행하지 않았다.

## 1. 먼저 알아야 할 결론

- **학습·증류·ONNX export·C++ 로드와 MuJoCo 클립 구간 생존까지 기록이 있다.** DC모터 학생 `box_student_dc`는 런타임 수정 후 두 번 모두 평가 창 2.8~17.8초에서 z ≥ 0.5 m를 유지했다.
- **sim2sim 전체 성공은 아니다.** 클립 끝 홀드에서 각각 녹화 시작 후 17.9745초 / 20.5770초에 z < 0.5 m가 됐다. Isaac에서도 동일 학생은 `hold_s=5` 생존 12%, 대조 `student_130`은 100%였다.
- **초기 ‘액추에이터/중력보상 때문에 전부 즉시 붕괴’ 결론을 그대로 인용하지 말 것.** ORT 스레드 제한 + MuJoCo 물리 FIFO 승격 후 결과가 바뀌었다. 각 패치의 독립적인 인과 효과는 분리 A/B가 없어 미확정이다.
- v2 yaw 추종률은 **−91%**, v3는 **93%**다. 두 번 생존했다고 회전 추종까지 두 번 성공한 것은 아니다.
- 하드웨어 검증 결과는 이 문서의 범위에 없다.

정본 서술: [WBT README의 시간순 실험 기록](../igris_c_wbt/README.md), [sim_local 재검증 기록](../sim_local/README.md). 아래 수치는 가능한 경우 원본 산출물로 대조했다.

## 2. 혼동하면 안 되는 두 Isaac 경로

| 구분 | 이 문서의 재학습/sim2sim | 별도 GMT walk 검증 |
|---|---|---|
| 코드 | `igris/igris_c_wbt` | `igris/igris_c_isaacsim_public` |
| 기록된 런타임 | Isaac Lab 3.0 계열, `isaaclab 6.1.5`, Isaac Sim 6.0, `rsl-rl-lib 5.0.1` | Isaac Sim 5.1 |
| 정책 | 자체 교사/학생 `box_*`, 대조 `student_130.onnx` | `student_108.pt`, iter 2400 |
| 모션 | `box_pickup_clean.npz` / `box_pickup.clean.pkl` | `recorded_walk_2.npz` |
| 의미 | Isaac에서 학습한 학생을 C++/DDS/MuJoCo에서 평가 | 배포 계열 정책을 Isaac 내부에서 평가 |

별도 경로 출처: [GMT Isaac 검증 HTML](gmt-isaac-validation-stack.html). 여기의 버전·USD·관측 설명을 WBT 런에 섞지 말 것. 특히 WBT 학생 이력은 **20프레임**이다. 버전 표는 당시 README에 기록된 값이며 현재 설치 버전 확인 결과가 아니다.

## 3. 실행 경로와 입출력 계약

```text
box_pickup.clean.pkl ──변환──> box_pickup_clean.npz
                                  │
                         Isaac Lab / GPU PhysX
                         교사 PPO → 학생 증류
                                  │
                         student.onnx (정규화 포함)
                                  │
PKL → gmr_pkl_pub.py → ROS2 /gmr/teleop/retarget_frame
                                  │
LowState → GMT C++ 관측 → ONNX 50 Hz → LowCmd
   ↑                                      │
   └─ MuJoCo + SHM/bridge_sim ← C++ controller 300 Hz
```

Isaac 경로에는 SDK/DDS/C++ 컨트롤러가 없다. MuJoCo 경로에는 관절공간/모터공간 변환, 중력보상, 명령 지연과 실시간 스케줄링이 추가된다. 따라서 동일 ONNX와 관측 차원만으로 두 동역학이 같다고 판단하면 안 된다.

| 항목 | 계약 |
|---|---|
| ONNX | `obs[1,1601]` → `actions[1,23]`, opset 18, 정규화 내장 |
| Isaac 교사 / critic | 130 / 256차원 |
| 학생 관측 | `(23 joint_pos + 23 joint_vel + 3 gravity + 3 angular_vel + 23 previous_action) × 20 = 1500`, 모션 101차원 추가 |
| 모션 101차원 | 관절 pos 23 + vel 23 + anchor z 1 + yaw 제거 상대회전 6 + 14바디 위치 42 + anchor 선속도 3 + 각속도 3 |
| 이력 | 항별 oldest → newest. C++와 정지 기립 구간 12항 대조 기록 있음; 모든 동적 상태에서의 완전 동등성 증명은 아님 |
| 액션 | `q_target = q_default + 0.25 × action`; 정책 23관절과 SDK 31관절을 이름/순서로 매핑 |
| 쿼터니언 | NPZ 입력 wxyz → WBT 내부 xyzw 변환. ROS root rotation은 wxyz |
| anchor/body | WBT 계약 anchor `base_link`; MuJoCo root는 `pelvis`. 이름만으로 동일 프레임으로 취급하지 말 것 |
| 필터 | joint velocity 16 Hz, IMU angular velocity 50 Hz, reference joint/anchor velocity 8 Hz |
| 모션 수신 | 50 fps, timeout 100 ms, `motion_mode=live`, `action_hz≈50` 확인 |

정확한 순서는 [자산의 STUDENT_JOINT_NAMES / TRACK_BODY_NAMES](../igris_c_wbt/igris_c_wbt/assets/igris_c.py), [관측 설정](../igris_c_wbt/igris_c_wbt/tasks/tracking/tracking_env_cfg.py), [배포 params](../sim_local/params_teleop_wbt_dc.yaml), [GMT obs.yaml](../igris_c_gmt_public/config/obs.yaml)을 사용한다. C++가 HOME에서도 계산한 미적용 액션이 이력에 남는 인계 특성도 기록돼 있다.

## 4. 당시 Isaac Lab configuration

현재 Python 기본값보다 **실제 런이 저장한 YAML을 우선**한다.

- 교사: [2026-08-26_02-51-05_box_teacher_dc/env.yaml](../igris_c_wbt/logs/rsl_rl/igris_c_tracking/2026-08-26_02-51-05_box_teacher_dc/params/env.yaml), [agent.yaml](../igris_c_wbt/logs/rsl_rl/igris_c_tracking/2026-08-26_02-51-05_box_teacher_dc/params/agent.yaml)
- 학생: [2026-08-26_05-07-25_box_student_dc/env.yaml](../igris_c_wbt/logs/rsl_rl/igris_c_tracking_student/2026-08-26_05-07-25_box_student_dc/params/env.yaml), [agent.yaml](../igris_c_wbt/logs/rsl_rl/igris_c_tracking_student/2026-08-26_05-07-25_box_student_dc/params/agent.yaml)

| 환경 | 값 |
|---|---|
| task | 교사 `Igris-Tracking-Flat-DC-v0`, 학생 `Igris-Tracking-Flat-Distill-DC-v0`, 평가 `Igris-Tracking-Flat-Eval-DC-v0` |
| seed / device | 42 / `cuda:0` (학습 저장 YAML) |
| physics / policy | dt 0.005 s = 200 Hz, decimation 4 → 50 Hz |
| 병렬 env / spacing | 4096 / 2.5 m, 평가 기본 100 env |
| 학습 episode | 10초; clip 끝 재샘플 |
| 평가 | clip 처음부터, 끝 프레임 hold; push 제거, 학생 관측 noise OFF. startup 마찰/COM 등의 DR은 남으므로 완전 무작위성 제거 평가는 아님 |
| USD | `igris_c_isaacsim_public/source/robros_lab/robros_lab/assets/robots/robros/igris_c/from_urdf/usd/extras/wrist_hand_independent/igris_c.usd` |
| articulation | 기록상 56 bodies / 51 joints, self collision ON, solver position 8 / velocity 4 |
| 초기 기본자세 | root z 0.961 m, hip pitch −0.2, knee 0.3, ankle pitch −0.1 rad; 학습 reset은 모션 자세 및 perturbation 사용 |
| 평면 재질 | static/dynamic friction 1.0/1.0, restitution 0, combine multiply |
| GPU PhysX | `gpu_max_rigid_patch_count=10*2**15` |
| DR | static friction 0.3~1.6, dynamic 0.3~1.2, restitution 0~0.5, 64 buckets; joint default ±0.01 rad; COM x ±0.025 / y,z ±0.05 m |
| push | 1~3초 간격, linear x/y ±0.5, z ±0.2 m/s; angular roll/pitch ±0.52, yaw ±0.78 rad/s |
| 종료 | anchor z 오차 >0.25 m; 손/발 z 오차 >0.25 m; reference/robot local gravity의 z성분 차이 >0.8; timeout 별도 |

종료의 `0.8`은 각도 rad 임계값이 아니다. [terminations.py](../igris_c_wbt/igris_c_wbt/tasks/tracking/mdp/terminations.py)의 실제 식을 따른다.

### DC 액추에이터와 배포 게인

DC 학습은 `DelayedDCMotorWithSlack`의 지연 0~10 물리스텝(0~50 ms), slack, 점성마찰, 토크-속도 제한을 사용한다. DC 학습 게인은 배포 LowCmd 게인과 숫자가 같지 않다. 별도 `Deploy` 실험과 구분한다.

| 관절군 | DC 학습 kp / kd | 배포 LowCmd kp / kd |
|---|---:|---:|
| hip pitch / knee | 118.435253 / 15.079645 | 동일 |
| hip roll | 122.136354 / 10.367256 | 동일 |
| hip yaw / waist yaw / shoulder / elbow | 121.514570 / 6.077864 | 60.757285 / 4.297699 |
| waist roll | 660.634418 / 34.67 | 100 / 5.5 |
| waist pitch | 230.579719 / 12.10 | 100 / 5.5 |
| ankle pitch | 93.373568 / 14.863025 | 55 / 9 |
| ankle roll | 77.634366 / 12.355893 | 55 / 9 |
| wrist | USD 암시 드라이브 게인 | 30 / 3 |

hip pitch/knee torque limit 150 Nm, hip roll 120 Nm, yaw/팔 60 Nm. Slack은 hip pitch/knee 및 ankle pitch 0.02~0.05 rad, ankle roll 0.02~0.04 rad, 나머지 DC군 0~0.02 rad. 관절별 armature/friction/viscous friction/PLA torque limit 전체값은 위 저장 `env.yaml` 및 [igris_c.py](../igris_c_wbt/igris_c_wbt/assets/igris_c.py)에 있다. 손목/손가락은 DC군에 포함되지 않는다.

### 학습 설정

| 항목 | 교사 PPO | 학생 증류 |
|---|---|---|
| iterations / rollout | 3000 / 24 steps per env | 1500 / 24 |
| MLP hidden | actor/critic `[512,256,128]` | student `[512,512,256,128]`, teacher `[512,256,128]` |
| activation / normalization | ELU / ON | ELU / ON |
| learning rate | 0.001 adaptive | 0.001 Adam |
| algorithm | epochs 5, minibatches 4, clip 0.2, entropy 0.005, gamma 0.99, lambda 0.95, KL 0.01, max grad norm 1 | MSE, epochs 2, gradient length 15 |
| save interval | 250 | 250 |

README에는 학생 첫 층 1024 확대 제안이 있지만, **실제 DC 학생 저장 YAML은 512로 시작한다.** 제안과 실행값을 혼동하지 말 것.

## 5. MuJoCo / C++ / Docker configuration

당시 [dc_v3 sim.log](../sim_local/logs/reval_0826/box_pickup_wbt_dc_v3_logs/sim.log)에서 MuJoCo **3.2.7**, 모델 경로 및 `floating_base → pelvis`가 확인된다. 현재 파일의 세부값은 이후 변경됐을 수 있어 당시 바이너리/XML의 완전한 고정 스냅샷으로 간주하지 않는다.

| 항목 | 설정 / 확인 위치 |
|---|---|
| container | `igris-sim`, image `igris-sim:jazzy`, Ubuntu 24.04 / ROS 2 Jazzy 기록 |
| mounts | host `igris` → `/igris`, `igris/configs` → `/robros/configs`; sim_local robot.yaml와 CycloneDDS XML을 별도 read-only mount |
| runtime 권한 | shm 2 GB, memlock unlimited, rtprio 99, `SYS_NICE`; GPU runtime 있으면 `--gpus all` |
| GUI | 기본 Xvfb `DISPLAY=:99`; replay 렌더 `MUJOCO_GL=egl` |
| network | Docker 기본 네트워크, DDS domain 0, namespace `igris_c_001`, NIC autodetermine. 이 재생 경로에 Redis는 필수 아님 |
| ROS 환경 | `/opt/ros/jazzy/setup.bash`, `/igris/ws/install/setup.bash`, 정책은 `/igris/gmt_ws/install/setup.bash` 추가 |
| DDS 환경변수 | `CYCLONEDDS_URI=file:///robros/configs/cyclonedds/cyclonedds_local.xml` |
| robot config | `/robros/configs/robot.yaml` ← [sim_local/robot.yaml](../sim_local/robot.yaml) |
| URDF | `/igris/igris_c_description_public/urdf/igris_c_rcv_hand_ctrl.urdf` |
| MJCF | `/igris/sim_local/igris_c_v2_rcv_hand.xml`, pelvis root, parallel `true`, fixed `false` |
| current MJCF solver | dt 0.00047619048 s ≈ 2100 Hz, Newton, dense Jacobian, elliptic cone, iterations 100, tolerance 1e−7, noslip iterations 0 |
| current contact | friction `1 0.005 0.0001`, condim 3, solref `0.01 1` |
| 제어 주기 | 물리 7스텝당 상태 → 300 Hz, 명령 큐 10 물리스텝, 정책 50 Hz |
| 중력보상 | `GravityCompensationModule.enabled=true`; 관절 gain은 controller/params.yaml, 기록상 허리·팔·목 19관절 1, 다리 12관절 0 |
| 정책 params | [params_teleop_wbt_dc.yaml](../sim_local/params_teleop_wbt_dc.yaml) → [action_wrist_hold.yaml](../sim_local/action_wrist_hold.yaml) |
| ONNX | `/igris/igris_c_wbt/exports/box_student_dc/student.onnx` |
| ORT | intra-op 1, inter-op 1, `session.intra_op.allow_spinning=0` |
| scheduling | 실행 스크립트는 정책을 컨테이너의 마지막 4 CPU에 `taskset`; `bringup.sh`는 MuJoCo 물리 스레드를 FIFO 50으로 올리도록 시도한다. 컨트롤러 FIFO 68~70은 별도 부하 실험 기록이다. 성공한 v3 실행의 실제 affinity/FIFO 스냅샷은 남아 있지 않다. |

소스: [up.sh](../sim_local/up.sh), [MJCF](../sim_local/igris_c_v2_rcv_hand.xml), [rt_physics.sh](../sim_local/rt_physics.sh), [ONNX runner](../igris_c_gmt_public/src/modules/onnx_runner.cpp).

MuJoCo `<position kp=2000>`을 학습 kp에 그대로 복사하지 말 것. 배포 경로는 정책 PD/중력보상/모터 변환/시뮬 actuator를 포함한다. 또한 이 실험은 전신 GMT가 제어하는 **LOW**이며, 팔만 외부 제어하는 WALK_LOW 실험과 다르다. 베이스는 자유롭게 둔다.

## 6. 다른 에이전트의 재현 절차

### A. 파일과 런타임 확인

2026-09-10 확인상 DC ONNX, 저장 YAML, 텍스트 로그, MuJoCo NPZ/MP4는 존재한다. 원래 run 경로의 `model_3000.pt`, `model_1500.pt`는 없다. 기존 ONNX 교차평가는 가능하지만, PT 기반 재평가/export는 체크포인트 복구 또는 재학습이 필요하다.

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt
IL="$HOME/IsaacLab/isaaclab.sh"
NPZ=/home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz
"$IL" -p -m pip show isaaclab isaacsim rsl-rl-lib onnxruntime
"$IL" -p -m pip install -e .
"$IL" -p scripts/smoke_env.py --headless --num_envs 16 \
  --task Igris-Tracking-Flat-Eval-DC-v0 --motion_file "$NPZ"
"$IL" -p scripts/replay_npz.py --headless --motion_file "$NPZ"
```

설치 명령은 위 버전의 Isaac 전용 환경에서만 실행한다. 시스템 Python/다른 CUDA 환경에 설치하지 않는다. USD의 절대경로와 구성 레이어·mesh도 필요하다. 과거 스모크는 800스텝, NPZ FK 오차 mean 0.15 cm / max 0.88 cm 기록이 있다.

### B. 기존 ONNX를 먼저 교차평가

```bash
for POLICY in exports/box_student_dc/student.onnx \
  ../igris_c_gmt_public/models/wbc_teleop/student_130.onnx; do
  for HOLD in 0 5; do
    "$IL" -p scripts/play_onnx.py --headless \
      --task Igris-Tracking-Flat-Eval-DC-v0 --num_envs 100 \
      --motion_file "$NPZ" --onnx "$POLICY" --hold_s "$HOLD"
  done
done
```

`ONNX_EVAL` JSON을 보관한다. survival은 한 번이라도 `terminated`된 env를 제외한 비율이다. error는 각 시점 생존 env 평균을 시간 평균한 것이므로, 낙상 env까지 포함한 전체 오차가 아니다. 이 스크립트는 motion fps와 50 Hz policy step이 맞는 전제이며, 다른 fps 모션은 먼저 변환/정합을 확인한다.

### C. 재학습이 필요한 경우

다음은 당시 설정으로 새 run을 만드는 명령이다. 기존 실험 이름과 export 파일을 덮어쓰지 않는다.

```bash
"$IL" -p scripts/train.py --headless --task Igris-Tracking-Flat-DC-v0 \
  --motion_file "$NPZ" --num_envs 4096 --seed 42 \
  --max_iterations 3000 --run_name box_teacher_dc_repro

# 실제 생성된 timestamp 디렉터리명으로 지정
TEACHER_RUN='<timestamp>_box_teacher_dc_repro'
"$IL" -p scripts/train.py --headless --distill \
  --task Igris-Tracking-Flat-Distill-DC-v0 --motion_file "$NPZ" \
  --num_envs 4096 --seed 42 --max_iterations 1500 \
  --load_run "$TEACHER_RUN" --load_checkpoint model_3000.pt \
  --run_name box_student_dc_repro

STUDENT_PT='logs/rsl_rl/igris_c_tracking_student/<timestamp>_box_student_dc_repro/model_1500.pt'
"$IL" -p scripts/play.py --headless --distill \
  --task Igris-Tracking-Flat-Eval-DC-v0 --motion_file "$NPZ" \
  --checkpoint "$STUDENT_PT" --export exports/box_student_dc_repro/student.onnx
```

실제 저장된 체크포인트 파일명을 확인한 뒤 사용한다. export 후 B의 hold 0/5 평가를 새 ONNX에 반복한다. 당시 학습 구성을 그대로 반복하면 홀드 실패도 남을 수 있다. 홀드 학습 추가는 기존 완료 작업이 아니라 후속 개선 과제다.

### D. MuJoCo 재생

[run_replay.sh](../sim_local/run_replay.sh)는 기존 `igris-sim`의 정책/시뮬 프로세스를 종료하고 다시 시작한다. 전용 시뮬 컨테이너에서 실행한다. `up.sh`도 같은 이름의 컨테이너를 삭제·재생성한다.

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/sim_local
LOW_MODE=low DUR=22 ./run_replay.sh \
  /igris/retargeting/teleop/box_pickup.clean.pkl \
  /igris/sim_local/params_teleop_wbt_dc.yaml \
  box_pickup_wbt_dc_repro
```

대조는 params를 `params_teleop_wristhold.yaml`로 바꾸고 새 출력 이름으로 실행한다. 재학습 ONNX는 별도 params 복사본의 `policy.onnx_path`만 새 경로로 바꾼다.

스크립트 내부 순서:

1. simulator/bridge/controller launch → 정책 launch → PKL 첫 프레임 hold.
2. `sim resume` → 물리 FIFO 50 → `torque on` → `mode home` → `sim reset` 반복.
3. base z > 0.7 m 확인 후 `mode low`; 인계 후 z 및 `ROBOT_STATE_LOW`, `action_hz≈50` 확인.
4. 30 Hz state recorder 시작 → trigger → PKL 50 Hz 재생 → 끝 프레임 hold.
5. `videos/<name>.npz`, `.metrics.txt`, `_replay.mp4` 생성.

호스트 지표 계산은 `$HOME/miniconda3/envs/gmr/bin/python`을 사용한다. GUI 시뮬은 Xvfb, 별도 렌더는 EGL이다. `bringup.sh`는 RT 승격 실패를 무시하고 인계 후 붕괴를 경고만 하므로 **스크립트 종료코드 0을 성공 판정으로 사용하지 않는다.** `/tmp/sim.log`, `/tmp/policy.log`, `/tmp/pub.log`, `/tmp/rec.log`는 다음 실행이 지우므로 매 런 직후 별도 보관한다.

## 7. 확인된 결과와 증거

| 실험 | Isaac | 수정 후 MuJoCo |
|---|---|---|
| 원래 학습게인 학생 | 생존 100%, body 3.5 cm 기록 | 인계 즉시 붕괴 |
| Deploy 학생 | 생존 100%, body 4.1 cm 기록 | 인계 후 약 11초 낙상 |
| Delay 학생 | 생존 96%, body 6.2 cm 기록 | 1~3초 낙상; Control 2~6 Hz 동반하여 정책 원인 확정 불가 |
| DC 학생 hold 0 | 생존 100%, anchor 6.336 cm, body 3.582 cm 원본 | v2/v3 클립 평가 창 생존 |
| DC 학생 hold 5 | 생존 12%, anchor 9.692 cm, body 4.936 cm 원본 | 끝 홀드 구간 낙상 |
| student_130 hold 0 / 5 | 모두 100%, body 5.481 / 4.861 cm 원본 | 대조 기립 유지 기록 |

Isaac 원본: [isaac_hold_results.txt](../sim_local/logs/reval_0826/isaac_hold_results.txt).

| MuJoCo 런 | 평가 창 z 최소 | yaw 추종률 | 최초 z <0.5 m (녹화 상대시각) | 산출물 |
|---|---:|---:|---:|---|
| DC v2 | 0.674 m | −91% | 17.9745 s | [metrics](../sim_local/videos/box_pickup_wbt_dc_v2.metrics.txt), [NPZ](../sim_local/videos/box_pickup_wbt_dc_v2.npz), [영상](../sim_local/videos/box_pickup_wbt_dc_v2_replay.mp4) |
| DC v3 | 0.775 m | 93% | 20.5770 s | [metrics](../sim_local/videos/box_pickup_wbt_dc_v3.metrics.txt), [NPZ](../sim_local/videos/box_pickup_wbt_dc_v3.npz), [영상](../sim_local/videos/box_pickup_wbt_dc_v3_replay.mp4) |

`metrics` 창은 2.8~17.8초, 각 452샘플이다. 전체 NPZ는 약 22초 / 660샘플이며 `t`, `base[N,7]`, `q[N,31]`, `joint_names[31]`가 있다. yaw 추종률은 보고된 yaw 변화 비율이며 일반적인 추종 정확도 백분율로 읽지 않는다. `t0` trigger offset 없이 녹화시각을 모션시각으로 해석하지 않는다.

전체 구간 낙상 재확인:

```bash
python3 - <<'PY'
import numpy as np
for v in (2, 3):
    d = np.load(f'videos/box_pickup_wbt_dc_v{v}.npz')
    assert d['base'].shape == (len(d['t']), 7)
    fallen = np.flatnonzero(d['base'][:, 2] < 0.5)
    print(v, 'first_fall_s=', float(d['t'][fallen[0]]) if len(fallen) else None)
PY
```

위 검사는 문서 작성 중 실제 실행해 표와 일치함을 확인했다.

## 8. 추가 근거 감사: 게인·시간·DC 액추에이터·LOW 인계

이 절은 설정값을 다시 나열하는 대신, 질문한 항목마다 **확인됨 / 추론 / 자료 없음**을 구분한다. 가장 중요한 결론은 다음과 같다.

- 허리 `100/5.5`, 발목 `55/9`를 학습 게인에서 좌표변환해 계산했다는 코드·수식·실험 노트는 현재 보존 자료에 없다.
- GMT `LowCmd`는 `PJS`인 **관절공간 명령**이다. 병렬기구에서 관절 목표를 모터 목표로 바꾸는 계층은 있지만, 그 실행에서 PD 게인 매핑이 켜졌는지는 저장되지 않았다.
- v3 성공 구간에는 평균과 1초 창 최댓값만 있다. p99, 개별 주기, 상태 생성부터 물리 반영까지의 공통 타임스탬프는 기록하지 않았다.
- HOME→LOW에서 관측·액션 이력은 초기화되지 않는다. `last_actions`는 실제 적용된 명령이 아니라 직전 ONNX의 **계산된 raw action**이다.

### 8.1 학습 게인에서 배포 게인으로 바뀐 근거

#### 확인된 변경과 확인되지 않은 이유

[배포 action 설정](../sim_local/action_wrist_hold.yaml)은 5개 병렬기구 모드를 모두 `PJS`로 보내며, 허리 roll/pitch는 `100/5.5`, 양 발목 pitch/roll은 `55/9`를 사용한다. 기존 [컨트롤러 감사 문서](igris_c_controller_role.md)는 `b47f188`("unmapped gain")에서 정확히 병렬 6관절의 큰 학습 계열 게인이 이 값으로 바뀐 사실을 기록한다.

| 축 | 학습 kp/kd | 배포 kp/kd | 배포/학습 kp | 배포/학습 kd |
|---|---:|---:|---:|---:|
| waist roll | 660.634418 / 34.67 | 100 / 5.5 | 0.1514 | 0.1586 |
| waist pitch | 230.579719 / 12.10 | 100 / 5.5 | 0.4337 | 0.4545 |
| ankle pitch | 93.373568 / 14.863025 | 55 / 9 | 0.5890 | 0.6055 |
| ankle roll | 77.634366 / 12.355893 | 55 / 9 | 0.7084 | 0.7284 |

비율이 축마다 다르므로 하나의 고정 스케일 변환은 아니다. 비선형 4절링크의 자세별 Jacobian 변환이라면 축마다 다른 비율이 나올 수 있지만, 저장소에는 이 네 값을 산출하는 기준 자세, Jacobian, 변환 스크립트나 측정 결과가 없다. 반대로 허리 두 축을 모두 100, 발목 네 축을 모두 55로 묶은 형태는 그룹별 배포값으로 정한 것과도 양립한다. 따라서 **좌표변환 계산값인지 실험 튜닝값인지 판정할 수 없다.** 우리 변환값이 이 값에 가깝다는 사실만으로 GMT도 같은 변환을 사용했다고 결론 내리면 안 된다.

학습 쪽 큰 값은 [igris_c.py](../igris_c_wbt/igris_c_wbt/assets/igris_c.py)의 주석상 기존 `robros.py` 액추에이터 값을 이식한 것이다. 이 기록도 배포 게인 선택 근거는 아니다.

#### LowCmd가 적용되는 공간과 실제 경로

GMT 공개 소스로 확정되는 구간은 다음과 같다.

```text
ONNX raw action a_t[23]
  q*j,t = q_default + 0.25 a_t                    action_builder.cpp
  dq*j,t = 0, tau_ff,j,t = 0
  kp_j, kd_j = action_wrist_hold.yaml
        │
        ▼
LowCmd{q*, dq*=0, tau=0, kp, kd, mode=PJS} @ 50 Hz
        │  robot_io.cpp가 31슬롯을 그대로 DDS에 기록
        ▼
bridge SHM → controller LOW loop @ 약 300 Hz
        │
        ├─ 비병렬축: joint 좌표와 motor 좌표가 동일
        └─ 병렬축: JointManager::jointCommand2Motor(...)
              q*m = four_bar_inverse(q*j, measured state)
              safe-set clamp
              Joint2MotorGains(...)       단, mapping enable일 때만
              feed-forward torque compensation 옵션
        │
        ├─ GravityCompensationModule
        ├─ torque/motor error/state-machine safety gates
        ▼
motorCommandData{q*m, dq*m, tau_ff,m, kp_m, kd_m}
        │
        ▼
MuJoCo command queue 10 physics steps = 4.76 ms nominal
        ▼
MuJoCo actuator input @ 2100 Hz
```

근거는 [action_builder.cpp](../igris_c_gmt_public/src/modules/action_builder.cpp), [robot_io.cpp](../igris_c_gmt_public/src/io/robot_io.cpp), 설치 헤더 [JointManager.h](../ws/install/igris_c_lib/include/igris_c_lib/kinematics/JointManager.h), [ros_controller.h](../ws/install/igris_c_mujoco/include/igris_c_mujoco/ros_controller.h)다. `ActionBuilder`는 PJS가 아닌 설정을 거부하므로 GMT 정책 출력의 의미는 관절공간이다.

컨트롤러와 MuJoCo의 핵심 구현은 이 checkout에 소스가 없고 디버그 심볼을 포함한 바이너리만 있다. 바이너리에는 `LowLevelModule::compute`, `JointManager::jointCommand2Motor`, `Joint2MotorGains`, `GravityCompensationModule::compute*`, `MujocoRos::ros_sync` 심볼이 존재한다. 그러나 다음 항목은 소스 수준으로 확정할 수 없다.

- `parallel_pd_gain_mapping_enabled`의 헤더 기본값은 5그룹 모두 `false`지만, 성공 실행의 런타임 값은 로그에 없다. `false`였다면 병렬축에도 100/55가 숫자 그대로 전달되는 "unmapped" 경로이고, `true`였다면 내부 `Joint2MotorGains` 결과가 모터 게인이 된다.
- 강성의 일반적인 좌표변환 후보는 `K_m = J^T K_j J`, `D_m = J^T D_j J`이지만, 이것은 이 바이너리의 실제 수식이라고 확인된 것이 아니다.
- 중력보상은 [robot.yaml](../sim_local/robot.yaml)에서 enable이고 [params.yaml](../configs/controller/params.yaml)의 per-joint gain/offset을 사용한다. 로그에도 계산 토크가 나오지만, PD·관절/모터 변환과의 정확한 호출 순서는 바이너리만으로 확정하지 않았다.
- 실물 모터의 통상식은 `tau = kp(q* - q) + kd(dq* - dq) + tau_ff`이고 GMT는 `dq*=0`, 원래 `tau_ff=0`을 보낸다. 컨트롤러 중력보상을 포함하면 개념상 `tau = kp(q* - q) - kd dq + tau_gravity`다. MuJoCo가 이 식을 어떤 중간 변수와 `<position kp=2000>` actuator로 구현하는지에 대한 `ros_controller.cpp`는 없다. 따라서 `<position kp=2000>`을 LowCmd kp 또는 학습 kp로 해석하면 안 된다.

이 질문을 완전히 닫으려면 당시 컨트롤러와 MuJoCo 소스의 정확한 revision, `parallel_pd_gain_mapping_enabled` 런타임 dump, 병렬축의 `q_j/q_m/kp_j/kp_m/kd_j/kd_m/tau_ff` 한 사이클 trace가 필요하다.

우리 변환 결과와 비교할 때의 판정은 다음처럼 나뉜다.

| 런타임 확인 결과 | 100/55의 의미 | 우리 값과 비교할 대상 |
|---|---|---|
| gain mapping `false` | PJS 목표각만 모터각으로 바뀌고 kp/kd 숫자는 그대로인 "unmapped" 입력 | 우리 변환 전 joint gain이 아니라 최종 motor command의 kp/kd |
| gain mapping `true` | 100/55는 joint-space 입력 게인이고 controller가 별도 motor gain을 계산 | `Joint2MotorGains` 출력 trace |
| 별도 실험 튜닝 기록 발견 | 좌표식보다 폐루프 응답을 맞춘 결과일 수 있음 | 같은 자세·부하에서 step response와 torque saturation |

현재 헤더 기본값만 보면 첫 경우가 유력하지만, 성공 실행의 dump가 없으므로 확정하지 않는다.

### 8.2 성공한 v3 실행의 실제 시간 기록

v3 NPZ의 저장 시각은 `2026-08-26 14:43:35.973559 +0900`이고, 22초 기록이므로 대응하는 sim 로그 구간은 약 `05:43:13.97~05:43:35.97 UTC`다. 이 창의 [policy.log](../sim_local/logs/reval_0826/box_pickup_wbt_dc_v3_logs/policy.log), [sim.log](../sim_local/logs/reval_0826/box_pickup_wbt_dc_v3_logs/sim.log), [NPZ](../sim_local/videos/box_pickup_wbt_dc_v3.npz)를 다시 계산한 값은 다음과 같다.

| 측정량 | 평균 | p99 | 최댓값 / 관찰 범위 | 해석 제한 |
|---|---:|---:|---:|---|
| 정책 worker 실행시간 | 0.365 ms | 기록 없음 | 0.823 ms | 1초마다 저장한 평균·최댓값을 23개 창에서 집계 |
| ORT inference | 0.203 ms | 기록 없음 | 0.630 ms | 같은 창; 개별 inference 표본 없음 |
| 정책 publish count | 50.13 Hz | 기록 없음 | 50~51 count/s | 개별 출력 간격이 아니라 1초 창 count |
| controller 보고 주파수 | 301.242 Hz | 기록 없음 | 299.973~304.995 Hz | 2초 집계 경계 때문에 305가 나타날 수 있음 |
| controller compute 시간 | 0.059 ms | 기록 없음 | 0.111 ms | 로그의 창별 `Avg/Max`; 주기 jitter가 아님 |
| MotorStatus / IMU | 300.833 Hz | 기록 없음 | 300~310 count/s | 집계 count |
| LowCmd | 50.000 Hz | 기록 없음 | 50 count/s | 집계 count |
| `Common` update | 200.000 Hz | 기록 없음 | 200 count/s | 물리·MotorStatus와 별도 스트림 |
| 30 Hz NPZ recorder 간격 | 33.333 ms | 33.407 ms | 33.418 ms | 최신 joint/odom을 샘플한 기록기 timer; 제어 주기 아님 |
| MuJoCo physics nominal step | 0.476190 ms | 기록 없음 | 기록 없음 | XML의 고정 timestep `1/2100`; wall-clock 실행 간격 미계측 |

정책 집계는 녹화 창에 대응하는 `action_seq=1355~2458`의 23개 상태행을 사용했다. 정책 로그 자체에는 wall-clock timestamp가 없어서 NPZ mtime과 sim 로그를 이용한 정렬은 약 1초 창 수준이다. p99가 비어 있는 이유는 현재 logger가 개별 표본을 버리고 매초 합계와 최댓값만 출력하기 때문이다.

v3의 `05:43:13~35` 구간에서는 Control/MotorStatus가 약 300 Hz를 유지했다. 같은 런의 렌더 단계에서는 이후 심한 저하가 기록됐으므로 설정상 300 Hz만으로 전체 실행의 실시간성을 보장할 수 없다.

#### 상태에서 물리 반영까지

코드로 확인되는 단계는 `LowState callback → latest state → 300 Hz StateHandler → 50 Hz 관측/ORT/action → action buffer → 300 Hz LowCmd publish → DDS/bridge/controller → 10 physics-step queue → MuJoCo`다. 그러나 한 sequence ID와 clock을 끝까지 전달하지 않아 end-to-end 평균/p99/max는 계산할 수 없다.

명목상 대기만 합치면 새 상태가 50 Hz policy tick을 기다리는 `0~20 ms`, 측정 worker 평균 `0.365 ms`, 300 Hz publish loop를 기다리는 `0~3.333 ms`, 명령 큐 `4.762 ms`가 있다. DDS·bridge·controller 대기와 상태 생성 age가 빠져 있으므로 이 합을 측정 latency로 보고하면 안 된다.

`300 Hz`와 다른 경로의 약 `200 Hz`는 같은 지표가 아니다. 이 v3에서 물리상태와 controller는 300 Hz이고 `Common`만 200 Hz다. Isaac 학습은 physics 200 Hz, policy 50 Hz다. 정책 목표 하나는 Isaac에서 4 physics step, 이 MuJoCo 경로에서 약 6 controller cycle과 42 physics step 동안 유지된다. 200 Hz 경로와의 차이는 정책 출력 간격 20 ms보다 상태 age, 필터의 sample rate, PD 갱신과 sample-and-hold, 명시적 command delay에서 평가해야 한다.

#### CPU affinity와 FIFO

[run_replay.sh](../sim_local/run_replay.sh)는 정책 프로세스를 `N-4..N-1` CPU에 묶는다. GMT 노드 소스 자체에는 `SCHED_FIFO`나 thread별 affinity를 설정하는 호출이 없으므로, 외부에서 바꾸지 않았다면 inference/control `std::thread`는 프로세스 affinity와 일반 scheduler를 상속한다. [rt_physics.sh](../sim_local/rt_physics.sh)는 실행 중 가장 CPU를 많이 쓰는 MuJoCo TID를 찾아 `SCHED_FIFO 50`으로 올린다. 하지만 v3 보존 로그에는 당시 `N`, PID/TID, `taskset -pc`, `chrt -p`, `ps -L` 출력이 없다. `bringup.sh`가 RT 승격 실패를 무시하고 `run_replay.sh`가 그 출력을 저장하지 않았기 때문에, 성공 실행에서 실제 적용됐다고 증명할 수 없다. 컨트롤러 FIFO 68~70도 README의 별도 부하 실험 결과이지 v3의 thread snapshot이 아니다.

다음 실행에서는 녹화 시작과 끝에 아래 출력을 로그 폴더에 저장해야 한다.

```bash
docker exec igris-sim bash -lc '
for p in $(pgrep -f "igris_c_mujoco|igris_c_controller|gmt_public_node"); do
  echo "PID=$p"
  ps -L -p "$p" -o pid,tid,cls,rtprio,psr,pcpu,comm
  for task in /proc/"$p"/task/*; do
    tid=${task##*/}; echo "TID=$tid"; taskset -pc "$tid"; chrt -p "$tid"
  done
done'
```

정확한 latency p99를 얻으려면 `state-produced`, `obs-start/end`, `ort-start/end`, `lowcmd-publish/bridge-consume`, `controller-command-ready`, `mujoco-queue-in/apply`, `post-step-state`에 동일 sequence와 `CLOCK_MONOTONIC_RAW` timestamp를 남겨야 한다.

### 8.3 `DelayedDCMotorWithSlack`의 정확한 구현

교사와 학생의 저장 `env.yaml` actuator 블록은 바이트 단위로 같고 SHA-256은 `8a747641e6d0f90615dfd6474bbdd003da525ba97c6966cc0e66f2848dcaf5cd`다. 정본은 [교사 env.yaml](../igris_c_wbt/logs/rsl_rl/igris_c_tracking/2026-08-26_02-51-05_box_teacher_dc/params/env.yaml), [학생 env.yaml](../igris_c_wbt/logs/rsl_rl/igris_c_tracking_student/2026-08-26_05-07-25_box_student_dc/params/env.yaml), 구현은 [delayed_dc_motor.py](../igris_c_wbt/igris_c_wbt/actuators/delayed_dc_motor.py)와 [delayed_dc_motor_with_slack.py](../igris_c_wbt/igris_c_wbt/actuators/delayed_dc_motor_with_slack.py)다.

| 관절군 | velocity limit/rated | torque rated/limit Nm | kp/kd | armature / static friction / viscous friction | slack rad | delay step |
|---|---:|---:|---:|---:|---:|---:|
| hip pitch | 10.472 / 10.472 | 50 / 150 | 118.435253 / 15.079645 | 0.30 / 0.5 / 2.4 | 0.02~0.05 | 0~10 |
| knee | 10.472 / 10.472 | 50 / 150 | 118.435253 / 15.079645 | 0.18 / 0.5 / 2.2 | 0.02~0.05 | 0~10 |
| hip roll | 13.2994 / 13.2994 | 43 / 120 | 122.136354 / 10.367256 | 0.06 / 0.1 / 3.0 | 0~0.02 | 0~10 |
| hip yaw, waist yaw, shoulder, elbow | 16.0221 / 16.0221 | 20 / 60 | 121.514570 / 6.077864 | 0.02 / 1.01 / 1.8 | 0~0.02 | 0~10 |
| waist roll | 8.6608 / 8.6608 | 72.3418 / 217.0253 | 660.634418 / 34.67 | 0.114 / 3.6 / 7.5 | 0~0.02 | 0~10 |
| waist pitch | 15.6655 / 15.6655 | 40 / 120 | 230.579719 / 12.10 | 0.047 / 1.2 / 2.5 | 0~0.02 | 0~10 |
| ankle pitch | 18.1383 / 18.1383 | 54.3721 / 163.1163 | 93.373568 / 14.863025 | 0.14 / 0.5 / 0.1 | 0.02~0.05 | 0~10 |
| ankle roll | 19.8934 / 19.8934 | 49.575 / 148.7251 | 77.634366 / 12.355893 | 0.12 / 0.5 / 0.1 | 0.02~0.04 | 0~10 |

손목과 손가락은 이 explicit DC 모델이 아니라 USD의 implicit drive를 사용한다.

리셋 때 actuator 그룹별·env별 정수 지연 `L ~ UniformInteger[0,10]`을 한 번 뽑는다. 같은 `L`을 목표 위치, 목표 속도, feed-forward effort의 세 DelayBuffer에 모두 적용하며 다음 reset까지 다시 뽑지 않는다. slack half-gap은 관절별·env별로 설정 범위에서 다시 샘플한다. 200 Hz 물리에서 10 step은 50 ms다. reset 직후 buffer에 충분한 과거값이 없을 때 `DelayBuffer`는 최신 입력을 반환하므로 첫 순간부터 50 ms stale command가 생기는 구조는 아니다.

각 physics step의 계산 순서는 다음과 같다.

```text
1. q*, dq*, tau_ff를 각각 buffer에 append하고 같은 L-step delayed 값을 읽음
2. inside = abs(q*_delayed - q) <= slack_half_gap
3. q_feedback  = clamp(q*_delayed, q-half_gap, q+half_gap)
   dq_feedback = dq*_delayed if inside else measured dq
4. tau_raw = kp(q*_delayed-q_feedback)
             + kd(dq*_delayed-dq_feedback) + tau_ff_delayed
5. inside이면 tau_computed = 0
   → slack 안에서는 delayed feed-forward effort까지 모두 0이 됨
6. 현재 measured |dq|로 motoring torque-speed envelope 계산
7. tau_applied = asymmetric_clip(tau_computed)
8. effort만 PhysX에 넘기고 position/velocity target은 None으로 지움
9. PhysX가 별도로 기록된 armature/static/dynamic/viscous friction과 함께 적분
```

속도 `s=|dq|`에 대한 motoring limit은 아래 구현이다.

```text
T_overload(s) = T_limit - (T_limit - T_rated) s / v_rated
T_motoring(s) = T_overload(s), s < v_rated
                T_rated,       v_rated <= s < v_limit
                0,             s >= v_limit
```

회전방향과 같은 부호의 토크에는 `T_motoring`, 반대 부호의 제동 토크에는 `T_limit`을 사용한다. 저장 설정은 모든 군에서 `v_limit == v_rated`이므로 실제로 rated plateau는 없고 limit 속도 직전까지 peak→rated로 감소한 뒤 limit에서 motoring 방향만 0이 된다.

마찰은 `DelayedDCMotorWithSlack.compute()`에서 토크에 순서대로 빼는 항이 아니다. Isaac Lab articulation 초기화가 이 값을 PhysX joint property로 기록하고, 위 explicit effort가 나온 뒤 물리 solver가 함께 적용한다. 따라서 소스에서 확정 가능한 순서는 **delay → slack → PD+FF → torque-speed clip → solver effort**, friction의 내부 solver 계산 순서는 이 저장소 Python 코드로 더 세분할 수 없다.

### 8.4 HOME→LOW 관측·명령 인계

현재 구현에서 reset 조건은 robot control mode가 아니라 motion pipeline 상태다. 모션이 unavailable 상태로 바뀌거나 `waiting/live/recorded` mode가 바뀌고 pipeline이 재준비될 때만 `ObservationBuilder`와 `ActionBuilder`를 reset한다. HOME/HIGH→LOW 전환은 이 조건에 들어가지 않는다.

| 항목 | 실제 동작 |
|---|---|
| 관측 20-frame history reset | 각 term의 deque를 비움. 첫 새 값으로 20칸을 모두 채운 뒤 같은 값을 push하므로 첫 observation은 20칸 모두 현재값이다. 이후 oldest→newest로 이동한다. |
| `last_actions` reset | 23개 모두 0. |
| `last_actions` 정상 갱신 | obs(t)에 직전 성공 inference의 raw action `a(t-1)`을 넣고, command build가 성공하면 즉시 `last_actions=a(t)`로 바꾼다. |
| HOME에서 계산 | inference와 LowCmd publish는 계속된다. controller mode가 적용을 막더라도 action history에는 계산된 raw action이 쌓인다. |
| LOW 진입 | history를 재초기화하지 않고 HOME 직전 상태·계산 action history를 이어 쓴다. 실제 모터에 적용된 이전 action을 넣는 경로는 없다. |

v3 `policy.log`에서도 `ROBOT_STATE_HIGH_MOTION_STANDBY`의 `action_seq=954` 다음 창이 `ROBOT_STATE_LOW`의 `action_seq=1004`이며, motion은 계속 `live`다. sequence가 이어지는 것은 mode 전환 reset이 없다는 코드와 일치한다. 다만 이것은 수치 action의 연속성이나 실제 적용 torque를 기록한 것은 아니다.

필터는 모두 다음 1차식이다.

```text
dt = 1 / sample_hz
rc = 1 / (2 pi cutoff_hz)
alpha = dt / (rc + dt)
y_t = y_(t-1) + alpha (x_t - y_(t-1))
```

| 신호 | sample/cutoff | alpha | 초기값 |
|---|---:|---:|---|
| measured joint velocity | 300 / 16 Hz | 0.250994 | 첫 raw joint velocity |
| measured IMU gyro | 300 / 50 Hz | 0.511527 | 첫 raw gyro |
| reference joint/anchor velocity | 50 / 8 Hz | 0.501324 | mode reset 후 첫 motion stack의 `frames.front()` 값 |

reference filter는 초기화한 뒤 frame stack을 vector 순서대로 한 번씩 통과시킨다. projected gravity는 LPF를 거치지 않으며 quaternion에서 계산한다.

성공 v3의 [params](../sim_local/params_teleop_wbt_dc.yaml)는 `logging.enabled=false`였으므로 요청한 LOW 진입 전후 첫 수초의 1601차원 observation과 23 action CSV는 존재하지 않는다. 현재 CSV logger를 켜면 timestamp, state sequence, motion mode/step, observation, raw action은 얻지만 robot mode, 변환 후 `q*`, 실제 controller/motor command, 적용 torque는 기록하지 않는다. 다음 검증에서는 LOW 요청 전 최소 2초부터 진입 후 최소 5초까지 이 값들과 controller/MuJoCo sequence trace를 함께 저장해야 computed action과 applied action을 구분할 수 있다.

## 9. 다음 검증의 판정 규칙

1. **런타임 유효성 먼저:** 녹화 창 내 Control/MotorStatus 약 300 Hz, policy 약 50 Hz, 물리 FIFO 50 및 모션 live 확인. 심한 stall이 있으면 정책 성능 비교에서 제외하고 재실행한다. 평균 Hz만으로 jitter가 없다고 주장하지 않는다.
2. **대조 정책:** 동일 PKL, gains, controller, MJCF, 모드에서 `student_130`을 먼저 실행한다. 다른 이름의 ONNX가 같은 내용이라는 보장은 없으므로 SHA-256을 저장한다.
3. **구간 분리:** HOME/LOW 인계, 클립, 종료 후 최소 5초 hold를 각각 기록한다. `metrics.txt`의 제한 창 외에도 NPZ 전체를 검사한다.
4. **성공 범위:** clip 생존과 yaw/발 추종, hold 생존을 따로 보고한다. 기존 DC 결과는 ‘클립 창 생존 2회, yaw 방향 일치 1회, 끝 홀드 실패’이다.
5. **다음 개선:** hold를 학습 데이터/episode에 포함한 뒤 Isaac `hold_s=5`에서 대조 수준(이 기록에서는 100%)을 목표로 평가하고 MuJoCo로 넘긴다. 중력보상 변경을 확정 해결책으로 선행하지 않는다.
6. **재현 증거 보관:** ONNX/NPZ/PKL/USD 레이어/MJCF/URDF/config hash, Isaac env/agent YAML, 라이브러리 버전, image ID, C++ 바이너리 hash, 명령, CPU affinity/RT 상태, seed, trigger 시각, 로그·NPZ·영상. 현재 보존 자료만으로 과거 환경의 바이트 단위 재현은 보장할 수 없다.

이 인계 문서는 루트 저장소 `igris/docs`에만 추가했다. 하위 저장소나 기존 학습/시뮬 설정을 수정할 필요 없이 먼저 기존 ONNX와 산출물로 검증을 시작할 수 있다.
