# HL-IK VR teleoperation — torso 기준 팔, 독립 HMD waist yaw

2026-09-17. 기존 VR 수신·클러치·monitor·SDK bridge를 재사용한다.
CLI `igris-vr-teleop`와 `igris/real_client/run.sh vr`의 기본 backend는 `hlik`이다.
과거 실험용 Python `run_vr_teleop()` 호출은 재현성을 위해 기존 `curobo` 기본값을
유지하며, 새 호출에서는 `ik_backend="hlik"`를 명시한다.

```mermaid
flowchart LR
  VR["VR: HMD + left/right controller pose"] --> M["축 변환된 동일 world frame · m · xyzw"]
  M --> Y["HMD yaw − clutch yaw"]
  Y --> W["SDK 부호 반전 · 한계 · 속도 제한<br/>waist yaw / roll=0 / pitch=0"]
  M --> B["HMD 위치를 빼고 현재 HMD yaw 제거"]
  B --> D["clutch 기준 손 변위·상대 회전<br/>+ held robot EE pose"]
  D --> IK["고정 torso 기준 HL-IK<br/>FiSTA prior + EE 우선 PipelineIK · 30 Hz"]
  IK --> A["SDK 양팔 15:29"]
  A --> C["기존 명령 controller<br/>속도·가속도·관절·충돌·deadman 검사"]
  W --> C
  P["WALK_LOW policy"] --> L["하체 3:15"]
```

## 핵심: controller pose를 torso IK target으로 만드는 법

`W`: VR publisher의 공통 기준 좌표. 로봇 축과 같은 +X 전방, +Y 왼쪽, +Z 위.
`B(t)`: HMD 위치를 원점으로 하고 **HMD yaw만** 방향으로 쓰는 가상 몸통 좌표.
`T`: 로봇 URDF의 실제 `torso` 링크. IK에서는 언제나 원점·단위 회전인 고정 기준이다.
`C_i`: 양쪽 controller 또는 publisher에서 이미 보정한 TCP. `E_i`: 로봇의
`end_effector_left/right`. 첨자 `0`은 두 grip으로 clutch한 순간이다.

1. 같은 시각의 controller/HMD pose를 동일 `W`에 놓는다. Unity/WebXR 원시 좌표를
   직접 IK에 넣지 않는다. Unity의 기존 `RealTrajectorySendControllerPoseService`는
   위치를 `(z, -x, y)`로 변환하고 회전도 basis 변환한다. 기존 publisher가 이미
   수행하므로 수신부에서 반복하지 않는다. JSON quaternion은 `xyzw`, Python
   `Pose`와 HL-IK 입력은 `wxyz`이다.
2. 현재 yaw를 `ψ(t)`, 그 yaw 회전행렬을 `Rz(ψ)`라 하면:

   ```text
   r_i(t) = Rz(ψ(t))ᵀ [p_WC_i(t) − p_WH(t)]
   Q_i(t) = Rz(ψ(t))ᵀ R_WC_i(t)
   ```

3. clutch에서 `r_i(0)`, `Q_i(0)`, 현재 hold command의 torso EE FK
   `(p_TE_i(0), R_TE_i(0))`, HMD yaw와 held waist yaw를 함께 저장한다.
4. 팔 목표와 허리 목표를 각각 만든다:

   ```text
   p_TE_i*(t) = p_TE_i(0) + [r_i(t) − r_i(0)]
   R_TE_i*(t) = Q_i(t) Q_i(0)ᵀ R_TE_i(0)
   q_waist_yaw*(t) = clip(q_waist_yaw(0) − wrap(ψ(t) − ψ(0)))
   q_waist_roll* = q_waist_pitch* = 0
   ```

   SDK 양의 waist yaw는 오른쪽 회전이다. 이 음수 부호는 현재 URDF FK로 검사한다.
   `clip`은 설정·URDF 한계와 함께 적용되며 실제 명령에는 기존 coupled polygon,
   속도·가속도·충돌 검사가 추가된다. 기본 위치 스케일은 1:1이다.
5. `[[x,y,z,qw,qx,qy,qz], [...]]`, shape `(2,7)`을 HL-IK에 준다.
   **현재 로봇 허리 회전이나 pelvis 변환을 이 target에 다시 곱하지 않는다.**
   로봇의 실제 허리가 회전하면서 torso와 팔 전체를 world에서 회전시킨다.

이것은 `DeltaCalibration(body_relative=True, direct_hmd_yaw=True)`의 기존 수식을
그대로 재사용한다. 처음 누른 순간은 robot held EE와 같고, 그 이후의 변위·회전만
반영하므로 사람 팔 길이·어깨 높이·controller 초기 각도를 절대 로봇 pose로 강제하지 않는다.
controller→TCP offset이 publisher에 있으면 유지한다. controller 원점을 원하는 경우
publisher에서 그 pose를 일관되게 내보낸다. 같은 offset을 두 번 적용하지 않는다.

## 조작할 때의 의미

| 사용자 동작 | 로봇 반응 |
|---|---|
| 몸·HMD·양손을 함께 yaw 회전 | torso 손 target 불변, 허리 yaw만 회전 |
| 회전 후 현재 정면으로 왼손 2 cm 이동 | torso +X 방향으로 왼손 target 2 cm 이동 |
| controller 위치를 유지하며 자체 회전 | 대응 EE 상대 회전 target 변경 |
| HMD roll/pitch만 변경, 위치·yaw 고정 | 팔 target 불변, 허리 roll/pitch target 0 유지 |
| 머리만 yaw 회전, 손은 world에 정지 | 허리는 회전하고 팔 target은 역회전하여 상대 위치 반영 |
| HMD와 양손을 같은 거리 평행이동 | 팔 target 불변; VR 위치는 보행 명령이 아님 |
| 머리만 평행이동 | 손−HMD 상대 위치 변화로 팔 target 변화 |
| 한쪽 grip 해제 / B·Y / GUI STOP | 마지막 유효 명령 hold, 해제→재클러치 필요 |

HMD를 몸통 방향·위치의 대용으로 사용한다는 가정이다. **머리 yaw는 목만 돌려도
허리 명령**이며 머리 위치 변화도 상대 손 target에 반영된다. 목과 실제 몸통 움직임을
분리 복원하지 않는다. 고정 HMD→torso 높이 offset은 이 delta 수식에서 상쇄되므로
별도 신체 길이 추정이 필요하지 않다. 몸통 tracker가 생기면 원점/방향 관측을 교체할 수 있다.
waist가 한계·속도에 걸리면 요청 yaw와 실제 yaw가 다를 수 있다. 팔 IK가 이를 보상하지
않으므로 world EE 일치를 보장하지 않으며, 끝에서는 grip을 놓고 자세를 바꿔 재클러치한다.

## 모델·시간·안전 계약

- 로컬 HL-IK 재구현의 `PipelineIK`를 사용한다. 논문 원형 LM 위에 추가한
  IGRIS EE 우선 QP 및 학습 elbow prior이며, 저자 배포 구현이라고 주장하지 않는다.
- 기본 checkpoint: `outputs/hl_ik_20260915/training/full/seed_42/best.pt`.
  모델: `outputs/hl_ik_20260915/model/igris_c_rcv_hand_torso.xml`.
  누락되면 시작을 거부하며 다른 solver나 무학습 prior로 조용히 대체하지 않는다.
- CPU PyTorch prior + MuJoCo FK/Mink task + ProxQP/DAQP로 계산한다. cuRobo CUDA
  IK는 생성하지 않는다. 기존 package 이름 `igris_ik`와 monitor는 재사용한다.
- IK는 30 Hz, 실측 q history도 30 Hz로 재표본화한다. 빠른 VR 입력은 최신 pose만
  사용하고 grip/timeout 검사는 수신마다 수행한다. 관측 간격 >100 ms이면 이력을
  현재 pose 반복 5개로 다시 채운다. backoff solve/실패 후보는 history에 들어가지 않는다.
- solver 허용치는 5 mm / 2°. QP `accepted`만으로 VR waypoint 성공을 판정하지 않는다.
  실패 후보의 warm start/속도 상태를 되돌리고 이전 검증 target을 유지한다.
- solver 변수는 팔 `15:29`뿐이다. waist `0:3`은 caller, 다리 `3:15`는 WALK_LOW,
  neck `29:31`은 기존 상태를 유지한다. 로봇 lower-body policy 설치/변경은 여기서 하지 않는다.
- 학습 MJCF의 neck은 0으로 baked되어 있다. 팔/EE FK에는 영향을 주지 않으므로
  수치 모델에만 0을 쓰며, 별도 full URDF가 **실제 neck·waist·legs와 실측 joint offset**을
  포함해 충돌 검사한다. 출력 neck을 0으로 덮어쓰거나 명령하지 않는다.
- solver의 기존 전체 sphere collision·관절/연동 제약에 더해, 독립 명령 controller가
  실제 waist+arm 이동과 현재 다리를 포함한 full-body collision을 검사한다.
  이는 설정 sphere와 샘플 corridor 검사이며 연속 swept-volume 보증은 아니다.
- 관측 joint offset은 physical FK에만 더하고 명령은 motor/SDK 좌표로 돌려준다.
  HMD yaw와 torso target에는 로봇 IMU roll/pitch를 섞지 않는다.

## 설치·실행

이 PC의 기존 `/home/rcv/workspace/curobo/.venv/bin/python` 환경을 사용한다.
기존 torch/CUDA를 유지하면서 HL-IK 환경과 같은 `mink==1.3.0`,
`proxsuite==0.7.3`, `daqp==0.9.1`, `qpsolvers==4.13.0` 및 `cmeel`, `osqp`를 추가했다.
새 환경에서는 PyTorch와 기존 VR viz 의존성을 준비한 뒤 해당 package의 `[hlik,viz]`
extra를 설치한다. HL-IK source와 모델/checkpoint는 parent checkout에 있어야 한다.

실기 모드/브리지와 정책은 사용자가 기존 절차로 준비한다. `WALK_LOW`가 아니거나 상태가
stale이면 따라가지 않는다. 이 명령은 mode/torque를 자동 변경하지 않는다.

```bash
cd /home/rcv/workspace/Project_Humanoid
igris/real_client/run.sh vr --address 127.0.0.1 --port 5557
```

`--address`는 VR pose publisher가 실행되는 PC/Quest IP다. 로컬 Vuer publisher라면
127.0.0.1이다. 기본 실기 bridge endpoint는 state 5660 / command 5661이며,
기존 bridge의 `--command-waist`가 있어야 waist 명령이 전달된다.
시작 시 두 grip을 놓았다가 편한 기준 자세에서 함께 누른다. HL-IK 경로는
`--arm-tracking off`를 사용하며 사람 elbow 관측 대신 학습 prior를 사용한다.

시뮬레이션에는 **확인된 simulation bridge endpoint**를 명시한다. 예:

```bash
cd /home/rcv/workspace/Project_Humanoid
PYTHONPATH=.:igris/igris_curobo/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/rcv/workspace/curobo/.venv/bin/igris-vr-teleop \
  --ik-backend hlik --sim --address 127.0.0.1 --port 5557 \
  --state tcp://127.0.0.1:5560 --cmd tcp://127.0.0.1:5561
```

`--sim`은 gain profile 선택이며 endpoint의 물리적 격리를 자동 보장하는 스위치가 아니다.
오래된 `igris-vr-teleop-sim`은 별도 legacy cuRobo launcher이므로 새 HL-IK 경로에는 쓰지 않는다.
직접 console command를 쓸 때에는 위처럼 repository root를 PYTHONPATH에 포함한다.
`run.sh vr`는 이 경로를 자동 설정한다. 기존 solver 비교는 `--ik-backend curobo`로 선택한다.

## 재현 검사

```bash
PYTHONPATH=.:igris/igris_curobo/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/rcv/workspace/curobo/.venv/bin/python -m pytest \
  igris/igris_curobo/tests/test_hlik_vr.py \
  igris/igris_curobo/tests/test_torso_arm_contract.py -q
```

`test_hlik_vr.py`는 실제 checkpoint·FK·solver를 호출하고, localhost 가상 VR/FakeRobot으로
실제 teleop 진입점을 검사한다. FakeRobot은 수치 추종/transport 검사이며 물리 보행이나
실기 추종 성공의 증거가 아니다.

실제 `mj_step` 기반 상체 동역학 smoke test도 재현할 수 있다. 새 출력 폴더만 허용한다:

```bash
PYTHONPATH=.:igris/igris_curobo/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  MUJOCO_GL=egl /home/rcv/workspace/curobo/.venv/bin/python -m igris.hl_ik.validate_vr \
  --out outputs/hlik_vr_new_run
```

## 이번 확인 결과

- 신규 HL-IK 검사 4개, 기존 HL-IK 검사 15개, 관련 기존 제어 회귀 59개: **총 78개 통과**.
  localhost 소켓/GPU 접근이 필요한 검사는 sandbox 밖에서 해당 검사만 실행했다.
- FakeRobot: 실제 VR 진입점으로 두 번 clutch, 몸+손 rigid yaw 중 팔 유지,
  controller 이동, 재클러치 무점프, 스트림 끊김/재시작 hold를 확인했다.
  [원시 요약](../../outputs/hlik_vr_20260917/transport_v3/test_hlik_vr_loop_clutch_waist0/summary.json).
- MuJoCo: **8초 / 16,800 physics steps**, 손 이동 중 **120회 IK / 거절 0 / 명령 trip 0**.
  solve 시간 p50/p95 **13.86 / 15.19 ms**. torso 기준 실측 EE 위치 오차
  p50/p95/max **0.615 / 1.941 / 1.987 mm**. yaw 요청 −20°, 실측 약 −19.9998°.
  [수치](../../outputs/hlik_vr_20260917/dynamics_v3/summary.json),
  [실측 trajectory](../../outputs/hlik_vr_20260917/dynamics_v3/rollout.npz),
  [실측 pose 렌더](../../outputs/hlik_vr_20260917/dynamics_v3/preview.png).
- 위 동역학 검사는 **pelvis 고정, 이상적 모델 중력/바이어스 보상, 다리·목 별도 fixture PD**다.
  작은 손목 관성에서 explicit 외부 damping torque가 불안정하여 테스트 fixture는
  `implicitfast`와 joint damping으로 동일 Kd를 적분한다. live controller gain은 바꾸지 않았다.
- 실제 하체 policy를 결합한 free-base WALK_LOW, 실제 Quest 입력, 실물 추종은
  이번에 실행하지 않았다. `hardware_commands_sent=0`, `execution_ready=false`다.
  생성 결과는 Git에 포함하지 않으며 새 기기에서는 검사를 재실행한다.
