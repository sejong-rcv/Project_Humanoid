# Project_Humanoid 작업 인계

기준: 2026-09-16, 소스 스냅샷 `eaad9e9b8c810b9890a91cf00b2f61ae2ee09d52`.
이 문서는 대화의 결정 사항과 재개 지점을 Git으로 전달한다. 아래 시뮬레이션 수치는
기존 로컬 기록을 재확인한 것이며, 이번 인계 작업에서 물리 실험을 다시 수행한 값은 아니다.
코드가 바뀌면 현재 코드·입력·검증 결과를 우선한다.
인계 작성 중 WBC 소스의 병행 수정이 확인되어 이번 문서 커밋에는 포함하지 않았다.
그 작업까지 옮길 때는 원본 기기의 후속 소스 커밋을 추가로 받아야 한다.

## 1. 새 기기에서 시작

Git과 Git LFS를 설치하고 GitHub 접근 권한을 준비한 뒤 실행한다.

```bash
git lfs install
git clone --branch main https://github.com/sejong-rcv/Project_Humanoid.git
cd Project_Humanoid
git lfs pull
git submodule update --init --recursive
git status --short --branch
```

기존 clone에서는 먼저 `git status`로 로컬 작업을 확인하고, 보존한 다음
`git pull --ff-only origin main`을 사용한다. 하위 저장소를 새로 clone해서 이미 있는
루트 추적 파일 위에 덮어쓰지 않는다.

1. [AGENTS.md](../AGENTS.md)를 읽고 아래에서 재개할 모듈을 선택한다.
2. [handoff_manifest.json](handoff_manifest.json)에서 해당 Python 환경, 외부 저장소
   revision, Git에 없는 입력을 확인한다. 필요한 환경만 복원한다.
3. 아래 오프라인 검사부터 실행한다. 입력이 없으면 해당 검사는 미실행으로 기록한다.
4. 사용자가 지정한 다음 작업을 진행하고, 실제로 검증한 범위를 결과와 함께 남긴다.

**Git으로 전달되는 범위:** 소스·설정·테스트, 프로젝트 `AGENTS.md`, 이 문서,
모듈 안내, `agent/skills/`, `.agents/skills/graphify/`.
Codex 앱의 대화 목록·세션 상태와 사용자 홈의 메모리·플러그인 설치 상태는 이 저장소에
포함되지 않는다. 이 문서의 대화 요약을 새 대화의 작업 context로 사용한다.
로그인 정보, SSH 키, API token은 새 기기에서 별도로 설정한다.

## 2. 지금 만들고 있는 시스템과 대화에서 정한 방향

목표는 **VR/UMI 시연과 EE pose를 출력하는 행동모델이 공통 IK·실행 계층을 사용하는
IGRIS-C 양팔 조작 시스템**이다. 다음은 합의한 구조이며, 모든 상위 모듈이 구현됐다는 뜻은 아니다.

```text
시각 2D tracking + 촉각 → Progress Model → 현재 단계 판단 / skill 선택·전환
                                                  ↓
                 접근: UMI 시연으로 학습한 VLA
                 접촉면 정렬·압착·파지 후 이송: planning skill
                 목표 지점 적재: VLA
                                                  ↓
VR 인간 시연 또는 선택한 skill → 연속 양손 EE 목표
       → human-pose/elbow prior + IK → 궤적 계획·보간
       → 관절·속도·가속도·충돌/구간 검사 → 로봇 실행·데이터 수집
```

- **개발 기반:** VR teleop 및 EE action space를 위한 IK. 인간 자세에서 학습한
  elbow prior를 IK의 자세 선호 비용으로 반영한다. 현재 `ElbowPrior.predict`는
  elbow pose를 예측하며, 독립적인 scalar cost 예측기라고 설명하지 않는다.
- **역할 분담:** UMI에서는 사람이 보여주는 자연스러운 접근·적재 동작과 접촉 위치를
  학습한다. 안정적인 접촉면·압착력·파지 유지·파지 후 이송은 planning/control skill의
  후속 구현 대상으로 둔다. UMI의 과도한 안쪽 EE 목표만으로 압착력을 표현하지 않는다.
- **상위 판단:** 2D tracking 기반 시각 정보와 촉각으로 진행 상태를 판단하는
  Progress Model을 만들고, 상위 계층에서 VLA/planning skill을 선택·전환한다.
  학습된 Progress Model과 통합 skill library의 완료 증거는 아직 없다.
- **장기 방향:** 모듈별 안정적인 수행 데이터를 쌓아 End-to-End VLA 학습으로 확장한다.
- **보고서 형식:** `ㅇ` 항목과 그 아래 `-` 불렛 레벨을 유지하고,
  공통 제어 기반 → skill별 역할 → 상태 판단·전환 → 데이터 학습 흐름을 드러낸다.

### 인간 자세 비용을 설명하는 그림

같은 양손 EE 목표에서도 팔꿈치 위치·방향이 다른 해를 선택할 수 있다.
비교 그림은 같은 목표·모델·초기 조건을 사용하고, 비용 적용 전후의 elbow 차이를 보여준다.
고정된 EE pose에서 팔꿈치를 임의로 크게 굽힐 수 있다고 가정하지 않는다.
현재 굽힌 팔 사례는 양쪽 모두 약 105°이며 elbow 위치 이동은 좌/우 약 3.58/6.26 cm다.
이것은 저장된 IK 결과의 사례이며 파지력·동역학 안정성 향상을 입증하지 않는다.

구조도, 동일 EE 비교, 굽힌 팔 비교, 실제 `pelvis` 링크 강조 그림의 생성 소스는
[report_figures](../igris/hl_ik/report_figures/README.md)에 있다.
생성 이미지·영상·원시 실험 출력은 Git에 없다.

## 3. 코드 위치와 제어 계약

| 작업 | 먼저 읽을 위치 | 경계 |
|---|---|---|
| 인간 자세 prior + IK | [hl_ik](../igris/hl_ik/README.md), [pipeline.py](../igris/hl_ik/pipeline.py) | `HLIK` 기반 `PipelineIK`, EE 우선 QP, elbow prior와 연속성, 제약 후검사 |
| 독립적인 QP IK | [qp_ik](../igris/qp_ik/README.md) | PyRoki/cuRobo/Mink 없는 14축 solver; capsule은 근사 collision |
| 궤적·WALK_LOW 실행 | [igris-core/igris_core](../igris-core/igris_core/README.md) | 실행 중인 통합 소스 위치. 별도 `igris_core/` 사본과 혼동하지 않는다 |
| 실기 연결 | [real_client](../igris/real_client/README.md) | `run.sh`가 위 core를 사용; 네트워크·SDK·mode·추종 증거 별도 확인 |
| VR / EE action chunk | [igris_curobo](../igris/igris_curobo/README.md), [실행 경로](../igris/docs/vr_fixed_hands.md) | package 이름 `igris_ik`; `TorsoArmIK`와 별도 waist yaw 제어 |
| WBC / 저속 보행 | [igris-c-wbc-base](../igris/igris-c-wbc-base/README.md) | 15 action, 116 observation, 200 Hz physics / 50 Hz policy 계약 |
| 시연·카메라·촉각 기록 | [igris-lerobot](../igris/igris-lerobot/README.md), [모듈 AGENTS](../igris/igris-lerobot/lerobot/AGENTS.md) | 현재 `lerobot/` 소스는 루트 Git에 포함. 오래된 patch-only 복원 설명을 그대로 적용하지 않는다 |
| Quest UMI 보정·송신 | [Unity AGENTS](../UMI/VR_Unity/AGENTS.md) | 씬·좌표 보정·pose 전송 계약은 해당 모듈 기준 |
| Robot Agent | [skill catalog](../agent/docs/SKILL_CATALOG.md), [인터페이스 계약](../agent/robot_agent_skill.md) | wrist/palm 정합 및 Stage-A 계약 확인 |

### 유지할 좌표·소유권 규칙

- HL-IK 입력은 torso 기준 `(2,7)`의 `xyz + qw,qx,qy,qz`, m/rad다.
  다른 기록의 `xyzw`를 그대로 전달하지 않는다.
- SDK 31축에서 waist `0:3`, 왼다리 `3:9`, 오른다리 `9:15`, 왼팔 `15:22`,
  오른팔 `22:29`, neck `29:31`이다. 양팔 IK는 `15:29`만 변경한다.
- waist는 caller, 하체 균형은 WALK_LOW/WBC가 소유한다. 인간 body 입력은 상체에
  한정하고 하체 pose 목표를 덮어쓰지 않는 것이 사용자의 방향이다.
- 전신 균형·박스 접촉 실험은 floating base를 유지한다. fixed-pelvis 오프라인 비교는
  그 별도 조건으로 표시한다.
- HL-IK용 모델은 `outputs/hl_ik_20260915/model/igris_c_rcv_hand_torso.*`다.
  WBC의 비슷한 이름의 URDF와 교체하지 않는다. 모델은 소비 모듈·root·hand·EE부터 확인한다.
- `accepted`, `converged`/`success`, `execution_ready`는 다르다. proxy collision,
  상세 collision, 시뮬레이션, 실기 상태 수신, 실제 명령 추종을 각각 보고한다.

## 4. 현재 확인된 상태와 다음 작업

| 항목 | 현재 근거 | 이어서 할 일 |
|---|---|---|
| HL-IK 공통 계층 | EE 우선 `PipelineIK`, QP fallback, 관절·속도·가속도 및 collision gate 구현. `test_pipeline.py` 회귀 검사 통과 | 사용자 EE 입력 / policy 출력에서 같은 계약 적용, 접촉 과제 성능 개선 |
| 온라인 실행 | 별도 IK 생산자 + core `follow_stream`; 현재 `OnlineJointTrajectory`는 q·dq·ddq·jerk를 연결하는 7차 C3 구간과 정지 tail | 오래된 C2 실험 기록과 현재 C3 코드를 구분해 같은 조건에서 다시 비교 |
| 온라인 실험 기록 | 기존 native MuJoCo 기록은 약 100 Hz, 8,668 발행/수신·누락 0. 해당 기록의 파지 성공은 실패 | 시간 성능을 파지 성공으로 확대하지 말고 접촉면/압착/유지 제어 검증 |
| WBC 실행 어댑터 | 같은 knee-v2 정책으로 발목 gain 공간·시작 조건·추가 GC 차이를 분리. 후속 vendor 시뮬레이션에서 0.03/0.05/0.10 m/s의 양발 이륙 확인 | 방향 유지, 좌우 교대, swing clearance, 정지 drift 개선 후 같은 checkpoint로 Isaac/vendor 비교 |
| WBC 남은 한계 | 0.05 m/s에서 30초 생존·착지 L/R 11/8, heading 변화 약 −29.8°. `policy-reset`은 시뮬레이션 전용 | 이전 “0/0 무이륙” 기록은 baseline으로 보존. 실기 시작 절차로 reset을 옮기지 않는다 |
| UMI | pelvis/torso 변환 및 시각화·action 경로 소스, 좌표계 self-check 존재 | mounting/몸통/waist 가정, 전 구간 IK·충돌·시간 검사를 확인한 뒤 실행 준비 판정 |
| 학습형 skill / Progress Model | 앞 절의 개발 방향 합의 | 접촉면·압착·파지 유지 planning과 2D tracking+촉각 기반 상태 판별을 구현·통합 |

위 온라인/WBC 수치의 로컬 근거 파일과 SHA-256은 manifest의 `local_inputs`에 기록한다.
원시 파일은 clone에 포함되지 않으므로, 새 기기에서 그 수치를 재측정했다고 표현하지 않는다.
기존 Linear 상태는 별도 서비스의 시점별 기록이다. 이 Git 인계는 Linear를 갱신하지 않는다.

## 5. Git 외에 복원할 것

manifest는 **파일 목록·해시·환경 버전의 인계 정보**이며 실제 checkpoint나 dataset을
담은 번들이 아니다. 현재 경로와 파일 존재를 확인한 목록이며 전수 dependency lock도 아니다.

| 목적 | 필요한 로컬 입력 | 복원 방법 |
|---|---|---|
| HL-IK 수치 검사 | `outputs/hl_ik_20260915/model/`, `box_plans/full_guarded/ik.npz` | 원본 기기에서 별도 복사하거나 필요한 모델·입력 재생성 |
| 학습 prior 추론 | `training/full/seed_42/best.pt`와 사용한 normalization/config | 같은 checkpoint 해시 확인. 코드만으로 기존 학습 상태가 복원되지는 않음 |
| IK ablation / 그림 | `outputs/hl_ik_pipeline_20260915/final/`, 비교 checkpoint, native scene의 `compliance.json` | manifest와 실험의 입력 해시를 함께 보존 |
| HL-IK 모델 재생성 | vendor description, RCV-hand URDF/mesh, GMR의 IGRIS 설정 | 외부 repo revision과 로컬 수정분 복원 후 `python -m igris.hl_ik.build_models` |
| 재학습 | AMASS, SMPL-X body models, retarget/분할·학습 설정 | 기존 데이터 접근 권한으로 별도 전달. 원본·source split 보존 |
| WBC 평가 | `outputs/wbc_knee_20260915/isaac_final/`, vendor runtime/scene, gain/GC profile | ONNX와 deployment 계약을 쌍으로 전달. 같은 모델·초기화 조건으로 검증 |
| native 박스 실행 | `igris/sim_local/vr_box_eval/results/20260914_synthetic_motion100_1kg/` | 이 결과 폴더를 입력 scene으로 재사용하는 코드가 있으므로 별도 복원 필요 |
| UMI 실제 기록 | 사용한 episode, camera/hand/torso calibration | 원본 기록과 보정을 함께 전달; 코드 테스트만으로 실제 기록을 복구할 수 없음 |

필요한 결과 폴더만 SSH/SCP/rsync 등으로 별도 전달하고 기존 파일을 덮어쓰지 않는다.
외부 저장소의 `tracked_changes=true`는 **원격 commit만 checkout하면 로컬 수정이 빠진다**는
뜻이다. 해당 clone의 변경분·추가 설정은 원본 기기에 남아 있으므로 별도 보존해야 한다.
여기에는 하위 저장소 commit/push나 데이터 업로드를 수행하지 않았다.

### 환경과 경로 주의점

- HL-IK/QP는 원본 기기의 Python 3.10 `gmr` 환경, cuRobo/core는 외부 cuRobo 환경,
  LeRobot은 Python 3.12 `uv` 환경을 사용했다. 실제 측정 package 버전은 manifest에 있다.
  기존 CUDA torch/cuRobo 환경 위에 일반 의존성 설치로 torch를 교체하지 않는다.
- WBC는 [upstream.lock.json](../igris/igris-c-wbc-base/upstream.lock.json)과
  [검증 launcher](../igris/igris-c-wbc-base/scripts/run_verified_upstream.py)를 따른다.
  별도 WBT/Teleop의 Isaac Sim 6 계열 환경과 WBC의 Isaac Sim 5.1 실행 기록을 섞지 않는다.
- `build_models.py`의 xacro 실행 경로, `core_online.py`의 Python 경로, native/Docker
  실행 코드와 생성 URDF/MJCF·manifest에 원본 기기의 절대 경로가 남아 있다.
  새 경로에서는 이를 확인하고 모델을 재생성하거나 경로를 조정한 뒤 해시/FK를 다시 검증한다.
- `igris/igris_c_pixi_env`와 vendor source는 무조건 submodule update로 생기지 않는다.
  manifest의 `external_repositories`와 `.gitmodules`를 구분한다.
- LeRobot은 현재 루트에 소스와 `uv.lock`이 들어 있다. 해당 모듈에서 `uv sync --locked`
  등 필요한 extras를 선택한다. 기존 부가 DDS 설치를 보존할 때는 `uv run --no-sync`를 쓴다.
  Rerun pelvis 검사는 `--with yourdfpy`가 필요했다.
- NIC 이름, DDS domain/namespace, camera/tactile calibration은 기기별로 재확인한다.
  과거 IG17 수신 성공은 새 기기의 연결·제어 승인 상태를 의미하지 않는다.
- 프로젝트 전용 Graphify 안내는 함께 전달된다. 사용자 홈의 skills/plugins 및 Graphify
  runtime은 별도 설치 항목이며, 일반 소스 탐색에 Graphify 실행은 필수가 아니다.

## 6. 작은 단위로 복원 확인

아래는 저장소 root 기준이다. `python`은 각 블록에 명시한 모듈 환경의 interpreter를
뜻한다. 실행 전에 해당 환경을 활성화한다.

```bash
# cuRobo/core 환경: SDK/하드웨어 없이 실행하는 관련 단위 검사
PYTHONPATH=igris-core/igris_core PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q igris-core/igris_core/tests/test_online_trajectory.py \
  igris-core/igris_core/tests/test_walk_motion.py

# gmr 환경: 먼저 위 표의 모델과 full_guarded 입력을 복원
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  igris/hl_ik/test_core.py igris/hl_ik/test_pipeline.py

# torch/pytest가 있는 환경: WBC의 물리 시뮬레이터를 시작하지 않는 검사
PYTHONPATH=igris/igris-c-wbc-base/src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q igris/igris-c-wbc-base/tests/test_deployment_runtime.py \
  igris/igris-c-wbc-base/tests/test_slow_rewards.py \
  igris/igris-c-wbc-base/tests/test_knee_analysis.py \
  igris/igris-c-wbc-base/tests/test_vendor_liftoff.py

# cuRobo 환경: pelvis/torso 좌표 변환 검사
PYTHONPATH=igris/igris_curobo/src python igris/igris_curobo/tests/test_umi_pelvis_q.py

# LeRobot 환경: 소스 디렉터리에서 실행
(cd igris/igris-lerobot/lerobot && \
  uv run --no-sync --with yourdfpy python tests/robots/test_umi_pelvis_rerun.py)
```

`eaad9e9` 소스 공개 시 관련 pytest 31개(core 8 / HL-IK 15 / WBC 8),
UMI self-check 2개, 그림 생성 4개를 원본 기기에서 확인했다.
현재 인계는 문서 변경이며 이 결과를 새 기기·전체 시스템·실기 검증으로 확대하지 않는다.

새 기기의 Codex에서 저장소를 연 뒤 다음처럼 요청하면 된다.

> AGENTS.md와 docs/HANDOFF.md를 읽고 Project_Humanoid 작업을 이어서 진행해줘.
> docs/handoff_manifest.json을 기준으로 선택한 모듈의 환경과 입력 존재 여부부터 확인해줘.
> 기존 변경과 원본 데이터를 보존하고, 구현·오프라인·시뮬레이션·실기 검증을 구분해줘.
> 이번에 이어서 할 작업은: [원하는 작업].
