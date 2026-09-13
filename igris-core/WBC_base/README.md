# WBC_base

IGRIS-C의 제조사 공개 torso-root Isaac plant 위에서 새로 학습하는 15축
하지/허리 WBC 기준선이다. 기존 pelvis-root USD, 기존 정책 가중치, 기존
observation normalizer를 가져오지 않는다.

## 현재 범위

- 기준 upstream: `robrosinc/robros_lab_public@b72d87190ee6893cf6f3db8dc417d1750518040a`
- plant: upstream `IGRIS_C_LOCOMOTION_CFG` 그대로
- floating root: torso인 `base_link`
- pelvis/heading anchor: `Link_Waist_Pitch`
- policy action: 다리 12축 + 허리 3축, 총 15축
- 상지 8축: policy action을 소비하지 않고 공식 default pose를 hold
- actor observation: 58값 frame 2개, 총 116값
- physics/policy 주기: 5 ms / 20 ms
- PPO actor/critic/optimizer: scratch

현재 7D command는 `[vx, vy, wz, height, roll, pitch, yaw]`이다. 첫 기준선에서는
앞의 세 속도만 변하고 body target은 `[0.94, 0, 0, 0]`으로 고정한다. 이후 기존
body-pose curriculum을 같은 계약에 추가할 수 있다.

## 의도적으로 가져오지 않는 것

- `igris_c_corrected.unlocked.usd` 및 1 kg dummy root
- pelvis에서 torso를 합성하는 관측 변환
- vendor foot collision override
- 고정 5 ms custom target delay
- 기존 BC/PPO checkpoint와 running statistics

공식 plant의 `DelayedPDActuatorCfg(min_delay=0, max_delay=2)`를 사용하므로 별도
target delay를 중복 적용하지 않는다.

## 로컬 계약 검사

```bash
cd WBC_base
PYTHONPATH=src pytest -q
python scripts/verify_upstream.py /path/to/robros_lab_public
```

두 번째 명령은 upstream Git commit과 학습에 사용하는 allowlist 파일의 SHA-256만
검사한다. 저장소의 `public/` 디렉터리는 학습 입력으로 사용하지 않는다.

## Isaac 통합

Isaac Sim을 시작한 다음 `import wbc_base.tasks`가 실행되어야 Gym task가 등록된다.
공식 `train.py`를 복사하거나 수정하지 않는다. `run_verified_upstream.py`가 잠긴
SHA-256을 확인한 뒤 메모리에서만 `wbc_base.tasks` import를 추가한다. import 위치는
upstream AppLauncher가 시작된 뒤다.

제조사 공개 `mdp/actions.py`는 고정된 IsaacLab `f4aa17f`에서 re-export되지 않는
`isaaclab.envs.mdp.actions.ActionTermCfg`를 import한다. `wbc_base.compat`는 task import
직전에 이를 원래 정의인 `isaaclab.managers.ActionTermCfg`로 alias한다. 이 shim은
plant, 관측, reward 또는 action 계산을 바꾸지 않는다.

```python
import robros_lab_public.tasks
import wbc_base.tasks
```

등록 task:

- `WBC-Base-Flat-IGRISC-v0`: 공식 domain randomization을 유지한 scratch 학습
- `WBC-Base-Flat-IGRISC-Nominal-v0`: 64-env randomization-light plant/학습 smoke
- `WBC-Base-Flat-IGRISC-Play-v0`: 1-env zero-command 확인

실제 GPU 학습 전에는 upstream 검증, 1-env no-policy settle, 64-env 32-update smoke를
순서대로 수행한다. smoke 성공은 걷기 성공이나 sim-to-real 검증을 뜻하지 않는다.
Nominal 프로파일도 공식 actuator의 `0~2` physics-step delay 샘플링은 유지하므로
완전 결정론적 plant라고 부르지 않는다.

실행 예시:

```bash
# 1 env, 10 s, command/action zero settle
python scripts/zero_action_settle.py \
  --upstream-root /path/to/robros_lab_public \
  --output evidence/zero_action_settle.json \
  --headless --device cuda:0

# 64 env x 32 PPO updates, scratch nominal smoke
python scripts/run_verified_upstream.py train \
  --upstream-root /path/to/robros_lab_public \
  --isaaclab-root /path/to/IsaacLab \
  --output-root evidence/nominal_smoke \
  --task WBC-Base-Flat-IGRISC-Nominal-v0 \
  --num_envs 64 --max_iterations 32 --seed 42 \
  --headless --device cuda:0
```

WBC zero-action 종료가 배치 오류인지 확인할 때는 동일 스크립트에
`--task Isaac-Velocity-Phase-Flat-IGRISC_Play`를 주어 제조사 task를 A/B control로
실행한다. 둘 다 feedback policy가 없는 open-loop 검사이므로 장시간 기립 성공 자체를
학습 전제조건으로 해석하지 않는다.

## 아직 옮기지 않은 방법론

현재 버전은 plant와 policy I/O 경계를 먼저 고정한다. 아래 항목은 별도 변화로
추가하여 원인을 섞지 않는다.

- 5개 이산 명령의 `20 s stand -> 20 s move -> 10 s stand` scheduler
- 시작 heading 유지 및 cross-velocity 진단 reward
- WalkV5 measured-q 목표 완화와 PJS/GLOBAL HARD projector
- 상지 자세, 손목 하중 및 FALCON-inspired curriculum
