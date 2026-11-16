# 4090 main 통합 — 2026-11-04

현재 시작 명령은 canonical LeRobot main에서
`bash examples/igris/pick_place_web/service.sh start`다.
[main/catalog.yaml](main/catalog.yaml)의 15개 정책을 사용하며 실행 source·cwd·asset root를 main에 맞춘다.
기존 제어·모델·pose 값과 외부 가중치/sample 위치는 유지했다.
`active_catalog.txt`를 기본 실행 입력으로 사용하지 않는다.
ROS Bundle6 설치본은 `$HOME/workspace/five_sensor_ws/install_igris6/five_sensor_msgs`를 사용한다.
시작은 웹과 모델 관리만 준비하며 로봇 동작을 자동으로 요청하지 않는다.
현재 운영 방법과 환경변수는 [README.md](README.md)를 따른다.

아래는 이전 배포 이력이다. 아래의 catalog 선택·모델 수·시작 경로는 현재 기본값이 아니다.

# 4090 pick/place 웹 설치

## 기존 17D Pick/Place 200을 epoch50으로 전환 — 2026-11-02

사용자 요청으로 `pick_200`과 `place_200`의 가중치를 각각 정확히 epoch50으로 전환했다.
원본은 `/DATA/ykkim/lerobot/experiments/act_pick_place_60_200_20261031/runs/{variant}/checkpoints/epoch_050`이다.
검증 normalized_l1_first_15는 Pick 0.1503734241, Place 0.1249361430이다.
표시는 `허리+양팔 17D · epoch 50`이며 Init pose에도 허리 3축과 양팔 14축이 포함된다.

현재 `active_catalog.txt`는
`/home/rcv/workspace/Project_Humanoid/.local/act_200_epoch050_web_20261102/configs/catalog.yaml`을 가리킨다.
기존 모델 ID를 유지해 17D Pick→Place 전환 경로를 그대로 사용한다. 양팔14D best 두 모델을 포함한
나머지 7개 항목과 공통 제어 설정은 변경하지 않았다. 이전 catalog와 best 가중치도 보존했다.

두 epoch50 가중치·processor의 전송 해시, 데이터/첫 자세 출처, 실제 CUDA 추론과 reset 재현,
첫 자세 명령을 검증했다. 이번 로딩 작업에서 물리 로봇 명령은 전송하지 않았다.
검증·백업은 4090 `.local/act_200_epoch050_web_20261102/`와
원본 기기 `/DATA/ykkim/lerobot/experiments/act_200_epoch050_web_20261102/`에 있다.
아래 catalog 경로는 이전 배포 기록이다.

## 양팔 14D 모델 추가 — 2026-11-02 저녁

현재 8128 목록은 기존 7개와 다음 2개를 합한 9개 모델이다.

| 등록 ID | 고정한 best checkpoint | 검증 normalized_l1_first_15 |
|---|---:|---:|
| `pick_200_14d` | epoch42 | 0.1414834686 |
| `place_200_14d` | epoch29, 학습 중 스냅샷 | 0.1180536394 |

`active_catalog.txt`는 `/home/rcv/workspace/Project_Humanoid/.local/act_14d_web_20261102/configs/catalog.yaml`을 가리킨다.
이 catalog는 기존 `configs_v12/control.yaml`과 기존 7개 모델 설정을 그대로 참조한다.
아래의 7개 모델 설명과 `configs_v12/catalog.yaml` 경로는 이 추가 이전 배포 기록이다.

새 두 모델은 양팔 14축만 관측·예측하며 첫 자세도 각 모델 학습 ep0/frame0의 14축 action이다.
첫 자세 이동 중 허리 등 소유하지 않는 축의 명령을 유지한다. 팔 gain은 기존 웹 설정에서 가져온다.
체크포인트와 정규화 processor는 별도 복사본이며 Place 학습이 진행돼도 이 스냅샷은 자동 갱신되지 않는다.
14D 모델은 제어 시작 전에 선택한다. 파지 유지 중 모델 전환 대상은 기존 17D pick/place 네 모델이다.

14D·기존 동작 검사 39개, 두 모델의 CUDA 추론·reset 재현·첫 자세 명령 검사,
실제 브라우저의 9개 모델 선택을 통과했다. 이번 등록·검증에서 로봇 명령은 전송하지 않았다.
검증·백업은 4090 `.local/act_14d_web_20261102/`, 원본 기기
`/DATA/ykkim/lerobot/experiments/act_14d_web_20261102/`에 있다.

설치 위치: `/home/rcv/workspace/Project_Humanoid/.local/act_pick_place_web_20261102`

웹 주소:

- 같은 연구실 LAN: `http://192.168.50.12:8128`
- 4090 자체 브라우저: `http://127.0.0.1:8128`

전용 `igris-pick-place-web.service`를 사용한다. 기존8131 녹화 웹과8127 조작 웹의 파일이나 서비스를
변경하지 않는다. 웹 시작은 등록된7개 모델을 GPU에 로드하고 대기한다. 로봇·센서는 사용자가 실행 버튼을 누른 뒤
기존4090 ACT runner에서 연결한다.

## 모델과 첫 자세

| 모델 | 고정한 best checkpoint | 학습 상태 |
|---|---:|---|
| pick_60 | epoch135 | 200 epochs 완료 |
| place_60 | epoch196 | 200 epochs 완료 |
| pick_200 | epoch149 | 200 epochs 완료 |
| place_200 | epoch120 | 학습 중 스냅샷 |
| Scenario A Head + Wrist + Tactile | epoch38 | 고정한 best |
| Scenario A Head + Joint torque | epoch54 | 고정한 best |
| π0.5 T5 EVO 5 sensors | step15000 | 학습100개, 고정 체크포인트 |

`place_200`은 설치 때 고정한 스냅샷이다. 원본 학습이 진행돼도 서비스의 가중치가 실행 중 바뀌지 않는다.
업데이트는 새 체크포인트·정규화 processor·해시를 한 묶음으로 준비한 후 모델 서버를 다시 로드해야 한다.

각 모델의 **첫 학습 에피소드 frame0 `action`**을 목표 자세로 사용한다.
현재 등록된7개 모델 모두 waist와 양팔17축의 기록 명령을 그대로 사용한다.
Pick action yaw는+0.844rad, place는−1.265970rad, Scenario A 두 모델과π0.5는0rad다.
UI의 관측 yaw와 action 목표 yaw를 구분하며, 모델 관측 입력과 원본 데이터는 바꾸지 않는다.
현재 catalog는 `active_catalog.txt`가 가리키는 `configs_v12/catalog.yaml`이다.

1. GPU에 올라온 모델을 선택한다.
2. **학습 첫 프레임 자세로 이동**을 누른다.
3. 도착 대기 상태를 확인하고 **새 관측으로 추론 시작·재개**를 누른다.
4. **감속·현재 자세 유지**는 첫 자세로 자동 복귀하지 않는다.
5. Pick 완료 후 **추론 정지 · 파지 자세 유지**를 누르고 감속 완료를 기다린다.
6. 유지 중 Place를 선택한다. 같은100Hz sender와 마지막 joint-space 명령을 유지한 채 GPU client만 바꾼다.
7. **학습 첫 프레임 action 자세로 이동** 후 도착하면 **새 관측으로 추론 시작·재개**를 누른다.
   모델 전환 직후에는 첫 자세 이동을 완료하기 전까지 재개를 허용하지 않는다.
8. **제어 종료 (송신 중단)**는 실제 writer를 닫는다. 파지를 유지한 모델 전환에는 위 유지 경로를 쓴다.
   웹 재시작이나 제어 종료 후 새 실행은 연속 handoff가 아닌 일반 cold start다.

**현재 자세에서 추론 시작**은 첫 자세 이동을 생략하고 기존 진입 검사를 수행한다.
실기용8128 화면의 이동·추론 버튼은 실제 명령 실행을 요청하는 버튼이다. 설치·검증에서는 이 버튼들을
누르지 않고, 별도 `sample + shadow` 실행기에서 같은 흐름을 확인한다.

첫 자세와 원본 action의 일치는 샘플·학습 설정 해시와 첫 학습 에피소드/frame0 출처로 검증한다.
Action 자세에서는 과거 state→action 차이를 허용하던 초기 진입 예외를 적용하지 않는다.
첫 자세 이동은 기존 제한에 맞춰 시간을 정하며, ACT 연결의 속도·가속도·jerk gate는 사용자 요청으로 OFF다.
새 서비스는 관절 추종 오차0.3rad 초과와100Hz 송신 기한10ms 초과 시 중단하는 검사를 켠다.
이는 참고한 기존 e124 설정의 비활성 값을 그대로 물려받지 않도록 새 catalog에 명시한 설정이다.

## 서비스 관리

4090에서:

```bash
bash /home/rcv/workspace/Project_Humanoid/.local/act_pick_place_web_20261102/overlay/service.sh status
bash /home/rcv/workspace/Project_Humanoid/.local/act_pick_place_web_20261102/overlay/service.sh logs
bash /home/rcv/workspace/Project_Humanoid/.local/act_pick_place_web_20261102/overlay/service.sh stop
bash /home/rcv/workspace/Project_Humanoid/.local/act_pick_place_web_20261102/overlay/service.sh start
```

서비스를 종료하면 이 웹이 소유한 등록된 GPU 프로세스도 종료된다. 다시 시작하면 등록된 모델을 로드하고 대기한다.
자동 실패 재시작에서도 새 실행 폴더를 만들며 이동을 자동 재개하지 않는다.
`active_catalog.txt`는 현재 catalog 경로, `latest_run.txt`는 최근 실행 폴더를 가리킨다.
실행 로그와 결과는 `runs/`, 검증 결과는 `verification/`에 저장한다.

## 재현과 확인

- `bundle/`: 원본과 별도로 고정 복사한 네 체크포인트·processor·학습 runtime·첫 프레임 자료.
- `bundle/files_sha256.json`: 전송한1350개 파일의 해시와 크기.
- `configs*/`: 제어 설정, 모델별 첫 자세, 원본과 수치가 같은6개 관측 feature의 샘플.
- `framework/skill_orchestration/`: 앞서 구현한 감독기·증거·실시간 명령 모듈의 소스 복사본.
- `overlay/upstream_sha256.json`: 이 어댑터가 검토한4090 실행기 코드의 해시. 코드가 달라지면 기동 전에 확인한다.

이번 UI는 수동 모델 선택과 첫 자세 이동용이다. 자동 pick→place 반복과 파지·해제 판정은
`SupervisedExecutor`의 별도 계약이며, 이 웹에서 사용자의 모델 선택을 대신해 자동 실행하지 않는다.
학습 원본의 첫 프레임과 실제 CUDA 추론, 명령 생성·상태 전이 검증을 실제 로봇 작업 성공과 구분한다.

`sample + shadow` 검증은 고정된 학습 첫 프레임을 모델 입력과 측정 관절값으로 사용하고 명령을
생성·직렬화하는 시험이다. 자세 도착은 명령 궤적으로 확인하며 물리 시뮬레이션은 하지 않는다.
실시간 카메라·촉각 연결, 실제 관절 추종, 충돌·파지 성공을 검증하지 않는다.
학습 데이터의 상자·주변 물체를 웹이 배치하거나 확인하는 기능도 포함하지 않는다.

2026-11-02 action 자세 전환 검증: 오프라인32개 검사와 실제6개 모델 설정의 첫 자세 궤적을
검증했다. 실제 reset 코드가 action17에 도착하고 waiting에 머무르는지 확인했으며,
이는 이상적인 명령 추종을 넣은 오프라인 검사다. 실기·충돌·작업 성공 검증은 아니다.
근거는 `/DATA/ykkim/lerobot/experiments/act_action_pose_20261102/`에 있다.

## T5 EVO π0.5

등록 ID는 `pi05_t5_evo_15000`이며 체크포인트는
`/media/rcv/T5_EVO/dataset/Box_Pickup_pallete_ep01-60_01-40_pi05`에서 읽는다.
T5 EVO가 마운트되어 있어야 한다. 원본 가중치·설정은 수정하지 않는다.
첫 입력은 학습 source new30의 고정 revision에서 확인한 ep0/frame0이다.
촉각8행은120×320 검정 canvas에 맞춘 뒤 학습과 동일하게224×224로 letterbox 변환한다.

학습 시 저장된 chunk50/horizon15는 보존하며, 실행기는 매 관측에서 새로 계산하도록
`n_action_steps=1`로 실행한다. 웹의 실제 forward 계측은π0.5에도 적용된다.
서버는 준비 상태를 표시하기 전에8회 예열한다. 첫 실행에서는 컴파일에 수분이 걸릴 수 있다.
검증에서는 초기 컴파일155.07초, 이후30개 저장 프레임 호출 중앙값110.98ms·최대115.85ms였다.
이는 실시간 센서 수신부터 제어까지의 전체 지연이나 작업 성공 결과가 아니다.

통합 배포 소스117개 단위 검사를 통과했다. 파일·데이터 출처·CUDA 결과·배포 백업은
`/DATA/ykkim/lerobot/experiments/act_pi05_t5_20261102/`와4090의동명 `.local/` 폴더를 따른다.
100Hz 저장 지연 수정과 증거 범위는 [FRESHNESS.md](FRESHNESS.md)의 deadline 절을 따른다.

## 추론·첫 자세·데이터 취득의 PD gain

`configs_v12/control.yaml`은 사용자 요청으로 통일 작업 이전 WALK_LOW 팔 gain을 명시한다.
기존 `act_web_policies.yaml`의 공통 control도 같은 값을 사용하며, 허리 gain은 기존 값을 유지한다.
컨트롤러가 직전에 사용하던 임의의 팔/허리 gain을 다음 실행에 상속하지 않는다.

| 순서 | kp | kd |
|---|---|---|
| Waist yaw/roll/pitch | 100,100,100 | 14,18,18 |
| 왼팔 shoulder pitch/roll/yaw, elbow pitch, wrist yaw/roll/pitch | 150,150,150,100,20,20,20 | 5,5,5,5,3,3,3 |
| 오른팔 shoulder pitch/roll/yaw, elbow pitch, wrist yaw/roll/pitch | 150,150,150,100,20,20,20 | 5,5,5,3,3,3,3 |

`PreGraspReset`은 추론 gain을 첫 자세 이동·도착 유지·정지·재개에 그대로 사용한다.
`commands.jsonl`에도 실제 `kp`, `kd`를 기록한다. 모델이 소유하지 않는 다리·목 gain은 보존한다.
4090 데이터 취득 operator의 보행·호이스트 profile도 같은17축 값이다. 저장 자세의 과거 captured PD는
출처로 보존하지만 이동 명령에는 적용하지 않는다. 원본 녹화와 자세 JSON은 수정하지 않았다.
Operator는 다음 사용자 제어 연결 때 새 worker가 설정을 읽는다. 단순 설정 적용을 위해
LowCmd/TOW 연결이나 Ready 동작을 실행하지 않는다.

전후 소스·프로필 출처·검증·배포 백업은
`/DATA/ykkim/lerobot/experiments/act_gain_unification_20261102/`와4090의동명 `.local/` 폴더에 있다.
이번 팔 gain 복원 전 추론 설정 백업은 `/tmp/igris_gain_restore_20261102/inference/`에 있다.

## Pick→Place 파지 명령 연속성 수정 — 2026-11-02

최근 실제 pick_60→place_60 로그에서 gain은 같았지만 새 run의 `initial_command()`가
소유17축 목표를 측정값으로 덮어썼다. 왼 어깨 yaw 목표가0.276435rad 바뀌었고,
계산상 P항이−12.4396에서0으로 내려갔다. 실측 접촉력으로 해석하지 않는다.
실제 Place 팔 action 목표와 Pick 마지막 명령의 차이는 최대0.008799rad였다.

유지 중 전환은 pick/place60·200 네 모델에 한정한다. 같은 DDS writer/센서/세션에서
명령과 kp/kd를 유지하며, 파일·계약 확인과 첫 자세 다항식 준비는 송신 루프 밖에서 수행한다.
새 resident client 연결·검증·reset 성공 전에는 기존 client를 닫지 않는다. 준비 실패는
기존 유지 상태로 돌아가며, 성공해도 이동·추론을 자동 시작하지 않는다.
이전 generation 결과는 버리고 명시적 재개 이후 새 관측만 받는다.

이 전환에 한정해 팔의 첫 action은 유지 명령과0.4rad 이내인지 검사한다.
허리 도착은 실제 관절값을 확인하며, 모든17축의 실제 추종0.3rad 및 관절/PJS·freshness·
100Hz deadline 검사는 유지한다. 접촉 중 팔 명령 궤적 완료를 파지 성공으로 표시하지 않는다.
일반 cold start의 실제 관절 기준 시작 허용치는 사용자 요청으로0.4rad다.
Init Pose 도착 판정은0.2rad 이내를0.25초 연속 유지해야 하며, 도착 대기 제한5초는 유지한다.

근거·배포 백업: 원본 기기 `/DATA/ykkim/lerobot/experiments/act_handoff_fix_20261102/`,
4090의 `.local/act_handoff_fix_20261102/`. 실제 로그 재생은 이상적 허리 추종과 기록된 팔
오차를 사용한 오프라인 검사다. GPU 교체 검사는 실제 모델을 사용하되 DDS·live 센서는
금지했다. 실물 로봇을 움직여 파지 유지 성공을 검증한 결과는 아니다.
