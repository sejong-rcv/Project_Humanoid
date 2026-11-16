# Runtime workflows

모든 명령은 저장소 루트에서 실행합니다. 먼저 offline 계산과 preview를 확인한
뒤, 필요한 경우에만 SDK read-only 입력으로 확장합니다.

## Offline 계산과 Viser

~~~bash
# Box skill preview. DDS/LowCmd 없이 실행
igris-box-skills-viser \
  --robot-source offline \
  --port 8093

# Grasp-lock + virtual-object preview. DDS 없이 실행
igris-live-grasp-viser \
  --port 8080
~~~

igris-box-skills-viser --q-json path/to/snapshot.json으로 준비된 31축
configuration 또는 q_sdk가 포함된 snapshot을 불러올 수 있습니다.

## Virtual VR tracker preview

두 terminal을 사용합니다.

~~~bash
# terminal 1: trusted GMR replay → latest-only ZMQ packet
igris-vr-virtual-bridge /path/to/trajectory.pkl \
  --endpoint tcp://127.0.0.1:5555

# terminal 2: nominal robot + read-only neutral preview
igris-vr-neutral-viser \
  --robot-source nominal \
  --endpoint tcp://127.0.0.1:5555 \
  --port 8081
~~~

--robot-source nominal은 simulated home을 표시하는 preview입니다. measured
robot validation이 아닙니다. 실제 LowState를 붙일 때는 native SDK 환경에서
--robot-source sdk를 사용하고, 그 경우에도 이 command는 LowCmd를 publish하지
않습니다.

## SDK read-only workflow

native SDK가 요구하는 Python 3.12 환경에서 실행합니다. namespace와 DDS
domain/topic은 실제 setup에 맞게 지정합니다.

~~~bash
# LowCmd/LowState stream 관측 및 preflight
igris-real-preflight \
  --namespace igris_c_IG17 \
  --domain-id 0 \
  --duration-s 5

# fixed-waist IK monitor-only Viser
igris-real-viser \
  --namespace igris_c_IG17 \
  --domain-id 0 \
  --port 8080

# IMU ground/facing/approach/twist preview
igris-real-palm-align-viser \
  --namespace igris_c_IG17 \
  --domain-id 0 \
  --port 8091

# collision envelope editor
igris-collision-editor-viser \
  --namespace igris_c_IG17 \
  --domain-id 0 \
  --port 8092
~~~

위 네 명령은 read-only subscriber/monitor 경계로 실행합니다. 각 도구의
--help에서 domain, topic, IMU mount, collision model/output 옵션을 확인합니다.

## LowCmd command mode

igris-real-viser는 기본적으로 monitor-only입니다. command-enabled 경로는
다음 두 조건이 모두 필요합니다.

1. 프로세스를 --enable-lowcmd로 시작합니다.
2. Viser GUI에서 명시적으로 Activate합니다.

~~~bash
igris-real-viser \
  --enable-lowcmd \
  --namespace igris_c_IG17 \
  --domain-id 0 \
  --port 8080
~~~

이 명령은 실기 승인 후에만 사용합니다. 시작 전 preflight, 원래 LowCmd writer
확인, source quiet period, emergency stop 접근성을 확보해야 하며, 동시에 두
LowCmd writer를 실행하지 않습니다. package의 계산 결과만으로 command mode를
활성화하지 않습니다.

command-enabled mode의 기본 trajectory/publish rate는 100 Hz이며, stale
LowState, stream echo, fixed-axis/arm tracking error, deadline miss 등 runtime
gate가 실패하면 motion을 유지하거나 잠급니다. 이 경로는 torque enable, BMS,
gripper closure, 물리 emergency stop을 대신하지 않습니다.

자세한 판단 기준은 [Safety and validation](SAFETY_AND_VALIDATION.md)를
확인합니다.

## Launcher

scripts/의 run_*.sh는 특정 SDK/GPU/실험 디렉터리 구조를 전제로 할 수 있습니다.
대표적으로 다음 launcher가 있습니다.

- scripts/run_box_skills_viser.sh
- scripts/run_real_palm_align_viser.sh
- scripts/run_collision_editor_viser.sh
- scripts/run_hybrid_palm_align_viser.sh
- scripts/run_right_hand_box_viser.sh
- scripts/run_tow3_right_hand_observer.sh

launcher가 참조하는 SDK 경로가 현재 환경과 다르면 IGRIS_SDK_ROOT,
IGRIS_PYTHON, IGRIS_GPU_PYTHON을 확인하고 직접 console script를
호출합니다. experiments/의 benchmark/room script는 일반 quickstart가
아닙니다.
