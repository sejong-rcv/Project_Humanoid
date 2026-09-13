# 캡처 자세의 첫 동역학 시험

입력은 기존 IGRIS-C RCV-hand 고정 베이스 MJCF, 기존 25개 캡처 후보, 실제 V2 브래킷·받침판 STL입니다. 원본 프로젝트는 수정하지 않고 현재 프로젝트 `artifacts/` 아래에 장면과 결과를 생성합니다.

## 두 시작 자세를 분리

- `artifacts/capture_sim/`: 모든 관절 0을 가정한 HOME. 브래킷·받침판이 오른쪽 허벅지와 겹쳐 후보 경로를 선택하지 않음.
- `artifacts/capture_sim_default/`: `igris_mit_sim/config/default_pose.json`의 기존 시뮬레이션 기본 자세. 이 값은 실기 HOME이 아님. CAD 여유가 있는 후보 한 개를 선택해 시작 서비스 순서, 이동, 2초 정착, 복귀를 시험.

단순화한 충돌 형상의 경고를 실제 삼각형 메시의 Boolean intersection으로 재확인한 결과는 `camera_and_collision_check.json`에 기록합니다. `measured_clearance.json`은 실행 중 측정된 q를 60 Hz로 샘플링한 CAD 여유 검사입니다. 로봇 전체의 자기 충돌 검증은 아닙니다.

## 실행

현재 프로젝트 루트에서 장면 준비:

```bash
python tools/prepare_capture_sim.py
python tools/prepare_capture_sim.py --home-reference sim-default
```

SDK Python 3.12 환경에서 물리 시험:

```bash
env PYTHONPATH=/home/tjkim/Documents/ChatGPT/IGRIS-C \
  LD_LIBRARY_PATH=/home/tjkim/workspaces/Project2026.Humanoid/igris/igris_c_sdk_public/python/.pixi/envs/default/lib \
  /home/tjkim/workspaces/Project2026.Humanoid/igris/igris_c_sdk_public/python/.pixi/envs/default/bin/python \
  -m igris_capture_control.simulation \
  --manifest artifacts/capture_sim_default/scene_manifest.json
```

렌더링 및 보드 검출:

```bash
MUJOCO_GL=egl python tools/render_capture_sim.py
python -m unittest discover -s tests -q
```

## 실제로 시험한 경로

시작 상태 머신 → 시뮬레이션 서비스 구현 → native SDK LowCmd 객체 → 10 physics-step 지연 → MIT PD+모델 bias 보상 → MuJoCo `mj_step` → native SDK LowState 객체 → 시작 조건·추종 오차 확인.

제어 주기 300 Hz, 물리 주기 2100 Hz는 **시뮬레이션 시간 기준**입니다. DDS participant를 만들지 않으며 실제 네트워크 지연이나 300 Hz 실시간 스케줄링을 검증한 결과가 아닙니다. 서비스 역시 제조사 서버가 아닌 상태 전이용 시뮬레이션 구현입니다.

qpos 쓰기는 초기 조건 설정 한 번뿐이며, 물리 실행 중에는 토크를 가해 적분합니다. 영상 생성 때의 qpos 쓰기는 기록된 **실측 시뮬레이션 상태의 재생**입니다. 물리 실행의 명령 추종을 대신하지 않습니다.

## 해석 범위

고정 베이스는 호이스트의 흔들림·스트랩 힘을 모델링하지 않습니다. 31축 직렬 PJS 토크 액추에이터이며 실제 병렬 링크 구동 매핑은 검증하지 않습니다. 원본 MJCF는 로봇 자기 접촉을 비활성화합니다. 브래킷 질량은 밀도 1240 kg/m³, 내부가 꽉 찬 PLA를 가정하며 출력 인필·볼트·종이 실제 질량은 미측정입니다. 종이·접착제 두께는 0.2 mm 가정입니다. D435 내외부 파라미터는 도면과 명목 FOV를 사용합니다.

따라서 이 시험의 통과는 해당 가정에서 한 후보로 움직이고 보드를 관측했다는 의미입니다. 25개 전체 자세, 실제 HOME, DDS 서비스/전송, 실기 구동 검증 완료를 뜻하지 않습니다. 특히 브래킷을 장착한 상태에서 영점 HOME으로 이동하는 절차는 이 결과로 진행하면 안 됩니다.
