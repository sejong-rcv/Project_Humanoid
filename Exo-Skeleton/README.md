# Exo-Skeleton — TOW3 / IGRIS-C relay

TOW3 명령을 Target Sim 또는 실로봇에 중계하고, 오른쪽 버튼으로 PyRoki 팔 제어와
허리 회전을 전환하는 개발 코드다. 2026-09-12 로컬 중계기 스냅샷을 정리해 추가했다.
기존 `igris/` 아래 코드는 이 업데이트에서 수정하지 않는다.

- [코드 구성·입출력·버튼 계약](sim_local/tow3_relay/README.md)
- [구현 상태·미완료 항목·검증 한계](sim_local/docs/relay-status.md)
- [TOW3 없는 Mock 개발](sim_local/MOCK_TOW3.md)
- [실로봇 실행 경계](sim_local/REAL_ROBOT.md)

## TOW3 데이터 녹화

[녹화·재생 실행 방법](tow3_recording/README.md): 오른쪽 B로 시작/저장하는
CycloneDDS MasterArmState 녹화 및 정면·사선 오프라인 영상 도구.

## 포함 범위

`sim_local/tow3_relay/`의 Python 소스와 회귀 테스트, 단일/dual/실기 launcher,
PyRoki runtime Dockerfile, Sim/실기 설정, RCV-hand MJCF를 포함한다.
과거 GMR/SONIC 작업, Docker 이미지 아카이브, SDK wheel/바이너리, 메시 파일,
실행 로그와 개인정보가 포함된 로컬 절대 경로는 포함하지 않는다.

로컬 소스의 제어 로직은 변경하지 않았다. 업로드 설정의 경로만 저장소 배치에 맞게 바꿨다:
`pyroki.checkout=../../igris/igris_pyroki`, image archive=`../vendor/igris-c-mujoco-sdk.tar.gz`.
archive는 YAML 위치 기준, 현재 구현의 상대 `pyroki.checkout`은 실행 cwd 기준이다.
반드시 아래처럼 `Exo-Skeleton/sim_local`에서 실행한다. 다른 cwd에서 실행하려면
`pyroki.checkout`을 자신의 실제 절대 경로로 지정한다.
로컬에서 사용했던 개발 worktree와 이 저장소의 PyRoki revision이 동일하다고 가정하지 않는다.

## 실행 자산 준비

소스만 clone한 상태는 실행 자산이 완비된 상태가 아니다. 제조사 배포본/기존 검증 환경에서 준비한다.

1. `Exo-Skeleton/vendor/igris-c-mujoco-sdk.tar.gz`: 공급 simulator 이미지.
   기존 `igris-c-vanilla:2.1.0post1` 이미지가 있으면 재로드는 필요 없다.
2. `Exo-Skeleton/sim_local/vendor/igris_c_sdk-2.1.0.post2-py3-none-any.whl`:
   `Dockerfile.pyroki-runtime`이 사용하는 SDK wheel.
3. `Exo-Skeleton/igris_c_description_public/`: RCV-hand MJCF가 참조하는 제조사 description/mesh 트리.
   MJCF 자체만으로 손 모델이 완성되는 것은 아니다. 기존 검증 자산과 일치하는 버전을 준비한다.
4. 저장소 `igris/igris_pyroki/`의 의존성과 API 호환성을 확인한다. 다른 checkout을 쓰면 두 relay YAML의
   `pyroki.checkout`을 해당 경로로 바꾼다. 실행 전 `elbow_pitch_rad=None` 지원도 확인한다.

```bash
cd Exo-Skeleton/sim_local
./build_pyroki_runtime.sh
./simctl load
```

Docker, GUI 표시 환경과 실제 장비에 맞는 NIC 경로가 필요하다. runtime image의 빌드·GPU backend·
최신 PyRoki와의 통합은 이 소스 업로드만으로 검증되지 않는다.

## 실행

```bash
# 현재 TOW3 IP를 인자로 전달한다.
./start_single_sim.sh <TOW3_IP>

# TOW3 없는 개발도 실제 Target Sim과 IK를 실행한다.
./start_single_sim.sh --mock-tow3
```

Sim endpoint: TOW3 Domain 0 / `igris_c_IG18` → Target Domain 201 / `igris_c_IG18_sim`.
별도 승인·준비가 필요한 실기 endpoint는 `relay-real.yaml`의 Domain 0 / `igris_c_IG17`이다.
launcher/GUI 종료 시 정리 동작과 미완료 항목은 연결된 문서를 먼저 확인한다.

## CPU 회귀

```bash
cd tow3_relay
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu \
  python3 -m pytest -q -p no:cacheprovider --ignore=tests/container
```

pytest/PyYAML/websockets와 일부 비교 테스트용 `igris_pyroki` import 환경이 필요하다.
임시 Unix socket을 사용하는 테스트가 있으며, Docker/실제 DDS/Sim/GPU 테스트는 위 명령에 포함되지 않는다.
현재 자세 HOLD/손목 Facing은 로컬 회귀 증거와 실제 추종 검증을 구분한다.

업로드 사본 검증(2026-09-12): **212 passed in 5.64s**, exit 0.
기존 호스트의 Python/PyRoki 의존성을 사용한 CPU/Unix socket 회귀다.
새 clone의 의존성 설치, 이미지 빌드, 저장소 PyRoki revision과의 실제 GPU/Sim 통합은 미검증이다.
