# TOW3 녹화 및 오프라인 재생

오른쪽 B 버튼으로 녹화를 시작하고 다시 눌러 저장한다. 움직임은 **CycloneDDS
`igris_c_IG18/rt/masterarmstate` (`MasterArmState`)** 에서 직접 취득한다.
WebSocket은 `controllerProc.sides[1].sw2` 버튼 상태만 관찰한다.
로봇 LowState 측정값이나 LowCmd 명령 기록이 아니라 TOW3 외골격 상태 기록이다.
이 프로그램은 로봇 명령을 보내지 않는다. 기존 장치/relay의 B 버튼 동작은 그대로이므로
함께 실행할 때 해당 프로그램의 버튼 설정도 확인한다.

## 준비 (Linux)

Python 3.10 이상, gcc/g++, 제조사 IGRIS C SDK의 `cyclonedds/` 헤더 및 정적 라이브리가 필요하다.
SDK와 모델/메시, 녹화 데이터, 실행 바이너리는 이 폴더에 배포하지 않는다.

```bash
cd Exo-Skeleton/tow3_recording
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tools/build_tow3_masterarm_feed.py --sdk /absolute/path/to/igris_c_sdk_public
```

SDK 번들의 `igris_c_sdk_lib`, `ddscxx`, `ddsc`를 함께 링크한다.
서로 다른 버전의 시스템 DDS 라이브러리를 섞지 않는다.
`tools/glibc_compat_scanf.c`는 구형 glibc에서 SDK의 scanf 심벌을 연결하기 위한 shim이다.

`igris_core/config/tow3_cyclonedds.xml`의 인터페이스 이름은 검증 PC의
`enx00051bc1636f` 예시이므로 `ip link`로 확인하여 자신의 유선 인터페이스로 변경한다.
Peer 주소 `192.168.99.30`, `192.168.99.24`도 장치 설정에 맞춘다.
기본 domain은 0, namespace는 `igris_c_IG18`, 버튼 URL은 `ws://192.168.99.30:8765`다.

## 켜기 / 녹화 / 끄기

위 폴더에서 가상환경을 활성화한 뒤:

```bash
python tools/record_tow3.py
```

1. TOW3를 연결한다. `artifacts/tow3_recordings/status.json`의 `ready: true`를 확인한다.
2. **오른쪽 B를 약 1초 누르고 뗀다** → `RECORDING DDS`와 저장 경로 출력.
3. 다시 B를 누르고 뗀다 → `SAVED DDS`와 샘플 수/Hz 출력.
4. 반복하면 시퀀스마다 새 폴더가 만들어진다.
5. 실행 터미널에서 **Ctrl+C** → 녹화 중 구간을 마무리하고 수신 프로세스도 종료.

짧은 B 입력은 WebSocket 버튼 상태 갱신 사이에 놓칠 수 있다.
버튼 연결이 끊기면 현재 시퀀스를 저장하고 재연결을 기다린다.
동일 출력 폴더의 중복 실행은 lock으로 차단한다.

옵션 예시:

```bash
python tools/record_tow3.py --url ws://192.168.99.30:8765 \
  --domain 0 --namespace igris_c_IG18 \
  --xml igris_core/config/tow3_cyclonedds.xml --output ./artifacts/tow3_recordings
```

## 저장 데이터

`artifacts/tow3_recordings/episode_dds_<날짜>_<시각>_<ID>/` 아래:

- `raw.jsonl`: 전체 MasterArmState, 소스 header, native 수신 monotonic timestamp 및 health.
- `joints.csv`: 샘플별 관절 데이터.
- `summary.json`: 길이, 샘플 수/Hz, 수신 간격, sequence 누락, 큐 drop, 쓰기 오류.

Native DDS 콜백에서 수신 시각을 기록하고 별도 큐/스레드로 파일에 쓴다.
Python 처리 시각과 native 수신 시각은 별도 필드다. 수신 시각은 장치 취득 시각과
동일하지 않으며, sequence 누락 0만으로 센서 내부 손실까지 증명하지 않는다.

## 영상 만들기 (오프라인)

MuJoCo XML 및 참조 메시를 별도 준비한다. 모델에는
`l_`/`r_` 접두사의 `shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`,
`elbow_pitch`, `wrist_yaw`, `wrist_roll`, `wrist_pitch` 관절이 필요하다.
`ffmpeg`와 OSMesa가 필요하다(Ubuntu: `sudo apt install ffmpeg libosmesa6`).

```bash
pip install -r requirements-replay.txt
python tools/replay_tow3_offline.py artifacts/tow3_recordings/episode_dds_... \
  --model /absolute/path/to/igris_c_rcv_hand_mit_fixed.xml --fps 30
```

`replay_offline.mp4`(정면·사선), `replay_preview.jpg`, `replay_manifest.json` 생성.
`--preview`는 이미지 미리보기만 생성한다.
SDK 인덱스 15:29의 양팔 q를 native 수신 시간에 맞춰 zero-order hold로 표시한다.
다리·허리·목은 고정된 시각적 배경이며 물리 simulation이나 실로봇 재생이 아니다.
기존 WebSocket 형식 기록도 읽을 수 있지만 신규 녹화는 DDS만 사용한다.

## 검증

빌드 후, 장치 접속 없이 실행:

```bash
PYTHONPATH=igris_core python -m unittest discover -s igris_core/tests -v
```

native 테스트는 `--self-test` 직렬화 경로만 실행하며 DDS participant를 만들지 않는다.
기존 실측 두 번째 시퀀스(2026-09-13)는 3,525샘플 / 35.2399초 / 약 100Hz,
최대 수신 간격 13.742ms, sequence 누락 및 기록 drop 0이었다.
이는 해당 로컬 기록의 증거이며 다른 네트워크 환경의 수신율을 보장하지 않는다.
