# Hugging Face 데이터셋 자동 처리

모든 명령은 `agent/`에서 실행한다. `run_dataset.sh`는 데이터셋 이름 또는 URL을
받고 `tools/run_hf_dataset.py`를 호출한다. 기존 관측·파지·이송·릴리즈 판정은
그대로 사용하며 입력 확보와 단계 실행을 자동화한다.

## 빠른 실행

```bash
# 사용할 Python 환경 선택
export ROBOT_AGENT_PYTHON=/absolute/path/to/python

# 설정과 입력을 먼저 확인: 모델 추론은 실행하지 않음
sh run_dataset.sh OWNER/DATASET --config /absolute/path/to/config.json --check-only

# 원본 영상·촉각 → 인식 → 추적 → 사이클 보고서·영상
sh run_dataset.sh OWNER/DATASET --config /absolute/path/to/config.json --allow-gpu

# 저장된 인식 결과 → CPU 사이클 재생
sh run_dataset.sh https://huggingface.co/datasets/OWNER/DATASET --mode replay
```

`--out /absolute/path/to/new-run`으로 출력 위치를 지정할 수 있다. 생략하면
프로젝트의 `artifacts/hf/` 아래에 실행별 새 폴더를 만든다. 기존 출력 디렉터리는
재사용하거나 덮어쓰지 않는다. 재실행할 때는 다른 출력 경로를 사용한다.

## 환경

모니터 패키지와 CPU 재생은 Python 3.13 이상에서 다음과 같이 설치한다.

```bash
python -m pip install -e ".[replay,hf]"
```

원본 인식에는 DART/SAM3 및 BootsTAP과 호환되는 별도 Python/CUDA 환경이 필요하다.
`run_dataset.sh`는 `ROBOT_AGENT_PYTHON`으로 그 환경의 인터프리터를 선택할 수 있어
현재 모니터 패키지를 모델 환경에 강제로 설치할 필요가 없다. 원본 파이프라인은
NumPy, OpenCV, Pillow, pandas, PyArrow, SciPy, matplotlib, PyTorch 및 모델 소스의
추가 의존성을 사용한다. 모델 소스와 가중치는 설정 파일로 제공한다.

영상 출력에는 시스템 `ffmpeg`, `ffprobe`와
`/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc`가 필요하다.
스크립트는 패키지 설치, 가중치 다운로드, 서비스 재시작을 자동으로 수행하지 않는다.
원본 GPU 단계는 호출에 `--allow-gpu`를 명시해야 실행한다.

## 다운로드와 재현성

`tools/hf_dataset.py`는 `OWNER/DATASET` 또는 기본 데이터셋 URL을 정규화한다.
`--revision`은 branch/tag/commit을 받으며 기본값은 `main`이다. 실제 실행은
`HfApi.dataset_info`에서 얻은 immutable commit SHA를 사용해
`snapshot_download(repo_type="dataset", revision=SHA)`를 호출한다.
파일 조회와 다운로드 사이에 `main`이 바뀌어도 같은 실행은 선택된 SHA를 사용한다.

```bash
sh run_dataset.sh OWNER/DATASET --revision COMMIT_SHA --mode replay --out artifacts/my-run
```

인증이 필요한 저장소는 기존 Hugging Face 인증 또는 `HF_TOKEN`을 사용한다.
토큰을 인자로 전달하거나 README·설정 파일에 저장하지 않는다. 데이터셋에 포함된
Python·shell 코드는 실행하지 않는다. 데이터셋 다운로드만 자동 수행하며 모델은
별도로 준비한다. `--check-only`도 원격 데이터셋 입력을 받으면 검사를 위해
다운로드할 수 있다.

다운로드 구현 근거: [Hugging Face 공식 다운로드 문서](https://huggingface.co/docs/huggingface_hub/en/guides/download).

## 입력 모드

`--mode auto`가 기본이다. 아래 네 파일이 모두 있는 입력은 `replay`로,
그 외에는 지원하는 원본 UMI 형식인지 검사한다. 임의의 이미지 모음이나 촉각이
없는 카메라 전용 데이터셋을 이 물류 파이프라인에 자동 변환하지 않는다.

### 저장된 인식 결과: replay

데이터셋 루트에 다음 파일이 필요하다.

```text
logistics_cycle_v5/report.json
tactile_visual_fusion_v3/report.json
tactile_visual_fusion_v3/preview.mp4
zone_tactile_v2/report.json
```

세 보고서는 동일 데이터셋·revision의 frame ID와 이미지 수신 시각을 공유해야 한다.
이는 JSON 네 개를 임의로 채우는 형식이 아니라 현재 관측 코드가 생성한 계약이다.
필드 의미는 [CYCLE_REPLAY.md](../experiments/rolltainer_view/CYCLE_REPLAY.md)와
[스킬 카탈로그](SKILL_CATALOG.md)를 참고한다.

### 원본 UMI 영상·촉각: raw

현재 지원 범위는 다음과 같다.

- 단일 episode 0, 30 FPS, 640×480 헤드 RGB 영상.
- `data/chunk-000/file-000.parquet`의 연속 `frame_index`.
- 좌우 각 384채널 tactile raw, 좌우 tactile 수신 시각, 센서 bundle 시각,
  head camera 수신 시각과 좌우 end-effector pose.
- `meta/info.json`, 헤드 영상 및 좌우 tactile heatmap 영상.
- 무접촉이라고 정한 초기 calibration 구간과 팔레트·롤테이너 기준 프레임.

현재 heatmap 입력 규격은 320×120, 30 FPS다. 세 영상의 프레임 수는 parquet
행 수와 같아야 한다. 지원하는 기본 parquet/영상 경로 이외의 경로 설정은
아직 처리하지 않으며 입력 검사에서 거부한다.

실행은 tactile 분석 → DART 박스·손 인식 → 영상/촉각 융합 → 몸/팔 마스크 →
BootsTAP 구역 추적 → 원시 사이클 → 운영 단계·영상 순서다. 각 단계는 새 실행
작업공간에 복사한 코드와 해당 실행의 데이터 경로를 사용한다. 기존 실험 폴더의
보고서나 마스크 캐시는 덮어쓰지 않는다.

## 원본 처리 설정

`configs/hf_umi_tactile.json`을 복사해 해당 데이터에 맞게 수정한다.
이 예제의 기준 프레임과 픽셀은 기존 샘플 기록에만 해당한다.

```json
{
  "schema_version": 1,
  "dataset_id": "kimyg119/UMI_test_v1_20260910_173715",
  "dataset_revision_sha": "a93878fbd7f3f4ca2c7028da88be51a10b49ffba",
  "source": {
    "fps": 30, "width": 640, "height": 480, "episode_index": 0,
    "parquet": "data/chunk-000/file-000.parquet",
    "head_video": "videos/observation.images.head_cam/chunk-000/file-000.mp4"
  },
  "tactile": {"calibration_end": 120},
  "references": [
    {"zone": "PALLET", "frame": 210, "box_pixel": [360, 210]},
    {"zone": "ROLLTAINER", "frame": 510, "box_pixel": [315, 245]}
  ],
  "assets": {
    "dart_dir": "/absolute/path/to/DART",
    "sam3_checkpoint": "/absolute/path/to/sam3.pt",
    "tapnet_dir": "/absolute/path/to/tapnet",
    "bootstap_checkpoint": "/absolute/path/to/causal_bootstapir_checkpoint.pt"
  }
}
```

`calibration_end`는 초기 구간 끝의 exclusive frame index다. 이 구간이 무접촉인지
사용자가 정해야 하며 스크립트가 무접촉을 인증하지 않는다. `box_pixel`은 기준
프레임의 해당 박스 내부 픽셀이다. 모델이 그 위치에서 박스를 찾지 못하면 실패를
기록한다. 원본 프레임 번호는 stride 3 처리 격자에 맞아야 한다.

원격 데이터는 설정의 ID·revision과 실제 내려받은 SHA가 일치해야 한다. 다른
데이터셋에 기존 프레임 210/510 또는 calibration 120을 자동으로 적용하지 않는다.
파일 구조가 같아도 다른 센서/카메라에서 5점 차이·20% 감소·픽셀 속도 임계값의
판정 성능까지 검증된 것은 아니다.

## 기존 로컬 데이터로 실행

```bash
sh run_dataset.sh OWNER/DATASET --local-dataset /path/to/frozen-input \
  --mode replay --out artifacts/local-replay
```

`--local-dataset`은 다운로드 없이 해당 경로를 읽는다. 로컬 경로를 입력했다고
원격 SHA가 검증됐다고 간주하지 않는다. 다운로드 메타데이터는
`remote_provenance=false`, `resolved_sha=null`을 남긴다. 원본 로컬 데이터는
명시적인 config가 필요하다.

## 출력과 실패 확인

최상위 `run.json`에서 선택 모드, snapshot 정보, 실행 설정, 단계별 명령·상태·
종료 코드와 생성물 경로를 확인한다. 단계 로그와 결과는 실행 폴더 아래 보존한다.
최종 영상과 보고서는 이 manifest의 실제 경로를 사용한다.

오류가 나면 뒤 단계는 성공으로 기록하지 않고 중단한다. 입력 파일/필드 누락,
ID·revision 불일치, 모델 경로 누락, 영상 규격 불일치, 기존 출력 폴더 존재,
인식 단계 실패를 해당 단계와 연결해 확인한다. 실패한 폴더를 보존하고 설정을
수정한 후 새 `--out`으로 실행한다.

CPU 복원과 raw GPU 인식은 검증 범위가 다르다. `--check-only` 통과는 모델이
실제로 인식했다는 증거가 아니며, 새 기록의 기준 프레임 적합성을 보장하지 않는다.

## 검증 기록 — 2026-09-12

- 전체 CPU 테스트 **173개**, 추가 subtest **5개** 통과. 셸 구문과 문서 링크도 확인했다.
- 실제 Hugging Face 샘플 `kimyg119/UMI_test_v1_20260910_173715`의 고정 SHA
  `a93878fbd7f3f4ca2c7028da88be51a10b49ffba`에서 **12개 파일**을 다운로드했다.
  이전에 보관한 부분 집합과 겹치는 6개 파일은 모두 SHA-256이 일치했다.
  나머지 6개는 기존 부분 집합에 없던 파일이다.
- 새 snapshot의 raw 검사: **2,909행**, episode 0, 연속 frame index,
  좌우 384채널과 세 영상의 실제 규격·프레임 수를 확인했다. `CHECKED` 상태이고
  실행 계획의 7단계는 모두 `NOT_RUN`으로 기록했다.
- 별도 실행한 CPU 촉각 전처리: **2,909행 모두 기존 관측 결과와 일치**했다.
- 실제 셸 CPU 재생: **970/970개 결과 필드 일치**, 전체·짧은 영상 모두 기존
  SHA-256과 일치했다. **50프레임/5초 무이벤트 입력**도 성공했고 완료 사이클은
  0이며 존재하지 않는 클립은 생성하지 않았다.

GPU의 DART/SAM3와 BootsTAP을 포함한 원본 전체 처리는 이번에 실행하지 않았다.
모델 환경·자산은 기존 것을 사용하는 경로이며, 코드 연결과 입력 검증을 완성한
상태다. 다른 데이터셋에서의 인식 성능은 별도 검증 대상이다.

로컬 검증 자료는 `artifacts/hf_pipeline_validation/2026-09-12/`에 보관한다.
README와 데이터는 다운로드했지만 그 안의 코드는 실행하지 않았다.
