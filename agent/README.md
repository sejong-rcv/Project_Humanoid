# Robot Agent

영상·촉각 관측에서 물류 작업 단계를 판정하고 보고서와 확인 영상을 생성합니다.
명령은 `Project_Humanoid/agent`에서 실행합니다.

## Hugging Face 데이터 처리

```bash
sh run_dataset.sh OWNER/DATASET --config config.json --check-only
sh run_dataset.sh OWNER/DATASET --config config.json --allow-gpu
```

데이터셋 URL도 받을 수 있습니다. revision을 고정해 내려받고 입력을 검증한 뒤,
원본 인식부터 사이클 영상까지 단계별로 실행합니다. 원본 처리에는 호환 UMI
영상·촉각 형식, 기준 프레임 설정, DART/SAM3·BootsTAP 환경이 필요합니다.
`--check-only`는 입력과 실행 조건을 점검하며 GPU 추론을 시작하지 않습니다.

이미 인식 보고서가 들어 있는 데이터셋은 CPU 재생으로 처리합니다.

```bash
sh run_dataset.sh OWNER/DATASET --mode replay
```

Python 환경은 `ROBOT_AGENT_PYTHON=/path/to/python`으로 선택합니다.
각 실행은 새 출력 폴더를 사용하며 `run.json`에서 단계별 상태와 결과 경로를
확인합니다. 모델 가중치·데이터·생성 영상은 Git에 포함하지 않습니다.

**[설치, 설정 예시, 입력 형식, 출력과 오류 처리 → docs/HF_DATASET_PIPELINE.md](docs/HF_DATASET_PIPELINE.md)**

## 개발 및 문서

모니터와 CPU 테스트 환경은 Python 3.13 이상을 사용합니다.
원본 인식은 별도의 호환 모델 환경을 사용합니다.

```bash
python -m pip install -e ".[test,replay,hf]"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

- [기능별 스킬·재사용 범위](docs/SKILL_CATALOG.md)
- [모니터·adapter 사용법](docs/MONITOR_USAGE.md)
- [프로젝트 구조와 데이터 계약](docs/PROJECT_GUIDE.md)
- [기존 로컬 기록 재생](experiments/rolltainer_view/CYCLE_REPLAY.md)

작업 단계는 관측에 기반한 판정입니다. 로봇 실행 명령이나 물리적 작업 성공의
확인을 의미하지 않습니다.
