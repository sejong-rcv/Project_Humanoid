# RoboJev 평가 웹

```text
robojev/
├── setup.sh / requirements.lock   # 독립 vLLM 환경·모델 설치
├── service.sh / serve.sh          # 모델 API
├── web_service.sh / web_serve.py  # 평가 웹
├── web_app.py / web/              # 영상·이미지 입력·결과 표시
├── evaluate.py / timeline.py      # 완료 판정·시계열 평가
├── prepare_web_media.py           # 기존 평가 영상 준비
└── test_*.py
```

```bash
# cwd: igris/igris-lerobot; 먼저 ../README.md의 LeRobot 환경 설치
bash robojev/setup.sh
bash robojev/service.sh start

# http://localhost:7860; 과거 평가가 없어도 새 영상·이미지 입력 가능
ROBOJEV_WEB_TAILSCALE=0 bash robojev/web_service.sh start
bash robojev/web_service.sh status
bash robojev/web_service.sh logs
bash robojev/web_service.sh stop
bash robojev/service.sh stop

# 선택: 기존 평가 표시 (manifest/results/summary.json과 results.csv가 있는 경로)
ROBOJEV_EVALUATION_DIR=/path/to/completed_evaluation \
  ROBOJEV_WEB_TAILSCALE=0 bash robojev/web_service.sh start

# 별도 runtime을 쓸 때: 위 설치·서비스 명령 전에 설정
export ROBOJEV_RUNTIME_DIR=/path/to/robojev_runtime

# GPU·로봇·모델 API 호출 없는 검사
"${ROBOJEV_RUNTIME_DIR:-$PWD/../../.local/robojev}/venv/bin/python" \
  -m pytest -q robojev
```
