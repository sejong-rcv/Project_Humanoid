# Pick/Place 감독기

```text
skill_orchestration/
├── contracts.py / evidence.py      # 관측·파지·해제 근거
├── supervisor.py / realtime.py     # 상태 전환·명령 주기
├── runtime.py / motion.py          # 스킬 실행·관절 이동·제한
├── act.py / progress.py            # 정책·완료 판정
├── analyze_data.py / fit_*.py      # 원본 분석·진입 자세·완료 모델
├── evaluate.py / replay_supervision.py
├── prepare_web_bundle.py          # 체크포인트·첫 프레임 bundle
└── test_*.py
```

```bash
# cwd: igris/igris-lerobot; 입력은 보존하고 새 출력 디렉터리 지정
bash run.sh -m skill_orchestration.analyze_data \
  --source /path/to/original_data --split /path/to/split_data --output /path/to/new_analysis
bash run.sh -m skill_orchestration.fit_anchors \
  --data /path/to/new_analysis --source /path/to/original_data \
  --source-verification /path/to/split_data/source_verification.json
bash run.sh -m skill_orchestration.fit_progress \
  --data /path/to/new_analysis --output /path/to/new_progress
bash run.sh -m skill_orchestration.replay_supervision \
  --data /path/to/new_analysis --progress /path/to/new_progress/selected.json \
  --limits /path/to/joint_limits.json --output /path/to/new_replay
bash run.sh -m skill_orchestration.prepare_web_bundle \
  --experiment /path/to/training_experiment --output /path/to/new_bundle
bash run.sh -m pytest -q ../skill_orchestration
```

감독기 계약과 오프라인 평가의 범위는 [SUPERVISION.md](SUPERVISION.md)를 따른다.
