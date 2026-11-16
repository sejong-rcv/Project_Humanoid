# Bigbox30 ACT 모델 4개 — 2026-11-04

Pro6000의 `/DATA/ykkim/lerobot/experiments/bigbox30_act_14d17d_5cam_20261104`에서
완료된 네 run의 validation-best checkpoint를 고정 복사했다. 모두 25 epochs 완료,
원본 Bigbox 녹화 30 episodes / 5,916 frames / 15 Hz이며 학습 27개, 검증 3개다.

| 정책 ID | 입력 | 제어 축 | best epoch | validation L1 (first 15) |
| --- | --- | --- | ---: | ---: |
| `bigbox30_headcam_17d_best` | Headcam+양쪽 손목+촉각 | 허리+양팔 17D | 21 | 0.33643928 |
| `bigbox30_headcam_14d_best` | Headcam+양쪽 손목+촉각 | 양팔 14D | 23 | 0.22214615 |
| `bigbox30_realsense_17d_best` | RealSense+양쪽 손목+촉각 | 허리+양팔 17D | 24 | 0.30601483 |
| `bigbox30_realsense_14d_best` | RealSense+양쪽 손목+촉각 | 양팔 14D | 25 | 0.24007489 |

14D/17D의 validation 값은 출력 축이 달라 직접 우열 비교에 사용하지 않는다.
원본 recording은 `Box_Pickup_bigbox_261103_ep01-30_20261103_221517_630848`이며,
Hub 기준은 `kimyg119/Box_Palletizing_Scenario-A_Bucheon_Warehouse_Realsense`,
revision `294d1927aa407b572d8fa5d47c7806318c7faed8`의 episodes 50–79다.
학습 subset episode 0/frame 0은 원본 recording episode 0/frame 0, Hub episode 50/frame 0이다.

저장된 weights, processor, train-only numeric normalization을 변경하지 않았다.
ACT chunk 30, action steps 1, temporal ensemble 0.01을 사용한다.
RGB는 640×480, tactile heatmap은 320×80이다. 모델별 첫 자세는 첫 학습 프레임의
`action`이며, 실측 state와 action을 별도 보존하고 원본 parquet와 직접 대조한다.
14D는 SDK axes 15–28만 소유하며 첫 자세 이동 중에도 허리 명령/gain을 유지한다.

네 모델 모두 `/sensors/bundle6`에서 각 checkpoint의 5개 입력만 선택한다.
RealSense는 bundle camera slot 3, Headcam은 slot 2, 손목은 slots 0/1이다.
기존 recording과 같이 tactile_left는 tactile_1, tactile_right는 tactile_0이며
아래 8행/EMA 0.2를 유지한다. bundle은 누락/시간 역전/동기화 불일치를 거부한다.
기존 11개 정책은 원래 파일과 센서 설정을 유지한다. 공유 `configs_v12/control.yaml`과
모든 제어 제한/gain/첫 자세 경로는 변경하지 않았다.

## 실행

```bash
bash /home/rcv/worktrees/igris-act-bigbox30-20261104/examples/igris/pick_place_web/service.sh start
```

접속: <http://127.0.0.1:8128>. 서비스 시작은 idle이며 센서/로봇 명령을 시작하지 않는다.
기존 overlay 동작대로 등록된 15개 모델을 시작 시 GPU에 올린다. 로딩/선택만으로 로봇이 움직이지 않는다.
`serve.sh`는 기존 six-sensor 메시지 설치 경로를 사용하며 `FIVE_SENSOR_MSGS_PREFIX`로
지정할 수 있다. 현재 설치 경로는 `/home/rcv/worktrees/igris-six-sensor-sender/ros2_ws/install/five_sensor_msgs`다.

## 검증 및 복귀

원격/로컬 bundle의 모든 SHA256, 원본 첫 프레임 state/action, 모델별 축과 gain 보존,
GPU 실제 추론 및 reset 재현성, 실제 웹의 정책 선택을 검사한다.
상세 결과는 `/home/rcv/workspace/Project_Humanoid/.local/act_bigbox30_web_20261104/`의
`unit_verification.json`, `source_frame_verification.json`, `verification.json`,
`http_selection_verification.json`, `deployment_status_ready.json`에 기록한다.
준비/검증 스크립트는 이 worktree의 `outputs/bigbox30_web/`에 있다.

실기 및 live 센서 수신/폐루프 성공은 검증하지 않는다. 검증은 `dds_writes=0`,
`hardware_executed=false`로 완료해야 한다.

Rollback은 활성 rollout이 없음을 확인한 뒤 새 서비스를 중지하고,
`.local/act_bigbox30_web_20261104/previous_active_catalog.txt`의 내용을
`.local/act_pick_place_web_20261102/active_catalog.txt`로 복원한다.
이전 실행 경로는 `/home/rcv/worktrees/igris-act-bucheon45-20261103/examples/igris/pick_place_web/service.sh`다.
이전 소스, catalog, 모델, 원본 데이터는 보존한다.
