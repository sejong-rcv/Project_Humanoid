# 8128 추론 기록과 worktree 운영

`추론 시작 · 재개` 후 성공한 추론 프레임을 자동으로 LeRobot v3 데이터셋에 기록한다. 모델이 사용하는 RGB/촉각 이미지, 정책 순서 state, 관측 시점의 실제 전송 action, 모델의 원시 예측을 함께 저장한다. 기존 recorder와 같이 live state 뒤에는 어깨 추정 토크 4개가 추가된다. 모델 입력 자체는 변경하지 않는다. 원시 tactile 압력이 아닌 모델 입력 heatmap을 기록한다.

warmup, 첫 자세 이동, 일시정지 구간은 기록하지 않는다. 일시정지/재개와 호환 모델 전환은 같은 episode를 이어 쓰며 실제 시간은 `complementary_info.monotonic_s`에 보존한다. LeRobot의 일반 frame timestamp는 해당 모델의 명목 FPS다.

프레임의 task annotation은 원래 task + 모델 ID/이름 + 전체 웨이트 SHA256이다. 언어 모델에 입력하는 task 문장은 변경하지 않는다. `complementary_info.policy_index`는 `rollout_provenance.json`의 `policies` 배열을 가리킨다. 배열에는 체크포인트 경로도 있다. 모델을 전환하면 해당 프레임부터 annotation이 바뀐다.

`종료 및 업로드`는 제어 송신을 끝내고 녹화 큐와 영상을 마감한 다음, 미업로드 기록을 순서대로 private Hub 데이터셋에 올린다. `제어 종료`만 누르면 로컬 저장으로 끝난다. 빈 기록/encoder 오류는 업로드하지 않으며 정상 마감된 조기 중단 기록은 실행 오류 로그와 함께 업로드할 수 있다. 업로드 실패 시 로컬 기록은 남고 같은 버튼으로 같은 repo ID에 재시도한다. 웹 재시작 후에도 index에서 기록을 복원하며 자동으로 게시하지 않는다.

- Hub: `kimyg119/igris-inference-<UTC timestamp>-<unique ID>`; 하나의 제어 실행당 하나의 데이터셋.
- 로컬: 기존 runtime의 `runs/<web session>/<run>/dataset`.
- 업로드 상태: runtime의 `recording-index/*.json`. index 하나는 웹 프로세스 하나만 사용한다. 테스트 웹은 별도 index를 사용한다.
- 업로드 내용: videos/data/meta, `rollout_provenance.json`, `rollout/`의 설정·결과·명령 로그. 토큰은 설정에 저장하지 않는다.

## Worktree로 수정하고 배포하기

운영 checkout: `/home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot`.
이번 branch: `feat/act-web-record-upload`, 배포 worktree: `/home/rcv/worktrees/igris-act-record-upload`.

이후 데이터 수집/추론 코드는 새 branch/worktree에서 수정한다. 현재 실행 중인 worktree도 직접 수정하지 않는다. 데이터·모델·ROS2 환경은 기존 경로를 사용하되 source import와 프로세스 cwd는 선택한 worktree로 고정한다. 기존 미커밋 운영 코드는 별도 snapshot commit으로 보존했다.

```bash
# 4090, 기존 웹의 phase가 idle/finished/error인지 먼저 확인
bash /home/rcv/workspace/Project_Humanoid/.local/act_pick_place_web_20261102/overlay/service.sh stop
bash /home/rcv/worktrees/igris-act-record-upload/examples/igris/pick_place_web/service.sh start

# 기존 버전으로 복귀 (활성 추론이 없는 상태에서)
bash /home/rcv/worktrees/igris-act-record-upload/examples/igris/pick_place_web/service.sh stop
bash /home/rcv/workspace/Project_Humanoid/.local/act_pick_place_web_20261102/overlay/service.sh start
```

`serve.sh`는 기존 `active_catalog.txt`를 읽어 새로 등록된 모델도 유지한다. `IGRIS_RUNTIME_ROOT`, `IGRIS_RUNTIME_LEROBOT`, `IGRIS_ROLLOUT_HUB_OWNER`로 환경을 명시할 수 있다. 시작 시 모델만 preload하며 로봇을 움직이거나 센서를 연결하지 않는다.

기존 YAML의 상대 모델·샘플·제어·센서 경로는 `--asset-root`로 지정한 운영 LeRobot 경로에 대해 해석한다. Python 소스와 모델 서버의 실행 파일은 새 worktree를 사용한다.
