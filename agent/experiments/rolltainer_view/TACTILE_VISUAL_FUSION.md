# 택타일 상대 감소 + 영상 분리 통합 관측기

범위는 저장된 새 녹화의 파지/릴리즈 관측이다. 구역, 이송/내려놓기 경계, VLA stop,
물리적 지지/낙하 판정, 기존 인간 라벨/검수 UI에는 연결하지 않는다.

## 입력

- `kimyg119/UMI_test_v1_20260910_173715`, revision `a93878fbd7f3f4ca2c7028da88be51a10b49ffba`.
- `dart_tactile_recording_v1`: 헤드 영상 전체 2,909프레임 중 3프레임마다 DART 검출한 970개 관측.
  gloved hand/cardboard box, 기존 SAM3 체크포인트, resolution 1008, confidence .3.
- `tactile_probe_v2/report.json`: 기존 고정 초기 기준 보정/3샘플 median/채널 기여 제한 결과.
  첫 120행은 calibration이며 이후만 사용. 모델/기존 라벨/하드웨어 변경 없음.

## 융합 규칙

1. 영상 수신 시각 이전의 가장 최근 좌우 택타일 관측을 각각 선택. 100ms 이상 오래되거나
   UNKNOWN/CALIBRATION/비정상 값이면 융합에 사용하지 않는다. 미래 nearest-neighbor를 사용하지 않는다.
2. 같은 박스와 손 쌍의 fresh 마스크, 양손 사이 facing band, 양손 간격 <=10px,
   양손 택타일 ON이 영상 관측 3회 연속이면 `FUSED_GRASP_CANDIDATE`.
3. 파지 중 기준 신호는 해당 시점들의 최근 5관측 중앙값의 누적 최대값. 영상에서 가까운 양손과
   택타일 ON이 확인될 때만 갱신한다. 한 프레임 최대값이나 미래의 최대값으로 기준을 잡지 않는다.
4. 양손 각각 현재 신호/파지 기준 <=.4가 200ms 지속하면 상대 감소 후보.
5. 같은 박스와 같은 손 쌍이 fresh하게 보이고, 양손 마스크-박스 마스크 최소 거리가 각각
   `max(6px, 박스 너비의 5%)` 이상인 상태가 200ms 지속해야 영상 분리 후보.
6. 두 조건이 동시에 유지될 때만 `FUSED_RELEASE_CANDIDATE`. 한 조건만 충족하면 대기 상태.
   한쪽 신호만 감소하면 부분 해제 후보. 1초 넘게 대상/손 쌍의 영상 증거를 잃으면 미확정 소실로 종료한다.

수신 시각 기준 정렬은 물리적 acquisition time의 보정이나 실시간 end-to-end 실행 검증이 아니다.
판정/확인 시각과 감소/분리 시작 후보 시각은 각각 저장한다. 영상 시간은 frame/30이다.

## 손 추적 보완

v1은 박스와 손 모두 DART의 bbox ByteTrack을 사용했다. 박스 ID는 유지되지만 손 ID가
자주 분절돼 동일 파지가 여러 이벤트로 나뉘었다. v2는 손만 마스크 IoU association으로 변경했다.
v3는 마스크가 겹치지 않는 짧은 이동에 한해 아래 제한을 추가했다. 박스는 계속 ByteTrack이다.

- 손 마스크 IoU >= .15를 우선 일대일 매칭한다.
- 겹침이 작을 때만 중심 이동 <=80px이면서 <=두 bbox 대각선 최대값의 .8배인지 확인한다.
- 다른 매칭 대안과의 거리 차이가 적어도 30px일 때만 이동 기반 연결을 허용한다.
- 마스크는 최대 2개의 10Hz 관측까지만 기억하며 stale 마스크로 분리를 확정하지 않는다.
- 손 ID는 음수의 시각적 track ID이며 해부학적 좌/우 센서 ID와 동일한 의미가 아니다.
  양손 감소 조건은 대칭적이므로 센서-시각 손의 개별 대응을 가정하지 않는다.

이 규칙은 물리적 동일성을 증명하지 않는다. 교차/가림/마스크 오류에서는 여전히 분절이나 오연결이 가능하다.
전역에서 ‘가까운 다른 박스’로 바꿔 릴리즈를 확정하는 복구는 하지 않는다.

## v3 실행 관측과 남은 한계

- 970개 영상 관측에서 파지 후보 이벤트 10개, 릴리즈 후보 이벤트 5개.
- 릴리즈 후보는 원본 영상 시간 34.3, 49.3, 64.9, 79.4, 93.6초.
  각 이벤트 정지화면에서 해당 박스가 남아 있고 양손과 시각적 간격이 있는 것을 대조했다.
  지지/안정성이나 정확한 접촉 해제 시점까지 검증한 것은 아니다.
- 첫 이송의 릴리즈는 손 ID 단절로 놓쳤다. 동일 박스를 다시 확인하는 파지 이벤트도 남아 있으므로
  파지 후보 10개를 물리적 파지 10회로 해석하면 안 된다.
- 손 연속성 소실 종료는 v1 12회, v2 7회, v3 5회로 감소했지만 해결되지는 않았다.
- 감소 비율 .3/.4/.5에서 릴리즈 후보는 각각 4/5/5개. .3에서는 34.3초 이벤트가 확인되지 않았다.
  이는 같은 데이터의 휴리스틱 민감도 검사이며 성능 보장이나 독립 평가가 아니다.
- 적용 결론: 융합 관측기까지 실험용으로 구현/재생 검증했으며, 기존 subtask 라벨로 자동 승격하지 않는다.

## 실행

```bash
experiments/rolltainer_view/dart_venv/bin/python experiments/rolltainer_view/dart_tactile_recording.py --out experiments/rolltainer_view/dart_tactile_recording_v1
experiments/rolltainer_view/dart_venv/bin/python experiments/rolltainer_view/tactile_visual_replay.py --out experiments/rolltainer_view/tactile_visual_fusion_next
```

첫 명령은 이미 완료한 GPU 마스크 캐시 생성이며 현재 캐시가 있으면 재실행할 필요 없다.
두 번째는 캐시를 재사용하는 CPU replay다. 출력 디렉터리는 새 경로여야 한다.
v1/v2는 비교 실행으로 보존하며 최종 검토는 v3를 사용한다.

- `report.json`: 모든 융합 관측, DART 후보, 택타일 소스 인덱스/age, 이벤트와 .3/.4/.5 감소 비율 민감도.
- `events.csv`: 검수 전 이벤트 목록.
- `preview.mp4`: 손/기억 중인 박스 마스크, 신호 비율, 간격, 판정이 함께 보이는 영상.
- `provenance.json`: 실행 입력 보고서와 융합 코드 해시. 원본 영상/모델 해시는 DART cache report에 있다.

`current_zone=UNKNOWN`, `task_done=false`, `authority=NONE`, `training_eligible=false`, `UNREVIEWED`를 유지한다.
`destination_zone=ROLLTAINER`는 기존 작업 설정 메타데이터일 뿐 각 사이클의 실제 목적지 검증이 아니다.
기존 `logistics_labels.py`에 새 이벤트를 넣어 전체 subtask를 다시 생성하는 연결은 이 범위에 포함하지 않았다.
