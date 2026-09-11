# 목적지 포함 물류 subtask 초안

현재 채택 결과: `logistics_labels_v2/`. `logistics_labels_v1/`은 배경 보정의
6-inlier 제한으로 이송 시작을 놓친 최초 실행이며 비교 기록으로 보존한다.

기존 `zone_dense_reference_v1`은 수정하지 않는다. 각 reference 전체 70점,
3개 reference, 구역 geometry 최소 3점/10%, reference 확정 최소 10점 설정을 유지한다.
v2의 `baseline_snapshot/`은 입력 보고서, 272개 손/박스 마스크, 주요 소스,
reference 이미지와 기존 미리보기의 복사본이다. SHA-256은 `baseline_manifest.json`에 있다.
대용량 모델과 원본 영상은 복사하지 않고 해시를 기록한다. 전체 모델 설치의 독립 배포본은 아니다.

## 재실행

워크스페이스 루트에서 실행한다. 출력 디렉터리는 **새 이름**이어야 한다.

```bash
experiments/rolltainer_view/dart_venv/bin/python experiments/rolltainer_view/logistics_labels.py --out experiments/rolltainer_view/logistics_labels_next
```

고정 캐시를 재사용하는 CPU 오프라인 실험이며 신규 영상의 DART/BootsTAP 실행기는 아니다.
현재 대상은 episode 0의 frame 955–1768, 30fps 원본을 3프레임마다 분석한 272개 관측이다.
원본 기준 31.83–58.93초를 관측하고, 표기 구간은 마지막 샘플의 0.1초 bin까지 59.03초다.
그 이전은 `unobserved_spans`로 남긴다. 다음 episode의 frame 1771 이후를 섞지 않는다.

## 초안 규칙

- `접근`: 출발 구역을 보고 있고 기억 중인 파지 대상이 없는 상태의 후보. 빈손 복귀도 이 후보에
  포함될 수 있다. 목적지로 물건을 이송하는 라벨과 혼동하지 않는다.
- `파지`: 양손 사이 박스의 기존 파지 후보가 fresh하게 확인됨. 물리적 접촉 증명은 아니다.
- `롤테이너로 이송`: 첫 파지 시점 대비 박스 마스크 중심이 배경 보정 후 20px 이상 이동한
  관측이 3회 연속 발생하면 시작한다. 목적지는 작업 설정에서 가져오며 현재 구역이 UNKNOWN이어도
  바뀌지 않는다. 2D similarity 보정은 공유 inlier 최소 4개, 비율 50%, hull 1800px²,
  양축 span 45px, RANSAC 4px를 요구한다. 이는 구역 판별기의 3점/10% 기준과 **별도**다.
- `내려놓기`: 이송 시작 후 목적지 구역이 5개 연속 샘플에서 확인되고 박스를 유지할 때의
  **구역 기반 후보**. 하강 시작, 선반 접촉, 하중 지지를 검출한 경계가 아니다.
- `릴리즈`: 기존 observer의 양손 분리 pending 또는 visual release event. 단순 target 소실은
  UNKNOWN으로 남긴다. 목적지 구역에서의 분리도 task success가 아니다.

모든 경계는 휴리스틱이며 검수 필요다. 모션은 2D 마스크/배경 노이즈와 시차 영향을 받는다.
`--destination PALLET`은 역방향 작업의 라벨 의미를 지원하지만 현재 영상의 작업 방향은
PALLET → ROLLTAINER이므로 현재 데이터에 역방향 설정을 적용한 결과는 유효한 라벨이 아니다.

## 결과와 검수 경계

- `draft_labels.json`: 샘플별 근거, 이벤트, 구간, 미관측 영역, 규칙과 한계.
- `draft_segments.csv`: 구간 초안. `[start_frame,end_frame_exclusive)`이며
  분석 샘플 사이 zero-order bin이지 모든 30Hz 프레임을 독립 판정한 결과가 아니다.
- `labels_preview.mp4`: 원본 시간, 목적지 포함 라벨, 현재 구역, 손/박스 마스크 표시.
- 모든 결과는 `UNREVIEWED`, `training_eligible=false`, `authority=NONE`, `task_done=false`.
- 기존 UMI approach-completion UI, 인간 라벨, `user_events.jsonl`, 학습 데이터는 변경하지 않는다.
  이 단계에는 새 검수 UI나 인간 확정/승격 기능을 추가하지 않았다.

관측 예: 파지 37.53초, 롤테이너로 이송 42.93초, 내려놓기 후보 50.53초,
분리 pending 55.53초, visual release event 55.73초. 이것은 동일한 기검토 영상에서의
실행 결과이며 정확도 평가나 held-out 검증이 아니다.
