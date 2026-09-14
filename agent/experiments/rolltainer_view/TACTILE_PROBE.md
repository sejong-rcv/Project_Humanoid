# 노이즈가 있는 택타일 접촉/해제 관측 실험

최종 검수용 결과는 `tactile_probe_v2/`이다. v1과 판정은 같으며 v2는 좌우별 실제 임계값을
그래프에 표시하고, 영상에서 하나의 OFF 임계값을 공통값처럼 표시하던 설명을 수정했다.
기존 영상 기반 logistics 라벨, 인간 검수 라벨, 모델/하드웨어 설정은 변경하지 않았다.

## 입력과 범위

- `kimyg119/UMI_test_v1_20260910_173715`
- 고정 revision: `a93878fbd7f3f4ca2c7028da88be51a10b49ffba`
- episode 0, 2,909개 행, 양손 각 384채널, 저장 범위 0–1.
- 원본 수치/헤드 영상/좌우 heatmap만 `umi_tactile_dataset/`에 다운로드했다.
- 새 영상에는 DART 박스 식별이나 BootsTAP 구역 판별을 아직 실행하지 않았다.

## 필터 및 판정

초기 0–4초를 무접촉 기준 후보로 사용한다. 0, 2, 4초 RGB 샘플에서 손이 박스에서 떨어져 있는
것을 assistant가 확인했지만, 센서의 무접촉 ground truth나 모든 초기 프레임의 검수는 아니다.
초기 120행은 평가에서 제외하고 기준값은 이후 고정한다.

1. 채널별 초기 중앙값 차감. 초기 MAD가 크거나 절반 이상 포화된 채널 제외: 좌 11개, 우 3개.
2. 과거/현재 3개 관측의 인과적 채널별 median으로 단발성 튐 억제.
3. 기준 대비 변화가 `max(0.1, 6*MAD)`보다 큰 활성 채널 비율과,
   채널당 기여를 0.25로 제한한 평균 변화량을 함께 사용.
4. ON: 활성 비율 >= 20%, 평균 변화량 >= .025가 150ms 지속.
5. OFF: 활성 비율 <= 10%, 평균 변화량 <= 좌 .0125 / 우 .0135463이 250ms 지속.
6. 중간 영역은 UNCERTAIN. 센서 누락/비정상 값/100ms 초과 간격/중복 수신 시각은 UNKNOWN.
7. 양손 ON 뒤 양손 OFF가 관측되어야 양손 해제 후보 이벤트를 생성. 물리적 파지/완료 확정 아님.

시간 지속 조건은 각 택타일 수신 시각을 사용한다. 영상 표시는 데이터 행을 기준으로 결합하며
`frame/30`을 사용한다. 같은 행의 택타일-헤드 수신 시각 중앙값 차이는 약 33ms이고, 측정 시각
동기화까지 입증한 것은 아니다. raw 센서 획득 시각/health flag가 없어 정상 범위의 지속적 0값
dropout은 실제 저신호와 구분할 수 없다.

## 실행 결과와 판단

- 평가 2,789행 중 UNCERTAIN 1,316행: 약 47.2%. 정확도가 아닌 보류 비율이다.
- 양손 접촉 후보 이벤트: 7.90초, 23.87초.
- 양손 해제 후보 이벤트: 20.63초, 96.53초.
- 여러 강한 접촉 구간이 있지만 OFF가 확인되지 않아 중간 사이클이 합쳐진다.
  따라서 위 이벤트 수를 실제 파지/릴리즈 횟수로 해석하면 안 된다.
- ON과 OFF의 면적/평균값 임계값을 모두 0.8/1.0/1.2배로 바꾸면 총 이벤트 3/4/6개.
  이 민감도 검사는 같은 녹화에서 수행했으며 held-out 평가가 아니다.
- 38초에는 영상에서 손이 박스와 떨어져 보이지만 좌측은 ON, 우측은 UNCERTAIN.
  단발성 튐 외에 지속 잔류 신호 문제가 있어 단순 시간 필터/고정 기준만으로 해제를 확정하기 어렵다.

결론: 현재 방식은 자동 라벨/종료 판정에 사용하지 않는다. 다음 연구 후보는 파지 중 신호 대비
감소를 해제 후보로 삼고, 실제 양손-대상 분리 영상 증거와 결합하는 것. 압력을 줄인 상태도 감소를
만들 수 있으므로 상대 감소만으로 해제를 확정해서는 안 된다.

## 재현 및 출력

```bash
MPLCONFIGDIR=/tmp/robot-agent-tactile-mpl experiments/rolltainer_view/dart_venv/bin/python experiments/rolltainer_view/tactile_probe.py --out experiments/rolltainer_view/tactile_probe_next
experiments/rolltainer_view/dart_venv/bin/python -m unittest discover -s experiments/rolltainer_view -p test_tactile_contact.py
```

출력 경로는 새 디렉터리여야 한다. `report.json`은 모든 관측/양손 판정/민감도,
`events.csv`는 이벤트 후보, `provenance.json`은 입력/코드 SHA-256,
`preview.mp4`는 헤드/좌우 heatmap/판정 영상, `timeline.png`는 전체 신호와 상태다.
모든 출력은 UNREVIEWED, training_eligible=false, authority=NONE, task_done=false.
