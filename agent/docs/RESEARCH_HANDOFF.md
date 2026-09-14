# Robot Agent — 현재 상태와 다음 작업

정리 시점: 2026-09-11, 새 local 작업 `01a08f8e-7cb7-73e2-94a2-b1ba248f0453`.
저장소는 dirty `master`, HEAD `4e47575769099b4f76cda62e0e16d1b6f66814c1`.
원본 연구 코드는 보존하고, 후속 연구 수정은 격리 worktree에 적용했다. 최신 구역 지정 정책은 아래 4절을 우선한다.
이전 인계 전문은 `artifacts/research_orchestration/2026-09-11/v3/RESEARCH_HANDOFF.before.md`에 보존했다.

## 1. 오케스트레이션 검증 — v3 현재 상태

목적은 승인한 역할 이름으로 실행하고 모델/추론/지침 로딩을 확인하는 것이다.
연구 GPU 평가나 로봇 작업을 승인하거나 수행하는 검증이 아니다.

최신 기록은 `artifacts/research_orchestration/2026-09-11/validation-v3.json`과
`v3/README.md`를 우선한다. v1/v2의 실패는 당시 사실로 보존한다.

- 새 작업에서 `evidence_explorer`가 첫 시도에 호출됐다. 이전 작업의
  `unknown agent_type`은 이번 작업에서 재현되지 않았다. 새 작업 생성이 해결의
  유일한 원인이라고 단정할 수는 없다.
- `implementation_worker`는 임시 합성 fixture의 의도적 분모 오류를 재현했다.
  초기 5개 시험 중 1개 실패(exit 1), 수정 후 5/5 통과(exit 0), 테스트 파일 불변.
- `docs_researcher`는 프로젝트 정책 원문에서 설정/실행/연구 근거의 구분을 확인했다.
- `experiment_operator`는 고정 CPU fixture를 한 번 실행(exit 0)했다.
  계획 5개, 기록 4개, 완료 2/실패 1/not_run 1/missing 1; 성공은 완료 기준 1/2.
- `independent_reviewer`는 검토를 마쳤고 판정은 PARTIAL이다. 다섯 역할 모두
  정확한 이름의 호출 및 지정 모델/추론이 클라이언트 원본에서 확인됐다.
  explorer는 읽기 대상 초과, reviewer는 독립 감사의 원본 접근 한계 때문에
  역할 종합 상태가 PARTIAL이며 나머지 세 역할은 DONE이다. 미호출/호출실패 역할은 0개다.
- root는 Astra/high이며 하위 역할은 각각 지정한 Sol/high, Luna/max,
  Luna/max, Luna/medium, Astra/xhigh를 요구한다. 자기소개 대신 원본
  `session_meta.agent_role`, `turn_context.model/effort`와 역할 지침 문자열 로딩을 검사한다.
  이는 클라이언트 실행 문맥이며 서버 측 모델 증명은 아니다.

남은 경계:

- 읽기 전용 역할 파일의 `sandbox_mode=read-only`와 달리 현재 실행 문맥은
  `workspace-write`이다. 역할 지침이 로딩돼도 읽기 전용 권한 강제를 뜻하지 않는다.
- 동시성 상한 및 재위임 금지의 강제는 시험하지 않았다. 이번 호출은 순차였고
  재위임하지 않았다는 관찰만 가능하다. 제한 위반을 유도하는 시험은 수행하지 않았다.
- 첫 explorer의 추가 메모리/상위 AGENTS 경로/Git 조회는 좁은 읽기 허용 목록을
  초과했다. 읽기 조사를 완료한 사실과 계약 준수의 한계를 구분해 v3에 남긴다.
- 별도 CLI `config/read` 재조회는 읽기 전용 `/home/tjkim/.codex`에서 상태 DB
  초기화 실패(exit 1)로 미완료다. 권한을 확장하거나 전역 설정을 바꾸지 않았다.
  v2의 별도 CLI 로딩 성공은 과거 기록이며 현재 데스크톱 역할 실행 근거와 구분한다.
- 원본 JSONL의 위임 본문은 암호화되어 있다. 읽기용 계약은 root 재구성본이며
  독립 감사한 원문이라고 주장하지 않는다. 역할 지침의 정확한 일치 문자열은
  원본 줄/해시와 함께 보강했다. 리뷰 이후 보강을 별도 재리뷰하지 않았다.
- 호스트 전체의 활성 프로세스는 샌드박스 `ps`로 확인할 수 없었다.
  연구/학습/앱 프로세스 제어는 수행하지 않았다.

기록 색인:

- `validation.json`: 최초 설치/CPU 시험 및 명시 연결 전 config 해시.
- `validation-v2.json`: 명시 연결과 당시 재호출 실패; 현재 config 해시는 이것과 일치.
- `validation-v3.json`, `v3/`: 이번 실제 역할 실행, 실패/미확인, 원본 발췌, 임시 fixture 보존본.
- `project.patch`, `compatibility.patch`, `delegation-example.md`, `cpu-tests.txt`, `fixture/`:
  이전 자료를 유지한다.

다음 결정: 현재 역할 실행 근거를 이용한 새 bounded 연구 작업은 별도 범위로 정한다.
권한 강제의 수정/추가 시험, 앱 재시작, 전역 설정 변경은 이번 범위에 포함하지 않는다.
본 연구 코드 수정은 승인된 격리 worktree 규칙을 계속 적용한다.

## 2. 원본 체크아웃 기준: 접근 단계 누락 보완

현재는 냉장 박스 이송을 관측·라벨링하는 실험이다. VLA 제어 권한이나 실제 로봇
명령을 추가하는 작업이 아니다. 대상 작업의 물리적 완료는 지정 롤테이너 선반에
박스를 놓고 양손을 완전히 뗀 상태이며, 현재 후보 라벨은 물리적 성공 확정이 아니다.

최신 합의:

- **팔레트 인식 + 빈손 → 즉시 접근. 0.5초 안정 대기는 제거한다.**
- 팔레트가 인식되지 않으면 초기에는 '팔레트로 이동', 릴리즈 후에는 '팔레트로 복귀'.
- 접근에 들어갔다면 잠깐 구역을 놓쳐도 접근 유지; 파지 증거가 생기면 파지 확인.
- 초기 빈손은 명시한 시작 조건 또는 손/박스 관계와 택타일로 확인한다.
  단순 미검출은 빈손 증거가 아니다.
- 양쪽 reference는 작업 전 준비하고 현재 화면에 연결/재인식하는 방향이다.
  화면 밖 구역의 포인트를 추적할 수 있다고 주장하지 않는다.
- 팔레트에서 파지·들어올림과 좌우 배경 움직임이 확인되면 목적지는 롤테이너로
  추론한다. 중간 raw zone UNKNOWN은 이송 작업 상태를 지우지 않는다.
- 릴리즈 구역 UNKNOWN은 위치 미확정으로 보존한다. 목적지 추론으로 정상 릴리즈를
  만들어 내거나 실패로 단정하지 않는다. 들어올림 tracker 입력은 아직 미연결이다.

원본 체크아웃 구현 상태 — 격리 worktree 적용 결과는 아래3절 참조:

- `experiments/rolltainer_view/task_state_labels.py`: 초기 접근에 0.5초 안정 조건이 남아 있다.
- `experiments/rolltainer_view/logistics_cycle.py`: 복귀 후 접근에도 home_dwell=0.5가 남아 있다.
- `experiments/rolltainer_view/zone_tactile_probe.py`: 팔레트 7초/롤테이너 17초 등록,
  양쪽 등록 전 raw zone UNKNOWN. 사전 reference 연결/재매칭은 미구현이다.
- `logistics_cycle_v8/preview.mp4`: 복원된 포인트/손/박스 UI와 초기 이동 단계.
  센서 기반 4.4초 초기 이동, 8.0초 파지 확인. 표시용 `task_state`의 접근은 표본 970개 중 0개였다.
  내부 `phase=APPROACH`는 80/970개이므로 서로 다른 필드를 혼동하지 않는다.
  테스트 통과만으로 접근 누락이 해결됐다고 보고해서는 안 된다.

보존할 기준 산출물:

- `experiments/rolltainer_view/logistics_cycle_v5`: 원본 observer 근거.
- `experiments/rolltainer_view/logistics_cycle_v7`: 단계/양쪽 포인트/상태 UI 복원본.
- `experiments/rolltainer_view/logistics_cycle_v8`: 초기 이동 추론 추가본. 접근 누락이 알려져 있다.
- `experiments/rolltainer_view/zone_tactile_v2`: 동일 녹화의 구역/배경 추적 근거.
- `experiments/rolltainer_view/tactile_visual_fusion_v3`: 손·박스·택타일 융합 근거.

이전 버전을 삭제하지 않는다. 오케스트레이션 검증을 본 연구 수정 승인으로 확대하지
않고, 역할 검증 종료 후 이 연구의 다음 bounded task를 따로 정리한다.

## 3. 2026-09-11 후속 연구 — 즉시 접근 수정/CPU 검증 완료

사용자의 “다음 진행하자”에 따라 위 합의의 접근 전환을 격리 worktree
`/tmp/robot-agent-approach-20260911-01`에 적용했다. 원본 dirty 체크아웃의 연구 코드는
변경하지 않았다. 최신 보존본/재현 근거는
`artifacts/approach_immediate/2026-09-11/README.md`와 `validation.json`을 우선한다.

- 초기 및 릴리즈 후 유효 PALLET reference + 기존 빈손 근거이면 즉시 APPROACH.
  접근의0.5초 대기 제거, 구역 일시 소실에도 접근 유지, 파지 우선.
- 목적지 도착의 안정 조건과 릴리즈/들어올림/관측 전용 제한 유지.
  `home_stable_seconds=0`은 안정 시간을 측정하지 않는 호환값이다.
- 최종44/44 CPU 테스트 통과(exit0). 동일970개 관측/제외0 비교에서
  표시 접근0→40개, 복귀305→265개. 첫 변화37.8초(frame1134).
  baseline은 명시한 observer11개 필드에서 불일치0.
- 독립 리뷰의 비교 helper 입력 누락을 Sol이 수정하고 양성 startup fixture 및
  동일 관측 재비교로 재검증했다. 실패 로그/이전 비교를 모두 보존한다.
- **초기 유효 팔레트 입력은0개이므로 첫 접근 누락은 여전히 해결되지 않았다.**
  원본 v8 영상 재생성/새 인식 실행/실기 검증은 수행하지 않았다.

최신 코드 보존본은 `implementation-final/`, 패치는 `final-v3.patch`, 비교는
`execution/report-v3.json`이다. 원본에 패치가 적용됐다고 가정하지 않는다.
다음 bounded 결정은 팔레트/롤테이너 reference를 작업 전에 준비하고 재매칭해
초기 접근 전에 유효한 팔레트 인식 입력을 얻는 방법이다. 실제 구현/평가 범위를
정한 뒤 진행하며, 이번 결과를 인식 정확도나 물리적 성공 근거로 확대하지 않는다.

### 후속 영상 생성 완료

사용자가 영상 산출물을 요청해 동일970개 관측의 수정 판정을 렌더링했다.
전체97초와35–43초 발췌는 `artifacts/approach_immediate/2026-09-11/video-v1/`의
`approach_full_97s.mp4`, `approach_highlight_35_43s.mp4`다.37.8초 접근 전환을
직접 시각 확인하고 전체 디코딩exit0을 확인했다. 초기 인식 한계는 동일하다.


## 4. 2026-09-11 사용자 재정의 — 항상 두 구역 중 하나로 지정

이 절이 2·3절의 raw UNKNOWN 기반 접근 제한과 reference 준비 우선 결정을 대체한다.

- 관측 구역은 항상 PALLET 또는 ROLLTAINER. 첫 왕복 전 초기 PALLET,
  이송(TRANSPORT/TRANSPORT_PENDING_LIFT) ROLLTAINER, 릴리즈 후 복귀 PALLET.
- 첫 이송·복귀 이후 두 bank의 기하 일치점 수에서 PALLET이 5개 이상 앞선
  첫 프레임부터 점수 비교 모드를 유지한다. 이 기록에서는 37.6초, 10 대 5다.
- 점수는 각 구역 bank들의 inlier_ids 수 최댓값. 차이 5개 이상인 구역으로
  전환하고, 5개 미만·동률·점수 누락은 직전 구역 유지. 최소10개, 1.8배,
  연속 프레임, background valid 조건을 지정 구역에 적용하지 않는다.
- 명시적으로 지정한 PALLET은 기존 빈손 근거가 있으면 reference 등록을 기다리지
  않고 APPROACH에 진입한다. 파지·릴리즈 근거와 원본 판정은 보존한다.
- 코드: /tmp/robot-agent-approach-20260911-01. 원본 체크아웃에는 미적용.
- 결과: artifacts/zone_assignment/2026-09-11/. run-v1은 첫 렌더와23/23
  테스트 결과를 보존한다. run-v2는 같은 판정에 화면의 raw zone 보조표기만 제거한
  최종 영상이다. 원본 raw_observed_zone은 JSON에 남긴다.
- 970/970개 관측, 제외0, 관측 UNKNOWN0. PALLET835/ROLLTAINER135.
  APPROACH306개(첫4.4초), 작업 단계 UNRESOLVED44개는 구역 UNKNOWN과 별개다.
  학습 후 구역 전환45.1초(-6),52.3초(+5); 임계값 미달 전환0.
- 새 인식 실행/실기 검증이 아닌 동일 녹화의 CPU 재판정이다.


## 5. 2026-09-11 배경 움직임과 초기20% 감소로 이송 추론

최신 영상/근거는 artifacts/motion_transport/2026-09-11/run-v3/ 및 상위 README.md.
배경 포인트별 이동 거리의 중앙값>20px/s, 해당 속도를 넘는 비율>=60%,
지속0.2초를 이송 근거로 사용한다. 최소공통6개, 간격0<dt<=0.25초;
벡터 평균이 아닌 각 이동 거리로 회전 상쇄를 방지한다. 롤테이너 최초등록 전에는
팔레트 관측<=14/70도 독립적으로 전환한다. 파지 이력 이후 적용하고 릴리즈까지
유지하며, 원본 observer의 들어올림/릴리즈 증거와 phase는 보존한다.

동일970개에서 첫 이송28.0초 ->11.5초. 모든6개 전환은 배경 움직임으로 발생했고,
20% 경계는12.2초에 도달했다. 이송79 ->431개, 파지확인433 ->81개;
나머지 작업단계 수 불변. 원본 raw필드970개 비교불일치0, 관측구역UNKNOWN0.
새 threshold는 이 녹화의 초기 움직임 수준을 참고한 실험값이며 일반화 정확도를
입증한 결과가 아니다.10개 수정테스트 통과, 최종 전체영상디코드exit0.

run-v1의 근거표시/등록이력 결함4개를 run-v2에서 수정했고 이전 산출물은 보존했다.
연구 코드는 기존 격리worktree에만 적용, 원본 체크아웃에는 미적용이다.

최종run-v3는 새 사이클의 이전 움직임 지속시간 초기화까지 수정했다.
추론테스트7/7통과, run-v2와970개 판정불변, 영상해시동일 및 root최종검증완료.


## 6. 2026-09-11 릴리즈를 이송보다 우선

최신 결과: artifacts/release_priority/2026-09-11/run-v1/.
릴리즈 후보가 있으면 배경 움직임/팔레트20% 이송보다 우선하여 CHECK_RELEASE,
이송 latch/source/dwell 해제. 새 파지 또는 원본 릴리즈확인 전 재활성화 차단.
원본 tracker가16.0초에 대상을 잃은 초기 구간에서는 마지막 실제파지대상의
fresh한 양손-박스 분리에 기존 min(gaps)>=max(6px,0.05width),0.2초 조건을
적용해16.5초부터 '릴리즈 확인 중'으로 연결했다.12.2초 일시분리는 미충족.
원본 물리 릴리즈확인/phase/authority는 변경하지 않았다.

첫이송11.5초 유지. 등록전 충돌5프레임수정, 전체이송431->355/릴리즈73->149.
970개 전체raw필드불일치0, 우선릴리즈144프레임 중이송표시0.
테스트10/10, 독립리뷰DONE, 전체영상디코드exit0 및16.4/16.5화면확인.
코드는 기존 격리worktree에만 적용되어 있다.


## 7. 2026-09-11 릴리즈→홈복귀→접근 연결 수정

최신 영상/실행근거는 artifacts/cycle_sequence/2026-09-11/run-v2/.
이 절이6절의 새파지까지릴리즈우선유지 정책을 대체한다. 운영단계를
CHECK_GRASP→TRANSPORT→CHECK_RELEASE→RETURN_HOME→APPROACH로 연결했다.
릴리즈 진입프레임 후 빈손·배경움직임이면 복귀, 복귀 이후 실제P-R일치점차>=5이면
접근. 단순PALLET작업순서지정을 도착근거로 쓰지 않는다. 접근에정지대기를추가하지않았다.

첫사이클11.5이송→16.5릴리즈→17.1복귀→19.7접근. 두번째25.7→33.0→34.8→37.6.
완료된5사이클모두동일순서;6번째는93.7복귀후97초녹화종료. 역전이0,
raw970프레임전필드불일치0, 구역UNKNOWN0. 최종34테스트통과.
리뷰에서찾은2전이경계도수정했고 root코드확인/970판정동일성/영상동일해시로검증했다.
기존 격리worktree만수정, 코드스냅샷·패치·실패로그보존. 실기검증아님.


## 8. 2026-09-11 코드 정리 및 Project_Humanoid/agent 통합

검증된 격리worktree의19개 신규/수정파일을 원본 연구폴더에 통합했다.
원본버전은 artifacts/code_cleanup/2026-09-11/integration-before/에 보존했다.
최종 재생진입점은 render_cycle_sequence_video.py --data-root DATA --out OUT이며
이전 baseline보고서는 선택입력이다.34핵심테스트와 baseline없는970프레임재생을
검증했고 기존10개 원시/운영/구역필드불일치0이다.

Git 배포대상은 사용자가 지정한 sejong-rcv/Project_Humanoid의 agent/이다.
src/tests/docs 및 실험원본소스를 포함하고 녹화/영상/모델/가상환경/외부clone은
로컬에 보존한다. 코딩agent의 로컬AGENTS/.codex설정도 배포소스에 포함하지않는다.
모니터는Python3.13이상, test/replay optional dependencies를 pyproject에 명시했다.
스킬분류/재호출계약정의/원초적기능해석과재사용성분석은 다음작업으로 남겨두었다.
