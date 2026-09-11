# SONIC→IGRIS-C LoRA 이식 실험 변천사 (ref_v1 ~ v19)

> 2026-08-31 작성. v19 이전 런의 로그·체크포인트는 이 문서로 요약 후 **삭제**됨 (v20+ 만 보존).
> 산 기록: `~/.claude/.../memory/sonic-codec-transfer-igris-strategy.md`(전략 정본),
> `docs/superpowers/specs/2026-08-27-s3-p2-report.md`, `2026-08-26-s2-gap-report.md`.
> 로그 위치(삭제 전): job tmp `ref_vN.log` + `logs_rl/TRL_IGRIS_C_Track/manager/universal_token/all_modes/<dir>`.

## 공통 골격

얼린 SONIC G1 트래커(인코더/FSQ/g1_kin 동결) + **g1_dyn 디코더 7 Linear에 LoRA r16 α16 (245,744
params)** + 관절 코덱(IGRIS↔G1, obs는 actor/critic 양쪽 G1-space, action은 역코덱). PPO(trl),
1024 envs(→v26 6144), 기준 모션은 GMR 리타게팅→코덱 변환 PKL. 하드웨어 RTX 4090 1장.

## 런별 변천 (런 dir = `sonic_igris_c_test-` 접미)

| 런 | dir | 변경(단일변수 위주) | 결과 / 교훈 |
|---|---|---|---|
| (pre-v1) | 0827_21xxxx~0828_02xxxx | P2.2.4 파이프라인 검증, 8000-iter 장기런 2회 | 단일 optimizer LR 버그 발견(critic도 2e-5), 장기 발산. → per-group LR 도입 |
| v1 | 0828_192237 | warm critic + codec obs + strict term + action_rate −0.1 | 생존 0%. foot_pos 90% 종료 |
| v2~v5 | 0828_1938~2035 | frozen/warm critic·per-group LR·feet-only term·STIFF_LEGS 조합 탐색 | **전부 0% 생존**. "로봇이 넘어지는 게 아니라 발만 기준 이탈" 진단. STIFF_LEGS 무효 판정(→후일 이 판정 자체가 오류로 판명: 테스트가 다리를 틀린 방향으로 10× 밀었음) |
| v6 | 0828_211017 | **새 코덱(행렬 linear) + 넓은 스탠스 기준 82클립** | foot_pos 90→50% 개선, 대신 넘어짐(anchor_ori 47~53%) 부상 |
| v7 | 0828_212625 | v6 + STIFF_LEGS | 동일 — stiffness 재차 "무효" 오판 |
| v8 | 0828_223012 | hip_roll ±5° 외전 + 프레임별 접지 기준 | 외전이 추적성 파괴 → 폐기 |
| v9 | 0828_224658 | 외전 0° 변형 | 특기사항 없음 |
| v10 | 0828_225200 | **v3 코덱 기준**(ground/foot_flat/foot_lock) | 발미끄럼 해결(foot_pos 76→38%), 학습 중 anchor_ori 9→65% 악화 → "학습이 좋은 zero-shot을 망친다" 첫 관찰 |
| v11 | 0829_170528 | (짧은 시도) | — |
| v12 | 0829_170819 | **any2any 충실화: critic warm + critic LoRA** | error 첫 하락(0.35→0.31), 생존 여전 0% |
| v13 | 0829_180440 | Stage1 서있기 커리큘럼(정지 13클립, gentle reset) | **time_out 51%(iter~100) → 0%(iter 1500) 붕괴.** adaptive LR 성장(2e-5→2e-4)을 범인으로 지목(→후일 오판: v25 널테스트로 반증) |
| v14 | (v13 dir 재사용) | 붕괴된 v13 ckpt에서 resume | 나쁜 시작점 — 폐기 |
| v15 | 0830_133121 | 걷기 52클립 ×4000, **LR 1e-5 고정+entropy 0**, ckpt/100 | 붕괴 없이 error_joint_pos 0.34→**0.138(역대 최저)**, 그러나 **anchor_ori(넘어짐) 99%** → 사용자 진단 "허리 구조 차이로 균형 불가" |
| v16 | 0831_121322 | **균형 리워드**(vr5↓ 0.5/0.3, anchor_ori 3.0, upright −3.0, 종료 0.5 완화) | 넘어짐 13.9→**0.18% 해결**, 대신 ee_body_pos(발 Z높이 게이트) 3→95% 부상. std와 weight를 같이 깎은 실수로 "얼어붙기" 유발 |
| v17 | 0831_123351 | + 발 전용 추적 리워드(w2.0/std0.2) | 동일 실패. **리워드 수지 감사**로 원인 확정: action_rate −4.02(원값)가 전체 최대항, 양항합 +3.69 < 음항합 −6.61 → "움직이지 마라"가 지배 gradient |
| v18 | 0831_125259 | **weight 복원**(vr5 2.0, rel_body 1.0, 발 3.0) + action_rate −0.03 | 수지 정상화, ee_body_pos 0.50에서 800 iter 정체(개선), error_joint_pos는 계속 악화 → 플랜트 의심으로 전환 |
| v19 | 0831_131421 | **벤더(robros_lab_public) sim2real 게인 전량 적용 + STIFF_LEGS 폐기** — 허리 kp 100→660.6/60.8→230.6(4~7배), 발목 55→93/78, +마찰·점성마찰·속도한계 | **피크 생존 34%(직전 최고 15.7%의 2.2배)**, 균형 종료 0.35%. iter100 렌더 = 첫 "2초 실보행 후 정지, 8초 무낙상". 이후 단조 훼손(→v25가 원인 규명) |

## v20+ (로그 보존, 상세는 로그/메모리 참조)

- **v20** 0831_140342 — adaptive sampling off ablation(600it): 피크 +47%(0.52), "반등"은 후일 v22가 반증
- **v21** 0831_141659 — 게이트 0.2 조임 실험: **86% 즉사** → 게이트 조임은 정리 아닌 커리큘럼
- **v22** 0831_144822 — v20 장기(1943it): 반등 반증, ee_body_pos 0.93 어트랙터 재확인
- **v23** 0831_152500 — `IGRIS_SOFT_LIMIT_FULL=1`(soft=hard): joint_limit 페널티 −0.58→0, **발높이 어트랙터 저지**
- **v24** 0831_154056 — critic 동결: 무효(critic 무죄)
- **v25** 0831_155623 — **널 테스트(LR 0)**: "피크"=zero-shot 실력(**걷기 55% 완주**), PPO 업데이트=순수 훼손 확정. 이 dir 의 모든 ckpt = 무손상 zero-shot + 렌더 영상. `renderings_v19peak/` = 삭제된 v19의 피크 렌더(2초 보행 영상) 이관본
- **v26** 0831_171100 — **faithful any2any @ 6144 envs**(최대 배치, adaptive LR 복원, DR on, adaptive sampling 50, critic 동결). **iter 5083에서 조기 종결**: iter ~300에 붕괴 후 4,700 iter 동안 time_out 0.0001·error 0.484x 완전 정지(늦은 피크 징후 0) — 정지 정책의 추가 관찰은 정보량 0이라 잔여 5k는 중단. **종합 판정: LR{1e-5고정, 0, adaptive}×배치{1024, 6144}×샘플링{200, uniform, 50}×critic{LoRA, frozen}×soft-limit{0.9, 1.0}×DR{on, off} 전 조합에서 PPO 파인튜닝은 zero-shot을 첫 유효 업데이트부터 훼손. 이 스케일·이 구조(std 0.05 동결 = 탐색 부재)에서는 표준 PPO 파인튜닝 불가로 확정.**

## 핵심 교훈 5

1. **플랜트 먼저.** v1~v18 전부가 허리 6.6배 무른 가짜 로봇 위의 실험이었다. 벤더 정본(`robros_lab_public`)이 처음부터 있었다.
2. **대증요법이 부분 개선을 내면 근본 원인 탐색이 멈춘다.** STIFF_LEGS의 "무효" 판정이 stiffness를 용의선상에서 지웠고, LR 클램프가 훼손을 "안정화"로 위장시켰다.
3. **게이트/커리큘럼은 정책이 자격을 얻은 뒤 조인다** (v21: 0.2 조임 = 86% 즉사).
4. **널 테스트는 싸고 결정적이다.** LR=0 300 iter가 3일치 가설을 정리했다.
5. **"넉넉한 오차"는 std(허용폭)이지 weight(중요도)가 아니다** (v16/v17).
