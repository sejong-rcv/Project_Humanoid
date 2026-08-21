# AMASS→GMR 리타게팅 결과 QC 설계 (IGRIS-C)

- 날짜: 2026-08-21
- 상태: 승인됨 (사용자 승인 2026-08-21)
- 대상: `igris/retargeting/retargeted/` — 13,409 clip / 약 11.3 M frame / 3.8 GB
- 목표: 리타게팅 산출물을 전량 스캔해 **학습에 쓸 수 있는 구간(segment) 화이트리스트**를 만든다.

## 1. 왜 clip 단위가 아니라 segment 단위인가

500 clip 무작위 표본 실측:

| 기준 | 값 |
|---|---|
| 로봇 속도 한계를 넘는 **프레임** 비율 | 0.72 % |
| 그 프레임을 하나라도 가진 **clip** 비율 | 39.0 % |
| clip 통째 keep/drop 시 남는 clip | 61.0 % |
| segment 단위로 잘랐을 때 남는 프레임 | **94.0 %** |

스파이크는 짧고 흩어져 있는데 clip은 길다(중앙값 200 프레임, 최대 8,787). clip 단위로 자르면
DanceDB·WEIZMANN 같은 빠른 모션이 통째로 사라진다. 따라서 산출물은 clip당 `[start, end)` 구간 목록으로 한다.

## 2. 산출물

`tools/qc_scan.py` 단일 파일, 두 모드.

```
--shard i --nshards n   스캔  → qc/shards/clips.<i>.jsonl   (clip당 스칼라 지표)
                              qc/shards/frames.<i>.npz     (clip당 프레임 단위 원값)
--merge                 병합  → qc/clips.jsonl    clip당 지표 한 줄
                              qc/segments.jsonl  {"path", "fps", "segments": [[s,e], ...]}
                              qc/report.md       요약 통계 + 게이트별 손실 + 최악 clip 목록
```

**임계값은 `--merge` 에서만 적용한다.** 프레임 단위 원값(관절속도 한계 대비 배율, 최저 geom z)을
`frames.<i>.npz` 에 남기므로, 임계를 조이거나 풀 때 3.8 GB 를 다시 읽지 않고 merge 만 재실행하면 된다.
프레임 원값은 clip당 float32 2벡터 = 전체 약 90 MB 로 저장 비용이 무시할 수준이다.

## 3. 게이트

### 3.1 Clip 하드 리젝 — 파일 자체를 못 쓸 때

`unpickle 실패` / `shape 불일치` / `NaN·Inf` / `T < 30`

표본에서 현재 0 건이지만, 러너 재실행 시 잘린 산출물이 다시 생길 수 있으므로 게이트는 유지한다.

### 3.2 Frame 마스크 → segment

| 게이트 | 임계 | 근거 |
|---|---|---|
| `vel` | `\|Δq\|·fps > per-joint velocity_limit` | `robros.py` `IGRISC_EXPLICIT_ACTUATOR` 의 데이터시트 rated speed. 임의값이 아니다 |
| `float` | 최저 geom z **> 5 cm** | 2 cm 로 조이면 프레임 보존율이 68.6 % 로 급락, 5 cm 면 92.4 %. 점프·한발서기 같은 정상 동작을 살리면서 IK 붕괴만 잡는 지점 |
| `pen` | 최저 geom z **< −2 cm** | 해당 프레임이 0.02 % 뿐이라 손실은 없고 게이트 유지 비용도 0 |

per-joint 속도 한계 (rad/s):

| 관절 | 한계 | 출처 |
|---|---|---|
| Hip_Pitch, Knee | 10.4720 | X12-150 rated |
| Hip_Roll | 13.2994 | X8-120 |
| Hip_Yaw, Waist_Yaw, Shoulder_*, Elbow_* | 16.0221 | X6-60 |
| Waist_Roll | 8.6608 | PLA Max Box |
| Waist_Pitch | 15.6655 | PLA Max Box |
| Ankle_Pitch | 18.1383 | PLA Max Box |
| Ankle_Roll | 19.8934 | PLA Max Box |
| Wrist_* | 16.0221 | **전용 액추에이터 cfg 없음 — X6-60 값을 잠정 사용** |
| Neck | 10.0 | `velocity_limit_sim` (목은 USD 에서 용접이라 실제로는 상수) |

마스크 처리: 위반 프레임을 **±2 프레임 팽창** → 남는 연속 keep 구간 중 **≥ 1.0 s** 만 채택.
팽창은 스파이크 직전·직후의 오염 프레임을 걷어내기 위한 것이고, 1 초 하한은 학습에 쓸 수 없는
조각을 버리기 위한 것이다. 100 clip 실측 보존율 **92.3 %**.

### 3.3 보고만 하고 자르지 않는 것

| 지표 | 표본 실측 | 왜 게이트가 아닌가 |
|---|---|---|
| fps 불균일 | 33.3 / 30.0 / 29.9 / 33.2 Hz 혼재 (60 Hz 도 있음) | 폐기 사유가 아니라 **리샘플링** 문제. 아직 없는 robros_lab NPZ 변환기의 스코프 |
| 쿼터니언 부호 뒤집힘 | clip 의 1 % | 자를 게 아니라 변환기에서 **연속화**할 문제 |
| 발 미끄러짐 | 접지중 수평속도 med 0.03, p95 0.21 m/s | 임계를 정할 근거가 아직 없다 |
| 자기충돌 | 표본에서 **0 건** (world 접촉 제외) | 실제로 깨끗하므로 자를 것이 없다. 분포만 확인 |
| root 속도 | med 0.87, max 6.16 m/s | 이상치가 소수. vel 게이트에 대부분 흡수됨 |

> 자기충돌 주의: `mj_forward` 의 `ncon` 을 그대로 세면 **발↔지면** 접촉이 잡혀 모든 clip 이 오염된 것처럼
> 보인다. `world` 를 포함한 페어를 반드시 제외해야 한다.

## 4. 원본 손상으로 영구 제외되는 clip

전체 13,411 중 2 건이 리타게팅 불가. 러너 재시도로 해결되지 않으며 원본 AMASS npz 문제다.

| subset | 증상 |
|---|---|
| BMLmovi (1건) | `ValueError: not enough values to unpack (expected 92, got 2)` — 로딩 단계 |
| KIT (1건) | `Error processing` — 리타게팅 단계 |

`qc/report.md` 에 영구 제외로 명기한다. 최종 커버리지 **13,409 / 13,411**.

## 5. 성능

프레임당 `mj_forward` + 9,637 개 지지점 최저 z 계산. 실측 단일코어 성능은
`mj_kinematics` + 지지점 최저 z 가 9,778 frame/s, `mj_forward` 단독이 36,669 frame/s 이므로
합치면 약 7,700 frame/s → 11.3 M 프레임 **약 25 분**. 지지점 계산이 지배적이다.
리타게팅과 같은 26 샤드 병렬로 **1 ~ 2 분**.

## 6. 검증 (성공 기준)

1. 전량 스캔 수치가 본 문서의 표본 수치와 같은 자릿수 → 스캔 로직 정상
2. 각 게이트에 걸린 최악 clip 5 개를 `tools/render_motion.py` 로 렌더 → 실제로 망가진 것이 맞는지 육안 확인
3. 게이트를 통과한 clip 5 개도 렌더 → false negative 확인
4. 산출된 segment 내부를 재검사해 `vel ≤ limit`, `−2 cm ≤ z ≤ 5 cm` 성립 → 마스크·팽창 로직 정상

## 7. 범위 밖

- **robros_lab NPZ 변환기** (GMR pkl 29 DOF → 23 + 보조 18, body 34, 속도 포함). fps 리샘플링과
  쿼터니언 연속화는 여기서 처리한다.
- 리타게팅 파라미터를 바꿔 실패 clip 을 **재처리**하는 루프.
- 발 미끄러짐·자기충돌 임계 설정.
