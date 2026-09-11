# S2 갭 리포트 — SONIC zero-shot 트래커 (IGRIS-C)

- **날짜:** 2026-08-27
- **브랜치:** `s2-sonic-zeroshot` (커밋 7452092..8d35dd9)
- **판정:** G0 PASS (obs 계약 검증) · G1 FAIL (자세 O, 균형 X) — **S2 종료**
- **근거 파일:** `sim_local/logs/g1_standing.json`, `sim_local/logs/s2_standing.npz`, `retargeting/phi/phi_igris_enc.json`, `.superpowers/sdd/2026-08-26-s2-sonic-zeroshot-tracker/task-{4,8}-report.md`
- **정본 설계:** `docs/superpowers/specs/2026-08-26-s2-sonic-zeroshot-tracker-design.md`

이 문서는 S2 전체 결과의 권위 있는 종합이며 S3 착수 여부·방식을 결정한다.

---

## 1. S2 가 만든 것

얼린 G1 SONIC 트래커(재학습 0)를 관절 아핀 코덱 Φ 로 감싸 IGRIS-C 를 구동하는 zero-shot 파이프라인을
세우고, sim_local MuJoCo(300 Hz 물리, 50 Hz 제어)에서 기립을 버티는지 측정했다. 두 개의 Φ 가 SONIC 을
IGRIS 양쪽 경계에서 감싼다 — 출력측 코덱 Φ_dec(G1→IGRIS 위치타깃), 관측측 Φ_enc(IGRIS→G1 proprio,
역아핀). 커밋: Φ_enc 적합 `7452092`, obs 조립 `74ada93`, enc/dec 엔진 `34e18dc`, G0 하네스 `3335aaa`,
`--reference` 플래너 `b453a40`, 명령경로 스파이크 `c164ff2`, 트래커 노드 `58e427f`, G1 게이트 `8d35dd9`.

```
플래너(G1 MotionBricks) ── reference: G1 qpos 50Hz ───────────────────────────┐
                                                                              │
IGRIS 상태 ─ Φ_enc (역아핀 IGRIS→G1) ─→ G1 proprio ──┐                          │
                                                     ▼                        ▼
                              얼린 SONIC 인코더/디코더 ← 디코더 obs(994: proprio + 레퍼런스)
                                                     │
                              디코더 액션(G1) ─ default + action_scale ─→ G1 위치타깃
                                                     │
                              코덱 Φ_dec (G1→IGRIS, 29-dof) ─→ IGRIS lowcmd (SDK, IGRIS kp/kd PD) ─→ 로봇
                                                     │
                              (last_actions 는 G1 액션 그대로 obs 로 재순환)
```

핵심: **Φ_enc 는 피드포워드가 아니라 피드백 경로 안에 있다.** 매 tick IGRIS proprio 를 Φ_enc 로 G1 공간에
투영해 얼린 디코더에 먹인다. 이 사실이 아래 진단의 축이다.

## 2. 결과

| 게이트 | 판정 | 정량 증거 |
|---|---|---|
| **G0** — G1-native 재현 (obs 계약) | **PASS** | z 편차 max **0.0083 m** / 12 s (밴드 0.03), 낙상 0, 600/600 tick, RMS 0.109 rad. Φ_enc·코덱·IGRIS 없이 G1 자기 MuJoCo. 판별실험: NULL·FROZEN-OBS 는 1.4–1.5 s 낙상 → 깨진 obs 는 게이트 통과 불가 = PASS 정당. |
| **G1** — IGRIS 기립 zero-shot | **FAIL** | 정지 자세 유지 **~2.5 s** (관절 이동 <0.01 rad, z 0.884, base lean 2.9°) → **~3 s 틸트 시작** → **~4.4 s 붕괴**(z→0.054). 생존 **4.38 s** (30 s 필요). action_hz **50**, physics **300 Hz** (인프라 정상). |

G0 PASS 는 obs 조립·enc/dec 배선·액션식이 deploy 와 일치함을 **G1-native 에서** 증명한다(따라서 G1 게이트의
실패는 배선 결함이 아니다). G1 게이트에서 로봇은 정확한 정지 자세를 2.5 s 붙잡은 뒤, 성장하는 틸트가 정책의
균형 반사를 벗어나 4.4 s 에 무너진다. 낙하 방향은 고정 ALIGN_ROT 에서도 시행마다 달랐다(한 번은 뒤, 한 번은
앞) — 고정 프레임 편향이 아니라 **한계 불안정**의 서명. ALIGN_ROT 피치 스윕 `{−0.08 … +0.08} rad` 은 전부
2–4 s 붕괴 → 정렬로 살릴 수 없음(identity 유지).

> G2(보행) 게이트는 별도로 재지 않았다. 기립은 보행의 필요조건이고 이미 실패하므로, 보행 트래킹 갭은 기립이
> 버틸 때까지 무의미하다 — 측정을 보류하고 이 리포트를 S2 결론으로 종결한다.

## 3. 진단 — 동역학/PD 갭 + **미배제 Φ_enc co-cause**

**갭 = raw 동역학/PD 불일치 + 미배제 Φ_enc 피드백 오염 co-cause. 현재 수집된 증거로는 이 둘을 분리할 수 없다.**

이는 Task-8 리포트의 순수 "1.6× 질량/동역학" 서사를 교정한 것이다(리뷰 Ruling R-t8). 근거:

**(a) FAIL 은 진짜 폐루프 균형 실패이지 배선/셋업 아티팩트가 아니다.** 정지 자세를 2.5 s 유지하고 편차가
<0.01 rad 라는 사실이 명령 경로·정책 23관절 매핑·코덱 디코드 타깃이 정확함을 보증한다. scramble/부호 버그였다면
자세 **자체가** 깨졌을 것이다.

**(b) 그러나 Φ_enc 역아핀은 정확히 균형 임계 관절에서 R² 가 낮다** (`phi_igris_enc.json`):

| 관절 | R² | 역할 |
|---|---|---|
| `Joint_Ankle_Roll_Left` | **0.363** | 측면 균형 1차 액추에이터 |
| `Joint_Ankle_Roll_Right` | **0.519** | 측면 균형 1차 액추에이터 |
| `Joint_Waist_Roll` | **0.304** | 상체 측면 균형 |
| `Joint_Waist_Pitch` | **0.384** | 상체 전후 균형 |
| `Joint_Waist_Yaw` | **0.700** | 상체 회전 |
| (대조) 무릎·엉덩이-피치·팔꿈치 | 0.94–0.996 | 잘 적합됨 |

이 관절들은 Φ_enc 를 통해 **관측되면서**(디코더 obs 로) **동시에 구동**된다. 균형 이탈 구간(3–4.4 s:
ankle-roll ±0.14 rad, hip/waist 0.4–0.5 rad)에 로봇이 정지 config 를 벗어나면 **정확히 Φ_enc 적합이 가장
나쁜 영역**으로 들어간다 → 얼린 디코더가 균형 채널에서 오염된 G1 proprio 를 먹는다. 이는 질량에 귀속했던 것과
**동일한 서명**(정지 유지 · 이동 시 전복 · 한계 불안정 · 노이즈로 낙하방향 결정)을 만든다.

**(c) G0 는 Φ_enc 를 배제하지 못한다.** G0 는 G1-native 라 Φ_enc 를 우회한다. "자세가 정적으로 유지됨"은
Φ_enc 가 **정지 config 에서만** 적절함을 보이지, 이탈 전 구간에서 적절함을 보이지 않는다.

**(d) 게인:** 스케일 배선 버그는 없다(action_scale 은 SONIC 의 G1 스케일을 G1 공간에서 적용하고, 그다음
IGRIS kp/kd 가 IGRIS 공간에서 적용된다 — 이중적용 아님). 그러나 잔여 G1↔IGRIS PD 불일치는 실재하며
동역학/PD 갭의 일부다.

**결론:** 관측 오염(Φ_enc)과 동역학/PD 갭은 같은 균형 이탈 구간에서 같은 낙상 서명을 낳으므로, **현재 증거로는
어느 쪽이 지배적인지 판별할 수 없다.** S3 를 "obs 는 깨끗하다"는 가정 위에 설계하면 오염된 obs 위에 LoRA 를
얹는 위험이 있다.

## 4. S3 착수 전 권고 — 저비용 판별 실험

두 원인을 분리하는 싼 실험을 S3 확정 **전에** 먼저 돌린다. 이미 기록된 `s2_standing.npz`(균형 이탈 구간 포함)를
재사용한다.

- **방법 A (측정):** 이탈 구간의 IGRIS 실제 관절궤적을 Φ_enc 로 G1 proprio 로 투영한 값과, 코덱 forward 의
  해석적 역(또는 페어에서 얻은 참 G1 대응)의 편차를 ankle-roll/waist 채널에서 정량화(잔차 bound). 잔차가 작으면
  → 동역학/PD 갭이 지배 → S3 로.
- **방법 B (ablate):** ankle-roll/waist proprio 채널을 default 로 고정하거나(freeze) 관측 노이즈를 넓혀
  게이트를 재실행. 생존이 유의미하게 늘면 → Φ_enc 가 큰 기여자 → **먼저 Φ_enc 를 개선**.

분기:
- **Φ_enc 가 큰 기여자이면** — LoRA(~100–150 GPU-h)보다 싸게, waist/shoulder/ankle-roll 에 대해 forward
  코덱처럼 **닫힌형 역**(closed-form inverse)을 도입해 Φ_enc 를 업그레이드한 뒤 게이트 재측정.
- **잔여 갭이 동역학이면** — 그때 S3 디코더 LoRA 로 균형 반사만 IGRIS 동역학에 적응.

## 5. 사다리 위치

- **S0 — done.** 플래너 래핑(학습 0). student_130 으로 IGRIS-C 가 실제로 걷는다(`s0_walk.json`: 20 s 에 7 m, 낙상 0).
- **S2 — done.** zero-shot SONIC 트래커 측정: **자세는 붙잡지만 균형은 못 버틴다**(~4 s 붕괴). 갭 = 동역학/PD +
  미배제 Φ_enc(ankle-roll/waist 저-R²) co-cause, 현 증거로 분리 불가.
- **S3 — 디코더 LoRA (~100–150 GPU-h).** 단, **obs 가 깨끗하다는 가정이 아니라 §4 판별 실험 결과에 따라
  스코프**한다. Φ_enc 가 큰 기여자로 판명되면 S3 전에 Φ_enc(닫힌형 역) 를 먼저 고치는 편이 싸다.
