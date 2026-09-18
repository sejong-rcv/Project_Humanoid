# any2any-igris-codec — G1 → IGRIS-C Kinematic Alignment (Any2Any 재현)

[Any2Any: Efficient Cross-Embodiment Transfer for Humanoid Whole-Body Tracking](https://arxiv.org/abs/2605.23733)
(LimX Dynamics, 2026) 의 **Kinematic Alignment 코덱** `Φ = J·D⁻¹·S` 를 Unitree G1(SONIC 정책 공간, 29 dof) ↔
IGRIS-C(pelvis-root, 29 dof) 쌍에 대해 재현하고, bones seed 페어 데이터셋으로 검증한 것.
**학습 0, 데이터 적합 0** — 모든 계수는 두 로봇의 MJCF/URDF 에서 유도된다. 의존성: numpy, scipy (mujoco 불필요).

```
codec/phi_g1_to_igris_exact_foot.json    ← 배포 코덱: 닫힌형 D + 엉덩이 폭 보정(stance=foot, ×1.0)   ← 권장
codec/phi_g1_to_igris_exact_foot1126.json ← 같은 것, 발 간격을 골반 높이 비 1.126 로 스케일
codec/phi_g1_to_igris_exact.json         ← 논문 그대로(hip roll 복사, 엉덩이 폭 보정 없음) — 모델워킹 발생
codec/phi_g1_to_igris_linear*.json       ← 논문 식 그대로의 선형 D (1차 근사)
codec/phi_g1_to_igris_S.json             ← 순열+부호+오프셋만 (D 없음, ablation)
codec/*_resid.json                       ← 진단용 (데이터 OLS 잔차, 미채택)
results/eval.md                          ← 평가표
docs/superpowers/specs/…design.md        ← 설계 문서
```

## 사용

```python
import numpy as np
from any2any_codec.codec import Codec
phi = Codec.load("codec/phi_g1_to_igris_exact_foot.json")   # stance="foot", stance_scale=1.0
# 발 간격을 더 넓히거나 좁히려면:  Codec("exact", stance="foot", stance_scale=1.1)  /  논문 그대로: stance="roll"
q_igris = phi.decode(q_g1)          # (T,29) G1 MuJoCo 순서 -> (T,29) IGRIS Newton-DFS 순서   (정책 출력 → 로봇)
q_g1    = phi.encode(q_igris)       # 역방향                                                   (로봇 관측 → 정책 입력)
qd_igris = phi.decode_vel(qd_g1); qd_g1 = phi.encode_vel(qd_igris)
pos, quat = phi.decode_root(root_pos_g1, root_quat_xyzw)     # 골반 높이 비 1.126 로 균일 스케일
q_igris = phi.clip_igris(q_igris)   # IGRIS 관절 한계로 클립
```

```bash
# G1 모션 pkl → IGRIS-C pkl (bones 스키마, local_body_pos 는 내장 FK 로 채움)
.venv/bin/python -m any2any_codec.convert --codec codec/phi_g1_to_igris_exact_foot.json in_g1.pkl out_igris.pkl
# 평가 재현 (pair_10 + 대규모 셋 held-out 200 clip, 잔차 적합용 300 clip)
.venv/bin/python -m any2any_codec.evaluate --big 200 --fit 300 --out results/eval
./run_tests.sh
```

관절 순서 — G1: `left_hip_pitch … right_wrist_yaw` (MuJoCo 트리, `robots.G1_JOINTS`).
IGRIS: `waist(P,R,Y), L arm 7, R arm 7, L leg 6, R leg 6` (Newton DFS, `robots.IGRIS_JOINTS`; MJCF `Joint_*` 이름은 `robots.IGRIS_MJCF_NAME`).

## 코덱 구성 (논문 §3.3.1 ↔ 이 인스턴스)

| 논문 | 여기서 | 값 (에셋에서 유도) |
|---|---|---|
| `S` sparse scattering | 29↔29 **signed** 순열. 손목은 G1 roll↔IGRIS yaw 교차 | IGRIS 허리 3축 −1, 손목 twist −1 |
| — (b) | 영자세 오프셋 | G1 팔꿈치 영자세 90° 굽음 → `elbow_igris = elbow_g1 − 1.551` |
| `D` hip decoupling `H=[[cos α,0],[∓sin α,1]]` | G1 shoulder-pitch 링크 x축 ±16.0° 기울기 → pitch→yaw 결합 (논문 H 꼴 그대로) ; G1 hip-roll 링크 y축 −10.0° 기울기 → roll/yaw 2D 회전 ; 팔꿈치 오프셋이 유도하는 손목 축 교차 | `linear`: 1차 행렬 / `exact`: 회전행렬 재합성(오일러 재추출, 분기는 선형해에 가까운 쪽) |
| `J` closed chain | 항등 (양쪽 직렬) | — |
| 루트 | 골반 높이 비 균일 스케일 | 0.8926/0.793 = 1.126 (데이터: xy 보폭비 1.124, z 비 1.133) |
| — (엉덩이 폭) | **stance 보정** `stance="foot"` | G1 엉덩이 폭 0.233 m vs IGRIS 0.179 m. hip roll 을 복사하면 발이 54 mm 모여 모델워킹이 됨 → hip roll 을 "골반 기준 발목 y 위치 = stance_scale × G1 값" 이 되게 닫힌형으로 재해석(`y = y_hip + w_y cos r − w_z sin r`), 발바닥 자세는 ankle pitch/roll 로 복원. encode 는 4회 고정점 반복으로 5e-5 rad 까지 가역 |

`exact` 모드는 몸통·상완·대퇴·하퇴·발·손 링크의 **회전이 두 로봇에서 정확히 일치**함을 테스트로 보장한다
(`tests/test_codec.py::test_exact_mode_matches_link_rotations`). `linear` 는 ±0.15 rad 범위에서 `exact` 와 0.03 rad 이내.

## 데이터셋 검증 결과 (`/DATA/dataset/bones/data`)

- IGRIS-C 는 **pelvis 기준** 리타게팅: 루트 `base_link`(=pelvis), 허리 체인·양 다리가 루트에서 분기, 루트 z 0.88~0.92 m,
  모델 `igris_c_rcv_hand_pelvis_fixed_hands.urdf`(목·손 용접 29 revolute, hand mount 는 옛 방향 `rpy π 0 0`).
- 내장 FK 가 데이터셋 `local_body_pos` 를 양 로봇 모두 **2 mm 이내** 로 재현 (`tests/test_fk.py`).

## 엉덩이 폭(stance) 보정 — 왜 필요한가

| | G1 GT | IGRIS: hip roll 복사(`exact`) | IGRIS: `exact+foot` ×1.0 | `exact+foot1126` | IGRIS IK GT |
|---|---|---|---|---|---|
| 발 좌우 간격 pair_10 | 298 mm | 244 | **300** | 337 | 228 |
| 발 좌우 간격 held-out | 314 mm | 258 | **315** | 354 | 242 |

hip roll 각을 그대로 옮기면 엉덩이 폭 차이만큼 발이 안쪽으로 모여 "모델워킹" 이 된다. `foot` 모드는 G1 정책이 학습한
지지 폭을 그대로 유지(×1.0)하고, `stance_scale` 로 조절할 수 있다. ankle 2 dof 로는 다리 yaw 가 큰 프레임에서 발의 yaw 성분까지는
못 되돌린다(최대 ~0.07 rad, 보행에선 무시 가능). 아래 MPJPE 는 IK GT(228 mm, 더 좁음) 기준이라 foot 모드가 조금 나빠 보이지만
그건 GT 의 발 간격 선택이 다른 것이지 코덱 품질 문제가 아니다.

## 평가 (`results/eval.md`)

pair_10 (2,053 frames) / held-out 200 clip (131k 셋에서 무작위, ≈240k frames). GT = soma-retargeter 가 같은 SMPL 모션을
IGRIS-C 로 IK 리타게팅한 관절각. MPJPE = 디코드 관절각의 FK 바디 위치 vs GT (루트 프레임, 34 바디).

| variant | joint RMSE | corr | MPJPE | legs | arms | feet L/R | limit viol |
|---|---|---|---|---|---|---|---|
| S (D 없음) | 0.190 / 0.233 | 0.86 / 0.81 | 45.0 / 51.5 | 36 / 44 | 63 / 69 | 69·75 / 92·92 | 21 / 26 % |
| linear (논문 D) | 0.199 / 0.238 | 0.86 / 0.81 | 44.0 / 50.2 | 33 / 40 | 63 / 70 | 64·65 / 81·82 | 25 / 28 % |
| **exact** | 0.209 / 0.245 | 0.85 / 0.81 | **44.2 / 49.7** | 33 / 39 | 63 / 69 | 64·65 / 79·81 | 25 / 29 % |
| **exact+foot** (배포) | 0.213 / 0.248 | 0.84 / 0.80 | 46.0 / 51.3 | 38 / 44 | 63 / 69 | 73·78 / 91·91 | 24 / 29 % |
| exact+resid (데이터 OLS) | 0.156 / 0.195 | — | 47.7 / 53.6 | 30 / 35 | 74 / 82 | 60·59 / 71·72 | 13 % |

(pair_10 / held-out). 읽는 법:

1. **D 의 효과는 다리에서 나타난다**: 발 위치 오차 S 92 mm → D 79–81 mm (held-out). 팔은 D 유무와 무관.
2. **허리·다리·손목은 구조 코덱으로 잘 맞는다** (RMSE 0.04–0.18 rad, corr 0.8–0.99, 손목 corr 0.93–0.99).
3. **팔(어깨·팔꿈치)은 GT 자체가 코덱과 다른 해를 갖는다**: IGRIS 전완 0.29 m vs G1 0.184 m (57 % 김) 이라
   IK 리타게터가 같은 손 목표를 맞추려고 IGRIS 팔꿈치를 평균 0.5 rad 더 굽힌다(데이터 기울기 0.63). 링크 *회전* 을
   보존하는 코덱(논문 방식)은 이걸 재현할 수 없고, 재현할 필요도 없다 — 논문에서도 타깃 로봇의 레퍼런스 모션은 따로
   리타게팅하며 코덱은 정책 I/O 정렬만 맡는다.
4. **잔차 아핀(데이터 적합)은 관절 RMSE 를 낮추지만 손 위치 오차를 키운다** (진폭을 평균 쪽으로 줄일 뿐) → 채택 안 함.
5. **limit 위반은 가동범위 차이**: IGRIS 어깨 yaw ±90°(G1 ±150°), 팔꿈치 과신전 불가(G1 은 +30°), 무릎 ≤131°(G1 165°).
   디코드 후 `clip_igris` 필수. 위반 프레임 대부분이 팔.
6. **루트**: xy 보폭비 1.124·z 비 1.133 이 골반 높이 비 1.126 과 일치(다리 길이 비 1.038 이 아님). 대신 IGRIS 다리가
   상대적으로 짧아 GT IGRIS 가 조금 더 웅크린다(z 회귀 기울기 1.09) — 무릎·엉덩이 잔차(+0.1/−0.06 rad)의 원인.
   URDF 기하로 유도한 `segment` 오프셋 변형(대퇴가 엉덩이 축보다 8.9° 뒤)도 시험했으나 개선 없음 → 기본값은 `frame`.

## 범위 밖

논문의 2단계(LoRA dynamics adaptation, Isaac Lab PPO) 와 실기/시뮬 폐루프 검증.
