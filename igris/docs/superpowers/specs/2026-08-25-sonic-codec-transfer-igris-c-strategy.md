# SONIC·kplanner "코덱" 연구 분석 및 GR00T-WBC → IGRIS-C 이식 전략

- 날짜: 2026-08-25
- 상태: 분석/전략 초안 (구현 전). 사용자 질문: "SONIC-X2 두 연구를 분석해 GR00T-WholeBodyControl 을
  sim_local 의 IGRIS-C 로, **학습을 최대한 하지 않고 코덱으로** 구현할 수 있는가."
- 읽은 1차 자료 (전문): ① `sonic-agibot-x2.github.io` 포트 보고서 PDF, ② `…/kplanner/` 논문 PDF,
  ③ `…/sonic-transfer/` 논문 PDF (①·② 가 참조하는 트래커 쪽 코덱 논문 — 사용자가 준 두 링크의 "코덱"
  실체는 ②+③), ④ Any2Any arXiv 2605.23733, ⑤ SONIC arXiv 2511.07820 v4, ⑥ MotionBricks arXiv 2604.24833,
  ⑦ HF `tinkerbuggy/sonic-x2` 산출물(`*.phi.json`, any2any 학습 yaml, QUICKSTART), ⑧ 공개 리포
  `meetsitaram/sonic-x2`(MuJoCo 평가 스크립트·배포 튜닝 yaml), ⑨ 로컬 `GR00T-WholeBodyControl/docs`
  (new_embodiments, planner_onnx, observation_config, motion_reference, motionbricks motion_representation),
  ⑩ HF `nvidia/GEAR-SONIC/observation_config.yaml`.

---

## 0. 결론 먼저

| 질문 | 답 |
|---|---|
| "코덱"이 뭔가 | **얼린(frozen) G1 모델을 감싸는 닫힌형(analytic) 관절공간 사상 Φ** — 관절별 아핀 `q_tgt = a·q_g1 + b` + 루트 보폭/높이 아핀 + 의도(속도) 스케일. 네트워크가 아니라 계수표(`phi.json`). ② 는 이를 **플래너(MotionBricks)** 에, ③ 은 **트래커(SONIC)** 에 씌운다. |
| 학습 0 으로 되는 것 | **플래너 이식(②)** — 얼린 G1 MotionBricks + Φ 만으로 X2 에서 네이티브 플래너보다 나은 폐루프 안정성(회복 스텝 {1,2,3,4} vs 6 / 18–36). 트래커는 *타깃 로봇의 기존 트래커* 를 그대로 둔다. IGRIS-C 에는 이미 GMT 트래커(`student_130.onnx`)가 sim_local 에서 돌고 있으므로 **이 경로가 우리의 학습 0 경로**다. |
| 학습 0 으로 안 되는 것 | **트래커 이식(③)**. Φ 만 씌운 zero-shot SONIC 은 X2(관절 1:1 대응 로봇)에서도 200 clip 생존 75 % vs 네이티브 98 % — "코덱은 기하를 풀지 동역학은 못 푼다". 디코더 LoRA(0.25 % 파라미터, **135 GPU-h**, 8×H100 하룻밤)가 필요. Any2Any 도 동일 결론(~90 GPU-h). |
| ① 포트 보고서의 위치 | 코덱 아님. X2 용 SONIC 을 **처음부터 재학습**(~500 GPU-h, 8×H200)한 기록. 가치는 sim-to-sim 버그 분류(6D 회전 flatten 순서·토크나이저 레이아웃·발 콜라이더 불일치)와 핸드오프 프로토콜 — 우리 sim_local 브릿지에 그대로 적용할 체크리스트. |
| G1 ↔ IGRIS-C | X2 는 "G1 을 본떠 설계"된 자매 임바디먼트(34-bone 트리 동일, 29↔29 이름 대응). IGRIS-C 는 **손목 3×2 가 없고**(23 = 29 − 6), 키·다리 길이가 다르며 골반 높이 0.89 m(G1 0.79 m), 질량 1.6×. 기준 모델을 **pelvis-base URDF(`igris_c_rcv_hand_pelvis.urdf`, 2026-08-25 전환)** 로 잡으면 루트·트리 위상이 G1 과 같고(골반→다리, 골반→허리→몸통→팔), 남는 구조 차이는 허리 체인 순서·축 부호 반전과 손목 순서뿐. Any2Any 의 SONIC2H1(19 DoF: 손목·허리 roll/pitch·발목 roll 전부 없음, 1.80 m)이 성공했으므로 **격차는 검증된 범위 안**이다. 다만 ②·③ 이 말하는 "sibling" 전제는 깨지므로 아핀 계수는 페어 코퍼스에서 다시 맞춰야 한다 (도구는 이미 있음: 같은 AMASS/SOMA 클립을 GMR 로 G1·IGRIS-C 양쪽에 리타게팅). |
| 권장 전략 | **S0 → S1 → (S2/S3)** 사다리. S0: 얼린 G1 플래너 + Φ + FK → 기존 GMT 트래커(학습 0). S1: 페어 코퍼스로 아핀 재적합 + 83k 잔차 헤드(분 단위). S2: SONIC 코덱 zero-shot 측정(학습 0, 단 Isaac Lab IGRIS-C env 필요). S3: 디코더 LoRA(~100–150 GPU-h; 4090 1장이면 1–2 주, 클라우드 8-GPU 면 하룻밤). **재학습(①)은 하지 않는다.** |

---

## 1. 연구 5편의 정확한 위치 — 무엇을 얼리고 무엇을 학습했나

| 논문 | 얼린 것 | 학습한 것 | 비용 | 핵심 결과 | 우리에게 |
|---|---|---|---|---|---|
| ① SONIC-X2 포트 (Opus·Chekuri 외) | 없음 | X2 SONIC 전체(from scratch, 2 라운드) | ~300 + ~500 GPU-h, 8×H200 | 3 종 sim-to-sim 버그, 1.6→0.20 s 핸드오프, 5° RMS 디지털트윈 | 버그 체크리스트·게이트 설계 |
| ② kplanner (Chekuri·Rose·Fable) | G1 MotionBricks 3 모델(2M step) | 없음(S0) → 83k 잔차 헤드(S1) | **0** → ~6 GPU-h(5090) | zero-shot 이 네이티브 두 플래너를 폐루프에서 이김; offline 지표는 반예측적 | **우리 S0/S1 의 설계도** |
| ③ sonic-transfer (Chekuri·Fable) | GEAR-SONIC 전부(인코더·FSQ·운동학 디코더·동역학 디코더 본체) | 동역학 디코더 LoRA r16 (245.7k) + 새 critic | 135 GPU-h (8×H100 하룻밤) | OOD 69.0 % vs 네이티브 59.0 %; zero-shot 생존 75 %; 손목 정보 병목 | **우리 S2/S3 의 설계도** |
| ④ Any2Any (LimX) | 소스 트래커 본체 | 정렬 Φ=J·D⁻¹·S + LoRA(actor·critic, ~5 %) | ~90 GPU-h (4×A100 22.5 h) | SONIC→Oli/Luna/**H1(19 DoF)** 성공, 실기 배포 | 손목 없는 타깃도 됨을 증명 |
| ⑤ SONIC (NVIDIA) | — | 42M 정책, 21k GPU-h | — | 범용 토큰(FSQ) 인터페이스 | 얼릴 플랫폼 |
| ⑥ MotionBricks | — | VQ-VAE/root/pose, 32 GPU × 2M step | ~10,000 H100-h | qpos 36 컨텍스트 4 → 64 프레임 플랜 | 얼릴 플래너 |

### 1.1 ① 포트 보고서 — 코덱이 아니라 재학습, 그러나 버그 목록이 자산

- 학습: "reference-tracking RL on the upstream Sonic-family architecture, **no changes to the network, reward, or loop**". BONES-SEED 2,550 clip 을 SOMA 로 X2 에 리타게팅. 8×H200, 16,384 env/rank, ~475 GPU-h (라운드 2). 라운드 1(~300 GPU-h)은 배포 불가.
- Bridge 1 (IsaacLab→MuJoCo) 을 막은 세 버그 — **전부 물리 튜닝처럼 보였지만 관측/인코딩 버그**:
  1. **발 콜라이더 불일치** (학습 URDF mesh 발 vs 배포 MJCF sphere 발). 트레이너를 배포 쪽으로 "경화"해 재현(A3 행: progress 1.00→0.49). 해결 = 자산 일치 + 2k iter 파인튠.
  2. **6D 회전 flatten 순서** (학습 row-major vs 배포 column-major). 같은 스칼라·다른 위치라 RMS/최대치 비교기가 통과. 한 줄 수정으로 **재학습 없이** 2.22 s→12.24 s 생존, yaw 오차 179.9°→8.8°.
  3. **토크나이저 레이아웃 어댑터** (ONNX 는 프레임별 interleave `[cmd_t | ori_t]` 스택, 런타임은 grouped `[all cmd | all ori]`; 어댑터가 역방향). 각 부품은 0.5 µrad 로 검증됐는데 합성이 틀림. ONNX export 가 상수 폴딩으로 어댑터 가정을 굽기 때문에 **코드 변경 후 재-export 필수**.
- 교훈(우리 sim_local 게이트에 그대로 채택): 얼린 레퍼런스 덤프에 대한 **원소별 위치 비교**; 배포 쪽을 부드럽게 하기보다 트레이너를 배포 조건으로 경화해 재현; 4 분류 (bug / physics-divergence / handoff / tuning).
- Bridge 2: 벤더 MC 와 이중 발행 whir → 20 Hz 영속 클라이언트 모드 에스컬레이터, 위치만 lerp 하고 강성은 수렴 시점에 스냅, 정적 홀드는 높은 강성. 출력 LPF 8 Hz(상체 부드러움 우선이면 5 Hz), 안전 클램프 0.30→0.80 rad(0.30 은 손목·어깨 yaw 를 상시 클램프하고 있었음 — 로그는 클램프 후 값을 안 찍어 못 봄).

### 1.2 ② kplanner — 얼린 플래너 + 닫힌형 래핑 + 폐루프 선택

- 전제: 플래너는 **운동학**(관절 레퍼런스·루트 궤적)만 내므로 임바디먼트 격차는 "리타게팅" 문제이고, 하류 트래커가 실현 가능 다양체로의 **사영** 역할을 한다 → 얼린 플래너는 아핀 래핑만으로 자매 로봇을 구동.
- 계약: 입력 `context_mujoco_qpos [1,4,36]`(4 프레임, **미래 방향** — 데몬이 서빙 중인 플랜의 다음 4 프레임) + 속도 의도 4-벡터 → 64 프레임(30 fps) 플랜, 그중 **16 프레임만 서빙 후 재계획**(이를 무시한 평가 하네스는 없는 결함을 만들어냈다 — 48 프레임 소비 시 벌어진 다리·전방 기울임 등 4 결함이 전부 하네스 인공물).
- S0 래핑(학습 0): `PhiEncode: qpos_x2(38) → qpos_g1(36)` 컨텍스트, `PhiDecode` 는 64 프레임 플랜에 역사상. 팔 = 리타게팅 캘리브레이션 아핀(R²≈1, 좌표계 변경 수준), 다리·허리 = 60 페어 클립 경험적 아핀(R² 0.11–0.89, **이 잔차가 S1 헤드의 예산**), 손목 = 이름·부호 스왑, 루트 = xy 보폭 **0.8235** 배·높이 아핀(`z = 0.8109·g1 + 0.0509`)·헤딩 통과, 의도 = 선속도 **1/0.8235** 배(0.4 m/s 명령→0.31 실현으로 발견 — 재구성 지표는 못 잡음). 세 단계가 하나의 ONNX 그래프로 융합돼 데몬·로봇 스택 무변경.
- 모드 라우팅 함정: 상속받은 클립 라이브러리 모드 라벨이 틀려("locomotion" 이 idle 변종) 초기 결과 전부가 idle 템플릿으로 걸음 → **클립 라이브러리는 운동학으로 라벨링**.
- S1 잔차 헤드 사다리(모두 zero-init, 4-프레임 토큰 단위 손실): 선형 40k → 윈도 MLP 817k(**폐루프 실패**: 7.5 Hz 윈도 경계 불연속) → temporal conv 852k(**낙상**: 9 프레임 수용장 > 4 프레임 컨텍스트, 유한차분 속도 특징이 코어 노이즈 증폭) → **프레임별 MLP 83k(승자)**: 위치만·디코더 쪽만·다리+허리, 높이 채널 마스크, 강도 ×0.5 → 회복 스텝 {1,2,1}.
- **높이 부유(float) 규약**: 래핑된 레퍼런스는 지면보다 +1.8 cm 떠 있는데, 이를 1.3 mm 로 "고치면" 회복 스텝 3 배. 트래커는 그 부유를 규약으로 의존 → **레퍼런스 규약은 하중 지지 요소, 정확도로 고치지 말 것**. FK 절대 기하 감사는 게이트에 반드시 포함(XYZW/WXYZ 스크램블이 정량 게이트·조작자 감각 테스트를 통과하고 FK 감사에서만 잡힘).
- 템플릿 주입: 조작자 녹화 걸음-시작 템플릿(저크로 선별)을 라이브러리 모드 17/18 로 추가, 정지 검출 라우터 → 학습 0 으로 첫 걸음 급가속 수정. 라이브러리는 코어가 이미 표현 가능한 행동의 제어면이지 새 행동 합성 수단이 아님(크라우치 깊이는 코퍼스 바닥에서 포화).
- 전제 조건(명시): 동일 34-bone 트리·표현 폭(414/413), 이름 수준 29↔29 대응(머리 2 관절은 하류 오버레이), qpos 폭 차이(36 vs 38)는 무가중 변환기에만 존재. **"missing joints, sign flips, half ROM" 인 사내 로봇에서는 래핑이 버거울 것**이라고 스스로 명시 — IGRIS-C 가 정확히 이 부류(손목 없음).

### 1.3 ③ sonic-transfer — 얼린 트래커 + 닫힌형 코덱 + 디코더 LoRA

- 얼림 경계: 인코더 3 개, FSQ, 운동학 디코더(D_r), 동역학 디코더(D_c) 본체 전부 비트 동일. 학습 = **D_c 의 7 개 Gemm 에 LoRA r16(245.7k = 0.25 %)** + 새 X2-native critic(critic 관측에 Φ 가 못 사상하는 카르테시안 항이 있어 fresh). PPO, 소스와 동일 보상·DR·관측. 데이터 = X2 129k 코퍼스(50 fps, 발 고정판)를 코덱 통과.
- 코덱(`phi.json`, format `any2any-phi/1`): 관절별 `x2 = a·g1 + b`(rad), 행동은 **절대 관절 목표 공간**에서 사상 — 각 쪽의 `default + scale·a` 를 거침. 예: elbow `a=1.12, b=−1.38`(부호·오프셋 규약 차), wrist 는 roll↔yaw 이름 스왑(`a=−1`), head 2 관절은 `a=0`(소스에 없음). 런타임에는 계수가 그래프에 구워져 사이드카 불필요.
- 왜 LoRA 가 *안쪽*인가(② 와 반대): 플래너 오차는 하류 트래커가 흡수하므로 출력 쪽 보정이 충분·안전. 트래커는 안전망이 없고 불일치가 **동역학적**(약한 발목의 보정량은 자세·접촉·속도에 의존 — 디코더 은닉 특징에만 있는 정보) → 폐루프에서, 디코더 안에서 학습해야 함.
- 결과: zero-shot(코덱만) — 서고 걷고 춤추며 쉬운 클립 관절 오차는 네이티브보다 낮음(6.1° vs 8.6°)이나 200 clip 생존 **75 % vs 98 %**, 실패는 깊은 굴곡·단일 지지에서 골반 침하(액추에이터 격차). 적응 후 — novel500 동률(96.2 vs 96.4), hard300 72.3 vs 70.0, **PHUMA OOD 69.0 vs 59.0**, MuJoCo 생존 90.7 vs 87.4.
- 학습 곡선: OOD 성공률은 +2.7 pt/1k iter 로 오르다 정점 후 4 게이트 연속 하락(69.0→64.4) — **콘솔 보상은 못 봄**, 게이트된 OOD 평가만 봄 → 2 연속 하락 시 정지, 정점 선택. 이중 심판(IsaacLab strict + MuJoCo 생존) 둘 다 통과해야 배포 후보.
- 두 경계: (a) **임바디먼트 바닥** — 모든 X2 모델이 OOD 평균 오차 41–43 mm 에 수렴(G1 네이티브 32 mm), 학습이 커버리지는 옮겨도 바닥은 못 옮김(발목·허리 토크 ½ + 리타게팅 보상). (b) **정보 병목** — 손목 roll 은 보상에 안 보여 인코더/FSQ 가 전달 안 함(레퍼런스 0.5 rad 섭동 → 명령 통과율 팔꿈치 73 %, 손목 11 %). 어떤 하류 적응도 복구 불가 → 배포는 손목 고정. **IGRIS-C 는 정책 손목이 없으므로 이 병목이 오히려 무관.**
- 재현 실패 보고: 저자들의 PHUMA 97.0 % 를 자기 프로토콜에선 82.8 % 로만 재현 → 모든 비교는 내부 동일 조건.

### 1.4 ④ Any2Any — 정렬의 일반형과 "손목 없는 타깃" 증거

- 정렬 Φ_r = J_r·D_r⁻¹·S_r (식 5). S_r ∈ {0,1}^{T×N_r} 산란행렬(타깃 관절→소스 배치; 소스에만 있는 관절은 0 행 = **zero-pad**, 타깃에만 있는 관절은 버림), D_r 힙 경사축 디커플링 블록 `[[cos α, 0],[∓sin α, 1]]`(식 3), J_r 폐쇄사슬 야코비안. 관측(레퍼런스·관절·행동 이력)은 `q̃ = Φ q`, 행동은 `a = Φ⁺ ã`, Φ⁺Φ = I(공유 관절).
- 동역학 적응: `W' = W + BA`(식 9). SONIC 소스일 때 **동역학 디코더 + critic 에 LoRA, FSQ·인코더 얼림**. 4×A100 ≈ 22.5 h. 정렬 없는 full-FT < 정렬 있는 full-FT ≈ LoRA(5.26 % 파라미터, 학습비 3.07 vs 4.48).
- **SONIC2H1**(19 DoF, 1.80 m, 47 kg: 손목 0·허리 1·발목 roll 0) 성공, SONIC2OLI 실기 배포(걷기·달리기·회전·댄스, 90 GPU-h). → IGRIS-C(23 DoF, 손목만 없음)는 H1 보다 G1 에 훨씬 가깝다.

### 1.5 ⑤ SONIC — 얼릴 플랫폼의 정확한 수식·규약

- MDP, PPO. 상태 `s_t = (s^p_t, s^g_t)`. 고유수용 `s^p_t = (q_t, q̇_t, ω_t, g_t, a_{t−1})_{t−9:t}`(로봇 로컬 프레임, 6D 회전). 행동 = PD 목표 관절각. 보상 = 추종(루트·링크 포즈/속도·EE) + 페널티(Table S3).
- 인코더 3: E_r(로봇 관절 pos/vel, F_r=10, Δt=0.1 s), E_h(SMPL 3D 관절, Δt=0.02 s), E_m(현재 프레임 머리·손 키포인트 + 하체 로봇 모션). 전부 MLP [2048,1024,512,512]. **FSQ 32 레벨 × 32 차원 × 2 토큰 = 64-dim 범용 토큰 z**. 디코더 D_c(z, s^p) → a (MLP [4096×2, 2048×2, 1024×2, 512×2], 가우시안 29), D_r(z) → ĝ_r (보조). 손실 (1)–(4):
  `L = L_ppo + L_recon + L_token + L_cycle`,
  `L_recon = Σ_k ‖D_r(z_k) − g_r‖²`, `L_token = ‖z_r−z_h‖²+‖z_r−z_m‖²+‖z_m−z_h‖²`, `L_cycle = ‖E_r(D_r(z_h)) − z_r‖²`. PPO 는 인코더·FSQ·D_c(+critic), 보조 손실은 인코더·D_r 갱신. FSQ straight-through.
- **배포 관측 레이아웃**(HF `observation_config.yaml`, 총 436 = 64 + 12 + 116 + 116 + 116 + 12): `token_state(64)`, 이후 4 프레임 이력의 `base_ang_vel(3)`, `joint_pos(29)`, `joint_vel(29)`, `last_actions(29)`, `gravity_dir(3)` (이름은 `10frame` 이지만 합이 4 프레임 = 배포 4 프레임 이력). 인코더 g1 모드 입력 = `encoder_mode_4(4)` + `motion_joint_positions_10frame_step5(290)` + `motion_joint_velocities_10frame_step5(290)` + `motion_anchor_orientation_10frame_step5(60)` → **로봇 모션 레퍼런스는 관절 pos/vel 10 프레임(0.1 s 간격) + 앵커 6D 회전 10 프레임뿐**(바디 위치 없음). X2 재학습판은 10 프레임 이력(proprio 990 + tokenizer 680 = 1670).
- 관절 순서: IsaacLab 순서(폭 우선: LHP, RHP, WY, LHR, RHR, WR, LHY, RHY, WP, LK, RK, LSP, RSP, LAP, RAP, LSR, RSR, LAR, RAR, LSY, RSY, LE, RE, LWR, RWR, LWP, RWP, LWY, RWY — `phi.json` defaults 배열 순서로 확인) vs MuJoCo 트리 순서(L 다리 6, R 다리 6, 허리 3, L 팔 7, R 팔 7). 두 순서의 변환이 ① 의 "토크나이저 레이아웃" 급 함정.
- 배포: 50 Hz 정책, 500 Hz 명령, 10 Hz 플래너, 헤딩 정렬(시작 시 IMU yaw 로 레퍼런스 회전), 정지 시 `Kp=0, Kd=8`. 토큰 전용 스트리밍 프로토콜(외부에서 z 를 직접 주입) 존재.

### 1.6 ⑥ MotionBricks — 얼릴 플래너의 표현·계약

- 표현: 프레임당 418 = 전역 루트 5(xyz + heading cos/sin) + 로컬 루트 4(각속도 1, xz 속도 2, 높이 1) + **바디 409**(ric_data 99 = 33 비루트 관절 위치−루트 xz; global_rot 204 = 34 관절 6D; local_vel 102; foot_contacts 4). **G1Skeleton34** = 29 힌지 + pelvis + 발끝 더미 2 + hand_roll 더미 2. 모션 공간 Y-up/Z-forward, MuJoCo Z-up/X-forward. 헤딩 정준화 없음(학습 시 무작위 회전).
- 토크나이저: 4 프레임/토큰, 멀티헤드 VQ(8 헤드, code_dim 256), 루트/포즈 분리 인코딩, 12–64 프레임 in-betweening. 루트 모델(4-start/4-end 제약), 포즈 모델(150M), 디코더. 2M step, 32 GPU.
- ONNX 계약(planner_onnx.md): 입력 `context_mujoco_qpos[1,4,36]`, `target_vel`, `mode(int)`, `movement_direction[1,3]`, `facing_direction[1,3]`, `height`, (+ `random_seed`, `has_specific_target`, `specific_target_positions[1,4,3]`, `specific_target_headings[1,4]`, `allowed_pred_num_tokens[1,11]`); 출력 `mujoco_qpos[1,N,36]`, `num_pred_frames`. 모드 0–26(idle/slowWalk/walk/run/squat/kneel/crawl/boxing/style walks). 30 Hz 출력 → 50 Hz 리샘플(pos 선형·quat slerp·속도 유한차분), 새 플랜 8 프레임 크로스페이드, 컨텍스트는 로봇 상태가 아니라 **현재 플래너 모션**에서 look-ahead 2 프레임부터 4 샘플.
- 로컬 체크포인트: `motionbricks/out/{vqvae,root,pose}/version_1` 은 LFS 포인터만(68 K) — `python download_from_hf.py`(planner_sonic.onnx 774 MB 포함) 미실행 상태. `gear_sonic_deploy/policy/` 도 yaml 만 있음.

---

## 2. "코덱"의 레벨별 정의와 필요한 수식

기호: 소스 G1 관절 `q^s ∈ ℝ^29`, 타깃 IGRIS-C 정책 관절 `q^t ∈ ℝ^23`, MuJoCo qpos = `[p_root(3), quat_wxyz(4), q]`.

### 2.1 Level A — 관절공간 코덱 Φ (닫힌형, 학습 0)

1. 대응 π: 타깃 관절 j → 소스 관절 π(j) (이름 수준). 산란행렬 `S ∈ {0,1}^{29×23}`, `S_{π(j),j}=1`.
2. 관절별 아핀 (② §6, ③ §4.1, `phi.json` 규약): `q^t_j = a_j·q^s_{π(j)} + b_j`. 인코드 `q^s_{π(j)} = (q^t_j − b_j)/a_j`. 소스에만 있는 관절(손목 6)은 인코드 시 **소스 기본값(0)으로 zero-pad**, 디코드 시 버림(④ 식 4 의 `Φ⁺ = SᵀD`).
3. 계수 적합: 프레임 정확 페어 코퍼스 `{(q^s_k, q^t_k)}` 에서 관절별 최소제곱. ②: 팔 R²≈1(캘리브레이션과 일치), 다리·허리 R² 0.11–0.89 → 잔차는 헤드 예산. 게이트: 팔 RMSE, 보정 저크, **무릎 분기 플립 검출**(821 clip 자동 발견).
4. 속도: `q̇^t = a·q̇^s`. 6D 앵커 회전·중력·각속도: 프레임 규약이 같으면 통과(축 부호 검증 필수).
5. 힙 축이 경사면 D(④ 식 3), 폐쇄사슬이면 J(④ 식 5). IGRIS-C 는 직교 직렬로 알려져 있어 D=J=I 예상 — 3 절에서 확인.

### 2.2 Level B — 루트/의도 코덱

- 보폭: `p^t_xy = s·p^s_xy`, `s = L^t_leg / L^s_leg` 로 초기화 후 페어 루트 궤적으로 재적합(② 는 0.8235). 높이: `z^t = α·z^s + β`(② `0.8109·g1+0.0509`, **부유 규약은 보존**). 헤딩 통과, 마지막 컨텍스트 프레임에 앵커.
- 의도: 명령 선속도 `v^s = v^t / s`(인코드), 각속도 통과. 방향 스모크 테스트(0.4 m/s 명령→실현 속도)로 검증.

### 2.3 Level C — 플래너 래핑 (② S0/S1)

```
IGRIS-C 상태/플랜 4 프레임 ─Φ_enc(A+B)─► G1 qpos[4,36] ─► frozen MotionBricks ─► G1 qpos[64,36]
      ─Φ_dec(A+B) + h_θ(잔차, 선택)─► IGRIS-C qpos[64, 7+29] (골반 루트 = base_link, 손목 6 = keyframe 기본) ─30→50 Hz─►
      FK(igris_c_v2_pelvis.xml) ─► GMR 페이로드 (dof_pos 23, dof_vel, keybody_pos_local 14, root_pos/rot/vel/angvel;
      앵커 = 트래커 규약: student_130 → Link_Waist_Yaw(torso 치환), pelvis 학생 → base_link) ─► igris_c_gmt_public(ros2) ─► LowCmd
```

- 잔차 헤드 `h_θ`(② S1 승자): 프레임별 MLP 83k, 입력 = 해당 프레임 G1 포즈(위치만, 속도 없음), 출력 = 다리·허리 관절 보정(높이 채널 마스크), 강도 ×0.5, zero-init. 손실은 4-프레임 청크 단위, 24–64 프레임 가변 세그먼트 샘플링. **선택은 오직 폐루프**(회복 스텝·테이프·FK 감사).
- 서빙: 64 중 첫 16 프레임만 소비 후 재계획, 8 프레임 크로스페이드 — 평가 하네스도 이 케이던스를 복제해야 함.

### 2.4 Level D — 트래커 코덱 (③/④ T1/T2)

- 관측: `s^p_t` 의 `q, q̇, a_{t−1}` 를 Φ 로 G1 배치에 산란(손목 슬롯 = G1 기본값·0 속도·0 행동), `ω, g` 통과. 레퍼런스 `g_r` = Φ_enc 된 관절 pos/vel 10 프레임 + 앵커 6D 10 프레임.
- 행동 (`phi.json` "absolute joint-target space"): `tgt^s = d^s + c^s ⊙ ã` (G1 default·action_scale) → `tgt^t_j = a_j·tgt^s_{π(j)} + b_j` → `a_j = (tgt^t_j − d^t_j)/c^t_j`. 손목 행동 버림. 클립 20, 배포 시 손목 고정.
- LoRA: D_c 의 7 Gemm 에 `W' = W + B A`, r=16, α=16, zero-init B. critic 은 타깃-native 로 새로 학습. 소스와 동일 보상·DR·관측. 이력 길이(4 vs 10)는 체크포인트에 따라 맞춤.
- zero-shot(T1) = LoRA 비활성 상태 그 자체("배치 패리티 3.3e-06") → **학습 0 측정치**로 먼저 확보.

### 2.5 Level E — SONIC 범용 토큰(FSQ) 자체를 코덱으로 쓰는 경우

- z(64) 는 임바디먼트-불변 *명령* 인터페이스(VLA 가 z 를 예측, VR 3-point 는 E_m, SMPL/영상/텍스트는 E_h). 이를 IGRIS-C 에서 쓰려면 D_c 가 IGRIS-C 용이어야 하므로 **Level D(S3) 가 전제**. 대안: 얼린 `E_h/E_m → FSQ → D_r`(운동학 디코더)로 G1 관절 레퍼런스를 복원한 뒤 Level A/C 로 IGRIS-C 트래커에 넘기는 "토큰→운동학→우리 트래커" 경로 — 학습 0 이지만 D_r 은 관절 pos/vel 10 프레임만 복원(루트 궤적 없음)이라 텔레옵 상체·제자리 동작에 한정. 릴리스 ONNX 는 D_c(`g1_dyn`)만 export 돼 있고 D_r(`g1_kin`)은 어떤 export 경로에서도 나오지 않는다(`gear_sonic/eval_agent_trl.py:502-533` 전부 `decoder_name="g1_dyn"`). `gear_sonic/utils/inference_helpers.py:344` 디코더 단독 exporter 에 `g1_kin` 을 지정해 `sonic_release/last.pt` 에서 직접 뽑아야 한다(출력 = `command_multi_future_nonflat` + `motion_anchor_ori_b_mf_nonflat`, `gear_sonic/config/actor_critic/decoders/g1_kin_mf_mlp.yaml`).

---

## 3. G1 ↔ IGRIS-C 형태·구동 관계 (파일에서 읽은 수치)

**기준 모델 = pelvis-base URDF + RCV hand** (`igris_c_description_public/urdf/igris_c_rcv_hand_pelvis.urdf`, 2026-08-25 전환,
설계 `docs/superpowers/specs/2026-08-25-igris-c-pelvis-base-model-design.md`, 생성기 `retargeting/tools/build_pelvis_model.py`).
같은 xacro(`base_type=pelvis, parallel=false, end_effector=none`)에서 나온 `igris_c_rcv_hand_ctrl.urdf`(컨트롤러)·`sim_local/igris_c_v2_rcv_hand.xml`(MuJoCo)과
관절 원점·축·한계·질량이 동일하므로 아래 수치는 세 파일에 공통이다. 리타게팅·FK 용 MJCF 는 `retargeting/GMR/assets/robros_igris_c_v2_pelvis/igris_c_v2_pelvis.xml`
(루트 `base_link` = 골반, 배포 이름 `Joint_*/Link_*`, 손·목 용접 → 29 dof, 34 바디). 기타 근거: `igris_c_gmt_public/include/core/types.hpp`,
`igris_c_gmt_public/config/{obs,action}.yaml`, `retargeting/g1_urdf/g1_29dof_with_hand.xml`, `igris_c_wbt/igris_c_wbt/assets/igris_c.py`,
`GR00T-WholeBodyControl/gear_sonic/envs/env_utils/joint_utils.py`.

- pelvis URDF 실측: 143 링크 / 142 관절(회전 37 = 몸 31 + RCV hand 6 `l/r_hand_dof_joint_{cmc,mcp_thumb,mcp}`, 고정 103), 루트 `base_link` → 항등 `base_joint` → `pelvis`, 총질량 57.753 kg(손 링크 질량 0.001 placeholder), 메시 경로 `package://igris_c_description/...`.
- pelvis MJCF 실측: 29 힌지 = 정책 23 + 손목 6, 34 바디(`base_link, Link_Waist_{Pitch,Roll,Yaw}, Link_Shoulder_*, Link_Elbow_*, Link_Wrist_{Yaw,Roll,Pitch}_*, Left/Right_Hand, Link_Neck_{Yaw,Pitch}, Link_Hip_*, Link_Knee_*, Link_Ankle_*`), keyframe `init` 골반 z **0.8926**(q_default, 발 최저 geom z≈0), 손목 roll 기본 ±0.5236. `tests/test_pelvis_model.py` 가 트리·관절 집합·발 높이·사지 프레임(torso 모델 대비 4 mm 이내)을 고정.

### 3.1 트리 구조 — pelvis-base 기준에서는 G1 과 같은 위상, 허리만 반대

| | IGRIS-C pelvis-base (기준) | G1 | 비고 |
|---|---|---|---|
| 부유 루트 | **`base_link` ≡ `pelvis`**(8.12 kg) | `pelvis`(3.81 kg) | 일치 → MotionBricks/SONIC 의 골반 루트 qpos 가 `base_link` 에 직접 대응 |
| 다리 부착 | 골반 직결 (`Link_Hip_Pitch_*` 의 부모 = `base_link`) | 골반 직결 | 일치 |
| 허리 3-DoF | 골반 →**WP**(축 `0 −1 0`) → `Link_Waist_Pitch` →**WR**(`−1 0 0`) → `Link_Waist_Roll` →**WY**(`0 0 −1`) → `Link_Waist_Yaw` = 몸통(12.97 kg) | 골반 →**WY**(`+z`) →**WR**(`+x`) →**WP**(`+y`) → `torso_link` | **순서 반대 + 축 3개 모두 부호 반전** |
| 팔·목 부착 | 몸통(`Link_Waist_Yaw`) | `torso_link` | 일치 |

- 허리 사상(정확형): 골반→몸통 회전이 IGRIS-C 는 `R = R_y(−q_WP)·R_x(−q_WR)·R_z(−q_WY)`, G1 은 `R = R_z(q_WY)·R_x(q_WR)·R_y(q_WP)`. 같은 물리 회전을 주려면 Euler 재분해가 필요하지만 허리각이 작아(|q| ≤ 0.3 rad) 1차에서는 **`a ≈ −1, b ≈ 0` 세 관절 모두** 이고, 잔차(순서 효과)는 페어 코퍼스 아핀·S1 헤드가 흡수한다. 부호는 배포 SDK 규약과 같다(`README`: "허리 관절 부호는 torso 모델과 동일(검증)").
- 옛 torso-root 모델(`robros_igris_c_v2`, `student_126/130` 학습 기준)과의 바디 대응: 옛 `base_link`(몸통) ≡ 새 **`Link_Waist_Yaw`**, 옛 `Link_Waist_Pitch`(골반부) ≡ 새 **`base_link`**. 사지 `Link_*` 는 이름·프레임 동일(4 mm 이내). 이 치환은 S0 에서 `student_130` 에 페이로드를 줄 때 반드시 적용해야 한다(3.6, 4.1).
- 컨트롤러 바이너리는 33-링크 ctrl URDF 에만 동작하므로 pelvis URDF 는 **리타게팅·FK·학습 env 기준**이지 컨트롤러 입력이 아니다.

### 3.2 관절 대응 (23 ↔ 29): 이름 수준 1:1, 정책에서 손목 6 만 제외(물리 손목은 존재)

```
IGRIS-C 23 (몸통 BFS): LSP RSP WY | LSR RSR WR | LSY RSY WP | LEP REP | LHP RHP | LHR RHR | LHY RHY | LKP RKP | LAP RAP | LAR RAR
G1  IsaacLab 29 (골반 BFS): LHP RHP WY | LHR RHR WR | LHY RHY WP | LKP RKP | LSP RSP | LAP RAP | LSR RSR | LAR RAR | LSY RSY | LEP REP | LWR RWR | LWP RWP | LWY RWY
G1  MuJoCo 29 (트리):     L다리 6 (HP HR HY K AP AR) | R다리 6 | WY WR WP | L팔 7 (SP SR SY E WR WP WY) | R팔 7
IGRIS-C pelvis MJCF 29:   WP WR WY | L팔 7 (SP SR SY EP WY WR WP) | R팔 7 | L다리 6 (HP HR HY KP AP AR) | R다리 6
```

| IGRIS-C | 축 / 범위(rad, URDF) | G1 대응 | 축 / 범위 | 부호·오프셋 판단 |
|---|---|---|---|---|
| hip pitch | `0 1 0` [−2.06, 0.52], 기본 −0.2 | hip_pitch | `0 1 0` [−2.53, 2.88], 기본 −0.1 | 동일 규약 예상, a≈1 |
| hip roll / yaw | `1 0 0` / `0 0 1` | 동일 | 동일 | a≈1 |
| knee | `0 1 0` [0, 2.29], 기본 0.3 | knee | `0 1 0` [−0.09, 2.88], 기본 0.3 | a≈1 |
| ankle pitch / roll | 동축(coincident), [−0.70, 0.70] / ±0.35 | 동일 | [−0.87, 0.52] / ±0.26 | a≈1; 배포 소프트 한계는 `action.yaml`(±0.62/±0.34~0.37) |
| waist P/R/Y | 골반→WP→WR→WY, 축 `0 −1 0`/`−1 0 0`/`0 0 −1`, [−0.87, 0.29] / ±0.31 / ±1.57 | waist Y/R/P | 골반→WY→WR→WP, 축 `+z/+x/+y`, ±2.62 / ±0.52 / ±0.52 | **a ≈ −1 ×3**, 순서 반대(3.1); 최종값은 페어 적합 |
| shoulder P/R/Y | `0 1 0` [−3.14, 1.05] / `1 0 0` L[−0.17, 3.14] / ±1.57 | 동일 | [−3.09, 2.67] / L[−1.59, 2.25] / ±2.62 | a≈1, 기본값 오프셋 b (IGRIS 0.13/±0.13) |
| **elbow** | `0 1 0` **[−2.09, 0]**, 기본 −0.3 | elbow | **[−1.05, 2.09]**, 기본 0 | **a ≈ −1**(굴곡 부호 반대) — X2 도 elbow 가 `a=1.12, b=−1.38` 로 가장 큰 오프셋 |
| wrist Y→R→P (물리 존재, **정책 밖**) | `0 0 1` ±1.57 / `1 0 0` L[−1.22, 0.87] / `0 1 0` ±0.70, MJCF keyframe roll ±0.52 | wrist R→P→Y | ±1.97 / ±1.61 / ±1.61 | 순서가 다름(X2 와 같은 yaw↔roll 스왑 케이스). 23-정책에서는 인코드 zero-pad(G1 기본 0)·디코드 버림, 실기 kp 30/kd 3 홀드. S3 에서 29-정책으로 확장할 때만 아핀+스왑 |
| neck Y/P (정책 밖) | — | (G1 없음) | — | 하류 오버레이(② 의 X2 head 처리와 동일) |

### 3.3 기하 비율 (영자세 FK)

| 항목 | IGRIS-C | G1 | 비 |
|---|---:|---:|---:|
| 골반 높이(기립, q_default) | **0.893** (pelvis MJCF keyframe; sim_local 실측 0.883–0.889) | **0.792** | **1.127** |
| 힙 축→발바닥 (허벅지+정강이+발목 스택) | 0.343+0.340+0.071 = **0.754** | 0.341+0.300+0.018+0.035 = **0.693** | **1.088** |
| 허벅지 / 정강이 | 0.343 / 0.340 | 0.341 / 0.300 | 1.01 / 1.13 |
| 발목→발바닥 | 0.071 | 0.035 | 2.03 |
| 발 길이×폭 | 0.20×0.07 | 0.18×0.07 | 1.11 / 1.00 |
| 힙 폭 | 0.179 | 0.129 | 1.39 |
| 어깨 폭 | 0.342 | 0.200 | 1.71 |
| 상완 / 전완 | 0.197 / **0.290** | 0.193 / 0.184 | 1.02 / **1.57** |
| 골반→어깨 Δz | 0.332 | 0.292 | 1.14 |
| 손목 중심(골반 기준, 영자세) / 손 원점 | (−0.05, ±0.166, −0.155) / (−0.05, ±0.177, −0.179) | — | — |
| 총 질량 | 57.75 (pelvis URDF; MuJoCo 손 포함 59.8) | 36.2 | **1.60** |

(수치는 pelvis URDF 영자세 FK 로 재계산 — ctrl URDF 와 동일; 골반 높이는 pelvis MJCF keyframe 0.8926.) → 루트 코덱 초기값: 보폭 `s_xy ≈ 1.09~1.12`, 높이 `z^t ≈ 1.127·z^s`(0.8926/0.792; 부유 규약 보존, 페어 루트 궤적으로 재적합). 루트가 양쪽 다 골반이라 **루트 아핀은 골반↔골반 직접 적합**이다(몸통 오프셋 불필요). 팔은 전완 1.57× 라 손 위치 매칭이 팔꿈치 각을 바꾼다(③ 의 "리타게팅 바닥" 성분) — 관절 아핀은 팔꿈치에서 R² 가 가장 낮을 것.

### 3.4 구동·동역학 — IGRIS-C 가 전 관절에서 더 강하다 (X2 와 반대 방향)

| 관절 | IGRIS-C 토크(관절공간) | G1 | 비 | 비/질량비(1.6) |
|---|---:|---:|---:|---:|
| hip pitch / knee | 150 / 150 | 88 / 139 | 1.7 / 1.08 | 1.07 / 0.68 |
| hip roll | 120 | 88 | 1.36 | 0.85 |
| ankle pitch / roll (병렬 환산) | 163 / 149 | 50 / 50 | 3.3 / 3.0 | 2.0 / 1.9 |
| waist roll / pitch (병렬 환산) | 217 / 120 | 50 / 50 | 4.3 / 2.4 | 2.7 / 1.5 |
| shoulder / elbow | 60 | 25 | 2.4 | 1.5 |

- ③ 의 임바디먼트 바닥 원인이 "발목·허리 토크 ½" 였는데 IGRIS-C 는 **발목·허리 권한이 G1 의 2~3 배(질량 보정 후)** → 동역학 격차의 방향이 유리. 단 무릎은 질량 대비 0.68 배 → 깊은 굴곡(스쿼트·무릎꿇기)에서 바닥이 생길 후보.
- 병렬 링크(허리·발목·손목 5 군)는 정책·Isaac 모델에서 직렬화돼 있고 하위 컨트롤러가 변환(`kinematic_modes: PJS ×5`) → Any2Any 의 Oli 와 같은 경우("J_r 미사용"). 백래시 관절(±0.005~0.01 rad)은 MuJoCo 에만 있음.
- 배포 PD(23 순서): 팔·허리yaw·힙yaw 60.76/4.30, 허리 R/P 100/5.5, 힙P·무릎 118.4/15.1, 힙R 122.1/10.4, 발목 55/9. `action_scale 0.25` 전 관절, `q_des = q_default + 0.25·a`. 300 Hz 제어 / 50 Hz 정책. SONIC G1 배포 kp: 다리 150~200, 발목 40, 허리 250, 어깨 100, 팔꿈치 40, 손목 20 — **두 로봇 모두 정책 행동 → 절대 목표각 → PD** 이므로 행동 코덱은 2.4 절 식 그대로.

### 3.5 Any2Any 벤치마크 안에서의 위치

| | LimX Oli (SONIC2OLI, 실기 성공) | **IGRIS-C** | Unitree H1 (SONIC2H1 성공) |
|---|---|---|---|
| DoF (다리/팔/허리/머리) | 31 (12/14/3/2) | 31 모터 (12/14/3/2) — 정책 23 (손목 제외) | 19 (10/8/1/0) |
| 키 / 질량 | 1.65 m / 55 kg | ~1.5 m(골반 0.89) / 58 kg | 1.80 m / 47 kg |
| 힙 경사 | 25°(D_r 필요) | 직교(D_r = I) | 직교 |
| 폐쇄사슬 | 있음(하위에서 해소) | 있음(하위에서 해소) | 없음 |

IGRIS-C 는 **모터 구성·질량이 Oli 와 거의 같고 힙은 G1 처럼 직교** — Any2Any 가 이미 성공한 두 사례 사이에 있다. ②·③ 의 "sibling" 전제(29↔29, 34-bone 동일)는 깨지지만, Any2Any 가 그 일반형(S 산란 + zero-pad)을 검증했다.

### 3.6 IGRIS-C 에 이미 있는 트래커 (S0 의 "네이티브 트래커")

| | Robros `student_130.onnx` (sim_local 가동 중) | 우리 `igris_c_wbt` (BeyondMimic 포팅, Isaac Lab 3.0) |
|---|---|---|
| 관측 | 1601 = 20-스텝 이력 ×(q 23, q̇ 23, g 3, ω 3, a 23) + **현재 프레임** 레퍼런스(관절 pos/vel 23+23, 앵커 z 1, 앵커 6D 6, **14 키바디 로컬 위치 42**, 앵커 선/각속도 3+3) | 학생 = 동일 계약; 교사 46+3+6+3+3+23+23+23 |
| 레퍼런스 미래 프레임 | **없음**(단일 프레임) — SONIC 의 10 프레임 look-ahead 와 다름 | 동일 |
| 기준 모델 | **torso-root 모델 + USD limit** 으로 학습 → 앵커 `base_link` = 몸통, `motion_body_pos` 14 바디 중 `base_link` 도 몸통 | 현재 torso 모델; **다음 학습은 pelvis URDF 기준 env** (pelvis 설계 스펙 '남기는 것') |
| 학습 데이터 | Robros(불명, 텔레옵+AMASS 추정) | `box_pickup` 1 clip → AMASS 혼합 예정 |
| 상태 | 텔레옵 기립 100 s+, box_pickup 재생 OK(스텝 없음은 레퍼런스 탓) | Isaac 생존 100 %이나 **sim_local 붕괴 = 지연 취약(100 ms 지연 시 0 %)** → `*-Delay-v0` 재학습 진행 중 |

S0 의 하류 트래커는 우선 `student_130` — 단 pelvis 모델 FK 결과를 **torso 규약으로 치환**해 줘야 한다: 앵커 = `Link_Waist_Yaw` 포즈(옛 `base_link`), `keybody_pos_local` 은 그 프레임 기준, 바디 이름 `base_link`←`Link_Waist_Yaw`, `Link_Waist_Pitch`←`base_link`(나머지 12 바디 이름 동일). pelvis 기준으로 재학습한 학생이 나오면 치환 없이 `base_link` 직결. **선결 확인**: 걷는 운동학 레퍼런스(AMASS 보행 clip 을 `gmr_pkl_pub.py` 로 발행)를 sim_local 에서 실제로 걷는지 — 이게 안 되면 S0 의 병목은 코덱이 아니라 트래커이고, 그때는 `igris_c_wbt` Delay-v0 학생(AMASS 보행 세그먼트 포함 재학습)이 대체한다.

### 3.7 페어 코퍼스 — 이미 만들 수 있다

- 같은 SMPL-X/SOMA 소스를 GMR 로 **IGRIS-C pelvis 모델**(`robros_igris_c_v2_pelvis`, 루트 `base_link`=골반 ← 사람 pelvis(pos w 100, z+0.24), `Link_Waist_Yaw` ← spine3, human_scale 0.78/0.81, 15 IK 타깃; 도구 기본값 전환 완료, 출력 `retargeted_pelvis/`)와 **G1**(`g1_29dof_with_hand`, human_scale 0.9/0.8, `--restarts 16` 필수)에 리타게팅하면 프레임 정확 페어가 나온다. pelvis 산출물은 아직 SONIC A001 + AMASS 1 clip 만 검증됐고 전량(13,412) 재실행은 미실행 → Φ 적합용 60 clip 은 `run_full_retarget.sh`(SUBSETS 제한)로 먼저 뽑는다. 옛 torso 산출물(`retargeted/`)은 루트·허리 바디 의미가 달라 페어에 섞지 않는다. ② 는 팔 아핀에 60 clip, 헤드에 33k 페어 프레임(≈31k clip 게이트 후)을 썼다.
- 페어 게이트(② §7): 팔 RMSE, 보정 저크, **무릎 분기 플립 검출**(G1 은 첫 프레임 팔꿈치 분기 함정이 이미 알려짐 — `retargeting/README.md`).
- 양쪽 pkl 규약 차이: AMASS pkl `root_rot` **xyzw**, G1 산출 `dof_pos (T,43)` = 29+손 14. 파서 하나로 통일(함정 #8).

---

## 4. 전략 — 학습 최소화 사다리

원칙: (a) 얼린 G1 자산(MotionBricks·SONIC)은 절대 재학습하지 않는다. (b) 각 단(rung)은 **폐루프 게이트**로만 승격한다. (c) 상위 단은 하위 단이 막혔을 때만 오른다.

| 단 | 학습 | 무엇 | 얻는 것 | 예상 공수 |
|---|---|---|---|---|
| **S0** | **0** | 얼린 G1 MotionBricks + Φ(관절·루트·의도) + FK → GMR 페이로드 → `student_130` (sim_local) | GR00T-WBC 의 **인터랙티브 플래너 제어**(게임패드/키보드: idle·walk·run·크라우치·스타일 보행·스쿼트·복싱 모드 0–26) | 엔지니어링 1~2 주, GPU 0 |
| **S1** | 분 단위 (83k 파라미터) | 페어 코퍼스 아핀 재적합 + 프레임별 잔차 헤드(다리·허리, z 마스크, ×0.5) | S0 의 다리 잔차·스탠스 흔들림 개선 | 3~5 일, GPU < 1 h |
| **S2** | **0** (측정) | 얼린 GEAR-SONIC(인코더+FSQ+D_c ONNX) + 트래커 코덱 Φ (관측·행동) → IGRIS-C MuJoCo 하네스 | zero-shot 생존률·관절 오차 = S3 의 필요성·코덱 정합성 판정. ③ 의 X2 가 75 % 였으니 IGRIS-C 는 그 이하 예상 | 3~5 일, GPU 0 |
| **S3** | LoRA ~100–150 GPU-h | GR00T-WBC Isaac Lab(2.3.2) 에 IGRIS-C 임바디먼트 추가 + `Any2Any` 식 액터(Φ 코덱 + D_c LoRA r16 + 새 critic) | **SONIC 범용 토큰 인터페이스**(VR 3-point 텔레옵 E_m, SMPL/영상/텍스트 E_h, VLA 토큰) 를 IGRIS-C 에서 | 2~3 주 + 4090 1 장 4~7 일 또는 8-GPU 1 박 |
| ~~S4~~ | 500 GPU-h | ① 방식 from-scratch 재학습 | — | **하지 않음** |

목표별 종착점: "GR00T-WBC 를 IGRIS-C 에서 돌린다" 가 **플래너 기반 전신 제어**를 뜻하면 S0/S1 로 끝(학습 0). **SONIC 토큰(VLA·텔레옵) 인터페이스**까지 뜻하면 S3 가 불가피하다 — X2(③)·LimX(④) 모두 이 지점에서 LoRA 를 썼고, 코덱만으로 트래커를 넘긴 사례는 없다.

### 4.1 S0 상세

```
[10 Hz]  플래너 스레드: ctx = 서빙 중 플랜의 (now+2 프레임)부터 30 Hz 4 샘플 (IGRIS-C 골반-루트 qpos 7+23)
         ─Φ_enc─► G1 qpos[1,4,36] + mode/target_vel/dirs(의도 v/s) ─► planner_sonic.onnx (V2, 11 입력)
         ─► G1 qpos[N,36][:num_pred_frames] ─Φ_dec─► IGRIS-C qpos[N,30] ─30→50 Hz 리샘플(quat slerp)─►
         8 프레임 크로스페이드로 서빙 버퍼 교체 (16 프레임 소비 후 재계획; 모드/헤딩/속도 변경 시 즉시)
[50 Hz]  서빙 프레임 ─► igris_c_v2_pelvis.xml mj_forward ─► 앵커 포즈(base_link 또는 Link_Waist_Yaw), 14 키바디 로컬 위치, dof_vel·루트 속도(유한차분, 8 Hz LPF 는 수신측)
         ─► GMR 페이로드(JSON) ─► /gmr/teleop/retarget_frame ─► igris_c_gmt_public(ros2) ─► LowCmd
```

- 구현 위치: `sim_local/tools/planner_bridge.py`(신규, `gmr_frame_pub.py` 의 페이로드 조립 재사용) + `retargeting/tools/phi_fit.py`(페어 코퍼스 → `phi_igris.json`). 플래너 루프의 **파이썬 참조 구현**은 상류에 있다: `motionbricks/motionbricks/motion_backbone/demo/full_agent.py:30` `full_navigation_agent`(`get_context_mujoco_qpos :517`, 정준화 `:523/:563`, `get_next_frame :503`) + `motionbricks/scripts/interactive_demo_g1.py`(torch 체크포인트로 MuJoCo 데모) — 우리 브릿지는 이 루프를 ONNX(`planner_sonic.onnx`, HF `nvidia/GEAR-SONIC`)로 바꾸고 Φ 를 양끝에 끼운다. C++ 데몬은 TensorRT 전용(`g1_deploy_onnx_ref.cpp:2416`)이라 재사용하지 않는다. MotionBricks torch 체크포인트가 필요하면 HF 가 아니라 **`git lfs pull --include="motionbricks/out/**"`**(vqvae 273 MB, root 391 MB, pose 1.6 GB, `G1-clip.ckpt` 7.5 MB; `motionbricks/README.md:97-113`). 플래너(774 MB, 포즈 모델 150M)는 Orin TensorRT 에서 ~12 ms — 호스트 4090 에서 ONNX Runtime CUDA EP 로 돌리고 CPU 지연은 측정 후 판단(10 Hz 재계획이라 < 100 ms 면 됨). 스레드 수 고정(함정 #13).
- Φ 초기값(측정 전): 관절 a=1,b=0 (elbow a=−1), 손목 zero-pad, `s_xy=1.10`, `z=1.124·z_g1`, 의도 `v_g1 = v/1.10`. 페어 60 clip 적합 후 교체.
- 게이트: G0 운동학 재생(물리 없음) — 관절 한계 위반 0, FK 발 높이 부유 측정(② 기준 +1~2 cm 허용), 발 관통 0. G1 폐루프(sim_local) — idle 60 s 생존, slowWalk 0.3 m/s·walk 0.5 m/s 각 60 s 생존, 회복 스텝(계획에 없는 접촉) 집계, 명령 속도 대비 실현 속도(0.8 이상), 제자리 회전. G2 테이프 — 조작자 입력 녹화 재생 비교.
- 알려진 한계(② 그대로): 제자리 회전 미끄러짐, 고속 모드는 코어·트래커 커버리지 밖, 크라우치 깊이 코퍼스 바닥.

### 4.2 S1 상세

- 데이터: 3.7 의 페어 코퍼스(보행 위주 ≥ 30k 프레임). 손실은 4-프레임 청크·24–64 프레임 세그먼트. 헤드 = 프레임별 MLP(입력 G1 포즈 29, 출력 다리 12 + 허리 3 보정), zero-init, export 시 z 마스크·강도 0.5 버퍼.
- 승격 규칙: S0 게이트 수치보다 나빠지면 폐기. offline MAE 는 기록만.

### 4.3 S2 상세 (S3 의 사전 측정)

- 자산: `download_from_hf.py`(`model_encoder.onnx` 50 MB, `model_decoder.onnx` 41 MB, `observation_config.yaml`; v1.1 은 heading-normalized 라 별도). 관측 436(4 프레임 이력) 빌더 + g1 모드 인코더 입력(4+290+290+60) 빌더를 파이썬으로 작성 — `meetsitaram/sonic-x2/scripts/eval_x2_mujoco_onnx.py`(공개) 가 X2 판 템플릿(1670 = 680+990, interleave 레이아웃 주석 포함).
- 코덱: 관측 Φ_enc(q, q̇, a_prev 를 G1 IsaacLab 순서로 산란; 손목 슬롯 = 0), 행동 Φ_dec(2.4 절 절대 목표각 사상; G1 default/scale 은 `phi.json` 의 `defaults.g1`/`action_scales.g1` 값 그대로 사용 가능).
- 레퍼런스: 페어 G1 리타게팅(관절 pos/vel 10 프레임 @0.1 s + 앵커 6D) 을 직접 넣는다 — 이 경우 IGRIS-C 쪽 Φ_enc 없이 "G1 레퍼런스를 IGRIS-C 몸으로 추종" 이 되므로 코덱 검증이 가장 깨끗하다.
- 하네스: `igris_c_v2_pelvis.xml`(골반 루트, 29 dof — 손목 6 은 홀드) + 배포 PD + `action_clip 20`, 1e-6 급 ONNX↔torch 패리티는 생략(ONNX 만 사용). 지표: 200 clip 생존률, 관절 오차, 골반 침하 위치(깊은 굴곡·단일 지지). **상류에는 SONIC 정책을 MuJoCo 에서 파이썬으로 굴리는 스크립트가 없다**(`gear_sonic/scripts/run_sim_loop.py` 는 DDS 브릿지만 띄우고 추론은 C++ 배포 바이너리가 함) → 하네스는 직접 작성하되 6D 앵커 회전은 **row-major `[R00,R01,R10,R11,R20,R21]`**(`g1_deploy_onnx_ref.cpp:678-683`), IsaacLab↔MuJoCo 29 관절 표는 `gear_sonic_deploy/.../include/policy_parameters.hpp:100-103` 를 그대로 옮긴다.
- 판정: 생존 ≥ 50 % 이면 S3 가 ③ 과 같은 궤적을 탈 가능성 높음; ≤ 20 % 이면 코덱(부호·순서) 버그부터 의심(원소별 패리티).

### 4.4 S3 상세

- 환경: `env_isaaclab_2.3.2`(gear_sonic import 확인됨) — `docs/source/user_guide/new_embodiments.md` 7 단계: URDF = `igris_c_rcv_hand_pelvis.urdf`(`package://` 메시 경로 해소, 손 질량 0.001 보강 또는 손 용접; 기존 `igris_c.usd` 는 torso 루트라 재사용 불가), MJCF = `igris_c_v2_pelvis.xml`(29 dof = 정책 23 + 손목 6, 손·목 용접 — G1 과 dof 수가 같아 손목을 행동에 넣는 29-정책 옵션도 열리지만 배포 계약은 23 이므로 기본은 손목 고정), `anchor_body: base_link`(= 골반, G1 `pelvis` 와 의미 일치), `robots/igris_c.py`(Isaac↔MuJoCo 순서 매핑, 액추에이터 kp/kd/effort — 3.4 표, action scale 은 G1 템플릿 `g1.py:371` 처럼 `0.25·effort/stiffness`), `modular_tracking_env_cfg.py:998` `robot_mapping` 에 키 추가(기본 `robot.type="g1"` 은 dict 에 없어 반드시 명시), `order_converter.py`, exp yaml(`robot.type: igris_c`, 14 `body_names` 를 IGRIS-C 링크명으로 오버라이드, `anchor_body: base_link`).
- 데이터: GMR pkl → SONIC PKL 변환기. 로더(`gear_sonic/utils/motion_lib/motion_lib_base.py:364` joblib)는 관절각을 **`dof` 가 아니라 `pose_aa`(T, 바디 수, 3, MuJoCo 바디 순서 축-각)** 에서 읽는다(`:1337/:1771/:1835`; `dof` 는 손 DoF 가 있을 때만 `:2133`) → 1-DoF 힌지마다 `축 × 각` 으로 `pose_aa` 를 생성, 루트는 `root_trans_offset`+`root_rot`(wxyz). `fps` 없으면 30 으로 간주(`:1777`). `smpl_joints` 는 SOMA 경로 산출 재사용. 미러 `_M.pkl` 생성. 참고 변환기 `gear_sonic/data_process/convert_soma_csv_to_motion_lib.py:8`.
- 액터: 업스트림에 `Any2AnyG1ActorModule` 은 **없다**(X2 포크 비공개) → 직접 구현: 얼린 G1 릴리스 `sonic_release/last.pt` 로드 → Φ 코덱 모듈(관측 산란·행동 역사상) → D_c 7 Gemm 에 LoRA(r16, α16, zero-init B) → critic 은 IGRIS-C-native 새로 학습. `running_mean_std: false`(코덱은 물리 단위). 학습 yaml 은 HF `sonic_x2_any2any_t2*.yaml` 을 본으로(인코더 샘플 확률 g1 1.0/teleop 0/smpl 0 — 코덱은 g1 모드 토크나이저 입력만 사상).
- 스케줄: breadth(적응 샘플러) → polish(균일 0.5 + 큐레이션 뱅크 0.1) ; 500 iter 마다 OOD 게이트, 2 연속 하락 시 정지·정점 선택. 이중 심판 = Isaac strict + sim_local MuJoCo 생존.
- 컴퓨트: X2 는 8×H100·12288 env/GPU; 4090 24 GB 는 2048~4096 env → Any2Any 의 90 GPU-h(A100) 환산 4~7 일. 클라우드 8-GPU 면 하룻밤.

---

## 5. 함정 체크리스트 (논문에서 그대로 옮김)

| # | 함정 | 출처 | 우리 대응 |
|---|---|---|---|
| 1 | 6D 회전 flatten 순서(row-major vs column-major) | ① §4.3 | 원소별 위치 비교 게이트 |
| 2 | 토크나이저 interleave vs grouped 레이아웃, ONNX 상수 폴딩 | ① §4.4 | 코드 변경마다 재-export + 150-tick 액션 패리티 < 2e-6 |
| 3 | 학습/배포 발 콜라이더 불일치 | ① §4.2 | igris_c MJCF/URDF 콜라이더 감사(rcv_hand_ctrl vs isaacsim 자산) |
| 4 | 플랜 64 프레임을 다 소비하는 평가 하네스 | ② §6 | 16 프레임 서빙 케이던스 복제 |
| 5 | 레퍼런스 높이 부유를 "고치는" 것 | ② §8 | 부유 보존, FK 감사로 절대 기하만 확인 |
| 6 | offline 지표로 헤드/설정 선택 | ② §7–8, ③ §6 | 회복 스텝·테이프·OOD 게이트로만 승격 |
| 7 | 클립 라이브러리 모드 라벨 상속 | ② §6 | 운동학으로 재라벨 |
| 8 | XYZW/WXYZ 혼용, fps 라벨 vs 실제 | ② §9 | 우리 AMASS pkl 은 **xyzw**, 텔레옵 pkl 은 wxyz·92.5 Hz(기존 메모리) — 파서 1 개로 통일 |
| 9 | 보상에 안 보이는 관절(손목) 표류 | ③ §8 | IGRIS-C 정책 손목 없음 → 해당 없음; 목·손은 오버레이 |
| 10 | 허리 토크 한계를 학습에서 거짓으로 둠(36 vs 실제 24 Nm) | HF any2any yaml | igris 토크 한계를 env 에 정직하게 |
| 11 | `+resume` 이 LoRA 그래디언트를 0 으로(옵티마이저 상태 복원 버그) | HF bigrun yaml | `+checkpoint` 만 사용 |
| 12 | 안전 클램프가 상시 관절을 잡고 있는데 로그는 못 봄 | ① §5.4 | 클램프 후 값 로깅 |
| 13 | 정책 추론 스레드 폭주로 제어 루프 붕괴 | sim_local README | `SetIntraOpNumThreads(1)` |
| 14 | 행동 지연(100 ms)에 취약한 트래커 | igris_c_wbt README (4290238) | S0 트래커가 지연 무작위화 학생이어야 함; 플래너 브릿지는 정책 루프와 분리(별도 프로세스) |
| 15 | 학습 코퍼스에 없는 행동을 라이브러리 주입으로 "합성"하려는 시도 | ② §9 | 템플릿은 스타일 선택·걸음 시작 수정까지만 |
| 16 | torso 모델 ↔ pelvis 모델의 바디 이름 의미 전환(`base_link` 가 몸통↔골반, `Link_Waist_Pitch` 가 골반↔허리 1단) | pelvis 설계 스펙 | 페이로드 조립 시 트래커 학습 모델 규약으로 명시 치환; 옛 `retargeted/` 와 새 `retargeted_pelvis/` 혼용 금지 |

---

## 6. 게이트 정의 (승격은 이것으로만)

| 게이트 | 대상 | 측정 | 통과 기준(초안) |
|---|---|---|---|
| G-P 패리티 | 코덱·관측 빌더 | 얼린 레퍼런스 프레임에 대한 **원소별** 위치 비교, ONNX 150-tick 액션 편차 | 원소별 일치, 편차 < 2e-6 rad (③ 기준) |
| G-K 운동학 | Φ_dec 출력(플랜) | 관절 한계 위반, FK 발 높이(부유·관통), 저크, 무릎 분기 | 위반 0, 관통 0, 부유 +1~2 cm 유지 |
| G-C 폐루프 | sim_local 전체 스택 | 생존 시간, 회복 스텝(계획 외 접촉), 골반 z 추적, 명령 vs 실현 속도 | 각 모드 60 s 생존, 회복 스텝 ≤ 네이티브 기준, 속도비 ≥ 0.8 |
| G-T 테이프 | 조작자 입력 녹화 | 동일 입력 재생 시 추가 스텝 수, 낙상 | S0 대비 비악화 |
| G-O OOD (S3) | 트래커 | 학습 밖 클립 셋(PHUMA 급) 성공률, 500 iter 마다 | 2 연속 하락 시 정지, 정점 선택 |
| G-D 이중 심판 (S3) | 트래커 후보 | Isaac strict + sim_local MuJoCo 생존 | 둘 다 통과 |

## 7. 즉시 실행 순서 (S0 착수)

1. `python GR00T-WholeBodyControl/download_from_hf.py` — 플래너 ONNX(V2, 774 MB)·SONIC ONNX·obs yaml 확보(현재 LFS 포인터만 있음).
2. **트래커 선결 확인**: AMASS 보행 clip(QC 통과) 을 `sim_local/tools/gmr_pkl_pub.py` 로 발행해 `student_130` 이 sim_local 에서 걷는지. 못 걸으면 S0 의 병목은 트래커 → `igris_c_wbt` Delay-v0 + AMASS 보행 세그먼트 학생을 먼저.
3. 페어 코퍼스 60 clip(보행·회전·스쿼트 위주): 같은 SOMA/AMASS 소스 → `soma_to_gmr.py --robot g1_29dof_with_hand --restarts 16` + **pelvis 모델 재리타게팅**(`run_full_retarget.sh` SUBSETS 제한 → `retargeted_pelvis/`) → `phi_fit.py`(관절 아핀·골반↔골반 루트 스케일·허리 부호(예상 −1) 측정, 무릎 분기 게이트) → `phi_igris.json`.
4. `planner_bridge.py`: 4.1 파이프라인. 첫 목표 = idle 모드에서 60 s 기립(G-C), 다음 slowWalk 0.3.
5. G-K/G-C 결과로 S1 필요 여부 판단. S2 는 S0 와 병행 가능(독립 하네스).

---

## 부록 A. GR00T-WBC 코드 포인터 (루트 `GR00T-WholeBodyControl/`)

| 대상 | 위치 |
|---|---|
| 범용 토큰 모듈(인코더·FSQ·디코더를 ModuleDict 로 보유) | `gear_sonic/trl/modules/universal_token_modules.py:33` `UniversalTokenModule`; encoders `:257`, decoders `:331`; FSQ 키 `:76-78`, 인스턴스 `:235`, `token_dim :243`, `token_total_dim :249` |
| FSQ 릴리스 값 | `gear_sonic/config/actor_critic/universal_token/all_mlp_v1.yaml:37-39` (`num_fsq_levels 32`, `fsq_level_list 32`, `max_num_tokens 2` → 64) ; 양자화기 `vector_quantize_pytorch.FSQ` (`config/actor_critic/quantizers/fsq.yaml`) |
| 인코더/디코더 정의 yaml | `config/actor_critic/encoders/{g1_mf_mlp,teleop_mlp,smpl_mlp,soma_mlp}.yaml`, `decoders/g1_dyn_mlp.yaml`(token_flattened+proprioception→action), `decoders/g1_kin_mf_mlp.yaml`(token→미래 관절/앵커 6D) |
| ONNX export | `gear_sonic/utils/inference_helpers.py:64/:204/:344`; 드라이버 `gear_sonic/eval_agent_trl.py:481-533` (**g1_dyn 만**) |
| LoRA/any2any/phi | 상류에 없음(`ppo_trainer.py:21-23` 의 HF-TRL `peft_config` 통과만) |
| G1 로봇 템플릿 | `gear_sonic/envs/manager_env/robots/g1.py:28` 관절, `:61/:125` 순서 매핑, `:191` 매핑 dict, `:200` `ArticulationCfg`, 게인 유도 `:10-26`, action scale `:360/:371` ; H2 `robots/h2.py:27/:196/:206/:376` |
| robot_mapping / 변환기 | `gear_sonic/envs/manager_env/modular_tracking_env_cfg.py:998`(소비 `:1012-1018`); `gear_sonic/trl/utils/order_converter.py:16/:97/:179` |
| 모션 라이브러리 로더 | `gear_sonic/utils/motion_lib/motion_lib_base.py:364` (`pose_aa :1337`, `root_trans_offset :1763`, `fps :1777`, `smpl_joints :1352`, `dof :2133`), `load_motions_for_training :949` |
| MotionBricks 추론 | `motionbricks/motionbricks/motion_backbone/inference/motion_inference.py:13`(`predict :44`, 루트 `:195`, 포즈 토큰 `:244`, 디코드 `:319`); 플래너 에이전트 `demo/full_agent.py:30`; qpos 변환 `helper/mujoco_helper.py:131`; `G1Skeleton34` `motionlib/core/skeletons/g1.py:158`; 클립 라이브러리 `demo/clips.py:31/:129` |
| 배포 관측 레지스트리 | `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp:1704`; 6D 앵커 `:612`(row-major `:678-683`), 헤딩 6D `:699`; 관절 `:736/:815`; 토큰 `:1644`; 인코더 관측 `:2002` |
| 배포 플래너/스트림 | `include/localmotion_kplanner{,_onnx,_tensorrt}.hpp:236/:48/:50`(main 은 TensorRT 만 `:2416`); `include/input_interface/streamed_motion_merger.hpp:62`; 순서표 `include/policy_parameters.hpp:100-103` |
| MuJoCo sim2sim | `gear_sonic/utils/mujoco_sim/` + `wbc_configs/g1_29dof_sonic_model12.yaml`; `gear_sonic/scripts/run_sim_loop.py:36` — DDS 브릿지 HIL 전용, 파이썬 정책 롤아웃 없음 |

