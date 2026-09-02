# S3 — Any2Any LoRA 트래커 이식 (SONIC → IGRIS-C) 설계

**작성** 2026-08-27. **정본 근거**: 전략 `2026-08-25-sonic-codec-transfer-igris-c-strategy.md` §1.4(Any2Any 분석)·§2.4(Level D 트래커 코덱). **선행**: S2 갭리포트 `2026-08-26-s2-gap-report.md`(zero-shot=Any2Any T1, 자세유지·균형실패), S3 Phase1(코덱 닫힌형 역).

## 0. 목표

Any2Any(LimX) 방식을 **정본대로** 구현해 얼린 SONIC 트래커를 IGRIS-C 로 이식한다: 코덱 Φ + **디코더 LoRA + RL 파인튜닝**. S2 에서 측정한 균형 갭(동역학/PD + Φ_enc)을 LoRA 로 닫는다. 재료: 학습형 `sonic_release/last.pt`, GR00T-WBC gear_sonic 학습 프레임워크(Isaac Lab), 우리 코덱, 리타게팅 AMASS.

**성공 = IGRIS-C 가 LoRA 후 기립 균형 유지 + 레퍼런스 추종**(S2 는 4s 붕괴). 실패해도 S2 처럼 정량 측정+진단.

## 1. Any2Any 정본 매핑 (무엇을 그대로 따르나)

전략 §1.4/§2.4 에서 이미 분석한 레시피:

- **정렬 Φ_r = J_r·D_r⁻¹·S_r (식5)** — 배포 phi.json 은 **절대-타깃 아핀**으로 환원되며, 이는 **우리 코덱과 동형**:
  - 관측(obs): `q̃ = Φ q` — IGRIS 23 관절을 G1 배치로 **스캐터**(S), 손목 슬롯 = G1 기본값·0속도·0행동(zero-pad), ω·g 통과. 공유관절 정렬은 아핀/닫힌형(Phase1 으로 허리·어깨 정확).
  - 행동(action): `tgt^s = d^s + c^s⊙ã`(G1 default·action_scale) → `tgt^t_j = a_j·tgt^s_{π(j)} + b_j` → 역: `a_j = (tgt^t_j − d^t_j)/c^t_j`. 손목 행동 버림, 배포 시 손목 고정.
- **동역학 적응 W'=W+BA (식9)**: SONIC 소스 → **동역학 디코더 D_c(=g1_dyn) + critic 에 LoRA, FSQ·인코더 얼림**. r=16, α=16, zero-init B(≈ zero-shot 에서 시작). critic 은 타깃-native 재학습.
- **학습 = RL(PPO)**, 소스와 **동일 보상·DR·관측**. (지도학습 아님.)
- **T1(zero-shot)=LoRA-off** — S2 에서 완료(배치 패리티 3.58e-6). S3 = **T2(LoRA)**.
- 참고 비용: Any2Any SONIC2H1/OLI = LoRA 5.26% 파라미터, 4×A100 ≈ 22.5h / 90 GPU-h. 우리는 1×4090(→ 벽시계 더 길 것).

## 2. 재료 확정 (실측)

- **학습형 가중치**: `GR00T-WholeBodyControl/sonic_release/last.pt` (448M) — `policy_state_dict.actor_module`(encoders g1/teleop/smpl → decoders **g1_dyn 994→29** · g1_kin 64→640) + critic(1645→1) + optimizer + running_mean_std + args. **재구성 PyTorch g1_dyn = model_decoder.onnx 와 3.58e-6 일치**(검증) → LoRA 직접 가능.
- **학습 프레임워크**: gear_sonic(Isaac Lab). `train_agent_trl.py` + `trl/trainer/ppo_trainer.py` + `envs/manager_env`(Isaac Lab) + Hydra config(`config/actor_critic/{decoders/g1_dyn_mlp, encoders, critics, quantizers/FSQ}`, `config/manager_env/{rewards, observations, ...}`, `config/algo/PPO`, `config/exp`).
- **Isaac Lab**: 로컬 존재 — `/home/rcv/IsaacLab`, `/home/rcv/workspace/isaaclab_2.3.2`, conda `env_isaaclab_2.3.2`. gear_sonic env import 은 isaaclab 필요, **모델(Actor)만은 isaaclab 불필요**(tensordict 등만).
- **활성/구조**: g1_dyn = Linear7(994→2048→2048→1024→1024→512→512→29), SiLU, norm/residual 없음.
- **코덱 Φ**: `retargeting/phi/phi_igris_29dof.json`(Φ_dec 29) + `phi_igris_enc.json`(Φ_enc, Phase1 닫힌형 역) + `igris_codec.py`.
- **리타게팅 AMASS**: `retargeting/retargeted/`(13,409 clip, torso) / pelvis 재타깃(SOMA 경로 권장). 학습 모션 소스.
- **GPU**: RTX 4090 24GB.
- **trl 정합**: last.pt 는 `trl.trainer.{utils,ppo_config}` 참조(리포 trl 에 utils 없음). **우회**: Actor 를 config 로 재구성 후 state_dict 키 로드(pickle 클래스 불요).

## 3. 서브페이즈 (P2.1–P2.5)

### P2.1 — 모델 로드 + zero-shot 재현 (Isaac 불필요)
- gear_sonic config(`all_mlp_v1.yaml`)로 Actor 인스턴스화 → `last.pt` state_dict 로드(키 매핑). tensordict 등 의존 설치.
- 검증: 전체 Actor(encoder g1 + FSQ + g1_dyn)가 배포 ONNX enc/dec 와 일치하는 토큰·행동을 내는지(우리 obs 로), 그리고 우리 SONIC 파이프라인(sonic_engine)과 동일 zero-shot 산출. **게이트: LoRA-off actor = S2 배포 파이프라인과 동치.**

### P2.2 — IGRIS-C 임베디먼트 (gear_sonic + Isaac Lab) — **최대 난도**
- IGRIS-C URDF/MJCF → USD(Isaac). articulation cfg, actuator(PD 게인), 접촉/충돌.
- 코덱 Φ 를 env 의 obs/action 파이프라인에 삽입: 로봇 상태 → Φ(스캐터+아핀) → G1 관측(디코더 입력), 디코더 행동 → Φ⁺(절대타깃 역) → IGRIS PD 타깃. 손목 zero-pad/고정.
- 레퍼런스 모션: 리타게팅 AMASS 를 Isaac env 의 motion_lib 포맷으로. DR·terrain·초기화는 SONIC 설정 상속.
- 보상: SONIC 추종 보상(루트·링크 포즈/속도·EE) + 페널티(gear_sonic `config/manager_env/rewards`) 그대로.
- 참고: `docs/source/user_guide/new_embodiments.md`.

### P2.3 — LoRA 주입 + 동결 + critic 재init
- g1_dyn 7 Gemm 에 LoRA(r16, α16, zero-init B). 인코더·FSQ·g1_kin 동결(requires_grad=False). critic 은 IGRIS obs 차원으로 재init(타깃-native).
- 옵티마이저: LoRA 파라미터 + critic 만. 학습률 등 Any2Any/gear_sonic algo config 준용.

### P2.4 — PPO 학습
- gear_sonic `train_agent_trl.py` 로 IGRIS exp preset 학습. num_envs 는 4090 메모리에 맞춰(수천). 체크포인트·wandb(선택).
- 모니터: 추종 보상·에피소드 길이·생존시간 상승. 조기 신호로 LoRA 가 균형을 회복하는지.

### P2.5 — 평가 게이트 + 리포트
- LoRA actor 를 ONNX 로 export(디코더+LoRA 병합, `W'=W+BA`) → 우리 sonic_tracker(S2) 에 꽂아 sim_local IGRIS MuJoCo 기립/보행 게이트 재측정.
- **성공 = 기립 ≥30s 유지 + 추종 RMS 개선**(S2 4s 붕괴 대비). 실패 시 정량 갭·원인(보상? DR? 코덱? 학습부족?) 진단.
- 리포트 + 메모리 갱신.

## 4. 리스크 & 대안

- **Isaac Lab + IGRIS 임베디먼트 통합(P2.2)이 최대 리스크**: USD 변환·병렬링크·actuator·모션lib 포맷. 대안(덜 충실): 재구성 디코더 standalone + **자작 MuJoCo PPO**(우리 sim 재사용, 보상 재구현) — Any2Any 프레임워크 이탈이지만 Isaac 통합 회피. **1순위는 충실 경로(gear_sonic), 통합이 과도하게 막히면 대안으로 룰링**.
- **1×4090 vs 4×A100**: 벽시계·num_envs 제약. LoRA 소파라미터라 수렴 가능성은 있으나 시간 소요. 학습은 체크포인트 저장하며 장기 실행.
- **코덱 Φ 를 Isaac 파이프라인에 정확히 삽입**: obs 스캐터·행동 역아핀·손목 zero-pad 를 env 관측/행동 매니저에 정합. P2.1 의 zero-shot 동치 게이트로 선검증.
- **critic 재학습 콜드스타트**: 초기 가치추정 부정확 → 학습 불안정 가능. warmup·보상 스케일 조정.
- **euler 이중값(Phase1)**: 어깨 0.2% 프레임 분기플립이 디코더에 잘못된 관절각을 먹일 수 있음(Phase1 리뷰 판정 대기) — obs 오염 잔차로 LoRA 가 흡수할 여지.

## 5. 스코프 밖
- teleop/smpl 인코더·VR·SMPL 경로. 손 손가락. 실기 배포(sim 까지). VLA(z 예측).

## 6. 즉시 실행 순서
P2.1(모델 로드·zero-shot 동치) → P2.2(IGRIS 임베디먼트) → P2.3(LoRA/동결/critic) → P2.4(PPO) → P2.5(평가). P2.1 이 저위험·게이트라 선착수.
