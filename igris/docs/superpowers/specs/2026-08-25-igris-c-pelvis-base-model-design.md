# IGRIS-C 기준 모델을 pelvis-base URDF 로 전환 (2026-08-25)

## 결정 (사용자 승인)
- 기준 = `igris_c_description_public` 의 xacro(`base_type=pelvis, parallel=false, end_effector=none`) 로 만든 **pelvis-base URDF + RCV hand**.
- 관절·바디 이름은 **배포 이름 유지**(`Joint_Hip_Pitch_Left` / `Link_*`) → 기존 QC·NPZ 도구·계약 그대로.
- 리타게팅용 MJCF 에서 RCV hand 8관절 + 목 2관절은 **용접** → dof 29 유지. 손 메시·질량은 포함.
- 관절 limit 은 **description v2.1.0** 값(배포 USD 와 7개 다름: 허리 roll/pitch, 엉덩이 pitch, 발목 4).
- AMASS 전량 재실행은 이번엔 안 함 — SONIC A001(SOMA) + AMASS 1 clip 검증까지.

## 산출물
| 파일 | 내용 |
|---|---|
| `igris_c_description_public/urdf/igris_c_rcv_hand_pelvis.urdf` | xacro 전개 + `igris_c_rcv_hand.urdf` 의 `l_hand`/`r_hand` 서브트리 이식(손 8 dof 가동). description 이름 그대로, `package://` 메시 경로 |
| `retargeting/tools/build_pelvis_model.py` | 위 URDF 생성 + GMR MJCF 생성(멱등) |
| `retargeting/GMR/assets/robros_igris_c_v2_pelvis/igris_c_v2_pelvis.xml` (+`meshes/`) | GMR 용 MJCF. 루트 = pelvis(`base_link`), 배포 이름, 손·목 용접, 액추에이터/keyframe 은 `sync_mjcf_from_isaaclab.ACTUATORS/INIT_JOINT` 재사용 |
| `GMR/.../ik_configs/smplx_to_robros_igris_c_v2_pelvis.json` | 기존 config 에서 링크 역할 재매핑 + FK 로 산출한 프레임 차이(Δ) 반영 |
| `GMR/general_motion_retargeting/params.py` | `robros_igris_c_v2_pelvis` 등록 (torso 모델은 유지) |
| `tools/{motion_common,qc_scan,sonic_to_gmr,soma_to_gmr}.py`, `run_full_retarget.sh` | 기본 로봇/MJCF 를 pelvis 로 전환 |

## 이름 매핑 규칙
- 관절: `l_hip_pitch → Joint_Hip_Pitch_Left`, `waist_yaw → Joint_Waist_Yaw`, `neck_pitch → Joint_Neck_Pitch` (접두 l_/r_ → 접미 _Left/_Right, 나머지 Title_Case).
- 바디: **관절의 자식 링크 = `Link_<관절접미>`** (기존 모델에서도 성립하는 불변식). 루트 = `base_link`(= description `pelvis`, `base_joint` 가 항등이라 승격), 손 = `Left_Hand`/`Right_Hand`(RCV hand 서브트리를 시각 메시로 평탄화, 부착 원점 = 기존 MJCF 와 동일 (0, ±0.0109, −0.024)/quat(0,1,0,0)).
- ⚠ 허리 3바디의 물리적 의미가 바뀐다: pelvis 체인은 `pelvis →(pitch) Link_Waist_Pitch →(roll) Link_Waist_Roll →(yaw) Link_Waist_Yaw = 몸통`. 기존 torso 모델의 `base_link`(몸통) ≡ 새 `Link_Waist_Yaw`, 기존 `Link_Waist_Pitch`(골반부) ≡ 새 `base_link`.

## IK config 도출
같은 물리 자세(q=0)에서 옛/새 모델 FK 로 링크 프레임 차이 Δ(회전)·d(옛 링크 프레임 기준 원점 차)를 구해
`rot_off_new = rot_off_old·Δ`, `pos_off_new = Δ⁻¹(pos_off_old + d)`. 사지 링크는 Δ≈I, d≈0 이어야 하며(검증), 골반(사람 pelvis → `base_link`)·몸통(spine3 → `Link_Waist_Yaw`)만 실제로 바뀐다.

## 검증
1. URDF: 파싱, 루트 1개, 링크/조인트 수(33+110 / 32+108), 질량 57.75 kg, MuJoCo 로드.
2. MJCF: 29 관절 = `POLICY_JOINT_NAMES` 집합, 34 바디 ⊇ `NPZ_BODY_NAMES`, keyframe 에서 최저 geom z≈0, 29 관절 축이 옛 모델과 동일, 사지 링크 프레임 옛 모델과 동일(q=0).
3. 리타게팅: SONIC A001(SOMA) 지표·QC·영상, AMASS CMU 01_01 지표. `pkl_to_npz --check` 통과.
4. `tests/` 전체 통과(`test_pelvis_model.py` 추가).

## 남기는 것
- 배포 정책 `student_126.onnx` 는 torso 모델·USD limit 으로 학습된 것 → pelvis 산출물과는 `root_*` 의미·허리 바디 이름·limit 이 다르다. 새 학습은 pelvis URDF 기준 env 가 필요.
- RCV hand 링크 질량 0.001 kg(placeholder) — 물리 시뮬 시 관성 보강 필요.
