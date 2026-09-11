# retargeting — 모션 파이프라인

AMASS → GMR 리타게팅(`run_full_retarget.sh`, `retarget_shard.py`) · QC(`tools/qc_scan.py`) · 텔레옵 정규화/정제 · 학습 NPZ 변환.
설계: `../docs/superpowers/specs/2026-08-25-teleop-motion-to-training-npz-design.md`. 실행은 `conda activate gmr`
(numpy 는 이 env 가 아니라 `~/.local` user-site 에서 온다 — `PYTHONNOUSERSITE` 를 켜면 깨진다).

```bash
python tools/sonic_to_gmr.py --pkl SONIC_dataset/sample_data/smpl_filtered/x.pkl --out retargeted/SONIC/x.pkl        # SONIC SMPL(joblib, Y-up, 50 Hz) → AMASS 스키마 → GMR → IGRIS-C pkl
python tools/soma_to_gmr.py --pkl SONIC_dataset/sample_data/soma_filtered/210531/x.pkl --out retargeted/SONIC_soma/x.pkl   # SONIC SOMA 키포인트(권장) → 프레임 구성 → GMR → IGRIS-C pkl (30 Hz)
python tools/soma_to_gmr.py --pkl <soma.pkl> --out retargeted/SONIC_soma_g1/x.pkl --robot g1_29dof_with_hand --restarts 16   # 타깃 = g1_urdf/ 의 Unitree G1(29+손14 dof); G1 은 첫 프레임 재시작 필수
python tools/teleop_pkl_to_gmr.py --pkl ../sim_local/box_pickup.pkl --out teleop/box_pickup.pkl   # 텔레옵 청크 → AMASS 스키마 (92.5→30 Hz, 목 제거, xyzw)
python tools/clean_motion.py --pkl teleop/box_pickup.pkl --out teleop/box_pickup.clean.pkl        # 프레임별 지면 정렬 + 지지발 잠금 (--no-skate-fix 기준선, --ground global)
python tools/qc_scan.py --src teleop/qc_clean --out teleop/qc_clean_out --jobs 1                  # QC 게이트 (float/pen/vel)
python tools/pkl_to_npz.py teleop/box_pickup.clean.pkl --out npz/box_pickup_clean.npz --check --render npz/box_pickup_clean.mp4
python tools/pkl_to_npz.py --segments qc/segments.jsonl --segments-root retargeted --max-clips 20 --weight box_pickup.clean=10 --out npz/mix.npz --check
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q                                          # user-site 의 pytest 플러그인(flask) 차단
```

| 도구 | 역할 |
|---|---|
| `tools/motion_common.py` | 쿼터니언(wxyz)·리샘플(선형/slerp)·MJCF FK·이름 매핑·발 지지점 높이 |
| `tools/sonic_to_gmr.py` | SONIC `smpl_filtered` pkl(SMPL 24관절 axis-angle, Y-up, betas 없음) → 뼈 축 twist 이상치 보정(`fix_twists`, 위치 불변) → Z-up SMPL-X npz → `process_file` 재사용. 출력은 `retargeted/` 와 동일 스키마(50 fps). SONIC 피팅은 위치만 맞춘 것이라 무릎·팔꿈치 twist 가 프레임마다 뛰고, 이걸 안 고치면 GMR 루트가 ±20 cm 요동 |
| `tools/soma_to_gmr.py` | **SONIC 권장 경로.** `soma_filtered` 26 키포인트(위치만, 강체 리그) → SMPL-X 규약 관절 프레임 구성(골반·몸통·손 3점 강체, 발 방향+월드 up, 허벅지·위팔 굴곡면 twist, 정강이·아래팔 부모 대비 swing) → `smplx_to_robot_dataset.retarget_frames`(process_file 뒷부분 분리) 재사용. 클러스터 오프셋은 `--calibrate` 로 SMPL 피팅과 대조해 산출한 상수. A001: 루트 점프 0, QC 99.3 % |
| `tools/teleop_pkl_to_gmr.py` | A. 텔레옵 청크(dof 31, wxyz, fps 라벨) → AMASS 스키마 pkl. FK 라운드트립 검증(우측 다리 4 mm 모델 차이 허용) |
| `tools/clean_motion.py` | B. 지면 정렬(perframe/global) + 지지발 xy·yaw 드리프트를 루트 누적 강체 변환으로 상쇄. 관절각 불변. 리포트 JSON |
| `tools/pkl_to_npz.py` | C. 로브로스 학습 NPZ 계약(50 Hz, wxyz, base 프레임, 다중 clip 오프셋/가중). `--check` 로더 규칙, `--render` 순서 검증 |
| `tools/qc_scan.py` | 리타게팅 산출물 QC → segment 화이트리스트 |
| `tools/render_motion.py` | pkl 오프스크린 렌더 (`--robot_xml` 로 어떤 MJCF 든; 클래스 없는 인라인 충돌 geom 은 자동 숨김) |

box_pickup 결과(2026-08-25): 지지발 속도 중앙값 0.048→0.011 m/s, QC float 0%·보존 100%. sim A/B 는 `../sim_local/README.md`.

**G1 타깃(2026-08-25):** `g1_urdf/g1_29dof_with_hand.xml`(Unitree 표준 MJCF + mesh) 을 GMR 에 `g1_29dof_with_hand` 로 등록(`GMR/general_motion_retargeting/params.py`). IK config `smplx_to_g1_29dof_with_hand.json` 은 상류 `smplx_to_g1.json` 에서 발 타깃만 바꾼 것 — 이 xml 엔 `*_toe_link` 가 없어 `*_ankle_roll_link` 에 링크 프레임 오프셋 (−0.1, ·, +0.02) 을 줘 toe 매칭과 등가로 만들었다. SOMA 로더는 이를 위해 `left/right_foot`(발끝, 방향=발목) 프레임도 낸다. 산출 `dof_pos` 는 (T, 43) = 몸 29 + 손 14(손은 task 없음, 0 유지). **`--restarts 16` 필수**: G1 은 qpos0(팔 내림)에서 첫 프레임 T-pose 로 점프할 때 1단계(방향 전용) IK 가 오른팔을 팔꿈치 과신전 한계의 잘못된 분기에 빠뜨리고 warm-start 로 끝까지 갇힌다(SMPL 경로·GMR 자체 G1 xml 에서도 동일 재현). `retarget_frames(first_frame_restarts=N)` 이 첫 프레임만 관절 범위 내 무작위 초기값 N개 + 기본자세로 풀어 task 오차 최소 해에서 시작한다(seed 고정, 기본 0 이라 기존 산출물 불변). A001 검증: 루트 점프 0, 접지 미끄러짐 0.04 m/s, SONIC 자체 G1 리타겟과 관절 상관 무릎 0.99·엉덩이 pitch 0.97·어깨 roll 0.99~1.00·팔꿈치 0.98. 알려진 한계: 첫 12 s T-pose 홀드에서 왼팔꿈치가 굽은 채 비틀림 — 상류 G1 config 의 팔꿈치·손목 방향 오프셋이 이 데이터의 손바닥-아래 T-pose 와 ~90° 어긋나 팔을 편 해가 존재하지 않고(후보 17개 전부), IK 가 오차 최소 해를 고른 것. 보행 구간은 정상.

## 기준 모델 = pelvis-base URDF + RCV hand (2026-08-25 전환)

`tools/build_pelvis_model.py` 가 만든다(멱등): description xacro(`base_type=pelvis`) 전개 + `igris_c_rcv_hand.urdf` 의 손 서브트리 이식 →
`../igris_c_description_public/urdf/igris_c_rcv_hand_pelvis.urdf`(description 이름, 손 8 dof 가동) → GMR 용 MJCF
`GMR/assets/robros_igris_c_v2_pelvis/igris_c_v2_pelvis.xml`(루트 = 골반 `base_link`, 배포 이름, 손·목 용접 → dof 29, 손은 시각 메시로 평탄화,
관절 limit 은 description v2.1.0) → IK config `smplx_to_robros_igris_c_v2_pelvis.json`(FK 로 확인한 프레임 차이 Δ=0, 링크 역할만 재매핑).
`motion_common.MJCF_PATH`·`qc_scan`·`sonic/soma_to_gmr --robot`·`run_full_retarget.sh`(출력 `retargeted_pelvis/`) 기본값이 모두 이 모델.
torso 모델(`robros_igris_c_v2`, `retargeted/`)은 그대로 남아 있다.

- 바디 이름 불변식: `Link_X` = `Joint_X` 의 자식. 따라서 pelvis 체인에서 **`Link_Waist_Yaw` 가 몸통**, `base_link` 가 골반(옛 `Link_Waist_Pitch` 프레임과 일치).
- 허리 관절 부호는 torso 모델과 동일(검증), 사지 링크 프레임은 골반 기준 4 mm 이내 일치.
- 검증(A001 SOMA): 루트 점프 0, QC 99.3 %, `pkl_to_npz --check` OK. `tests/test_pelvis_model.py`.
- **손목 오프셋(2026-08-26 손바닥 기준 재보정):** RCV hand 를 1DOF 그리퍼 각도로 장착(rpy π 0 ∓π/2 → 영자세 손바닥 = 몸통 쪽, 손가락 아래)한 뒤, config 손목 rot 오프셋을 SMPL-X 손 형상 축(손목→중지1 손가락축, 검지1·새끼1 너클 손바닥 평면)과 링크 프레임의 RCV 손 축(손가락 −z, 손바닥 ∓y)을 잇는 회전으로 닫힌 형태 계산(옛 값과 8–9° 차). A001 손바닥 일치 L 5.7→2.0°, R 10.4→2.6°. 백업 `*.bak_palm_calib`.
- 한계: RCV hand 링크 질량 0.001 kg(placeholder), 배포 정책 `student_126`(torso·USD limit)과는 `root_*`·허리 바디 의미가 다름.
