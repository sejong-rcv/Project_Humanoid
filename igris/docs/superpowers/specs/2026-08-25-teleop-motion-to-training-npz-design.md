# 텔레옵 녹화 모션 → 학습 NPZ 파이프라인 설계 (GMT 재학습 경로 A, 서브프로젝트 ①)

- 날짜: 2026-08-25
- 상태: 승인됨 (사용자 승인 2026-08-25 — 설계 5절 구두 승인, 정제는 루트 보정 방식, 손목 보조채널 범위 밖)
- 상위 맥락: `box_pickup.pkl`(PICO 텔레옵 녹화)을 GMT 정책으로 재생하면 상체·웅크림은 추종하나
  **90° 회전 스텝을 내지 않는다.** 원인은 레퍼런스의 하체가 물리적으로 불가능하기 때문
  (발 4~5 cm 부유, 지지발 미끄러짐 중앙값 0.055 m/s, 3~4 cm 잰걸음). 분석 기록은
  `igris/sim_local/README.md` "텔레옵 녹화 pkl 재생" 절.
- 경로 A 전체: ① **본 스펙**(변환기 + 정제) → ② BeyondMimic 계열 학습 env를 IGRIS-C/Isaac Lab 3.0으로
  포팅 → ③ 교사 학습 → 학생 증류 → ONNX 교체. ②·③은 별도 스펙.
- 목표: 텔레옵 녹화 pkl 을 (a) 기존 QC·재생 도구가 그대로 먹는 형태로 정규화하고, (b) 발 부유·미끄러짐을
  제거하고, (c) 로브로스 학습 NPZ 계약 그대로 변환한다. 변환기는 AMASS 13,409 clip 에도 그대로 쓴다.

## 1. 확인된 사실 (설계 근거)

| 사실 | 근거 |
|---|---|
| 로브로스 학습 NPZ 는 **PICO 텔레옵 pkl 에서 변환**된 것 | `recorded_arms.npz` `source_motion_library = …/dataset/pico/recorded_arms.pkl`, 프레임0 루트 (-0.226, -1.033, 1.013) — 우리 `box_pickup.pkl` 프레임0 (-0.229, -1.056, 1.024)과 같은 좌표계 |
| 로브로스 데이터도 발이 떠 있다 (ankle z 0.129, AMASS 접지 0.095) | 같은 파일 FK 값. 부유보다 **슬라이딩·스텝 부재**가 문제 |
| NPZ 쿼터니언은 **wxyz**, `body_pos_b = R_baseᵀ(p − p_base)`, `lin_vel_b = R_baseᵀ v_w`, `lin_vel_w` ≈ 중앙차분 | `recorded_arms.npz` 수치 검증 |
| `clip_weights` = 프레임 수, `clip_offsets` = `[0, T]`, `local_frame_body_name = base_link` | 동일 |
| NPZ 바디 34개 = Isaac Lab 순서(폭 우선), 이름은 GMR MJCF 와 동일(목 2 바디 포함) | `igris_c_v2.xml` nbody 35(world 포함), 관절 29(목 없음) |
| 정책 관절 23개 정식 순서 `Joint_Shoulder_Pitch_Left, …, Joint_Ankle_Roll_Right` | `student_contract.py` / `robros_lab` task README |
| 텔레옵 pkl: `dof_pos` 31(=29+목2), `root_rot` **wxyz**, `fps` 키는 `--save_pkl_fps` 라벨(30)이고 실제는 `record_meta` 로 복원(92.5 Hz) | `xrobot_teleop_to_robot_w_hand.py` `save_motion_chunk` |
| AMASS pkl: `dof_pos` 29, `root_rot` **xyzw**, `local_body_pos` (T,34,3) = 루트 프레임(회전 포함) 상대 위치, `link_body_list` 34(base_link 선두) | `gmr_pkl_pub.py`, 발 높이 재계산으로 검증 |
| QC 지면 기준 = 충돌 지오메트리 정점(`ground_support_points`), 접지 판정 `ANKLE_CONTACT_Z = 0.10` | `tools/qc_scan.py` |

## 2. 범위

포함: 정규화 도구, 정제 도구, NPZ 변환기, 검증(QC·sim 재생·NPZ 로더 규칙), pytest.
제외: 손목/핸드 보조채널(`wrist_hand_joint_*`) 출력(정책 미사용 — 필요 시 후속), mink 재-IK 정제,
학습 env(②), 학습 실행(③), `igris_c_isaacsim_public` 수정(무수정 원칙 유지).

## 3. 파이프라인

```
teleop chunk pkl ──A teleop_pkl_to_gmr.py──► AMASS 스키마 pkl ──B clean_motion.py──► cleaned pkl ──C pkl_to_npz.py──► 학습 NPZ
                                                    │                                     │
                                              tools/qc_scan.py                 sim_local/tools/gmr_pkl_pub.py (현 정책 재생)
```

A 단계에서 **AMASS 스키마로 통일**한다. 그래야 `qc_scan.py`·`render_motion.py`·`gmr_pkl_pub.py`(AMASS 경로)·
변환기 C 가 텔레옵/AMASS 구분 없이 동작한다. 모든 도구는 `igris/retargeting/tools/`, 실행은 gmr conda env
(python 3.10, mujoco 3.11, scipy 1.15, imageio). FK 기준 모델은 `GMR/assets/robros_igris_c_v2/igris_c_v2.xml`.

### 3.1 A. 정규화 `teleop_pkl_to_gmr.py`

입력: 텔레옵 청크 pkl (`record_meta.source == "xrobot_teleop_to_robot_w_hand"`). 출력: AMASS 스키마 pkl.

1. 실제 프레임률 `fps_real = (N−1) / (record_end_unix − record_start_unix)`. 프레임 시각은 균일 가정
   (`t_i = i / fps_real`; 청크 내 개별 타임스탬프는 저장되지 않는다).
2. 30 Hz 로 리샘플: 위치·관절은 선형, 루트 쿼터니언은 slerp(`scipy.spatial.transform.Slerp`).
   출력 `fps = 30.0`, 프레임 수 `floor((N−1)/fps_real · 30) + 1`.
3. `dof_pos` 31 → 29: 목 2개(마지막 2열) 제거. 순서는 GMR MJCF 관절 순서(허리3·왼다리6·오른다리6·왼팔7·오른팔7)와
   동일함을 이름으로 확인한다.
4. `root_rot` wxyz → xyzw.
5. `local_body_pos` (T,34,3): MJCF FK 로 34 바디 world 위치를 얻어 `R_rootᵀ(p − p_root)`. `link_body_list` 는
   MJCF 바디 순서(base_link 선두, 목 2 바디 말미 — AMASS pkl 과 동일).
6. `record_meta` 는 보존하되 `source_chunk`, `fps_real`, `normalized_by` 를 추가한다.
7. 검증: 목 제외 32 바디에 대해 FK 결과와 원본 `keybody_pos_world`(리샘플 전 프레임 기준)의 차이 < 5 mm.
   (실측 2026-08-25: 우측 다리 체인 6 바디만 정확히 4.00 mm 상수 오프셋, 나머지 0.00 mm — 녹화 당시 MJCF 와
   USD 재동기화 후 MJCF 의 우측 고관절 부착점 차이. 규약 오류라면 cm 급·시간 변동이 나타난다. 현재 MJCF 가 정본.)

### 3.2 B. 정제 `clean_motion.py`

입력: AMASS 스키마 pkl. 출력: 같은 스키마 pkl + `<name>.clean.json` 리포트. 관절각은 바꾸지 않는다 —
루트(`root_pos`, `root_rot`)만 보정한다. `local_body_pos` 는 루트 상대라 불변이지만 FK 로 재계산해 저장한다.

지면·발 정의 (QC 와 동일): 발 지지점 = `ground_support_points` 중 `Link_Ankle_Roll_{Left,Right}` 하위 바디
정점. 프레임별 발 높이 `h_f(t)` = 그 발 지지점 world z 의 최솟값.

1. **지면 정렬**: 기본 `--ground perframe` — 매 프레임 낮은 발 높이 `min_f h_f(t)` 를 중앙값(5)+이동평균(5)으로
   스무딩한 값을 `root_pos.z` 에서 뺀다 → 매 프레임 낮은 발바닥이 z=0. `--ground global` 은 10퍼센타일 단일 오프셋(AMASS 류).
   (실측 2026-08-25: 텔레옵 레퍼런스의 낮은 발 높이는 자세에 따라 −1.7 cm(웅크림)~+7.5 cm(기립)로 흔들리고 양발
   높이차는 항상 ≤2.9 cm(비행 구간 없음). 전역 오프셋으로는 기립 구간 발이 4.5 cm 떠 float 25.6%·보존 73.5% 로 미달.)
2. **지지발 판정**: `stance_f(t) = h_f(t) < 0.03 ∧ v_f(t) < 0.25 m/s` (`v_f` = 발목 바디 xy 속도, 30 Hz 중앙차분).
   5프레임 중앙값 필터로 떨림 제거. 양발 지지 = 둘 다 참.
3. **지지발 잠금(루트 보정)**: 원본 루트 궤적에 누적 강체 변환 `(R_c, t_c)` 를 적용한다
   (`p' = R_c p + t_c`, `q' = R_c q`, `R_c` 는 z축 회전만). 프레임 t 를 순서대로 처리:
   - 접지 시작 프레임에서 그 발의 잠금 포즈 `(p_lock, ψ_lock)` 을 (보정된 world 에서) 기록.
   - 지지 중이면 보정된 발 포즈와 잠금 포즈의 xy 드리프트 `d`, yaw 드리프트 `δψ` 를 구하고, 잠금점을 중심으로
     `−δψ` 회전 후 `−d` 병진하도록 `(R_c, t_c)` 를 갱신. 양발 지지면 두 발의 `d`, `δψ` 평균.
   - z: 가장 낮은 지지발 `h_f` 를 `t_c.z` 에서 빼 발바닥을 0 에 붙인다(평균이면 한 발이 관통한다).
   - 무지지(비행) 프레임은 직전 `(R_c, t_c)` 를 그대로 유지 → 궤적 연속.
   드리프트는 매 프레임 상쇄되므로 누적되지 않는다. 결과는 "지지발 중심 피벗": 골반이 지지발 주위를 돈다.
4. `--no-skate-fix`: 1번만 적용(기준선, sim A/B 용). 기본은 1~3 모두.
5. 리포트: 전/후 지지발 xy 속도(중앙값·p90·max), 발 높이(min·중앙값·max), 루트 경로 길이, 지지 구간 목록.

### 3.3 C. 변환기 `pkl_to_npz.py`

입력: AMASS 스키마 pkl 1개 이상, 선택적으로 `qc/segments.jsonl`(경로별 `[start,end)` 구간), 선택적 클립별
가중 배율. 출력: 로브로스 계약 NPZ 1개.

| 키 | 생성 규칙 |
|---|---|
| `fps` | 50.0 (float32 스칼라) |
| 리샘플 | 각 clip/segment 를 `t_k = k/50`, `0 ≤ t_k ≤ (T−1)/fps_src` 로. 위치·관절 선형, 쿼터니언 slerp, 부호 연속화(이전 프레임과 내적 ≥ 0) |
| `joint_pos` (T,23) | GMR 관절 이름 `Joint_*` → 정식 23 순서로 **이름 매핑**(손목 6 제외) |
| `joint_vel` (T,23) | 50 Hz 중앙차분(양 끝은 전/후진차분) |
| `body_pos_w`, `body_quat_w` (T,34,·) | MJCF FK (`qpos = [root_pos, root_rot(wxyz), dof29]`) → `xpos`, `xquat`(wxyz), NPZ 바디 순서로 이름 매핑, 부호 연속화 |
| `body_lin_vel_w` | 위치 중앙차분 |
| `body_ang_vel_w` | `Δq = q_{t+1} ⊗ q_{t−1}⁻¹` 의 축각 / (2·dt), world 프레임 |
| `body_pos_b`, `body_quat_b`, `body_lin_vel_b`, `body_ang_vel_b` | base_link 프레임: `R_bᵀ(p − p_b)`, `q_b⁻¹ ⊗ q`, `R_bᵀ v`, `R_bᵀ ω` |
| `body_names`, `joint_names` | NPZ 순서 문자열 배열 |
| `clip_offsets` (K+1,) int64 | 누적 프레임 오프셋 `[0, T1, T1+T2, …]` |
| `clip_names` (K,) | `<pkl stem>` 또는 `<stem>_seg<i>` |
| `clip_weights` (K,) float32 | `T_i × 배율_i` (배율 기본 1.0, `--weight <name>=<mult>` 또는 매니페스트 JSON) |
| `local_frame_body_name` | `"base_link"` |
| `source_motion_library` | 입력 pkl 절대경로를 `;` 로 연결(매니페스트 사용 시 매니페스트 경로) |
| dtype | 수치 배열 전부 float32 |

부가 모드: `--check <npz>` — 로더(`npz_motion_reference.py`) 규칙을 numpy 로 미러: 필수 키·프레임 수 일치·유한값·
앵커 쿼터니언 비영·바디/관절 이름 일치. 로브로스 샘플 3개 파일이 통과해야 한다. `--render <mp4>` — NPZ 의
`body_pos_w[base_link]`·`body_quat_w[base_link]`·`joint_pos`(23, 손목 0) 로 MJCF FK 렌더(`render_motion.py`
의 씬 구성 재사용) → 관절 순서 매핑 육안 검증.

## 4. 검증과 완료 조건

| 단계 | 기준 |
|---|---|
| A | FK 라운드트립 목 제외 바디 오차 < 5 mm(우측 다리 4 mm 모델 차이 허용); `qc_scan.py --src <dir>` 가 정상 스캔(스키마 호환) |
| B | 정제본 지지발 xy 속도 중앙값 < 0.02 m/s(AMASS 0.006~0.017 수준), p90 < 0.15; `qc_scan` float/pen/vel 위반 프레임 0 또는 segment 보존 ≥ 90 % |
| B (sim) | `gmr_pkl_pub.py` 로 정제본·기준선(`--no-skate-fix`)을 현 정책(`student_130`)에 재생, `state_recorder.py` 녹화 → sim yaw 변화 / 레퍼런스 yaw 변화(90°), 발 들림 이벤트 수·높이(FK)를 리포트. **①의 게이트가 아니라 ③의 데이터 가중치 근거** |
| C | `--check` 로브로스 샘플 3개 통과, 우리 산출 통과; AMASS QC segment 20 clip 다중 클립 팩 생성·통과; `--render` 로 관절 순서 육안 확인 |
| 테스트 | pytest(gmr env, `pip install pytest`): 리샘플·slerp 연속성, 관절 이름 매핑 라운드트립, 합성 슬라이딩(등속 드리프트 발)에서 스케이트 제거 후 지지발 속도 ≈ 0, 누적 변환 연속성, NPZ 검증기(정상/결손 키/프레임 불일치) |

## 5. 파일과 경로

| 경로 | 내용 |
|---|---|
| `igris/retargeting/tools/teleop_pkl_to_gmr.py` | A |
| `igris/retargeting/tools/clean_motion.py` | B |
| `igris/retargeting/tools/pkl_to_npz.py` | C (+ `--check`, `--render`) |
| `igris/retargeting/tools/motion_common.py` | 공용: MJCF 로드, 이름 매핑표, 쿼터니언 유틸(wxyz), 리샘플, FK, 지지점 |
| `igris/retargeting/tests/test_*.py` | pytest |
| `igris/retargeting/teleop/` | 정규화·정제 pkl + 리포트 (`box_pickup.pkl`, `box_pickup.clean.pkl`, `box_pickup.clean.json`) |
| `igris/retargeting/npz/` | NPZ 산출 (`box_pickup_clean.npz`, `amass_qc20.npz`) |

실행 예:
```
conda activate gmr && cd igris/retargeting
python tools/teleop_pkl_to_gmr.py --pkl ../sim_local/box_pickup.pkl --out teleop/box_pickup.pkl
python tools/clean_motion.py --pkl teleop/box_pickup.pkl --out teleop/box_pickup.clean.pkl
python tools/qc_scan.py --src teleop --out teleop/qc
python tools/pkl_to_npz.py teleop/box_pickup.clean.pkl --out npz/box_pickup_clean.npz --check --render npz/box_pickup_clean.mp4
```

## 6. 리스크와 대응

| 리스크 | 대응 |
|---|---|
| 청크 내 프레임 간격이 균일하지 않음(측정 92.5 Hz 는 평균) | 균일 가정으로 시작. 필요 시 녹화 스크립트에 프레임별 타임스탬프 저장 추가(범위 밖) |
| 지지발 임계(3 cm / 0.25 m/s)가 잰걸음(3~4 cm 들림)을 지지로 오판 | 리포트의 지지 구간 목록과 영상으로 확인, 임계는 CLI 인자로 노출 |
| 루트 보정이 앵커 속도 관측(`motion_anchor_lin/ang_vel_b`)을 바꿈 | 의도된 효과(지지발 중심 피벗). sim A/B 로 정책 반응 확인 |
| 로브로스 `joint_vel` 계산식이 중앙차분과 다름(샘플에서 불일치 확인) | 중앙차분으로 통일하고 문서화. 학습(③) 관측은 우리 변환기 기준으로 일관되면 충분 |
| Isaac Lab 3.0 은 쿼터니언 xyzw | NPZ 계약은 wxyz 유지. ② 로더에서 변환(② 스펙에 명시) |
| 스텝 자체가 없는 레퍼런스는 정제해도 스텝이 생기지 않음 | ①의 목적은 데이터 준비. 회전 스텝 보강(다리 트래커 재녹화 등)은 별도 결정 |
