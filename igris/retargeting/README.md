# retargeting — 모션 파이프라인

AMASS → GMR 리타게팅(`run_full_retarget.sh`, `retarget_shard.py`) · QC(`tools/qc_scan.py`) · 텔레옵 정규화/정제 · 학습 NPZ 변환.
설계: `../docs/superpowers/specs/2026-08-25-teleop-motion-to-training-npz-design.md`. 실행은 `conda activate gmr`
(numpy 는 이 env 가 아니라 `~/.local` user-site 에서 온다 — `PYTHONNOUSERSITE` 를 켜면 깨진다).

```bash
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
| `tools/teleop_pkl_to_gmr.py` | A. 텔레옵 청크(dof 31, wxyz, fps 라벨) → AMASS 스키마 pkl. FK 라운드트립 검증(우측 다리 4 mm 모델 차이 허용) |
| `tools/clean_motion.py` | B. 지면 정렬(perframe/global) + 지지발 xy·yaw 드리프트를 루트 누적 강체 변환으로 상쇄. 관절각 불변. 리포트 JSON |
| `tools/pkl_to_npz.py` | C. 로브로스 학습 NPZ 계약(50 Hz, wxyz, base 프레임, 다중 clip 오프셋/가중). `--check` 로더 규칙, `--render` 순서 검증 |
| `tools/qc_scan.py` | 리타게팅 산출물 QC → segment 화이트리스트 |
| `tools/render_motion.py` | pkl 오프스크린 렌더 |

box_pickup 결과(2026-08-25): 지지발 속도 중앙값 0.048→0.011 m/s, QC float 0%·보존 100%. sim A/B 는 `../sim_local/README.md`.
