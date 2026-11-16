# Stage-1 viewer와 PyRoki

## 실행

```bash
uv run python tow3/stage1/live_viser.py \
  --dds-xml tow3/stage1/tow3_cyclonedds.xml \
  --domain 0 \
  --namespace igris_c_IG18 \
  --port 8098 \
  --rate-hz 20 \
  --stale-s 0.25
```

브라우저에서 `http://127.0.0.1:8098`을 엽니다.

## 동작

1. 파란 로봇은 최신 TOW3 `MasterArmState` 입력을 표시합니다.
2. 초기 상태에서는 waist anchor를 유지하고 나머지 관절을 TOW3 입력과
   동일하게 따라갑니다.
3. TOW3 오른쪽 A를 누르거나 viewer의 `Capture now`를 누르면 현재 자세를
   anchor로 사용합니다.
4. PyRoki가 fixed-waist, palm-facing arm configuration을 계산합니다.
5. 유효한 결과만 초록 로봇에 표시하고, 실패하면 마지막 유효 결과를
   유지합니다.

## 화면 상태

- `TOW3 stream`: 수신 수, invalid 수, 역순 sequence, 입력 age
- `Stage-1`: `FOLLOWING_TOW3`, `ANCHORED`, `TRACKING`, `HOLD_LAST_VALID` 등
- `Waist`: capture된 waist와 현재 output의 차이
- `Residuals`: position error, palm-facing error, collision clearance
- `Warm tracking`: solve 시간의 p50/p95/max

입력이 `--stale-s`보다 오래되면 새 IK 계산을 하지 않고 stale 상태를 표시합니다.
초기 anchor solve가 실패하면 `ANCHOR_REJECTED`를 표시하며 TOW3 추종 상태로
남습니다.

## 안전 범위

현재 Stage-1은 시각화 전용입니다.

- DDS writer 없음
- `LowCmd` publisher 없음
- torque on/off 없음
- robot service 호출 없음
- MuJoCo command endpoint 없음

따라서 viewer의 `TRACKING`은 IK 결과가 계산·표시되었다는 뜻이며, 실제 로봇에
관절 명령이 전달되었다는 뜻이 아닙니다.
