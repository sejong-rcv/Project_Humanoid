# 🛡️ 안전 계층

안전 검사는 `motion()`의 trajectory sample과 command target에 적용됩니다.

## 계층 선택

- `limits`: joint limit와 제조사 scalar/polygon preflight
- `pyroki`: all-PJS FK/self-collision 검사 추가
- `none`: optional safety layer만 끔. 제조사 scalar/polygon 검사는 유지

```python
with robot.motion(safety="limits") as motion:
    motion.move_by({"left_shoulder_pitch": -0.1}, duration=3)
```

`safety="pyroki"`는 `kinematic_modes=[1, 1, 1, 1, 1]`인 경우에만 사용할 수
있습니다. PyRoki는 base dependency가 아니므로 별도 환경 준비가 필요합니다.

## 경계 정책

기본값은 `reject`입니다.

- `reject`: 유효하지 않은 target을 거부
- `project`: 제조사 limit/safe-set 또는 recoverable collision의 마지막 유효점으로 투사
- `truncate`: recoverable collision에서 safe boundary를 찾고 그 지점에서 Hold

```python
with Robot(
    config="profiles/ig17.toml",
    boundary_policy="truncate",
) as robot:
    robot.initialize()
    robot.prepare(mode="low")
    with robot.motion() as motion:
        result = motion.servo(
            {"left_shoulder_pitch": -0.2},
            duration=3,
        )
        print(result["boundary_projected"], result["reason"])
```

FK 오류, NaN, stale telemetry, E-stop, scalar limit 및 safe-set 위반은
투사하지 않고 거부합니다.

## trajectory 제한

profile 또는 `Robot` 인자로 다음 제한을 조정할 수 있습니다.

- `max_velocity_rad_s`
- `minimum_motion_duration_s`
- `max_session_excursion_rad`
- `tracking_error_limit_rad`
- `fixed_axis_drift_limit_rad`
- `safe_set_coefficient`

검사 결과는 `last_motion_result`, `last_motion_warnings`, trajectory recording에서
확인합니다. 안전 계층의 통과는 실제 접촉·보행 안전을 보장하지 않습니다.
