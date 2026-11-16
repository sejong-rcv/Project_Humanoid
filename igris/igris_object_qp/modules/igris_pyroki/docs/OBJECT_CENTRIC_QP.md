# Object-centric bimanual QP

`igris_pyroki.bimanual_object` is the supported, command-free entry point for
the reusable calculation layer. It does not import DDS, WebSocket, Viser,
`igris_c_sdk`, or igris-core.

The responsibility boundary is:

```text
operator input -> target conditioning -> virtual-object geometry
               -> object-centric QP -> candidate qdot
               -> igris-core interpolation/collision/final checks -> LowCmd
```

The QP candidate is not a robot command. A live runtime must still own fresh
state, control-authority transfer, interpolation, collision checking, stop and
cleanup.

## CPU-only start

From `igris_pyroki/`:

```bash
python -m pip install -e '.[robot,dev]'
python examples/object_centric_qp_minimal.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 JAX_PLATFORMS=cpu \
  python -m pytest tests/test_bimanual_object_facade.py \
  tests/test_bimanual_object_qp.py tests/test_bimanual_object_width.py -q
```

The example uses a synthetic Jacobian. Passing it confirms package wiring and
QP invariants, not IGRIS kinematics, collision safety, timing, or physical
tracking.

## API map

- `SideGraspConfig` and `side_grasp_attachments`: define object-frame contacts.
- `BimanualVirtualObject`: capture and hold the shared object frame.
- `solve_bimanual_object_qp`: solve fixed-contact differential motion.
- `solve_variable_width_qp`: add grasp width as one bounded QP coordinate.
- `VelocityBounds` and `LinearVelocityConstraints`: hard joint and collision
  constraints supplied by the caller.
- `BimanualObjectQPDiagnostics`: termination, residual and active-bound evidence.

All poses are `wxyz_xyz`. `T_A_B` means frame B expressed in frame A. Hand
arrays are always ordered `[left, right]`. Linear values are metres and seconds;
angles are radians.

## Variable width contract

`width_m` is the current contact separation. The requested width rate is clipped
by `width_min_m`, `width_max_m`, `width_speed_m_s` and any braking bound. A zero
request fixes width. The current implementation anchors the right contact during
a pure width change and moves the left contact; this is deliberate and must not
be silently changed by a runtime.

## Failure handling

Check `result.success` before using `qdot`. Failure returns no candidate and puts
machine-readable causes in `result.reasons`. Preserve diagnostics and every
rejected tick in experiment artifacts; do not average failures away.

## Runtime boundary

이 문서는 object-centric 계산 계층만 설명합니다. TOW3/DDS 입력, control
authority, preflight, trajectory execution은 이 저장소의 QP 함수가 자동으로
처리하지 않습니다.

- frame 변환과 Jacobian linearization: caller/runtime
- LowCmd 변환·interpolation·watchdog·stop: downstream executor
- payload/contact/friction/physical tracking: 별도 simulator 또는 hardware evidence

관련 문서:

- [Coordinate systems](COORDINATE_SYSTEMS.md)
- [Runtime workflows](WORKFLOWS.md)
- [Safety and validation](SAFETY_AND_VALIDATION.md)
