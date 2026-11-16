from __future__ import annotations

import math

import numpy as np
import pytest

from igris_pyroki.bimanual_movel_conditioning import (
    SE3Target,
    SE3TargetConditioner,
    SE3TargetConditionerConfig,
)


def _rotation_z(angle: float) -> np.ndarray:
    return np.asarray([math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)])


def _angle_between(left: np.ndarray, right: np.ndarray) -> float:
    return 2.0 * math.acos(float(np.clip(abs(left @ right), 0.0, 1.0)))


def test_sub_deadband_translation_and_rotation_oscillations_hold() -> None:
    config = SE3TargetConditionerConfig(
        translation_deadband=0.01,
        rotation_deadband_rad=0.02,
        smoothing_time_constant_s=0.1,
    )
    conditioner = SE3TargetConditioner(config)
    initial = SE3Target(np.zeros(3), _rotation_z(0.0))
    conditioner.update(initial, timestamp_s=10.0)

    outputs = []
    for index in range(1, 41):
        sign = -1.0 if index % 2 else 1.0
        target = SE3Target(
            [sign * 0.009, 0.0, 0.0],
            _rotation_z(sign * 0.019),
        )
        outputs.append(conditioner.update(target, timestamp_s=10.0 + 0.01 * index))

    np.testing.assert_allclose([value.translation for value in outputs], 0.0)
    np.testing.assert_allclose(
        [value.wxyz for value in outputs], np.tile(initial.wxyz, (40, 1))
    )


def test_quaternion_sign_flips_are_invariant() -> None:
    conditioner = SE3TargetConditioner()
    quaternion = _rotation_z(0.7)
    first = conditioner.update(SE3Target(np.zeros(3), quaternion), timestamp_s=0.0)

    for index in range(1, 20):
        sign = -1.0 if index % 2 else 1.0
        output = conditioner.update(
            SE3Target(np.zeros(3), sign * quaternion),
            timestamp_s=0.01 * index,
        )
        np.testing.assert_allclose(output.wxyz, first.wxyz, atol=1.0e-14)


def test_large_steps_smooth_and_converge_without_deadband_bias() -> None:
    conditioner = SE3TargetConditioner(
        SE3TargetConditionerConfig(
            translation_deadband=0.01,
            rotation_deadband_rad=0.02,
            smoothing_time_constant_s=0.2,
        )
    )
    initial = SE3Target(np.zeros(3), _rotation_z(0.0))
    goal = SE3Target([1.0, -0.5, 0.25], _rotation_z(1.2))
    conditioner.update(initial, timestamp_s=0.0)
    first = conditioner.update(goal, timestamp_s=0.02)

    assert np.all(np.abs(first.translation) < np.abs(goal.translation))
    assert 0.0 < _angle_between(initial.wxyz, first.wxyz) < 1.2
    previous_error = np.linalg.norm(first.translation - goal.translation)
    output = first
    for index in range(2, 302):
        output = conditioner.update(goal, timestamp_s=0.02 * index)
        error = np.linalg.norm(output.translation - goal.translation)
        assert error <= previous_error + 1.0e-14
        previous_error = error

    np.testing.assert_allclose(output.translation, goal.translation, atol=1.0e-12)
    assert _angle_between(output.wxyz, goal.wxyz) <= 1.0e-7
    assert conditioner.last_dt_s == pytest.approx(0.02)


def test_smoothing_is_dt_aware() -> None:
    config = SE3TargetConditionerConfig(
        translation_deadband=0.0,
        rotation_deadband_rad=0.0,
        smoothing_time_constant_s=0.2,
    )
    initial = SE3Target(np.zeros(3), _rotation_z(0.0))
    target = SE3Target(np.ones(3), _rotation_z(1.0))
    short = SE3TargetConditioner(config)
    long = SE3TargetConditioner(config)
    short.update(initial, timestamp_s=0.0)
    long.update(initial, timestamp_s=0.0)

    short_output = short.update(target, timestamp_s=0.01)
    long_output = long.update(target, timestamp_s=0.10)

    assert np.linalg.norm(long_output.translation) > np.linalg.norm(
        short_output.translation
    )
    assert _angle_between(initial.wxyz, long_output.wxyz) > _angle_between(
        initial.wxyz, short_output.wxyz
    )


def test_non_monotonic_timestamp_is_rejected_without_advancing_state() -> None:
    conditioner = SE3TargetConditioner()
    initial = SE3Target(np.zeros(3), _rotation_z(0.0))
    conditioner.update(initial, timestamp_s=1.0)

    with pytest.raises(ValueError):
        conditioner.update(initial, timestamp_s=1.0)
    assert conditioner.output is initial
