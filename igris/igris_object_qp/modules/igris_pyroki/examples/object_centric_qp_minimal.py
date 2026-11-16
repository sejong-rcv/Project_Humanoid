"""Command-free object-centric QP smoke example.

The synthetic 12-DoF fixture gives each hand an independent 6-DoF Jacobian.
It proves API wiring and hierarchy behavior; it is not robot validation.
"""

import numpy as np

from igris_pyroki.bimanual_object import (
    VelocityBounds,
    solve_variable_width_qp,
)


def main() -> None:
    identity = np.eye(6)
    zeros = np.zeros((6, 6))
    left_jacobian = np.column_stack((identity, zeros))
    right_jacobian = np.column_stack((zeros, identity))
    desired_object_twist = np.array([0.03, 0.0, 0.0, 0.0, 0.0, 0.1])

    result, width_rate = solve_variable_width_qp(
        left_jacobian,
        right_jacobian,
        identity,
        identity,
        np.zeros(6),
        np.zeros(6),
        desired_object_twist,
        np.zeros(12),
        np.zeros(6),
        VelocityBounds(-np.ones(12), np.ones(12), "example_velocity"),
        width_m=0.20,
        desired_width_rate=-0.02,
        dt_s=0.01,
        width_axis_world=np.array([1.0, 0.0, 0.0]),
        width_min_m=0.08,
        width_max_m=0.30,
        width_speed_m_s=0.06,
    )
    if not result.success:
        raise RuntimeError(f"QP failed: {result.reasons}")

    residual_max = float(np.max(np.abs(result.attachment_residuals)))
    print(f"success={result.success}")
    print(f"object_twist={np.array2string(result.object_twist, precision=5)}")
    print(f"width_rate_m_s={width_rate:.5f}")
    print(f"max_attachment_residual={residual_max:.3e}")


if __name__ == "__main__":
    main()
