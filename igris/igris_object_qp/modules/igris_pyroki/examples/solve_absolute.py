"""Solve one absolute pelvis-frame bimanual target."""

from igris_pyroki import BimanualIK


def main() -> None:
    ik = BimanualIK()
    q_sdk = ik.default_configuration()
    hands = ik.forward(q_sdk)
    result = ik.solve(
        q_sdk,
        left=hands.left.translated([0.02, 0.0, 0.0]),
        right=hands.right,
    )
    diagnostics = result.diagnostics
    print(
        f"success={result.success} reasons={result.reasons} "
        f"position_error={diagnostics.max_position_error_m:.6f}m "
        f"solve={diagnostics.solve_time_s * 1000.0:.1f}ms"
    )


if __name__ == "__main__":
    main()
