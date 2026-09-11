"""Solve one absolute pelvis-frame upper-body target."""

from igris_ik import UpperBodyIK, UpperBodyTargets


def main() -> None:
    ik = UpperBodyIK()
    q_sdk = ik.default_configuration()
    ik.warmup(q_sdk)
    targets = ik.forward(q_sdk)
    result = ik.solve(
        q_sdk,
        UpperBodyTargets(
            left=targets.left.translated([0.0, 0.02, 0.0]),
            right=targets.right,
            head=targets.head,
        ),
    )
    diagnostics = result.diagnostics
    print(
        f"success={result.success} reasons={result.reasons} "
        f"position_error={diagnostics.max_hand_position_error_m:.6f}m "
        f"solve={diagnostics.solve_time_s * 1000.0:.1f}ms"
    )


if __name__ == "__main__":
    main()
