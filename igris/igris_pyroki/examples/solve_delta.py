"""Solve one pose delta relative to the canonical default configuration."""

from igris_pyroki import BimanualIK, PoseDelta


def main() -> None:
    ik = BimanualIK()
    result = ik.solve_delta(
        ik.default_configuration(),
        left_delta=PoseDelta([0.02, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
        right_delta=PoseDelta.identity(),
        reference="default",
    )
    diagnostics = result.diagnostics
    print(
        f"success={result.success} reasons={result.reasons} "
        f"position_error={diagnostics.max_position_error_m:.6f}m "
        f"solve={diagnostics.solve_time_s * 1000.0:.1f}ms"
    )


if __name__ == "__main__":
    main()
