from __future__ import annotations

import csv
from pathlib import Path


def plot_log(input_path: str | Path, output_path: str | Path) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "plotting requires the optional dependency: pip install -e '.[plot]'"
        ) from exc

    with Path(input_path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("log is empty")

    def values(name: str) -> list[float]:
        result = []
        for row in rows:
            value = row[name]
            if value.lower() in ("true", "yes"):
                result.append(1.0)
            elif value.lower() in ("false", "no"):
                result.append(0.0)
            else:
                result.append(float(value))
        return result

    time = values("timestamp")
    figure, axes = plt.subplots(5, 1, sharex=True, figsize=(11, 13))
    axes[0].plot(time, values("position_rad"), label="measured")
    axes[0].plot(time, values("goal_position_original"), label="original goal")
    axes[0].plot(time, values("goal_position_compliant"), label="compliant goal")
    axes[0].set_ylabel("MCP position [rad]")
    axes[0].legend()

    axes[1].plot(time, values("current_A"))
    axes[1].set_ylabel("Present current [A]")

    axes[2].plot(time, values("tau_motor"), label="motor")
    axes[2].plot(time, values("tau_free"), label="free baseline")
    axes[2].plot(time, values("tau_external_filtered"), label="external MCP")
    axes[2].set_ylabel("Torque [Nm]")
    axes[2].legend()

    axes[3].step(time, values("contact"), where="post", label="contact")
    if "common_load" in rows[0]:
        axes[3].plot(time, values("common_load"), label="common load")
        axes[3].plot(time, values("differential_load"), label="differential load")
    axes[3].set_ylabel("Contact/load")
    axes[3].legend()

    axes[4].plot(time, values("temperature_C"))
    axes[4].set_ylabel("Temperature [C]")
    axes[4].set_xlabel("Time [s]")
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)
