"""Export the exact shared pose trajectories and render them without robot I/O."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from lerobot.robots.igris_c.act_direct import InterpolatedTarget
from lerobot.robots.igris_c.act_pregrasp import ARMS, UPPER_BODY
from lerobot.robots.igris_c.igris_c import joint_names
from lerobot.robots.igris_c.record_poses import STEPS, RecordPoses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-config", default="examples/igris/record_poses.json")
    parser.add_argument("--control-config", default="examples/igris/act_inference_1kg40.yaml")
    parser.add_argument("--model", type=Path, required=True, help="Fixed-hand IGRIS-C MJCF")
    parser.add_argument(
        "--render-python", default=sys.executable, help="Python with MuJoCo, NumPy and Pillow"
    )
    args = parser.parse_args()
    poses = RecordPoses(args.pose_config)
    cfg = yaml.safe_load(Path(args.control_config).read_text())
    params = yaml.safe_load(Path(cfg["controller_params"]).read_text())["igris_c_param_server"][
        "ros__parameters"
    ]
    limits = (np.array(params["position_min"]), np.array(params["position_max"]))
    poses.preview_dir.mkdir(parents=True, exist_ok=True)
    # Nominal Home start; actual execution always starts from fresh feedback.
    q = np.zeros(31)
    q[ARMS] = poses.home
    initial = q.copy()
    steps = []

    def target(start):
        return InterpolatedTarget(
            start, SimpleNamespace(owned=tuple(UPPER_BODY), fps=15), UPPER_BODY, limits, cfg
        )

    for key, name, description in STEPS:
        directory = poses.preview_dir / key
        directory.mkdir(exist_ok=True)
        resets = poses.prepare(key, target, q, np.ones(31), np.ones(31), directory, execute=False)
        frames, phases = [], []
        for segment, reset in enumerate(resets):
            samples = reset.curve.sample(
                np.linspace(0, reset.curve.duration_s, round(reset.curve.duration_s * 20) + 1)
            )
            np.testing.assert_allclose(samples[0], reset.q, atol=1e-12)
            np.testing.assert_allclose(samples[-1], reset.goal, atol=1e-12)
            for frame in samples:
                reset.target._positions(frame)
            frames.extend(samples.tolist())
            phases.extend([segment + 1] * len(samples))
            frames.extend([reset.goal.tolist()] * 10)
            phases.extend([segment + 1] * 10)
        q = resets[-1].goal.copy()
        steps.append(
            {"id": key, "name": name, "description": description, "frames": frames, "segments": phases}
        )
    assert q[0] == 0 and np.array_equal(q[ARMS], poses.home)
    data = {
        "profile_sha256": poses.sha256,
        "shoulder_lift_deg": poses.data["shoulder_lift_deg"],
        "joint_names": joint_names(),
        "fps": 20,
        "initial": initial.tolist(),
        "steps": steps,
        "hardware_executed": False,
        "dds_writes": 0,
        "physics_steps": 0,
    }
    path = poses.preview_dir / "trajectories.json"
    path.write_text(json.dumps(data) + "\n")
    subprocess.run(
        [
            args.render_python,
            str(Path(__file__).with_name("render_record_pose_previews.py")),
            "--trajectories",
            str(path),
            "--model",
            str(args.model),
        ],
        check=True,
    )
    print(poses.preview_dir)


if __name__ == "__main__":
    main()
