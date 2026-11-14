from __future__ import annotations

from pathlib import Path

from calibration import HomePose
from scene import RobotSource, build_scene


def test_scene_supports_documented_screenshot_size() -> None:
    vr_root = Path(__file__).resolve().parents[2]
    streaming = vr_root / "Assets/StreamingAssets"
    home = HomePose.model_validate_json(
        (streaming / "RobotMarkerCalibrationInputs/igris_c/robot_qpos.json").read_text()
    )
    model = build_scene(
        RobotSource(
            streaming / "Robots/igris_c/igris_c.urdf",
            vr_root / "Assets/Robots/igris_c",
            home,
        ),
        vr_root / (
            "Assets/PassthroughCameraApiSamples/DataCollection/Resources/"
            "ViveTracker/vr_tracker_vive_3_0.obj"
        ),
    )

    assert model.vis.global_.offwidth >= 1200
    assert model.vis.global_.offheight >= 900
    assert min(model.vis.headlight.ambient) >= 0.4
