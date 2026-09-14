"""Run: uv run --no-sync python tests/cameras/test_camera_only_record.py"""

from unittest.mock import patch

import numpy as np

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.robots.camera_only import CameraOnlyConfig
from lerobot.robots.igris_c import IgrisCConfig
from lerobot.robots.utils import make_robot_from_config
from lerobot.scripts.lerobot_record import RecordConfig, make_default_processors, record_loop
from lerobot.utils.feature_utils import hw_to_dataset_features
from lerobot.utils.rerun_visualization import log_rerun_data


class Camera:
    height, width = 4, 6
    is_connected = False

    def __enter__(self):
        self.is_connected = True
        return self

    def __exit__(self, *args):
        self.is_connected = False

    def async_read(self, timeout_ms):
        return np.ones((self.height, self.width, 3), dtype=np.uint8)


def main():
    config = CameraOnlyConfig(
        cameras={"head_cam": OpenCVCameraConfig(index_or_path=0, width=6, height=4, fps=30)}
    )
    RecordConfig(robot=config, dataset=DatasetRecordConfig(repo_id="local/check", single_task="check"))
    try:
        RecordConfig(
            robot=IgrisCConfig(), dataset=DatasetRecordConfig(repo_id="local/check", single_task="check")
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Ordinary robot must still require a teleoperator")
    camera = Camera()
    with patch("lerobot.robots.camera_only.make_cameras_from_configs", return_value={"head_cam": camera}):
        robot = make_robot_from_config(config)
    robot.connect()
    frames = []

    class Dataset:
        fps = 30
        features = hw_to_dataset_features(robot.observation_features, "observation")
        add_frame = staticmethod(frames.append)

    try:
        t, r, o = make_default_processors()
        record_loop(
            robot=robot,
            events={"exit_early": False},
            fps=30,
            teleop_action_processor=t,
            robot_action_processor=r,
            robot_observation_processor=o,
            dataset=Dataset(),
            control_time_s=0.08,
            single_task="camera check",
        )
        assert frames and set(frames[0]) == {"observation.images.head_cam", "task"}
        assert robot.action_features == {}
        try:
            robot.send_action({"joint": 1})
        except ValueError:
            pass
        else:
            raise AssertionError("Camera-only source must reject motion commands")
    finally:
        robot.disconnect()
    assert not camera.is_connected
    with patch("rerun.log") as log, patch("rerun.send_blueprint"):
        log_rerun_data(observation={"head_cam": camera.async_read(2000)})
        assert log.call_args.args[0] == "observation.head_cam"
        assert not log.call_args.kwargs.get("static", False), "Video frames must have timestamps"
    print("PASS: standard record loop saves camera observations without teleop/actions")


if __name__ == "__main__":
    main()
