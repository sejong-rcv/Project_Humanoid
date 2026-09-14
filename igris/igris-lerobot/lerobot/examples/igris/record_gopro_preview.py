"""Record one camera-only LeRobot episode while displaying it in Rerun."""

import argparse
import time
from datetime import datetime
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb

from lerobot.cameras.gopro import GoProCamera, GoProCameraConfig
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.feature_utils import hw_to_dataset_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip-address", required=True)
    args = parser.parse_args()
    root = Path("outputs") / f"gopro_preview_{datetime.now():%Y%m%d_%H%M%S}"
    root.mkdir(parents=True, exist_ok=False)
    config = GoProCameraConfig(ip_address=args.ip_address, width=640, height=480)
    rr.init(root.name)
    rr.spawn(memory_limit="2GiB")
    rr.set_sinks(rr.GrpcSink(), rr.FileSink(root / "preview.rrd"))
    rr.send_blueprint(rrb.Blueprint(rrb.Spatial2DView(origin="observation/images/cam_gopro")))
    dataset = LeRobotDataset.create(
        repo_id=f"local/{root.name}",
        root=root / "dataset",
        fps=30,
        features=hw_to_dataset_features({"cam_gopro": (480, 640, 3)}, "observation"),
        image_writer_threads=2,
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
    )
    try:
        with GoProCamera(config) as camera:
            start = time.monotonic()
            for index in range(300):
                frame = camera.async_read(timeout_ms=2000)
                assert frame.shape == (480, 640, 3)
                assert not frame[:60].any() and not frame[420:].any()
                rr.set_time("frame", sequence=index)
                rr.set_time("elapsed", duration=time.monotonic() - start)
                rr.log("observation/images/cam_gopro", rr.Image(frame).compress())
                dataset.add_frame(
                    {
                        "observation.images.cam_gopro": frame,
                        "task": "GoPro camera-only letterbox preview; no robot actions",
                    }
                )
        dataset.save_episode()
    finally:
        dataset.finalize()
        rr.rerun_shutdown()
    loaded = LeRobotDataset(repo_id=dataset.repo_id, root=root / "dataset", video_backend="pyav")
    assert len(loaded) == 300
    assert tuple(loaded[0]["observation.images.cam_gopro"].shape) == (3, 480, 640)
    print(f"PASS: 1 episode, 300 frames, 640x480, reloaded successfully: {root.resolve()}")


if __name__ == "__main__":
    main()
