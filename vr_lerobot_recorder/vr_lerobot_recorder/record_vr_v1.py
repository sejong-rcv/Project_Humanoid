#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Record a LeRobotDataset from a VR pose stream and local USB cameras.

No robot, no IK: hand and head poses are recorded directly as ``observation.state`` and (with a
1-frame shift) as ``action``. ``use_vr_head_image`` selects the VR image or the local OpenCV
camera named ``head`` for ``observation.images.head``.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from lerobot.utils.keyboard_input import init_keyboard_listener, is_headless
from lerobot.cameras import make_cameras_from_configs
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.configs import parser
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.datasets import LeRobotDataset, VideoEncodingManager
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data
from vr_lerobot_recorder.vr_messages import build_vr_features
from vr_lerobot_recorder.vr_receiver import VRReceiver, VRReceiverConfig


HEAD_CAPTURE_SIZE = (640, 480)
HEAD_OUTPUT_SIZE = (320, 240)


USB_CAMERA_CONFIGS = {
    "wrist_right_post": OpenCVCameraConfig(index_or_path=4, width=320, height=240, fps=30),
    "wrist_right_cur":  OpenCVCameraConfig(index_or_path=3, width=320, height=240, fps=30),
    "wrist_left_post":  OpenCVCameraConfig(index_or_path=2, width=320, height=240, fps=30),
    "wrist_left_cur":   OpenCVCameraConfig(index_or_path=1, width=320, height=240, fps=30),
    # Open at 4:3 640x480, then downscale in software to preserve its wider mode's composition.
    "head":             OpenCVCameraConfig(index_or_path=0, width=HEAD_CAPTURE_SIZE[0], height=HEAD_CAPTURE_SIZE[1], fps=30),
}


class FrameShifter:
    """Builds dataset frames, optionally shifting the action one step ahead of the observation.

    With ``shift_action=True`` (default), ``push`` returns the frame for the *previous*
    observation paired with the *current* pose as its action (``action[t] = pose[t+1]``),
    and returns ``None`` on the first push (no completed pair yet). The final, un-paired
    observation of an episode is dropped (never emitted).
    """

    def __init__(self, features: dict[str, dict], task: str, shift_action: bool = True):
        self.features = features
        self.task = task
        self.shift_action = shift_action
        self._pending_obs_frame: dict[str, Any] | None = None

    def push(
        self,
        obs_values: dict[str, Any],
        pose_values: dict[str, float],
        vr_seq: int | None = None,
    ) -> dict[str, Any] | None:
        obs_frame = build_dataset_frame(self.features, obs_values, prefix=OBS_STR)
        if "vr_seq" in self.features:
            # build_dataset_frame only emits float32/image features, so inject the int64
            # scalar diagnostic here. It rides with the observation through the shift.
            obs_frame["vr_seq"] = np.array([vr_seq if vr_seq is not None else -1], dtype=np.int64)
        action_frame = build_dataset_frame(self.features, pose_values, prefix=ACTION)
        if not self.shift_action:
            return {**obs_frame, **action_frame, "task": self.task}

        completed: dict[str, Any] | None = None
        if self._pending_obs_frame is not None:
            completed = {**self._pending_obs_frame, **action_frame, "task": self.task}
        self._pending_obs_frame = obs_frame
        return completed

    def reset(self) -> None:
        self._pending_obs_frame = None


def vr_record_loop(
    receiver,
    cameras,
    events: dict[str, bool],
    *,
    fps: int,
    control_time_s: float,
    task: str,
    dataset=None,
    shift_action: bool = True,
    display_data: bool = False,
    display_compressed_images: bool = False,
    get_timeout_ms: float = 1000,
    use_vr_head_image: bool = True,
) -> None:
    """Run one fps-paced loop. If ``dataset`` is None, runs an idle/reset phase (no frames written)."""
    control_interval = 1.0 / fps
    shifter = FrameShifter(dataset.features, task, shift_action) if dataset is not None else None
    last_seq: int | None = None
    stale_count = 0
    last_ep = object()  # sentinel: guaranteed != any real ep value
    last_camera_frames: dict[str, Any] = {}
    observation_frame_index = 0
    start_t = time.perf_counter()
    timestamp = 0.0
    while timestamp < control_time_s:
        loop_t = time.perf_counter()
        if events["exit_early"]:
            events["exit_early"] = False
            break

        try:
            vr = receiver.get_latest(timeout_ms=get_timeout_ms)
        except TimeoutError:
            logging.warning("No VR frame within timeout; skipping tick.")
            timestamp = time.perf_counter() - start_t
            continue

        if vr.seq is not None and vr.seq == last_seq:
            stale_count += 1
            if stale_count % 30 == 0:
                logging.warning(f"VR stream stale: same frame seq={vr.seq} reused {stale_count} times.")
        else:
            stale_count = 0
        last_seq = vr.seq

        if vr.ep != last_ep:
            logging.info(f"[VR] episode marker: ep={vr.ep!r}")
            last_ep = vr.ep

        camera_frames = {}
        for name, camera in cameras.items():
            frame = camera.read_latest(max_age_ms=200)
            if dataset is not None and frame is last_camera_frames.get(name):
                logging.warning(
                    f"LeRobot frame_index={observation_frame_index}: "
                    f"{name} reused the previous camera frame."
                )
            last_camera_frames[name] = frame
            if name == "head":
                frame = cv2.resize(frame, HEAD_OUTPUT_SIZE, interpolation=cv2.INTER_AREA)
            camera_frames[name] = frame

        obs_values = {**camera_frames, **vr.pose_values}
        if use_vr_head_image:
            if vr.image_rgb is None:
                raise RuntimeError("VR head image is enabled, but the publisher sent a pose-only message.")
            obs_values["head"] = vr.image_rgb

        if display_data:
            log_rerun_data(
                observation=obs_values,
                action=vr.pose_values,
                compress_images=display_compressed_images,
            )

        if dataset is not None:
            frame = shifter.push(obs_values, vr.pose_values, vr_seq=vr.seq)
            if frame is not None:
                dataset.add_frame(frame)
            observation_frame_index += 1

        dt_s = time.perf_counter() - loop_t
        sleep_time_s = control_interval - dt_s
        if sleep_time_s < 0:
            logging.warning(
                f"VR record loop running slower ({1 / max(dt_s, 1e-9):.1f} Hz) than target FPS ({fps} Hz)."
            )
        precise_sleep(max(sleep_time_s, 0.0))
        timestamp = time.perf_counter() - start_t


@dataclass
class RecordVRConfig:
    dataset: DatasetRecordConfig
    vr: VRReceiverConfig = field(default_factory=VRReceiverConfig)
    # True: ZMQ VR image is observation.images.head. False: local OpenCV camera named "head" is used.
    use_vr_head_image: bool = False
    # Shift action one frame ahead of the observation (action[t] = pose[t+1]).
    shift_action: bool = True
    # Visualize observations + actions live in Rerun.
    display_data: bool = False
    display_ip: str | None = None
    display_port: int | None = None
    display_compressed_images: bool = False
    play_sounds: bool = True
    resume: bool = False


def record_vr(cfg: RecordVRConfig) -> LeRobotDataset:
    init_logging()

    # These are fixed for VR recording (flags intentionally omitted from the docs/CLI):
    # public repo by default, always encode video, always show live data in Rerun.
    if cfg.dataset.private is None:
        cfg.dataset.private = False
    cfg.dataset.video = True
    cfg.display_data = True

    if cfg.display_data:
        init_rerun(session_name="vr_recording", ip=cfg.display_ip, port=cfg.display_port)
    display_compressed_images = (
        True
        if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
        else cfg.display_compressed_images
    )

    image_writer_threads = cfg.dataset.num_image_writer_threads_per_camera

    receiver = VRReceiver(cfg.vr)
    camera_configs = dict(USB_CAMERA_CONFIGS)
    if cfg.use_vr_head_image:
        camera_configs.pop("head", None)
    elif "head" not in camera_configs:
        raise ValueError('use_vr_head_image=False requires USB_CAMERA_CONFIGS["head"].')
    cameras = make_cameras_from_configs(camera_configs)
    dataset: LeRobotDataset | None = None
    listener = None
    try:
        receiver.connect()  # connect first so the feature resolution matches the actual stream
        for camera in cameras.values():
            camera.connect()
        if cfg.use_vr_head_image and (receiver.width is None or receiver.height is None):
            raise ValueError("use_vr_head_image=True requires the Unity publisher to send an image.")
        features = build_vr_features(
            receiver.width,
            receiver.height,
            use_video=cfg.dataset.video,
            include_vr_head_image=cfg.use_vr_head_image,
        )
        for name, camera in cameras.items():
            height, width = (
                (HEAD_OUTPUT_SIZE[1], HEAD_OUTPUT_SIZE[0])
                if name == "head"
                else (camera.height, camera.width)
            )
            features[f"observation.images.{name}"] = {
                "dtype": "video" if cfg.dataset.video else "image",
                "shape": (height, width, 3),
                "names": ["height", "width", "channels"],
            }

        if cfg.resume:
            dataset = LeRobotDataset.resume(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                rgb_encoder=cfg.dataset.rgb_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
                image_writer_processes=cfg.dataset.num_image_writer_processes,
                image_writer_threads=image_writer_threads,
            )
        else:
            repo_name = cfg.dataset.repo_id.split("/", 1)[-1]
            if repo_name.startswith("eval_"):
                raise ValueError("Dataset names starting with 'eval_' are reserved for policy evaluation.")
            dataset = LeRobotDataset.create(
                cfg.dataset.repo_id,
                cfg.dataset.fps,
                root=cfg.dataset.root,
                robot_type="vr",
                features=features,
                use_videos=cfg.dataset.video,
                image_writer_processes=cfg.dataset.num_image_writer_processes,
                image_writer_threads=image_writer_threads,
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                rgb_encoder=cfg.dataset.rgb_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
            )

        listener, events = init_keyboard_listener()

        with VideoEncodingManager(dataset):
            recorded_episodes = 0
            while recorded_episodes < cfg.dataset.num_episodes and not events["stop_recording"]:
                log_say(f"Recording episode {dataset.num_episodes}", cfg.play_sounds)
                vr_record_loop(
                    receiver,
                    cameras,
                    events,
                    fps=cfg.dataset.fps,
                    control_time_s=cfg.dataset.episode_time_s,
                    task=cfg.dataset.single_task,
                    dataset=dataset,
                    shift_action=cfg.shift_action,
                    display_data=cfg.display_data,
                    display_compressed_images=display_compressed_images,
                    get_timeout_ms=cfg.vr.timeout_ms,
                    use_vr_head_image=cfg.use_vr_head_image,
                )

                if (
                    not events["stop_recording"]
                    and ((recorded_episodes < cfg.dataset.num_episodes - 1) or events["rerecord_episode"])
                    and cfg.dataset.reset_time_s > 0
                ):
                    log_say("Reset the environment", cfg.play_sounds)
                    vr_record_loop(
                        receiver,
                        cameras,
                        events,
                        fps=cfg.dataset.fps,
                        control_time_s=cfg.dataset.reset_time_s,
                        task=cfg.dataset.single_task,
                        dataset=None,
                        display_data=cfg.display_data,
                        display_compressed_images=display_compressed_images,
                        get_timeout_ms=cfg.vr.timeout_ms,
                        use_vr_head_image=cfg.use_vr_head_image,
                    )

                if events["rerecord_episode"]:
                    log_say("Re-record episode", cfg.play_sounds)
                    events["rerecord_episode"] = False
                    events["exit_early"] = False
                    dataset.clear_episode_buffer()
                    continue

                dataset.save_episode()
                recorded_episodes += 1
    finally:
        log_say("Stop recording", cfg.play_sounds, blocking=True)
        if dataset is not None:
            dataset.finalize()
        if receiver.is_connected:
            receiver.disconnect()
        for camera in cameras.values():
            if camera.is_connected:
                camera.disconnect()
        if not is_headless() and listener is not None:
            listener.stop()
        if cfg.dataset.push_to_hub:
            if dataset is not None and dataset.num_episodes > 0:
                dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)
            else:
                logging.warning("No episodes saved — skipping push to hub")
        log_say("Exiting", cfg.play_sounds)

    return dataset


@parser.wrap()
def _record_vr_cli(cfg: RecordVRConfig) -> LeRobotDataset:
    return record_vr(cfg)


def main():
    _record_vr_cli()


if __name__ == "__main__":
    main()
