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

"""Pure decoding + schema helpers for the VR data-collection pipeline (no ZMQ, no I/O)."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Fixed, ordered 23-float state/action layout. Hand grippers are always 0.0 in v1.
VR_STATE_NAMES: list[str] = [
    "left_ee.x",
    "left_ee.y",
    "left_ee.z",
    "left_ee.qx",
    "left_ee.qy",
    "left_ee.qz",
    "left_ee.qw",
    "left_ee.gripper",
    "right_ee.x",
    "right_ee.y",
    "right_ee.z",
    "right_ee.qx",
    "right_ee.qy",
    "right_ee.qz",
    "right_ee.qw",
    "right_ee.gripper",
    "head.x",
    "head.y",
    "head.z",
    "head.qx",
    "head.qy",
    "head.qz",
    "head.qw",
]


@dataclass
class VRFrame:
    """A single decoded VR frame: optional head image + both hand poses + head pose."""

    image_rgb: np.ndarray | None = None  # (H, W, 3) uint8 when the publisher includes an image
    pose_values: dict[str, float] = field(default_factory=dict)  # keys == VR_STATE_NAMES
    t_capture: float = 0.0
    seq: int | None = None
    ep: str | float | None = None


def decode_raw_image(buf: bytes, h: int, w: int, c: int, order: str = "RGB", flip_v: bool = False) -> np.ndarray:
    """Reshape a raw uint8 pixel buffer into an (H, W, 3) RGB top-down C-contiguous array."""
    arr = np.frombuffer(buf, dtype=np.uint8)
    if arr.size != h * w * c:
        raise ValueError(
            f"Buffer size mismatch: got {arr.size} bytes, expected {h * w * c} (h={h}, w={w}, c={c})"
        )
    arr = arr.reshape(h, w, c)
    if flip_v:
        arr = arr[::-1]
    if c == 4:
        arr = arr[..., :3]
    if order.startswith("BGR"):
        arr = arr[..., ::-1]
    # np.array ensures a writable C-contiguous copy (frombuffer result is read-only).
    return np.array(arr)


def normalize_quat(quat: Sequence[float]) -> tuple[float, float, float, float]:
    """Normalize a scalar-last [x, y, z, w] quaternion. Returns identity if near zero."""
    x, y, z, w = (float(v) for v in quat)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-8:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / norm, y / norm, z / norm, w / norm)


def poses_to_values(left: dict[str, Any], right: dict[str, Any], head: dict[str, Any]) -> dict[str, float]:
    """Flatten both hand poses and head pose into the ordered 23-key state/action dict."""
    values: dict[str, float] = {}
    for side, ctrl in (("left", left), ("right", right)):
        pos = ctrl["pos"]
        qx, qy, qz, qw = normalize_quat(ctrl["quat"])
        values[f"{side}_ee.x"] = float(pos[0])
        values[f"{side}_ee.y"] = float(pos[1])
        values[f"{side}_ee.z"] = float(pos[2])
        values[f"{side}_ee.qx"] = qx
        values[f"{side}_ee.qy"] = qy
        values[f"{side}_ee.qz"] = qz
        values[f"{side}_ee.qw"] = qw
        values[f"{side}_ee.gripper"] = 0.0
    head_pos = head["pos"]
    head_qx, head_qy, head_qz, head_qw = normalize_quat(head["quat"])
    values["head.x"] = float(head_pos[0])
    values["head.y"] = float(head_pos[1])
    values["head.z"] = float(head_pos[2])
    values["head.qx"] = head_qx
    values["head.qy"] = head_qy
    values["head.qz"] = head_qz
    values["head.qw"] = head_qw
    return values


def decode_message(meta: dict, image_bytes: bytes | None = None) -> VRFrame:
    """Decode a pose-only or image-plus-pose VR message into a VRFrame."""
    image_rgb = None
    if image_bytes is not None:
        img_meta = meta["image"]
        h = img_meta["h"]
        w = img_meta["w"]
        c = img_meta["c"]
        order = img_meta.get("order", "RGB")
        flip_v = img_meta.get("flip_v", False)
        image_rgb = decode_raw_image(image_bytes, h=h, w=w, c=c, order=order, flip_v=flip_v)
    return VRFrame(
        image_rgb=image_rgb,
        pose_values=poses_to_values(meta["left"], meta["right"], meta["head"]),
        t_capture=float(meta.get("t_capture", 0.0)),
        seq=meta.get("seq"),
        ep=meta.get("ep"),
    )


def build_vr_features(
    width: int | None = None,
    height: int | None = None,
    use_video: bool = True,
    include_vr_head_image: bool = True,
) -> dict[str, dict]:
    """Build pose features and, optionally, the VR head-image feature for the recorder."""
    features = {
        "action": {
            "dtype": "float32",
            "shape": (len(VR_STATE_NAMES),),
            "names": VR_STATE_NAMES,
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (len(VR_STATE_NAMES),),
            "names": VR_STATE_NAMES,
        },
        # VR publisher message counter, recorded per frame for stream traceability
        # (effective rate = unique vr_seq / frames; gaps reveal drops). Same scalar
        # pattern as DEFAULT_FEATURES.frame_index. Filled with -1 if the message lacks `seq`.
        "vr_seq": {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        },
    }
    if include_vr_head_image:
        if width is None or height is None:
            raise ValueError("VR head image features require a received image resolution.")
        features["observation.images.head"] = {
            "dtype": "video" if use_video else "image",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        }
    return features
