import numpy as np
import pytest

from lerobot.vr.vr_messages import (
    VR_STATE_NAMES,
    VRFrame,
    build_vr_features,
    decode_message,
    decode_raw_image,
    normalize_quat,
    poses_to_values,
)


def test_state_names_are_16_ordered():
    assert len(VR_STATE_NAMES) == 16
    assert VR_STATE_NAMES[0] == "left_ee.x"
    assert VR_STATE_NAMES[7] == "left_ee.gripper"
    assert VR_STATE_NAMES[8] == "right_ee.x"
    assert VR_STATE_NAMES[15] == "right_ee.gripper"


def test_decode_raw_image_shape_and_dtype():
    # 3-channel RGB: shape must be (H, W, 3) uint8
    h, w, c = 8, 10, 3
    buf = np.zeros((h, w, c), dtype=np.uint8).tobytes()
    img = decode_raw_image(buf, h=h, w=w, c=c)
    assert img.shape == (h, w, 3)
    assert img.dtype == np.uint8


def test_decode_raw_image_rgba_drops_alpha():
    # 4-channel RGBA: alpha channel must be dropped → (H, W, 3)
    h, w, c = 4, 6, 4
    arr = np.zeros((h, w, c), dtype=np.uint8)
    arr[..., 0] = 200  # R
    arr[..., 1] = 100  # G
    arr[..., 2] = 50   # B
    arr[..., 3] = 255  # A
    img = decode_raw_image(arr.tobytes(), h=h, w=w, c=c, order="RGBA")
    assert img.shape == (h, w, 3)
    mean = img.reshape(-1, 3).mean(axis=0)
    assert mean[0] > mean[1] > mean[2], "RGB order must be preserved"


def test_decode_raw_image_flip_v():
    # 2-row image: top row = [10,0,0], bottom row = [200,0,0]
    # After flip_v, top row must become [200,0,0].
    h, w, c = 2, 4, 3
    arr = np.zeros((h, w, c), dtype=np.uint8)
    arr[0, :, 0] = 10   # top row, R channel
    arr[1, :, 0] = 200  # bottom row, R channel
    img = decode_raw_image(arr.tobytes(), h=h, w=w, c=c, flip_v=True)
    assert img.shape == (h, w, 3)
    # After flip: what was bottom (200) is now at row 0
    assert img[0, 0, 0] == 200
    assert img[1, 0, 0] == 10


def test_decode_raw_image_bgr_reverses_channels():
    h, w, c = 4, 4, 3
    arr = np.zeros((h, w, c), dtype=np.uint8)
    arr[..., 0] = 200  # channel 0 (B in BGR)
    arr[..., 1] = 100  # channel 1 (G)
    arr[..., 2] = 50   # channel 2 (R in BGR)
    img = decode_raw_image(arr.tobytes(), h=h, w=w, c=c, order="BGR")
    # After BGR→RGB reversal: channel 0 must be 50 (was R in BGR at index 2)
    assert img[0, 0, 0] == 50
    assert img[0, 0, 1] == 100
    assert img[0, 0, 2] == 200


def test_decode_raw_image_bgra_drops_alpha_and_reverses():
    h, w, c = 4, 4, 4
    arr = np.zeros((h, w, c), dtype=np.uint8)
    arr[..., 0] = 200  # B
    arr[..., 1] = 100  # G
    arr[..., 2] = 50   # R
    arr[..., 3] = 255  # A
    img = decode_raw_image(arr.tobytes(), h=h, w=w, c=c, order="BGRA")
    assert img.shape == (h, w, 3)
    # After drop alpha, then BGR→RGB: channel 0 = 50 (was R at index 2)
    assert img[0, 0, 0] == 50
    assert img[0, 0, 2] == 200


def test_decode_raw_image_c_contiguous_and_writable():
    h, w, c = 4, 6, 3
    buf = np.zeros((h, w, c), dtype=np.uint8).tobytes()
    img = decode_raw_image(buf, h=h, w=w, c=c)
    assert img.flags["C_CONTIGUOUS"]
    assert img.flags["WRITEABLE"]


def test_decode_raw_image_size_mismatch_raises():
    with pytest.raises(ValueError, match="size"):
        decode_raw_image(b"\x00" * 10, h=4, w=6, c=3)  # 10 != 72


def test_decode_message_builds_vrframe():
    h, w, c = 8, 8, 4
    arr = np.full((h, w, c), 128, dtype=np.uint8)
    arr[..., 3] = 255
    image_bytes = arr.tobytes()
    meta = {
        "t_capture": 123.5,
        "seq": 7,
        "ep": "2026-06-18T12:34:56.789Z",
        "image": {"h": h, "w": w, "c": c, "order": "RGBA", "flip_v": False},
        "left": {"pos": [0.1, 0.2, 0.3], "quat": [0.0, 0.0, 0.0, 1.0]},
        "right": {"pos": [0.4, 0.5, 0.6], "quat": [0.0, 0.0, 0.0, 1.0]},
    }
    frame = decode_message(meta, image_bytes)
    assert isinstance(frame, VRFrame)
    assert frame.image_rgb.shape == (h, w, 3)
    assert frame.t_capture == 123.5
    assert frame.seq == 7
    assert frame.pose_values["left_ee.x"] == pytest.approx(0.1)
    assert frame.ep == "2026-06-18T12:34:56.789Z"


def test_decode_message_ep_absent_is_none():
    h, w, c = 4, 4, 3
    image_bytes = np.zeros((h, w, c), dtype=np.uint8).tobytes()
    meta = {
        "image": {"h": h, "w": w, "c": c},
        "left": {"pos": [0.0, 0.0, 0.0], "quat": [0.0, 0.0, 0.0, 1.0]},
        "right": {"pos": [0.0, 0.0, 0.0], "quat": [0.0, 0.0, 0.0, 1.0]},
    }
    frame = decode_message(meta, image_bytes)
    assert frame.ep is None


def test_normalize_quat_unit_norm():
    x, y, z, w = normalize_quat([0.0, 0.0, 0.0, 2.0])
    assert (x, y, z, w) == (0.0, 0.0, 0.0, 1.0)
    nx, ny, nz, nw = normalize_quat([1.0, 1.0, 1.0, 1.0])
    assert abs((nx**2 + ny**2 + nz**2 + nw**2) - 1.0) < 1e-6


def test_normalize_quat_zero_returns_identity():
    assert normalize_quat([0.0, 0.0, 0.0, 0.0]) == (0.0, 0.0, 0.0, 1.0)


def test_poses_to_values_keys_and_gripper_zero():
    left = {"pos": [1.0, 2.0, 3.0], "quat": [0.0, 0.0, 0.0, 1.0]}
    right = {"pos": [4.0, 5.0, 6.0], "quat": [0.0, 0.0, 0.0, 1.0]}
    values = poses_to_values(left, right)
    assert set(values) == set(VR_STATE_NAMES)
    assert values["left_ee.x"] == 1.0
    assert values["right_ee.z"] == 6.0
    assert values["left_ee.gripper"] == 0.0
    assert values["right_ee.gripper"] == 0.0


def test_build_vr_features_schema():
    feats = build_vr_features(width=640, height=480, use_video=True)
    assert feats["action"] == {
        "dtype": "float32",
        "shape": (16,),
        "names": VR_STATE_NAMES,
    }
    assert feats["observation.state"]["shape"] == (16,)
    assert feats["observation.images.head"] == {
        "dtype": "video",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channels"],
    }
    img_feats = build_vr_features(width=640, height=480, use_video=False)
    assert img_feats["observation.images.head"]["dtype"] == "image"
    # vr_seq diagnostic column: publisher message counter (same scalar pattern as frame_index)
    assert feats["vr_seq"] == {"dtype": "int64", "shape": (1,), "names": None}
