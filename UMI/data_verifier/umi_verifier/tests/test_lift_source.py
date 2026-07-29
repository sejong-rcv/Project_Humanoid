import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from umi_verifier.lift.source import LeRobotHeadSource
from umi_verifier.lift.types import HeadTrajectoryFrame

CFG = {"lerobot": {"columns": {
    "left_pose": "left_ee_pose", "right_pose": "right_ee_pose",
    "left_grip": "left_gripper", "right_grip": "right_gripper",
    "timestamp": "timestamp", "head_pose": "head_pose"}}}


def _write(root, with_head=True):
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"fps": 15}))
    n = 3
    pose = [[0.5, 0.1, 0.9, 1.0, 0.0, 0.0, 0.0]] * n
    cols = {"timestamp": [i / 15 for i in range(n)],
            "left_ee_pose": pose, "right_ee_pose": pose,
            "left_gripper": [0.0] * n, "right_gripper": [0.0] * n}
    if with_head:
        cols["head_pose"] = [[0.13, -0.01, 1.4 + 0.01 * i, 1.0, 0.0, 0.0, 0.0]
                             for i in range(n)]
    pq.write_table(pa.table(cols), root / "data" / "chunk-000" / "episode_000000.parquet")


def test_head_frames(tmp_path):
    _write(tmp_path)
    src = LeRobotHeadSource(tmp_path, CFG)
    frames = list(src.frames("episode_000000"))
    assert len(frames) == 3 and isinstance(frames[0], HeadTrajectoryFrame)
    assert frames[2].head_pose.pos[2] == pytest.approx(1.42)
    assert frames[0].head_pose.quat[0] == 1.0   # wxyz — w 가 첫 원소
    assert frames[0].left_pose.pos[0] == 0.5    # 기존 필드 유지


def test_missing_head_column(tmp_path):
    _write(tmp_path, with_head=False)
    src = LeRobotHeadSource(tmp_path, CFG)
    with pytest.raises(ValueError, match="head_pose"):
        list(src.frames("episode_000000"))
