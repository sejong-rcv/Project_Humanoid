import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from umi_verifier.config import load_config
from umi_verifier.sources.lerobot_source import LeRobotDatasetSource

def make_fixture(root, n_ep=2, n_frames=20, fps=30.0, with_grips=True):
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(
        {"fps": fps, "total_episodes": n_ep}))
    for e in range(n_ep):
        rows = {
            "timestamp": [i / fps for i in range(n_frames)],
            "left_ee_pose": [[0.5, 0.1, 0.9, 1, 0, 0, 0] for _ in range(n_frames)],
            "right_ee_pose": [[0.5 + 0.001*i, -0.1, 0.9, 1, 0, 0, 0] for i in range(n_frames)],
        }
        if with_grips:
            rows["left_gripper"] = [0.0] * n_frames
            rows["right_gripper"] = [0.0] * n_frames
        pq.write_table(pa.table(rows), root / "data" / "chunk-000" / f"episode_{e:06d}.parquet")

def test_episodes_and_frames(tmp_path):
    make_fixture(tmp_path)
    src = LeRobotDatasetSource(tmp_path, load_config())
    metas = list(src.episodes())
    assert len(metas) == 2
    assert metas[0].num_frames == 20 and metas[0].fps == 30.0
    frames = list(src.frames(metas[1].episode_id))
    assert len(frames) == 20
    assert abs(frames[5].t - 5/30) < 1e-9
    assert np.allclose(frames[3].right_pose.pos, [0.503, -0.1, 0.9])
    assert np.allclose(frames[0].left_pose.quat, [1, 0, 0, 0])
    assert frames[0].left_grip == 0.0

def test_missing_grip_columns_yield_none(tmp_path):
    make_fixture(tmp_path, with_grips=False)
    src = LeRobotDatasetSource(tmp_path, load_config())
    frames = list(src.frames(next(src.episodes()).episode_id))
    assert len(frames) == 20
    assert frames[0].left_grip is None and frames[0].right_grip is None
