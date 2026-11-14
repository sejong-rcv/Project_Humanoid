#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts.lerobot_dataset_viz import get_joint_series, visualize_dataset


@pytest.mark.skip("TODO: add dummy videos")
def test_visualize_local_dataset(tmp_path, lerobot_dataset_factory):
    root = tmp_path / "dataset"
    output_dir = tmp_path / "outputs"
    dataset = lerobot_dataset_factory(root=root)
    rrd_path = visualize_dataset(
        dataset,
        episode_index=0,
        batch_size=32,
        save=True,
        output_dir=output_dir,
    )
    assert rrd_path.exists()


def test_joint_replay_groups_named_joint_tau_and_keeps_coupled_motors_separate(tmp_path):
    pytest.importorskip("rerun")
    names = {
        "action": ["right_wrist_roll.pos", "right_wrist_pitch.pos"],
        "observation.state": ["right_wrist_roll.pos", "right_wrist_pitch.pos"],
        "observation.joint_tau_est_Nm": ["right_wrist_pitch", "right_wrist_roll"],
        "observation.motor_tau_est_Nm": ["right_wrist_front_motor", "right_wrist_back_motor"],
    }
    dataset = LeRobotDataset.create(
        "test/named_torque",
        fps=15,
        root=tmp_path / "dataset",
        features={key: {"dtype": "float32", "shape": (2,), "names": value} for key, value in names.items()},
    )
    dataset.add_frame(
        {key: np.array([2 * index + 1, 2 * index + 2], dtype=np.float32) for index, key in enumerate(names)}
        | {"task": "replay"}
    )
    dataset.save_episode()
    dataset.finalize()
    dataset = LeRobotDataset(dataset.repo_id, root=dataset.root)
    with patch("rerun.log") as log:
        path = visualize_dataset(dataset, 0, save=True, output_dir=tmp_path / "outputs")
    assert path.is_file()
    values = {call.args[0]: call.args[1].scalars.as_arrow_array().to_pylist() for call in log.call_args_list}
    assert values["joints/right_wrist_roll/action"] == [1.0]
    assert values["joints/right_wrist_roll/state"] == [3.0]
    assert values["joints/right_wrist_roll/joint_tau_est_Nm"] == [6.0]
    assert values["motors/right_wrist_front_motor/motor_tau_est_Nm"] == [7.0]
    assert values["motors/right_wrist_back_motor/motor_tau_est_Nm"] == [8.0]
    assert not any(
        "motors/right_wrist_roll/" in key or key.endswith("/motor_tau_est_Nm") and key.startswith("joints/")
        for key in values
    )


def test_replay_does_not_invent_joint_labels_for_unnamed_torque():
    dataset = SimpleNamespace(
        features={
            "observation.joint_tau_est_Nm": {"dtype": "float32", "shape": (31,)},
            "observation.state": {"dtype": "float32", "shape": (1,), "names": ["joint.pos"]},
        }
    )
    assert get_joint_series(dataset) == {}
