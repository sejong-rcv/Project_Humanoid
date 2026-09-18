"""FK must reproduce the dataset's local_body_pos from its own dof_pos (validates parser + conventions)."""
import pickle

import numpy as np
import pytest

from any2any_codec import robots
from any2any_codec.fk import g1_tree, igris_tree

pytestmark = pytest.mark.skipif(not robots.PAIR10_DIR.exists(), reason="bones dataset not mounted")
CLIPS = ["idle_001__A420.pkl", "squat_001__A360.pkl", "flip_180_R_001__A304.pkl"]


def _load(robot, clip):
    return pickle.load(open(robots.PAIR10_DIR / robot / clip, "rb"))


def test_joint_orders():
    assert tuple(g1_tree().joint_names) == robots.G1_JOINTS
    assert tuple(igris_tree().joint_names) == robots.IGRIS_JOINTS
    assert tuple(g1_tree().body_names) == robots.G1_LINK_BODY_LIST


@pytest.mark.parametrize("clip", CLIPS)
def test_g1_fk_matches_dataset(clip):
    d = _load("unitree_g1", clip)
    assert list(d["link_body_list"]) == list(robots.G1_LINK_BODY_LIST)
    lbp = g1_tree().local_body_pos(d["dof_pos"][::7], robots.G1_LINK_BODY_LIST)
    err = np.linalg.norm(lbp - d["local_body_pos"][::7], axis=-1)
    assert err.max() < 2e-3, err.max()


@pytest.mark.parametrize("clip", CLIPS)
def test_igris_fk_matches_dataset(clip):
    d = _load("igris_c", clip)
    assert list(d["link_body_list"]) == list(robots.IGRIS_LINK_BODY_LIST)
    lbp = igris_tree().local_body_pos(d["dof_pos"][::7], robots.IGRIS_TARGET_LINKS)
    err = np.linalg.norm(lbp - d["local_body_pos"][::7], axis=-1)
    assert err.max() < 2e-3, err.max()
