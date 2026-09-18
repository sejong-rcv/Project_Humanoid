import pickle

import numpy as np
import pytest

from any2any_codec import robots as rb
from any2any_codec.codec import Codec, Structure
from any2any_codec.convert import convert_file

pytestmark = pytest.mark.skipif(not rb.PAIR10_DIR.exists(), reason="bones dataset not mounted")


def test_convert_schema_and_plausibility(tmp_path):
    codec = Codec("exact", Structure.from_assets(), offsets="segment")
    src = rb.PAIR10_DIR / "unitree_g1" / "walk_ff_loop_180_R_normal_pace_001__A444.pkl"
    out = convert_file(src, tmp_path / "out.pkl", codec)
    gt = pickle.load(open(rb.PAIR10_DIR / "igris_c" / src.name, "rb"))
    assert out["dof_pos"].shape == gt["dof_pos"].shape and out["local_body_pos"].shape == gt["local_body_pos"].shape
    assert list(out["link_body_list"]) == list(gt["link_body_list"]) and out["fps"] == gt["fps"]
    lo, hi = codec.ig_lim[:, 0], codec.ig_lim[:, 1]
    assert (out["dof_pos"] >= lo - 1e-9).all() and (out["dof_pos"] <= hi + 1e-9).all()
    # root height lands near the retargeted IGRIS pelvis height
    assert abs(out["root_pos"][:, 2].mean() - gt["root_pos"][:, 2].mean()) < 0.06   # GT crouches (IK), we scale by leg ratio
    d = np.linalg.norm(out["local_body_pos"] - gt["local_body_pos"], axis=-1)
    assert d.mean() < 0.07                      # MPJPE vs the IK-retargeted GT (arms dominate)
    reloaded = pickle.load(open(tmp_path / "out.pkl", "rb"))
    assert np.allclose(reloaded["dof_pos"], out["dof_pos"])
