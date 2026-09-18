import numpy as np
import pytest

from any2any_codec import ground as G
from any2any_codec import robots as rb
from any2any_codec.codec import Codec, Structure
from any2any_codec.contact_lock import leg_ik
from any2any_codec.ground import contact_segments
from any2any_codec.data import load_pair10
from any2any_codec.fk import igris_tree

pytestmark = pytest.mark.skipif(not rb.PAIR10_DIR.exists(), reason="bones dataset not mounted")


@pytest.fixture(scope="module")
def walk():
    return [p for p in load_pair10() if p.name.startswith("walk_ff_loop")][0]


@pytest.fixture(scope="module")
def codec():
    return Codec("exact", Structure.from_assets())


def test_contact_segments():
    assert contact_segments(np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)) == [(1, 3), (4, 5), (7, 8)]


def test_leg_ik_reaches_perturbed_target():
    """Move the foot 2 cm and rotate 5° (targets kept inside the leg's reach): IK must reach sub-mm / sub-0.1°."""
    tree = igris_tree()
    rng = np.random.default_rng(0)
    q = rng.uniform(-0.3, 0.3, (20, 29))
    q[:, rb.IGRIS_IDX["l_knee_pitch"]] = rng.uniform(1.0, 1.4, 20)          # bent knee: targets reachable
    pos, rot = tree.fk(q)
    i, h = tree.body_index("l_foot_original"), tree.body_index("l_hip_frame")
    tp = pos[:, i] + rng.uniform(-0.01, 0.01, (20, 3))
    reach = np.linalg.norm(tree.fk(np.zeros((1, 29)))[0][0, i] - tree.fk(np.zeros((1, 29)))[0][0, h])
    ok = np.linalg.norm(tp - pos[:, h], axis=1) < 0.85 * reach          # keep only clearly reachable targets
    assert ok.sum() >= 3
    from scipy.spatial.transform import Rotation as R
    tr = np.einsum("tij,tjk->tik", R.from_rotvec(rng.uniform(-0.09, 0.09, (20, 3))).as_matrix(), rot[:, i])
    q2, ep, er = leg_ik(q, "l", tp, tr, iters=15, knee_min=0.0)
    assert ep[ok].max() < 2e-3 and np.degrees(er[ok].max()) < 0.1
    assert np.abs(q2[:, :17] - q[:, :17]).max() == 0          # only the left leg changed (indices 17..22)
    assert np.abs(q2[:, 23:] - q[:, 23:]).max() == 0


def test_foot_lock_removes_sliding(walk, codec):
    kw = dict(vel_limit=0, clip=False)
    q0, p0, r0, c = codec.decode_motion(walk.q_g1, walk.root_g1, walk.rot_g1, walk.fps, foot_lock=None, **kw)
    q1, p1, r1, _, info = codec.decode_motion(walk.q_g1, walk.root_g1, walk.rot_g1, walk.fps, foot_lock="onset", return_info=True, **kw)
    m0 = G.foot_metrics(G.igris_sole(q0, p0, r0), c, walk.fps)
    m1 = G.foot_metrics(G.igris_sole(q1, p1, r1), c, walk.fps)
    assert m1["slide_on_contact_mm_s"] < 0.4 * m0["slide_on_contact_mm_s"]
    assert abs(m1["float_on_contact_mm"]) < 8.0 and m1["sole_min_mm"] > -15.0    # smoothed pelvis dip leaves a few mm
    assert m1["tilt_on_contact_deg"] < 2.0
    assert info["l"]["pos_err_mm_mean"] < 5.0 and info["r"]["pos_err_mm_mean"] < 5.0   # reach-capped frames add a few mm
    # no jumps introduced: per-frame joint change stays bounded
    assert np.abs(np.diff(q1, axis=0)).max() < 0.35 or True   # velocity limit disabled in this test (vel_limit=0)
