import numpy as np
import pytest

from any2any_codec import ground as G
from any2any_codec import robots as rb
from any2any_codec.codec import Codec, Structure
from any2any_codec.data import load_pair10

pytestmark = pytest.mark.skipif(not rb.PAIR10_DIR.exists(), reason="bones dataset not mounted")


@pytest.fixture(scope="module")
def walk():
    return [p for p in load_pair10() if p.name.startswith("walk_ff_loop")][0]


@pytest.fixture(scope="module")
def codec():
    return Codec("exact", Structure.from_assets())


def test_sole_geometry_matches_standing_height():
    """At the zero pose the sole must sit at z=0 when the pelvis is at the keyframe height (both robots)."""
    z = np.zeros((1, 29))
    sg = G.g1_sole(z, np.array([[0, 0, rb.G1_PELVIS_HEIGHT]]), np.array([[0, 0, 0, 1.0]]))
    si = G.igris_sole(z, np.array([[0, 0, rb.IGRIS_PELVIS_HEIGHT]]), np.array([[0, 0, 0, 1.0]]))
    assert abs(sg[..., 2].min()) < 0.012 and abs(si[..., 2].min()) < 0.012


def test_contact_detection_on_walking(walk):
    sole = G.g1_sole(walk.q_g1, walk.root_g1, walk.rot_g1)
    c = G.contact_from_source(sole, walk.fps)
    frac = c.mean(0)
    assert 0.3 < frac[0] < 0.9 and 0.3 < frac[1] < 0.9          # single-support phases alternate
    assert (c.sum(1) == 0).mean() < 0.3                          # walking: rarely airborne


def test_root_z_track_puts_lowest_sole_on_target(walk, codec):
    q, pos, rot, contact = codec.decode_motion(walk.q_g1, walk.root_g1, walk.rot_g1, walk.fps, foot_lock=None, ground="track")
    low = G.igris_sole(q, pos, rot)[..., 2].min(axis=(1, 2))
    src = np.maximum(G.g1_sole(walk.q_g1, walk.root_g1, walk.rot_g1)[..., 2].min(axis=(1, 2)), 0.0)
    assert np.abs(low - src).max() < 1e-6
    assert low.min() > -1e-6                                    # never penetrates


def test_velocity_limit():
    q = np.zeros((10, 29))
    q[5:] = 1.0
    out = G.velocity_limit(q, fps=30.0, vmax=3 * np.pi)
    assert np.abs(np.diff(out, axis=0)).max() <= 3 * np.pi / 30 + 1e-12
    assert np.allclose(out[-1], 1.0)                            # reaches the target eventually


def test_foot_flat_reduces_tilt_on_contact(walk, codec):
    kw = dict(vel_limit=0, clip=False, foot_lock=None)
    q0, p0, r0, c = codec.decode_motion(walk.q_g1, walk.root_g1, walk.rot_g1, walk.fps, foot_flat=False, **kw)
    q1, p1, r1, _ = codec.decode_motion(walk.q_g1, walk.root_g1, walk.rot_g1, walk.fps, foot_flat=True, **kw)
    m0 = G.foot_metrics(G.igris_sole(q0, p0, r0), c, walk.fps)
    m1 = G.foot_metrics(G.igris_sole(q1, p1, r1), c, walk.fps)
    assert m1["tilt_on_contact_deg"] < m0["tilt_on_contact_deg"] and m1["tilt_on_contact_deg"] < 2.0
    # only ankle joints changed
    changed = np.where(np.abs(q1 - q0).max(0) > 1e-9)[0]
    assert set(changed) <= {rb.IGRIS_IDX[n] for n in ("l_ankle_pitch", "l_ankle_roll", "r_ankle_pitch", "r_ankle_roll")}


def test_leg_xy_scale_reduces_sliding(walk, codec):
    kw = dict(foot_flat=False, vel_limit=0, clip=False, foot_lock=None)
    out = {}
    for xs in ("pelvis", "leg"):
        q, p, r, c = codec.decode_motion(walk.q_g1, walk.root_g1, walk.rot_g1, walk.fps, xy_scale=xs, **kw)
        out[xs] = G.foot_metrics(G.igris_sole(q, p, r), c, walk.fps)["slide_on_contact_mm_s"]
    assert out["leg"] < out["pelvis"]
