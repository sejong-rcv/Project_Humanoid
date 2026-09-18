import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from any2any_codec import robots as rb
from any2any_codec.codec import Codec, Structure
from any2any_codec.fk import g1_tree, igris_tree


@pytest.fixture(scope="module")
def st():
    return Structure.from_assets()


@pytest.fixture(scope="module", params=["S", "linear", "exact", "linear+seg", "exact+seg"])
def codec(request, st):
    mode, _, seg = request.param.partition("+")
    return Codec(mode=mode, st=st, offsets="segment" if seg else "frame", stance="roll")


def test_structure_values(st):
    assert st.shoulder_tilt == pytest.approx(2 * np.arctan2(0.139201, 0.990264), abs=1e-4)   # ≈ 16°
    assert st.hip_tilt == pytest.approx(-np.deg2rad(10.0), abs=1e-3)
    assert st.elbow_offset == pytest.approx(-np.pi / 2, abs=0.06)
    assert st.waist_sign == -1.0 and st.wrist_twist_sign == -1.0 and st.wrist_fwd_sign == 1.0
    assert 1.05 < st.pelvis_scale < 1.2 and 1.0 < st.leg_scale < 1.3


def test_scattering_is_signed_permutation(codec):
    c = Codec(mode="S", st=codec.st)
    assert np.allclose(np.abs(c.A).sum(1), 1) and np.allclose(np.abs(c.A).sum(0), 1)
    assert c.A[rb.IGRIS_IDX["waist_yaw"], rb.G1_IDX["waist_yaw_joint"]] == -1
    assert c.A[rb.IGRIS_IDX["l_wrist_yaw"], rb.G1_IDX["left_wrist_roll_joint"]] == -1
    assert c.A[rb.IGRIS_IDX["l_elbow_pitch"], rb.G1_IDX["left_elbow_joint"]] == 1
    assert c.b[rb.IGRIS_IDX["l_elbow_pitch"]] == pytest.approx(-np.pi / 2, abs=0.06)


def test_zero_pose_maps_to_zero_pose(codec):
    """G1 zero with elbows at +π/2 (arm hanging straight) must map to the IGRIS zero pose."""
    if codec.offsets == "segment":
        pytest.skip("segment offsets deliberately shift the zero pose")
    q = np.zeros((1, 29))
    q[0, [rb.G1_IDX["left_elbow_joint"], rb.G1_IDX["right_elbow_joint"]]] = -codec.st.elbow_offset
    assert np.allclose(codec.decode(q), 0, atol=1e-9)
    assert np.allclose(codec.encode(np.zeros((1, 29))), q, atol=1e-9)


def test_round_trip(codec):
    rng = np.random.default_rng(0)
    q = rng.uniform(-0.6, 0.6, (200, 29))
    q[:, rb.G1_IDX["left_elbow_joint"]] += 1.0
    q[:, rb.G1_IDX["right_elbow_joint"]] += 1.0
    assert np.allclose(codec.encode(codec.decode(q)), q, atol=1e-8)
    qd = rng.normal(size=(50, 29))
    assert np.allclose(codec.encode_vel(codec.decode_vel(qd)), qd, atol=1e-10)


def _link_rot(tree, dof, name):
    _, rot = tree.fk(dof)
    return rot[:, tree.body_index(name)]


def test_exact_mode_matches_link_rotations(st):
    """Exact mode: the upper-arm / thigh / torso / hand link orientations of both robots coincide."""
    c = Codec(mode="exact", st=st, stance="roll")
    rng = np.random.default_rng(1)
    q = rng.uniform(-0.8, 0.8, (100, 29))
    q[:, rb.G1_IDX["left_elbow_joint"]] += 1.2
    q[:, rb.G1_IDX["right_elbow_joint"]] += 1.2
    qi = c.decode(q)
    g, ig = g1_tree(), igris_tree()
    # G1's hip_yaw_link frame carries the −10° tilt of the hip-roll link; the physically aligned thigh frame
    # (zero pose = identity, knee axis = y) is hip_yaw_link · Ry(−hip_tilt), i.e. the knee-axis frame.
    untilt = R.from_euler("y", -st.hip_tilt).as_matrix()
    pairs = [("torso_link", "torso", np.eye(3)), ("left_shoulder_yaw_link", "l_upper_arm", np.eye(3)),
             ("right_shoulder_yaw_link", "r_upper_arm", np.eye(3)),
             ("left_hip_yaw_link", "l_upper_leg", untilt), ("right_hip_yaw_link", "r_upper_leg", untilt),
             ("left_knee_link", "l_lower_leg", np.eye(3)), ("right_knee_link", "r_lower_leg", np.eye(3)),
             ("left_ankle_roll_link", "l_foot_original", np.eye(3))]
    for gb, ib, fix in pairs:
        Rg, Ri = _link_rot(g, q, gb) @ fix, _link_rot(ig, qi, ib)
        ang = R.from_matrix(np.einsum("tij,tkj->tik", Rg, Ri)).magnitude()
        assert ang.max() < 1e-3, (gb, ib, ang.max())     # 1e-3: G1 shoulder quat has ~1e-4 y/z components we drop
    # wrist: G1 hand frame relates to IGRIS wrist_connector by the constant C = Ry(-elbow_offset)
    Cm = R.from_euler("y", -st.elbow_offset).as_matrix()
    for gb, ib in (("left_wrist_yaw_link", "l_wrist_connector"), ("right_wrist_yaw_link", "r_wrist_connector")):
        Rg, Ri = _link_rot(g, q, gb), _link_rot(ig, qi, ib)
        ang = R.from_matrix(np.einsum("tij,tkj->tik", Rg @ Cm.T, Ri)).magnitude()
        assert ang.max() < 1e-3, (gb, ib, ang.max())


def test_linear_close_to_exact_for_small_angles(st):
    lin, ex = Codec("linear", st, stance="roll"), Codec("exact", st, stance="roll")
    rng = np.random.default_rng(2)
    q = rng.uniform(-0.15, 0.15, (200, 29))
    q[:, rb.G1_IDX["left_elbow_joint"]] += np.pi / 2
    q[:, rb.G1_IDX["right_elbow_joint"]] += np.pi / 2
    assert np.abs(lin.decode(q) - ex.decode(q)).max() < 0.03


def test_save_load(tmp_path, st):
    c = Codec("exact", st)
    c.save(tmp_path / "phi.json")
    c2 = Codec.load(tmp_path / "phi.json")
    q = np.random.default_rng(3).uniform(-0.5, 0.5, (10, 29))
    assert np.allclose(c.decode(q), c2.decode(q)) and np.allclose(c.A, c2.A)


def test_residual_round_trip(st):
    rng = np.random.default_rng(4)
    c = Codec("exact", st, stance="roll", res_a=rng.uniform(0.7, 1.3, 29), res_b=rng.normal(0, 0.1, 29))
    q = rng.uniform(-0.5, 0.5, (50, 29))
    q[:, [rb.G1_IDX["left_elbow_joint"], rb.G1_IDX["right_elbow_joint"]]] += 1.0
    assert np.allclose(c.encode(c.decode(q)), q, atol=1e-8)


def test_segment_offsets_values(st):
    off = st.segment_offsets()
    assert off["hip_pitch"] == pytest.approx(-np.deg2rad(8.9), abs=0.01)     # IGRIS knee sits 8.9° behind the hip axis
    assert off["knee_pitch"] == pytest.approx(np.deg2rad(9.7), abs=0.01)
    assert off["hip_pitch"] + off["knee_pitch"] + off["ankle_pitch"] == pytest.approx(0.0, abs=1e-12)
    assert abs(off["shoulder_pitch"]) < 0.05


def test_segment_mode_aligns_thigh_direction(st):
    """With segment offsets the zero-pose thigh/shank directions of both robots coincide (sagittal plane)."""
    c = Codec("exact", st, offsets="segment", stance="roll")
    q = np.zeros((1, 29))
    q[0, [rb.G1_IDX["left_elbow_joint"], rb.G1_IDX["right_elbow_joint"]]] = -st.elbow_offset
    qi = c.decode(q)
    g, ig = g1_tree(), igris_tree()
    pg, _ = g.fk(q)
    pi, _ = ig.fk(qi)
    for ga, gb, ia, ib in (("left_hip_pitch_link", "left_knee_link", "l_hip_frame", "l_lower_leg"),
                           ("left_knee_link", "left_ankle_pitch_link", "l_lower_leg", "l_ankle_frame")):
        vg = pg[0, g.body_index(gb)] - pg[0, g.body_index(ga)]
        vi = pi[0, ig.body_index(ib)] - pi[0, ig.body_index(ia)]
        ag, ai = np.arctan2(vg[0], -vg[2]), np.arctan2(vi[0], -vi[2])
        assert ag == pytest.approx(ai, abs=1e-6), (ga, gb, ag, ai)


def _walk_like(n, seed=5):
    rng = np.random.default_rng(seed)
    q = rng.uniform(-0.4, 0.4, (n, 29))
    q[:, [rb.G1_IDX["left_knee_joint"], rb.G1_IDX["right_knee_joint"]]] = rng.uniform(0.1, 0.9, (n, 2))
    q[:, [rb.G1_IDX["left_elbow_joint"], rb.G1_IDX["right_elbow_joint"]]] += 1.2
    return q


def test_stance_foot_preserves_lateral_ankle_position(st):
    from any2any_codec.stance import foot_y, G1_LEGS, IGRIS_LEGS
    q = _walk_like(100)
    for scale in (1.0, st.pelvis_scale):
        c = Codec("exact", st, stance="foot", stance_scale=scale)
        qi = c.decode(q)
        yg, yi = foot_y(g1_tree(), q, G1_LEGS), foot_y(igris_tree(), qi, IGRIS_LEGS)
        assert np.abs(yi - scale * yg).max() < 1e-6
        # foot orientation kept as in the structural (roll-copy) decode
        qi0 = Codec("exact", st, stance="roll").decode(q)
        _, r1 = igris_tree().fk(qi)
        _, r0 = igris_tree().fk(qi0)
        for b in ("l_foot_original", "r_foot_original"):
            i = igris_tree().body_index(b)
            ang = R.from_matrix(np.einsum("tij,tkj->tik", r1[:, i], r0[:, i])).magnitude()
            assert ang.max() < 0.1, ang.max()           # only the yaw component is left (a 2-dof ankle cannot yaw)


def test_stance_foot_round_trip(st):
    c = Codec("exact", st, stance="foot")
    q = _walk_like(100, seed=6)
    back = c.encode(c.decode(q))
    assert np.abs(back - q).max() < 1e-2                    # ankle yaw residual is not invertible exactly


def test_stance_widens_igris_feet(st):
    """Hip-width compensation must widen the IGRIS stance vs. copying hip roll (G1 hips are 54 mm wider)."""
    from any2any_codec.stance import foot_y, IGRIS_LEGS
    q = _walk_like(200, seed=7)
    w_roll = np.diff(foot_y(igris_tree(), Codec("exact", st, stance="roll").decode(q), IGRIS_LEGS), axis=1)[:, 0]
    w_foot = np.diff(foot_y(igris_tree(), Codec("exact", st, stance="foot", stance_scale=1.0).decode(q), IGRIS_LEGS), axis=1)[:, 0]
    assert (w_foot - w_roll).mean() < -0.04                  # left_y − right_y is negative (left is +y); more negative = wider
