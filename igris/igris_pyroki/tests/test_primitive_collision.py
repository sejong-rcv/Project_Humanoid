"""Native primitive replacement must agree with geometry and all solver consumers."""
from copy import deepcopy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from igris_pyroki.solver import BimanualIK


def specs():
    return {
        "torso": dict(shape="box", center=[0., 0., .14], size_m=[.21, .23, .28]),
        "l_upper_arm": dict(shape="capsule", center=[0., 0., -.15], radius_m=.048, length_m=.176),
        "r_upper_arm": dict(shape="capsule", center=[0., 0., -.15], radius_m=.048, length_m=.176),
    }


def test_three_torso_boxes_preserve_bounds_and_roundtrip_edits():
    from igris_pyroki.primitive_collision import split_torso_boxes, preview_shapes, pack_preview_shapes
    original = specs()
    value = split_torso_boxes(original)
    assert original == specs()
    assert len(value["torso"]) == 3
    centers = np.asarray([s["center"] for s in value["torso"]])
    sizes = np.asarray([s["size_m"] for s in value["torso"]])
    np.testing.assert_allclose((centers-sizes/2).min(axis=0), [-.105, -.115, 0.], atol=1e-15)
    np.testing.assert_allclose((centers+sizes/2).max(axis=0), [.105, .115, .28])
    np.testing.assert_allclose(centers[:-1, 2]-sizes[:-1, 2]/2,
                               centers[1:, 2]+sizes[1:, 2]/2)
    flat = preview_shapes(value)
    flat["torso_upper"]["size_m"][0] = .19
    restored = pack_preview_shapes(flat)
    assert restored["torso"][0]["size_m"][0] == .19
    assert restored["torso"][1]["size_m"][0] == .21
    assert restored["l_upper_arm"] == original["l_upper_arm"]


def test_three_torso_boxes_all_participate_in_fk_and_path_check():
    from igris_pyroki.primitive_collision import split_torso_boxes
    ik = BimanualIK()
    parts = split_torso_boxes(specs())
    ik.replace_collision_primitives(parts)
    assert ik.collision.geometry_count == 23
    assert dict(ik.collision.geometry_counts)["torso"] == 3
    assert ("torso", "torso") not in ik.collision.pair_links
    start = ik.default_configuration()
    for index in range(3):
        enlarged = deepcopy(parts)
        enlarged["torso"][index]["size_m"] = [2., 2., 2.]
        ik.replace_collision_primitives(enlarged)
        assert ik.minimum_self_collision_distance(start) < -.1
        assert not ik.check_self_collision_path(start, start).collision_free
    from igris_pyroki.hybrid_approach import HybridPalmApproach
    planner = HybridPalmApproach(ik, device=jax.devices("cpu")[0])
    assert dict(planner.gpu_ik.collision.geometry_counts)["torso"] == 3


def test_native_extents_include_caps_and_match_preview():
    from igris_pyroki.primitive_collision import native_primitive
    box = native_primitive(specs()["torso"])
    np.testing.assert_allclose(box.extent, [.21, .23, .28])
    cap = native_primitive(specs()["l_upper_arm"])
    assert float(cap.height) == pytest.approx(.080)
    np.testing.assert_allclose(cap.pose.translation(), [0, 0, -.15])


def test_replacement_keeps_other_spheres_and_includes_torso_arm_pairs():
    ik = BimanualIK()
    original = ik.collision_spheres
    assert hasattr(ik, "replace_collision_primitives"), "native replacement not implemented"
    ik.replace_collision_primitives(specs())
    model = ik.collision
    assert model.geometry_count == 21  # 25 - (3 torso + 2 + 2 arm spheres) + 3
    assert dict(model.geometry_counts)["torso"] == 1
    assert dict(model.geometry_counts)["l_upper_arm"] == 1
    assert dict(model.geometry_counts)["pelvis"] == 6
    pairs = {frozenset(pair) for pair in model.pair_links}
    assert frozenset(("torso", "l_upper_arm")) in pairs
    assert frozenset(("torso", "r_upper_arm")) in pairs
    assert frozenset(("l_upper_arm", "l_forearm")) not in pairs
    assert frozenset(("torso", "pelvis")) not in pairs
    assert ik.collision_spheres == original
    ik.replace_collision_primitives(None)
    assert not hasattr(ik.collision, "geometry_counts")


def test_changed_geometry_affects_distances_gradients_and_path_gate():
    ik = BimanualIK()
    assert hasattr(ik, "replace_collision_primitives"), "native replacement not implemented"
    ik.replace_collision_primitives(specs())
    q = ik.default_configuration().q_sdk
    rows = np.tile(q, (4, 1))
    rows[:, 16] -= np.linspace(0, .3, 4)
    scalar = np.array([ik.minimum_self_collision_distance(row) for row in rows])
    np.testing.assert_allclose(ik._minimum_collision_distances_batch(rows), scalar, atol=2e-7)
    def residual_sum(cfg):
        return jnp.sum(ik.collision.compute_self_collision_distance(ik.robot, cfg))
    grad = jax.jit(jax.grad(residual_sum))(jnp.asarray(ik.to_pyroki(q)))
    assert np.isfinite(grad).all()
    enlarged = specs()
    enlarged["torso"]["size_m"] = [2., 2., 2.]
    ik.replace_collision_primitives(enlarged)
    assert ik.minimum_self_collision_distance(q) < -.1
    checked = ik.check_self_collision_path(q, rows[-1])
    assert not checked.collision_free
    assert checked.first_blocked_fraction == 0.


def test_hybrid_copies_and_resynchronizes_primitive_model():
    from igris_pyroki.hybrid_approach import HybridPalmApproach
    ik = BimanualIK()
    assert hasattr(ik, "replace_collision_primitives"), "native replacement not implemented"
    ik.replace_collision_primitives(specs())
    planner = HybridPalmApproach(ik, device=jax.devices("cpu")[0])
    q = ik.default_configuration()
    before = planner.gpu_ik.minimum_self_collision_distance(q)
    assert before == pytest.approx(ik.minimum_self_collision_distance(q), abs=2e-7)
    enlarged = specs()
    enlarged["torso"]["size_m"] = [2., 2., 2.]
    ik.replace_collision_primitives(enlarged)
    planner.sync_collision_model()
    after = planner.gpu_ik.minimum_self_collision_distance(q)
    assert after < before - .1
    assert after == pytest.approx(ik.minimum_self_collision_distance(q), abs=2e-7)


@pytest.mark.parametrize("bad", ["negative", "nan", "short", "unknown", "missing"])
def test_invalid_model_does_not_replace_current_model(bad):
    ik = BimanualIK()
    assert hasattr(ik, "replace_collision_primitives"), "native replacement not implemented"
    ik.replace_collision_primitives(specs())
    original = ik.collision
    value = deepcopy(specs())
    if bad == "negative":
        value["torso"]["size_m"][0] = -1.
    elif bad == "nan":
        value["torso"]["center"][0] = float("nan")
    elif bad == "short":
        value["l_upper_arm"]["length_m"] = .01
    elif bad == "unknown":
        value["typo"] = value.pop("torso")
    else:
        del value["torso"]
    with pytest.raises(ValueError):
        ik.replace_collision_primitives(value)
    assert ik.collision is original
