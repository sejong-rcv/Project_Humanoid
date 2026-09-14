from tests.test_room_ik import load_module
import numpy as np


def test_collision_gradient_pushes_apart_parallel_boxes():
    import jax
    import jax.numpy as jnp
    module = load_module('room_environment_ik')
    def gap(x):
        a = jnp.eye(4)[None]
        b = a.at[0,0,3].set(x)
        return module.paired_box_gaps(a,jnp.ones((1,3)),b,jnp.ones((1,3)))[0]
    np.testing.assert_allclose(gap(.75), -.25, atol=1e-6)
    np.testing.assert_allclose(jax.grad(gap)(.75), 1., atol=1e-6)


def test_selected_pairs_match_full_guard_for_rotated_boxes():
    import jax.numpy as jnp
    from scipy.spatial.transform import Rotation
    module = load_module('room_environment_ik')
    guard = load_module('check_room_ik')
    a = np.repeat(np.eye(4)[None],3,axis=0)
    b = a.copy()
    a[:,:3,:3] = Rotation.from_euler('xyz',[[.1,.2,.3],[.6,.3,-.7],[0,0,0]]).as_matrix()
    b[:,:3,3] = [[.5,.3,.2],[1.,0,0],[0,0,.8]]
    sizes = np.array([[.4,.3,.5],[.3,.7,.2],[.3,.3,.3]])
    expected = np.diag(guard.box_gaps(a,sizes,b,sizes))
    np.testing.assert_allclose(module.paired_box_gaps(jnp.array(a),jnp.array(sizes),jnp.array(b),jnp.array(sizes)), expected, atol=1e-6)


def test_only_waist_yaw_and_arms_are_variable():
    module = load_module('room_environment_ik')
    q = np.arange(31,dtype=float)
    changed = module.with_active_joints(q,np.zeros(15))
    np.testing.assert_array_equal(changed[[0,*range(15,29)]],0)
    np.testing.assert_array_equal(changed[[*range(1,15),29,30]],q[[*range(1,15),29,30]])
    np.testing.assert_array_equal(q,np.arange(31))
