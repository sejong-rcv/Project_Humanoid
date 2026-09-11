"""The frozen model must reproduce the requested articulated hand pose."""
import unittest
import numpy as np
import mujoco
from igris_ik.assets import FIXED_HAND_JOINT_VALUES, load_visual_urdf, load_default_pose, urdf_configuration
from igris_ik.sim.mujoco_model import load_fixed_hand_model


class FixedHandPoseTest(unittest.TestCase):
    def test_fixed_fk_matches_ten_degree_mcp_and_retracted_thumb(self):
        q=load_default_pose();u=load_visual_urdf();u.update_cfg(urdf_configuration(u,q))
        bundle=load_fixed_hand_model();m=bundle.model;d=mujoco.MjData(m)
        d.qpos[list(bundle.qpos_addresses)]=q.q_sdk;mujoco.mj_forward(m,d)
        self.assertEqual((m.nq,m.nv,m.nu),(31,31,31))
        for side in ('l','r'):
            self.assertAlmostEqual(FIXED_HAND_JOINT_VALUES[side+'_hand_dof_joint_mcp'],np.deg2rad(10))
            for suffix in ('cmc','mcp_thumb'):
                name=side+'_hand_dof_joint_'+suffix;angle=FIXED_HAND_JOINT_VALUES[name]
                self.assertLessEqual(u.joint_map[name].limit.lower,angle)
                self.assertGreaterEqual(u.joint_map[name].limit.upper,angle)
            root=m.body(side+'_hand_root').id;R=d.xmat[root].reshape(3,3)
            for name in (side+'_hand_본체1_6',side+'_hand_본체1_4',side+'_hand_본체1_3'):
                bid=m.body(name).id;expected=u.get_transform(name,side+'_hand_root')
                np.testing.assert_allclose(R.T@(d.xpos[bid]-d.xpos[root]),expected[:3,3],atol=1e-6)
                np.testing.assert_allclose(R.T@d.xmat[bid].reshape(3,3),expected[:3,:3],atol=1e-5)


if __name__=='__main__':unittest.main()
