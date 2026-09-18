"""The command guard must keep buffered contacts, including near-tangent spheres."""
from types import SimpleNamespace

import numpy as np
import pytest

from igris_ik.robot_geometry import RobotGeometry


@pytest.mark.parametrize('gap', [-.02, -1e-10, 0., 1e-10, .02])
@pytest.mark.parametrize('buffer_m', [.0025, .005])
def test_sphere_pruning_preserves_buffered_contact_boundary_and_nearest_gap(gap, buffer_m):
    geometry = RobotGeometry.__new__(RobotGeometry)
    geometry.buffer_m = buffer_m
    geometry.urdf = SimpleNamespace(get_transform=lambda *args: np.eye(4))
    geometry._fk_edges = [('base_link', 'a'), ('base_link', 'b')]
    # Two 5-cm spheres: exercise both the old and new per-sphere buffers.
    # Distant spheres exercise pruning on both links without changing the closest pair.
    geometry.spheres = {
        'a': np.array([[0., 0., 0., .05], [-5., -5., -5., .01]]),
        'b': np.array([[2*(.05+buffer_m)+gap, 0., 0., .05], [5., 5., 5., .01]]),
    }
    geometry.pairs = [('a', 'b')]
    nearest = geometry.clearance()
    assert nearest['margin_m'] == pytest.approx(gap, abs=1e-15)
    contact = geometry.clearance(collision_only=True)
    assert (contact is not None) == (gap < 0)
    if contact is not None:
        assert contact['pair'] == ['a', 'b']
        assert contact['margin_m'] == pytest.approx(gap, abs=1e-15)


def test_default_buffer_matches_ik_replay_and_feedback():
    from igris_ik.hand_ik import HandIKConfig
    from igris_ik.ik_config import IKConfig
    from igris_ik.gui.vr_feedback import FeedbackGeometry
    assert IKConfig().self_collision_buffer_m == .0025
    assert HandIKConfig().self_collision_buffer_m == .0025
    assert RobotGeometry().buffer_m == .0025
    assert FeedbackGeometry().buffer_m == .0025
