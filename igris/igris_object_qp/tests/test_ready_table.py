import numpy as np
from igris_object_qp.ready_table import clipped_front, trajectory


def test_clipped_edge_intersection_not_only_vertices():
    vertices=np.array([[0.,0.,0.],[2.,0.,2.]])
    assert clipped_front(vertices,np.array([[0,1]]),1.)==1.
    assert clipped_front(vertices,np.array([[0,1]]),-1.)==-float('inf')


def test_trajectory_contract():
    rows=trajectory(59)
    q=np.array([r['q31'] for r in rows])
    assert len(rows)==801
    assert np.all(q[:,:3]==0)
    assert np.all(q[0]==0)
    assert np.all(q[-1,[15,22]]==0)
    np.testing.assert_allclose(q[-1,[16,23]],np.deg2rad([5,-5]))
    np.testing.assert_allclose(q[-1,[18,25]],np.deg2rad([-114,-114]))
    assert np.max(np.abs(np.diff(q,axis=0)))<.02


def test_wider_roll_preserves_requested_finish():
    rows=trajectory(50,roll_deg=40)
    q=np.array([r['q31'] for r in rows])
    np.testing.assert_allclose(q[-1,[16,23]],np.deg2rad([40,-40]))
    np.testing.assert_allclose(q[-1,[18,25]],np.deg2rad([-114,-114]))
    assert np.all(q[-1,[15,22]]==0)
    assert np.all(q[:,:3]==0)
