import numpy as np
from igris_object_qp.ready_pitch import pitch_trajectory
from igris_object_qp.core_limits import CoreArmLimits


def test_pitch_dominant_sequence_and_limits():
    rows=pitch_trajectory();q=np.array([r['q31'] for r in rows])
    assert len(rows)==1001 and rows[-1]['t_s']==10
    assert np.all(q[0]==0) and np.all(q[:,:3]==0)
    np.testing.assert_allclose(np.rad2deg(q[100:,[16,23]]),np.tile([5,-5],(901,1)))
    np.testing.assert_allclose(np.rad2deg(q[400,[15,18,22,25]]),[59,-40,59,-40])
    np.testing.assert_allclose(np.rad2deg(q[700,[15,18,22,25]]),[59,-114,59,-114])
    np.testing.assert_allclose(q[700:,[18,25]],np.full((301,2),np.deg2rad(-114)))
    assert np.all(q[-1,[15,22]]==0)
    limits=CoreArmLimits()
    for pose in q:limits.validate(pose)
    assert np.max(np.abs(np.diff(q,axis=0)))<.02


def test_roll_clearance_happens_after_folding_and_restores_ready():
    rows=pitch_trajectory(clearance_roll_deg=30)
    q=np.asarray([r['q31'] for r in rows])
    assert len(rows)==1401 and rows[-1]['t_s']==14
    np.testing.assert_allclose(np.rad2deg(q[700,[15,16,18,22,23,25]]),[59,5,-114,59,-5,-114])
    np.testing.assert_allclose(np.rad2deg(q[900,[15,16,18,22,23,25]]),[59,30,-114,59,-30,-114])
    np.testing.assert_allclose(np.rad2deg(q[1200,[15,16,18,22,23,25]]),[0,30,-114,0,-30,-114])
    np.testing.assert_array_equal(q[-1],pitch_trajectory()[-1]['q31'])
    np.testing.assert_array_equal(q[:,:15],np.zeros((1401,15)))
    for pose in q:CoreArmLimits().validate(pose)
