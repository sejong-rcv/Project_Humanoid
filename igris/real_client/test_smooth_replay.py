import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).parent))
from smooth_replay import (clamped_curve, continuous_quaternions, derivative_bound,
                           orientation_error, smooth_values, source_progress)


def test_cartesian_filter_preserves_endpoints_and_quaternion_sign_changes():
    t=np.linspace(0,2,101)
    p=np.column_stack((t,.002*np.sin(2*np.pi*12*t),np.zeros_like(t)))
    smooth=smooth_values(p,5.)
    np.testing.assert_array_equal(smooth[[0,-1]],p[[0,-1]])
    assert np.std(smooth[20:-20,1])<np.std(p[20:-20,1])*.05
    r=Rotation.from_euler('z',np.linspace(170,190,101)[:,None],degrees=True).as_quat()[:,[3,0,1,2]]
    r[::2]*=-1
    continuous=continuous_quaternions(r)
    assert np.all(np.sum(continuous[1:]*continuous[:-1],axis=1)>0)
    np.testing.assert_allclose(orientation_error(continuous[0],continuous[-1]),np.deg2rad(20),atol=1e-12)


def test_spline_extrema_are_checked_between_waypoints():
    t=np.linspace(0,1,7)
    curve=clamped_curve(t,t[:,None])
    np.testing.assert_allclose(curve([0,1],nu=1),0,atol=1e-12)
    np.testing.assert_allclose(curve([0,1],nu=2),0,atol=1e-12)
    for order in (1,2,3):
        bound=derivative_bound(curve,order)
        dense=float(np.max(np.abs(curve(np.linspace(0,1,10001),nu=order))))
        assert bound>=dense-1e-9 and bound<=dense*1.0001+1e-9


def test_time_mapping_preserves_path_and_eases_both_boundaries():
    t=np.linspace(0,11,11001)
    s=source_progress(t,10.)
    assert s[0]==0 and s[-1]==10
    assert np.all(np.diff(s)>=0)
    np.testing.assert_allclose(s[(t>=1)&(t<=10)],t[(t>=1)&(t<=10)]-.5,atol=1e-12)
    velocity=np.diff(s)/.001
    assert velocity[0]<1e-5 and velocity[-1]<1e-5
    assert velocity.max()<1.00000001
