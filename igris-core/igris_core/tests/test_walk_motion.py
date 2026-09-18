import numpy as np
import pytest
from igris_core import Motion, UPPER_BODY_INDICES, URDF_JOINT_NAMES
from igris_core.joint_trajectory import JointTrajectory


OWNED=list(UPPER_BODY_INDICES)
GAINS={'motion':{'gains':{URDF_JOINT_NAMES[i]:{'kp':100.,'kd':1.} for i in OWNED}}}


class Backend:
    def __init__(self):
        self.now=0.; self.q=np.zeros(31); self.sent=[]; self.released=0; self.mode='WALK_LOW'
    def clock(self): return self.now
    def sleep_until(self,t): self.now=max(self.now,t)
    def snapshot(self):
        self.q[3]=.1*np.sin(self.now*4)  # lower-body policy moves independently
        return dict(fresh=True,mode=self.mode,joint_q=self.q.copy(),joint_dq=np.zeros(31))
    def acquire(self): pass
    def release(self): self.released+=1
    def publish(self,cmd):
        self.sent.append((self.now,cmd)); self.q[OWNED]=np.asarray(cmd['q'])[OWNED]


class Guard:
    def __init__(self): self.lower=[]; self.reject=False
    def command_guard(self,a,b):
        self.lower.append(float(b[3]))
        return 'self_collision' if self.reject else None


def trajectory():
    t=np.linspace(0,2,21); q=np.zeros((len(t),31))
    q[:,15]=.05*np.sin(t*np.pi/2)
    return JointTrajectory(t,q)


def test_motion_100hz_keeps_interior_velocity_and_masks_policy_axes():
    b,g=Backend(),Guard(); path=trajectory()
    assert abs(path.sample(.5,1)[15])>.01
    np.testing.assert_allclose(path.sample([0,2],1),0,atol=1e-12)
    np.testing.assert_allclose(path.sample([0,2],2),0,atol=1e-12)
    with Motion.walk_low(b,gains=GAINS,safety=g) as motion:
        motion.follow_trajectory(path)
    assert len(b.sent)==201 and motion.status['skipped_samples']==0
    np.testing.assert_allclose(np.diff([t for t,_ in b.sent]),.01,atol=1e-12)
    assert np.ptp(g.lower)>.1 and b.released==1
    for _,cmd in b.sent:
        for field in ('q','dq','tau','kp','kd'):
            assert all(cmd[field][i]==0 for i in range(31) if i not in OWNED)


def test_servo_uses_absolute_target_move_by_is_relative():
    b,g=Backend(),Guard()
    with Motion.walk_low(b,gains=GAINS,safety=g) as motion:
        motion.servo({'left_shoulder_pitch':.05},duration=1.)
        motion.move_by({'left_shoulder_pitch':-.02},duration=1.)
    assert b.sent[-1][1]['q'][15]==pytest.approx(.03)


def test_rejects_wrong_mode_collision_and_unauthorized_leg_targets():
    b,g=Backend(),Guard(); b.mode='LOW'
    with pytest.raises(RuntimeError,match='WALK_LOW'):
        with Motion.walk_low(b,gains=GAINS,safety=g): pass
    assert not b.sent
    b.mode='WALK_LOW'
    with Motion.walk_low(b,gains=GAINS,safety=g) as motion:
        with pytest.raises(ValueError,match='owned'):
            motion.servo({'l_hip_pitch':.01},duration=1.)
        g.reject=True
        with pytest.raises(ValueError,match='self_collision'):
            motion.follow_trajectory(trajectory())
    assert not b.sent and b.released==1


def test_long_validation_rejects_before_send_and_releases():
    b,g=Backend(),Guard()
    with pytest.raises(RuntimeError,match='20 ms'):
        with Motion.walk_low(b,gains=GAINS,safety=g) as motion:
            base=g.command_guard
            def slow(a,c):
                b.now+=.021
                return base(a,c)
            g.command_guard=slow
            motion.follow_trajectory(trajectory())
    assert not b.sent and b.released==1


def test_trajectory_limits_reject_before_first_sample_and_return_keeps_leg_ownership():
    b,g=Backend(),Guard(); t=np.linspace(0,2,21);q=np.zeros((len(t),31))
    q[:,18]=-2.07*np.sin(t*np.pi/2)
    with Motion.walk_low(b,gains=GAINS,safety=g) as motion:
        with pytest.raises(ValueError,match='axis 18'):
            motion.follow_trajectory(JointTrajectory(t,q))
        assert not b.sent
        motion.follow_trajectory(trajectory())
        motion.return_to_start(duration=1.)
    assert b.sent[-1][1]['q'][15]==pytest.approx(0.)
