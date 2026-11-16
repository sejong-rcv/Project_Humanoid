import math
import pytest
from igris_object_qp.hoist_session import shoulder_trial


def test_shoulder_exact_bounds_return_and_others_untouched():
    class Motion:
        def __init__(self):self.q=0.;self.samples=[]
        def move_by(self,delta,duration):
            assert set(delta)=={'left_shoulder_pitch'} and duration==.02
            self.q+=delta['left_shoulder_pitch'];self.samples.append(self.q)
    m=Motion();reports=[]
    shoulder_trial(m,lambda:False,reports.append)
    assert len(m.samples)==300
    assert max(m.samples)==pytest.approx(math.radians(3))
    assert min(m.samples)>=-1e-12
    assert m.q==pytest.approx(0.)
    assert reports==['ARM_OUT','ARM_RETURN']


def test_stop_prevents_next_command():
    class Motion:
        def move_by(self,*a,**k):raise AssertionError('command after stop')
    reports=[]
    shoulder_trial(Motion(),lambda:True,reports.append)
    assert reports[-1]=='CANCELLED'
