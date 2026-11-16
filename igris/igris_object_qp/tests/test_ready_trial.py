import numpy as np
import pytest
from igris_object_qp.ready_trial import plan_ready,execute_ready


def recording():
    a=np.zeros(31);b=a.copy();b[15]=.1
    return dict(samples=[dict(t_s=0,q31=a.tolist()),dict(t_s=1,q31=b.tolist())])


def test_plan_bounds_and_arms_only_execution():
    plan=plan_ready(recording(),np.zeros(31))
    previous=np.zeros(14)
    for arms,duration in plan:
        assert 1.875*np.max(np.abs(np.array(arms)-previous))/duration<=.5+1e-10
        previous=np.array(arms)
    class Motion:
        def servo(self,targets,duration):
            assert len(targets)==14 and 'waist_yaw' not in targets
    assert execute_ready(Motion(),plan,lambda:False,lambda _:None)=='ENDED'
    assert execute_ready(Motion(),plan,lambda:True,lambda _:None)=='CANCELLED'


def test_far_start_blends_with_speed_bound_and_longer_duration():
    q=np.zeros(31);q[15]=.8
    plan=plan_ready(recording(),q)
    assert sum(d for _,d in plan)>sum(d for _,d in plan_ready(recording(),np.zeros(31)))
    previous=q[15:29].copy()
    for arms,duration in plan:
        assert 1.875*np.max(np.abs(np.array(arms)-previous))/duration<=.5+1e-10
        previous=np.array(arms)
    assert plan[149][0]==[0.]*14


def test_reject_bad_recording_and_out_of_limits_start():
    q=np.zeros(31);q[15]=10
    with pytest.raises(ValueError):plan_ready(recording(),q)
    r=recording();r['samples'][1]['t_s']=0
    with pytest.raises(ValueError):plan_ready(r,np.zeros(31))
