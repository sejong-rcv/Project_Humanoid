"""Bounded CPU replay / WBC oracle comparison. No robot imports or commands."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from igris_object_qp.wrist_pjs_numpy import wrist_motor
from igris_object_qp.tow_load_governor import TowLoadGovernor,LoadSettings,WRISTS


def run(p):
    data=np.load(p.input)
    n=len(data['time_from_stall_s'])
    # Recorded pose oracle comes from the independent WBC analysis output.
    jac_error=[]
    numerical_error=[]
    for side in ('left','right'):
        for q,j in zip(data[side+'_previous_target'],data[side+'_target_J']):
            theta,ours=wrist_motor(side,q)
            jac_error.append(np.max(np.abs(ours-j)))
            numeric=np.stack([(wrist_motor(side,q+d)[0]-wrist_motor(side,q-d)[0])/2e-6
                             for d in np.eye(2)*1e-6],axis=-1)
            numerical_error.append(np.max(np.abs(numeric-ours)))
    assert max(jac_error)<1e-10 and max(numerical_error)<1e-7
    g=TowLoadGovernor(LoadSettings(6.,7.5,5.))  # offline exploratory, not deployed
    reasons=Counter();latencies=[];changed=0;holds=0;violations=0;projections=0;pair_checks=0
    details=[]
    for k in range(n):
        previous=np.zeros(31);previous[15:29]=data['arm_previous_target'][k]
        candidate=previous.copy();candidate[15:29]=data['arm_target'][k]
        kp=np.full(31,90.);kp[15:29]=data['arm_kp'][k]
        command=dict(q=candidate.tolist(),kp=kp.tolist(),kd=[3.]*31,dq=[0.]*31,
                     tau=[0.]*31,kinematic_modes=[1]*5)
        now=float(data['time_from_stall_s'][k])+20.
        motors={i:dict(index=i,q=float(data['arm_measured_q'][k,i-15]),
                        tau_est=float(data['arm_motor_tau'][k,i-15]),status_bits=0) for i in WRISTS}
        for side,ids in [('left',[20,21]),('right',[27,28])]:
            for j,i in enumerate(ids):motors[i]['q']=float(data[side+'_motor_q'][k,j])
        state=dict(load_observation=dict(source='raw_dds_lowstate',receive_monotonic_s=now-.013,
            motor_states=list(motors.values()),joint_states=list(motors.values())))
        start=time.perf_counter_ns()
        q,diag=g.apply(command,state,previous,now=now,dt=.01,
            context=dict(source='send_handover_target',source_mode='TOW3',normal_tow3=True,
                         status='TRACKING',input_fresh=True),
            velocity_caps=[.4]*3+[.5]+[.8]*3+[.4]*3+[.5]+[.8]*3)
        latencies.append((time.perf_counter_ns()-start)/1e6)
        q=np.array(q);reasons[diag['reason']]+=1
        modified=not np.allclose(q,candidate,atol=1e-12,rtol=0);changed+=modified
        holds+=bool(diag.get('holding'))
        if not np.array_equal(q[:15],candidate[:15]) or not np.array_equal(q[29:],candidate[29:]): violations+=1
        if diag.get('active') and not diag.get('holding'):
            projections+=1
            for pair in diag['pairs']:
                ids=[20,21] if pair['side']=='left' else [27,28]
                scale=np.array(diag['motor_scales'])[[1,2] if pair['side']=='left' else [4,5]]
                if np.all(scale==1.):continue
                pair_checks+=1
                a,_=wrist_motor(pair['side'],previous[ids]);b,_=wrist_motor(pair['side'],q[ids])
                tau=np.array([motors[i]['tau_est'] for i in ids])
                exact=np.where(tau<0,-1.,1.)*kp[ids]*(b-a)
                if (np.any(exact>np.array(pair['motor_bound_proxy_nm'])+2e-9)
                        or np.any(exact<np.array(pair['motor_lower_proxy_nm'])-2e-9)):violations+=1
        details.append(dict(time_from_stall_s=float(data['time_from_stall_s'][k]),
            changed=modified,**diag))
    result=dict(source=str(p.input),sha256=hashlib.sha256(p.input.read_bytes()).hexdigest(),
        intervals=n,changed=changed,held_unknown=holds,eligible_intervals=projections,
        constrained_pair_checks=pair_checks,
        reasons=dict(reasons),invariant_violations=violations,
        oracle_pose_pairs=2*n,jacobian_error_max=max(jac_error),finite_difference_error_max=max(numerical_error),
        filter_cpu_ms=dict(median=float(np.median(latencies)),p95=float(np.quantile(latencies,.95)),max=max(latencies)),
        scope='Each interval starts from RECORDED previous reference, not accumulated filtered output. No physical torque prediction.',
        band='6/7.5/5 Nm exploratory ONLY; no runtime profile enabled.')
    assert violations==0
    p.output.write_text(json.dumps(result,indent=2)+'\n')
    p.output.with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in details))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
