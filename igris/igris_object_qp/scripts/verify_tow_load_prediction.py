"""Bounded command-free synthetic replay for the optional TOW3 load predictor.

Torque is prescribed input: this is not feedback simulation and cannot show
torque reduction or physical safety. No DDS, robot, backend, or network is used.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from igris_object_qp.tow_load_governor import LoadSettings, TowLoadGovernor
from igris_object_qp.wrist_pjs_numpy import wrist_motor


CONTEXT=dict(source='send_handover_target',source_mode='TOW3',normal_tow3=True,
             status='TRACKING',input_fresh=True)
CAPS=[.4]*3+[.5]+[.8]*3+[.4]*3+[.5]+[.8]*3


def packet(load, index, *, source_time=None, receive_time=None, sequence=None, aligned=True):
    previous=np.zeros(31); candidate=previous.copy()
    candidate[0]=.003;candidate[15]=.002;candidate[19]=.002;candidate[20]=.001
    motor=previous.copy()
    for side,ids in [('left',[20,21]),('right',[27,28])]:
        motor[ids]=wrist_motor(side,previous[ids])[0]
    motor[[19,20,21,26,27,28]]-=.03 if aligned else 0.
    states=[dict(index=i,q=float(motor[i]),tau_est=float(load),status_bits=0) for i in range(31)]
    source_time=10.+index*.01 if source_time is None else source_time
    receive_time=20.+index*.01 if receive_time is None else receive_time
    sec=int(source_time);nanosec=round((source_time-sec)*1e9)
    state=dict(load_observation=dict(source='raw_dds_lowstate',
        receive_monotonic_s=receive_time-.001,
        source_header=dict(sequence=index if sequence is None else sequence,
                           timestamp=dict(sec=sec,nanosec=nanosec)),
        motor_states=states,joint_states=[dict(x) for x in states]))
    command=dict(q=candidate.tolist(),kp=[90.]*31,kd=[3.]*31,dq=[0.]*31,
                 tau=[0.]*31,kinematic_modes=[1]*5)
    return command,state,previous,receive_time


def quantiles(values):
    return dict(p50=float(np.quantile(values,.50)),p95=float(np.quantile(values,.95)),
                max=float(max(values)))


def replay(name, loads, mutations=None, *, quiet_control=False):
    g=TowLoadGovernor(LoadSettings(6.,7.5,5.,prediction_enabled=True))
    predictor_ns=[];function_ns=[];rows=[];failures=[]
    original=g._predict
    def timed(raw,load):
        started=time.perf_counter_ns();answer=original(raw,load)
        predictor_ns.append(time.perf_counter_ns()-started);return answer
    g._predict=timed
    for k,load in enumerate(loads):
        kw={} if mutations is None else mutations(k)
        command,state,previous,now=packet(load,k,**kw)
        started=time.perf_counter_ns()
        q,d=g.apply(command,state,previous,now=now,dt=.01,context=CONTEXT,velocity_caps=CAPS)
        function_ns.append(time.perf_counter_ns()-started)
        held=bool(d.get('holding'))
        if held or not all(key in d for key in (
                'effective_motor_scales','raw_motor_scales','predictive_motor_scales')):
            rows.append(dict(index=k,load_nm=abs(load),held=held,available=False,
                reason=d.get('reason','diagnostics_unavailable')))
            continue
        effective=np.array(d['effective_motor_scales'])
        raw=np.array(d['raw_motor_scales'])
        predictive=np.array(d['predictive_motor_scales'])
        if np.any(effective<-1e-12) or np.any(effective>raw+1e-12): failures.append(f'{k}: effective/raw')
        if np.any(predictive<.60-1e-12): failures.append(f'{k}: prediction floor')
        if q[0]!=command['q'][0] or q[29:]!=command['q'][29:]: failures.append(f'{k}: non-arm')
        if not d.get('raw_escalated') and d.get('proximal_common_scale')!=1.: failures.append(f'{k}: predictive proximal')
        rows.append(dict(index=k,load_nm=abs(load),held=False,available=True,
            raw_scale=float(raw[0]),
            predictive_scale=float(predictive[0]),effective_scale=float(effective[0]),
            forecast_nm=float(d.get('prediction_forecast_nm',[abs(load)])[0]),
            valid=bool(d.get('prediction_valid')),reason=d.get('prediction_reason'),
            samples=int(d.get('prediction_sample_count',0))))
    available=[r for r in rows if r['available']]
    effective=np.array([r['effective_scale'] for r in available])
    raw=np.array([r['raw_scale'] for r in available])
    return dict(name=name,samples=len(rows),available_samples=len(available),
        held_or_unavailable=[r for r in rows if not r['available']],quiet_control=quiet_control,rows=rows,
        effective_largest_scale_step=float(np.max(np.abs(np.diff(effective)))) if len(effective)>1 else 0.,
        effective_scale_variation=float(np.sum(np.abs(np.diff(effective)))) if len(effective)>1 else 0.,
        raw_largest_scale_step=float(np.max(np.abs(np.diff(raw)))) if len(raw)>1 else 0.,
        raw_scale_variation=float(np.sum(np.abs(np.diff(raw)))) if len(raw)>1 else 0.,
        false_suppression_eligible_samples=len(available) if quiet_control else 0,
        false_suppression_samples=(sum(r['effective_scale']<r['raw_scale']-1e-12
                                       for r in available) if quiet_control else 0),
        invariant_failures=failures,predictor_cpu_us=quantiles(np.array(predictor_ns)/1000.),
        function_cpu_us=quantiles(np.array(function_ns)/1000.))


def run(output_dir):
    scenarios=[
        replay('static',[5.5]*12,quiet_control=True),
        replay('bounded_noise',[5.50,5.52,5.49,5.53,5.50,5.52,5.51,5.50],quiet_control=True),
        replay('rising',[5.60+.04*k for k in range(16)]),
        replay('descending',[5.9-.025*k for k in range(12)]),
        replay('abrupt_full',[5.7,5.74,5.78,5.82,8.0]),
        replay('receive_burst',[5.60+.04*k for k in range(8)],
            lambda k:dict(receive_time=20.+k*.001)),
        replay('duplicate',[5.7,5.74,5.78,5.82,5.86],
            lambda k:dict(sequence=2,source_time=10.02,receive_time=20.02) if k>=3 else {}),
        replay('gap_reacquire',[5.7+.03*k for k in range(10)],
            lambda k:dict(source_time=10.+k*.01+(.08 if k>=5 else 0.),
                          receive_time=20.+k*.01+(.08 if k>=5 else 0.))),
        replay('legacy_sign_hold',[6.2],lambda k:dict(aligned=False)),
    ]
    rising=next(x for x in scenarios if x['name']=='rising')['rows']
    predicted_at=next((r['index'] for r in rising if r['effective_scale']<1.-1e-12),None)
    onset_at=next((r['index'] for r in rising if r['load_nm']>=6.),None)
    lead=None if predicted_at is None or onset_at is None else (onset_at-predicted_at)*.01
    failures=[f"{s['name']}: {x}" for s in scenarios for x in s['invariant_failures']]
    result=dict(schema='tow-load-predictive-v1',scope=(
        'Prescribed synthetic torque, open-loop command filtering only; no torque-reduction or physical-safety claim.'),
        settings=LoadSettings(6.,7.5,5.,prediction_enabled=True).__dict__,
        denominators=dict(scenarios=len(scenarios),samples=sum(s['samples'] for s in scenarios),
                          per_scenario={s['name']:s['samples'] for s in scenarios}),
        early_suppression_lead_s=lead,
        preview_effective_largest_scale_step=max(s['effective_largest_scale_step']
            for s in scenarios if s['name']!='abrupt_full'),
        preview_effective_scale_variation=sum(s['effective_scale_variation']
            for s in scenarios if s['name']!='abrupt_full'),
        preview_raw_largest_scale_step=max(s['raw_largest_scale_step']
            for s in scenarios if s['name']!='abrupt_full'),
        preview_raw_scale_variation=sum(s['raw_scale_variation']
            for s in scenarios if s['name']!='abrupt_full'),
        abrupt_full=dict(
            effective_largest_scale_step=next(s for s in scenarios if s['name']=='abrupt_full')['effective_largest_scale_step'],
            raw_largest_scale_step=next(s for s in scenarios if s['name']=='abrupt_full')['raw_largest_scale_step'],
            interpretation='Expected immediate legacy full-threshold override; excluded from smooth-preview maxima.'),
        false_suppression_eligible_samples=sum(s['false_suppression_eligible_samples'] for s in scenarios),
        false_suppression_samples=sum(s['false_suppression_samples'] for s in scenarios),
        held_or_unavailable_cases=[dict(scenario=s['name'],**case) for s in scenarios
                                   for case in s['held_or_unavailable']],
        exact_invariant_failures=failures,scenarios=scenarios)
    output_dir.mkdir(parents=True,exist_ok=True)
    json_path=output_dir/'tow_load_prediction.json';report_path=output_dir/'tow_load_prediction.md'
    json_path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    scenario_lines=''.join(
        f"- {s['name']}: n={s['samples']} (available={s['available_samples']}); "
        f"effective step/variation={s['effective_largest_scale_step']:.6f}/{s['effective_scale_variation']:.6f}; "
        f"raw step/variation={s['raw_largest_scale_step']:.6f}/{s['raw_scale_variation']:.6f}; "
        f"predictor CPU p50/p95/max="
        f"{s['predictor_cpu_us']['p50']:.3f}/{s['predictor_cpu_us']['p95']:.3f}/{s['predictor_cpu_us']['max']:.3f} µs; "
        f"function CPU p50/p95/max={s['function_cpu_us']['p50']:.3f}/{s['function_cpu_us']['p95']:.3f}/{s['function_cpu_us']['max']:.3f} µs\n"
        for s in scenarios)
    report_path.write_text(
        '# TOW load prediction synthetic verification\n\n'
        f"- denominators: {result['denominators']['scenarios']} scenarios / {result['denominators']['samples']} samples\n"
        f"- early suppression lead: {lead} s\n"
        f"- smooth-preview effective largest step / variation: {result['preview_effective_largest_scale_step']:.6f} / {result['preview_effective_scale_variation']:.6f}\n"
        f"- smooth-preview raw largest step / variation: {result['preview_raw_largest_scale_step']:.6f} / {result['preview_raw_scale_variation']:.6f}\n"
        f"- abrupt-full effective/raw largest step: {result['abrupt_full']['effective_largest_scale_step']:.6f} / {result['abrupt_full']['raw_largest_scale_step']:.6f} (expected immediate legacy override)\n"
        f"- false suppression: {result['false_suppression_samples']} / {result['false_suppression_eligible_samples']} explicitly labeled quiet-control samples\n"
        f"- held/unavailable cases retained: {len(result['held_or_unavailable_cases'])}\n"
        f"- exact invariant failures: {len(failures)}\n\n"
        '## Scenario denominators and CPU\n\n'+scenario_lines+'\n'
        'Synthetic torque is prescribed. This is not feedback simulation and makes no claim of torque reduction or physical safety.\n')
    print(json.dumps({k:v for k,v in result.items() if k!='scenarios'},indent=2))
    if failures: raise SystemExit(1)
    return json_path,report_path


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,required=True)
    run(parser.parse_args().output_dir)
