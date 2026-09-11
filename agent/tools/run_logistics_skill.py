#!/usr/bin/env python3
"""JSON CLI for deterministic logistics observation and task inference components."""
from __future__ import annotations
import argparse
import importlib
import json
import math
from pathlib import Path
import sys

OPERATIONS={
    'background-motion':'Adjacent-frame background point motion.',
    'zone-assignment':'Causal binary PALLET/ROLLTAINER assignment.',
    'cycle-observer':'Raw causal CycleObserver over ordered rows.',
    'task-cycle':'Operational task-cycle inference over ordered rows.',
    'task-state':'Human-readable task-state inference over ordered rows.',
}

class InputError(ValueError): pass

def require_object(value,label):
    if not isinstance(value,dict):raise InputError(f'{label} must be an object')
    return value

def require_banks(value,label):
    if value is None:return None
    if not isinstance(value,list):raise InputError(f'{label} must be an array or null')
    for i,bank in enumerate(value):require_object(bank,f'{label}[{i}]')
    return value

def require_finite(value,label):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise InputError(f'{label} must be a finite number')
    return value

def reject_constant(value):raise InputError(f'non-finite JSON number is not allowed: {value}')

def json_safe(value):
    """Represent non-finite component measurements as unavailable JSON nulls."""
    if isinstance(value,float) and not math.isfinite(value):return None,1
    if isinstance(value,list):
        output=[];count=0
        for item in value:
            safe,n=json_safe(item);output.append(safe);count+=n
        return output,count
    if isinstance(value,dict):
        output={};count=0
        for key,item in value.items():
            safe,n=json_safe(item);output[key]=safe;count+=n
        return output,count
    return value,0

def load_modules(code_root:Path):
    module_dir=code_root/'experiments'/'rolltainer_view'
    if not module_dir.is_dir():raise InputError(f'code root lacks experiments/rolltainer_view: {code_root}')
    sys.path.insert(0,str(module_dir))
    return {name:importlib.import_module(name) for name in
            ['background_motion','zone_assignment','logistics_cycle','task_transport_inference','task_state_labels']}

def run(payload,modules):
    require_object(payload,'input')
    if payload.get('version')!=1:raise InputError('version must be 1')
    operation=payload.get('operation')
    if operation not in OPERATIONS:raise InputError(f'unsupported operation: {operation!r}')
    records=payload.get('records')
    if not isinstance(records,list):raise InputError('records must be an array')
    for i,record in enumerate(records):require_object(record,f'records[{i}]')
    options=payload.get('options',{});require_object(options,'options')
    outputs=[]
    if operation=='background-motion':
        engine=modules['background_motion'].BackgroundMotion(**options)
        for i,item in enumerate(records):
            if 'seconds' not in item or 'banks' not in item:raise InputError(f'records[{i}] requires seconds and banks')
            outputs.append(engine.step(require_finite(item['seconds'],f'records[{i}].seconds'),require_banks(item['banks'],f'records[{i}].banks')))
    elif operation=='zone-assignment':
        if options:raise InputError('zone-assignment has no options')
        engine=modules['zone_assignment'].ZoneAssignment()
        for i,item in enumerate(records):
            if 'row' not in item or 'banks' not in item:raise InputError(f'records[{i}] requires row and banks')
            outputs.append(engine.step(require_object(item['row'],f'records[{i}].row'),require_banks(item['banks'],f'records[{i}].banks')))
    elif operation=='cycle-observer':
        engine=modules['logistics_cycle'].CycleObserver(**options)
        for i,item in enumerate(records):
            row=require_object(item.get('row'),f'records[{i}].row');require_finite(row.get('seconds'),f'records[{i}].row.seconds')
            outputs.append(engine.step(row))
    elif operation=='task-cycle':
        engine=modules['task_transport_inference'].TaskTransportInference(**options)
        apply_phase=modules['task_transport_inference'].apply_effective_phase
        for i,item in enumerate(records):
            row=require_object(item.get('row'),f'records[{i}].row')
            if 'motion' not in item or 'banks' not in item:raise InputError(f'records[{i}] requires row, motion, and banks')
            require_finite(row.get('image_receive_time_s'),f'records[{i}].row.image_receive_time_s')
            fusion=item.get('fusion')
            if fusion is not None:require_object(fusion,f'records[{i}].fusion')
            inferred=engine.step(row,require_object(item['motion'],f'records[{i}].motion'),require_banks(item['banks'],f'records[{i}].banks'),fusion)
            outputs.append({'inference':inferred,'effective_row':apply_phase(row,inferred)})
    else:
        unknown=set(options)-{'initial_empty_hands'}
        if unknown:raise InputError(f'unsupported task-state options: {sorted(unknown)}')
        engine=modules['task_state_labels'].TaskStateInference(**options)
        for i,item in enumerate(records):outputs.append(engine.step(require_object(item.get('row'),f'records[{i}].row')))
    safe,normalized=json_safe(outputs)
    return {'version':1,'operation':operation,'record_count':len(records),'excluded_count':0,
            'nonfinite_measurements_normalized':normalized,'results':safe}

def main(argv=None):
    root_default=Path(__file__).resolve().parents[1]
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,help='Input JSON path; stdin when omitted')
    ap.add_argument('--output',type=Path,help='Output JSON path; stdout when omitted')
    ap.add_argument('--code-root',type=Path,default=root_default,help='Agent repository root; use an absolute path for globally installed skills')
    ap.add_argument('--list-operations',action='store_true')
    args=ap.parse_args(argv)
    if args.list_operations:
        print(json.dumps({'operations':OPERATIONS},indent=2));return 0
    try:
        payload=json.loads(args.input.read_text() if args.input else sys.stdin.read(),parse_constant=reject_constant)
        result=run(payload,load_modules(args.code_root.resolve()))
        text=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
        if args.output:
            with args.output.open('x',encoding='utf-8') as stream:stream.write(text)
        else:sys.stdout.write(text)
        return 0
    except (InputError,ValueError,TypeError,KeyError,AttributeError,OSError,ImportError) as exc:
        print(json.dumps({'error':type(exc).__name__,'message':str(exc)},allow_nan=False),file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
