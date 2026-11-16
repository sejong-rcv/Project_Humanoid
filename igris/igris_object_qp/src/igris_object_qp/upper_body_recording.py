"""Session recording options and offline arm-only CSV export; no robot commands."""
import argparse
import csv
import json
from pathlib import Path


def recording_options(directory):
    from igris_core import URDF_JOINT_NAMES
    return dict(
        record_path=str(Path(directory)/'robot_telemetry.jsonl'),
        record_metadata=dict(
            purpose='TOW3 arm tracking and torque diagnosis',
            arm_indices=list(range(15,29)),
            arm_joint_names=list(URDF_JOINT_NAMES[15:29]),
            scope='Raw full-body DDS frames; arm CSV uses indices 15:29',
            units=dict(position='rad',velocity='rad/s',torque='Nm',temperature='degC'),
            note='LowCmd is a request, not proof of controller application. '
                 'tau* is feedforward, not total PD motor torque. '
                 'PJS motor/joint coordinates must not be mixed.'),
    )


FIELDS = ('stream','host_monotonic_ns','source_seq','source_sec','source_nanosec','source_frame_id',
          'axis_index','joint_name','pos','vel','tau_est','temperature_C','err',
          'motor_pos','motor_vel','motor_tau_est','motor_err',
          'pos_star','vel_star','tau_star','kp','kd','kinematic_modes',
          'publish_success','is_local_frame')


def recording_health(robot):
    if robot is None:return None
    try:return robot.recording_health()
    except Exception as exc:
        return dict(health_error=f'{type(exc).__name__}: {exc}')


def arm_rows(record):
    """Keep streams separate, without stale/future pairing or invented zeros.

    pos/vel/tau_est/err are joint coordinates; temperature and motor_* belong
    to the raw motor index. Command coordinates follow kinematic_modes.
    """
    from igris_core import URDF_JOINT_NAMES
    stream=record.get('stream')
    if stream not in ('lowstate','lowcmd_in','lowcmd_out'):return
    data=record.get('data',{})
    header=record.get('source_header') or {}
    stamp=header.get('timestamp') or {}
    host=record.get('host_receive_monotonic_ns')
    if stream=='lowcmd_out':host=record.get('host_publish_attempt_monotonic_ns')
    motors={s['index']:s for s in data.get('motor_states',[]) if 'index' in s}
    joints={s['index']:s for s in data.get('joint_states',[]) if 'index' in s}
    command=data.get('command') or {}
    for index in range(15,29):
        row=dict(stream=stream,host_monotonic_ns=host,source_seq=header.get('sequence'),
                 source_sec=stamp.get('sec'),source_nanosec=stamp.get('nanosec'),
                 source_frame_id=header.get('frame_id'),
                 axis_index=index,joint_name=URDF_JOINT_NAMES[index])
        if stream=='lowstate':
            joint=joints.get(index,{})
            motor=motors.get(index,{})
            row.update(pos=joint.get('q'),vel=joint.get('dq'),tau_est=joint.get('tau_est'),
                       err=joint.get('status_bits'),temperature_C=motor.get('temperature'),
                       motor_pos=motor.get('q'),motor_vel=motor.get('dq'),
                       motor_tau_est=motor.get('tau_est'),motor_err=motor.get('status_bits'))
        else:
            for field,key in [('pos_star','q'),('vel_star','dq'),('tau_star','tau'),('kp','kp'),('kd','kd')]:
                values=command.get(key) or []
                row[field]=values[index] if len(values)>index else None
            row.update(kinematic_modes=json.dumps(command.get('kinematic_modes')),
                       publish_success=(record.get('outcome') or {}).get('success'),
                       is_local_frame=record.get('is_local_frame'))
        yield row


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path)
    parser.add_argument('--csv',type=Path,required=True)
    args=parser.parse_args(argv)
    # Exclusive creation: never overwrite a recording or a previous export.
    count=0
    with args.recording.open() as source, args.csv.open('x',newline='') as target:
        writer=csv.DictWriter(target,fieldnames=FIELDS);writer.writeheader()
        for line in source:
            for row in arm_rows(json.loads(line)):
                writer.writerow(row);count+=1
    print(f'{count} arm event rows: {args.csv}')


if __name__=='__main__':main()
