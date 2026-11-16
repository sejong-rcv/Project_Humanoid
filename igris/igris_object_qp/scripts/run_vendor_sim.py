"""Run the vendor stack and Core receiver in a network-none container."""
import argparse
import json
import subprocess
import time
import uuid
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,required=True,help='New shared mailbox and evidence directory')
    p.add_argument('--seconds',type=int,default=600)
    p.add_argument('--ready-replay',type=Path,help='SIM-only forward/reverse replay using the operator playback code')
    p.add_argument('--replay-delay-ms',type=float,default=0.,help='Inject delay at reverse playback packets 30/300/700')
    p.add_argument('--replay-entry-offset-rad',type=float,default=0.,help='SIM regression: stale planned right shoulder roll offset, not a robot target')
    p.add_argument('--heading-diagnostic',action='store_true',help='Approved SIM-only native heading memory diagnostic; target 0 rad')
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--fixture',type=Path,default=Path('/home/tjkim/Documents/ChatGPT/WBC/artifacts/vendor_walk_yaw_20260909/model_ab'))
    p.add_argument('--description',type=Path,default=Path('/home/tjkim/Documents/Codex/2026-09-04/http-192-168-99-30-http/outputs/igris-sim-local/igris_c_description_public'))
    args=p.parse_args();root=args.repo.resolve();folder=args.session.resolve()
    if not 0<=args.replay_delay_ms<=200:raise ValueError('replay delay must be 0..200 ms')
    if not -.1<=args.replay_entry_offset_rad<=.1:raise ValueError('entry offset must be -0.1..0.1 rad')
    if args.ready_replay and not args.ready_replay.is_file():raise FileNotFoundError(args.ready_replay)
    for path in [args.fixture/'robot.yaml',args.fixture/'dds.xml',args.fixture/'manufacturer.xml',args.description,
                 root/'modules/igris_core',root/'src/igris_object_qp/simulator_worker.py']:
        if not path.exists():raise FileNotFoundError(path)
    folder.mkdir(parents=True,exist_ok=False)
    token=uuid.uuid4().hex;name='igris-object-sim-'+token[:10]
    (folder/'session.json').write_text(json.dumps(dict(kind='vendor-sim-network-none',session=token,
        container=name,duration_s=args.seconds,image='igris-c-vanilla:2.1.0post1',heading_diagnostic=args.heading_diagnostic,
        replay_entry_offset_rad=args.replay_entry_offset_rad)))
    command=['docker','run','-d','--name',name,'--network','none','--ipc','private',
             '-e','ROS_DOMAIN_ID=223','-e','PYTHONPATH=/core:/app/src:/pyroki/src']
    if args.heading_diagnostic:command+=['--cap-add','SYS_PTRACE']
    for source,destination in [(args.fixture/'robot.yaml','/robros/robot_docker.yaml'),
        (args.fixture/'robot.yaml','/robros/configs/robot.yaml'),(args.fixture/'dds.xml','/robros/cyclonedds_docker.xml'),
        (args.fixture/'manufacturer.xml','/experiment/model.xml'),(args.description,'/igris/igris_c_description_public'),
        (root/'modules/igris_core','/core'),(root/'modules/igris_pyroki','/pyroki'),(root/'src','/app/src')]:
        command+=['-v',f'{source.resolve()}:{destination}:ro']
    if args.ready_replay:command+=['-v',f'{args.ready_replay.resolve()}:/experiment/ready.json:ro']
    command+=['-v',f'{folder}:/session:rw','igris-c-vanilla:2.1.0post1']
    (folder/'launch.json').write_text(json.dumps(command,indent=2))
    subprocess.run(command,check=True)
    print(f'SIM mailbox: {folder}',flush=True)
    try:
        time.sleep(7)
        with (folder/'worker.stdout').open('w') as stdout,(folder/'worker.stderr').open('w') as stderr:
            extra=(f' --ready-replay /experiment/ready.json --replay-delay-ms {args.replay_delay_ms}'
                   f' --replay-entry-offset-rad {args.replay_entry_offset_rad}'
                   if args.ready_replay else '')
            result=subprocess.run(['docker','exec',name,'bash','-lc',
                'source /opt/ros/jazzy/setup.bash; source /robros/ws/install/setup.bash; '
                f'python3 /app/src/igris_object_qp/simulator_worker.py --seconds {args.seconds}{extra}'],
                stdout=stdout,stderr=stderr)
        (folder/'worker_exit.json').write_text(json.dumps({'exit_code':result.returncode}))
        print(f'Worker exit: {result.returncode}',flush=True)
    finally:
        with (folder/'stack.log').open('w') as log:
            subprocess.run(['docker','logs',name],stdout=log,stderr=subprocess.STDOUT)
        subprocess.run(['docker','stop','-t','3',name],check=True)


if __name__=='__main__':main()
