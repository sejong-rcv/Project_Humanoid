"""Reusable read-only capture -> alignment -> conditioning. Never robot replay."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

from .ready_sequence import validate
from .simulator_ipc import write_packet

SCHEMA = 'igris-ready-pipeline-v1'


def artifact(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def verify(entry):
    if artifact(entry['path']) != entry:
        raise ValueError(f"File changed since this session: {entry['path']}")
    return Path(entry['path'])


def run(args, *, launch=subprocess.run):
    folder = args.session.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    # A capture session must not have two writers selecting or replacing steps.
    with (folder/'.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(args, folder, launch)


def _run(args, folder, launch):
    manifest_path = folder/'session.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('schema') != SCHEMA:
            raise ValueError('Not a READY pipeline session directory')
    else:
        if any(p.name != '.pipeline.lock' for p in folder.iterdir()):
            raise ValueError('Choose a new/empty session directory')
        manifest = dict(schema=SCHEMA, inputs={}, status='CREATED', robot_commands_sent=False,
                        capture=dict(dds_xml=str(args.dds_xml.resolve()), namespace=args.namespace,
                                     domain=args.domain, rate_hz=args.rate_hz))
        write_packet(manifest_path, manifest)

    def save(status, **extra):
        if status not in ('FAILED','INTERRUPTED'): manifest.pop('error', None)
        manifest.update(status=status, **extra)
        write_packet(manifest_path, manifest)

    def command(module, *options):
        launch([sys.executable, '-m', module, *map(str, options)], check=True)

    try:
        sources = {}
        for side in ('left', 'right'):
            provided = getattr(args, side)
            entry = manifest['inputs'].get(side)
            if entry:
                path = verify(entry)
                if provided and provided.resolve() != path:
                    raise ValueError('Use a new session to change source recordings')
            elif provided:
                path = provided.resolve(strict=True)
            else:
                # Recover the one saved capture if the parent was interrupted
                # before it recorded the receipt. Never guess across sessions.
                candidates = list((folder/'raw'/side).glob('ready_*_sequence_*.json'))
                if not candidates:
                    if args.headless:
                        raise ValueError('Headless mode requires saved left/right sequences')
                    save('CAPTURING_'+side.upper())
                    config=manifest['capture']
                    print(f'\n{side.upper()}: Enter=녹화 시작 → Enter=저장 후 다음 단계', flush=True)
                    command('igris_object_qp.ready_sequence', '--side', side, '--once',
                            '--output', folder/'raw', '--dds-xml', config['dds_xml'],
                            '--namespace', config['namespace'], '--domain', config['domain'],
                            '--rate-hz', config['rate_hz'])
                    candidates = list((folder/'raw'/side).glob('ready_*_sequence_*.json'))
                if len(candidates) != 1:
                    raise ValueError(f'{side}: expected one saved capture, found {len(candidates)}; '
                                     'resume with --left/--right selecting the intended file')
                path = candidates[0].resolve()
            data = validate(json.loads(path.read_text()))
            if data['side'] != side:
                raise ValueError(f'{side}: wrong recording side')
            sources[side] = path
            manifest['inputs'][side] = artifact(path)
            save(side.upper()+'_SAVED' if manifest['status'] != 'COMPLETED' else 'COMPLETED')

        if manifest.get('outputs'):
            for entry in manifest['outputs'].values(): verify(entry)
            save('COMPLETED')
            return manifest

        receipt = folder/'alignment_result.json'
        if not receipt.exists():
            save('ALIGNING')
            if args.headless:
                from .ready_alignment import Alignment
                from .ready_conversion import convert_file
                alignment = Alignment(*(json.loads(sources[s].read_text()) for s in ('left','right')))
                alignment.set_starts(args.left_start, args.right_start)
                merged = alignment.save(folder/'merged', sources)
                # Preserve the aligned raw sequence even if conditioning fails.
                save('CONVERTING', last_merged=str(merged))
                ready, report = convert_file(merged)
                write_packet(receipt, dict(merged=str(merged), ready=str(ready), report=str(report)))
            else:
                print('Viser에서 시작 시간을 맞춘 후 [합쳐 저장 + READY 변환]을 누르세요.', flush=True)
                command('igris_object_qp.ready_alignment_preview', '--left', sources['left'],
                        '--right', sources['right'], '--port', args.port,
                        '--output', folder/'merged', '--result-json', receipt, '--exit-after-convert')
                if not receipt.exists():
                    save('WAITING_ALIGNMENT')
                    return manifest
        outputs = json.loads(receipt.read_text())
        # Recheck source integrity before accepting a completed child result.
        for entry in manifest['inputs'].values(): verify(entry)
        from .skill_recording import load_recording
        load_recording(outputs['ready'])
        report = json.loads(Path(outputs['report']).read_text())
        if (artifact(outputs['ready']) != report['output_file'] or
                artifact(outputs['merged']) != report['input_file']):
            raise ValueError('Conversion output/report hash mismatch')
        save('COMPLETED', outputs={key: artifact(outputs[key]) for key in ('merged','ready','report')})
        return manifest
    except (Exception, KeyboardInterrupt) as exc:
        save('INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED', error=str(exc))
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', type=Path, help='New session folder, or existing folder to resume')
    p.add_argument('--left', type=Path, help='Reuse an existing left sequence instead of capturing')
    p.add_argument('--right', type=Path, help='Reuse an existing right sequence instead of capturing')
    p.add_argument('--dds-xml', type=Path, default=Path('config/preview_tow3_ig17.xml'))
    p.add_argument('--namespace', default='igris_c_IG17')
    p.add_argument('--domain', type=int, default=0)
    p.add_argument('--rate-hz', type=float, default=100.)
    p.add_argument('--port', type=int, default=8131)
    p.add_argument('--headless', action='store_true', help='Offline merge/convert with explicit start times; no capture/GUI')
    p.add_argument('--left-start', type=float, default=0.)
    p.add_argument('--right-start', type=float, default=0.)
    args = p.parse_args(argv)
    if not args.headless and (args.left_start != 0 or args.right_start != 0):
        p.error('Use --headless for CLI start times; otherwise select them in Viser')
    if args.session is None:
        args.session = Path('artifacts/ready_pipeline')/f'{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}'
    print(f'SESSION {args.session.resolve()}\nREAD ONLY / OFFLINE — 실기 실행은 하지 않습니다.', flush=True)
    try:
        result = run(args)
    except (Exception, KeyboardInterrupt) as exc:
        print(f'Pipeline stopped: {exc}', file=sys.stderr)
        result = None
    print('재개: '+shlex.join(['uv','run','python','scripts/ready_pipeline.py','--session',str(args.session.resolve())]))
    if result and result.get('status') == 'COMPLETED':
        for key, entry in result['outputs'].items(): print(f'{key.upper()} {entry["path"]}')
        print('완료: 오프라인 전처리만 수행했습니다. 실기 실행/GUI READY 교체는 별도입니다.')
    elif result:
        print('미완료: 정렬/변환을 완료하려면 위 명령으로 재개하세요.')
    else:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
