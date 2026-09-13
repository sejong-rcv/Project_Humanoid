"""Start the existing read-only viewer detached from an interactive exec session."""
import json
import os
from pathlib import Path
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT/'tools/capture_web.py'


def main():
    try:
        with socket.create_connection(('127.0.0.1', 8789), timeout=1):
            raise SystemExit('Port 8789 is already serving; inspect the existing viewer instead of duplicating it.')
    except ConnectionRefusedError:
        pass
    # Refuse an orphaned existing feed too; restarting it needs separate inspection.
    binary = ROOT/'artifacts/current_mount_readonly/observation_feed'
    for entry in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = entry.read_bytes().split(b'\0')
        except OSError:
            continue
        if os.fsencode(binary) in argv:
            raise SystemExit('An observation feed is already running; inspect it before starting another.')
    out = ROOT/'artifacts/current_mount_readonly'/time.strftime('live_view_%Y%m%d_%H%M%S')
    out.mkdir(exist_ok=False)
    env = os.environ.copy()
    env['CYCLONEDDS_URI'] = 'file:///home/tjkim/workspaces/Project2026.Humanoid/igris/igris_c_sdk_public/cyclonedds.xml'
    commands = [
        [str(binary), '0', 'igris_c_IG17', str(out)],
        ['/home/tjkim/miniforge3/bin/python', '-u', str(WEB), '--port', '8789', '--feed-dir', str(out)],
    ]
    processes = []
    try:
        for name, command in zip(('feed', 'web'), commands):
            with (out/(name+'.log')).open('ab') as log:
                processes.append(subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                                   stdout=log, stderr=subprocess.STDOUT,
                                                   start_new_session=True, close_fds=True))
        time.sleep(1)
        if any(p.poll() is not None for p in processes):
            raise RuntimeError(f'Viewer startup failed; inspect {out}')
    except BaseException:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        raise
    record = dict(url='http://127.0.0.1:8789/', directory=str(out),
                  processes=[dict(pid=p.pid, argv=argv) for p, argv in zip(processes, commands)],
                  actuation_commands_sent=0, camera_settings_changed=False)
    (out/'processes.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
