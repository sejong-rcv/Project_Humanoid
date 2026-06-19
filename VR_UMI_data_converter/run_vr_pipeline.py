"""
Convert a VR session (folder of recording_* dirs) into a UMI replay buffer.
python run_vr_pipeline.py vr_dataset
"""
import sys
import os
ROOT_DIR = os.path.dirname(__file__)
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

import pathlib
import click
import subprocess


@click.command()
@click.argument('session_dir')
@click.option('--target_hz', type=float, default=30.0)
@click.option('--gripper_width', type=float, default=0.0)
def main(session_dir, target_hz, gripper_width):
    session = pathlib.Path(os.path.expanduser(session_dir)).absolute()
    recordings = sorted(str(p) for p in session.glob('recording_*') if p.is_dir())
    assert len(recordings) > 0, f"no recording_* dirs in {session}"
    output = str(session / 'dataset.zarr.zip')
    script = pathlib.Path(ROOT_DIR).joinpath(
        'scripts_vr_pipeline', '00_generate_replay_buffer_vr.py')
    assert script.is_file()
    cmd = ['python', str(script), *recordings,
           '-o', output,
           '--target_hz', str(target_hz),
           '--gripper_width', str(gripper_width)]
    result = subprocess.run(cmd)
    assert result.returncode == 0
    print(f"Done -> {output}")


if __name__ == "__main__":
    main()
