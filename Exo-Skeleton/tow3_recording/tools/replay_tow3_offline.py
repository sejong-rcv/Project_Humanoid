#!/usr/bin/env python3
"""Render recorded TOW3 arm targets on an IGRIS model; no dynamics or DDS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault('MUJOCO_GL', 'osmesa')
import cv2
import mujoco
import numpy as np

JOINTS = [f'{side}_{joint}' for side in ('l', 'r') for joint in
          ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow_pitch',
           'wrist_yaw', 'wrist_roll', 'wrist_pitch')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--model', type=Path, required=True, help='IGRIS MuJoCo XML with named arm joints')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--fps', type=int, default=30)
    args = parser.parse_args()
    MODEL = args.model.resolve()
    if not 1 <= args.fps <= 120:
        parser.error('--fps must be between 1 and 120')
    raw = args.episode/'raw.jsonl'
    records = [json.loads(line) for line in raw.read_text().splitlines()]
    samples = [x for x in records if x.get('record_type') == 'sample'
               and x.get('stream') == 'tow3_masterarmstate']
    if samples:
        q = np.asarray([[j['q'] for j in x['data']['joint_state'][15:29]] for x in samples])
        value_label = 'MasterArmState joint_state.q'
    else:
        samples = [x for x in records if x.get('record_type') == 'tow3_telemetry']
        expected_ids = list(range(11, 18))+list(range(21, 28))
        for x in samples:
            assert x['telemetry']['dxl']['id'] == expected_ids, 'Unexpected DXL order'
            assert x['telemetry']['dxl']['fresh'] and x['telemetry']['dxl']['valid']
        q = np.asarray([x['telemetry']['dxl']['jointCmd'] for x in samples])
        value_label = 'WebSocket dxl.jointCmd'
    if len(samples) < 2:
        raise ValueError('Need at least two samples')
    ns = np.array([x['host_receive_monotonic_ns'] for x in samples], dtype=np.int64)
    t = (ns-ns[0])/1e9
    assert np.all(np.diff(t) > 0), 'Non-monotonic recording'
    assert q.shape == (len(t), 14) and np.isfinite(q).all()
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    indices = np.array([model.joint(name).qposadr[0] for name in JOINTS])
    # Fixed legs, neck and waist are display context, never robot feedback.
    for i in range(model.ngeom):
        body = model.body(int(model.geom_bodyid[i])).name
        model.geom_rgba[i] = ([.22,.61,.78,1] if body.startswith('l_') else
                             [.94,.56,.24,1] if body.startswith('r_') else [.55,.59,.64,1])
    model.vis.headlight.ambient[:] = .6
    model.vis.headlight.diffuse[:] = .7
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 540
    renderer = mujoco.Renderer(model, 420, 480)
    cameras = []
    for angle in (180, 135):
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0, 0, 1.10]
        camera.distance = 1.65
        camera.azimuth = angle
        camera.elevation = -12
        cameras.append(camera)

    def render(seconds):
        i = min(len(t)-1, max(0, int(np.searchsorted(t, seconds, side='right')-1)))
        data.qpos[indices] = q[i]
        mujoco.mj_kinematics(model, data)
        image = np.full((540, 960, 3), (22, 27, 34), np.uint8)
        for j, camera in enumerate(cameras):
            renderer.update_scene(data, camera=camera)
            image[65:485,j*480:(j+1)*480] = renderer.render()
        def text(label, xy, size=.6, color=(230,235,240)):
            cv2.putText(image, label, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
        text('TOW3 recorded arm motion', (20,28), .8)
        text(f'{seconds:05.2f} / {t[-1]:05.2f} s   |   1x   |   sample {i+1}/{len(t)}', (20,53), .55)
        text('FRONT', (20,89), .5)
        text('OBLIQUE', (500,89), .5)
        text('Left arm: blue   Right arm: orange   |   IGRIS kinematic preview', (20,508), .54)
        age = seconds-t[i]
        text(value_label + ' | Other joints fixed | No robot commands', (20,531), .49)
        if age > .15:
            text(f'DATA GAP: holding last sample ({age:.2f}s)', (480,53), .5, (255,182,78))
        return image

    preview = render(float(t[np.argmax(np.linalg.norm(q-q[0], axis=1))]))
    cv2.imwrite(str(args.episode/'replay_preview.jpg'), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    if args.preview:
        renderer.close()
        return
    fps = args.fps
    frames = np.arange(int(np.ceil(t[-1]*fps))+1)/fps
    video = args.episode/'replay_offline.mp4'
    encoder = subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo',
        '-pixel_format','rgb24','-video_size','960x540','-framerate',str(fps),'-i','-',
        '-an','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(video)], stdin=subprocess.PIPE)
    try:
        for n, seconds in enumerate(frames):
            encoder.stdin.write(render(min(seconds,t[-1])).tobytes())
            if n % 200 == 0:
                print(f'Rendered {seconds:.1f}/{t[-1]:.1f}s', flush=True)
    finally:
        encoder.stdin.close()
        code = encoder.wait()
        renderer.close()
    if code:
        raise RuntimeError(f'ffmpeg exit {code}')
    evidence = dict(source=str(raw), source_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
        model=str(MODEL), model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        source_samples=len(samples), source_duration_s=float(t[-1]), video_frames=len(frames), fps=fps,
        mapping=dict(zip(range(15,29),JOINTS)), value=value_label,
        sampling='zero-order hold by host receive monotonic time; no interpolation',
        fixed_context='waist, legs, neck at model defaults', dynamics_steps=0, robot_commands_sent=0)
    (args.episode/'replay_manifest.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(video)


if __name__ == '__main__':
    main()
