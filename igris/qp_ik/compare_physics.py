"""Identical fixed-pelvis mj_step replay and side-by-side measured-state video.

This compares offline-generated commands at a common rate. Measured IK latency
is reported separately; it is not hidden by claiming a live 100 Hz controller.
"""
import argparse
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from igris.hl_ik.common import SDK_NAMES, EE_NAMES, ROOT, save_json, sha256
from igris_ik.realtime.robot_control import VENDOR_HOLD_KP, VENDOR_HOLD_KD
from igris_ik.sim.mujoco_model import build_fixed_hand_model
from .compare_curobo import Evaluator, stats


def model_at(out):
    path = out/'physics/model.xml'
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        build_fixed_hand_model(path)
        # The same clipped PD law, exposed to implicitfast's velocity derivative.
        # External explicit -kd*qvel torques destabilize the tiny wrist inertia.
        tree = ET.parse(path)
        tree.getroot().find('option').set('integrator', 'implicitfast')
        for actuator in tree.getroot().find('actuator'):
            i = list(SDK_NAMES).index(actuator.get('name'))
            actuator.tag = 'general'
            actuator.set('forcerange', actuator.attrib.pop('ctrlrange'))
            actuator.set('forcelimited', 'true')
            actuator.set('ctrllimited', 'false')
            actuator.set('biastype', 'affine')
            actuator.set('biasprm', f'0 {-VENDOR_HOLD_KP[i]:.17g} {-VENDOR_HOLD_KD[i]:.17g}')
        tree.write(path, encoding='utf-8', xml_declaration=True)
    return mujoco.MjModel.from_xml_path(str(path)), path


def addresses(model):
    return (np.array([model.joint(n).qposadr[0] for n in SDK_NAMES]),
            np.array([model.joint(n).dofadr[0] for n in SDK_NAMES]),
            np.array([model.actuator(n).id for n in SDK_NAMES]))


def pose_errors(model, data, target):
    torso = model.body('torso').id
    rot = data.xmat[torso].reshape(3, 3)
    origin = data.xpos[torso]
    result = []
    for i, name in enumerate(EE_NAMES):
        body = model.body(name).id
        pos = rot.T@(data.xpos[body]-origin)
        actual_rot = rot.T@data.xmat[body].reshape(3, 3)
        angle = (Rotation.from_matrix(actual_rot)*Rotation.from_quat(target[i, 3:], scalar_first=True).inv()).magnitude()
        result.append([np.linalg.norm(pos-target[i, :3]), angle])
    return np.array(result).max(axis=0)


def simulate(out):
    model, path = model_at(out)
    qadr, dadr, aadr = addresses(model)
    limits = model.actuator_forcerange[aadr]
    kp, kd = VENDOR_HOLD_KP.copy(), VENDOR_HOLD_KD.copy()
    evaluator = Evaluator()
    manifest = json.loads((out/'inputs.json').read_text())
    report = {}
    for name, meta in manifest.items():
        for backend in ['qp', 'curobo']:
            filename = out/f'physics/{backend}_{name}.npz'
            if filename.exists():
                raise FileExistsError(filename)
            with np.load(out/backend/(name+'.npz')) as source:
                commands, initial, goals, dt = source['q'], source['initial_q'], source['goals'], float(source['dt'])
                accepted, reasons = source['accepted'], source['reasons']
            data = mujoco.MjData(model)
            data.qpos[qadr] = initial
            mujoco.mj_forward(model, data)
            initial_error = pose_errors(model, data, evaluator.fk(initial))
            if initial_error[0] > 1e-6 or initial_error[1] > 1e-5:
                raise RuntimeError(f'physics/FK parity failed {initial_error}')
            substeps = round(dt/model.opt.timestep)
            assert abs(substeps*model.opt.timestep-dt) < 1e-10
            previous = initial.copy()
            physics_steps = 0
            peak_torque = np.zeros(31)
            clips = np.zeros(31, dtype=int)

            def step_command(command):
                nonlocal physics_steps
                torque = kp*(command-data.qpos[qadr])-kd*data.qvel[dadr]+data.qfrc_bias[dadr]
                clips[:] += (torque < limits[:, 0]) | (torque > limits[:, 1])
                applied = np.clip(torque, limits[:, 0], limits[:, 1])
                peak_torque[:] = np.maximum(peak_torque, np.abs(applied))
                data.ctrl[aadr] = kp*command+data.qfrc_bias[dadr]
                mujoco.mj_step(model, data)
                physics_steps += 1
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    raise RuntimeError('nonfinite physical state')

            # One initial assignment, then only torque-driven mj_step integration.
            for _ in range(round(1/model.opt.timestep)):
                step_command(initial)
            warmup_steps = physics_steps
            qs, velocities, errors, hits, tracking = [], [], [], [], []
            for i, command in enumerate(commands):
                for k in range(substeps):
                    alpha = (k+1)/substeps
                    step_command(previous+alpha*(command-previous))
                previous = command.copy()
                mujoco.mj_forward(model, data)
                q = data.qpos[qadr].copy()
                qs.append(q)
                velocities.append(data.qvel[dadr].copy())
                errors.append(pose_errors(model, data, goals[i]))
                tracking.append(np.max(np.abs(q[15:29]-command[15:29])))
                _, _, hit = evaluator.score(q, goals[i])
                if hit:
                    hits.append(dict(frame=i, **hit))
            errors = np.array(errors)
            np.savez_compressed(filename, measured_q=qs, measured_dq=velocities, command_q=commands,
                                goals=goals, dt=dt, errors=errors, joint_tracking_error_rad=tracking,
                                physics_steps=physics_steps, initial_q=initial, sdk_names=SDK_NAMES,
                                accepted=accepted, reasons=reasons)
            pose_ok = (errors[:, 0] <= .005) & (errors[:, 1] <= np.deg2rad(2))
            summary = dict(frames=len(commands), physics_steps=physics_steps, warmup_steps=warmup_steps,
                position_mm=stats(errors[:, 0]*1000), angle_deg=stats(np.rad2deg(errors[:, 1])),
                pose_pass=int(pose_ok.sum()), accepted_pose_pass=int((pose_ok & accepted).sum()),
                solver_accepted_frames=int(accepted.sum()),
                seed_rejected=bool(str(reasons[0]).startswith('invalid_seed:')),
                joint_tracking_deg=stats(np.rad2deg(tracking)), detailed_collision_frames=len(hits),
                detailed_hits=hits, initial_fk_parity=initial_error.tolist(),
                arm_torque_clip_substeps=int(clips[15:29].sum()), arm_peak_torque_nm=peak_torque[15:29].tolist())
            save_json(filename.with_suffix('.json'), summary)
            report[backend+'_'+name] = summary
            print('physics', backend, name, 'steps', physics_steps, 'pose', summary['pose_pass'],
                  'p95 mm', summary['position_mm']['p95'], flush=True)
    save_json(out/'physics/summary.json', dict(results=report, model_sha256=sha256(path),
        model=str(path), mujoco=mujoco.__version__, timestep=model.opt.timestep,
        kp=kp.tolist(), kd=kd.tolist(), torque_limits=limits.tolist(),
        fixed_pelvis=True, free_base_wbc=False, gravity_bias_compensation=True,
        robot_self_contact_dynamics=False, detailed_self_collision='post-hoc sphere audit on every measured frame',
        controller='same continuous position PD + qfrc_bias + torque limits as FixedPelvisGmrSimulator; native affine force-limited actuators and implicitfast integrate the damping',
        integrator='implicitfast',
        command_schedule='offline-generated trajectories at fixed input timestamps; IK wall latency is not injected into dynamics',
        hardware_commands_sent=0, execution_ready=False,
        source_sha256={str(p):sha256(p) for p in [Path(__file__), ROOT/'igris/igris_curobo/src/igris_ik/sim/mujoco_model.py',
                                                  ROOT/'igris/igris_curobo/src/igris_ik/sim/gmr_replay.py',
                                                  ROOT/'igris/igris_curobo/src/igris_ik/realtime/robot_control.py']}))


def render(out):
    model, _ = model_at(out)
    # Same palette as the existing video helper without its optional cv2 import.
    model.vis.headlight.ambient[:] = .4
    model.vis.headlight.diffuse[:] = .7
    for geom in range(model.ngeom):
        body = model.body(int(model.geom_bodyid[geom])).name
        color = [.20, .62, .86, 1.] if body.startswith('l_') else [.94, .48, .18, 1.] if body.startswith('r_') else [.68, .72, .77, 1.]
        model.geom_matid[geom] = -1
        model.geom_rgba[geom] = [.32, .34, .37, 1.] if model.geom(geom).name == 'floor' else color
    model.vis.global_.offwidth = 800
    model.vis.global_.offheight = 760
    qadr, _, _ = addresses(model)
    renderer = mujoco.Renderer(model, height=760, width=800)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.15, 0, .88]
    camera.distance = 2.5
    camera.azimuth = 160
    camera.elevation = -8
    data = [mujoco.MjData(model), mujoco.MjData(model)]
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 24)
    small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 19)
    manifest = json.loads((out/'inputs.json').read_text())
    names = list(manifest)
    output = out/'mujoco_comparison.mp4'
    if output.exists():
        raise FileExistsError(output)
    snapshots = 0
    with subprocess.Popen(['ffmpeg', '-nostdin', '-loglevel', 'error', '-n', '-f', 'rawvideo',
            '-pixel_format', 'rgb24', '-video_size', '1600x900', '-framerate', '30',
            '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)], stdin=subprocess.PIPE) as writer:
        for name in names:
            sources = [np.load(out/f'physics/{backend}_{name}.npz') for backend in ['qp', 'curobo']]
            try:
                dt = float(sources[0]['dt'])
                duration = len(sources[0]['measured_q'])*dt
                for t in np.arange(round(duration*30))/30:
                    index = min(round(t/dt), len(sources[0]['measured_q'])-1)
                    canvas = Image.new('RGB', (1600, 900), '#111925')
                    draw = ImageDraw.Draw(canvas)
                    for side, (backend, source) in enumerate(zip(['QP / ProxQP', 'cuRobo / VR torso IK'], sources)):
                        state = data[side]
                        state.qpos[qadr] = source['measured_q'][index]
                        mujoco.mj_forward(model, state)
                        renderer.update_scene(state, camera)
                        torso = model.body('torso').id
                        rot = state.xmat[torso].reshape(3, 3)
                        for goal, color in zip(source['goals'][index], [[.05, 1., .9, 1.], [1., .8, .08, 1.]]):
                            geom = renderer.scene.geoms[renderer.scene.ngeom]
                            renderer.scene.ngeom += 1
                            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, [.018]*3,
                                               state.xpos[torso]+rot@goal[:3], np.eye(3).ravel(), np.array(color, dtype=np.float32))
                        canvas.paste(Image.fromarray(renderer.render()), (800*side, 100))
                        p, a = source['errors'][index]
                        joint = np.rad2deg(source['joint_tracking_error_rad'][index])
                        draw.text((800*side+20, 14), backend, font=font, fill='#f0f6ff')
                        draw.text((800*side+20, 49), f'MEASURED EE {p*1000:.2f} mm / {np.rad2deg(a):.2f} deg', font=small, fill='#93def1')
                        draw.text((800*side+20, 76), f'Joint tracking {joint:.2f} deg | {name} | {(index+1)*dt:.2f} s', font=small, fill='#ced8e5')
                        if not source['accepted'][index]:
                            draw.text((800*side+20, 829), f"HELD: {source['reasons'][index]}", font=small, fill='#ff9999')
                    draw.text((22, 867), 'Actual mj_step states | fixed pelvis, same PD + bias compensation | offline command replay, not live IK timing', font=small, fill='#d7e2ec')
                    writer.stdin.write(np.asarray(canvas).tobytes())
                    if name == 'smooth' and abs(t-6.) < 1/60:
                        canvas.save(out/'mujoco_comparison.png')
                        snapshots += 1
                    if name == 'recorded_CMU' and abs(t-2.) < 1/60:
                        canvas.save(out/'mujoco_recorded_CMU.png')
            finally:
                for source in sources:
                    source.close()
            print('rendered', name, flush=True)
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError('ffmpeg failed')
    renderer.close()
    assert snapshots == 1
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['simulate', 'render'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'simulate':
        simulate(args.output.resolve())
    else:
        render(args.output.resolve())
