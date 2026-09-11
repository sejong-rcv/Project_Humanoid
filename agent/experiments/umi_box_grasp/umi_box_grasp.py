"""Synthetic UMI-style bilateral box clamp, continuous IK, and MuJoCo dynamics.

No DDS, robot adapter, weld, mocap object, or post-reset simulation qpos writes.
The fixed RCV hands use explicitly declared compliant contact-pad proxies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

PYROKI_ROOT = Path('/home/tjkim/workspaces/Project2026.Humanoid/igris/igris_pyroki')
sys.path.insert(0, str(PYROKI_ROOT / 'src'))
import mujoco
from igris_pyroki.assets import load_default_pose
from igris_pyroki.constants import URDF_JOINT_NAMES
from igris_pyroki.sim.mujoco_model import build_fixed_hand_model

BOX_CENTER = np.array([.40, 0., 1.04])
BOX_HALF = np.array([.11, .14, .09])
TCP_OFFSET = np.array([.040, 0., .145])
HZ = 60


def encode_chunk(anchor, future, timestamps):
    relative = np.linalg.inv(anchor)[None] @ np.asarray(future)
    return {'anchor_world': np.asarray(anchor).tolist(),
            'timestamps_s': np.asarray(timestamps).tolist(),
            'relative_poses': relative.tolist()}


def decode_chunk(chunk):
    return np.asarray(chunk['anchor_world'])[None] @ np.asarray(chunk['relative_poses'])


def sample_poses(times, poses, t):
    i = int(np.clip(np.searchsorted(times, t, side='right') - 1, 0, len(times)-2))
    a = float(np.clip((t-times[i])/(times[i+1]-times[i]), 0, 1))
    out = np.tile(np.eye(4), (2, 1, 1))
    for side in range(2):
        out[side, :3, 3] = (1-a)*poses[i, side, :3, 3] + a*poses[i+1, side, :3, 3]
        out[side, :3, :3] = Slerp([0, 1], Rotation.from_matrix(poses[i:i+2, side, :3, :3]))([a]).as_matrix()[0]
    return out


def build_scene(output, noslip_iterations=5):
    base = build_fixed_hand_model(output / 'base.xml')
    tree = ET.parse(base)
    root = tree.getroot()
    root.set('model', 'IGRIS_UMI_bilateral_box_clamp')
    root.find('option').set('integrator', 'implicitfast')
    root.find('option').set('cone', 'elliptic')
    root.find('option').set('noslip_iterations', str(noslip_iterations))
    equality = ET.SubElement(root, 'equality')
    for index, (name, angle) in enumerate(zip(URDF_JOINT_NAMES, load_default_pose().q_sdk)):
        if not 15 <= index < 29:
            ET.SubElement(equality, 'joint', joint1=name,
                          polycoef=f'{angle} 0 0 0 0', solref='.002 1')
    world = root.find('worldbody')
    # Mesh visuals remain the original asset. Contact surrogate is explicit.
    for g in world.findall('.//geom'):
        g.set('contype', '0'); g.set('conaffinity', '0')
    for side in ('l', 'r'):
        body = next(b for b in world.findall('.//body') if b.get('name') == f'{side}_hand_root')
        ET.SubElement(body, 'site', name=f'{side}_tcp', pos=' '.join(map(str, TCP_OFFSET)), size='.006', rgba='0.2 0.9 0.7 1')
        ET.SubElement(body, 'geom', name=f'{side}_contact_pad', type='box',
                      pos='.028 0 .145', size='.012 .045 .060', mass='.025',
                      rgba='.16 .21 .24 1', contype='2', conaffinity='4',
                      friction='1.2 .01 .001', condim='6', solref='.008 1', solimp='.95 .99 .001')
    table = ET.SubElement(world, 'body', name='table', pos='.48 0 .925')
    ET.SubElement(table, 'geom', name='table_top', type='box', size='.22 .40 .025',
                  rgba='.28 .34 .39 1', contype='8', conaffinity='4')
    for x in (-.17, .17):
        for y in (-.34, .34):
            ET.SubElement(table, 'geom', type='box', pos=f'{x} {y} -.45', size='.025 .025 .425', rgba='.16 .20 .24 1', contype='0', conaffinity='0')
    box = ET.SubElement(world, 'body', name='box', pos=' '.join(map(str, BOX_CENTER)))
    ET.SubElement(box, 'freejoint', name='box_free')
    ET.SubElement(box, 'geom', name='box_geom', type='box', size=' '.join(map(str, BOX_HALF)),
                  mass='.4', rgba='.68 .43 .22 1', contype='4', conaffinity='10',
                  friction='1.2 .01 .001', condim='6', solref='.008 1', solimp='.95 .99 .001')
    ET.SubElement(box, 'geom', name='box_tape', type='box', pos='0 0 .0902', size='.018 .1402 .0004',
                  mass='0', rgba='.85 .70 .45 1', contype='0', conaffinity='0')
    ET.SubElement(world, 'light', pos='1 0 3', dir='-.3 0 -1', diffuse='.75 .75 .75')
    visual = root.find('visual')
    if visual is None: visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='1440', offheight='810')
    path = output / 'scene.xml'
    tree.write(path, encoding='unicode')
    return mujoco.MjModel.from_xml_path(str(path))


def ids(model):
    joints = [model.joint(n) for n in URDF_JOINT_NAMES]
    return np.array([j.qposadr[0] for j in joints]), np.array([j.dofadr[0] for j in joints])


def tcp_poses(model, data):
    result = np.tile(np.eye(4), (2, 1, 1))
    for i, side in enumerate(('l', 'r')):
        s = model.site(f'{side}_tcp').id
        result[i, :3, 3] = data.site_xpos[s]
        result[i, :3, :3] = data.site_xmat[s].reshape(3, 3)
    return result


class ContinuousIK:
    """Warm-started, bounded DLS on both exact-model 7-DOF arm Jacobians.

    Joint limits and per-update velocity bounds are enforced. Collision
    avoidance is not solved by this local IK; contact scope is in the manifest.
    """
    def __init__(self, model, q):
        self.model = model
        self.data = mujoco.MjData(model)
        self.qadr, self.dadr = ids(model)
        self.q = np.array(q, copy=True)
        self.lower = np.array([model.joint(n).range[0] for n in URDF_JOINT_NAMES])
        self.upper = np.array([model.joint(n).range[1] for n in URDF_JOINT_NAMES])
        self.jp = np.zeros((3, model.nv)); self.jr = self.jp.copy()
        self.sites = [model.site(f'{s}_tcp').id for s in ('l', 'r')]

    def solve(self, target, dt=1/HZ, iterations=4, velocity_limit=1.5):
        previous = self.q.copy()
        for _ in range(iterations):
            self.data.qpos[self.qadr] = self.q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            for side, site in enumerate(self.sites):
                arm = np.arange(15+7*side, 22+7*side)
                actual_r = self.data.site_xmat[site].reshape(3, 3)
                ep = target[side, :3, 3] - self.data.site_xpos[site]
                er = Rotation.from_matrix(target[side, :3, :3] @ actual_r.T).as_rotvec()
                mujoco.mj_jacSite(self.model, self.data, self.jp, self.jr, site)
                jac = np.vstack([self.jp[:, self.dadr[arm]], .20*self.jr[:, self.dadr[arm]]])
                error = np.r_[ep, .20*er]
                update = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6)*1e-5, error)
                self.q[arm] += np.clip(update, -.08, .08)
                self.q[arm] = np.clip(self.q[arm], self.lower[arm]+.005, self.upper[arm]-.005)
            self.q[15:29] = np.clip(self.q[15:29], previous[15:29]-velocity_limit*dt, previous[15:29]+velocity_limit*dt)
        self.data.qpos[self.qadr] = self.q
        mujoco.mj_kinematics(self.model, self.data)
        return self.q.copy(), tcp_poses(self.model, self.data)


def task_poses(x, half_span, z):
    poses = np.tile(np.eye(4), (2, 1, 1))
    # Palm +X inward; finger +Z forward; mirrored across sagittal plane.
    poses[0, :3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    poses[1, :3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    poses[:, :3, 3] = [[x, half_span, z], [x, -half_span, z]]
    return poses


def demonstration():
    # Deliberately synthetic task-space demonstration; no learned policy claim.
    key_t = np.array([0., 1., 3.5, 5., 6., 8., 10., 12., 13., 14.5, 16.])
    keys = np.array([task_poses(*p) for p in [
        (.35, .28, 1.00), (.35, .28, 1.00), (.40, .21, 1.04),
        (.40, .128, 1.04), (.40, .128, 1.04), (.40, .128, 1.10),
        (.40, .128, 1.10), (.40, .128, 1.04), (.40, .128, 1.04),
        (.40, .23, 1.04), (.35, .28, 1.00)]])
    times = np.arange(round(key_t[-1]*HZ)+1)/HZ
    poses = []
    for t in times:
        i = min(max(0, np.searchsorted(key_t, t, side='right')-1), len(key_t)-2)
        a = np.clip((t-key_t[i])/(key_t[i+1]-key_t[i]), 0, 1)
        s = a*a*a*(10-15*a+6*a*a)
        poses.append(sample_poses(np.array([0., 1.]), keys[i:i+2], s))
    return times, np.array(poses)


def phase(t):
    if t < 1: return 'READY'
    if t < 3.5: return 'APPROACH'
    if t < 5: return 'CLAMP'
    if t < 6: return 'CONTACT HOLD'
    if t < 8: return 'LIFT 6 cm'
    if t < 10: return 'GRASP HOLD'
    if t < 12: return 'LOWER'
    if t < 13: return 'SUPPORTED HOLD'
    if t < 14.5: return 'RELEASE'
    return 'RETREAT'


def errors(actual, desired):
    pos = np.linalg.norm(actual[:, :3, 3]-desired[:, :3, 3], axis=1)*1000
    ori = np.degrees([np.linalg.norm(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).as_rotvec()) for a,b in zip(actual,desired)])
    return pos, ori


def run(args):
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    model = build_scene(output, args.noslip_iterations)
    qadr, dadr = ids(model)
    q0 = load_default_pose().q_sdk.copy(); q0[[18, 25]] = -1.3
    ik = ContinuousIK(model, q0)
    times, original = demonstration()
    for _ in range(100): q0, achieved = ik.solve(original[0], dt=.1, iterations=8)
    initial_error = errors(achieved, original[0])
    print('INITIAL ERROR', [e.tolist() for e in initial_error], flush=True)
    if max(initial_error[0]) > 2 or max(initial_error[1]) > 2:
        raise RuntimeError('initial ready pose unreachable')
    # Every chunk uses its own current reference frame, not incremental deltas.
    chunks = []
    reconstructed = np.empty_like(original)
    for begin in range(0, len(times), 15):
        end = min(begin+15, len(times))
        chunk = encode_chunk(original[begin], original[begin:end], times[begin:end])
        chunk['aperture_m'] = [[None, None]] * (end-begin)
        chunk['aperture_mode'] = 'fixed_RCV_fingers_bilateral_palm_clamp'
        chunks.append(chunk)
        reconstructed[begin:end] = decode_chunk(chunk)
    (output/'umi_actions.json').write_text(json.dumps({'source':'synthetic Cartesian demonstration',
        'pose_convention':'T_world_tcp(t) = T_world_tcp(chunk_start) @ T_relative(t)',
        'timebase':'seconds from episode start', 'hz':HZ, 'chunks':chunks}, indent=2))
    data = mujoco.MjData(model)
    data.qpos[qadr] = q0  # The only simulation robot-state assignment: reset.
    mujoco.mj_forward(model, data)
    kp = np.array([350.]*31); kd = np.array([15.]*31)
    kp[15:29] = np.tile([250, 250, 180, 160, 70, 70, 70], 2)
    kd[15:29] = np.tile([12, 12, 8, 8, 2, 2, 2], 2)
    limits = model.actuator_ctrlrange.copy()
    previous = q0.copy()
    command = q0.copy()
    rows, states = [], []
    boxid = model.body('box').id
    boxgeom = model.geom('box_geom').id
    pads = [model.geom(f'{s}_contact_pad').id for s in ('l', 'r')]
    start_wall = time.perf_counter()
    sim_step_wall = 0.
    for frame, t in enumerate(times):
        scheduled = start_wall + float(t)
        if args.paced:
            time.sleep(max(0., scheduled-time.perf_counter()))
        tick_start = time.perf_counter()
        start = time.perf_counter()
        # Decode scheduled chunk at execution; never replace a future path by its final pose.
        chunk = chunks[frame//15]
        desired = np.asarray(chunk['anchor_world']) @ np.asarray(chunk['relative_poses'][frame%15])
        command, planned = ik.solve(desired)
        solve_ms = (time.perf_counter()-start)*1000
        forces = np.zeros(2); contact_steps = np.zeros(2)
        peak_tau_ratio = 0.
        peak_arm_tau_ratio = 0.
        start_sim = time.perf_counter()
        for substep in range(35):
            alpha = (substep+1)/35
            qref = previous + alpha*(command-previous)
            vref = (command-previous)*HZ
            torque = kp*(qref-data.qpos[qadr]) + kd*(vref-data.qvel[dadr]) + data.qfrc_bias[dadr]
            torque[:15] = 0.; torque[29:] = 0.  # Fixture carries non-arm joints.
            data.ctrl[:] = np.clip(torque, limits[:,0], limits[:,1])
            peak_tau_ratio = max(peak_tau_ratio, float(np.max(np.abs(torque)/limits[:,1])))
            peak_arm_tau_ratio = max(peak_arm_tau_ratio, float(np.max(np.abs(torque[15:29])/limits[15:29,1])))
            mujoco.mj_step(model, data)
            for ci in range(data.ncon):
                c = data.contact[ci]
                for side, pad in enumerate(pads):
                    if {c.geom1,c.geom2} == {pad,boxgeom}:
                        cf=np.zeros(6); mujoco.mj_contactForce(model,data,ci,cf)
                        forces[side] += abs(cf[0])/35
                        contact_steps[side] += 1
        sim_step_wall += time.perf_counter()-start_sim
        mujoco.mj_forward(model, data)
        measured = tcp_poses(model, data)
        pe, re = errors(planned, desired); mpe, mre = errors(measured, desired)
        relative_actual = np.linalg.inv(measured[0]) @ measured[1]
        relative_target = np.linalg.inv(desired[0]) @ desired[1]
        row = {'t_s':float(t), 'phase':phase(t), 'solve_ms':solve_ms,
               'tick_compute_ms':(time.perf_counter()-tick_start)*1000,
               'scheduled_completion_lateness_ms':max(0.,time.perf_counter()-(scheduled+1/HZ))*1000 if args.paced else None,
               'tick_start_lateness_ms':max(0.,tick_start-scheduled)*1000 if args.paced else None,
               'ik_position_error_mm':pe.tolist(), 'ik_orientation_error_deg':re.tolist(),
               'tracking_position_error_mm':mpe.tolist(), 'tracking_orientation_error_deg':mre.tolist(),
               'relative_hand_position_error_mm':float(np.linalg.norm(relative_actual[:3,3]-relative_target[:3,3])*1000),
               'box_position_m':data.xpos[boxid].tolist(), 'pad_normal_force_n':forces.tolist(),
               'bilateral_contact':bool(np.all(contact_steps>0)),
               'joint_tracking_error_rad':float(np.max(np.abs(data.qpos[qadr]-command))),
               'joint_step_rad':float(np.max(np.abs(command-previous))),
               'torque_requested_limit_ratio':peak_tau_ratio,
               'arm_torque_requested_limit_ratio':peak_arm_tau_ratio,
               'box_table_contact':any({c.geom1,c.geom2} == {boxgeom,model.geom('table_top').id} for c in data.contact),
               'box_tilt_deg':float(np.degrees(np.arccos(np.clip(data.xmat[boxid].reshape(3,3)[2,2],-1,1)))),
               'hard_margin_rad':float(np.min(np.minimum(data.qpos[qadr]-ik.lower,ik.upper-data.qpos[qadr])))}
        rows.append(row)
        if frame%2 == 0: states.append({'qpos':data.qpos.copy(),'desired':desired.copy(),'row':row})
        previous=command.copy()
        if frame%120==0: print('RUN',frame,phase(t),'IK mm',pe.round(2),'SIM mm',mpe.round(2),'box z',round(data.xpos[boxid,2],4),'forces',forces.round(2),flush=True)
    wall = time.perf_counter()-start_wall
    latencies = np.array([r['solve_ms'] for r in rows])
    hold = [r for r in rows if 8.5<=r['t_s']<=9.5]
    summary = {
        'simulated_seconds':float(times[-1]), 'frames':len(rows), 'ik_hz':HZ,
        'ik_ms_p50_p95_p99_max':np.percentile(latencies,[50,95,99,100]).tolist(),
        'ik_deadline_misses':int(np.sum(latencies>1000/HZ)),
        'ik_position_error_mm_max':float(np.max([r['ik_position_error_mm'] for r in rows])),
        'ik_orientation_error_deg_max':float(np.max([r['ik_orientation_error_deg'] for r in rows])),
        'tracking_position_error_mm_max':float(np.max([r['tracking_position_error_mm'] for r in rows])),
        'tracking_orientation_error_deg_max':float(np.max([r['tracking_orientation_error_deg'] for r in rows])),
        'hold_bilateral_contact_fraction':float(np.mean([r['bilateral_contact'] for r in hold])),
        'hold_box_lift_mm_min':float(min(r['box_position_m'][2] for r in hold)-BOX_CENTER[2])*1000,
        'hold_normal_force_n_mean':np.mean([r['pad_normal_force_n'] for r in hold],axis=0).tolist(),
        'minimum_hard_joint_margin_rad':min(r['hard_margin_rad'] for r in rows),
        'max_command_joint_velocity_rad_s':max(r['joint_step_rad'] for r in rows)*HZ,
        'max_requested_torque_limit_ratio':max(r['torque_requested_limit_ratio'] for r in rows),
        'max_arm_requested_torque_limit_ratio':max(r['arm_torque_requested_limit_ratio'] for r in rows),
        'hold_table_contact_fraction':float(np.mean([r['box_table_contact'] for r in hold])),
        'hold_box_tilt_deg_max':max(r['box_tilt_deg'] for r in hold),
        'wall_seconds_without_render':wall,'physics_wall_seconds':sim_step_wall,
        'paced_wall_clock':args.paced,
        'tick_compute_ms_p50_p95_p99_max':np.percentile([r['tick_compute_ms'] for r in rows],[50,95,99,100]).tolist(),
        'scheduled_completion_misses':sum(r['scheduled_completion_lateness_ms']>0 for r in rows) if args.paced else None,
        'scheduled_completion_lateness_ms_max':max(r['scheduled_completion_lateness_ms'] for r in rows) if args.paced else None,
        'relative_pose_roundtrip_max_abs':float(np.max(np.abs(reconstructed-original))),
        'box_mass_kg':.4,'box_dimensions_m':(BOX_HALF*2).tolist(),
        'noslip_iterations':args.noslip_iterations,
        'free_space_tracking_position_error_mm_max':float(np.max([r['tracking_position_error_mm'] for r in rows if r['t_s']<3.5 or r['t_s']>14.5])),
        'scope':'Synthetic UMI-style trajectory; MuJoCo Jacobian DLS on igris_pyroki asset; fixed pelvis; fixed fingers; palm pad contact proxies; no learned UMI policy; no DDS.',
        'limitations':['Pad friction=1.2 is an assumed simulation parameter, not measured material friction.',
                       'Robot mesh self collision and robot/table contacts are disabled; not collision-safe hardware evidence.',
                       'IK timing is compute-only on this machine, not full sensor-to-actuator or hard real-time verification.',
                       'No gripper aperture actuation: grasp uses bilateral palm compression.'],
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    summary['contact_lift_pass'] = bool(summary['hold_bilateral_contact_fraction']>.95 and summary['hold_box_lift_mm_min']>40 and summary['hold_table_contact_fraction']==0)
    (output/'metrics.json').write_text(json.dumps(summary,indent=2))
    (output/'trace.json').write_text(json.dumps(rows))
    np.savez_compressed(output/'replay.npz',qpos=np.array([s['qpos'] for s in states]),desired=np.array([s['desired'] for s in states]))
    print(json.dumps(summary,indent=2),flush=True)
    if not args.no_video: render(model,states,output)


def render(model, states, output):
    import cv2
    model.vis.headlight.ambient[:]=[.5,.5,.5]
    model.vis.headlight.diffuse[:]=[.8,.8,.8]
    for gid in range(model.ngeom):
        name=model.geom(gid).name
        body=model.body(model.geom_bodyid[gid]).name
        if 'contact_pad' in name or name.startswith(('box','table')):continue
        if name=='floor':model.geom_rgba[gid]=[.13,.17,.20,1];continue
        model.geom_matid[gid]=-1
        model.geom_rgba[gid]=[.35,.66,.77,1] if body.startswith('l_') else [.88,.58,.29,1] if body.startswith('r_') else [.72,.77,.80,1]
    renderer=mujoco.Renderer(model,height=720,width=1280)
    data=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.lookat[:]=[.17,0,.98];camera.distance=2.35;camera.azimuth=140;camera.elevation=-16
    encoder=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','30','-i','-','-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(output/'umi_box_grasp.mp4')],stdin=subprocess.PIPE)
    try:
        for i,s in enumerate(states):
            data.qpos[:]=s['qpos'];mujoco.mj_forward(model,data)
            renderer.update_scene(data,camera)
            for hand in s['desired']:
                for axis in range(3):
                    scene=renderer.scene; g=scene.geoms[scene.ngeom]
                    color=np.eye(3)[axis].tolist()+[.9]
                    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).flatten(),np.array(color,dtype=np.float32))
                    mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.002,hand[:3,3],hand[:3,3]+.065*hand[:3,axis]);scene.ngeom+=1
            frame=renderer.render().copy(); r=s['row']
            cv2.rectangle(frame,(0,0),(1280,96),(17,25,32),-1)
            cv2.putText(frame,'IGRIS / UMI-STYLE BOX GRASP',(28,37),cv2.FONT_HERSHEY_SIMPLEX,.85,(240,244,247),2,cv2.LINE_AA)
            cv2.putText(frame,f"{r['phase']}   |   t = {r['t_s']:.2f} s",(28,74),cv2.FONT_HERSHEY_SIMPLEX,.64,(117,216,193),1,cv2.LINE_AA)
            cv2.rectangle(frame,(0,618),(1280,720),(17,25,32),-1)
            text1=f"IK {r['solve_ms']:.2f} ms  |  EE tracking {max(r['tracking_position_error_mm']):.1f} mm  |  Box lift {(r['box_position_m'][2]-BOX_CENTER[2])*1000:.1f} mm"
            cv2.putText(frame,text1,(28,649),cv2.FONT_HERSHEY_SIMPLEX,.58,(240,244,247),1,cv2.LINE_AA)
            cv2.putText(frame,f"Palm normal force L/R: {r['pad_normal_force_n'][0]:.1f} / {r['pad_normal_force_n'][1]:.1f} N   |   Free box, friction contact, no weld",(28,677),cv2.FONT_HERSHEY_SIMPLEX,.52,(205,215,223),1,cv2.LINE_AA)
            cv2.putText(frame,'Synthetic UMI trajectory | Fixed pelvis & fingers | Contact-pad proxies | SIM ONLY',(28,704),cv2.FONT_HERSHEY_SIMPLEX,.47,(170,183,194),1,cv2.LINE_AA)
            encoder.stdin.write(frame.tobytes())
            if i in (0,105,165,255,420):cv2.imwrite(str(output/f'frame_{i:04d}.png'),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
            if i%120==0:print('RENDER',i,'/',len(states),flush=True)
    finally:
        renderer.close();encoder.stdin.close()
    if encoder.wait()!=0:raise RuntimeError('video encoding failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('artifacts/umi_box_grasp_20260910'))
    parser.add_argument('--no-video',action='store_true')
    parser.add_argument('--paced',action='store_true',help='Run the IK + physics ticks on a 60 Hz monotonic clock')
    parser.add_argument('--noslip-iterations',type=int,default=5)
    run(parser.parse_args())
