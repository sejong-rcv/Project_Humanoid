"""Nominal geometric preview from measured state; no dynamics or DDS commands."""
import json
import os
from pathlib import Path
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .capture_session import target_for, MOVING
from .dds import URDF_NAMES
import math

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'artifacts/install_cycle_left/plan.json'
PRESETS = ROOT/'artifacts/install_cycle_left/left_presets.sim_only.json'


def parse_ik(values, unit, current):
    names=[URDF_NAMES[i] for i in MOVING]
    if unit not in ('rad','deg'):raise ValueError('단위는 rad 또는 deg입니다')
    if isinstance(values,list):
        if len(values) not in (7,9):raise ValueError('배열은 왼팔 7축 또는 왼팔+목 9축 순서로 입력하세요')
        values=dict(zip(names,values))
    if not isinstance(values,dict) or not values or set(values)-set(names):
        raise ValueError('왼팔·목 관절 이름만 입력할 수 있습니다')
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in values.values()):
        raise ValueError('모든 IK 값은 유한한 숫자여야 합니다')
    goal={n:float(current[i]) for i,n in zip(MOVING,names)}
    goal.update({n:float(v)*(math.pi/180 if unit=='deg' else 1) for n,v in values.items()})
    return goal


def preview_pose(snapshot, candidate, output, custom_joints=None,
                 camera_calibration_path=None, camera_adapter=None):
    presets = {p['id']: p for p in json.loads(PRESETS.read_text())['presets']}
    if custom_joints is None and candidate not in presets:
        raise ValueError('알 수 없는 후보입니다')
    plan = json.loads(PLAN.read_text())
    start = np.asarray(snapshot['q'])
    goal = target_for(start, custom_joints if custom_joints is not None else presets[candidate]['joints_rad'])
    scene = plan['loaded_scene']
    camera_model = dict(mode='nominal')
    if camera_calibration_path is not None:
        if camera_adapter is None:
            raise ValueError('Measured camera calibration requires a configured camera adapter')
        audit = camera_adapter(Path(output)/'camera_model', camera_calibration_path, scene)
        scene = audit['calibrated_scene']
        camera_model = {k: audit[k] for k in ('calibration_sha256', 'calibrated_scene',
                                              'resolution', 'requested_K', 'loaded_K',
                                              'loaded_K_max_abs_error_px')}
        camera_model['mode'] = 'measured_rgb_intrinsics'
    model = mujoco.MjModel.from_xml_path(scene)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    data = mujoco.MjData(model)
    adr = [model.joint(n).qposadr[0] for n in plan['joint_names']]
    bounds = np.asarray([model.joint(n).range for n in plan['joint_names']])
    duration = max(6., float(1.875*np.max(np.abs(goal-start))/.15))
    gap, worst = .2, None
    trace = []
    for u in np.linspace(0, 1, 61):
        s = 10*u**3-15*u**4+6*u**5
        q = start+s*(goal-start)
        data.qpos[adr] = q
        mujoco.mj_forward(model, data)
        trace.append(dict(time_s=float(u*duration), q=q.tolist()))
        for a in plan['mounted_cad_ids']:
            for b in plan['obstacle_geom_ids']:
                distance = mujoco.mj_geomDistance(model, data, a, b, .2, None)
                if distance < gap:
                    gap = float(distance)
                    worst = dict(progress=float(u), part=model.geom(a).name,
                                 body=model.body(model.geom_bodyid[b]).name)
    margin = float(np.min(np.minimum(np.minimum(start, goal)-bounds[:, 0],
                                     bounds[:, 1]-np.maximum(start, goal))))
    renderer = mujoco.Renderer(model, 360, 480)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [.08, 0, 1.]; cam.distance = 2.5; cam.azimuth = 225; cam.elevation = -14
    options = mujoco.MjvOption(); options.sitegroup[:] = 0
    canvas = Image.new('RGB', (960, 800), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        camera_label = 'MEASURED RGB INTRINSICS' if camera_calibration_path is not None else 'NOMINAL CAMERA'
        for row, (label, q) in enumerate([(f'MEASURED START / {camera_label}', start), (f'CANDIDATE / {camera_label}', goal)]):
            data.qpos[adr] = q
            mujoco.mj_forward(model, data)
            for col, camera in enumerate([cam, 'd435_rgb']):
                renderer.update_scene(data, camera=camera, scene_option=options)
                canvas.paste(Image.fromarray(renderer.render().copy()), (col*480, row*400+30))
            draw.text((10, row*400+10), label, fill='black')
    finally:
        renderer.close()
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    canvas.save(out/'preview.jpg')
    result = dict(candidate=candidate, generated_unix_s=time.time(),
                  source_snapshot=snapshot, start_q=start.tolist(), goal_q=goal.tolist(),
                  joint_names=plan['joint_names'], duration_s=duration,
                  camera_model=camera_model,
                  min_board_clearance_m=gap, worst=worst, joint_limit_margin_rad=margin,
                  passes_geometry_screen=gap >= .005 and margin >= 0,
                  sampling_points=61, dynamics_validated=False, hardware_approved=False,
                  changed_joints=[n for i, n in enumerate(plan['joint_names']) if abs(goal[i]-start[i]) > 1e-8],
                  limitations=[('Measured RGB intrinsics; nominal camera extrinsics and board mounting; fixed pelvis'
                                if camera_calibration_path is not None else 'Nominal camera and board mounting; fixed pelvis'),
                               'Mounted CAD vs selected robot obstacles only, not full self collision',
                               '61 discrete configurations, not continuous collision proof'],
                  actuation_commands_sent=0)
    (out/'preview.json').write_text(json.dumps(result, indent=2)+'\n')
    (out/'trajectory.preview_only.json').write_text(json.dumps(trace)+'\n')
    return result
