"""Render received joint positions in nominal CAD and screen candidate segments.

This is a static/path geometry review, not a dynamics run or hardware command.
"""
import json
import os
from pathlib import Path
os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT/'artifacts/current_mount_readonly'
    state = json.loads((out/'current_state.json').read_text())
    plan = json.loads((ROOT/'artifacts/install_cycle_left/plan.json').read_text())
    model = mujoco.MjModel.from_xml_path(plan['loaded_scene'])
    data = mujoco.MjData(model)
    names = plan['joint_names']
    adr = [model.joint(n).qposadr[0] for n in names]
    current = np.array([state['latest']['joints_rad'][n] for n in names])
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom(g).name not in ('integrated_mount', 'printed_backing'):
            model.geom_rgba[g] = [.42, .48, .53, 1]
    renderer = mujoco.Renderer(model, 480, 640)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.08, 0, 1.]; camera.distance = 2.5
    camera.azimuth = 225; camera.elevation = -14
    options = mujoco.MjvOption(); options.sitegroup[:] = 0
    data.qpos[adr] = current; mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=camera, scene_option=options)
    external = renderer.render().copy()
    renderer.update_scene(data, camera='d435_rgb', scene_option=options)
    ego = renderer.render().copy()
    renderer.close()
    frame = Image.new('RGB', (1280, 570), 'white')
    frame.paste(Image.fromarray(external), (0, 50)); frame.paste(Image.fromarray(ego), (640, 50))
    draw = ImageDraw.Draw(frame)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 21)
    draw.text((20, 10), '수신 관절값으로 재현한 자세 · 실촬영 영상 아님', font=font, fill='black')
    draw.text((660, 10), 'D435 명목 시야 · 보드 체결 위치는 CAD 가정', font=font, fill='black')
    draw.text((20, 535), 'ROBOT_STATE_NOT_READY · 명령 전송 0회 · 호이스트 기울기 및 실제 카메라 좌표 미반영', font=font, fill='black')
    frame.save(out/'current_pose_nominal.png')
    cad, obstacles = plan['mounted_cad_ids'], plan['obstacle_geom_ids']
    reviews = []
    for p in plan['captures']:
        goal = current.copy()
        for i, n in enumerate(names):
            if n.startswith('l_') and ('shoulder' in n or 'elbow' in n or 'wrist' in n) or n.startswith('neck_'):
                goal[i] = p['q'][i]
        gap = .2; worst = None
        for u in np.linspace(0, 1, 61):
            data.qpos[adr] = (1-u)*current + u*goal
            mujoco.mj_forward(model, data)
            for a in cad:
                for b in obstacles:
                    d = mujoco.mj_geomDistance(model, data, a, b, .2, None)
                    if d < gap:
                        gap = float(d)
                        worst = dict(alpha=float(u), part=model.geom(a).name,
                                     body=model.body(model.geom_bodyid[b]).name)
        reviews.append(dict(candidate=p['id'], minimum_convex_distance_m=gap, worst=worst,
                            passes_5mm_geometry_screen=gap >= .005))
    result = dict(kind='MEASURED_JOINT_STATIC_AND_SEGMENT_REVIEW', snapshot=state['latest']['source_header'],
                  segments=reviews, dynamics_validated=False, hardware_commands_sent=0,
                  limitations=['Nominal board/camera extrinsics; fixed pelvis orientation',
                               '61 joint interpolation samples per segment; no full self-collision check',
                               'Captured state is a past snapshot, not continuously monitored current state'])
    (out/'geometry_review.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
