"""Offline preview: three torso boxes and two upper-arm capsules."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import viser
from viser.extras import ViserUrdf

from igris_pyroki.collision_mesh_fit import minimal_upper_body_primitives, primitive_mesh
from igris_pyroki.primitive_collision import TORSO_PARTS, preview_shapes, pack_preview_shapes
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.solver import BimanualIK, load_pyroki_urdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('artifacts/collision_refit_2026-09-10'))
    parser.add_argument('--port', type=int, default=8094)
    args = parser.parse_args()
    poses = json.loads((args.directory/'report.json').read_text())['poses']
    output = args.directory/'minimal_primitives_v2.json'
    legacy = args.directory/'minimal_primitives.json'
    source = output if output.exists() else legacy
    links = minimal_upper_body_primitives()
    if source.exists():
        loaded = json.loads(source.read_text())
        if loaded.get('format') not in ('igris_minimal_collision_preview_v1', 'igris_minimal_collision_preview_v2') or set(loaded['links']) != set(links):
            raise ValueError('unexpected saved minimal preview format')
        links = loaded['links']
    shapes = preview_shapes(links)
    ik = BimanualIK()  # FK only. No solve(), SDK or DDS transport is constructed.
    server = viser.ViserServer(port=args.port)
    server.scene.add_frame('/robot_root', position=(0, 0, .89064), show_axes=False)
    robot = ViserUrdf(server, load_pyroki_urdf(load_meshes=True), root_node_name='/robot_root/robot')
    colors = {'torso_upper': (0, 175, 110), 'torso_middle': (220, 70, 180),
              'torso_lower': (240, 110, 30),
              'l_upper_arm': (30, 75, 210), 'r_upper_arm': (100, 165, 255)}
    frames, handles = {}, {}
    for name in shapes:
        frames[name] = server.scene.add_frame(f'/robot_root/primitives/{name}', show_axes=False)
    @server.on_client_connect
    def focus(client):
        client.camera.position = (.95, .85, 1.35)
        client.camera.look_at = (.08, 0, 1.05)
        client.camera.up_direction = (0, 0, 1)
    server.gui.add_markdown('## Minimal collision preview\n**5 shapes: torso upper/middle/lower Boxes + L/R upper-arm Capsules.** '
        'Offline saved pose; no live IMU, DDS or LowCmd. **Not connected to IK collision checking.**')
    pose_control = server.gui.add_dropdown('Saved joint pose', tuple(poses), initial_value='old_approach_final')
    show_robot = server.gui.add_checkbox('Show robot mesh', initial_value=True)
    show_shapes = server.gui.add_checkbox('Show 5 primitives', initial_value=True)
    wire = server.gui.add_checkbox('Wireframe', initial_value=True)
    select = server.gui.add_dropdown('Edit primitive', tuple(shapes), initial_value='torso_upper')
    center = server.gui.add_vector3('Link-local center (m)', shapes['torso_upper']['center'], step=.001)
    size = server.gui.add_vector3('Box XYZ size (m)', shapes['torso_upper']['size_m'], min=(.001,)*3, step=.001)
    radius = server.gui.add_number('Capsule radius (m)', .048, min=.001, step=.001, visible=False)
    length = server.gui.add_number('Capsule total length (m)', .176, min=.002, step=.001, visible=False)
    status = server.gui.add_text('Status', 'preview only; no clearance/safety verdict', disabled=True)
    save = server.gui.add_button('Save 5 primitives')
    close = server.gui.add_button('Close')
    flags = {'save': False, 'closed': False}
    @save.on_click
    def request_save(_):
        flags['save'] = True
    @close.on_click
    def request_close(_):
        flags['closed'] = True
    last_selection, last_fields, last_pose = None, None, None
    rendered = {}
    print(f'MINIMAL PREVIEW http://localhost:{args.port} | 3 boxes + 2 capsules | no SDK/DDS/IK commands', flush=True)
    try:
        while not flags['closed']:
            name = str(select.value)
            if name != last_selection:
                spec = shapes[name]
                center.value = tuple(spec['center'])
                box = spec['shape'] == 'box'
                size.visible, radius.visible, length.visible = box, not box, not box
                if box:
                    size.value = tuple(spec['size_m'])
                else:
                    radius.value, length.value = spec['radius_m'], spec['length_m']
                last_selection = name
                last_fields = None
            fields = (tuple(center.value), tuple(size.value), float(radius.value), float(length.value))
            if fields != last_fields:
                candidate = deepcopy(shapes[name])
                candidate['center'] = list(center.value)
                if candidate['shape'] == 'box':
                    candidate['size_m'] = list(size.value)
                else:
                    candidate.update(radius_m=float(radius.value), length_m=float(length.value))
                try:
                    primitive_mesh(candidate)
                    shapes[name] = candidate
                    save.disabled = False
                    status.value = 'preview only | 5 shapes | unsaved until Save'
                except ValueError as exc:
                    save.disabled = True
                    status.value = f'invalid edit; last valid geometry retained | {exc}'
                last_fields = fields
            for link, spec in shapes.items():
                key = (json.dumps(spec, sort_keys=True), bool(wire.value))
                if rendered.get(link) != key:
                    mesh = primitive_mesh(spec)
                    if link in handles:
                        handles[link].remove()
                    handles[link] = server.scene.add_mesh_simple(f'/robot_root/primitives/{link}/shape',
                        vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces),
                        color=colors[link], opacity=.3, wireframe=bool(wire.value))
                    rendered[link] = key
                handles[link].visible = bool(show_shapes.value)
            robot.show_visual = bool(show_robot.value)
            pose_name = str(pose_control.value)
            if pose_name != last_pose:
                q = ik.to_pyroki(RobotConfiguration(poses[pose_name]))
                robot.update_cfg(q)
                fk = np.asarray(ik.robot.forward_kinematics(q))
                for link in shapes:
                    parent = 'torso' if link in TORSO_PARTS else link
                    pose = fk[ik.robot.links.names.index(parent)]
                    frames[link].wxyz, frames[link].position = pose[:4], pose[4:]
                last_pose = pose_name
            if flags['save']:
                flags['save'] = False
                if not save.disabled:
                    output.write_text(json.dumps(dict(format='igris_minimal_collision_preview_v2',
                        ik_integrated=False, links=pack_preview_shapes(shapes)), indent=2)+'\n')
                    status.value = f'saved {output} | preview only, not installed in IK'
            time.sleep(.1)
    finally:
        server.stop()


if __name__ == '__main__':
    main()
