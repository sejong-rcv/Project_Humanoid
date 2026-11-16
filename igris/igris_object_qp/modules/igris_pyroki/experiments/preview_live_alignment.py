"""Frozen joint-segment review only: no SDK, DDS, or hardware execution."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import viser
from viser.extras import ViserUrdf

from igris_pyroki.solver import BimanualIK, load_pyroki_urdf
from igris_pyroki.palm_facing import palm_center_poses
from igris_pyroki.primitive_collision import preview_shapes, TORSO_PARTS
from igris_pyroki.collision_mesh_fit import primitive_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8096)
    args = parser.parse_args()
    directory = Path('artifacts/collision_refit_2026-09-10')
    capture = json.loads((directory/'live_capture_1788981091.json').read_text())
    result = json.loads((directory/'live_alignment_1788981091.json').read_text())
    start, end = np.array(capture['command_q']), np.array(result['q_sdk'])
    assert result['success'] and result['command_path_free']
    assert np.array_equal(start[:15], end[:15]) and np.array_equal(start[29:], end[29:])
    ik = BimanualIK()  # FK only; no optimization and no transport.
    server = viser.ViserServer(host='127.0.0.1', port=args.port)
    server.scene.add_frame('/root', position=(0, 0, .89),
                           wxyz=capture['imu_wxyz'], show_axes=False)
    robot = ViserUrdf(server, load_pyroki_urdf(load_meshes=True), root_node_name='/root/robot')
    server.gui.add_markdown('## Frozen alignment path\nOffline snapshot, **NOT live robot control**. '
        '0% = captured LowCmd; 100% = palm-facing target. Waist/legs/neck commands unchanged. '
        'IMU orientation is frozen at capture; no drift correction applied. '
        'Sampled clearance: 8.10 mm (5 mm gate). Not a dynamics or tracking test.')
    slider = server.gui.add_slider('Path progress (%)', min=0, max=100, step=1, initial_value=0)
    playing = server.gui.add_checkbox('Play preview (20 seconds)', initial_value=False)
    show = server.gui.add_checkbox('Show torso / upper-arm collision', initial_value=True)
    shapes = preview_shapes(json.loads((directory/'minimal_primitives_v2.json').read_text())['links'])
    frames, meshes = {}, {}
    for name, spec in shapes.items():
        frames[name] = server.scene.add_frame('/root/collision/'+name, show_axes=False)
        mesh = primitive_mesh(spec)
        meshes[name] = server.scene.add_mesh_simple('/root/collision/'+name+'/shape',
            vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces),
            color=(30, 180, 120), opacity=.2, wireframe=True)
    palms = [server.scene.add_frame('/root/palm_'+side, axes_length=.06, axes_radius=.002)
             for side in ('left', 'right')]
    @server.on_client_connect
    def focus(client):
        client.camera.position = (1.25, 1.15, 1.4)
        client.camera.look_at = (.05, 0, 1.05)
        client.camera.up_direction = (0, 0, 1)
    print(f'OFFLINE ALIGNMENT READY http://localhost:{args.port} | NO DDS / COMMANDS', flush=True)
    previous = None
    last = time.monotonic()
    while True:
        now = time.monotonic()
        if playing.value:
            slider.value = min(100., slider.value + (now-last)*5.)
            if slider.value >= 100:
                playing.value = False
        last = now
        if previous != slider.value:
            previous = slider.value
            q = start + (end-start)*(previous/100.)
            config = ik.to_pyroki(q)
            robot.update_cfg(config)
            fk = np.asarray(ik.robot.forward_kinematics(config))
            for name, frame in frames.items():
                parent = 'torso' if name in TORSO_PARTS else name
                pose = fk[ik.robot.links.names.index(parent)]
                frame.wxyz, frame.position = pose[:4], pose[4:]
            hands = palm_center_poses(ik.forward(q))
            for frame, pose in zip(palms, (hands.left, hands.right)):
                frame.wxyz, frame.position = pose.wxyz, pose.position
        for mesh in meshes.values():
            mesh.visible = show.value
        time.sleep(.03)


if __name__ == '__main__':
    main()
