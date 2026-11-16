"""Offline placement review. No SDK, DDS, IK solve, or robot commands."""
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np


def layout_geometry(roll_left=True):
    angle = math.acos((.29**2+.32**2-.41**2)/(2*.29*.32))
    c, s = math.cos(angle/2), math.sin(angle/2)
    sign = 1 if roll_left else -1
    v = np.array([.32, 0., 0.])
    r, p = np.array([-c, sign*s, 0.]), np.array([-c, -sign*s, 0.])
    return dict(vertex=v, roll_direction=r, pallet_direction=p,
        roll_normal=np.array([s, sign*c, 0.]),
        pallet_normal=np.array([s, -sign*c, 0.]),
        roll_measure=v+.29*r, pallet_measure=v+.32*p,
        angle_deg=math.degrees(angle), base_face_distance_m=.32*s)


def rolltainer_beams(thickness):
    """Illustrative frame only; dimensions and base lip thickness need measurement."""
    t = float(thickness)
    if not 0 < t < .1:
        raise ValueError('frame thickness must be in (0, .1) m')
    parts = []
    for x in (t/2, .95-t/2):
        for y in (t/2, .8-t/2):
            parts.append((np.array([x,y,.85]), np.array([t,t,1.7])))
        parts.append((np.array([x,.4,1.7-t/2]), np.array([t,.8,t])))
    parts.append((np.array([.475,.8-t/2,1.7-t/2]), np.array([.95,t,t])))
    parts.append((np.array([.475,.4,t/2]), np.array([.95,.8,t])))
    return parts


def main():
    import viser
    import trimesh
    from viser.extras import ViserUrdf
    from igris_pyroki.solver import BimanualIK, load_pyroki_urdf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8098)
    args = parser.parse_args()
    server = viser.ViserServer(host='127.0.0.1', port=args.port)
    server.scene.add_grid('/ground', width=4, height=4, cell_size=.1, section_size=1.)
    server.scene.add_frame('/base', axes_length=.18, axes_radius=.003)
    server.scene.add_label('/base_label', 'Base XY = (0,0), +X forward', position=(0,0,.03))
    panel = server.gui.add_markdown('## Workcell placement / OFFLINE\n'
        'No DDS, robot command or collision-planning connection.\n'
        'Pallet: 1100 x 1100 x 150 mm. Rolltainer: 950 x 800 x 1700 mm; front OPEN.\n'
        '**Assumptions:** measured vertex is the near corner of both faces; '
        'solids extend away from the robot wedge. Left/right can be mirrored. '
        'Frame thickness/base lip are illustrative, not measured. '
        'Box pose/size is unknown and omitted. Robot pose/height are only a scale reference.')
    side = server.gui.add_checkbox('Rolltainer on robot LEFT (+Y)', initial_value=True)
    frame_mm = server.gui.add_slider('Assumed frame / lip (mm)', min=10, max=60, step=5, initial_value=25)
    show_robot = server.gui.add_checkbox('Show frozen robot reference', initial_value=True)
    height = server.gui.add_slider('Assumed pelvis height (m)', min=.6, max=1.1, step=.01, initial_value=.89)
    top = server.gui.add_button('Top view')
    oblique = server.gui.add_button('Perspective view')
    measured = server.gui.add_text('Derived geometry', '', disabled=True)
    # Read-only FK: no IK solve and no hardware imports.
    ik = BimanualIK()
    source = Path('artifacts/collision_refit_2026-09-10/live_capture_1788981091.json')
    q = json.loads(source.read_text())['q_sdk'] if source.exists() else ik.default_configuration().q_sdk
    root = server.scene.add_frame('/robot_root', position=(0,0,.89), show_axes=False)
    robot = ViserUrdf(server, load_pyroki_urdf(load_meshes=True), root_node_name='/robot_root/robot')
    robot.update_cfg(ik.to_pyroki(q))
    objects = []

    def camera(client, overhead=False):
        client.camera.position = (-.15,0,3.6) if overhead else (-2.0,-2.0,2.2)
        client.camera.look_at = (-.1,0,.35)
        client.camera.up_direction = (1,0,0) if overhead else (0,0,1)

    @server.on_client_connect
    def connected(client):
        camera(client)

    @top.on_click
    def overhead(_):
        for client in server.get_clients().values(): camera(client, True)

    @oblique.on_click
    def perspective(_):
        for client in server.get_clients().values(): camera(client)

    def box(name, center, extents, color, basis=None, opacity=1., wire=False):
        mesh = trimesh.creation.box(extents=extents)
        vertices = np.asarray(mesh.vertices)
        if basis is not None: vertices = vertices @ basis.T
        faces = np.asarray(mesh.faces)
        if basis is not None and np.linalg.det(basis) < 0:
            faces = faces[:, ::-1]
        objects.append(server.scene.add_mesh_simple(name, vertices=vertices+center,
            faces=faces, color=color, opacity=opacity, wireframe=wire))

    def line(name, a, b, color):
        objects.append(server.scene.add_line_segments(name, points=np.array([[a,b]]),
            colors=color, thickness=.004))

    last = None
    try:
        while True:
            root.position = (0,0,float(height.value))
            robot.show_visual = bool(show_robot.value)
            key = (bool(side.value), float(frame_mm.value))
            if key != last:
                last = key
                for obj in objects: obj.remove()
                objects.clear()
                g = layout_geometry(key[0]); v = g['vertex']
                r, rn = g['roll_direction'], g['roll_normal']
                p, pn = g['pallet_direction'], g['pallet_normal']
                rb, pb = np.column_stack((r,rn,[0,0,1])), np.column_stack((p,pn,[0,0,1]))
                # Vertex is assumed the near corner, not the midpoint of a face.
                box('/pallet', v+.55*p+.55*pn+[0,0,.075], [1.1,1.1,.15], (217,133,40), pb)
                for i,(center,size) in enumerate(rolltainer_beams(key[1]/1000)):
                    box(f'/cart/beam{i}', v+rb@center, size, (25,148,186), rb)
                # Side/back envelopes remain wireframe; the entry face is absent.
                for i,(center,size) in enumerate([([0,.4,.85],[.002,.8,1.7]),
                        ([.95,.4,.85],[.002,.8,1.7]),([.475,.8,.85],[.95,.002,1.7])]):
                    box(f'/cart/envelope{i}', v+rb@np.array(center), size, (25,148,186), rb, wire=True)
                z = np.array([0,0,.17])
                a,b = g['roll_measure'],g['pallet_measure']
                for name,x,y,color,label in [
                        ('29',v,a,(20,180,240),'290 mm / rolltainer'),
                        ('32',v,b,(245,125,20),'320 mm / pallet'),
                        ('41',a,b,(150,75,230),'410 mm'),
                        ('base',np.zeros(3),v,(235,60,65),'Base to vertex: 320 mm')]:
                    line('/measure/'+name,x+z,y+z,color)
                    objects.append(server.scene.add_label('/labels/'+name,label,position=(x+y)/2+z))
                objects.append(server.scene.add_label('/labels/cart','950 mm OPEN entrance',
                    position=v+.475*r+[0,0,1.76]))
                measured.value = f"angle={g['angle_deg']:.2f} deg | base-to-face={1000*g['base_face_distance_m']:.1f} mm (NOT robot clearance)"
                print(f"LAYOUT_READY http://localhost:{args.port} | {measured.value} | NO DDS", flush=True)
            time.sleep(.05)
    finally:
        server.stop()


if __name__ == '__main__':
    main()
