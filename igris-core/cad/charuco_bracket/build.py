"""URDF-sized strap bracket prototype. All CAD/STL dimensions are millimetres.

Run with Python containing numpy, scipy, trimesh, manifold3d and Pillow.
This is a static fit prototype, not a validated robot accessory.
"""
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
URDF = Path('/home/tjkim/workspaces/Project2026.Humanoid/igris/igris_pyroki/src/igris_pyroki/data/igris_c_description/urdf/igris_c_rcv_hand_pelvis.urdf')
sys.path.insert(0, '/home/tjkim/Documents/Codex/2026-09-09-igris-c-ego-view')
from igris_ego_calib.kinematics import RobotFK


def box(lo, hi):
    lo, hi = np.array(lo), np.array(hi)
    m = trimesh.creation.box(extents=hi-lo)
    m.apply_translation((lo+hi)/2)
    return m


def bore(x0, x1, y, z, diameter):
    m = trimesh.creation.cylinder(radius=diameter/2, height=x1-x0, sections=48)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [0, 1, 0]))
    m.apply_translation([(x0+x1)/2, y, z])
    return m


def union(parts):
    return trimesh.boolean.union(parts, engine='manifold')


def cut(m, holes):
    return trimesh.boolean.difference([m]+holes, engine='manifold')


def robot_meshes():
    fk = RobotFK(URDF)
    root = ET.parse(URDF).getroot()
    meshes, hashes = {}, {}
    for link in root.findall('link'):
        name = link.get('name')
        if not (name.startswith('r_hand') or name in ('r_wrist_connector', 'r_wrist_rod')):
            continue
        for i, visual in enumerate(link.findall('visual')):
            spec = visual.find('geometry/mesh')
            if spec is None:
                continue
            path = URDF.parent.parent/spec.get('filename').split('igris_c_description/')[1]
            mesh = trimesh.load(path, force='mesh')
            mesh.vertices *= np.array(list(map(float, spec.get('scale', '1 1 1').split())))*1000
            origin = visual.find('origin'); t = np.eye(4)
            if origin is not None:
                t[:3, :3] = Rotation.from_euler('xyz', list(map(float, origin.get('rpy', '0 0 0').split()))).as_matrix()
                t[:3, 3] = np.array(list(map(float, origin.get('xyz', '0 0 0').split())))*1000
            f = fk.relative('r_wrist_connector', name,
                            {n: 0. for n in fk.required_joints('r_wrist_connector', name)})
            f[:3, 3] *= 1000
            mesh.apply_transform(f@t)
            meshes[f'{name}_{i}'] = mesh
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return meshes, hashes


def preview(parts, robot, path):
    im = Image.new('RGB', (1600, 1000), 'white'); draw = ImageDraw.Draw(im)
    colors = {'saddle': [45, 145, 180], 'arm': [225, 135, 55],
              'crossbar': [45, 155, 115], 'clip_left': [165, 95, 175], 'clip_right': [165, 95, 175]}
    all_meshes = [(name, m, colors[name]) for name, m in parts.items()]
    all_meshes += [(name, m, [175, 183, 190]) for name, m in robot.items()]
    all_meshes += [('panel', box([97, -72.5, -207.5], [100, 72.5, -12.5]), [235, 235, 220])]
    for col, (axes, label) in enumerate([((0, 2, 1), 'SIDE: wrist X/Z'), ((1, 2, 0), 'FRONT: wrist Y/Z')]):
        draw.text((col*800+25, 25), label+' | mm | STATIC FIT PROTOTYPE', fill='black')
        faces = []
        for name, m, color in all_meshes:
            for t, n in zip(m.triangles, m.face_normals):
                shade = .6+.4*abs(n[axes[2]])
                pts = [(col*800+300+v[axes[0]]*3, 180-v[axes[1]]*3) for v in t]
                faces.append((t[:, axes[2]].mean(), pts, tuple((np.array(color)*shade).astype(int))))
        for _, pts, color in sorted(faces, key=lambda v: v[0]):
            draw.polygon(pts, fill=color)
        draw.line([(col*800+285, 180), (col*800+315, 180)], fill='red', width=2)
        draw.line([(col*800+300, 165), (col*800+300, 195)], fill='red', width=2)
    draw.text((25, 925), 'Blue: strap saddle | Orange: arm | Green: crossbar | Purple: edge clips | Cream: rigid panel (not printed)', fill='black')
    draw.text((25, 950), 'Board plane X=100 mm assumes a 3 mm panel. Straps, fasteners, cables and physical tolerances are not simulated.', fill='black')
    im.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Measured URDF section at wrist Z=-35..-65: X +/-45, Y=-30.65..9.35.
    # 1 mm clearance on +X, 0.8 mm on either Y side for a thin compliant liner.
    saddle = union([box([46, -42, -64], [54, 21, -34]),
                    box([37, -34.65, -64], [54, -31.45, -34]),
                    box([37, 10.15, -64], [54, 13.35, -34])])
    holes = []
    for z in (-41, -57):
        for y in (-37, 16):
            holes.append(box([45, y-2, z-5.5], [55, y+2, z+5.5]))
        for y in (-22.65, 1.35):
            holes += [bore(45, 55, y, z, 4.5), bore(45, 50.2, y, z, 8.4)]
    saddle = cut(saddle, holes)
    rear = box([54, -29, -64], [62, 7.7, -34])
    front = box([84, -30, -124], [90, 30, -96])
    web_points = [[x, y, z] for x, z in [(60, -43), (62, -62), (86, -122), (86, -98)]
                  for y in (-16.65, -4.65)]
    web = trimesh.convex.convex_hull(np.array(web_points))
    arm = union([rear, front, web])
    holes = [bore(53, 66, y, z, 4.5) for y in (-22.65, 1.35) for z in (-41, -57)]
    holes += [bore(80, 91, y, -110, 4.5) for y in (-24, 24)]
    arm = cut(arm, holes)
    crossbar = box([90, -84, -124], [97, 84, -96])
    holes = [bore(89, 98, y, -110, 4.5) for y in (-78, -24, 24, 78)]
    holes += [bore(92.5, 98, y, -110, 8.4) for y in (-24, 24)]
    crossbar = cut(crossbar, holes)
    clips = {}
    for sign, name in ((-1, 'clip_left'), (1, 'clip_right')):
        y0, y1 = sorted([sign*66, sign*84])
        m = box([100, y0, -122], [105, y1, -98])
        clips[name] = cut(m, [bore(99, 106, sign*78, -110, 4.5)])
    parts = dict(saddle=saddle, arm=arm, crossbar=crossbar, **clips)
    # Lightweight fit coupon reproduces the entire saddle contact width/depth.
    coupon = union([box([46, -35, -47], [50, 14, -41]),
                    box([37, -34.65, -47], [50, -31.45, -41]),
                    box([37, 10.15, -47], [50, 13.35, -41])])
    export_parts = dict(fit_coupon=coupon, **parts)
    info = {}
    for name, mesh in export_parts.items():
        if not (mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0 and len(mesh.split()) == 1):
            raise ValueError('Invalid printable solid: '+name)
        # Holes run along print Z. Saddles face open-side up without a bridge.
        # Arm has an inclined overhang and requires slicer-generated support.
        print_mesh = mesh.copy()
        rotation = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        if name in ('saddle', 'fit_coupon'):
            rotation = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
        t = np.eye(4); t[:3, :3] = rotation
        print_mesh.apply_transform(t); print_mesh.apply_translation(-print_mesh.bounds[0])
        print_mesh.export(OUT/(name+'.stl'))
        info[name] = {'print_size_mm': print_mesh.extents.tolist(), 'volume_cm3': mesh.volume/1000,
                      'watertight': True, 'connected_solids': 1,
                      'assembly_bounds_wrist_mm': mesh.bounds.tolist(),
                      'print_rotation_from_wrist': rotation.tolist(),
                      'supports': name == 'arm'}
    robot, hashes = robot_meshes()
    collisions, skipped = [], []
    for name, mesh in robot.items():
        for part, shape in parts.items():
            if not np.all(np.minimum(mesh.bounds[1], shape.bounds[1])-np.maximum(mesh.bounds[0], shape.bounds[0]) > 0):
                continue
            if not (mesh.is_watertight and mesh.volume > 0):
                skipped.append({'part': part, 'robot_mesh': name}); continue
            intersection = trimesh.boolean.intersection([mesh, shape], engine='manifold')
            if intersection.volume > .01:
                collisions.append({'part': part, 'robot_mesh': name, 'volume_mm3': intersection.volume})
    pair_intersections = []
    keys = list(parts)
    for i, a in enumerate(keys):
        for b in keys[i+1:]:
            volume = trimesh.boolean.intersection([parts[a], parts[b]], engine='manifold').volume
            if volume > .01:
                pair_intersections.append({'a': a, 'b': b, 'volume_mm3': volume})
    scene = trimesh.Scene()
    for name, mesh in robot.items():
        m = mesh.copy();m.visual.face_colors = [165, 175, 185, 255];scene.add_geometry(m, node_name=name)
    colors = [[45, 145, 180, 255], [225, 135, 55, 255], [45, 155, 115, 255], [165, 95, 175, 255], [165, 95, 175, 255]]
    for (name, mesh), color in zip(parts.items(), colors):
        m = mesh.copy();m.visual.face_colors = color;scene.add_geometry(m, node_name=name)
    # GLB has metre units, unlike the millimetre STL files.
    scene.apply_scale(.001);scene.export(OUT/'assembly_with_hand.glb')
    preview(parts, robot, OUT/'assembly_preview.png')
    report = {'status': 'STATIC_FIT_PROTOTYPE_NEEDS_PHYSICAL_CHECK', 'stl_units': 'mm',
              'source_urdf': str(URDF), 'source_urdf_sha256': hashlib.sha256(URDF.read_bytes()).hexdigest(),
              'source_mesh_sha256': hashes, 'parts': info,
              'sampled_hand_state': 'All URDF hand joint coordinates zero; no swept-motion check',
              'robot_solid_intersections': collisions, 'uncheckable_overlapping_meshes': skipped,
              'part_intersections': pair_intersections,
              'assumed_panel_mm': [145, 195, 3], 'panel_back_x_wrist_mm': 97,
              'printed_board_center_wrist_mm': [100, 0, -110],
              'board_rotation_xyz_deg': [90, 0, -90],
              'housing_section_mm': {'z_range': [-65, -35], 'x_range': [-45,45], 'y_range': [-30.65,9.35]},
              'fit_clearance_mm': {'front': 1, 'side_each': .8},
              'limitations': ['URDF visual geometry is not a dimensioned manufacturing drawing.',
                  'Real housing dimensions, cable routing and strap access must be checked with the coupon.',
                  'Fasteners, straps and compliant liner are not collision meshes.',
                  'No load, stiffness, slip, creep, print-strength or dynamic safety validation.',
                  'Board outside edge is larger than the original simulation pattern plate. Recheck poses with real mount.']}
    (OUT/'verification.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({'parts': info, 'collisions': collisions, 'skipped': skipped,
                      'part_intersections': pair_intersections}, indent=2))


if __name__ == '__main__':
    main()
