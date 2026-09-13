"""Two printed parts: integrated strap mount + flat ribbed ChArUco backing.

Geometry in wrist millimetres; front sheet stays completely unperforated.
The 145x195 mm backing requires a build plate larger than an A1 mini.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build import box, bore, union, cut, robot_meshes, URDF


def make_parts():
    saddle = union([box([46, -42, -64], [54, 21, -34]),
                    box([37, -34.65, -64], [54, -31.45, -34]),
                    box([37, 10.15, -64], [54, 13.35, -34])])
    slots = [box([45, y-2, z-5.5], [55, y+2, z+5.5])
             for z in (-41, -57) for y in (-37, 16)]
    saddle = cut(saddle, slots)
    rear = box([54, -29, -64], [62, 7.7, -34])
    front = box([84, -30, -124], [90, 30, -96])
    web = trimesh.convex.convex_hull(np.array([[x, y, z]
                for x, z in [(60, -43), (62, -62), (86, -122), (86, -98)]
                for y in (-16.65, -4.65)]))
    mount = cut(union([saddle, rear, front, web]),
                [bore(83, 91, y, -110, 4.5) for y in (-24, 24)])

    # Continuous 3 mm sheet printed face-down. All ribs grow on its rear.
    sheet = box([97, -72.5, -207.5], [100, 72.5, -12.5])
    ribs = [box([92, y, -207.5], [97, y+3, -12.5]) for y in (-72.5, 69.5)]
    ribs += [box([92, -72.5, z], [97, 72.5, z+3]) for z in (-207.5, -15.5)]
    ribs += [box([93, y-1.5, -204.5], [97, y+1.5, -15.5]) for y in (-45, 0, 45)]
    ribs += [box([93, -69.5, z-1.5], [97, 69.5, z+1.5]) for z in (-173, -110, -47)]
    boss = box([90, -30, -124], [97, 30, -96])
    panel = union([sheet, boss]+ribs)
    holes = []
    for y in (-24, 24):
        # Side-loaded M4 hex nut: ~7 mm AF, ~3.2 mm thick; prototype clearances.
        # Slot entrance at boss Z=-96. Stop positions the nut at the screw axis.
        holes += [box([92, y-3.7, -114.2], [95.5, y+3.7, -95]),
                  bore(89, 96.4, y, -110, 4.5)]
    panel = cut(panel, holes)
    return {'integrated_mount': mount, 'printed_backing': panel}


def draw_preview(parts, robot, path):
    im = Image.new('RGB', (1600, 1050), 'white'); d = ImageDraw.Draw(im)
    d.text((25, 25), 'V2: integrated mount + printed backing | STATIC FIT PROTOTYPE', fill='black')
    d.text((25, 55), 'Left: assembled side view | Right: rear face of backing (detached)', fill='black')
    for view in range(2):
        entries = ([(m, [165, 175, 185]) for m in robot.values()]+
                   [(parts['integrated_mount'], [45, 145, 180]), (parts['printed_backing'], [210, 177, 90])]
                   if view == 0 else [(parts['printed_backing'], [210, 177, 90])])
        a, b, depth, sign = (0, 2, 1, 1) if view == 0 else (1, 2, 0, -1)
        faces = []
        for mesh, color in entries:
            for t, n in zip(mesh.triangles, mesh.face_normals):
                shade = .5+.5*abs(n[depth])
                face_color = color
                if view == 1:
                    # Depth coloring distinguishes ribs in the orthographic rear view.
                    face_color = ([75, 120, 155] if t[:, 0].mean() < 91 else
                                  [185, 145, 65] if t[:, 0].mean() < 96 else [235, 226, 193])
                pts = [(view*800+280+v[a]*3, 190-v[b]*3) for v in t]
                faces.append((sign*t[:, depth].mean(), pts, tuple((np.array(face_color)*shade).astype(int))))
        for _, pts, color in sorted(faces, key=lambda x: x[0]):
            d.polygon(pts, fill=color)
    d.text((25, 970), 'Backing: 145 x 195 mm | 3 mm uninterrupted front sheet + rear ribs | Two M4 rear screws', fill='black')
    d.text((25, 995), 'No front holes, edge clips or separate crossbar. Paper adhesive/flatness and real fit remain unvalidated.', fill='black')
    im.save(path)


def main():
    out = HERE/'output'; out.mkdir(parents=True, exist_ok=True)
    parts = make_parts(); info = {}
    for name, mesh in parts.items():
        assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
        assert len(mesh.split()) == 1
        # Front face of backing lies on print bed; mount uses same rotation with support.
        rotation = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
        m = mesh.copy();t = np.eye(4);t[:3, :3] = rotation
        m.apply_transform(t);m.apply_translation(-m.bounds[0]);m.export(out/(name+'.stl'))
        reread = trimesh.load(out/(name+'.stl'), force='mesh')
        assert reread.is_watertight and np.allclose(reread.extents, m.extents, atol=1e-4)
        info[name] = {'print_size_mm': m.extents.tolist(), 'volume_cm3': mesh.volume/1000,
                      'watertight': True, 'connected_solids': 1, 'supports': name=='integrated_mount',
                      'wrist_bounds_mm': mesh.bounds.tolist()}
    shutil.copy2(HERE.parent/'output/fit_coupon.stl', out/'fit_coupon.stl')
    # Final 3 mm front layer must exactly equal a full, unperforated rectangle.
    face_slab = box([97, -72.5, -207.5], [100, 72.5, -12.5])
    missing = trimesh.boolean.difference([face_slab, parts['printed_backing']], engine='manifold')
    assert abs(missing.volume) < 1e-4
    contact = trimesh.boolean.intersection(list(parts.values()), engine='manifold')
    assert abs(contact.volume) < .01
    robot, hashes = robot_meshes(); collisions, skipped = [], []
    for name, mesh in robot.items():
        for part, shape in parts.items():
            overlap = np.minimum(mesh.bounds[1], shape.bounds[1])-np.maximum(mesh.bounds[0], shape.bounds[0])
            if not np.all(overlap > 0):
                continue
            if not (mesh.is_watertight and mesh.volume > 0):
                skipped.append({'part': part, 'mesh': name});continue
            inter = trimesh.boolean.intersection([mesh, shape], engine='manifold')
            if inter.volume > .01:
                collisions.append({'part': part, 'mesh': name, 'volume_mm3': inter.volume})
    assert not collisions and not skipped
    scene = trimesh.Scene()
    for name, mesh in robot.items():
        m = mesh.copy();m.visual.face_colors = [165, 175, 185, 255];scene.add_geometry(m, node_name=name)
    for (name, mesh), color in zip(parts.items(), ([45, 145, 180, 255], [210, 177, 90, 255])):
        m = mesh.copy();m.visual.face_colors = color;scene.add_geometry(m, node_name=name)
    scene.apply_scale(.001);scene.export(out/'assembly_with_hand.glb')
    draw_preview(parts, robot, out/'assembly_preview.png')
    report = {'status': 'STATIC_FIT_PROTOTYPE_NEEDS_PHYSICAL_CHECK', 'revision': 2,
              'stl_units': 'mm', 'main_printed_part_count': 2, 'parts': info,
              'source_urdf': str(URDF), 'source_urdf_sha256': hashlib.sha256(URDF.read_bytes()).hexdigest(),
              'source_mesh_sha256': hashes,
              'unperforated_front_sheet_mm': [145, 195, 3], 'missing_front_sheet_volume_mm3': abs(missing.volume),
              'part_overlap_volume_mm3': abs(contact.volume), 'static_robot_intersections': collisions,
              'skipped_overlapping_meshes': skipped,
              'panel_front_center_wrist_mm': [100, 0, -110],
              'paper_and_adhesive_thickness_included': False,
              'board_rotation_xyz_deg': [90, 0, -90],
              'fasteners': {'M4x12_socket_head_screw': 2, 'M4_hex_nut': 2, '10mm_strap': 2},
              'printer_model': 'Bambu Lab P1S (user confirmed)',
              'printer_fit': '145x195 mm backing fits nominal P1S 256x256 mm bed with brim margin. Check actual slicer placement/exclusions.',
              'limitations': ['All hand joints zero for static mesh intersection only; no swept motion or whole-body pose recheck.',
                 'Printed flatness, fit, nut-pocket tolerances, cable access, slip and strength unvalidated.',
                 'Front plane is nominal plastic surface. Paper and adhesive add an unmeasured offset.',
                 'No printer-specific slicing, print time or mass/strength prediction.']}
    (out/'verification.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ('main_printed_part_count', 'parts', 'missing_front_sheet_volume_mm3',
                      'part_overlap_volume_mm3', 'static_robot_intersections', 'skipped_overlapping_meshes')}, indent=2))


if __name__ == '__main__':
    main()
