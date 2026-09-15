"""Refit selected CAD links (elbow through fixed RCV hand by default), without robot I/O.

    OPENBLAS_NUM_THREADS=1 python tools/refit_lower_arm_collision.py --output COPY.yml

COPY.yml must contain an existing model. Only the selected sphere lists change;
the collision pairs and runtime buffers are preserved. Hand geometry uses the
same fixed finger angles and link transforms as the viewer/runtime URDF.
Use --links pelvis,l_hip_frame,r_hip_frame,l_hip_bracket,r_hip_bracket for the hips.
Hips use the closed CAD solid, an 8 mm fitting allowance and a checked 13 mm
surface-protrusion bound. The runtime self-collision buffer is not changed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
import yaml

from igris_ik.assets import load_default_pose, load_visual_urdf, urdf_configuration
from refit_upper_body_collision import cover_mesh

LOWER_ARM_LINKS = tuple(f'{side}_{part}' for side in ('l', 'r') for part in
                        ('elbow_bracket', 'forearm', 'wrist_connector', 'wrist_rod', 'hand_root'))

PELVIS_HIP_LINKS = ('pelvis', 'l_hip_frame', 'r_hip_frame', 'l_hip_bracket', 'r_hip_bracket')
CAD_REFIT_LINKS = LOWER_ARM_LINKS + PELVIS_HIP_LINKS


def cad_meshes(names=LOWER_ARM_LINKS):
    urdf = load_visual_urdf(load_meshes=True)
    urdf.update_cfg(urdf_configuration(urdf, load_default_pose()))
    result = {}
    for name in names:
        inverse = np.linalg.inv(urdf.get_transform(name, 'base_link'))
        parts = []
        for node in urdf.scene.graph.nodes_geometry:
            parent = urdf.scene.graph.transforms.parents[node]
            is_hand = name.endswith('hand_root') and parent.startswith(name[:2] + 'hand_')
            if parent != name and not is_hand:
                continue
            transform, geometry = urdf.scene.graph.get(node)
            mesh = urdf.scene.geometry[geometry].copy()
            mesh.apply_transform(inverse @ transform)
            parts.append(mesh)
        result[name] = trimesh.util.concatenate(parts)
    return result


def fit_metrics(mesh, values, *, solid=False):
    spheres = np.array([s['center'] + [s['radius']] for s in values])
    assert spheres.ndim == 2 and spheres.shape[1] == 4
    assert np.isfinite(spheres).all() and (spheres[:, 3] > 0).all()
    # Each triangle must fit wholly inside at least one convex sphere. Checking
    # only mesh vertices can miss gaps between adjacent spheres.
    vertices, faces = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=.012, max_iter=10)
    triangles = vertices[faces]
    gap = np.full(len(triangles), np.inf)
    for x, y, z, radius in spheres:
        gap = np.minimum(gap, np.linalg.norm(triangles - [x, y, z], axis=-1).max(1) - radius)
    lo, hi = mesh.bounds
    protrusion = max(0., float((lo - (spheres[:, :3] - spheres[:, 3, None]).min(0)).max()),
                     float(((spheres[:, :3] + spheres[:, 3, None]).max(0) - hi).max()))
    result = dict(count=len(spheres), max_radius_mm=float(spheres[:, 3].max() * 1000),
                  aabb_protrusion_mm=protrusion * 1000, max_triangle_gap_mm=float(gap.max() * 1000))
    if solid:
        assert mesh.is_volume
        inside = trimesh.proximity.signed_distance(mesh, spheres[:, :3])
        assert (inside > 0).all(), 'Sphere centers must be inside the CAD solid'
        # The inscribed ball is inside the CAD: radius minus its clearance bounds
        # protrusion in every direction, including concave cutouts (not just AABB).
        result['surface_protrusion_bound_mm'] = float((spheres[:, 3] - inside).max() * 1000)
        assert result['surface_protrusion_bound_mm'] <= 13., result
    return result


def refit_links(kinematics, names=LOWER_ARM_LINKS):
    names = set(names)
    if not names <= set(CAD_REFIT_LINKS):
        raise ValueError(f'Unsupported CAD refit links: {names - set(CAD_REFIT_LINKS)}')
    report = {}
    for name, mesh in cad_meshes(n for n in CAD_REFIT_LINKS if n in names).items():
        previous = kinematics['collision_spheres'].get(name)
        before = fit_metrics(mesh, previous) if previous else None
        hip = name in PELVIS_HIP_LINKS
        fitted = cover_mesh(mesh, grid_spacing=.005 if 'wrist' in name or 'hip_bracket' in name else .01,
                            use_convex_hull=not hip, fit_allowance=.008 if hip else .005)
        after = fit_metrics(mesh, fitted, solid=hip)
        assert after['max_triangle_gap_mm'] <= .0001, (name, after)
        assert after['aabb_protrusion_mm'] <= 13., (name, after)
        kinematics['collision_spheres'][name] = fitted
        report[name] = dict(before=before, after=after)
        print(json.dumps({name: report[name]}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--links', default=','.join(LOWER_ARM_LINKS), help='comma-separated CAD link names')
    parser.add_argument('--check', action='store_true', help='validate the stored spheres without writing')
    args = parser.parse_args()
    names = tuple(args.links.split(','))
    if not set(names) <= set(CAD_REFIT_LINKS):
        parser.error('unsupported link in --links')
    doc = yaml.safe_load(args.output.read_text())
    if args.check:
        for name, mesh in cad_meshes(names).items():
            metrics = fit_metrics(mesh, doc['kinematics']['collision_spheres'][name], solid=name in PELVIS_HIP_LINKS)
            assert metrics['max_triangle_gap_mm'] <= .0001, (name, metrics)
            assert metrics['aabb_protrusion_mm'] <= 13., (name, metrics)
        print(f'PASS: all {len(names)} selected links cover their subdivided CAD triangles')
        return
    report = refit_links(doc['kinematics'], names)
    from build_curobo_model import _write
    _write(doc, args.output)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
