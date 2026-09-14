"""Fit torso/upper-arm spheres entirely inside CAD, without robot I/O.

Raw spheres stay 1 micrometre inside the closed CAD solid. Their 4.5 mm
expansions cover every subdivided surface triangle, so the existing 5 mm runtime
buffer covers the CAD surface. Other links keep their existing fitting policy.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
import yaml

from igris_ik.model import data_root, model_yaml


def cover_mesh(mesh, *, grid_spacing=.01, use_convex_hull=True, fit_allowance=.005):
    grid = np.array(np.meshgrid(*[np.arange(a + grid_spacing / 2, b, grid_spacing) for a, b in mesh.bounds.T],
                               indexing="ij")).reshape(3, -1).T
    if not use_convex_hull and not mesh.is_volume:
        raise ValueError('A closed, consistently oriented mesh is required for concave CAD fitting')
    inside = trimesh.proximity.signed_distance(mesh.convex_hull if use_convex_hull else mesh, grid)
    centers, radii = grid[inside > 0], inside[inside > 0] + fit_allowance
    vertices, faces = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=.012, max_iter=10)
    triangles = vertices[faces]
    gap, balls = np.full(len(triangles), np.inf), {}
    while gap.max() > 1e-7:
        triangle = triangles[gap.argmax()]
        needed = np.linalg.norm(triangle[:, None] - centers, axis=-1).max(0)
        eligible = np.flatnonzero(needed <= radii)
        if len(eligible):
            index = eligible[np.argmax(radii[eligible])]
        else:
            index = (needed - radii).argmin()
            radii[index] = needed[index] + 1e-6
        balls[int(index)] = dict(center=centers[index].tolist(), radius=float(radii[index]))
        gap = np.minimum(gap, np.linalg.norm(triangles - centers[index], axis=-1).max(1) - radii[index])
        if len(balls) > 1000:
            raise RuntimeError("Unexpected CAD coverage complexity; inspect the mesh before increasing the budget")
    return list(balls.values())


def inscribe_mesh(mesh, values):
    if not mesh.is_volume:
        raise ValueError('Inscribed spheres require a closed, consistently oriented CAD solid')
    spheres = np.array([v['center'] + [v['radius']] for v in values])
    clearance = trimesh.proximity.signed_distance(mesh, spheres[:, :3]) - 1e-6
    spheres = spheres[clearance > 0].copy()
    spheres[:, 3] = np.minimum(spheres[:, 3], clearance[clearance > 0])
    vertices, faces, parent = trimesh.remesh.subdivide_to_size(
        mesh.vertices, mesh.faces, max_edge=.003, max_iter=10, return_index=True)
    triangles = vertices[faces]
    gap = np.full(len(faces), np.inf)
    for sphere in spheres:
        gap = np.minimum(gap, np.linalg.norm(triangles - sphere[:3], axis=-1).max(1) - sphere[3])
    balls = list(spheres)
    # ponytail: greedy surface repair; optimize the cover only if the sphere budget is exceeded.
    while gap.max() > .0045:
        i = int(gap.argmax())
        triangle = triangles[i]
        # Keep the CAD face normal: subdivided slivers can have zero numerical normals.
        centers = triangle.mean(0) - np.geomspace(.000002, .2, 64)[:, None] * mesh.face_normals[parent[i]]
        radii = trimesh.proximity.signed_distance(mesh, centers) - 1e-6
        centers, radii = centers[radii > 0], radii[radii > 0]
        if not len(radii):
            raise RuntimeError('No interior sphere at an uncovered CAD triangle')
        needed = np.linalg.norm(triangle[:, None] - centers, axis=-1).max(0) - radii
        j = int(needed.argmin())
        if needed[j] >= gap[i] - 1e-7 or len(balls) >= 1000:
            raise RuntimeError('Inscribed CAD coverage did not converge within the sphere budget')
        balls.append(np.r_[centers[j], radii[j]])
        gap = np.minimum(gap, np.linalg.norm(triangles - centers[j], axis=-1).max(1) - radii[j])
    balls = np.asarray(balls)
    protrusion = balls[:, 3] - trimesh.proximity.signed_distance(mesh, balls[:, :3])
    assert np.isfinite(balls).all() and (balls[:, 3] > 0).all()
    assert protrusion.max() <= -9e-7
    metrics = dict(count=len(balls), max_radius_mm=float(balls[:, 3].max() * 1000),
                   max_protrusion_bound_mm=float(protrusion.max() * 1000),
                   max_triangle_gap_mm=float(gap.max() * 1000))
    return [dict(center=s[:3].tolist(), radius=float(s[3])) for s in balls], metrics


def refit_upper_body(k):
    report = {}
    for name in ("torso", "l_upper_arm", "r_upper_arm"):
        if k['self_collision_buffer'][name] < .0045:
            raise ValueError('The runtime buffer must cover the 4.5 mm CAD fitting gap')
        mesh = trimesh.load(data_root() / f"igris_c_description/meshes/igris_c_v2/{name}.stl", force="mesh")
        mesh.apply_scale(.01)
        k["collision_spheres"][name], report[name] = inscribe_mesh(mesh, cover_mesh(mesh))
        print(json.dumps({name: report[name]}), flush=True)
    for side in ("l", "r"):
        arm = side + "_upper_arm"
        for link, other in (("torso", arm), (arm, "torso")):
            if other in k["self_collision_ignore"].get(link, []):
                k["self_collision_ignore"][link].remove(other)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=model_yaml(), help='existing model YAML to update')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    path = args.output
    doc = yaml.safe_load(path.read_text())
    k = doc["kinematics"]
    report = refit_upper_body(k)
    from build_curobo_model import _write
    _write(doc, path)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == "__main__":
    main()
