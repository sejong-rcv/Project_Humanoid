"""Reproduce conservative torso/upper-arm spheres without changing any other link.

Run with the cuRobo Python environment. Fits the same convex CAD envelope used by
MuJoCo, then covers every subdivided surface triangle with one convex sphere.
The 5 mm fit allowance is separate from the runtime self-collision buffer.
"""
import numpy as np
import trimesh
import yaml

from igris_ik.model import data_root, model_yaml


def cover_mesh(mesh):
    grid = np.array(np.meshgrid(*[np.arange(a + .005, b, .01) for a, b in mesh.bounds.T],
                               indexing="ij")).reshape(3, -1).T
    inside = trimesh.proximity.signed_distance(mesh.convex_hull, grid)
    centers, radii = grid[inside > 0], inside[inside > 0] + .005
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


def refit_upper_body(k):
    for name in ("torso", "l_upper_arm", "r_upper_arm"):
        mesh = trimesh.load(data_root() / f"igris_c_description/meshes/igris_c_v2/{name}.stl", force="mesh")
        mesh.apply_scale(.01)
        k["collision_spheres"][name] = cover_mesh(mesh)
    for side in ("l", "r"):
        arm = side + "_upper_arm"
        for link, other in (("torso", arm), (arm, "torso")):
            if other in k["self_collision_ignore"].get(link, []):
                k["self_collision_ignore"][link].remove(other)


def main():
    path = model_yaml()
    doc = yaml.safe_load(path.read_text())
    k = doc["kinematics"]
    refit_upper_body(k)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    print({name: len(k["collision_spheres"][name]) for name in ("torso", "l_upper_arm", "r_upper_arm")})


if __name__ == "__main__":
    main()
