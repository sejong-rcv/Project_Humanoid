"""Offline conservative convex-cell sphere fitting in URDF link coordinates.

Each occupied grid cell is intersected with the mesh's convex hull and enclosed
by a sphere. Thus the union covers the hull volume, not only sampled vertices.
Concavities are deliberately filled; this is not an exact mesh distance model.
"""
from copy import deepcopy
from itertools import product
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.spatial import ConvexHull, HalfspaceIntersection
import trimesh

from igris_pyroki.assets import description_root

REFIT_LINKS = ('torso', 'l_upper_arm', 'r_upper_arm')


def minimal_upper_body_primitives():
    """Exactly three review primitives. No inflation or complete-coverage claim."""
    result = {}
    for name in REFIT_LINKS:
        mesh = load_link_mesh(name)
        center = mesh.bounds.mean(axis=0).tolist()
        if name == 'torso':
            result[name] = dict(shape='box', center=center, size_m=mesh.extents.tolist())
        else:
            result[name] = dict(shape='capsule', center=center,
                radius_m=float(min(mesh.extents[:2])/2), length_m=float(mesh.extents[2]))
    return result


def primitive_mesh(spec):
    """Render one analytic shape; capsule length includes both hemispheres."""
    center = np.asarray(spec['center'], dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError('center must be a finite xyz vector')
    if spec['shape'] == 'box':
        size = np.asarray(spec['size_m'], dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError('box size must be positive xyz')
        mesh = trimesh.creation.box(extents=size)
    elif spec['shape'] == 'capsule':
        radius, length = float(spec['radius_m']), float(spec['length_m'])
        if not np.isfinite([radius, length]).all() or radius <= 0 or length < 2*radius:
            raise ValueError('capsule requires radius > 0 and total length >= 2 * radius')
        mesh = trimesh.creation.capsule(radius=radius, height=length-2*radius)
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
    else:
        raise ValueError('only box and capsule are supported')
    mesh.apply_translation(center)
    return mesh


def load_link_mesh(link_name):
    """Visual mesh including URDF scale and visual origin, never FK/world pose."""
    with description_root() as root:
        robot = ET.parse(root/'urdf/igris_c_rcv_hand_pelvis.urdf').getroot()
        link = robot.find(f"link[@name='{link_name}']")
        if link is None:
            raise ValueError(f'unknown mesh link: {link_name}')
        parts = []
        for visual in link.findall('visual'):
            geometry = visual.find('geometry/mesh')
            if geometry is None:
                continue
            filename = geometry.attrib['filename'].removeprefix('package://igris_c_description/')
            mesh = trimesh.load_mesh(root/filename, process=True)
            mesh.apply_scale(np.fromstring(geometry.get('scale', '1 1 1'), sep=' '))
            origin = visual.find('origin')
            if origin is not None:
                transform = trimesh.transformations.euler_matrix(*np.fromstring(origin.get('rpy', '0 0 0'), sep=' '))
                transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                mesh.apply_transform(transform)
            parts.append(mesh)
        if not parts:
            raise ValueError(f'no visual mesh: {link_name}')
        return trimesh.util.concatenate(parts)


def sphere_clearances(points, spheres):
    """Positive means outside the union. Empty geometry covers nothing."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if not len(spheres['radii']):
        return np.full(len(points), np.inf)
    centers = np.asarray(spheres['centers'])
    radii = np.asarray(spheres['radii'])
    return np.concatenate([np.min(np.linalg.norm(chunk[:, None]-centers, axis=-1)-radii, axis=1)
                           for chunk in np.array_split(points, max(1, len(points)//4096+1))])


def _enclosing_sphere(vertices):
    origin = (vertices.min(0)+vertices.max(0))/2
    scale = max(float(np.ptp(vertices, axis=0).max()), 1e-9)
    points = (vertices-origin)/scale
    radius = np.linalg.norm(points, axis=1).max()
    def constraint(x):
        return x[3]**2-np.sum((points-x[:3])**2, axis=1)
    def jacobian(x):
        return np.column_stack((2*(points-x[:3]), np.full(len(points), 2*x[3])))
    result = minimize(lambda x: x[3]**2, [0, 0, 0, radius],
        jac=lambda x: np.array([0., 0., 0., 2*x[3]]), method='SLSQP',
        bounds=[(None, None)]*3+[(0, None)],
        constraints={'type': 'ineq', 'fun': constraint, 'jac': jacobian},
        options={'ftol': 1e-11, 'maxiter': 100})
    center = origin+scale*result.x[:3] if result.success else origin
    # Recompute rather than trusting optimizer tolerance; convexity covers the cell.
    return center, float(np.linalg.norm(vertices-center, axis=1).max()+1e-6)


def fit_mesh_spheres(mesh, grid):
    """Bounded grid decomposition, at most prod(grid) spheres; no runtime meshing."""
    if len(grid) != 3 or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n <= 0 for n in grid):
        raise ValueError('grid must contain three positive integers')
    vertices = np.asarray(mesh.vertices)
    hull = ConvexHull(vertices)
    planes = np.unique(np.round(hull.equations, 12), axis=0)
    bounds = np.array([vertices.min(0), vertices.max(0)])
    spacing = (bounds[1]-bounds[0])/grid
    centers, radii = [], []
    for index in product(*(range(n) for n in grid)):
        low = bounds[0]+np.asarray(index)*spacing
        high = low+spacing
        halfspaces = np.vstack((planes, np.column_stack((np.eye(3), -high)),
                                np.column_stack((-np.eye(3), low))))
        # Chebyshev center proves the intersection has positive volume.
        inside = linprog([0, 0, 0, -1],
            A_ub=np.column_stack((halfspaces[:, :3], np.linalg.norm(halfspaces[:, :3], axis=1))),
            b_ub=-halfspaces[:, 3], bounds=[(None, None)]*3+[(0, None)], method='highs')
        if inside.status == 2:
            continue  # Empty grid cell.
        if not inside.success:
            raise ValueError(f'convex cell feasibility failed: {inside.message}')
        if inside.x[3] <= 1e-10:
            continue  # Boundary only, covered by neighboring positive-volume cells.
        cell = HalfspaceIntersection(halfspaces, inside.x[:3]).intersections
        center, radius = _enclosing_sphere(cell)
        centers.append(center.tolist())
        radii.append(radius)
    return {'centers': centers, 'radii': radii}


def refit_upper_body(base, *, torso_grid=(2, 2, 3), arm_grid=(1, 1, 4)):
    result = deepcopy(base)
    for name in REFIT_LINKS:
        result[name] = fit_mesh_spheres(load_link_mesh(name), torso_grid if name == 'torso' else arm_grid)
    return result


def mesh_surface_points(mesh, edge_m=.005):
    """Deterministic inspection samples; not a proof of continuous coverage."""
    rng = np.random.default_rng(0)
    count = min(20000, max(1, int(mesh.area/edge_m**2)))
    faces = rng.choice(len(mesh.faces), count, p=mesh.area_faces/mesh.area)
    uv = rng.random((count, 2))
    s = np.sqrt(uv[:, 0])
    barycentric = np.column_stack((1-s, s*(1-uv[:, 1]), s*uv[:, 1]))
    points = np.sum(mesh.triangles[faces]*barycentric[:, :, None], axis=1)
    return np.vstack((mesh.vertices, points))
