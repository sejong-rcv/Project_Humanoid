"""Merge whole existing spheres under a CAD protrusion bound; no robot I/O.

Existing over-limit spheres are retained/reported, not silently shrunk. New
spheres must enclose their children and protrude at most 10 mm. Greedy rounds
use old centers and minimum-enclosing pair centers; global optimality is not
claimed. Input and production models stay unchanged.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
import yaml

from refit_lower_arm_collision import cad_meshes

def clearance(mesh, points):
    if mesh.is_volume:
        return trimesh.proximity.signed_distance(mesh, points)
    # An open surface has no certified interior; use the unsigned surface distance.
    return -trimesh.proximity.closest_point(mesh, points)[1]


def radius_cap(mesh, centers, limit):
    # Guard the axis bounds too: mesh distance queries have finite precision.
    axis = np.minimum(centers - mesh.bounds[0], mesh.bounds[1] - centers).min(1)
    return np.minimum(clearance(mesh, centers), axis) + limit - 1e-5


def contains(outer, inner):
    return np.linalg.norm(outer[:, None, :3] - inner[None, :, :3], axis=-1) + inner[None, :, 3] <= outer[:, None, 3] + 1e-9


def absorb(balls, candidates):
    masks = contains(candidates, balls)
    order = np.lexsort((-candidates[:, 3], -masks.sum(1)))
    alive = np.ones(len(balls), bool)
    merged = []
    for i in order:
        hits = masks[i] & alive
        if hits.sum() >= 2:
            merged.append(candidates[i])
            alive[hits] = False
    return np.vstack([balls[alive], np.asarray(merged).reshape(-1, 4)])


def merge_link(mesh, original, limit):
    # ponytail: greedy center/pair search; use a global cover optimizer if fewer balls are required.
    balls = original.copy()
    # Remove redundant nested balls even when the retained original exceeds the
    # new-merge limit; this changes no geometry.
    keep = []
    for i in np.argsort(-balls[:, 3], kind='stable'):
        if not keep or not contains(balls[keep], balls[i:i+1]).any():
            keep.append(i)
    balls = balls[keep]
    while True:
        count = len(balls)
        cap = radius_cap(mesh, balls[:, :3], limit)
        eligible = cap >= balls[:, 3]
        balls = absorb(balls, np.c_[balls[eligible, :3], cap[eligible]])
        i, j = np.triu_indices(len(balls), 1)
        delta = balls[j, :3] - balls[i, :3]
        distance = np.linalg.norm(delta, axis=1)
        radius = np.maximum((distance + balls[i, 3] + balls[j, 3]) / 2,
                            np.maximum(balls[i, 3], balls[j, 3]))
        fraction = np.clip((radius - balls[i, 3]) / np.maximum(distance, 1e-15), 0., 1.)
        center = balls[i, :3] + delta * fraction[:, None]
        axis = np.minimum(center - mesh.bounds[0], mesh.bounds[1] - center).min(1) + limit - 1e-5
        keep = radius <= axis
        center, radius = center[keep], radius[keep]
        # Bound temporary containment matrices and mesh-query memory.
        candidates = []
        for start in range(0, len(center), 256):
            c = center[start:start+256]
            cap = radius_cap(mesh, c, limit)
            valid = radius[start:start+256] <= cap
            candidates.extend(np.c_[c[valid], cap[valid]])
        balls = absorb(balls, np.asarray(candidates).reshape(-1, 4))
        if len(balls) == count:
            break
    assert contains(balls, original).any(0).all(), 'A baseline sphere lost coverage'
    unchanged = (np.abs(balls[:, None] - original[None]).max(2) < 1e-12).any(1)
    bound = balls[:, 3] - clearance(mesh, balls[:, :3])
    assert np.all(bound[~unchanged] <= limit + 1e-9)
    metrics = dict(before_count=len(original), after_count=len(balls),
                   new_count=int((~unchanged).sum()),
                   new_max_protrusion_bound_mm=float(bound[~unchanged].max()*1000) if (~unchanged).any() else None,
                   retained_over_limit_count=int(((bound > limit + 1e-9) & unchanged).sum()),
                   baseline_spheres_enclosed=True)
    return balls, metrics


def self_check():
    mesh = trimesh.creation.box(extents=[.1, .1, .1])
    original = np.array([[-.015, 0, 0, .02], [.015, 0, 0, .02], [.2, 0, 0, .01]])
    merged, metrics = merge_link(mesh, original, .01)
    assert len(merged) == 2 and metrics['retained_over_limit_count'] == 1
    assert contains(merged, original).any(0).all()
    new = merged[np.linalg.norm(merged[:, :3], axis=1) < .1]
    # Independent analytic bound for this box, not the mesh-distance certificate.
    assert (np.abs(new[:, :3]) + new[:, 3:4] <= .06).all()
    print('Whole-ball coverage, 10 mm bound, and retained old exception: PASS')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Use a separate output model')
    doc = yaml.safe_load(args.input.read_text())
    spheres = doc['kinematics']['collision_spheres']
    report = {}
    for name, mesh in cad_meshes(spheres).items():
        original = np.array([s['center'] + [s['radius']] for s in spheres[name]])
        fitted, report[name] = merge_link(mesh, original, .01)
        spheres[name] = [dict(center=s[:3].tolist(), radius=float(s[3])) for s in fitted]
        print(json.dumps({name: report[name]}), flush=True)
    args.output.write_text(yaml.safe_dump(doc, sort_keys=False))
    args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
