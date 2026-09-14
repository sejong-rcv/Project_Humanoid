"""Offline mesh-sample cross-check; not a continuous triangle collision oracle."""
import json
from pathlib import Path

import numpy as np
import trimesh

from igris_pyroki.collision_mesh_fit import REFIT_LINKS, load_link_mesh, mesh_surface_points
from igris_pyroki.collision_editor import CollisionEnvelope
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.solver import BimanualIK


def main():
    folder = Path('artifacts/collision_refit_2026-09-10')
    source = json.loads((folder/'report.json').read_text())
    meshes = {n: load_link_mesh(n) for n in REFIT_LINKS}
    ik = BimanualIK()
    results = {}
    for pose_name in ('facing', 'old_approach_start', 'old_approach_final'):
        q = RobotConfiguration(source['poses'][pose_name])
        fk = np.asarray(ik.robot.forward_kinematics(ik.to_pyroki(q)))
        world = {}
        for name, mesh in meshes.items():
            pose = fk[ik.robot.links.names.index(name)]
            transform = trimesh.transformations.quaternion_matrix(pose[:4])
            transform[:3, 3] = pose[4:]
            world[name] = mesh.copy().apply_transform(transform)
        result = {'mesh_samples': {}}
        for name in ('l_upper_arm', 'r_upper_arm'):
            points = mesh_surface_points(world[name], edge_m=.005)
            signed = trimesh.proximity.signed_distance(world['torso'], points)
            result['mesh_samples'][name] = dict(samples=len(points),
                inside_torso=int((signed > 1e-5).sum()), max_sample_penetration_m=float(max(0, signed.max())))
        result['sphere_models'] = {}
        for label in ('baseline', 'compact', 'balanced'):
            ik.replace_collision_spheres(CollisionEnvelope.load_json(folder/f'{label}.json').to_pyroki())
            distances = np.asarray(ik.collision.compute_self_collision_distance(ik.robot, ik.to_pyroki(q)))
            index = int(np.argmin(distances))
            links = np.asarray(ik.collision._geom_to_link_idx)
            pair = [ik.collision.link_names[int(links[k])] for k in (ik.collision.active_idx_i[index], ik.collision.active_idx_j[index])]
            result['sphere_models'][label] = dict(pair=pair, clearance_m=float(distances[index]))
        results[pose_name] = result
        print(pose_name, result, flush=True)
    (folder/'mesh_contacts.json').write_text(json.dumps(dict(hardware_commands=False,
        limitation='sampled upper-arm surfaces against watertight torso mesh; no guarantee for unsampled triangle intersections',
        poses=results), indent=2)+'\n')


if __name__ == '__main__':
    main()
