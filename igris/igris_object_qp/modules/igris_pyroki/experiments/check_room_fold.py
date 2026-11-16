"""Offline shoulder-back/elbow-fold route probe. Never issues commands."""
import argparse
import json
from pathlib import Path
import time
import numpy as np


def fold_path(reference, shoulder_deg, elbow_deg, order):
    start = np.array(reference, dtype=float, copy=True)
    if start.shape != (31,) or not np.isfinite(start).all():
        raise ValueError('Expected finite 31-joint reference')
    if not (0 <= shoulder_deg <= 60 and -120 <= elbow_deg <= 0):
        raise ValueError('Fold angles outside shoulder/elbow limits')
    goal = start.copy()
    goal[[15,22]] = np.radians(shoulder_deg)
    goal[[18,25]] = np.radians(elbow_deg)
    if order == 'together':
        knots = [start, goal]
    elif order in ('shoulder_first', 'elbow_first'):
        mid = start.copy()
        ids = [15,22] if order == 'shoulder_first' else [18,25]
        mid[ids] = goal[ids]
        knots = [start, mid, goal]
    else:
        raise ValueError('Unknown fold order')
    pieces = [start[None]]
    for a,b in zip(knots[:-1],knots[1:]):
        count = max(1, int(np.ceil(np.max(np.abs(b-a))/np.radians(.5))))
        pieces.append(a+np.linspace(0,1,count+1)[1:,None]*(b-a))
    return np.concatenate(pieces)


def summarize_clearances(samples):
    if not samples:
        raise ValueError('No path samples')
    valid = [bool(np.isfinite([s['self_m'],s['environment_m']]).all()
                  and min(s['self_m'],s['environment_m']) >= .005) for s in samples]
    return dict(endpoint_pass=valid[-1], sampled_path_pass=all(valid),
                first_blocked_sample=next((i for i,v in enumerate(valid) if not v),None),
                self_min_m=min(s['self_m'] for s in samples),
                environment_min_m=min(s['environment_m'] for s in samples))


def main():
    import jax
    import jax.numpy as jnp
    import jaxlie
    from scipy.spatial.transform import Rotation
    from igris_pyroki import BimanualIK
    from igris_pyroki.configuration import RobotConfiguration
    from igris_pyroki.geometry import Pose
    from igris_pyroki._rigid import compose_pose, inverse_pose
    from check_room_ik import box_gaps
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot',type=Path)
    parser.add_argument('--shoulder-deg',type=float,default=60)
    parser.add_argument('--elbow-deg',type=float,default=-60)
    parser.add_argument('--mesh-refinement',action='store_true',help='Use exported mesh certificates only for hip/hand proxy false positives')
    parser.add_argument('--order',choices=('all','shoulder_first','elbow_first','together'),default='all')
    args = parser.parse_args()
    started = time.monotonic()
    s = json.loads(args.snapshot.read_text())
    if s['joint_units'] != 'radians' or s['unsupported_colliders']:
        raise ValueError('Incomplete snapshot')
    if len(set(s['joint_names'])) != len(s['joint_names']):
        raise ValueError('Duplicate joint names')
    q = RobotConfiguration.from_dict(dict(zip(s['joint_names'],s['joint_positions'],strict=True))).q_sdk
    ik = BimanualIK()
    directory = Path(__file__).resolve().parents[1]/'artifacts/collision_refit_2026-09-10'
    ik.replace_collision_spheres(json.loads((directory/'baseline.json').read_text())['links'])
    ik.replace_collision_primitives(json.loads((directory/'minimal_primitives_v2.json').read_text())['links'])
    root_pose = Pose(**s['world_link_poses']['pelvis'])
    fk = ik.forward_upper_body(q)
    for name, actual in [('torso',fk.torso),('l_hand_root',fk.left),('r_hand_root',fk.right)]:
        measured = compose_pose(inverse_pose(root_pose),Pose(**s['world_link_poses'][name]))
        if (np.linalg.norm(actual.position-measured.position) > .002 or
            2*np.arccos(np.clip(abs(actual.wxyz@measured.wxyz),0,1)) > .01):
            raise ValueError('FK snapshot mismatch: '+name)
    root = np.eye(4)
    root[:3,:3] = Rotation.from_quat(root_pose.wxyz,scalar_first=True).as_matrix()
    root[:3,3] = root_pose.position
    geoms = s['robot_geometry']
    ids = jnp.array([ik.robot.links.names.index(x['link']) for x in geoms])
    local = jnp.array([x['local_matrix'] for x in geoms])
    sizes = np.array([x['size_m'] for x in geoms])
    env = np.array([x['matrix'] for x in s['obstacles']])
    env[:,:3,:3] /= np.linalg.norm(env[:,:3,:3],axis=1)[:,None,:]
    es = np.array([x['size_m'] for x in s['obstacles']])
    @jax.jit
    def geometry(cfg):
        return (root @ jaxlie.SE3(ik.robot.forward_kinematics(cfg)[ids]).as_matrix() @ local,
                ik.collision.compute_self_collision_distance(ik.robot,cfg))
    refinement=None
    if args.mesh_refinement:
        from room_mesh_certificate import HipHandCertificate
        refinement=HipHandCertificate(args.snapshot,ik)
    cache = {}
    def evaluate(config):
        key = config.tobytes()
        if key not in cache:
            mats,sd = geometry(ik.to_pyroki(config))
            proxy_min=float(sd.min());certificates=[]
            if refinement is not None:
                sd,certificates=refinement.refine(config,sd)
            distances = box_gaps(np.asarray(mats),sizes,env,es)
            i,j = np.unravel_index(np.argmin(distances),distances.shape)
            cache[key] = dict(self_m=float(sd.min()), environment_m=float(distances[i,j]),
                self_proxy_m=proxy_min,mesh_certificates=certificates,
                self_pair=list(ik.collision.pair_links[int(np.argmin(sd))]),
                robot=geoms[i]['path'], obstacle=s['obstacles'][j]['path'])
        return cache[key]
    report = dict(snapshot=str(args.snapshot.resolve()),source_sha256=s['source_sha256'],
        shoulder_deg=args.shoulder_deg,elbow_deg=args.elbow_deg,routes={},execution_allowed=False,
        hip_hand_mesh_refinement=args.mesh_refinement,
        limitation='Sampled kinematics only; mesh enclosing OBBs; no continuous collision or dynamics validation')
    orders=('shoulder_first','elbow_first','together') if args.order=='all' else (args.order,)
    for order in orders:
        path = fold_path(q,args.shoulder_deg,args.elbow_deg,order)
        low, high = ik.sdk_limits
        if np.any(path < low-1e-7) or np.any(path > high+1e-7):
            raise ValueError('Path outside joint limits')
        samples = []
        for i,config in enumerate(path):
            samples.append(evaluate(config))
            if i%60 == 0:
                print(order,i,'/',len(path),flush=True)
        report['routes'][order] = dict(**summarize_clearances(samples),samples=samples,q_sdk=path.tolist())
        print('ROUTE',order,summarize_clearances(samples),flush=True)
    report['elapsed_s'] = time.monotonic()-started
    report['status'] = 'SAMPLED_FOLD_PATH_FOUND_NOT_EXECUTED' if any(
        r['sampled_path_pass'] for r in report['routes'].values()) else 'NO_ACCEPTED_FOLD_PATH'
    suffix='_refined' if args.mesh_refinement else ''
    if args.order!='all':suffix+='_'+args.order
    out = args.snapshot.parent/f'fold_shoulder{args.shoulder_deg:g}_elbow{args.elbow_deg:g}{suffix}.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    print('REPORT',out,report['status'],flush=True)


if __name__ == '__main__':
    main()
