"""Offline room snapshot -> FK parity -> bounded pregrasp candidate screen.

Endpoint IK uses the edited self-collision model. Environment geometry is a
conservative rejection screen, NOT an environment-aware trajectory optimizer.
No simulation or hardware commands are emitted.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np


def folded_pregrasp_seeds(reference):
    result = []
    for waist in (0.,-30.,-60.):
        for shoulder in (40.,60.):
            seed = np.array(reference,copy=True)
            seed[0] = np.radians(waist)
            seed[[15,22]] = np.radians(shoulder)
            seed[[18,25]] = np.radians(-60.)
            result.append(seed)
    return result


def pregrasp_matrices(box, size, axis, gap):
    lateral = box[:3, axis].copy()
    lateral[2] = 0
    lateral /= np.linalg.norm(lateral)
    if lateral[1] < 0:
        lateral *= -1
    poses = []
    for side in (1, -1):
        x = -side*lateral
        y = np.array([0., 0., -side])
        z = np.cross(x, y)
        pose = np.eye(4)
        pose[:3,:3] = np.column_stack((x, y, z))
        palm = box[:3,3] + side*lateral*(size[axis]/2+gap)
        pose[:3,3] = palm - .125*z
        poses.append(pose)
    return poses


def box_gaps(a, sizes_a, b, sizes_b):
    """All-pairs OBB SAT gap: negative overlap, positive separation lower bound."""
    ra, rb = a[:,:3,:3], b[:,:3,:3]
    shape = (len(a), len(b), 3, 3)
    aa = np.broadcast_to(ra.transpose(0,2,1)[:,None], shape)
    bb = np.broadcast_to(rb.transpose(0,2,1)[None], shape)
    cross = np.cross(aa[:,:,:,None,:], bb[:,:,None,:,:]).reshape(len(a),len(b),9,3)
    axes = np.concatenate((aa, bb, cross), axis=2)
    norms = np.linalg.norm(axes, axis=-1)
    axes /= np.where(norms > 1e-9, norms, 1)[...,None]
    ar = (np.abs(np.einsum('nmki,nij->nmkj', axes, ra))*sizes_a[:,None,None,:]/2).sum(-1)
    br = (np.abs(np.einsum('nmki,mij->nmkj', axes, rb))*sizes_b[None,:,None,:]/2).sum(-1)
    center = b[None,:,:3,3]-a[:,None,:3,3]
    gap = np.abs(np.einsum('nmki,nmi->nmk', axes, center))-ar-br
    return np.max(np.where(norms>1e-9, gap, -np.inf), axis=-1)


def main():
    from scipy.spatial.transform import Rotation
    from igris_pyroki.solver import BimanualIK
    from igris_pyroki.configuration import RobotConfiguration
    from igris_pyroki.geometry import Pose
    from igris_pyroki.constants import FIXED_SDK_INDICES
    from igris_pyroki._rigid import compose_pose, inverse_pose

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--box', default='Pallet_Cap')
    parser.add_argument('--environment-ik', action='store_true', help='Optimize environment costs and waist yaw; still no commands')
    parser.add_argument('--gap-m',type=float,default=.05, help='Palm-to-box pregrasp gap, not clamping distance')
    parser.add_argument('--staged',action='store_true',help='First try a lifted-hand intermediate posture with full path checks')
    parser.add_argument('--folded-seeds',action='store_true',help='Seed endpoint IK from shoulder-back/elbow-folded postures; not an accepted path')
    args = parser.parse_args()
    if not np.isfinite(args.gap_m) or not .02<=args.gap_m<=.20:
        raise ValueError('pregrasp gap must be 0.02..0.20 m')
    if args.staged and not args.environment_ik:
        raise ValueError('staged check requires environment IK')
    if args.folded_seeds and not args.environment_ik:
        raise ValueError('folded seeds require environment IK')
    started = time.monotonic()
    s = json.loads(args.snapshot.read_text())
    if s['joint_units'] != 'radians' or s['unsupported_colliders']:
        raise ValueError('Incomplete snapshot units/collision coverage')
    if len(s['joint_names']) != len(set(s['joint_names'])):
        raise ValueError('Duplicate joints')
    q = RobotConfiguration.from_dict(dict(zip(s['joint_names'],s['joint_positions'], strict=True)))
    ik = BimanualIK()
    directory = Path(__file__).resolve().parents[1]/'artifacts/collision_refit_2026-09-10'
    ik.replace_collision_spheres(json.loads((directory/'baseline.json').read_text())['links'])
    ik.replace_collision_primitives(json.loads((directory/'minimal_primitives_v2.json').read_text())['links'])
    root = Pose(**s['world_link_poses']['pelvis'])
    def matrix_pose(matrix):
        return Pose(matrix[:3,3], Rotation.from_matrix(matrix[:3,:3]).as_quat(scalar_first=True))
    def pose_matrix(pose):
        m = np.eye(4)
        m[:3,:3] = Rotation.from_quat(pose.wxyz, scalar_first=True).as_matrix()
        m[:3,3] = pose.position
        return m
    fk = ik.forward_upper_body(q)
    parity = {}
    for name, expected in [('torso',fk.torso), ('l_hand_root',fk.left), ('r_hand_root',fk.right)]:
        measured = compose_pose(inverse_pose(root), Pose(**s['world_link_poses'][name]))
        parity[name] = dict(position_error_m=float(np.linalg.norm(measured.position-expected.position)),
                            orientation_error_rad=float(2*np.arccos(np.clip(abs(measured.wxyz@expected.wxyz),0,1))))
    report = dict(snapshot=str(args.snapshot.resolve()), source_sha256=s['source_sha256'],
                  fk_parity=parity, target_box=args.box, candidates=[], execution_allowed=False,
                  method='endpoint IK and sampled straight-joint path rejection; conservative mesh OBB vs environment OBB',
                  limitation='No environment cost, detour search, force grasp, simulation tracking, or hardware execution')
    if args.box not in s['world_box_matrices']:
        raise ValueError('Unknown box name')
    suffix = ('_environment' if args.environment_ik else '')+('_staged' if args.staged else '')
    if args.folded_seeds: suffix += '_folded'
    if args.gap_m != .05: suffix += '_gap'+str(round(args.gap_m*1000))
    output = args.snapshot.parent/('pregrasp_'+args.box+suffix+'.json')
    report['pregrasp_gap_m']=args.gap_m
    def save():
        report['elapsed_s'] = time.monotonic()-started
        output.write_text(json.dumps(report,indent=2)+'\n')
    if any(x['position_error_m']>.002 or x['orientation_error_rad']>.01 for x in parity.values()):
        report['status']='FK_MISMATCH'; save(); raise SystemExit(2)
    print('FK_PARITY_PASS',parity,flush=True)
    obstacles = s['obstacles']
    env = np.array([x['matrix'] for x in obstacles])
    # Exported obstacle matrices carry scale; size_m already includes that scale.
    env[:,:3,:3] /= np.linalg.norm(env[:,:3,:3],axis=1)[:,None,:]
    es = np.array([x['size_m'] for x in obstacles])
    geoms = s['robot_geometry']
    ids = [ik.robot.links.names.index(x['link']) for x in geoms]
    local = np.array([x['local_matrix'] for x in geoms])
    rs = np.array([x['size_m'] for x in geoms])
    rootm = pose_matrix(root)
    def clearance(config):
        f = np.asarray(ik.robot.forward_kinematics(ik.to_pyroki(config)))[ids]
        matrices = np.repeat(np.eye(4)[None],len(f),axis=0)
        matrices[:,:3,:3] = Rotation.from_quat(f[:,:4],scalar_first=True).as_matrix()
        matrices[:,:3,3] = f[:,4:]
        d = box_gaps(rootm @ matrices @ local, rs, env, es)
        i,j = np.unravel_index(np.argmin(d),d.shape)
        return dict(gap_m=float(d[i,j]), robot=geoms[i]['path'], obstacle=obstacles[j]['path'])
    report['initial_environment'] = clearance(q)
    initial_self = np.asarray(ik.collision.compute_self_collision_distance(ik.robot,ik.to_pyroki(q)))
    worst_self = int(np.argmin(initial_self))
    report['initial_self_collision'] = dict(gap_m=float(initial_self[worst_self]),
                                           links=list(ik.collision.pair_links[worst_self]))
    report['initial_path_gate_pass'] = bool(initial_self.min()>=.005 and report['initial_environment']['gap_m']>=.005)
    report['environment_shapes'] = len(obstacles)
    report['robot_mesh_boxes'] = len(geoms)
    print('INITIAL_ENVIRONMENT',report['initial_environment'],flush=True)
    print('INITIAL_SELF',report['initial_self_collision'],flush=True)
    def check_path(start,end):
        self_path = ik.check_self_collision_path(start,end)
        count = max(2,int(np.ceil(np.max(np.abs(end-start))/np.radians(.5)))+1)
        worst = dict(gap_m=float('inf'))
        for alpha in np.linspace(0,1,count):
            checked = clearance(start+alpha*(end-start))
            if checked['gap_m']<worst['gap_m']: worst=dict(checked,fraction=float(alpha))
            if checked['gap_m']<.005: break
        return dict(self_collision_free=self_path.collision_free,
                    self_min_m=self_path.min_collision_distance_m, environment=worst,
                    pass_path=bool(self_path.collision_free and worst['gap_m']>=.005))
    box = np.array(s['world_box_matrices'][args.box])
    # Infer the chosen carton's dimensions from its actual exported collision Cube.
    box_shapes = [x for x in obstacles if x['path'].startswith('/World/Boxes/'+args.box+'/')]
    if len(box_shapes)!=1 or box_shapes[0]['source_type']!='Cube':
        raise ValueError('Expected one carton collision box')
    size = box_shapes[0]['size_m']
    if args.environment_ik:
        from room_environment_ik import RoomEnvironmentIK
        optimizer = RoomEnvironmentIK(ik,q.q_sdk,rootm,local,ids,rs,env,es)
        report['method']='waist yaw + arms IK with three refreshed near-pair environment cost rounds; full OBB endpoint/path screen'
        report['limitation']='Static snapshot; no balance, contact force, exact mesh distance, or simulation/hardware execution'
    intermediate = None
    if args.staged:
        hands = ik.forward(q)
        ready_targets = [p.translated([.08,0,.15]) for p in (hands.left,hands.right)]
        ready = optimizer.solve(q.q_sdk,ready_targets)
        ready_info = dict(ik_success=ready.success,reasons=list(ready.reasons),
                          diagnostics=asdict(ready.diagnostics),q_sdk=ready.q_sdk.tolist(),
                          endpoint_environment=clearance(ready.configuration))
        if ready.success and ready_info['endpoint_environment']['gap_m']>=.005:
            ready_info['path']=check_path(q.q_sdk,ready.q_sdk)
            if ready_info['path']['pass_path']: intermediate=ready.q_sdk
        report['intermediate']=ready_info
        print('INTERMEDIATE',ready_info,flush=True); save()
    for axis in (0,1):
        targets = [compose_pose(inverse_pose(root),matrix_pose(m)) for m in pregrasp_matrices(box,size,axis,args.gap_m)]
        seed_angles = [(-30.,-60.),(-60.,-60.),(-45.,-90.)] if args.environment_ik else [(0.,e) for e in (0.,-60.,-90.)]
        seeds = []
        for waist,elbow in seed_angles:
            seed = q.q_sdk.copy(); seed[[18,25]] = np.radians(elbow)
            if args.environment_ik: seed[0] = np.radians(waist)
            seeds.append(seed)
        if args.folded_seeds: seeds = folded_pregrasp_seeds(q.q_sdk)
        for seed in seeds:
            waist, elbow = np.degrees(seed[[0,18]])
            if args.environment_ik:
                result = optimizer.solve(seed,targets)
            else:
                ik.reset(seed)
                result = ik.solve(RobotConfiguration(seed),*targets)
            entry = dict(axis=axis, elbow_seed_deg=elbow, ik_success=result.success,
                         reasons=list(result.reasons), diagnostics=asdict(result.diagnostics),
                         q_sdk=result.q_sdk.tolist(), endpoint_environment=clearance(result.configuration))
            entry['waist_seed_deg']=waist
            entry['shoulder_seed_deg']=float(np.degrees(seed[15]))
            if args.environment_ik: entry['optimizer_rounds']=optimizer.last_rounds
            fixed = FIXED_SDK_INDICES[FIXED_SDK_INDICES!=0] if args.environment_ik else FIXED_SDK_INDICES
            assert np.array_equal(result.q_sdk[fixed], q.q_sdk[fixed])
            if result.success and entry['endpoint_environment']['gap_m']>=.005:
                entry['direct_path']=check_path(q.q_sdk,result.q_sdk)
                entry['path_candidate_pass']=entry['direct_path']['pass_path']
                if intermediate is not None and not entry['path_candidate_pass']:
                    entry['via_intermediate_path']=check_path(intermediate,result.q_sdk)
                    entry['path_candidate_pass']=entry['via_intermediate_path']['pass_path']
            report['candidates'].append(entry)
            print('CANDIDATE',axis,elbow,'IK=',result.success,'env=',entry['endpoint_environment'],flush=True)
            save()
    report['status'] = 'CANDIDATE_FOUND_NOT_EXECUTED' if any(x.get('path_candidate_pass') for x in report['candidates']) else 'NO_ACCEPTED_CANDIDATE'
    save()
    print('RESULT',report['status'],output,flush=True)


if __name__ == '__main__':
    main()
