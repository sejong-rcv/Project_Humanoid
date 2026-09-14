"""Isaac-only readback for offline PyRoki checks. No joint commands or DDS."""
import hashlib
import json
from importlib.metadata import version
from pathlib import Path


def cylinder_box_size(radius, height, axis):
    size = [2*radius]*3
    size['XYZ'.index(axis)] = height
    return size


def capture_room_state(stage, sim, out):
    import numpy as np
    from isaacsim.core.prims import Articulation
    from isaacsim.core.experimental.prims import RigidPrim
    from pxr import Usd, UsdGeom, UsdPhysics

    roots = [str(p.GetPath()) for p in stage.Traverse()
             if str(p.GetPath()).startswith('/World/IGRIS_C/')
             and p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise ValueError(f"Expected one robot articulation, got {roots}")
    articulation = Articulation(roots[0], name="room_readback", reset_xform_properties=False)
    articulation.initialize()
    q = np.asarray(articulation.get_joint_positions())[0]
    names = list(articulation.dof_names)
    if len(set(names)) != len(names) or not np.isfinite(q).all():
        raise ValueError("Invalid articulation joint readback")
    link_names = ["pelvis", "torso", "l_hand_root", "r_hand_root"]
    paths = ['/World/IGRIS_C/Model/' + n for n in link_names]
    links = RigidPrim(paths)
    positions, quaternions = links.get_world_poses()
    link_poses = {n: dict(position=p.tolist(), wxyz=q.tolist()) for n, p, q in
                  zip(link_names, positions.numpy(), quaternions.numpy())}
    cache = UsdGeom.XformCache()
    obstacles, unsupported = [], []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith(('/World/Boxes/', '/World/Pallet/', '/World/Rolltainer/')):
            continue
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        if prim.IsA(UsdGeom.Cube):
            local_size = [UsdGeom.Cube(prim).GetSizeAttr().Get()]*3
        elif prim.IsA(UsdGeom.Cylinder):
            shape = UsdGeom.Cylinder(prim)
            local_size = cylinder_box_size(shape.GetRadiusAttr().Get(), shape.GetHeightAttr().Get(), str(shape.GetAxisAttr().Get()))
        else:
            unsupported.append(dict(path=path, type=prim.GetTypeName()))
            continue
        # Gf uses row-vector matrices. Store conventional column-vector SE(3).
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim)).T
        scale = np.linalg.norm(matrix[:3, :3], axis=0)
        rotation = matrix[:3, :3] / scale
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
            raise ValueError(f"Sheared collider {path}")
        obstacles.append(dict(path=path, matrix=matrix.tolist(),
                              source_type=prim.GetTypeName(),
                              size_m=(scale * local_size).tolist()))
    # Per-mesh local bounding boxes, attached to the closest moving body.
    # This also freezes the USD hand geometry without assuming PyRoki finger q.
    parents, moving = {}, {'/World/IGRIS_C/Model/pelvis'}
    for p in stage.Traverse():
        if not str(p.GetPath()).startswith('/World/IGRIS_C/') or not p.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(p)
        a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if a and b:
            parents[str(b[0])] = str(a[0])
            if p.IsA(UsdPhysics.RevoluteJoint):
                moving.add(str(b[0]))
    robot_geometry = []
    for p in stage.Traverse():
        if not str(p.GetPath()).startswith('/World/IGRIS_C/') or not p.IsA(UsdGeom.Mesh):
            continue
        points = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=float)
        if points.size == 0:
            continue
        body = p
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body:
            raise ValueError(f'Mesh has no body: {p.GetPath()}')
        body_path = str(body.GetPath())
        while body_path not in moving:
            body_path = parents[body_path]
        relative = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body_path))).T) @ np.asarray(cache.GetLocalToWorldTransform(p)).T
        low, high = points.min(0), points.max(0)
        relative[:3,3] += relative[:3,:3] @ ((low+high)/2)
        scale = np.linalg.norm(relative[:3,:3], axis=0)
        size = (high-low)*scale
        if np.min(size) <= 0:
            continue
        relative[:3,:3] /= scale
        robot_geometry.append(dict(path=str(p.GetPath()), link=body_path.split('/')[-1],
                                   local_matrix=relative.tolist(), size_m=size.tolist()))
    box_poses = {}
    for p in stage.GetPrimAtPath('/World/Boxes').GetChildren():
        box_poses[p.GetName()] = np.asarray(cache.GetLocalToWorldTransform(p)).T.tolist()
    source = Path(stage.GetRootLayer().realPath)
    result = dict(runtime=version('isaacsim'), source=str(source),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  simulation_time_s=float(sim.current_time), joint_units="radians",
                  joint_names=names, joint_positions=q.tolist(),
                  world_link_poses=link_poses, world_box_matrices=box_poses,
                  obstacles=obstacles, unsupported_colliders=unsupported,
                  robot_geometry=robot_geometry,
                  scope="measured simulation snapshot, no hardware or trajectory execution")
    (out/'ik_snapshot.json').write_text(json.dumps(result, indent=2)+'\n')
    print('IK_SNAPSHOT', out/'ik_snapshot.json', 'dofs=', len(names),
          'boxes=', len(obstacles), 'unsupported=', len(unsupported), flush=True)
