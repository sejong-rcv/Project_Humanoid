"""Nominal carried-box versus torso check; no force or environment model."""
import numpy as np
from igris_pyroki._rigid import compose_pose, rotate_vector
from igris_pyroki.geometry import Pose


def box_clearance(a: Pose, size_a, b: Pose, size_b) -> float:
    """OBB separating-axis gap in metres, conservative when separated.

    Positive is separated, negative is overlap, zero is touching. The positive
    projection gap is a lower bound on Euclidean distance, not an exact SDF.
    """
    sizes = np.asarray([size_a, size_b], dtype=float)
    if sizes.shape != (2, 3) or not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("box dimensions must be positive finite xyz")
    axes_a = np.stack([rotate_vector(a.wxyz, e) for e in np.eye(3)])
    axes_b = np.stack([rotate_vector(b.wxyz, e) for e in np.eye(3)])
    axes = np.concatenate([axes_a, axes_b, np.cross(axes_a[:, None], axes_b).reshape(-1, 3)])
    norms = np.linalg.norm(axes, axis=1)
    axes = axes[norms > 1e-10] / norms[norms > 1e-10, None]
    radii_a = np.abs(axes @ axes_a.T) @ (sizes[0]/2)
    radii_b = np.abs(axes @ axes_b.T) @ (sizes[1]/2)
    return float(np.max(np.abs(axes @ (b.position-a.position)) - radii_a - radii_b))


class TorsoPayloadGuard:
    """Callable for BoxSkillSession; checks only the edited torso box."""
    def __init__(self, ik, torso_spec, box_size):
        self.ik = ik
        self.local = Pose(torso_spec["center"], [1, 0, 0, 0])
        self.torso_size = np.array(torso_spec["size_m"], dtype=float, copy=True)
        self.box_size = np.array(box_size, dtype=float, copy=True)
        box_clearance(self.local, self.torso_size, self.local, self.box_size)

    def __call__(self, configuration, object_pose):
        torso = self.ik.forward_upper_body(configuration).torso
        return box_clearance(compose_pose(torso, self.local), self.torso_size,
                             object_pose, self.box_size)


def sphere_box_clearances(box_pose, box_size, centers, radii):
    axes = np.stack([rotate_vector(box_pose.wxyz, axis) for axis in np.eye(3)])
    local = (np.asarray(centers)-box_pose.position) @ axes.T
    d = np.abs(local)-np.asarray(box_size)/2
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(np.max(d, axis=-1), 0) - radii


class BodyPayloadGuard:
    """Existing body proxies plus visual head AABB; contact hands excluded.

    Capsules are conservatively covered by three spheres, not refit or written
    back to the user's self-collision model. This is not a full mesh check.
    """
    def __init__(self, ik, primitives, box_size, *, head_spec=None):
        self.ik, self.box_size = ik, np.asarray(box_size)
        self.boxes, self.spheres = [], []
        if head_spec is None:
            from igris_pyroki.collision_mesh_fit import load_link_mesh
            mesh = load_link_mesh("head")
            head_spec = dict(center=mesh.bounds.mean(axis=0), size_m=mesh.extents)
        entries = dict(primitives, head=head_spec)
        for name, entry in entries.items():
            index = ik.robot.links.names.index(name)
            for spec in (entry if isinstance(entry, list) else [entry]):
                if spec.get("shape", "box") == "capsule":
                    r, length = spec["radius_m"], spec["length_m"]
                    half = (length-2*r)/2
                    cover_radius = np.hypot(r, half/2)
                    for z in (-half, 0., half):
                        self.spheres.append((index, np.asarray(spec["center"])+[0,0,z], cover_radius))
                else:
                    self.boxes.append((index, Pose(spec["center"], [1,0,0,0]), spec["size_m"]))
        for name, spec in ik.collision_spheres.items():
            if name in entries or name in ("l_hand_root", "r_hand_root"):
                continue
            for center, radius in zip(spec["centers"], spec["radii"]):
                self.spheres.append((ik.robot.links.names.index(name), np.asarray(center), radius))
        self.checked_links = sorted({ik.robot.links.names[i] for i,_,_ in self.boxes+self.spheres})

    def __call__(self, configuration, object_pose):
        fk = np.asarray(self.ik.robot.forward_kinematics(self.ik.to_pyroki(configuration)))
        gaps = [box_clearance(compose_pose(Pose(fk[i,4:], fk[i,:4]), local), size,
                              object_pose, self.box_size) for i,local,size in self.boxes]
        if self.spheres:
            centers = [fk[i,4:]+rotate_vector(fk[i,:4], center) for i,center,r in self.spheres]
            gaps.extend(sphere_box_clearances(object_pose, self.box_size, centers,
                                              np.asarray([r for _,_,r in self.spheres])))
        return float(min(gaps))
