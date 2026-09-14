"""Opt-in native Box/Capsule replacement; other links retain their spheres."""
from collections import defaultdict
from copy import deepcopy

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import numpy as np
from pyroki.collision import Box, Capsule, Sphere, RobotCollision, collide


TORSO_PARTS = ("torso_upper", "torso_middle", "torso_lower")


def split_torso_boxes(primitives):
    """Split the saved box vertically without changing its union or input."""
    result = deepcopy(primitives)
    if isinstance(result["torso"], list):
        return result
    box = result["torso"]
    native_primitive(box)
    height = box["size_m"][2] / 3.
    parts = []
    for offset in (height, 0., -height):
        part = deepcopy(box)
        part["center"][2] += offset
        part["size_m"][2] = height
        parts.append(part)
    result["torso"] = parts
    return result


def preview_shapes(primitives):
    """Flatten three torso pieces into independently selectable preview IDs."""
    parts = split_torso_boxes(primitives)
    if len(parts["torso"]) != 3:
        raise ValueError("expected three torso boxes")
    result = dict(zip(TORSO_PARTS, parts["torso"]))
    result.update({name: parts[name] for name in ("l_upper_arm", "r_upper_arm")})
    for name, spec in result.items():
        if spec["shape"] != ("box" if name in TORSO_PARTS else "capsule"):
            raise ValueError(f"unexpected primitive for {name}")
        native_primitive(spec)
    return result


def pack_preview_shapes(shapes):
    """Store preview IDs under real robot links for FK and IK."""
    return deepcopy(dict(torso=[shapes[name] for name in TORSO_PARTS],
        l_upper_arm=shapes["l_upper_arm"], r_upper_arm=shapes["r_upper_arm"]))


def native_primitive(spec):
    center = np.asarray(spec["center"], dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("primitive center must be a finite xyz")
    if spec["shape"] == "box":
        size = np.asarray(spec["size_m"], dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("box size must be positive finite xyz")
        return Box.from_extent(size, position=center)
    if spec["shape"] == "capsule":
        radius, length = float(spec["radius_m"]), float(spec["length_m"])
        if not np.isfinite([radius, length]).all() or radius <= 0 or length < 2*radius:
            raise ValueError("capsule total length must be at least its positive diameter")
        return Capsule.from_radius_height(radius, length - 2*radius, position=center)
    raise ValueError("expected box or capsule")


@jdc.pytree_dataclass
class PrimitivePairBatch:
    first: object
    second: object
    first_links: jax.Array
    second_links: jax.Array


@jdc.pytree_dataclass
class MixedRobotCollision:
    """Same self-distance interface as RobotCollision, batched by shape pair.

    Uses PyRoki's native pair kernels (including its approximate capsule-box
    closest-point refinement). This is not an exact mesh collision model.
    """
    link_names: jdc.Static[tuple[str, ...]]
    geometry_counts: jdc.Static[tuple[tuple[str, int], ...]]
    pair_links: jdc.Static[tuple[tuple[str, str], ...]]
    groups: tuple[PrimitivePairBatch, ...]

    @property
    def geometry_count(self):
        return sum(count for _, count in self.geometry_counts)

    def compute_self_collision_distance(self, robot, cfg):
        assert self.link_names == robot.links.names
        fk = robot.forward_kinematics(cfg)
        distances = []
        for group in self.groups:
            first = group.first.transform(jaxlie.SE3(fk[..., group.first_links, :]))
            second = group.second.transform(jaxlie.SE3(fk[..., group.second_links, :]))
            distances.append(collide(first, second))
        return jnp.concatenate(distances, axis=-1)


def build_mixed_collision(urdf, link_names, spheres, primitives, ignore_pairs):
    expected = {"torso": "box", "l_upper_arm": "capsule", "r_upper_arm": "capsule"}
    if set(primitives) != set(expected):
        raise ValueError("expected exactly torso and both upper arms")
    for name, shape in expected.items():
        parts = primitives[name] if isinstance(primitives[name], list) else [primitives[name]]
        if len(parts) != (3 if isinstance(primitives[name], list) and name == "torso" else 1):
            raise ValueError(f"unexpected primitive count for {name}")
        for part in parts:
            if part.get("shape") != shape or name not in link_names:
                raise ValueError(f"unexpected primitive for {name}")
    geometries, parents, counts = [], [], []
    for link_index, name in enumerate(link_names):
        if name in primitives:
            parts = primitives[name] if isinstance(primitives[name], list) else [primitives[name]]
            entries = [native_primitive(part) for part in parts]
        else:
            data = spheres.get(name, {"centers": [], "radii": []})
            entries = [Sphere.from_center_and_radius(c, r)
                       for c, r in zip(data["centers"], data["radii"])]
        counts.append(len(entries))
        geometries.extend(entries)
        parents.extend([link_index]*len(entries))
    # Preserve the existing URDF adjacency and explicit ignored-pair policy.
    ii, jj = RobotCollision._compute_collision_pair_indices(
        link_names, urdf, ignore_pairs, True, np.asarray(counts, dtype=np.int32))
    grouped = defaultdict(list)
    order = {Sphere: 0, Capsule: 1, Box: 2}
    for i, j in zip(ii, jj):
        if order[type(geometries[i])] > order[type(geometries[j])]:
            i, j = j, i
        grouped[(type(geometries[i]), type(geometries[j]))].append((i, j))
    groups, labels = [], []
    for pairs in grouped.values():
        a, b = zip(*pairs)
        stack = lambda indices: jax.tree.map(lambda *xs: jnp.stack(xs),
                                            *(geometries[i] for i in indices))
        groups.append(PrimitivePairBatch(stack(a), stack(b),
            jnp.asarray([parents[i] for i in a], dtype=jnp.int32),
            jnp.asarray([parents[i] for i in b], dtype=jnp.int32)))
        labels.extend((link_names[parents[i]], link_names[parents[j]]) for i, j in pairs)
    return MixedRobotCollision(tuple(link_names),
        tuple((name, count) for name, count in zip(link_names, counts) if count),
        tuple(labels), tuple(groups))
