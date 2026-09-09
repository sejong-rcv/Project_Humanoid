"""Build the cuRobo robot YAML for the IGRIS-C RCV-hand pelvis URDF.

Run inside the cuRobo venv (GPU required):
    python tools/build_curobo_model.py --output src/igris_ik/data/curobo/igris_c_rcv_hand_pelvis.yml

The default sphere density is the highest one that keeps the model inside the 250-sphere
budget (0.08 gives ~210 spheres, 0.10 already reaches 251).

``--dense-links a,b,c`` refits just those links and splices them into the existing ``--output``
yaml, leaving every other link and the collision matrix untouched (the MorphIt fit is not seeded,
so a full rebuild moves every sphere). It fits at ``--dense-density`` with a much higher protrusion
weight, which is what actually tightens the hull -- the density alone barely helps (the torso hull
still overshoots its mesh by 2.1 cm at 3x the spheres, 0.7 cm with the protrusion weight).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
from typing import Iterator
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from igris_ik.assets import load_default_pose
from igris_ik.constants import URDF_JOINT_NAMES

PACKAGE_DATA = Path(__file__).resolve().parents[1] / "src" / "igris_ik" / "data"
URDF = PACKAGE_DATA / "igris_c_description" / "urdf" / "igris_c_rcv_hand_pelvis.urdf"
TOOL_FRAMES = ["l_wrist_connector", "r_wrist_connector", "head", "torso"]
LEG_JOINTS = [name for name in URDF_JOINT_NAMES if name.split("_", 1)[1].startswith(("hip", "knee", "ankle"))]
HAND_SPHERE_COUNT = 6
HAND_SPHERE_MAX_RADIUS = 0.035
SELF_COLLISION_BUFFER = 0.005
SPHERE_DENSITY = 0.08
SPHERE_BUDGET = 250
DENSE_DENSITY = 0.1
DENSE_PROTRUSION_WEIGHT = 500.0  # MorphIt default is 10.0, which lets the big links bulge 2-3 cm
HAND_JOINT_EFFORT = 10.0
HAND_JOINT_VELOCITY = 1.0


def _mesh_path(filename: str) -> Path:
    return PACKAGE_DATA / filename.removeprefix("package://")


@contextmanager
def scaled_urdf() -> Iterator[tuple[Path, Path]]:
    """Yield ``(urdf, asset_root)`` of a copy whose mesh scales are baked into the meshes.

    Every body mesh is declared with ``scale="0.01 0.01 0.01"`` while cuRobo's URDF parser
    reads the mesh file as-is, which would make every fitted sphere 100x too large. Export
    pre-scaled copies into a temporary tree, rewrite the attribute to unit scale and leave
    ``<origin>`` (already in metres) untouched. Unscaled meshes are symlinked.
    """
    import trimesh

    tree = ET.parse(URDF)
    with tempfile.TemporaryDirectory() as tmp:
        asset_root = Path(tmp)
        for mesh in tree.getroot().iterfind(".//geometry/mesh"):
            relative = mesh.get("filename").removeprefix("package://")
            target = asset_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            scale = [float(value) for value in (mesh.get("scale") or "1 1 1").split()]
            if scale == [1.0, 1.0, 1.0]:
                if not target.exists():
                    target.symlink_to(PACKAGE_DATA / relative)
                continue
            if not target.exists():
                trimesh.load(str(PACKAGE_DATA / relative), force="mesh").apply_scale(scale).export(target)
            mesh.set("scale", "1 1 1")
        urdf = asset_root / "igris_c_description" / "urdf" / URDF.name
        urdf.parent.mkdir(parents=True, exist_ok=True)
        tree.write(urdf, encoding="utf-8", xml_declaration=True)
        yield urdf, asset_root


def _fill_continuous_joint_limits(builder) -> None:
    """Give the RCV hand DIP joints the effort/velocity cuRobo's parser reads unconditionally.

    URDF makes ``<limit>`` optional for continuous joints, so the two ``*_hand_dof_joint_dip``
    joints have none and cuRobo's parser raises on ``joint.limit.effort``. Patch the in-memory
    yourdfpy model with the values the sibling hand joints declare; the range itself is still
    replaced by cuRobo with the continuous default.
    """
    import yourdfpy

    for joint in builder._parser._robot.joint_map.values():
        if joint.type == "continuous" and joint.limit is None:
            joint.limit = yourdfpy.Limit(effort=HAND_JOINT_EFFORT, velocity=HAND_JOINT_VELOCITY)


def hand_spheres(side: str) -> list[dict]:
    """Spheres for one RCV hand from the union bbox of its part meshes in the hand_root frame."""
    import trimesh
    import yourdfpy

    root = f"{side}_hand_root"
    urdf = yourdfpy.URDF.load(
        str(URDF),
        build_scene_graph=True,
        load_meshes=False,
        load_collision_meshes=False,
        filename_handler=lambda fname: str(_mesh_path(fname)),
    )
    points = []
    for link in urdf.robot.links:
        if not link.name.startswith(f"{side}_hand_") or link.name == root:
            continue
        transform = urdf.get_transform(link.name, root)  # link -> hand_root
        for visual in link.visuals:
            if visual.geometry.mesh is None:
                continue
            mesh = trimesh.load(str(_mesh_path(visual.geometry.mesh.filename)), force="mesh")
            scale = visual.geometry.mesh.scale
            vertices = mesh.vertices * (np.asarray(scale) if scale is not None else 1.0)
            origin = visual.origin if visual.origin is not None else np.eye(4)
            homo = np.c_[vertices, np.ones(len(vertices))]
            points.append((transform @ origin @ homo.T).T[:, :3])
    pts = np.concatenate(points)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    extent = hi - lo
    axis = int(np.argmax(extent))
    radius = float(min(HAND_SPHERE_MAX_RADIUS, 0.5 * np.sort(extent)[1]))
    centers = []
    for t in np.linspace(0.0, 1.0, HAND_SPHERE_COUNT):
        center = (lo + hi) / 2.0
        center[axis] = lo[axis] + radius + t * (extent[axis] - 2.0 * radius)
        centers.append(center)
    return [{"center": [float(v) for v in c], "radius": radius} for c in centers]


def _write(doc: dict, output: Path) -> None:
    k = doc["kinematics"]
    total = sum(len(v) for v in k["collision_spheres"].values())
    if total > SPHERE_BUDGET:
        raise SystemExit(f"{total} spheres over the {SPHERE_BUDGET} budget -- lower the density")
    print(json.dumps({"links": len(k["collision_link_names"]), "spheres": total}, indent=2))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(doc, stream, allow_unicode=True, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sphere-density", type=float, default=SPHERE_DENSITY)
    parser.add_argument("--num-collision-samples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--dense-links", default="", help="comma list of links to refit into an existing --output")
    parser.add_argument("--dense-density", type=float, default=DENSE_DENSITY)
    args = parser.parse_args()

    from curobo.robot_builder import RobotBuilder

    dense = [name for name in args.dense_links.split(",") if name]
    if dense:
        with args.output.open("r", encoding="utf-8") as stream:
            doc = yaml.safe_load(stream)
        spheres = doc["kinematics"]["collision_spheres"]
        with scaled_urdf() as (urdf, asset_root):
            builder = RobotBuilder(str(urdf), asset_path=str(asset_root), tool_frames=TOOL_FRAMES)
            _fill_continuous_joint_limits(builder)
            for link in dense:
                fitted = builder._fit_single_link(
                    link,
                    sphere_density=args.dense_density,
                    use_collision_mesh=True,
                    protrusion_weight=DENSE_PROTRUSION_WEIGHT,
                )
                spheres[link] = [
                    {"center": [float(v) for v in s["center"]], "radius": float(s["radius"])}
                    for s in fitted
                ]
        _write(doc, args.output)
        return

    tmp = args.output.with_suffix(".builder.yml")
    with scaled_urdf() as (urdf, asset_root):
        builder = RobotBuilder(str(urdf), asset_path=str(asset_root), tool_frames=TOOL_FRAMES)
        _fill_continuous_joint_limits(builder)
        builder.fit_collision_spheres(sphere_density=args.sphere_density, use_collision_mesh=True)
        builder.compute_collision_matrix(
            prune_collisions=True, num_samples=args.num_collision_samples, batch_size=args.batch_size
        )
        builder.save(builder.build(), str(tmp))
    with tmp.open("r", encoding="utf-8") as stream:
        doc = yaml.safe_load(stream)
    tmp.unlink()

    k = doc["kinematics"]
    for side in ("l", "r"):
        root = f"{side}_hand_root"
        k["collision_spheres"][root] = hand_spheres(side)
        if root not in k["collision_link_names"]:
            k["collision_link_names"].append(root)
    k["self_collision_buffer"] = {name: SELF_COLLISION_BUFFER for name in k["collision_link_names"]}
    # only the legs: cuRobo prunes the finger joints out of the chain, since the hands are
    # collision links only now and nothing beyond *_hand_root is referenced, so locking
    # them raises a KeyError.
    default = load_default_pose().to_dict()
    k["lock_joints"] = {name: float(default[name]) for name in LEG_JOINTS}
    k["tool_frames"] = TOOL_FRAMES
    k["urdf_path"] = "igris_c_description/urdf/igris_c_rcv_hand_pelvis.urdf"
    k["asset_root_path"] = "."
    # Pairs the builder cannot rule out. The hand_root spheres are added after its matrix, so
    # the forearm/wrist links next to them have to be ignored by hand. The torso/pelvis pairs
    # are a workaround: at sphere_density 0.08 the bracket links fit degenerate ~2 mm spheres
    # that overlap their parent body in every pose, so every solve would report a collision.
    # Blast radius: arm-into-torso contact is then only detected from the forearm/wrist/hand
    # spheres onward -- a shoulder bracket or upper arm pressed into the torso is invisible to
    # the self-collision check (the hip pairs are inert, the legs being frozen by lock_joints).
    # Follow-up: refit the bracket and arm links at a higher density with a fixed seed and drop
    # the torso/pelvis entries here.
    always_touching = {
        "torso": ["l_shoulder_bracket", "l_upper_arm", "r_shoulder_bracket", "r_upper_arm"],
        "pelvis": ["l_hip_bracket", "r_hip_bracket"],
    }
    for side in ("l", "r"):
        for link in (f"{side}_forearm", f"{side}_wrist_rod", f"{side}_wrist_connector"):
            always_touching[link] = [f"{side}_hand_root"]
    ignore = k.setdefault("self_collision_ignore", {})
    for link, others in always_touching.items():
        ignore.setdefault(link, [])
        ignore[link] += [other for other in others if other not in ignore[link]]

    _write(doc, args.output)


if __name__ == "__main__":
    main()
