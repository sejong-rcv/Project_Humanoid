"""Editable multi-sphere collision envelopes for the Viser tooling."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from igris_pyroki._rigid import rotate_vector
from igris_pyroki.geometry import Pose


@dataclass(frozen=True)
class CollisionSphereSpec:
    """One sphere expressed in its owning link's local frame."""

    sphere_id: int
    link_name: str
    center: tuple[float, float, float]
    radius_m: float


@dataclass(frozen=True)
class CollisionGroupSpec:
    """A user-editable primitive represented by one or more spheres."""

    group_id: int
    link_name: str
    shape_kind: str
    sphere_ids: tuple[int, ...]


@dataclass(frozen=True)
class CollisionPrimitive:
    """Non-mutating preview geometry in one link's local frame."""

    link_name: str
    shape_kind: str
    centers: tuple[tuple[float, float, float], ...]
    radii: tuple[float, ...]

    @classmethod
    def sphere(
        cls,
        link_name: str,
        *,
        center: Sequence[float],
        radius_m: float,
    ) -> "CollisionPrimitive":
        return cls._validated(
            link_name,
            "Sphere",
            (center,),
            (radius_m,),
        )

    @classmethod
    def capsule(
        cls,
        link_name: str,
        *,
        center: Sequence[float],
        wxyz: Sequence[float],
        length_m: float,
        radius_m: float,
        max_spacing_m: float | None = None,
    ) -> "CollisionPrimitive":
        origin = _finite_vector(center, 3, "center")
        pose = Pose(origin, wxyz)
        length = _positive_float(length_m, "length_m")
        radius = _positive_float(radius_m, "radius_m")
        max_spacing = (
            radius
            if max_spacing_m is None
            else _positive_float(max_spacing_m, "max_spacing_m")
        )
        segment_count = max(1, int(math.ceil(length / max_spacing)))
        if segment_count + 1 > CollisionEnvelope.MAX_GENERATED_SPHERES:
            raise ValueError("capsule would generate too many spheres")
        spacing = length / segment_count
        conservative_radius = math.sqrt(radius**2 + (spacing / 2.0) ** 2)
        axis = rotate_vector(pose.wxyz, [0.0, 0.0, 1.0])
        centers = tuple(
            origin + offset * axis
            for offset in np.linspace(
                -length / 2.0,
                length / 2.0,
                segment_count + 1,
            )
        )
        return cls._validated(
            link_name,
            "Capsule",
            centers,
            (conservative_radius,) * len(centers),
        )

    @classmethod
    def box_fill(
        cls,
        link_name: str,
        *,
        center: Sequence[float],
        wxyz: Sequence[float],
        size_m: Sequence[float],
        radius_m: float,
    ) -> "CollisionPrimitive":
        origin = _finite_vector(center, 3, "center")
        pose = Pose(origin, wxyz)
        size = _finite_vector(size_m, 3, "size_m")
        if np.any(size <= 0.0):
            raise ValueError("size_m must contain positive values")
        radius = _positive_float(radius_m, "radius_m")
        max_cell_size = 2.0 * radius / math.sqrt(3.0)
        counts = np.maximum(1, np.ceil(size / max_cell_size).astype(int))
        sphere_count = int(np.prod(counts))
        if sphere_count > CollisionEnvelope.MAX_GENERATED_SPHERES:
            raise ValueError("box fill would generate too many spheres")
        coordinates = [
            (np.arange(count) + 0.5) * (extent / count) - extent / 2.0
            for extent, count in zip(size, counts)
        ]
        centers = tuple(
            origin
            + rotate_vector(
                pose.wxyz,
                np.asarray([x, y, z], dtype=np.float64),
            )
            for x in coordinates[0]
            for y in coordinates[1]
            for z in coordinates[2]
        )
        return cls._validated(
            link_name,
            "Box fill",
            centers,
            (radius,) * len(centers),
        )

    @classmethod
    def _validated(
        cls,
        link_name: str,
        shape_kind: str,
        centers: Sequence[Sequence[float]],
        radii: Sequence[float],
    ) -> "CollisionPrimitive":
        link = str(link_name).strip()
        shape = str(shape_kind).strip()
        if not link:
            raise ValueError("link_name must not be empty")
        if not shape:
            raise ValueError("shape_kind must not be empty")
        if len(centers) != len(radii) or not centers:
            raise ValueError("primitive requires matching non-empty centers and radii")
        validated_centers = tuple(
            tuple(float(value) for value in _finite_vector(center, 3, "center"))
            for center in centers
        )
        validated_radii = tuple(
            _positive_float(radius, "radius_m") for radius in radii
        )
        return cls(link, shape, validated_centers, validated_radii)


def _finite_vector(
    value: Sequence[float], size: int, label: str
) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain {size} finite values") from exc
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite values")
    return result


def _positive_float(value: float, label: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be finite and positive")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be finite and positive") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{label} must be finite and positive")
    return result


class CollisionEnvelope:
    """Mutable editor model that exports PyRoki sphere decomposition data."""

    FORMAT_VERSION = 2
    MAX_GENERATED_SPHERES = 512

    def __init__(self) -> None:
        self._spheres: dict[int, CollisionSphereSpec] = {}
        self._groups: dict[int, CollisionGroupSpec] = {}
        self._sphere_groups: dict[int, int] = {}
        self._next_id = 1
        self._next_group_id = 1

    @classmethod
    def from_pyroki(
        cls, decomposition: Mapping[str, Mapping[str, Sequence]]
    ) -> "CollisionEnvelope":
        if not isinstance(decomposition, Mapping):
            raise ValueError("collision decomposition must be a mapping")
        envelope = cls()
        for link_name, values in decomposition.items():
            if not isinstance(values, Mapping):
                raise ValueError(f"collision link entry must be a mapping: {link_name}")
            centers = values.get("centers")
            radii = values.get("radii")
            if not isinstance(centers, Sequence) or not isinstance(radii, Sequence):
                raise ValueError(f"collision link requires centers and radii: {link_name}")
            if len(centers) != len(radii):
                raise ValueError(f"collision center/radius count mismatch: {link_name}")
            if not centers:
                continue
            group_id = envelope._create_group(str(link_name), "Imported")
            for center, radius in zip(centers, radii):
                envelope.add_sphere(
                    str(link_name),
                    center,
                    radius_m=radius,
                    group_id=group_id,
                )
        return envelope

    @classmethod
    def load_json(cls, path: str | Path) -> "CollisionEnvelope":
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load collision envelope: {source}") from exc
        if not isinstance(payload, dict) or payload.get("format_version") not in (1, 2):
            raise ValueError("unsupported collision envelope format")
        if payload["format_version"] == 1:
            return cls.from_pyroki(payload.get("links"))
        groups = payload.get("groups")
        if not isinstance(groups, list):
            raise ValueError("collision envelope v2 requires groups")
        envelope = cls()
        for group in groups:
            if not isinstance(group, Mapping):
                raise ValueError("collision group must be a mapping")
            primitive = CollisionPrimitive._validated(
                str(group.get("link_name", "")),
                str(group.get("shape_kind", "")),
                group.get("centers", ()),
                group.get("radii", ()),
            )
            envelope.place_primitive(primitive)
        return envelope

    def save_json(self, path: str | Path) -> Path:
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.FORMAT_VERSION,
            "links": self.to_pyroki(),
            "groups": [self._group_payload(group_id) for group_id in self.group_ids()],
        }
        output.write_text(
            json.dumps(payload, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        return output

    def sphere_ids(self, link_name: str | None = None) -> tuple[int, ...]:
        return tuple(
            sphere_id
            for sphere_id, sphere in self._spheres.items()
            if link_name is None or sphere.link_name == link_name
        )

    def sphere(self, sphere_id: int) -> CollisionSphereSpec:
        try:
            return self._spheres[int(sphere_id)]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"unknown collision sphere: {sphere_id}") from exc

    def group_ids(self, link_name: str | None = None) -> tuple[int, ...]:
        return tuple(
            group_id
            for group_id, group in self._groups.items()
            if link_name is None or group.link_name == link_name
        )

    def group(self, group_id: int) -> CollisionGroupSpec:
        try:
            return self._groups[int(group_id)]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"unknown collision group: {group_id}") from exc

    def group_for_sphere(self, sphere_id: int) -> CollisionGroupSpec:
        self.sphere(sphere_id)
        return self.group(self._sphere_groups[int(sphere_id)])

    def _create_group(self, link_name: str, shape_kind: str) -> int:
        link = str(link_name).strip()
        shape = str(shape_kind).strip()
        if not link or not shape:
            raise ValueError("group link_name and shape_kind must not be empty")
        group_id = self._next_group_id
        self._next_group_id += 1
        self._groups[group_id] = CollisionGroupSpec(
            group_id,
            link,
            shape,
            (),
        )
        return group_id

    def add_sphere(
        self,
        link_name: str,
        center: Sequence[float],
        *,
        radius_m: float,
        group_id: int | None = None,
    ) -> int:
        link = str(link_name).strip()
        if not link:
            raise ValueError("link_name must not be empty")
        position = _finite_vector(center, 3, "center")
        radius = _positive_float(radius_m, "radius_m")
        target_group = (
            self._create_group(link, "Sphere")
            if group_id is None
            else self.group(group_id).group_id
        )
        if self.group(target_group).link_name != link:
            raise ValueError("sphere link must match its group link")
        sphere_id = self._next_id
        self._next_id += 1
        self._spheres[sphere_id] = CollisionSphereSpec(
            sphere_id=sphere_id,
            link_name=link,
            center=tuple(float(value) for value in position),
            radius_m=radius,
        )
        group = self.group(target_group)
        self._groups[target_group] = CollisionGroupSpec(
            group.group_id,
            group.link_name,
            group.shape_kind,
            (*group.sphere_ids, sphere_id),
        )
        self._sphere_groups[sphere_id] = target_group
        return sphere_id

    def update_sphere(
        self,
        sphere_id: int,
        *,
        center: Sequence[float] | None = None,
        radius_m: float | None = None,
    ) -> None:
        current = self.sphere(sphere_id)
        position = (
            np.asarray(current.center)
            if center is None
            else _finite_vector(center, 3, "center")
        )
        radius = (
            current.radius_m
            if radius_m is None
            else _positive_float(radius_m, "radius_m")
        )
        self._spheres[current.sphere_id] = CollisionSphereSpec(
            sphere_id=current.sphere_id,
            link_name=current.link_name,
            center=tuple(float(value) for value in position),
            radius_m=radius,
        )

    def duplicate_sphere(self, sphere_id: int) -> int:
        source = self.sphere(sphere_id)
        return self.add_sphere(
            source.link_name,
            source.center,
            radius_m=source.radius_m,
        )

    def mirror_sphere(self, sphere_id: int) -> int:
        source = self.sphere(sphere_id)
        if source.link_name.startswith("l_"):
            target_link = "r_" + source.link_name[2:]
        elif source.link_name.startswith("r_"):
            target_link = "l_" + source.link_name[2:]
        else:
            raise ValueError("selected link has no left/right mirror")
        return self.add_sphere(
            target_link,
            source.center,
            radius_m=source.radius_m,
        )

    def delete_sphere(self, sphere_id: int) -> None:
        self.sphere(sphere_id)
        selected = int(sphere_id)
        group_id = self._sphere_groups.pop(selected)
        del self._spheres[selected]
        group = self.group(group_id)
        remaining = tuple(value for value in group.sphere_ids if value != selected)
        if remaining:
            self._groups[group_id] = CollisionGroupSpec(
                group.group_id,
                group.link_name,
                group.shape_kind,
                remaining,
            )
        else:
            del self._groups[group_id]

    def delete_group(self, group_id: int) -> None:
        group = self.group(group_id)
        for sphere_id in group.sphere_ids:
            del self._spheres[sphere_id]
            del self._sphere_groups[sphere_id]
        del self._groups[group.group_id]

    def place_primitive(self, primitive: CollisionPrimitive) -> int:
        if not isinstance(primitive, CollisionPrimitive):
            raise ValueError("primitive must be a CollisionPrimitive")
        group_id = self._create_group(primitive.link_name, primitive.shape_kind)
        for center, radius in zip(primitive.centers, primitive.radii):
            self.add_sphere(
                primitive.link_name,
                center,
                radius_m=radius,
                group_id=group_id,
            )
        return group_id

    def add_capsule(
        self,
        link_name: str,
        *,
        center: Sequence[float],
        wxyz: Sequence[float],
        length_m: float,
        radius_m: float,
        max_spacing_m: float | None = None,
    ) -> tuple[int, ...]:
        primitive = CollisionPrimitive.capsule(
            link_name,
            center=center,
            wxyz=wxyz,
            length_m=length_m,
            radius_m=radius_m,
            max_spacing_m=max_spacing_m,
        )
        return self.group(self.place_primitive(primitive)).sphere_ids

    def add_box_fill(
        self,
        link_name: str,
        *,
        center: Sequence[float],
        wxyz: Sequence[float],
        size_m: Sequence[float],
        radius_m: float,
    ) -> tuple[int, ...]:
        primitive = CollisionPrimitive.box_fill(
            link_name,
            center=center,
            wxyz=wxyz,
            size_m=size_m,
            radius_m=radius_m,
        )
        return self.group(self.place_primitive(primitive)).sphere_ids

    def _group_payload(self, group_id: int) -> dict[str, object]:
        group = self.group(group_id)
        spheres = [self.sphere(sphere_id) for sphere_id in group.sphere_ids]
        return {
            "group_id": group.group_id,
            "link_name": group.link_name,
            "shape_kind": group.shape_kind,
            "centers": [list(sphere.center) for sphere in spheres],
            "radii": [sphere.radius_m for sphere in spheres],
        }

    def to_pyroki(self) -> dict[str, dict[str, list]]:
        output: dict[str, dict[str, list]] = {}
        for sphere in self._spheres.values():
            link = output.setdefault(
                sphere.link_name,
                {"centers": [], "radii": []},
            )
            link["centers"].append(list(sphere.center))
            link["radii"].append(sphere.radius_m)
        return output
