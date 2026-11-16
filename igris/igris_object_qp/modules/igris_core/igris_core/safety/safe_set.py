"""Manufacturer parallel-link safe-set polygon checks.

The manufacturer controller applies these two-dimensional safe sets after
parallel-link conversion.  igris_core uses the same checked-in vertices as
a command-time preflight and reports when a target leaves the selected joint-
or motor-space polygon.  The motion layer may explicitly project a trajectory
to the last valid interior point; this class itself never mutates a target.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Sequence


# The vendor's five parallel-link groups are ordered as
# WAIST, LEFT_ANKLE, RIGHT_ANKLE, LEFT_WRIST, RIGHT_WRIST.
_GROUPS = ("waist", "ankle_L", "ankle_R", "wrist_L", "wrist_R")
# x/y coordinates in each polygon map to these LowCmd axes.  The pair order
# follows selected_pair in the vendor JSON files.
_PAIR_AXES = ((1, 2), (7, 8), (13, 14), (20, 21), (27, 28))
_HARD_SAFE_SET_COEFFICIENT = 0.95
_POLYGON_SPACES = ("joint", "motor")
_DEFAULT_TOLERANCE = 1.0e-9


class SafeSetViolation(ValueError):
    """A target lies outside a manufacturer parallel-link safe set."""


@dataclass(frozen=True)
class SafeSetPolygon:
    """Validated vendor polygon in one coordinate space."""

    name: str
    group: str
    space: str
    x_axis: int
    y_axis: int
    vertices: tuple[tuple[float, float], ...]
    source_path: str
    margin_ratio: float

    def scaled(self, coefficient: float) -> "SafeSetPolygon":
        """Return a copy scaled about the vendor polygon centroid.

        The deployed controller defines HARD/SOFT as a radial contraction from
        the arithmetic-mean polygon centre.  Scaling from ``(0, 0)`` would
        change an asymmetric safe set (the waist and wrist sets are
        asymmetric) and would not reproduce that contract.
        """

        scale = float(coefficient)
        if not math.isfinite(scale) or not 0.0 < scale <= 1.0:
            raise ValueError("safe-set coefficient must be finite and in (0, 1]")
        center_x = sum(x for x, _ in self.vertices) / len(self.vertices)
        center_y = sum(y for _, y in self.vertices) / len(self.vertices)
        return SafeSetPolygon(
            name=self.name,
            group=self.group,
            space=self.space,
            x_axis=self.x_axis,
            y_axis=self.y_axis,
            vertices=tuple(
                (
                    center_x + scale * (x - center_x),
                    center_y + scale * (y - center_y),
                )
                for x, y in self.vertices
            ),
            source_path=self.source_path,
            margin_ratio=self.margin_ratio,
        )

    def contains(self, point: Sequence[float], *, tolerance: float = _DEFAULT_TOLERANCE) -> bool:
        """Return whether a point is strictly inside this convex polygon."""

        try:
            x, y = (float(value) for value in point)
        except (TypeError, ValueError) as exc:
            raise ValueError("safe-set point must contain two finite values") from exc
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("safe-set point must contain two finite values")
        tol = float(tolerance)
        if not math.isfinite(tol) or tol < 0.0:
            raise ValueError("safe-set tolerance must be finite and non-negative")

        # Vertices are ordered around the convex polygon in the vendor
        # artifacts.  Use the signed edge cross products so clockwise input
        # remains valid if a future profile changes orientation.
        crosses = []
        for first, second in zip(self.vertices, self.vertices[1:] + self.vertices[:1]):
            edge_x = second[0] - first[0]
            edge_y = second[1] - first[1]
            crosses.append(edge_x * (y - first[1]) - edge_y * (x - first[0]))
        area2 = sum(
            first[0] * second[1] - first[1] * second[0]
            for first, second in zip(self.vertices, self.vertices[1:] + self.vertices[:1])
        )
        orientation = 1.0 if area2 > 0.0 else -1.0
        # The vendor artifact policy is strict interior.  A point on the
        # boundary is rejected even when scalar position limits pass.
        return all(orientation * cross > tol for cross in crosses)


class ManufacturerSafeSet:
    """Load and check all ten IG17 joint/motor safe-set polygons."""

    def __init__(
        self,
        *,
        coefficient: float = _HARD_SAFE_SET_COEFFICIENT,
        tolerance: float = _DEFAULT_TOLERANCE,
        data_dir: str | Path | None = None,
    ) -> None:
        coefficient = float(coefficient)
        if not math.isfinite(coefficient) or not 0.0 < coefficient <= 1.0:
            raise ValueError("safe-set coefficient must be finite and in (0, 1]")
        tolerance = float(tolerance)
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("safe-set tolerance must be finite and non-negative")
        self.coefficient = coefficient
        self.tolerance = tolerance
        self._polygons = {}
        for group_index, group in enumerate(_GROUPS):
            for space in _POLYGON_SPACES:
                filename = f"{group}_{space}_safe_polygon.json"
                payload, source_path = self._read_payload(filename, data_dir)
                self._polygons[(group_index, space)] = self._build_polygon(
                    payload=payload,
                    filename=filename,
                    source_path=source_path,
                    group_index=group_index,
                    group=group,
                    space=space,
                )
        self.polygons = MappingProxyType(dict(self._polygons))

    @staticmethod
    def _read_payload(filename: str, data_dir: str | Path | None):
        if data_dir is None:
            path = resources.files("igris_core").joinpath(
                "data", "safe_set_polygons", filename
            )
            try:
                text = path.read_text(encoding="utf-8")
            except FileNotFoundError as exc:
                raise RuntimeError(
                    f"manufacturer safe-set resource is missing: {filename}"
                ) from exc
            try:
                return json.loads(text), str(path)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"manufacturer safe-set JSON is invalid: {filename}") from exc
        path = Path(data_dir).expanduser().resolve() / filename
        try:
            return json.loads(path.read_text(encoding="utf-8")), str(path)
        except FileNotFoundError as exc:
            raise RuntimeError(f"manufacturer safe-set file is missing: {path}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"manufacturer safe-set JSON is invalid: {path}") from exc

    @staticmethod
    def _build_polygon(*, payload, filename, source_path, group_index, group, space):
        if not isinstance(payload, dict):
            raise RuntimeError(f"manufacturer safe-set must be an object: {filename}")
        selected = payload.get("selected_pair")
        if not isinstance(selected, dict):
            raise RuntimeError(f"manufacturer safe-set pair is missing: {filename}")
        expected_pair_index = 0 if space == "joint" else 1
        if selected.get("pair_index") != expected_pair_index:
            raise RuntimeError(f"unexpected safe-set pair index in {filename}")
        vertices = payload.get("vertices")
        if not isinstance(vertices, list) or len(vertices) < 3:
            raise RuntimeError(f"manufacturer safe-set needs at least three vertices: {filename}")
        parsed = []
        for point in vertices:
            if not isinstance(point, list) or len(point) != 2:
                raise RuntimeError(f"safe-set vertices must be 2D pairs: {filename}")
            x, y = point
            if (
                isinstance(x, bool)
                or isinstance(y, bool)
                or not isinstance(x, (int, float))
                or not isinstance(y, (int, float))
                or not math.isfinite(float(x))
                or not math.isfinite(float(y))
            ):
                raise RuntimeError(f"safe-set vertices must be finite numbers: {filename}")
            parsed.append((float(x), float(y)))
        area2 = sum(
            first[0] * second[1] - first[1] * second[0]
            for first, second in zip(parsed, parsed[1:] + parsed[:1])
        )
        if abs(area2) <= 1.0e-12:
            raise RuntimeError(f"manufacturer safe-set polygon is degenerate: {filename}")
        signs = []
        for first, second, third in zip(
            parsed, parsed[1:] + parsed[:1], parsed[2:] + parsed[:2]
        ):
            edge_x = second[0] - first[0]
            edge_y = second[1] - first[1]
            next_x = third[0] - second[0]
            next_y = third[1] - second[1]
            signs.append(edge_x * next_y - edge_y * next_x)
        if any(sign == 0.0 or sign * signs[0] < 0.0 for sign in signs):
            raise RuntimeError(f"manufacturer safe-set polygon must be convex: {filename}")
        margin_ratio = payload.get("margin_ratio_0_1", 0.0)
        if (
            isinstance(margin_ratio, bool)
            or not isinstance(margin_ratio, (int, float))
            or not math.isfinite(float(margin_ratio))
            or not 0.0 <= float(margin_ratio) < 1.0
        ):
            raise RuntimeError(f"invalid safe-set margin ratio: {filename}")
        x_axis, y_axis = _PAIR_AXES[group_index]
        return SafeSetPolygon(
            name=filename.removesuffix("_safe_polygon.json"),
            group=group,
            space=space,
            x_axis=x_axis,
            y_axis=y_axis,
            vertices=tuple(parsed),
            source_path=source_path,
            margin_ratio=float(margin_ratio),
        )

    def check(
        self,
        q_sdk: Sequence[float],
        kinematic_modes: Sequence[int],
        *,
        active_axes: Sequence[int] | None = None,
    ) -> tuple[str, ...]:
        """Return rejection reasons for a 31-axis target.

        kinematic_modes follows LowCmd: 0=MS and 1=PJS.  MS coordinates
        are checked against the vendor motor-space artifact; PJS coordinates
        use the joint-space artifact.
        """

        try:
            q = tuple(float(value) for value in q_sdk)
        except (TypeError, ValueError) as exc:
            raise ValueError("q_sdk must contain 31 finite values") from exc
        if len(q) != 31 or any(not math.isfinite(value) for value in q):
            raise ValueError("q_sdk must contain 31 finite values")
        try:
            raw_modes = tuple(kinematic_modes)
            modes = tuple(int(value) for value in raw_modes)
        except (TypeError, ValueError) as exc:
            raise ValueError("kinematic_modes must contain five 0/1 values") from exc
        if (
            len(modes) != 5
            or any(mode not in (0, 1) for mode in modes)
            or any(type(value) is bool for value in raw_modes)
        ):
            raise ValueError("kinematic_modes must contain five 0/1 values")

        if active_axes is None:
            active = set(range(31))
        else:
            try:
                active = {int(axis) for axis in active_axes}
            except (TypeError, ValueError) as exc:
                raise ValueError("active_axes must contain SDK axis indices") from exc
            if any(axis < 0 or axis >= 31 for axis in active):
                raise ValueError("active_axes must contain SDK axis indices in 0..30")

        reasons = []
        for group_index, _group in enumerate(_GROUPS):
            space = "motor" if modes[group_index] == 0 else "joint"
            # ``margin_ratio_0_1`` in the JSON is provenance for an offline
            # data-derived inset.  It is not composed with the controller's
            # selected HARD/SOFT region; this local profile intentionally
            # applies only its configured HARD coefficient.
            polygon = self._polygons[(group_index, space)].scaled(self.coefficient)
            # An overlay writer must not reject a policy-owned pair that it
            # does not control.  Check a parallel-link polygon only when the
            # overlay owns both coordinates; full-frame LOW keeps the original
            # all-axis behavior.
            if polygon.x_axis not in active or polygon.y_axis not in active:
                continue
            point = (q[polygon.x_axis], q[polygon.y_axis])
            if not polygon.contains(point, tolerance=self.tolerance):
                reasons.append(
                    f"{polygon.name} rejected "
                    f"({point[0]:.6f}, {point[1]:.6f})"
                )
        return tuple(reasons)

    def validate(
        self,
        q_sdk: Sequence[float],
        kinematic_modes: Sequence[int],
        *,
        active_axes: Sequence[int] | None = None,
    ) -> None:
        reasons = self.check(q_sdk, kinematic_modes, active_axes=active_axes)
        if reasons:
            raise SafeSetViolation("manufacturer safe-set rejected target: " + "; ".join(reasons))


__all__ = ["ManufacturerSafeSet", "SafeSetPolygon", "SafeSetViolation"]
