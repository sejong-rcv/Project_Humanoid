"""igris-core v2 limits adapted to igris-pyroki's neutral constraint protocol."""
from __future__ import annotations

import numpy as np

from igris_core import JOINT_POSITION_MAX, JOINT_POSITION_MIN, ManufacturerSafeSet
from igris_pyroki.bimanual_movel import LinearVelocityConstraints


class CoreArmLimits:
    """Fourteen-arm scalar and bilateral wrist safe-set limits."""

    kinematic_modes = (0, 0, 0, 1, 1)

    def __init__(self, *, velocity_rad_s: float = 4.0, interior_margin_rad: float = 1e-5):
        if not np.isfinite(velocity_rad_s) or velocity_rad_s <= 0.0:
            raise ValueError("velocity_rad_s must be finite and positive")
        if not np.isfinite(interior_margin_rad) or interior_margin_rad <= 0.0:
            raise ValueError("interior_margin_rad must be finite and positive")
        self.velocity_rad_s = float(velocity_rad_s)
        self.lower = np.asarray(JOINT_POSITION_MIN, dtype=float)[15:29].copy()
        self.upper = np.asarray(JOINT_POSITION_MAX, dtype=float)[15:29].copy()
        self.safe_set = ManufacturerSafeSet()
        polygons = [
            self.safe_set.polygons[(group, "joint")].scaled(self.safe_set.coefficient)
            for group in (3, 4)
        ]
        rows, bounds = [], []
        for polygon in polygons:
            points = np.asarray(polygon.vertices, dtype=float)
            following = np.roll(points, -1, axis=0)
            edges = following - points
            lengths = np.linalg.norm(edges, axis=1)
            orientation = np.sign(np.sum(points[:, 0] * following[:, 1]
                                         - points[:, 1] * following[:, 0]))
            normals = orientation * np.column_stack((edges[:, 1], -edges[:, 0])) / lengths[:, None]
            matrix = np.zeros((len(points), 14))
            matrix[:, polygon.x_axis - 15] = normals[:, 0]
            matrix[:, polygon.y_axis - 15] = normals[:, 1]
            bound = (np.sum(normals * points, axis=1) - interior_margin_rad
                     - self.safe_set.tolerance / lengths)
            rows.append(matrix)
            bounds.append(bound)
        self.matrix = np.vstack(rows)
        self.bound = np.concatenate(bounds)
        # Intersect each vendor polygon with scalar joint limits once. Keep a
        # small numerical inset beyond the same QP interior constraints.
        self._wrist_regions = []
        for axes, matrix, bound in zip(((20, 21), (27, 28)), rows, bounds):
            local = np.asarray(axes) - 15
            A = np.vstack((matrix[:, local], np.eye(2), -np.eye(2)))
            b = np.concatenate((bound - 1e-7, self.upper[local], -self.lower[local]))
            vertices = []
            for i in range(len(b)):
                for j in range(i):
                    pair = A[[i, j]]
                    if abs(np.linalg.det(pair)) < 1e-12:
                        continue
                    point = np.linalg.solve(pair, b[[i, j]])
                    if np.all(A @ point <= b + 1e-12):
                        vertices.append(point)
            if len(vertices) < 3:
                raise ValueError('empty wrist safe-set intersection')
            vertices = np.unique(np.asarray(vertices), axis=0)
            center = vertices.mean(axis=0)
            order = np.argsort(np.arctan2(vertices[:, 1]-center[1], vertices[:, 0]-center[0]))
            self._wrist_regions.append((np.asarray(axes), A, b, vertices[order]))

    def project_wrist_target(self, q_sdk):
        """Nearest feasible Roll/Pitch per wrist; other axes and input unchanged.

        This is positional conditioning, not a velocity or collision guarantee.
        Feasible inputs pass through exactly; no projection of QP object poses.
        """
        q = self._vector(q_sdk).copy()
        corrections = []
        for axes, A, b, vertices in self._wrist_regions:
            point = q[axes].copy()
            if np.any(A @ point > b):
                ends = np.roll(vertices, -1, axis=0)
                edges = ends - vertices
                t = np.clip(np.sum((point-vertices)*edges, axis=1)
                            / np.sum(edges*edges, axis=1), 0., 1.)
                candidates = vertices + t[:, None]*edges
                projected = candidates[np.argmin(np.sum((candidates-point)**2, axis=1))]
                q[axes] = projected
            corrections.append(float(np.linalg.norm(q[axes]-point)))
        return q, dict(applied=any(x > 0. for x in corrections),
                       correction_rad=corrections, coefficient=self.safe_set.coefficient)

    @staticmethod
    def _vector(q_sdk) -> np.ndarray:
        q = np.asarray(q_sdk, dtype=float)
        if q.shape != (31,) or not np.isfinite(q).all():
            raise ValueError("q_sdk must contain 31 finite values")
        return q

    def validate(self, q_sdk) -> None:
        q = self._vector(q_sdk)
        arm = q[15:29]
        if np.any(arm < self.lower) or np.any(arm > self.upper):
            raise ValueError("igris-core arm scalar position limit")
        if np.any(self.matrix @ arm > self.bound):
            raise ValueError("igris-core wrist joint-space safe set")
        self.safe_set.validate(q, self.kinematic_modes, active_axes=range(15, 29))

    def velocity_constraint(self, q_sdk, dt_s: float, acceleration_rad_s2=None):
        q = self._vector(q_sdk)
        self.validate(q)
        if not np.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dt_s must be finite and positive")
        distance = self.bound - 1e-7 - self.matrix @ q[15:29]
        upper = distance / dt_s
        if acceleration_rad_s2 is not None:
            if not np.isfinite(acceleration_rad_s2) or acceleration_rad_s2 <= 0.0:
                raise ValueError("acceleration_rad_s2 must be finite and positive")
            normal_acceleration = acceleration_rad_s2 * np.sum(np.abs(self.matrix), axis=1)
            braking = np.sqrt((normal_acceleration * dt_s) ** 2
                              + 2 * normal_acceleration * np.maximum(distance, 0.0))
            braking -= normal_acceleration * dt_s
            upper = np.minimum(upper, braking)
        return LinearVelocityConstraints(
            self.matrix,
            np.full(len(distance), -np.inf),
            upper,
            "igris_core_wrist_safe_set",
        )
