"""Fixed-waist bimanual PyRoki inverse kinematics for IGRIS-C."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
import math
import time
from typing import Literal, Sequence

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import jaxls
import numpy as np
import pyroki as pk
import yourdfpy

from igris_pyroki.assets import (
    HAND_JOINT_NAMES,
    PACKAGE_PREFIX,
    description_root,
    load_default_pose,
)
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.collision_editor import CollisionEnvelope
from igris_pyroki.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES
from igris_pyroki.geometry import HandPoses, Pose, PoseDelta, UpperBodyPoses
from igris_pyroki.joint_map import IgrisJointMap
from igris_pyroki.result import IKResult, SolverDiagnostics
from igris_pyroki.solver_interfaces import BimanualSolver, RealtimeBimanualSolver


COLLISION_SPHERES = {
    "torso": {
        "centers": [[0.0, 0.0, 0.07], [0.0, 0.0, 0.18], [0.0, 0.0, 0.29]],
        "radii": [0.112, 0.112, 0.112],
    },
    "l_upper_arm": {
        "centers": [[0.0, 0.0, -0.11], [0.0, 0.0, -0.19]],
        "radii": [0.045, 0.045],
    },
    "l_forearm": {"centers": [[0.0, 0.0, -0.12]], "radii": [0.05]},
    # RCV-hand +X is the palm normal; the fingers extend along +Z.
    "l_hand_root": {"centers": [[0.0, 0.0, 0.055]], "radii": [0.055]},
    "r_upper_arm": {
        "centers": [[0.0, 0.0, -0.11], [0.0, 0.0, -0.19]],
        "radii": [0.045, 0.045],
    },
    "r_forearm": {"centers": [[0.0, 0.0, -0.12]], "radii": [0.05]},
    "r_hand_root": {"centers": [[0.0, 0.0, 0.055]], "radii": [0.055]},
    # Tight editable seeds for hand contact with the pelvis/outer hip shell.
    # Thighs and the rest of the legs intentionally stay outside this model.
    "pelvis": {
        "centers": [
            [-0.025, 0.05, -0.01],
            [-0.025, -0.05, -0.01],
            [-0.12, 0.05, -0.055],
            [-0.12, -0.05, -0.055],
            [-0.03, 0.035, -0.125],
            [-0.03, -0.035, -0.125],
        ],
        "radii": [0.042, 0.042, 0.042, 0.042, 0.04, 0.04],
    },
    "l_hip_frame": {"centers": [[0.004, 0.0, 0.0]], "radii": [0.05]},
    "r_hip_frame": {"centers": [[0.004, 0.0, 0.0]], "radii": [0.05]},
    "l_hip_bracket": {
        "centers": [
            [-0.052, 0.01, -0.018],
            [0.018, 0.01, -0.018],
            [-0.015, 0.01, -0.055],
        ],
        "radii": [0.048, 0.048, 0.035],
    },
    "r_hip_bracket": {
        "centers": [
            [-0.052, -0.01, -0.018],
            [0.018, -0.01, -0.018],
            [-0.015, -0.01, -0.055],
        ],
        "radii": [0.048, 0.048, 0.035],
    },
}

_BODY_COLLISION_LINKS = (
    "torso",
    "pelvis",
    "l_hip_frame",
    "l_hip_bracket",
    "r_hip_frame",
    "r_hip_bracket",
)

COLLISION_IGNORE_PAIRS = (
    ("l_upper_arm", "l_forearm"),
    ("r_upper_arm", "r_forearm"),
    ("l_forearm", "l_hand_root"),
    ("r_forearm", "r_hand_root"),
) + tuple(combinations(_BODY_COLLISION_LINKS, 2))


@dataclass(frozen=True)
class CollisionPathCheck:
    """Clearance result for a sampled joint-space segment."""

    collision_free: bool
    min_collision_distance_m: float
    checked_samples: int
    first_blocked_fraction: float | None
    last_safe_configuration: RobotConfiguration


@jdc.pytree_dataclass
class SolverConfig:
    position_weight: jdc.Static[float] = 50.0
    orientation_weight: jdc.Static[float] = 10.0
    arm_rest_weight: jdc.Static[float] = 0.15
    fixed_joint_weight: jdc.Static[float] = 1000.0
    collision_margin_m: jdc.Static[float] = 0.005
    collision_weight: jdc.Static[float] = 2.0
    elbow_outward_weight: jdc.Static[float] = 10.0
    # Only the elbow-detour optimizer; direct and realtime budgets are unchanged.
    elbow_max_iterations: jdc.Static[int] = 100
    max_position_error_m: jdc.Static[float] = 0.008
    max_orientation_error_rad: jdc.Static[float] = 0.08


@jdc.pytree_dataclass
class RealtimeBimanualSolverConfig(SolverConfig):
    """Static iteration budget for latency-bounded arm-only IK."""

    max_iterations: jdc.Static[int] = 3


def load_pyroki_urdf(*, load_meshes: bool = False) -> yourdfpy.URDF:
    """Load the packaged RCV URDF for kinematics or visual rendering."""
    with description_root() as package_root:
        path = package_root / "urdf" / "igris_c_rcv_hand_pelvis.urdf"

        def filename_handler(fname: str) -> str:
            if fname.startswith(PACKAGE_PREFIX):
                return str(package_root / fname.removeprefix(PACKAGE_PREFIX))
            return yourdfpy.filename_handler_magic(fname, dir=path.parent)

        options: dict[str, object] = {
            "filename_handler": filename_handler,
            "load_meshes": load_meshes,
            "load_collision_meshes": False,
        }
        if load_meshes:
            options["build_scene_graph"] = True
        urdf = yourdfpy.URDF.load(path, **options)

    for name in ("l_hand_dof_joint_dip", "r_hand_dof_joint_dip"):
        joint = urdf.joint_map[name]
        joint.type = "revolute"
        joint.limit = yourdfpy.Limit(
            effort=10.0,
            velocity=1.0,
            lower=-math.pi,
            upper=math.pi,
        )
    return urdf


def _collision_model(
    urdf: yourdfpy.URDF,
    spheres: dict[str, dict[str, list]] | None = None,
) -> pk.collision.RobotCollision:
    return pk.collision.RobotCollision.from_sphere_decomposition(
        COLLISION_SPHERES if spheres is None else spheres,
        urdf,
        user_ignore_pairs=COLLISION_IGNORE_PAIRS,
    )


@jdc.jit
def _batch_collision_minima(
    robot: pk.Robot,
    collision: pk.collision.RobotCollision,
    q: jax.Array,
) -> jax.Array:
    def minimum(row):
        distances = collision.compute_self_collision_distance(robot, row)
        return jnp.min(distances, initial=jnp.inf)

    return jax.vmap(minimum)(q)


@jdc.jit
def _solve_jax(
    robot: pk.Robot,
    collision: pk.collision.RobotCollision,
    target_wxyz: jax.Array,
    target_position: jax.Array,
    target_link_indices: jax.Array,
    rest_pose: jax.Array,
    rest_weights: jax.Array,
    config: SolverConfig,
    initial_pose: jax.Array | None = None,
) -> jax.Array:
    JointVar = robot.joint_var_cls
    joint_var = JointVar(0)
    target_pose = jaxlie.SE3.from_rotation_and_translation(
        jaxlie.SO3(target_wxyz), target_position
    )
    costs = [
        pk.costs.pose_cost_analytic_jac(
            jax.tree.map(lambda value: value[None], robot),
            JointVar(jnp.zeros(target_pose.get_batch_axes(), dtype=jnp.int32)),
            target_pose,
            target_link_indices,
            pos_weight=config.position_weight,
            ori_weight=config.orientation_weight,
        ),
        pk.costs.rest_cost(joint_var, rest_pose=rest_pose, weight=rest_weights),
        pk.costs.limit_constraint(robot, joint_var),
        pk.costs.self_collision_cost(
            robot,
            collision,
            joint_var,
            margin=config.collision_margin_m,
            weight=config.collision_weight,
        ),
    ]
    solution = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[joint_var])
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make([joint_var.with_value(
                rest_pose if initial_pose is None else initial_pose)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
        )
    )
    return solution[joint_var]


def _elbow_outward_residual(
    values,
    robot,
    joint_var,
    elbow_link_indices,
    target_outward_coordinates,
    weight,
    projection_axes=None,
):
    joint_cfg = values[joint_var]
    positions = robot.forward_kinematics(joint_cfg)[elbow_link_indices, 4:]
    if projection_axes is None:
        outward_axes = jnp.asarray([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
        actual = jnp.sum(positions * outward_axes, axis=-1)
    else:
        actual = jnp.sum(positions[:, None, :] * projection_axes, axis=-1)
    return ((actual - target_outward_coordinates) * weight).flatten()


_elbow_outward_cost = jaxls.Cost.factory(
    _elbow_outward_residual,
    name="elbow_outward_residual",
)


@jdc.jit
def _solve_elbow_outward_jax(
    robot: pk.Robot,
    collision: pk.collision.RobotCollision,
    target_wxyz: jax.Array,
    target_position: jax.Array,
    target_link_indices: jax.Array,
    elbow_link_indices: jax.Array,
    target_outward_coordinates: jax.Array,
    rest_pose: jax.Array,
    rest_weights: jax.Array,
    config: SolverConfig,
    projection_axes=None,
) -> jax.Array:
    JointVar = robot.joint_var_cls
    joint_var = JointVar(0)
    target_pose = jaxlie.SE3.from_rotation_and_translation(
        jaxlie.SO3(target_wxyz), target_position
    )
    costs = [
        pk.costs.pose_cost_analytic_jac(
            jax.tree.map(lambda value: value[None], robot),
            JointVar(jnp.zeros(target_pose.get_batch_axes(), dtype=jnp.int32)),
            target_pose,
            target_link_indices,
            pos_weight=config.position_weight,
            ori_weight=config.orientation_weight,
        ),
        _elbow_outward_cost(
            robot,
            joint_var,
            elbow_link_indices,
            target_outward_coordinates,
            config.elbow_outward_weight,
            projection_axes,
        ),
        pk.costs.rest_cost(joint_var, rest_pose=rest_pose, weight=rest_weights),
        pk.costs.limit_constraint(robot, joint_var),
        pk.costs.self_collision_cost(
            robot,
            collision,
            joint_var,
            margin=config.collision_margin_m,
            weight=config.collision_weight,
        ),
    ]
    solution = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[joint_var])
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make([joint_var.with_value(rest_pose)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
            termination=jaxls.TerminationConfig(max_iterations=config.elbow_max_iterations),
        )
    )
    return solution[joint_var]


@jdc.jit
def _solve_realtime_bimanual_jax(
    robot: pk.Robot,
    collision: pk.collision.RobotCollision,
    target_wxyz: jax.Array,
    target_position: jax.Array,
    target_link_indices: jax.Array,
    rest_pose: jax.Array,
    rest_weights: jax.Array,
    joint_mask: jax.Array,
    config: RealtimeBimanualSolverConfig,
) -> jax.Array:
    JointVar = robot.joint_var_cls
    joint_var = JointVar(0)
    target_pose = jaxlie.SE3.from_rotation_and_translation(
        jaxlie.SO3(target_wxyz), target_position
    )
    batched_joint_mask = jnp.broadcast_to(
        joint_mask,
        target_pose.get_batch_axes() + joint_mask.shape,
    )
    costs = [
        pk.costs.pose_cost_analytic_jac(
            jax.tree.map(lambda value: value[None], robot),
            JointVar(jnp.zeros(target_pose.get_batch_axes(), dtype=jnp.int32)),
            target_pose,
            target_link_indices,
            pos_weight=config.position_weight,
            ori_weight=config.orientation_weight,
            joint_mask=batched_joint_mask,
        ),
        pk.costs.rest_cost(joint_var, rest_pose=rest_pose, weight=rest_weights),
        pk.costs.limit_constraint(robot, joint_var),
        pk.costs.self_collision_cost(
            robot,
            collision,
            joint_var,
            margin=config.collision_margin_m,
            weight=config.collision_weight,
        ),
    ]
    solution = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[joint_var])
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make([joint_var.with_value(rest_pose)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
            termination=jaxls.TerminationConfig(
                max_iterations=config.max_iterations,
                gradient_tolerance_start_step=min(3, config.max_iterations),
            ),
        )
    )
    return solution[joint_var]


def _configuration(
    value: RobotConfiguration | Sequence[float],
) -> RobotConfiguration:
    return value if isinstance(value, RobotConfiguration) else RobotConfiguration.from_sdk(value)


class BimanualIK:
    """Static-shape two-hand solver that changes only the 14 arm joints."""

    def __init__(self, config: SolverConfig = SolverConfig()) -> None:
        self.config = config
        self.urdf = load_pyroki_urdf()
        q_default_sdk = load_default_pose().q_sdk
        initial_names = tuple(
            joint.name
            for joint in self.urdf.robot.joints
            if joint.type not in ("fixed", "floating", "planar")
            and joint.mimic is None
        )
        self.mapping = IgrisJointMap.from_pyroki_names(initial_names)
        q_default = self.mapping.sdk_to_pyroki(q_default_sdk)
        self.robot = pk.Robot.from_urdf(self.urdf, default_joint_cfg=q_default)
        self.mapping = IgrisJointMap.from_pyroki_names(
            self.robot.joints.actuated_names
        )
        q_default = self.mapping.sdk_to_pyroki(q_default_sdk)
        self.robot = pk.Robot.from_urdf(self.urdf, default_joint_cfg=q_default)
        self._collision_spheres = CollisionEnvelope.from_pyroki(
            COLLISION_SPHERES
        ).to_pyroki()
        self.collision = _collision_model(self.urdf, self._collision_spheres)
        self._collision_primitives = None
        self._target_indices = np.asarray(
            [
                self.robot.links.names.index("l_hand_root"),
                self.robot.links.names.index("r_hand_root"),
            ],
            dtype=np.int32,
        )
        self._elbow_link_indices = np.asarray(
            [
                self.robot.links.names.index("l_elbow_bracket"),
                self.robot.links.names.index("r_elbow_bracket"),
            ],
            dtype=np.int32,
        )
        self._torso_index = self.robot.links.names.index("torso")
        self._arm_pyroki_indices = self.mapping.sdk_to_pyroki_indices[
            ARM_SDK_INDICES
        ]
        rest_weights = np.full(
            len(self.mapping.pyroki_joint_names), config.fixed_joint_weight
        )
        rest_weights[self._arm_pyroki_indices] = config.arm_rest_weight
        self._rest_weights = rest_weights
        self._last_q = q_default.copy()
        self.sdk_limits = self._sdk_limits()

    def _sdk_limits(self) -> tuple[np.ndarray, np.ndarray]:
        lower_pyroki = np.asarray(self.robot.joints.lower_limits)
        upper_pyroki = np.asarray(self.robot.joints.upper_limits)
        lower = lower_pyroki[self.mapping.sdk_to_pyroki_indices].copy()
        upper = upper_pyroki[self.mapping.sdk_to_pyroki_indices].copy()
        lower.setflags(write=False)
        upper.setflags(write=False)
        return lower, upper

    @staticmethod
    def default_configuration() -> RobotConfiguration:
        return load_default_pose()

    def reset(
        self,
        q_sdk: RobotConfiguration | Sequence[float] | None = None,
    ) -> None:
        """Reset the temporal arm warm start to a measured configuration."""

        configuration = (
            self.default_configuration() if q_sdk is None else _configuration(q_sdk)
        )
        self._last_q = self.mapping.sdk_to_pyroki(configuration.q_sdk)

    def to_pyroki(
        self, q_sdk: RobotConfiguration | Sequence[float]
    ) -> np.ndarray:
        return self.mapping.sdk_to_pyroki(_configuration(q_sdk).q_sdk)

    def warmup(self, q_sdk: RobotConfiguration | Sequence[float]) -> None:
        configuration = _configuration(q_sdk)
        hands = self.forward(configuration)
        self.solve(configuration, hands.left, hands.right)
        self._minimum_collision_distances_batch(
            np.tile(configuration.q_sdk, (32, 1))
        )

    def forward(
        self, q_sdk: RobotConfiguration | Sequence[float]
    ) -> HandPoses:
        q = self.to_pyroki(q_sdk)
        fk = np.asarray(self.robot.forward_kinematics(jnp.asarray(q)))
        poses = [
            Pose(position=fk[index, 4:], wxyz=fk[index, :4])
            for index in self._target_indices
        ]
        return HandPoses(left=poses[0], right=poses[1])

    def forward_upper_body(
        self,
        q_sdk: RobotConfiguration | Sequence[float],
    ) -> UpperBodyPoses:
        q = self.to_pyroki(q_sdk)
        fk = np.asarray(self.robot.forward_kinematics(jnp.asarray(q)))
        torso = Pose(
            position=fk[self._torso_index, 4:],
            wxyz=fk[self._torso_index, :4],
        )
        hands = tuple(
            Pose(position=fk[index, 4:], wxyz=fk[index, :4])
            for index in self._target_indices
        )
        return UpperBodyPoses(torso=torso, left=hands[0], right=hands[1])

    def elbow_outward_coordinates(
        self,
        q_sdk: RobotConfiguration | Sequence[float],
    ) -> np.ndarray:
        """Return positive-outward elbow coordinates for left and right arms."""

        q = self.to_pyroki(q_sdk)
        fk = np.asarray(self.robot.forward_kinematics(jnp.asarray(q)))
        positions = fk[self._elbow_link_indices, 4:]
        return np.asarray([positions[0, 1], -positions[1, 1]])

    def minimum_self_collision_distance(
        self,
        q_sdk: RobotConfiguration | Sequence[float],
    ) -> float:
        """Return minimum signed clearance using the active collision geometry."""

        distances = np.asarray(
            self.collision.compute_self_collision_distance(
                self.robot,
                jnp.asarray(self.to_pyroki(q_sdk)),
            )
        )
        return float(np.min(distances)) if distances.size else math.inf

    def _minimum_collision_distances_batch(self, q_sdk: np.ndarray) -> np.ndarray:
        """Evaluate a fixed-size path chunk; the active geometry is an input."""

        q = np.stack([self.to_pyroki(row) for row in q_sdk])
        return np.asarray(_batch_collision_minima(
            self.robot, self.collision, jnp.asarray(q)
        ))

    @property
    def collision_spheres(self) -> dict[str, dict[str, list]]:
        """Return a detached copy of the active sphere decomposition."""

        return deepcopy(self._collision_spheres)

    def replace_collision_spheres(
        self,
        decomposition: dict[str, dict[str, list]],
    ) -> None:
        """Validate and activate an edited sphere decomposition."""

        validated = CollisionEnvelope.from_pyroki(decomposition).to_pyroki()
        collision = self._make_collision(validated, self._collision_primitives)
        self._collision_spheres = validated
        self.collision = collision

    @property
    def collision_primitives(self):
        """Detached opt-in overrides; None means the original sphere model."""
        return deepcopy(self._collision_primitives)

    def _make_collision(self, spheres, primitives):
        if primitives is None:
            return _collision_model(self.urdf, spheres)
        from igris_pyroki.primitive_collision import build_mixed_collision
        return build_mixed_collision(self.urdf, self.robot.links.names, spheres,
                                     primitives, COLLISION_IGNORE_PAIRS)

    def replace_collision_primitives(self, primitives):
        """Replace torso/upper-arm spheres by native primitives, or restore with None."""
        copied = deepcopy(primitives)
        collision = self._make_collision(self._collision_spheres, copied)
        self._collision_primitives = copied
        self.collision = collision

    def check_self_collision_path(
        self,
        start_q_sdk: RobotConfiguration | Sequence[float],
        end_q_sdk: RobotConfiguration | Sequence[float],
        *,
        max_joint_step_rad: float = math.radians(0.5),
        clearance_m: float | None = None,
    ) -> CollisionPathCheck:
        """Sample a joint segment and stop at the first clearance violation."""

        step = float(max_joint_step_rad)
        clearance = (
            self.config.collision_margin_m
            if clearance_m is None
            else float(clearance_m)
        )
        if not math.isfinite(step) or step <= 0.0:
            raise ValueError("max_joint_step_rad must be finite and positive")
        if not math.isfinite(clearance) or clearance < 0.0:
            raise ValueError("clearance_m must be finite and non-negative")
        start = _configuration(start_q_sdk)
        end = _configuration(end_q_sdk)
        delta = end.q_sdk - start.q_sdk
        segment_count = max(1, int(math.ceil(np.max(np.abs(delta)) / step)))
        last_safe = start
        min_distance = math.inf
        # Fixed chunks avoid recompilation for every path length. Padding is
        # never counted; results after the first violation are never reported.
        for base in range(0, segment_count + 1, 32):
            indices = np.arange(base, min(base + 32, segment_count + 1))
            rows = start.q_sdk + (indices / segment_count)[:, None] * delta
            padded = np.concatenate((rows, np.repeat(rows[-1:], 32-len(rows), axis=0)))
            distances = self._minimum_collision_distances_batch(padded)[:len(rows)]
            for index, row, distance in zip(indices, rows, distances):
                configuration = RobotConfiguration.from_sdk(row)
                distance = float(distance)
                # Preserve the scalar threshold decision near float32 rounding
                # boundaries; do not relax the configured clearance.
                if abs(distance - clearance) < 1e-6:
                    distance = self.minimum_self_collision_distance(configuration)
                if not math.isfinite(distance) and distance != math.inf:
                    raise ValueError("non-finite collision distance")
                min_distance = min(min_distance, distance)
                if distance < clearance:
                    return CollisionPathCheck(
                        collision_free=False,
                        min_collision_distance_m=min_distance,
                        checked_samples=int(index) + 1,
                        first_blocked_fraction=float(index / segment_count),
                        last_safe_configuration=last_safe,
                    )
                last_safe = configuration
        return CollisionPathCheck(
            collision_free=True,
            min_collision_distance_m=min_distance,
            checked_samples=segment_count + 1,
            first_blocked_fraction=None,
            last_safe_configuration=last_safe,
        )

    def _optimize(
        self,
        *,
        target_wxyz: jax.Array,
        target_position: jax.Array,
        rest: jax.Array,
    ) -> jax.Array:
        return _solve_jax(
            self.robot,
            self.collision,
            target_wxyz,
            target_position,
            jnp.asarray(self._target_indices),
            rest,
            jnp.asarray(self._rest_weights),
            self.config,
        )

    @staticmethod
    def _orientation_error(left: np.ndarray, right: np.ndarray) -> float:
        dot = float(np.clip(abs(np.dot(left, right)), -1.0, 1.0))
        return 2.0 * math.acos(dot)

    def solve(
        self,
        q_sdk: RobotConfiguration | Sequence[float],
        left: Pose,
        right: Pose,
    ) -> IKResult:
        if not isinstance(left, Pose) or not isinstance(right, Pose):
            raise ValueError("left and right targets must be Pose values")
        started = time.perf_counter()
        configuration = _configuration(q_sdk)
        q_seed = self.mapping.sdk_to_pyroki(configuration.q_sdk)
        rest = q_seed.copy()
        rest[self._arm_pyroki_indices] = self._last_q[self._arm_pyroki_indices]
        q_solved = np.array(
            self._optimize(
                target_wxyz=jnp.asarray(np.stack((left.wxyz, right.wxyz))),
                target_position=jnp.asarray(
                    np.stack((left.position, right.position))
                ),
                rest=jnp.asarray(rest),
            ),
            dtype=np.float64,
            copy=True,
        )
        return self._build_result(
            configuration=configuration,
            q_seed=q_seed,
            q_solved=q_solved,
            left=left,
            right=right,
            started=started,
        )

    def solve_with_elbow_outward_targets(
        self,
        q_sdk: RobotConfiguration | Sequence[float],
        left: Pose,
        right: Pose,
        target_outward_coordinates: Sequence[float],
    ) -> IKResult:
        """Preserve both hand poses while biasing the elbow links outward."""

        if not isinstance(left, Pose) or not isinstance(right, Pose):
            raise ValueError("left and right targets must be Pose values")
        target_outward = np.asarray(target_outward_coordinates, dtype=np.float64)
        if target_outward.shape != (2,) or not np.all(np.isfinite(target_outward)):
            raise ValueError(
                "target_outward_coordinates must contain two finite values"
            )
        started = time.perf_counter()
        configuration = _configuration(q_sdk)
        q_seed = self.mapping.sdk_to_pyroki(configuration.q_sdk)
        rest = q_seed.copy()
        rest[self._arm_pyroki_indices] = self._last_q[self._arm_pyroki_indices]
        q_solved = np.array(
            _solve_elbow_outward_jax(
                self.robot,
                self.collision,
                jnp.asarray(np.stack((left.wxyz, right.wxyz))),
                jnp.asarray(np.stack((left.position, right.position))),
                jnp.asarray(self._target_indices),
                jnp.asarray(self._elbow_link_indices),
                jnp.asarray(target_outward),
                jnp.asarray(rest),
                jnp.asarray(self._rest_weights),
                self.config,
            ),
            dtype=np.float64,
            copy=True,
        )
        return self._build_result(
            configuration=configuration,
            q_seed=q_seed,
            q_solved=q_solved,
            left=left,
            right=right,
            started=started,
        )

    def _build_result(
        self,
        *,
        configuration: RobotConfiguration,
        q_seed: np.ndarray,
        q_solved: np.ndarray,
        left: Pose,
        right: Pose,
        started: float,
    ) -> IKResult:
        q_solved[self.mapping.sdk_to_pyroki_indices[FIXED_SDK_INDICES]] = q_seed[
            self.mapping.sdk_to_pyroki_indices[FIXED_SDK_INDICES]
        ]
        q_solved[self.mapping.hand_to_pyroki_indices] = 0.0
        q_out = self.mapping.pyroki_to_sdk(
            q_solved, fixed_sdk=configuration.q_sdk
        )
        lower, upper = self.sdk_limits
        q_out[ARM_SDK_INDICES] = np.clip(
            q_out[ARM_SDK_INDICES],
            lower[ARM_SDK_INDICES],
            upper[ARM_SDK_INDICES],
        )
        q_solved = self.mapping.sdk_to_pyroki(q_out)

        fk = np.asarray(self.robot.forward_kinematics(jnp.asarray(q_solved)))
        actual = [
            Pose(position=fk[index, 4:], wxyz=fk[index, :4])
            for index in self._target_indices
        ]
        position_errors = (
            float(np.linalg.norm(actual[0].position - left.position)),
            float(np.linalg.norm(actual[1].position - right.position)),
        )
        orientation_errors = (
            self._orientation_error(actual[0].wxyz, left.wxyz),
            self._orientation_error(actual[1].wxyz, right.wxyz),
        )
        distances = np.asarray(
            self.collision.compute_self_collision_distance(
                self.robot, jnp.asarray(q_solved)
            )
        )
        min_distance = float(np.min(distances)) if distances.size else math.inf
        collision_free = min_distance >= -1e-5
        reasons: list[str] = []
        if max(position_errors) > self.config.max_position_error_m:
            reasons.append("position_residual")
        if max(orientation_errors) > self.config.max_orientation_error_rad:
            reasons.append("orientation_residual")
        if not collision_free:
            reasons.append("self_collision")
        if not reasons:
            self._last_q = q_solved.copy()
        diagnostics = SolverDiagnostics(
            solve_time_s=time.perf_counter() - started,
            left_position_error_m=position_errors[0],
            right_position_error_m=position_errors[1],
            left_orientation_error_rad=orientation_errors[0],
            right_orientation_error_rad=orientation_errors[1],
            min_collision_distance_m=min_distance,
        )
        return IKResult(
            configuration=RobotConfiguration.from_sdk(q_out),
            success=not reasons,
            collision_free=collision_free,
            reasons=tuple(reasons),
            diagnostics=diagnostics,
        )

    def solve_delta(
        self,
        q_sdk: RobotConfiguration | Sequence[float],
        left_delta: PoseDelta,
        right_delta: PoseDelta,
        *,
        reference: Literal["current", "default"],
    ) -> IKResult:
        if not isinstance(left_delta, PoseDelta) or not isinstance(right_delta, PoseDelta):
            raise ValueError("left_delta and right_delta must be PoseDelta values")
        configuration = _configuration(q_sdk)
        if reference == "current":
            base = self.forward(configuration)
        elif reference == "default":
            base = self.forward(self.default_configuration())
        else:
            raise ValueError("reference must be 'current' or 'default'")
        return self.solve(
            configuration,
            left_delta.apply(base.left),
            right_delta.apply(base.right),
        )


class RealtimeBimanualIK(BimanualIK):
    """Bounded arm-only solver for latest-only realtime tracker input."""

    def __init__(
        self,
        config: RealtimeBimanualSolverConfig = RealtimeBimanualSolverConfig(),
    ) -> None:
        if (
            isinstance(config.max_iterations, bool)
            or not isinstance(config.max_iterations, int)
            or config.max_iterations <= 0
        ):
            raise ValueError("max_iterations must be a positive integer")
        super().__init__(config)
        self.config = config
        self._arm_mask = np.zeros(
            len(self.mapping.pyroki_joint_names), dtype=np.float64
        )
        self._arm_mask[self._arm_pyroki_indices] = 1.0

    def _optimize(
        self,
        *,
        target_wxyz: jax.Array,
        target_position: jax.Array,
        rest: jax.Array,
    ) -> jax.Array:
        return _solve_realtime_bimanual_jax(
            self.robot,
            self.collision,
            target_wxyz,
            target_position,
            jnp.asarray(self._target_indices),
            rest,
            jnp.asarray(self._rest_weights),
            jnp.asarray(self._arm_mask),
            self.config,
        )


# Register without forcing algorithm consumers to import JAX.
BimanualSolver.register(BimanualIK)
RealtimeBimanualSolver.register(RealtimeBimanualIK)
