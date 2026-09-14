"""Fast IK with checked precise fallback; optional GPU speculative path batches."""
from collections import defaultdict
from dataclasses import fields
import time
import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.solver import (BimanualIK, SolverConfig, RealtimeBimanualSolverConfig,
                                _solve_realtime_bimanual_jax)


@jdc.jit
def _predict_paths(robot, collision, starts, wxyz, xyz, links, weights, mask, config):
    """Time is sequential; independent path lanes are vmapped on the device."""
    def step(rests, goals):
        raw = jax.vmap(lambda r,w,p: _solve_realtime_bimanual_jax(
            robot, collision, w, p, links, r, weights, mask, config))(
                rests, goals[0], goals[1])
        q = jnp.where(mask != 0,
            jnp.clip(raw, robot.joints.lower_limits, robot.joints.upper_limits), starts)
        return q, q
    return jax.lax.scan(step, starts, (wxyz, xyz))[1]


class FastCarryIK:
    """Adapter owned by one offline worker. Never accepts a path itself.

    BoxSkillSession requests the precise fallback if the fast endpoint OR any
    connecting-path gate fails. Speculative cache keys include exact start and
    hand targets, so a precise retry invalidates downstream predictions.
    """
    def __init__(self, precise, *, iterations=3, batch_device=None):
        self.precise = precise
        self.cpu = jax.devices('cpu')[0]
        self.device = batch_device
        self.fast_config = RealtimeBimanualSolverConfig(
            **{f.name:getattr(precise.config,f.name) for f in fields(SolverConfig)},
            max_iterations=iterations)
        self.mask = np.zeros(len(precise.mapping.pyroki_joint_names))
        self.mask[precise._arm_pyroki_indices] = 1.
        self.stats = defaultdict(float)
        self.cache = {}
        self.batch_ik = None
        if batch_device is not None:
            with jax.default_device(batch_device):
                self.batch_ik = BimanualIK(precise.config)
                self.batch_ik.replace_collision_spheres(precise.collision_spheres)
                self.batch_ik.replace_collision_primitives(precise.collision_primitives)

    def __getattr__(self, name):
        return getattr(self.precise, name)

    @staticmethod
    def _key(q, left, right):
        return b''.join(np.asarray(x,dtype=np.float64).tobytes() for x in
                       (q.q_sdk,left.wxyz,left.position,right.wxyz,right.position))

    def begin_search(self):
        self.stats.clear()
        self.cache.clear()
        if self.batch_ik is not None:
            with jax.default_device(self.device):
                if self.batch_ik.collision_spheres != self.precise.collision_spheres:
                    self.batch_ik.replace_collision_spheres(self.precise.collision_spheres)
                if self.batch_ik.collision_primitives != self.precise.collision_primitives:
                    self.batch_ik.replace_collision_primitives(self.precise.collision_primitives)

    def warmup(self, q):
        hands = self.forward(q)
        self.precise.warmup(q)
        next(self.solve_candidates(q,hands.left,hands.right))
        if self.batch_ik is not None:
            self.prepare_paths([(q,[hands])])
        self.begin_search()

    def solve_candidates(self, q, left, right):
        started = time.perf_counter()
        key = self._key(q,left,right)
        raw = self.cache.get(key)
        with jax.default_device(self.cpu):
            rest = self.precise.to_pyroki(q)
            if raw is None:
                self.stats['fast_scalar_calls'] += 1
                raw = np.asarray(_solve_realtime_bimanual_jax(
                    self.precise.robot, self.precise.collision,
                    jnp.asarray(np.stack((left.wxyz,right.wxyz))),
                    jnp.asarray(np.stack((left.position,right.position))),
                    jnp.asarray(self.precise._target_indices), jnp.asarray(rest),
                    jnp.asarray(self.precise._rest_weights), jnp.asarray(self.mask), self.fast_config))
            else:
                self.stats['cache_hits'] += 1
            first = None
            if np.shape(raw) == rest.shape and np.isfinite(raw).all():
                first = self.precise._build_result(configuration=q, q_seed=rest,
                    q_solved=np.array(raw,dtype=np.float64,copy=True), left=left,right=right,started=started)
            else:
                self.stats['invalid_fast_predictions'] += 1
        self.stats['fast_and_validation_s'] += time.perf_counter()-started
        if first is not None:
            yield first
        # The generator resumes only when the caller rejected the first result.
        self.stats['precise_calls'] += 1
        started = time.perf_counter()
        with jax.default_device(self.cpu):
            self.precise.reset(q)
            result = self.precise.solve(q,left,right)
        self.stats['precise_s'] += time.perf_counter()-started
        yield result

    def prepare_paths(self, requests):
        if self.batch_ik is None or not requests:
            return
        self.cache.clear()
        # Fixed 8 lanes x 8 time steps avoid shape-dependent recompilation.
        # Longer paths simply use scalar fast/precise IK, without truncating them.
        requests = [(q,h) for q,h in requests if 0 < len(h) <= 8]
        for offset in range(0,len(requests),8):
            batch = requests[offset:offset+8]
            count = len(batch)
            batch = batch+[batch[-1]]*(8-count)
            starts = np.stack([self.to_pyroki(q) for q,_ in batch])
            padded = [h+[h[-1]]*(8-len(h)) for _,h in batch]
            w = np.asarray([[[h[t].left.wxyz,h[t].right.wxyz] for h in padded] for t in range(8)])
            p = np.asarray([[[h[t].left.position,h[t].right.position] for h in padded] for t in range(8)])
            started = time.perf_counter()
            with jax.default_device(self.device):
                out = np.asarray(_predict_paths(self.batch_ik.robot,self.batch_ik.collision,
                    jnp.asarray(starts),jnp.asarray(w),jnp.asarray(p),
                    jnp.asarray(self._target_indices),jnp.asarray(self._rest_weights),
                    jnp.asarray(self.mask),self.fast_config))
            self.stats['batch_s'] += time.perf_counter()-started
            self.stats['batch_dispatches'] += 1
            self.stats['predicted_paths'] += count
            for lane,(q,hands) in enumerate(batch[:count]):
                previous = q
                for t,h in enumerate(hands):
                    row = np.array(out[t,lane],dtype=np.float64,copy=True)
                    if not np.isfinite(row).all():
                        self.stats['invalid_batch_predictions'] += 1
                        break
                    self.cache[self._key(previous,h.left,h.right)] = row
                    previous = RobotConfiguration(self.mapping.pyroki_to_sdk(row,fixed_sdk=q.q_sdk))
