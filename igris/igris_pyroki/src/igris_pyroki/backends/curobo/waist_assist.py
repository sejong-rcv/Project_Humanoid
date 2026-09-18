"""Reach-dependent cuRobo waist assistance with IGRIS result records."""
import threading
import time

from igris_ik.waist_assist import WaistAssistConfig
from . import _types as convert
from .solver import HandIK


class WaistAssistedBimanualIK(HandIK):
    def __init__(self, config=None):
        from igris_ik.waist_assist import WaistAssistedBimanualIK as NativeIK
        self.native = NativeIK(config or WaistAssistConfig())
        self.config, self.sdk_limits = self.native.config, self.native.sdk_limits
        self._lock = threading.RLock()

    def solve(self, q_sdk, targets, *, palm_facing_weight=0.):
        started = time.perf_counter()
        with self._lock:
            raw = self.native.solve(convert.configuration(q_sdk), convert.hands(targets),
                                    palm_facing_weight=palm_facing_weight)
            raw = self._checked(raw)
            converted = convert.result(raw, self.minimum_self_collision_distance(raw.configuration))
            names = convert.CuroboWaistDiagnostics.__dataclass_fields__
            values = {n: getattr(raw.diagnostics, n) for n in names if n != "min_collision_distance_m"}
            values["min_collision_distance_m"] = converted.diagnostics.min_collision_distance_m
            values["solve_time_s"] = time.perf_counter()-started
            return convert.CuroboWaistResult(converted.configuration, converted.success, converted.collision_free,
                converted.reasons, convert.CuroboWaistDiagnostics(**values), converted.constraints_satisfied)
