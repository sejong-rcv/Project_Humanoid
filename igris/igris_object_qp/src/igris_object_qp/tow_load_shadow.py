"""Offline scalar reference-increment assessment. No command authority.

``kp * delta`` is a nominal direction proxy, never a torque prediction. This
module deliberately has no imports from the package's live-control stack.
"""

from dataclasses import dataclass
import math


SERIAL_INDICES = frozenset((*range(15, 20), *range(22, 27)))
COUPLED_INDICES = frozenset((20, 21, 27, 28))


def finite(value):
    """Only numeric, finite scalars; missing values are not zero."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class ExploratoryBand:
    onset: float
    full: float

    def __post_init__(self):
        if not (finite(self.onset) and finite(self.full)
                and 0 <= self.onset < self.full):
            raise ValueError("exploratory band requires finite 0 <= onset < full")


@dataclass(frozen=True)
class IncrementAssessment:
    candidate_delta: float | None
    proposed_delta: float | None
    proposed_reference: float | None
    scale: float | None
    reason: str
    eligible: bool
    unknown: bool
    nominal_delta_tau_direction_proxy: float | None
    observed_abs_tau: float | None
    load_observation: str


def assess_increment(
    q_previous_reference, q_candidate, q_measured, tau_est, kp, *,
    band: ExploratoryBand, state_age_s=None, max_state_age_s=None,
    valid=True, coupling="unknown", axis_index=None, mode="unknown",
    invalid_reason=None,
):
    """Assess one independent recorded interval, retaining its support reference.

    Freshness and coupling must be supplied explicitly. Accepted modes are
    ``tow3`` (caller evidence) and ``assumed_tow3_command_review`` (assumption).
    Unassessed finite candidates pass through, but are never called safe.
    Crossing either the position-error sign or the nominal torque-zero boundary
    is ambiguous; neither is treated as demonstrated unloading.
    """
    if not isinstance(band, ExploratoryBand):
        raise ValueError("an explicit ExploratoryBand is required")
    refs_valid = finite(q_previous_reference) and finite(q_candidate)
    delta = q_candidate - q_previous_reference if refs_valid else None
    if not finite(delta):
        delta = None
    observed = abs(tau_est) if finite(tau_est) else None
    high = observed is not None and observed > band.onset
    observation = ("unknown_load" if observed is None else
                   "high_load_hold_not_relieved" if high and delta == 0 else
                   "above_exploratory_onset" if high else
                   "at_or_below_exploratory_onset_not_a_safety_rating")
    proxy = None

    def result(reason, *, eligible=False, unknown=True, scale=1.0):
        proposed = q_candidate if finite(q_candidate) else None
        proposed_delta = delta
        if delta is not None:
            # Exact pass-through and exact hold; never reconstruct either from q.
            if delta == 0 or scale == 0:
                proposed = q_previous_reference
            elif scale != 1:
                proposed = q_previous_reference + scale * delta
            proposed_delta = scale * delta
        return IncrementAssessment(
            delta, proposed_delta, proposed, scale if delta is not None else None,
            reason, eligible, unknown, proxy, observed, observation,
        )

    if invalid_reason:
        return result(invalid_reason)
    if mode == "unknown" or mode is None:
        return result("mode_unknown")
    if mode not in ("tow3", "assumed_tow3_command_review"):
        return result("non_tow_mode_not_assessed", unknown=False)
    if axis_index in COUPLED_INDICES or coupling == "coupled_pjs":
        return result("coupled_pjs_unassessed")
    if coupling != "serial_provisional" or axis_index not in SERIAL_INDICES:
        return result("direction_mapping_unassessed")
    if valid is not True:
        return result("invalid_or_unknown_validity")
    if not (finite(state_age_s) and finite(max_state_age_s)
            and state_age_s >= 0 and max_state_age_s > 0):
        return result("invalid_or_missing_freshness")
    if state_age_s > max_state_age_s:
        return result("stale_state")
    if delta is None or not all(finite(v) for v in (q_measured, tau_est, kp)):
        return result("invalid_or_missing_scalar")
    if kp <= 0:
        return result("nonpositive_gain_unassessed")
    if delta == 0:
        return result("high_load_hold_not_relieved" if high else "constant_reference",
                      eligible=True, unknown=False)
    if not high:
        return result("below_or_at_exploratory_onset", eligible=True, unknown=False)

    proxy = kp * delta
    previous_error = q_previous_reference - q_measured
    candidate_error = q_candidate - q_measured
    if not all(finite(v) for v in (proxy, previous_error, candidate_error)):
        proxy = None
        return result("nonfinite_direction_proxy")
    if proxy == 0:
        return result("direction_proxy_underflow")
    if previous_error == 0 or (previous_error > 0) != (tau_est > 0):
        return result("torque_error_sign_unassessed")
    if candidate_error == 0 or (candidate_error > 0) != (previous_error > 0):
        return result("ambiguous_sign_crossing")
    worsening = (proxy > 0) == (tau_est > 0)
    if not worsening:
        # A large opposing step may overshoot: this guard is not a prediction.
        if abs(proxy) >= observed:
            return result("ambiguous_nominal_zero_crossing")
        return result("same_sign_unloading_proxy", eligible=True, unknown=False)
    scale = max(0.0, (band.full - observed) / (band.full - band.onset))
    return result("excessive_load_worsening_blocked" if scale == 0 else
                  "excessive_load_worsening_attenuated",
                  eligible=True, unknown=False, scale=scale)
