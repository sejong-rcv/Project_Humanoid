"""Check displacement, reset-safe velocity, and the distinction between stance and steps."""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("analysis", Path(__file__).parents[1]/"scripts/analyze_knee_validation.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_full_move_and_stop_with_no_foot_liftoff_is_not_small_step_walking():
    t = np.arange(1500)*.02
    moving = (t >= 5) & (t < 20)
    xy = np.column_stack((np.clip(t-5,0,15)*.05, np.zeros(len(t))))
    result = analysis.motion_metrics(t,np.full((len(t),2),.2),np.full(len(t),.94),xy,
                                     np.ones((len(t),2),bool),np.ones(len(t),bool),.05,[],moving*.05)
    assert np.isclose(result["forward_m"],.749)
    assert result["velocity_mae_m_s"] == result["stop_drift_m"] == 0
    assert result["touchdown_count"] == result["single_support_fraction"] == 0
    assert result["touchdown_span_p95_m"] is None
    assert result["both_knees_over_0_6_rad_fraction"] == 0
    assert analysis.recovery_time(t,np.ones(len(t),bool)) == 1.0
    # A gap must not count as continuous upright evidence.
    assert analysis.recovery_time(np.array([0.,.02,1.1]),np.ones(3,bool)) is None
    contact = np.ones((15,2),bool)
    contact[2:5,0] = False  # 60ms swing followed by stable contact
    contact[2:3,1] = False  # 20ms flicker
    assert analysis.qualified_touchdowns(np.arange(15)*.02,contact) == [(5,0)]
