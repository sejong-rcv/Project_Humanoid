import json
import numpy as np
from umi_verifier.types import EpisodeVerdict, TierResult
from umi_verifier.report import ReportWriter

def V(eid, passed, codes):
    return EpisodeVerdict(episode_id=eid, passed=passed, fail_codes=codes,
                          tiers=[TierResult(tier=0, passed=passed, fail_codes=codes)])

def test_write_and_resume(tmp_path):
    w = ReportWriter(tmp_path)
    p = w.write_episode(V("ep0", True, []), {"track_err": np.array([0.01, 0.02])})
    d = json.loads(p.read_text())
    assert d["verdict"]["passed"] is True
    assert d["timeseries"]["track_err"] == [0.01, 0.02]
    assert w.has_episode("ep0") and not w.has_episode("ep1")

def test_summary(tmp_path):
    w = ReportWriter(tmp_path)
    w.write_episode(V("a", True, []), None)
    w.write_episode(V("b", False, ["DROP"]), None)
    w.write_episode(V("c", False, ["DROP", "DATA_GLITCH"]), None)
    s = json.loads(w.write_summary().read_text())
    assert s["total"] == 3 and s["passed"] == 1
    assert s["fail_code_histogram"]["DROP"] == 2
