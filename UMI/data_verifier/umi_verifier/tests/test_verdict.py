from umi_verifier.types import TierResult
from umi_verifier.verifier.verdict import aggregate

def test_all_pass():
    v = aggregate("ep0", [TierResult(tier=0, passed=True), TierResult(tier=2, passed=True)])
    assert v.passed and v.fail_codes == []

def test_union_dedup_order():
    t0 = TierResult(tier=0, passed=False, fail_codes=["DATA_GLITCH"])
    t2 = TierResult(tier=2, passed=False, fail_codes=["DROP", "DATA_GLITCH"])
    v = aggregate("ep1", [t0, t2])
    assert not v.passed and v.fail_codes == ["DATA_GLITCH", "DROP"]
    assert v.to_dict()["episode_id"] == "ep1"
