import pytest
from igris_object_qp.simulator_heading import validate_scope,BINARY_SHA256

def test_only_pinned_isolated_opt_in_sim():
    args=[dict(kind='vendor-sim-network-none',heading_diagnostic=True),['lo'],'223',BINARY_SHA256,0.]
    validate_scope(*args)
    for i,value in [(0,{}),(1,['lo','eth0']),(2,'0'),(3,'wrong'),(4,float('nan'))]:
        bad=args.copy();bad[i]=value
        with pytest.raises(RuntimeError):validate_scope(*bad)
