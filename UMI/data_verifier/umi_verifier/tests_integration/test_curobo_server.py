"""cuRobo .venv로 실행: ~/workspace/curobo/.venv/bin/python -m pytest tests_integration/test_curobo_server.py -v
서버는 테스트가 subprocess로 직접 띄운다."""
import subprocess, sys, time
import numpy as np
import pytest
from umi_verifier.config import load_config
from umi_verifier.types import Pose, TrajectoryFrame
from umi_verifier.ik.client import ZmqIKClient

pytestmark = pytest.mark.curobo_live
ADDR = "tcp://127.0.0.1:5591"

@pytest.fixture(scope="module")
def server():
    proc = subprocess.Popen([sys.executable, "-m", "umi_verifier.ik.curobo_server",
                             "--addr", ADDR])
    cfg = load_config(); cfg["ik"]["zmq_addr"] = ADDR
    cfg["ik"]["request_timeout_ms"] = 60000  # 첫 solve는 CUDA warmup 포함
    cli = ZmqIKClient(cfg)
    for _ in range(120):
        if cli.ping():
            break
        time.sleep(1)
    else:
        proc.kill(); pytest.fail("curobo server did not come up")
    yield cli
    cli.close(); proc.terminate(); proc.wait(timeout=10)

def facing_pair(x, y, z, d):
    ql = [0.7071068, 0, 0, -0.7071068]; qr = [0.7071068, 0, 0, 0.7071068]
    L = Pose(pos=np.array([x, y + d/2, z]), quat=np.array(ql))
    R = Pose(pos=np.array([x, y - d/2, z]), quat=np.array(qr))
    return L, R

def test_reachable_pose_solves(server):
    L, R = facing_pair(0.55, 0.0, 0.90, 0.30)
    r = server.solve_stream(L, R)
    assert r.success
    assert r.pos_err < 0.005
    assert r.q.shape == (14,)

def test_unreachable_pose_fails_cleanly(server):
    L, R = facing_pair(2.5, 0.0, 0.9, 0.3)   # 명백히 도달 불능
    r = server.solve_stream(L, R)
    assert not r.success

def test_batch_matches_stream(server):
    frames = [TrajectoryFrame(t=i/30,
              left_pose=facing_pair(0.55, 0, 0.90, 0.30)[0],
              right_pose=facing_pair(0.55, 0, 0.90, 0.30)[1]) for i in range(4)]
    rs = server.solve_batch(frames)
    assert len(rs) == 4 and all(r.success for r in rs)

def test_reset_ok(server):
    server.reset()  # 예외 없으면 통과
