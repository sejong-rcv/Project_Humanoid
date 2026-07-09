import numpy as np
import pytest
from umi_verifier.config import load_config
from umi_verifier.types import Pose, TrajectoryFrame
from umi_verifier.ik.client import ZmqIKClient, IKTimeoutError, IKServerError
from umi_verifier.ik.mock_server import MockIKServer

ADDR = "tcp://127.0.0.1:5599"

def make_cfg():
    cfg = load_config()
    cfg["ik"]["zmq_addr"] = ADDR
    cfg["ik"]["request_timeout_ms"] = 300
    cfg["ik"]["retries"] = 1
    return cfg

def P():
    return Pose(pos=np.array([0.4, 0.2, 0.9]), quat=np.array([1.0, 0, 0, 0]))

def test_ping_and_solve_stream():
    srv = MockIKServer(ADDR); srv.start()
    try:
        cli = ZmqIKClient(make_cfg())
        assert cli.ping()
        r = cli.solve_stream(P(), P())
        assert r.success and r.q.shape == (14,)
        cli.close()
    finally:
        srv.stop()

def test_solve_batch():
    srv = MockIKServer(ADDR); srv.start()
    try:
        cli = ZmqIKClient(make_cfg())
        frames = [TrajectoryFrame(t=i/30, left_pose=P(), right_pose=P()) for i in range(5)]
        rs = cli.solve_batch(frames)
        assert len(rs) == 5 and all(r.success for r in rs)
        cli.close()
    finally:
        srv.stop()

def test_custom_handler_failure_fields():
    def handler(req):
        if req["type"] == "solve_stream":
            return {"success": False, "q": [0.0]*14, "pos_err": 0.1,
                    "rot_err": 0.2, "self_collision": True, "world_collision": False}
        return None  # 기본 동작
    srv = MockIKServer(ADDR, handler=handler); srv.start()
    try:
        cli = ZmqIKClient(make_cfg())
        r = cli.solve_stream(P(), P())
        assert not r.success and r.self_collision
        cli.close()
    finally:
        srv.stop()

def test_timeout_raises():
    cli = ZmqIKClient(make_cfg())  # 서버 없음
    with pytest.raises(IKTimeoutError):
        cli.ping_or_raise()
    cli.close()

def test_server_error_reply_raises():
    def handler(req):
        if req["type"] == "solve_stream":
            return {"error": "RuntimeError: boom"}
        return None
    srv = MockIKServer(ADDR, handler=handler); srv.start()
    try:
        cli = ZmqIKClient(make_cfg())
        with pytest.raises(IKServerError, match="boom"):
            cli.solve_stream(P(), P())
        cli.close()
    finally:
        srv.stop()
