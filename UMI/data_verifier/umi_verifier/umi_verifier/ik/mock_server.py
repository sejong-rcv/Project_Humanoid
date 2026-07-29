import threading
import zmq
from umi_verifier.ik import protocol

def _default_reply(req):
    ok = {"success": True, "q": [0.0] * 14, "pos_err": 0.001, "rot_err": 0.001,
          "self_collision": False, "world_collision": False}
    if req["type"] == "ping":
        return {"type": "pong", "robot": "mock"}
    if req["type"] == "reset":
        return {"ok": True}
    if req["type"] == "solve_stream":
        return ok
    if req["type"] == "solve_batch":
        return {"results": [dict(ok) for _ in req["left"]]}
    return {"error": f"unknown type {req['type']}"}

class MockIKServer:
    def __init__(self, addr: str, handler=None):
        self._addr = addr
        self._handler = handler
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.REP)
        sock.setsockopt(zmq.RCVTIMEO, 100)
        sock.setsockopt(zmq.LINGER, 0)
        sock.bind(self._addr)
        while not self._stop.is_set():
            try:
                req = protocol.decode(sock.recv())
            except zmq.error.Again:
                continue
            rep = self._handler(req) if self._handler else None
            if rep is None:
                rep = _default_reply(req)
            sock.send(protocol.encode(rep))
        sock.close(linger=0)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
