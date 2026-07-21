import numpy as np
import zmq
from umi_verifier.types import IKFrameResult, Pose
from umi_verifier.ik import protocol

class IKTimeoutError(RuntimeError):
    pass

class IKServerError(RuntimeError):
    pass

def _batch_timeout_ms(cfg_ms: int, per_frame_ms: int, n_frames: int) -> int:
    """solve_batch effective RCVTIMEO: 큰 배치는 설정된 request_timeout_ms 하나로는
    부족하므로 프레임당 예산(per_frame_ms)으로 스케일한 값과 configured 값 중 큰 쪽을 쓴다."""
    return max(int(cfg_ms), int(per_frame_ms) * int(n_frames))

def _to_result(d: dict) -> IKFrameResult:
    return IKFrameResult(
        success=d["success"], q=np.asarray(d["q"], dtype=np.float64),
        pos_err=d["pos_err"], rot_err=d["rot_err"],
        self_collision=d.get("self_collision", False),
        world_collision=d.get("world_collision", False),
    )

class ZmqIKClient:
    def __init__(self, cfg: dict):
        ikc = cfg["ik"]
        self._addr = ikc["zmq_addr"]
        self._timeout = int(ikc["request_timeout_ms"])
        self._retries = int(ikc["retries"])
        self._batch_ms_per_frame = int(ikc.get("batch_ms_per_frame", 250))
        self._ctx = zmq.Context.instance()
        self._sock = None
        self._connect()

    def _connect(self):
        if self._sock is not None:
            self._sock.close(linger=0)
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.RCVTIMEO, self._timeout)
        self._sock.setsockopt(zmq.SNDTIMEO, self._timeout)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(self._addr)

    def _request(self, d: dict) -> dict:
        last = None
        for _ in range(self._retries + 1):
            try:
                self._sock.send(protocol.encode(d))
                reply = protocol.decode(self._sock.recv())
                if isinstance(reply, dict) and "error" in reply:
                    raise IKServerError(reply["error"])
                return reply
            except zmq.error.Again as e:
                last = e
                self._connect()   # REQ 소켓은 실패 후 재생성 필요
        raise IKTimeoutError(f"IK server no reply at {self._addr}") from last

    def ping(self) -> bool:
        try:
            return self._request({"type": "ping"}).get("type") == "pong"
        except IKTimeoutError:
            return False

    def ping_or_raise(self):
        if not self.ping():
            raise IKTimeoutError(f"IK server unreachable at {self._addr}")

    def reset(self):
        self._request({"type": "reset"})

    def solve_stream(self, left: Pose, right: Pose) -> IKFrameResult:
        d = self._request({"type": "solve_stream",
                           "left": left.to_array7().tolist(),
                           "right": right.to_array7().tolist()})
        return _to_result(d)

    def solve_batch(self, frames) -> list:
        # 배치가 크면 단건 request_timeout_ms 로는 서버 응답을 기다리기에 부족하다(spec §10) —
        # 프레임 수에 비례해 스케일한 RCVTIMEO 를 이 요청 동안만 적용하고 끝나면 원복한다.
        eff_timeout = _batch_timeout_ms(self._timeout, self._batch_ms_per_frame, len(frames))
        self._sock.setsockopt(zmq.RCVTIMEO, eff_timeout)
        try:
            d = self._request({"type": "solve_batch",
                               "left": [f.left_pose.to_array7().tolist() for f in frames],
                               "right": [f.right_pose.to_array7().tolist() for f in frames]})
            return [_to_result(r) for r in d["results"]]
        finally:
            self._sock.setsockopt(zmq.RCVTIMEO, self._timeout)

    def close(self):
        self._sock.close(linger=0)
