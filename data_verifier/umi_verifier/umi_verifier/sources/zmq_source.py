import json
import logging
import numpy as np
import zmq
from umi_verifier.types import TrajectoryFrame, Pose

log = logging.getLogger(__name__)


# ── VR 포맷 파싱 (실제 Quest RealTrajectorySend 송신기 호환) ────────────────────
# 송신부: VR_Unity/.../RealTrajectorySend/Scripts/RealTrajectorySendManager.cs
#   NetMQ PUB bind tcp://*:5557, 30Hz. 이미지 포함 시 멀티파트 [jsonBytes, imageBytes],
#   포즈 전용이면 단일 프레임. JSON 스키마(BuildZmqJson/PoseToZmqJson):
#     {"seq":N, "t_capture":unix초, "ee_frame":"robot_base"|"arm_base",
#      "buttons":{"left":{...,"hand_trigger":f,...},"right":{...}}, ["image":{...},]
#      "left":{"pos":[x,y,z],"quat":[qx,qy,qz,qw]}, "right":{...}}
#   쿼터니언은 xyzw(w 마지막), 에피소드 경계 메시지 없음.

def _quat_xyzw_to_wxyz(q) -> np.ndarray:
    """[qx,qy,qz,qw] → [qw,qx,qy,qz], 정규화. 파이프라인 Pose 규약(wxyz)."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    v = np.array([w, x, y, z], dtype=np.float64)
    n = np.linalg.norm(v)
    if n == 0.0:
        raise ValueError("zero-norm quaternion")
    return v / n


def _pose_from_vr_side(side: dict) -> Pose:
    pos = np.asarray(side["pos"], dtype=np.float64)
    if pos.shape != (3,):
        raise ValueError(f"pos must be length-3, got {pos.shape}")
    return Pose(pos=pos, quat=_quat_xyzw_to_wxyz(side["quat"]))


def parse_vr_message(raw) -> dict:
    """VR JSON 한 프레임(bytes/str/dict) → {t_capture, left_pose, right_pose,
    left_grip, right_grip, ee_frame}. 필수 필드(t_capture, left/right.pos/quat) 누락 시 예외를
    던진다(호출부가 스킵+경고 처리). buttons/image/seq 등은 무시하며, 그리퍼는 관절로 절대
    유입되지 않고 buttons.<side>.hand_trigger(없으면 None)를 grip 메타로만 보관한다."""
    msg = raw if isinstance(raw, dict) else json.loads(raw)
    t_capture = float(msg["t_capture"])
    left_pose = _pose_from_vr_side(msg["left"])
    right_pose = _pose_from_vr_side(msg["right"])
    buttons = msg.get("buttons") or {}
    left_grip = (buttons.get("left") or {}).get("hand_trigger")
    right_grip = (buttons.get("right") or {}).get("hand_trigger")
    return {
        "t_capture": t_capture,
        "left_pose": left_pose,
        "right_pose": right_pose,
        "left_grip": left_grip,
        "right_grip": right_grip,
        "ee_frame": msg.get("ee_frame"),
    }


class ZmqStreamSource:
    """온라인 스트림 소스. 두 포맷을 지원한다(stream.format):
      - native(기본): PULL bind + episode_start/frame/episode_end 프레이밍, 평면 7-float wxyz.
      - vr: SUB connect(stream.zmq_connect) + Quest RealTrajectorySend JSON 직수신. 에피소드
        경계 메시지가 없으므로 '유휴 후 첫 프레임=에피소드 시작(vr_NNN)', 'frame_timeout_s
        무수신=에피소드 종료'로 자동화한다. next_episode/frames/close 인터페이스는 동일.
    """
    def __init__(self, cfg: dict):
        st = cfg["stream"]
        self._fmt = st.get("format", "native")
        self._timeout_ms = int(st["frame_timeout_s"] * 1000)
        self._ctx = zmq.Context.instance()
        if self._fmt == "vr":
            self._sock = self._ctx.socket(zmq.SUB)
            self._sock.setsockopt(zmq.LINGER, 0)
            self._sock.connect(st["zmq_connect"])
            self._sock.setsockopt(zmq.SUBSCRIBE, b"")
            self._ep_counter = 0
            self._pending_vr_frame = None   # next_episode 가 소비한 첫 프레임 버퍼
            self._ep_t0 = None              # 에피소드 첫 t_capture (t 상대화 기준)
            self._ep_last_t = None          # 직전 상대 t (비단조/역행 프레임 스킵용)
            self._warned_missing = False    # 필드 누락 경고 1회
            self._warned_ee_frame = False   # ee_frame 경고 1회
        elif self._fmt == "native":
            self._sock = self._ctx.socket(zmq.PULL)
            self._sock.setsockopt(zmq.LINGER, 0)
            self._sock.bind(st["zmq_bind"])
            self._pending_episode = None
        else:
            raise ValueError(f"unknown stream.format {self._fmt!r} (expected 'native' or 'vr')")

    # ── native ────────────────────────────────────────────────────────────────
    def _recv(self, timeout_ms):
        if self._sock.poll(timeout_ms) == 0:
            return None
        return json.loads(self._sock.recv())

    # ── vr ────────────────────────────────────────────────────────────────────
    def _recv_raw(self, timeout_ms):
        """멀티파트 수신 시 첫 파트(JSON)만 반환, 이미지 파트는 폐기. 타임아웃 시 None."""
        if self._sock.poll(timeout_ms) == 0:
            return None
        return self._sock.recv_multipart()[0]

    def _make_vr_frame(self, raw):
        """VR bytes → TrajectoryFrame(t 상대화). 스킵 대상이면 None."""
        try:
            p = parse_vr_message(raw)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
            if not self._warned_missing:
                log.warning("[zmq vr] skipping malformed frame(s): %s", e)
                self._warned_missing = True
            return None
        if p["ee_frame"] != "robot_base" and not self._warned_ee_frame:
            log.warning("[zmq vr] ee_frame=%r (pipeline assumes robot_base)", p["ee_frame"])
            self._warned_ee_frame = True
        if self._ep_t0 is None:
            self._ep_t0 = p["t_capture"]
            self._ep_last_t = None
        t = p["t_capture"] - self._ep_t0
        if self._ep_last_t is not None and t <= self._ep_last_t:
            return None   # 비단조/역행 프레임 스킵
        self._ep_last_t = t
        return TrajectoryFrame(t=t, left_pose=p["left_pose"], right_pose=p["right_pose"],
                               left_grip=p["left_grip"], right_grip=p["right_grip"])

    def _next_episode_vr(self, timeout_s):
        deadline_ms = int(timeout_s * 1000) if timeout_s else -1
        self._ep_t0 = None
        self._ep_last_t = None
        while True:
            raw = self._recv_raw(deadline_ms)
            if raw is None:
                return None
            fr = self._make_vr_frame(raw)
            if fr is None:
                continue   # 첫 유효 프레임이 올 때까지 대기
            self._pending_vr_frame = fr
            self._ep_counter += 1
            return f"vr_{self._ep_counter - 1:03d}"

    def _frames_vr(self):
        if self._pending_vr_frame is not None:
            yield self._pending_vr_frame
            self._pending_vr_frame = None
        while True:
            raw = self._recv_raw(self._timeout_ms)
            if raw is None:
                return   # frame_timeout_s 무수신 → 에피소드 종료
            fr = self._make_vr_frame(raw)
            if fr is None:
                continue
            yield fr

    # ── 공통 인터페이스 ─────────────────────────────────────────────────────────
    def next_episode(self, timeout_s=None):
        if self._fmt == "vr":
            return self._next_episode_vr(timeout_s)
        if self._pending_episode is not None:
            episode_id = self._pending_episode
            self._pending_episode = None
            return episode_id
        deadline_ms = int(timeout_s * 1000) if timeout_s else -1
        msg = self._recv(deadline_ms)
        if msg and msg.get("type") == "episode_start":
            return msg["episode_id"]
        return None

    def frames(self, episode_id: str):
        if self._fmt == "vr":
            yield from self._frames_vr()
            return
        while True:
            msg = self._recv(self._timeout_ms)
            if msg is None or msg.get("type") == "episode_end":
                return
            if msg.get("type") == "episode_start":
                self._pending_episode = msg["episode_id"]
                return
            if msg.get("type") != "frame":
                continue
            yield TrajectoryFrame(
                t=float(msg["t"]),
                left_pose=Pose.from_array7(msg["left"]),
                right_pose=Pose.from_array7(msg["right"]),
                left_grip=msg.get("left_grip"), right_grip=msg.get("right_grip"))

    def close(self):
        self._sock.close(linger=0)
