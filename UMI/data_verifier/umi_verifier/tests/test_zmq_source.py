import json, threading, time
import numpy as np
import zmq
from umi_verifier.config import load_config
from umi_verifier.sources.zmq_source import ZmqStreamSource, parse_vr_message

ADDR = "tcp://127.0.0.1:5598"

def feeder(n_frames, end_msg=True):
    ctx = zmq.Context.instance()
    s = ctx.socket(zmq.PUSH); s.connect(ADDR)
    time.sleep(0.2)
    s.send_json({"type": "episode_start", "episode_id": "live_ep"})
    for i in range(n_frames):
        s.send_json({"type": "frame", "t": i / 30,
                     "left": [0.5, 0.1, 0.9, 1, 0, 0, 0],
                     "right": [0.5, -0.1, 0.9, 1, 0, 0, 0],
                     "left_grip": 0.0, "right_grip": 0.0})
    if end_msg:
        s.send_json({"type": "episode_end"})
    s.close(linger=500)

def run_case(end_msg, timeout_s):
    cfg = load_config()
    cfg["stream"]["zmq_bind"] = ADDR
    cfg["stream"]["frame_timeout_s"] = timeout_s
    src = ZmqStreamSource(cfg)
    th = threading.Thread(target=feeder, args=(10, end_msg)); th.start()
    eid = src.next_episode(timeout_s=5.0)
    frames = list(src.frames(eid))
    th.join(); src.close()
    return eid, frames

def test_episode_with_end_message():
    eid, frames = run_case(end_msg=True, timeout_s=5.0)
    assert eid == "live_ep" and len(frames) == 10
    assert abs(frames[3].t - 0.1) < 1e-9
    assert np.allclose(frames[0].left_pose.pos, [0.5, 0.1, 0.9])

def test_episode_ends_on_timeout():
    eid, frames = run_case(end_msg=False, timeout_s=0.5)
    assert len(frames) == 10   # end 메시지 없이 타임아웃으로 종료

def feeder_mid_episode_restart():
    ctx = zmq.Context.instance()
    s = ctx.socket(zmq.PUSH); s.connect(ADDR)
    time.sleep(0.2)
    s.send_json({"type": "episode_start", "episode_id": "ep_a"})
    for i in range(5):
        s.send_json({"type": "frame", "t": i / 30,
                     "left": [0.5, 0.1, 0.9, 1, 0, 0, 0],
                     "right": [0.5, -0.1, 0.9, 1, 0, 0, 0],
                     "left_grip": 0.0, "right_grip": 0.0})
    # VR crash + restart mid-episode: no episode_end for ep_a
    s.send_json({"type": "episode_start", "episode_id": "ep_b"})
    for i in range(5):
        s.send_json({"type": "frame", "t": i / 30,
                     "left": [0.5, 0.1, 0.9, 1, 0, 0, 0],
                     "right": [0.5, -0.1, 0.9, 1, 0, 0, 0],
                     "left_grip": 0.0, "right_grip": 0.0})
    s.send_json({"type": "episode_end"})
    s.close(linger=500)

def test_mid_episode_episode_start_does_not_concatenate():
    cfg = load_config()
    cfg["stream"]["zmq_bind"] = ADDR
    cfg["stream"]["frame_timeout_s"] = 5.0
    src = ZmqStreamSource(cfg)
    th = threading.Thread(target=feeder_mid_episode_restart); th.start()

    eid_a = src.next_episode(timeout_s=5.0)
    assert eid_a == "ep_a"
    frames_a = list(src.frames(eid_a))
    assert len(frames_a) == 5

    eid_b = src.next_episode(timeout_s=5.0)
    assert eid_b == "ep_b"
    frames_b = list(src.frames(eid_b))
    assert len(frames_b) == 5

    th.join(); src.close()


# ── VR 포맷 모드 (실제 Quest RealTrajectorySend 송신기 호환) ────────────────────

def vr_msg(seq, t_capture, lp, lq, rp, rq, ee="robot_base",
           lgrip=0.3, rgrip=0.4, buttons=True) -> bytes:
    """Quest JSON 한 프레임 bytes. quat 은 xyzw(w 마지막)."""
    m = {"seq": seq, "t_capture": t_capture, "ee_frame": ee,
         "left": {"pos": lp, "quat": lq}, "right": {"pos": rp, "quat": rq}}
    if buttons:
        m["buttons"] = {"left": {"hand_trigger": lgrip, "index_trigger": 0.0},
                        "right": {"hand_trigger": rgrip, "index_trigger": 0.0}}
    return json.dumps(m).encode()


def test_vr_parse_quat_reorder_and_normalize():
    # xyzw 입력 → wxyz 출력 + 정규화. 비정규(norm 2) 입력도 단위쿼터니언으로.
    p = parse_vr_message(vr_msg(0, 1000.0, [0.5, 0.1, 0.9], [0, 0, 0, 2.0],
                                [0.5, -0.1, 0.9], [0, 0, 0, 1]))
    assert np.allclose(p["left_pose"].quat, [1, 0, 0, 0])   # wxyz 단위
    assert np.allclose(p["left_pose"].pos, [0.5, 0.1, 0.9])
    assert p["ee_frame"] == "robot_base"
    # 비자명 쿼터니언: xyzw [0.1,0.2,0.3,0.9] → wxyz [0.9,0.1,0.2,0.3]/norm
    p2 = parse_vr_message(vr_msg(0, 1.0, [0, 0, 0], [0.1, 0.2, 0.3, 0.9],
                                 [0, 0, 0], [0, 0, 0, 1]))
    exp = np.array([0.9, 0.1, 0.2, 0.3]); exp = exp / np.linalg.norm(exp)
    assert np.allclose(p2["left_pose"].quat, exp)


def test_vr_parse_grip_and_missing_buttons():
    # hand_trigger → grip 메타 (관절로 유입 안 됨).
    p = parse_vr_message(vr_msg(0, 1.0, [0, 0, 0], [0, 0, 0, 1], [0, 0, 0], [0, 0, 0, 1],
                                lgrip=0.7, rgrip=0.2))
    assert p["left_grip"] == 0.7 and p["right_grip"] == 0.2
    # buttons 누락 내성: grip None (예외 없음).
    p2 = parse_vr_message(vr_msg(0, 1.0, [0, 0, 0], [0, 0, 0, 1], [0, 0, 0], [0, 0, 0, 1],
                                 buttons=False))
    assert p2["left_grip"] is None and p2["right_grip"] is None


def test_vr_loopback_multipart_relative_t_monotonic():
    """PUB→SUB 루프백: 멀티파트 첫 파트만 파싱(이미지 폐기), t 상대화, 역행 프레임 스킵."""
    VR_ADDR = "tcp://127.0.0.1:5599"
    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB); pub.setsockopt(zmq.LINGER, 0); pub.bind(VR_ADDR)
    cfg = load_config()
    cfg["stream"]["format"] = "vr"
    cfg["stream"]["zmq_connect"] = VR_ADDR
    cfg["stream"]["frame_timeout_s"] = 0.5
    src = ZmqStreamSource(cfg)
    time.sleep(0.5)   # SUB connect + subscribe 전파 (PUB/SUB slow joiner)

    tcaps = [1000.0, 1000.1, 1000.2, 1000.15, 1000.3]   # 1000.15 는 역행 → 스킵
    for i, tc in enumerate(tcaps):
        msg = vr_msg(i, tc, [0.5, 0.1, 0.9], [0, 0, 0, 1], [0.5, -0.1, 0.9], [0, 0, 0, 1])
        if i == 0:
            pub.send_multipart([msg, b"\x00\x01\x02\x03"])   # 이미지 포함 멀티파트
        else:
            pub.send(msg)

    eid = src.next_episode(timeout_s=5.0)
    frames = list(src.frames(eid))
    pub.close(linger=0); src.close()

    assert eid == "vr_000"
    assert len(frames) == 4   # 역행 프레임 1개 스킵
    assert np.allclose([f.t for f in frames], [0.0, 0.1, 0.2, 0.3], atol=1e-6)  # t 상대화
    assert np.allclose(frames[0].left_pose.pos, [0.5, 0.1, 0.9])   # 멀티파트 첫 파트 파싱 정상
    assert frames[0].left_grip == 0.3 and frames[0].right_grip == 0.4


def test_vr_episode_boundary_by_timeout():
    """VR 는 에피소드 경계 메시지가 없다 — 유휴(frame_timeout) 후 첫 프레임 = 새 에피소드."""
    VR_ADDR = "tcp://127.0.0.1:5600"
    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB); pub.setsockopt(zmq.LINGER, 0); pub.bind(VR_ADDR)
    cfg = load_config()
    cfg["stream"]["format"] = "vr"
    cfg["stream"]["zmq_connect"] = VR_ADDR
    cfg["stream"]["frame_timeout_s"] = 0.4
    src = ZmqStreamSource(cfg)
    time.sleep(0.5)

    def burst(base_t, n):
        for i in range(n):
            pub.send(vr_msg(i, base_t + i * 0.03, [0.5, 0.1, 0.9], [0, 0, 0, 1],
                            [0.5, -0.1, 0.9], [0, 0, 0, 1]))

    burst(1000.0, 5)
    eid0 = src.next_episode(timeout_s=5.0)
    frames0 = list(src.frames(eid0))   # 이후 0.4s 무수신 → 에피소드 종료
    burst(2000.0, 3)
    eid1 = src.next_episode(timeout_s=5.0)
    frames1 = list(src.frames(eid1))
    pub.close(linger=0); src.close()

    assert eid0 == "vr_000" and len(frames0) == 5
    assert eid1 == "vr_001" and len(frames1) == 3
    assert abs(frames1[0].t) < 1e-9   # 두번째 에피소드도 t 상대화가 0 부터
