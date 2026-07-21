"""verify_stream을 subprocess로 띄우고 합성 success 궤적을 ZMQ PUSH로 밀어넣어
verdict PUB 수신 + 리포트 파일 생성까지 확인하는 루프백 게이트.

사전조건: cuRobo IK 서버 — 이 테스트가 fixture로 직접 띄운다(cuRobo .venv python).
실행: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/isaacsim/python.sh -m pytest tests_integration/test_stream_loopback.py -v -s

Kit110 fastShutdown이 app.close()에서 프로세스를 강제 종료하고 exit code를 0으로 덮으므로
서브프로세스 returncode는 신뢰하지 않는다(test_end_to_end.py와 동일 컨벤션). 판정은 verdict
PUB 메시지 + CLI가 쓴 리포트 파일로 한다.
"""
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest
import yaml
import zmq

pytestmark = pytest.mark.isaac

PKG_ROOT = Path(__file__).resolve().parents[1]
ISAAC_PY = Path.home() / "isaacsim" / "python.sh"
CUROBO_PY = Path.home() / "workspace" / "curobo" / ".venv" / "bin" / "python"
IK_ADDR = "tcp://127.0.0.1:5583"
STREAM_ADDR = "tcp://127.0.0.1:5584"   # ZmqStreamSource PULL bind (test port)
PUB_ADDR = "tcp://127.0.0.1:5585"      # verify_stream verdict/warning PUB (bind port + 1)
# VR 포맷 케이스: 가짜 Quest 가 PUB bind, verify_stream 의 SUB 가 connect.
VR_QUEST_ADDR = "tcp://127.0.0.1:5587"   # 가짜 Quest PUB bind (verify_stream SUB connect 대상)
VR_STREAM_BIND = "tcp://127.0.0.1:5588"  # vr 실행의 zmq_bind (verdict PUB 주소 산출용, +1)
VR_PUB_ADDR = "tcp://127.0.0.1:5589"     # verify_stream verdict PUB (VR_STREAM_BIND + 1)

READY_MARKER = "waiting for episodes"
READY_TIMEOUT_S = 150   # Isaac Sim boot + scene build ~60-90s, generous margin
VERDICT_TIMEOUT_S = 180  # 1 physics episode ~40-60s after boot, generous margin

# 합성 success 궤적은 lift −0.5 를 가정한다. default.yaml 은 이후 실기 홈자세(lift −0.15)+실측 박스로
# 드리프트해 synthetic 이 깨지므로(unit test 도 동일 사유로 이 파일에 핀 고정), 스트림 루프백은
# 동결된 synthetic 게이트 쌍(config + IK robot-yml)에 고정해 궤적을 실제로 PASS 시킨다. 이 게이트는
# VR 파싱이 native 와 동일한 pose 를 만들어 같은 판정을 통과하는지 검증하는 것이 목적이다.
SYNTH_CFG = PKG_ROOT / "config" / "synthetic_gate_lift50.yaml"
LIFT50_YML = PKG_ROOT / "curobo_cfg" / "rcv_worker_lift50.yml"


@pytest.fixture(scope="module")
def curobo_server():
    """cuRobo IK 서버를 서브프로세스로 띄우고 ping이 될 때까지 대기(최대 120s)."""
    from umi_verifier.config import load_config
    from umi_verifier.ik.client import ZmqIKClient

    # Isaac python(3.12) 아래서 도는 테스트가 cuRobo .venv(3.11) 서버를 띄운다. Isaac의
    # PYTHONPATH/PYTHONHOME이 상속되면 venv가 3.12 site 모듈을 로드하려다 죽으므로 제거한다.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    # lift50 robot-yml 로 lock lift −0.5 → sim(synthetic_gate_lift50.yaml lift −0.5)과 정합.
    proc = subprocess.Popen(
        [str(CUROBO_PY), "-m", "umi_verifier.ik.curobo_server", "--addr", IK_ADDR,
         "--robot-yml", str(LIFT50_YML)],
        cwd=str(PKG_ROOT), env=env)

    cfg = load_config()
    cfg["ik"]["zmq_addr"] = IK_ADDR
    cfg["ik"]["request_timeout_ms"] = 1000   # ping 폴링용 짧은 타임아웃
    cfg["ik"]["retries"] = 0
    cli = ZmqIKClient(cfg)
    up = False
    for _ in range(120):
        if proc.poll() is not None:
            pytest.fail(f"curobo server exited early (code {proc.returncode})")
        if cli.ping():
            up = True
            break
        time.sleep(1)
    cli.close()
    if not up:
        proc.kill()
        pytest.fail("curobo server did not come up within 120s")
    yield IK_ADDR
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()


def _write_config(tmp_path):
    """동결 synthetic 게이트 config 복사 + ik.zmq_addr/request_timeout_ms/stream.zmq_bind만 오버라이드.
    stream.format 미지정 → 코드 기본값 native(기존 PULL 경로)."""
    cfg = yaml.safe_load(SYNTH_CFG.read_text())
    cfg["ik"]["zmq_addr"] = IK_ADDR
    cfg["ik"]["request_timeout_ms"] = 120000   # 첫 solve는 CUDA warmup 포함 → 넉넉히
    cfg["stream"]["zmq_bind"] = STREAM_ADDR
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def _write_vr_config(tmp_path):
    """default.yaml 복사 + vr 모드 오버라이드(format/zmq_connect/zmq_bind + ik addr/timeout)."""
    cfg = yaml.safe_load(SYNTH_CFG.read_text())
    cfg["ik"]["zmq_addr"] = IK_ADDR
    cfg["ik"]["request_timeout_ms"] = 120000
    cfg["stream"]["format"] = "vr"
    cfg["stream"]["zmq_connect"] = VR_QUEST_ADDR
    cfg["stream"]["zmq_bind"] = VR_STREAM_BIND   # verdict PUB = +1
    p = tmp_path / "config_vr.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def _vr_side(pose):
    """Pose(wxyz) → Quest JSON side dict(pos + quat xyzw)."""
    w, x, y, z = [float(v) for v in pose.quat]
    return {"pos": [float(v) for v in pose.pos], "quat": [x, y, z, w]}


def test_stream_success_episode(curobo_server, tmp_path):
    cfg_path = _write_config(tmp_path)
    proc = subprocess.Popen(
        [str(ISAAC_PY), "-m", "umi_verifier.cli.verify_stream",
         "--headless", "--once", "--config", str(cfg_path), "--out", str(tmp_path)],
        cwd=str(PKG_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1)

    lines = []
    ready = threading.Event()

    def _drain_stdout():
        for line in proc.stdout:
            lines.append(line)
            print(line, end="")
            if READY_MARKER in line:
                ready.set()

    reader = threading.Thread(target=_drain_stdout, daemon=True)
    reader.start()

    try:
        # 준비 신호(scene build 완료 후 "waiting for episodes...") 폴링 — 맹목적 sleep(60) 대신.
        if not ready.wait(READY_TIMEOUT_S):
            pytest.fail(
                f"verify_stream did not report readiness within {READY_TIMEOUT_S}s "
                f"(proc alive={proc.poll() is None}).\n===== stdout tail =====\n"
                + "".join(lines[-4000:]))

        from umi_verifier.config import load_config
        from umi_verifier.sources.synthetic import make_episode
        cfg = load_config(str(cfg_path))

        ctx = zmq.Context.instance()
        push = ctx.socket(zmq.PUSH)
        push.connect(STREAM_ADDR)
        sub = ctx.socket(zmq.SUB)
        sub.connect(PUB_ADDR)
        sub.setsockopt_string(zmq.SUBSCRIBE, "")

        push.send_json({"type": "episode_start", "episode_id": "live0"})
        for f in make_episode("success", cfg):
            push.send_json({"type": "frame", "t": f.t,
                            "left": f.left_pose.to_array7().tolist(),
                            "right": f.right_pose.to_array7().tolist(),
                            "left_grip": 0.0, "right_grip": 0.0})
            time.sleep(1 / 120)   # 실시간보다 빠르게 밀어넣는다; ZMQ가 버퍼링, sim은 자체 속도로 재생
        push.send_json({"type": "episode_end"})

        sub.setsockopt(zmq.RCVTIMEO, VERDICT_TIMEOUT_S * 1000)
        verdict = None
        while True:
            try:
                msg = json.loads(sub.recv())
            except zmq.error.Again:
                break
            if msg.get("type") == "verdict":
                verdict = msg
                break

        assert verdict is not None, (
            f"no verdict received within {VERDICT_TIMEOUT_S}s.\n===== stdout tail =====\n"
            + "".join(lines[-4000:]))
        assert verdict["episode_id"] == "live0"
        assert verdict["passed"], (verdict["fail_codes"], "".join(lines[-4000:]))

        report_path = tmp_path / "episodes" / "live0.json"
        assert report_path.exists(), f"report file missing: {report_path}"

        push.close(linger=0)
        sub.close(linger=0)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        reader.join(timeout=5)


def test_stream_vr_success_episode(curobo_server, tmp_path):
    """VR 포맷(Quest RealTrajectorySend) 케이스: verify_stream 을 format=vr 로 띄우고,
    가짜 Quest PUB 이 실제 JSON 형태(pos + quat xyzw, buttons.hand_trigger, 멀티파트 포함,
    에피소드 경계 메시지 없음)로 합성 success 궤적을 발행한다. verify_stream 의 SUB 가 파싱해
    PASS verdict 를 내고 리포트 파일 vr_000.json 이 생기는지 확인한다."""
    cfg_path = _write_vr_config(tmp_path)
    proc = subprocess.Popen(
        [str(ISAAC_PY), "-m", "umi_verifier.cli.verify_stream",
         "--headless", "--once", "--config", str(cfg_path), "--out", str(tmp_path)],
        cwd=str(PKG_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1)

    lines = []
    ready = threading.Event()

    def _drain_stdout():
        for line in proc.stdout:
            lines.append(line)
            print(line, end="")
            if READY_MARKER in line:
                ready.set()

    reader = threading.Thread(target=_drain_stdout, daemon=True)
    reader.start()

    try:
        if not ready.wait(READY_TIMEOUT_S):
            pytest.fail(
                f"verify_stream(vr) did not report readiness within {READY_TIMEOUT_S}s "
                f"(proc alive={proc.poll() is None}).\n===== stdout tail =====\n"
                + "".join(lines[-4000:]))

        from umi_verifier.config import load_config
        from umi_verifier.sources.synthetic import make_episode
        cfg = load_config(str(cfg_path))

        ctx = zmq.Context.instance()
        # 가짜 Quest: PUB bind (verify_stream SUB 가 이미 connect 시도 중). subscribe 전파를 위해
        # bind 후 넉넉히 대기(PUB/SUB slow joiner — 초기 프레임 유실 방지, t0 가 첫 수신 프레임 기준).
        quest = ctx.socket(zmq.PUB)
        quest.setsockopt(zmq.LINGER, 0)
        quest.bind(VR_QUEST_ADDR)
        sub = ctx.socket(zmq.SUB)
        sub.connect(VR_PUB_ADDR)
        sub.setsockopt_string(zmq.SUBSCRIBE, "")
        time.sleep(2.0)

        base_t = 1_000_000.0   # 절대 unix-초 흉내 (소스가 첫 프레임 기준으로 상대화)
        frames = make_episode("success", cfg)
        for i, f in enumerate(frames):
            msg = {"seq": i, "t_capture": base_t + f.t, "ee_frame": "robot_base",
                   "buttons": {"left": {"hand_trigger": 0.0, "index_trigger": 0.0},
                               "right": {"hand_trigger": 0.0, "index_trigger": 0.0}},
                   "left": _vr_side(f.left_pose), "right": _vr_side(f.right_pose)}
            payload = json.dumps(msg).encode()
            if i == 0:
                quest.send_multipart([payload, b"\x00\x01\x02\x03"])   # 이미지 포함 멀티파트
            else:
                quest.send(payload)
            time.sleep(1 / 120)
        # 에피소드 경계 메시지 없음 — 송신 중단 후 frame_timeout_s(2.0s) 무수신으로 종료된다.

        sub.setsockopt(zmq.RCVTIMEO, VERDICT_TIMEOUT_S * 1000)
        verdict = None
        while True:
            try:
                m = json.loads(sub.recv())
            except zmq.error.Again:
                break
            if m.get("type") == "verdict":
                verdict = m
                break

        assert verdict is not None, (
            f"no verdict received within {VERDICT_TIMEOUT_S}s.\n===== stdout tail =====\n"
            + "".join(lines[-4000:]))
        assert verdict["episode_id"] == "vr_000", verdict["episode_id"]
        assert verdict["passed"], (verdict["fail_codes"], "".join(lines[-4000:]))

        report_path = tmp_path / "episodes" / "vr_000.json"
        assert report_path.exists(), f"report file missing: {report_path}"

        quest.close(linger=0)
        sub.close(linger=0)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        reader.join(timeout=5)
