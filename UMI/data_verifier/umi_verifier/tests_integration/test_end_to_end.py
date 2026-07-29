"""통합 게이트(핵심 마일스톤): 합성 궤적 3종의 판정이 정답과 일치해야 한다.

  success → PASS,  too_wide → GRASP_FAIL,  drop → DROP.

전체 파이프라인(합성 궤적 → cuRobo IK → Isaac 물리 재생 → 3-tier 검증 → JSON 리포트)을
CLI 서브프로세스로 한 번 돌리고, 그 결과 리포트(summary.json + episodes/*.json)로 판정한다.

사전조건: cuRobo IK 서버 — 이 테스트가 fixture 로 직접 띄운다(cuRobo .venv python).
실행: ~/isaacsim/python.sh -m pytest tests_integration/test_end_to_end.py -v -s

Kit110 fastShutdown 이 app.close() 에서 프로세스를 강제 종료하고 exit code 를 0으로
덮으므로 서브프로세스 returncode 는 신뢰하지 않는다. 판정은 CLI 가 쓴 리포트 파일로 한다.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.isaac

PKG_ROOT = Path(__file__).resolve().parents[1]
ISAAC_PY = Path.home() / "isaacsim" / "python.sh"
CUROBO_PY = Path.home() / "workspace" / "curobo" / ".venv" / "bin" / "python"
ADDR = "tcp://127.0.0.1:5599"


@pytest.fixture(scope="module")
def curobo_server():
    """cuRobo IK 서버를 서브프로세스로 띄우고 ping 이 될 때까지 대기(최대 120s)."""
    from umi_verifier.config import load_config
    from umi_verifier.ik.client import ZmqIKClient

    # 이 테스트는 Isaac python(3.12) 아래서 돌지만 서버는 cuRobo .venv(3.11) 로 띄운다.
    # Isaac 의 PYTHONPATH/PYTHONHOME 이 상속되면 venv 가 3.12 site 모듈을 로드하려다 죽으므로
    # 서브프로세스 환경에서 그 둘을 제거해 venv 가 자기 site 를 쓰게 한다.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    proc = subprocess.Popen(
        [str(CUROBO_PY), "-m", "umi_verifier.ik.curobo_server", "--addr", ADDR],
        cwd=str(PKG_ROOT), env=env)

    cfg = load_config()
    cfg["ik"]["zmq_addr"] = ADDR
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
    yield ADDR
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()


def _write_config(tmp_path):
    """default.yaml 복사 + ik.zmq_addr/request_timeout_ms 만 오버라이드한 임시 config."""
    from umi_verifier.config import DEFAULT_CONFIG
    cfg = yaml.safe_load(Path(DEFAULT_CONFIG).read_text())
    cfg["ik"]["zmq_addr"] = ADDR
    cfg["ik"]["request_timeout_ms"] = 120000   # 첫 batch solve 는 CUDA warmup 포함 → 넉넉히
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def _tier2_metrics(ep_json):
    for t in ep_json["verdict"]["tiers"]:
        if t["tier"] == 2:
            return t["metrics"]
    return {}


def test_three_scenarios(curobo_server, tmp_path):
    cfg_path = _write_config(tmp_path)
    r = subprocess.run(
        [str(ISAAC_PY), "-m", "umi_verifier.cli.verify_dataset",
         "--synthetic", "success,too_wide,drop", "--headless",
         "--config", str(cfg_path), "--out", str(tmp_path)],
        cwd=str(PKG_ROOT), capture_output=True, text=True, timeout=2400)

    # -s 로 항상 보이도록 CLI 출력 꼬리를 찍는다(디버깅/튜닝용).
    print("\n===== CLI stdout tail =====\n" + r.stdout[-4000:])
    print("\n===== CLI stderr tail =====\n" + r.stderr[-2000:])

    summary_path = tmp_path / "summary.json"
    assert summary_path.exists(), (
        f"CLI produced no summary.json (returncode={r.returncode})\n"
        f"stdout tail:\n{r.stdout[-3000:]}\nstderr tail:\n{r.stderr[-3000:]}")
    summary = json.loads(summary_path.read_text())
    ep = {e["episode_id"]: e for e in summary["episodes"]}

    # 판정에 쓰인 핵심 지표를 찍어 둔다(튜닝 반복시 사람이 읽기 위함).
    for name in ("success", "too_wide", "drop"):
        ep_json = json.loads((tmp_path / "episodes" / f"{name}.json").read_text())
        m = _tier2_metrics(ep_json)
        print(f"[{name}] passed={ep[name]['passed']} codes={ep[name]['fail_codes']} "
              f"grasp_time={m.get('grasp_time')} max_track_err={m.get('max_track_err')} "
              f"final_xy_offset={m.get('final_xy_offset')} max_slip={m.get('max_slip')}")

    assert ep["success"]["passed"], ep["success"]
    assert not ep["too_wide"]["passed"] and "GRASP_FAIL" in ep["too_wide"]["fail_codes"], \
        ep["too_wide"]
    assert not ep["drop"]["passed"] and "DROP" in ep["drop"]["fail_codes"], ep["drop"]
