"""CLI 종료 경로 검사 (ROS 그래프 비접촉 — load 실패는 rclpy.init 이전에 종료)."""
import json
import os
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]


def test_load_failure_writes_report_and_exits_2(tmp_path):
    traj = tmp_path / "broken.traj.json"
    traj.write_text("{not json")
    report_dir = tmp_path / "reports"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{PKG_ROOT}{os.pathsep}" + env.get("PYTHONPATH", "")
    r = subprocess.run(
        [sys.executable, "-m", "rcv_worker_replay.replay_node",
         str(traj), "--report-dir", str(report_dir)],
        capture_output=True, text=True, env=env)
    assert r.returncode == 2
    reports = list(report_dir.glob("*.replay_report.json"))
    assert len(reports) == 1
    doc = json.loads(reports[0].read_text())
    assert doc["result"] == "preflight_failed"
    assert doc["exit_code"] == 2
    assert doc["errors"]
