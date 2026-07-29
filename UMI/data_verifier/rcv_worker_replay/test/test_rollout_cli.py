"""rollout_recorder CLI — ROS 런타임 없이 검증 가능한 경로(인자 검증·dry-run)."""
import json
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]


def _make_traj(path, eid="episode_000000", verdict="UNVERIFIED"):
    joints = [f"arm_l_joint{i}" for i in range(1, 8)] + \
             [f"arm_r_joint{i}" for i in range(1, 8)]
    center = [0.0, 0.6, 0.0, -0.9, 0.0, 0.0, 0.0,
              0.0, -0.6, 0.0, -0.9, 0.0, 0.0, 0.0]
    pts = [{"t": i / 15, "q": center, "qd": [0.0] * 14} for i in range(4)]
    doc = {"schema": "rcv_worker_traj/v1", "episode": eid, "verdict": verdict,
           "created": "test", "joint_names": joints,
           "locked_joints": {"lift_joint": -0.15, "head_joint1": 0.0,
                             "head_joint2": 0.0},
           "rate_hz": 15.0, "points": pts}
    path.write_text(json.dumps(doc))


def _run(args, cwd=PKG):
    return subprocess.run(
        [sys.executable, "-m", "rcv_worker_replay.rollout_recorder", *args],
        capture_output=True, text=True, cwd=cwd)


def _base_args(tmp_path, extra=()):
    cams = tmp_path / "cams.yaml"
    cams.write_text("camA: /mock/camA\n")
    traj_dir = tmp_path / "traj"
    traj_dir.mkdir(exist_ok=True)
    _make_traj(traj_dir / "episode_000000.traj.json")
    return ["--traj-dir", str(traj_dir), "--out", str(tmp_path / "run"),
            "--cameras", str(cams), "--source-dataset", "kimyg119/umi_test_v0",
            "--repo-id", "kimyg119/rollout_test", "--no-pack", *extra]


def test_dry_run_passes_unverified(tmp_path):
    # UNVERIFIED verdict 는 CLI 가 흡수(--force 상시) — dry-run 통과해야 함
    r = _run(_base_args(tmp_path, ["--dry-run"]))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "episode_000000" in r.stdout


def test_dry_run_fails_on_bad_traj(tmp_path):
    args = _base_args(tmp_path, ["--dry-run"])
    traj_dir = Path(args[1])
    bad = json.loads((traj_dir / "episode_000000.traj.json").read_text())
    bad["points"][1]["q"] = [9.9] * 14        # 관절 한계 초과
    (traj_dir / "episode_000001.traj.json").write_text(json.dumps(bad))
    r = _run(args)
    assert r.returncode == 2
    assert "episode_000001" in r.stdout


def test_rejects_bad_repo_id(tmp_path):
    args = _base_args(tmp_path, ["--dry-run"])
    i = args.index("--repo-id")
    args[i + 1] = "no_slash"
    # repo-id 검증은 --no-pack 이어도 push 대상 식별자로 조기 검증한다
    r = _run(args)
    assert r.returncode == 2
    assert "repo-id" in (r.stdout + r.stderr)


def test_rejects_missing_cameras_yaml(tmp_path):
    args = _base_args(tmp_path, ["--dry-run"])
    i = args.index("--cameras")
    args[i + 1] = str(tmp_path / "none.yaml")
    r = _run(args)
    assert r.returncode == 2


def test_rejects_bad_pack_python(tmp_path):
    # 팩은 세션 맨 끝에 실행되므로 잘못된 --pack-python 은 시작 시점에 잡혀야 한다
    # (validate_start 는 에피소드 탐색/dry-run 분기보다 앞) — 팩 활성 상태로 검증
    args = [a for a in _base_args(tmp_path, ["--dry-run"]) if a != "--no-pack"]
    args += ["--pack-python", str(tmp_path / "nonexistent" / "python")]
    r = _run(args)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "pack-python" in (r.stdout + r.stderr)


def test_count_success_skips_corrupt_meta(tmp_path):
    # 손상된 meta.json 하나가 자동 팩 판단 전체를 죽이지 않아야 한다
    from rcv_worker_replay.recording import read_meta
    from rcv_worker_replay.rollout_recorder import count_success

    for name, doc in [("episode_000000", '{"result": "success"}'),
                      ("episode_000001", '{"result": "err'),   # 잘린 JSON
                      ("episode_000002", '{"result": "error"}')]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "meta.json").write_text(doc)
    (tmp_path / "run_meta.json").write_text("{}")
    assert count_success(tmp_path, read_meta) == 1


def test_resume_survives_corrupt_meta(tmp_path):
    # --resume 이 쓰이는 상황(크래시로 잘린 meta)에서 traceback 이 나면 안 된다.
    # 읽을 수 없는 meta = success 아님 → 해당 에피소드는 다시 대상에 오른다
    args = _base_args(tmp_path, ["--dry-run", "--resume"])
    ep = tmp_path / "run" / "episode_000000"
    ep.mkdir(parents=True)
    (ep / "meta.json").write_text('{"result": "succ')      # 잘린 JSON
    r = _run(args)
    assert "Traceback" not in (r.stdout + r.stderr), r.stdout + r.stderr
    assert r.returncode == 0, r.stdout + r.stderr
    assert "resume 스킵 0개" in r.stdout


def test_run_auto_pack_drops_pythonpath(tmp_path, monkeypatch, capfd):
    # 팩 서브프로세스는 lerobot venv(py3.12) — ROS(py3.10) PYTHONPATH 를 물려주면 안 된다
    from rcv_worker_replay.rollout_recorder import run_auto_pack

    stub = tmp_path / "fake_python"
    stub.write_text('#!/bin/sh\necho "PP=[$PYTHONPATH]"\nexit 7\n')
    stub.chmod(0o755)
    monkeypatch.setenv("PYTHONPATH", "/opt/ros/humble/lib/python3.10/site-packages")

    rc = run_auto_pack(stub, tmp_path / "run", True)
    assert rc == 7                                   # 자식 종료코드 그대로 전달
    assert "PP=[]" in capfd.readouterr().out
