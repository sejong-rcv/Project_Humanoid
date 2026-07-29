"""pack_rollout 유닛 + 합성 raw → LeRobotDataset 왕복."""
import json
from pathlib import Path

import numpy as np
import pytest

from vr_lerobot_recorder.pack_rollout import (
    ARM_JOINTS, build_features, manifest_card_section, pack_run, resolve_tasks)


TWO_SUCCESS = (("episode_000000", "success"), ("episode_000001", "success"))


def _make_raw(tmp_path, n_ticks=3, cams=("camA", "camB"), hw=(64, 64),
              results=(("episode_000000", "success"),
                       ("episode_000001", "aborted"))):
    """합성 raw run 디렉토리: 기본 success 1개 + aborted 1개."""
    import cv2
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_meta.json").write_text(json.dumps({
        "schema": "rollout_raw/v1", "fps": 15.0, "time_scale": 1.0,
        "robot_type": "rcv_worker", "cameras": {c: f"/{c}" for c in cams},
        "source_dataset": "kimyg119/umi_test_v0", "repo_id": "test/rollout",
        "traj_dir": "unused"}))
    for eid, result in results:
        ep = run / eid
        lines = []
        for i in range(n_ticks):
            for c in cams:
                d = ep / "cams" / c
                d.mkdir(parents=True, exist_ok=True)
                img = np.full((*hw, 3), i * 10, np.uint8)
                cv2.imwrite(str(d / f"{i:06d}.jpg"), img)
            lines.append(json.dumps({
                "i": i, "t": i / 15, "q_cmd": [0.1 * i] * 14,
                "q_meas": [0.1 * i + 0.01] * 14, "js_age": 0.01,
                "cam_stamps": {c: float(i) for c in cams}}))
        (ep / "ticks.jsonl").write_text("\n".join(lines) + "\n")
        (ep / "meta.json").write_text(json.dumps(
            {"eid": eid, "result": result, "ticks": n_ticks}))
    return run


def test_resolve_tasks():
    rows = [{"episode_index": 0, "tasks": ["pick the box"]},
            {"episode_index": 2, "tasks": []},
            {"episode_index": 3, "tasks": ["a", "b"]}]
    assert resolve_tasks(rows) == {0: "pick the box", 3: "a"}


def test_build_features():
    f = build_features({"camA": (64, 48)})
    assert f["action"] == {"dtype": "float32", "shape": (14,),
                           "names": ARM_JOINTS}
    assert f["observation.state"]["shape"] == (14,)
    assert f["observation.images.camA"] == {
        "dtype": "video", "shape": (64, 48, 3),
        "names": ["height", "width", "channels"]}


def test_manifest_card_section():
    """push 시 카드에 붙는 매핑 표(스펙 §5). push 는 절대 호출하지 않는다."""
    section = manifest_card_section({
        "episodes": [
            {"episode_index": 0, "source_eid": "episode_000000",
             "task": "pick the box"},
            {"episode_index": 1, "source_eid": "episode_000004",
             "task": "place the box"}],
        "rejected": [{"source_eid": "episode_000002", "reason": "tick 0개"}]})
    assert section.startswith("## Source episode mapping")
    assert "| episode_index | source_eid | task |" in section
    assert "| 0 | episode_000000 | pick the box |" in section
    assert "| 1 | episode_000004 | place the box |" in section
    assert "Rejected during pack: 1 episode(s)" in section
    # 거부 0개면 거부 줄 자체가 없다
    assert "Rejected" not in manifest_card_section(
        {"episodes": [], "rejected": []})


def test_pack_run_end_to_end(tmp_path):
    run = _make_raw(tmp_path)
    root = tmp_path / "out"
    manifest = pack_run(run, repo_id="test/rollout", root=root, push=False,
                        tasks={0: "pick the box", 1: "unused"})
    assert len(manifest["episodes"]) == 1          # success 만
    ent = manifest["episodes"][0]
    assert ent["source_eid"] == "episode_000000"
    assert ent["episode_index"] == 0 and ent["task"] == "pick the box"
    assert (run / "pack_manifest.json").exists()

    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset("test/rollout", root=root)
    assert ds.num_episodes == 1 and ds.num_frames == 3
    assert set(ds.meta.features) >= {
        "action", "observation.state",
        "observation.images.camA", "observation.images.camB"}
    item = ds[0]
    assert list(item["action"].shape) == [14]


def test_pack_run_rejects_missing_task(tmp_path):
    run = _make_raw(tmp_path)
    manifest = pack_run(run, repo_id="test/rollout2", root=tmp_path / "o2",
                        push=False, tasks={})      # task 없음 → 에피소드 거부
    assert manifest["episodes"] == []
    assert manifest["rejected"][0]["source_eid"] == "episode_000000"
    assert "task" in manifest["rejected"][0]["reason"]


def test_pack_run_repack_uses_new_root(tmp_path):
    """같은 root 로 재실행 → EEXIST 로 죽지 않고 -repack-2 새 디렉토리에 팩."""
    run = _make_raw(tmp_path)
    root = tmp_path / "out"
    m1 = pack_run(run, repo_id="test/repack", root=root, push=False,
                  tasks={0: "pick the box"})
    assert m1["root"] == str(root) and len(m1["episodes"]) == 1

    m2 = pack_run(run, repo_id="test/repack", root=root, push=False,
                  tasks={0: "pick the box"})
    assert m2["root"] != m1["root"]
    assert m2["root"].endswith("-repack-2")
    assert len(m2["episodes"]) == 1
    assert json.loads((run / "pack_manifest.json").read_text())["root"] == m2["root"]

    from lerobot.datasets import LeRobotDataset
    assert LeRobotDataset("test/repack", root=Path(m2["root"])).num_episodes == 1
    assert LeRobotDataset("test/repack", root=root).num_episodes == 1  # 1회차 보존


def test_pack_run_zero_success(tmp_path):
    """success 에피소드 0개 → 예외 없이 빈 manifest 를 파일로 남긴다."""
    run = _make_raw(tmp_path, results=(("episode_000000", "aborted"),
                                       ("episode_000001", "timeout")))
    manifest = pack_run(run, repo_id="test/zero", root=tmp_path / "o3",
                        push=False, tasks={0: "a", 1: "b"})
    assert manifest["episodes"] == []
    assert (run / "pack_manifest.json").exists()
    assert json.loads((run / "pack_manifest.json").read_text())["episodes"] == []


def test_pack_run_rejects_bad_qmeas_keeps_good(tmp_path):
    """B 의 q_meas 에 None → B 만 거부(clear_episode_buffer 실행), A 는 정상 팩."""
    run = _make_raw(tmp_path, results=TWO_SUCCESS)
    tj = run / "episode_000001" / "ticks.jsonl"
    recs = [json.loads(x) for x in tj.read_text().splitlines() if x]
    recs[1]["q_meas"][3] = None        # 중간 tick → 버퍼가 비지 않은 상태로 거부
    tj.write_text("\n".join(json.dumps(r) for r in recs) + "\n")

    root = tmp_path / "out"
    manifest = pack_run(run, repo_id="test/mixed", root=root, push=False,
                        tasks={0: "task a", 1: "task b"})
    assert [e["source_eid"] for e in manifest["episodes"]] == ["episode_000000"]
    assert len(manifest["rejected"]) == 1
    assert manifest["rejected"][0]["source_eid"] == "episode_000001"
    assert "None" in manifest["rejected"][0]["reason"]

    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset("test/mixed", root=root)
    assert ds.num_episodes == 1 and ds.num_frames == 3


def test_pack_run_first_episode_missing_frame(tmp_path):
    """첫 success 에피소드의 frame 0 누락 → run 전체가 죽지 않고 그것만 거부."""
    run = _make_raw(tmp_path, results=TWO_SUCCESS)
    (run / "episode_000000" / "cams" / "camB" / "000000.jpg").unlink()

    root = tmp_path / "out"
    manifest = pack_run(run, repo_id="test/probe", root=root, push=False,
                        tasks={0: "task a", 1: "task b"})
    assert [e["source_eid"] for e in manifest["episodes"]] == ["episode_000001"]
    assert manifest["rejected"][0]["source_eid"] == "episode_000000"
    assert (run / "pack_manifest.json").exists()

    from lerobot.datasets import LeRobotDataset
    assert LeRobotDataset("test/probe", root=root).num_episodes == 1
