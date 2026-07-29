"""recording.py 순수 로직 유닛."""
import json
from pathlib import Path

import numpy as np
import pytest

from rcv_worker_replay.limits import EXPECTED_JOINT_NAMES
from rcv_worker_replay.recording import (
    TickWriter, check_locked_pose, command_at, decode_image_msg,
    load_cameras_yaml, parse_end_choice, parse_start_choice, patch_meta,
    read_meta, read_ticks, select_episodes)


# ---- command_at ----

def test_command_at_waypoint_exact():
    t = [0.0, 1.0, 2.0]
    q = [[0.0] * 14, [1.0] * 14, [0.5] * 14]
    qd = [[0.0] * 14] * 3
    assert command_at(t, q, qd, 1.0) == pytest.approx([1.0] * 14)
    assert command_at(t, q, qd, 2.0) == pytest.approx([0.5] * 14)


def test_command_at_midpoint_zero_vel():
    # 양끝 속도 0 인 Hermite 중점 = (p0+p1)/2
    t = [0.0, 1.0]
    q = [[0.0] * 14, [1.0] * 14]
    qd = [[0.0] * 14] * 2
    assert command_at(t, q, qd, 0.5) == pytest.approx([0.5] * 14)


def test_command_at_clamps_out_of_range():
    t = [0.0, 1.0]
    q = [[0.1] * 14, [0.9] * 14]
    qd = [[0.0] * 14] * 2
    assert command_at(t, q, qd, -1.0) == pytest.approx([0.1] * 14)
    assert command_at(t, q, qd, 99.0) == pytest.approx([0.9] * 14)


def test_command_at_time_scale_stretches_time():
    # time_scale 2.0 → 실행 길이 2초, t_exec=1.0 이 원본 t=0.5 에 해당
    t = [0.0, 1.0]
    q = [[0.0] * 14, [1.0] * 14]
    qd = [[0.0] * 14] * 2
    assert command_at(t, q, qd, 1.0, time_scale=2.0) == pytest.approx([0.5] * 14)


def test_command_at_nonzero_t0():
    # traj.t 가 0 에서 시작하지 않아도 동작 (builders 와 동일하게 t-t[0] 기준)
    t = [5.0, 6.0]
    q = [[0.0] * 14, [1.0] * 14]
    qd = [[0.0] * 14] * 2
    assert command_at(t, q, qd, 1.0) == pytest.approx([1.0] * 14)


# ---- decode_image_msg ----

def test_decode_bgr8_with_row_padding():
    h, w = 2, 3
    step = w * 3 + 2                        # 행 끝 padding 2바이트
    row = bytes([255, 0, 0] * w) + b"\x00\x00"   # BGR 파랑
    img = decode_image_msg("bgr8", h, w, step, row * h)
    assert img.shape == (2, 3, 3) and img.dtype == np.uint8
    assert tuple(img[0, 0]) == (0, 0, 255)  # RGB 로 변환됨


def test_decode_rgba8_drops_alpha():
    h, w = 1, 2
    data = bytes([1, 2, 3, 9, 4, 5, 6, 9])
    img = decode_image_msg("rgba8", h, w, w * 4, data)
    assert img.shape == (1, 2, 3)
    assert tuple(img[0, 0]) == (1, 2, 3) and tuple(img[0, 1]) == (4, 5, 6)


def test_decode_unknown_encoding_raises():
    with pytest.raises(ValueError):
        decode_image_msg("mono16", 1, 1, 2, b"\x00\x00")


# ---- cameras.yaml ----

def test_load_cameras_yaml_ok(tmp_path):
    p = tmp_path / "cams.yaml"
    p.write_text("head: /zed/image_raw\nleft_wrist_a: /cam_la/image_raw\n")
    assert load_cameras_yaml(p) == {"head": "/zed/image_raw",
                                    "left_wrist_a": "/cam_la/image_raw"}


def test_load_cameras_yaml_rejects_bad(tmp_path):
    p = tmp_path / "cams.yaml"
    p.write_text("head: not_a_topic\n")
    with pytest.raises(ValueError):
        load_cameras_yaml(p)
    p.write_text("a: /t\nb: /t\n")          # 토픽 중복
    with pytest.raises(ValueError):
        load_cameras_yaml(p)


# ---- check_locked_pose ----

def test_check_locked_pose_pass_and_fail():
    locked = {"lift_joint": -0.15, "head_joint1": 0.0, "head_joint2": 0.0}
    js_ok = {"lift_joint": -0.155, "head_joint1": 0.02, "head_joint2": -0.01}
    assert check_locked_pose(js_ok, locked) == []
    js_bad = {"lift_joint": -0.30, "head_joint1": 0.02, "head_joint2": -0.01}
    errs = check_locked_pose(js_bad, locked)
    assert len(errs) == 1 and "lift_joint" in errs[0]


def test_check_locked_pose_missing_joint():
    errs = check_locked_pose({}, {"lift_joint": -0.15, "head_joint1": 0.0,
                                  "head_joint2": 0.0})
    assert len(errs) == 3


# ---- 프롬프트 파싱 / 에피소드 선택 ----

def test_parse_choices():
    assert parse_start_choice("") == "go"
    assert parse_start_choice(" S ") == "skip"
    assert parse_start_choice("q") == "quit"
    assert parse_start_choice("x") is None
    assert parse_end_choice("") == "next"
    assert parse_end_choice("r") == "retry"
    assert parse_end_choice("d") == "discard"
    assert parse_end_choice("q") == "quit"
    assert parse_end_choice("?") is None


def test_select_episodes_eid_resume_filter(tmp_path):
    paths = []
    for i in [2, 0, 1]:
        p = tmp_path / f"episode_{i:06d}.traj.json"
        p.write_text("{}")
        paths.append(p)
    sel = select_episodes(sorted(tmp_path.glob("*.traj.json")))
    assert [e for e, _ in sel] == ["episode_000000", "episode_000001",
                                   "episode_000002"]
    sel = select_episodes(sorted(tmp_path.glob("*.traj.json")),
                          done={"episode_000001"})
    assert [e for e, _ in sel] == ["episode_000000", "episode_000002"]
    sel = select_episodes(sorted(tmp_path.glob("*.traj.json")),
                          only={"episode_000002"})
    assert [e for e, _ in sel] == ["episode_000002"]


# ---- TickWriter / read_* ----

def test_tickwriter_roundtrip_and_stale(tmp_path):
    ep = tmp_path / "episode_000000"
    img = np.zeros((8, 8, 3), np.uint8)
    w = TickWriter(ep, ["camA", "camB"])
    w.write_tick(0.0, [0.1] * 14, [0.2] * 14, 0.01,
                 {"camA": (1.0, img), "camB": (1.0, img)})
    w.write_tick(1 / 15, [0.3] * 14, [0.4] * 14, 0.01,
                 {"camA": (1.0, img), "camB": (2.0, img)})   # camA stale
    w.finish({"eid": "episode_000000", "result": "success"})

    ticks = read_ticks(ep)
    assert len(ticks) == 2
    assert ticks[1]["i"] == 1 and ticks[1]["q_cmd"] == [0.3] * 14
    assert set(ticks[0]["cam_stamps"]) == {"camA", "camB"}
    meta = read_meta(ep)
    assert meta["result"] == "success" and meta["ticks"] == 2
    assert meta["stale"] == {"camA": 1, "camB": 0}
    assert (ep / "cams" / "camA" / "000001.jpg").exists()
    # samples 는 tracking_errors 입력 형식
    assert w.samples[0][0] == 0.0
    assert w.samples[0][1][EXPECTED_JOINT_NAMES[0]] == 0.2


def test_patch_meta(tmp_path):
    ep = tmp_path / "episode_000001"
    w = TickWriter(ep, ["camA"])
    w.finish({"result": "success"})
    patch_meta(ep, result="discarded")
    assert read_meta(ep)["result"] == "discarded"
