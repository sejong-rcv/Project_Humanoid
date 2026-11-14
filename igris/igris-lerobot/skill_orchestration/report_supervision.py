"""Assemble auditable offline supervision results and locally rendered videos."""

import argparse
import hashlib
import html
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(headers, rows):
    def cells(values, tag):
        return "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in values)
    return "<table><thead><tr>" + cells(headers, "th") + "</tr></thead><tbody>" + "".join(
        "<tr>" + cells(row, "td") + "</tr>" for row in rows) + "</tbody></table>"


def plot_yaw(root, simulation_path, replay_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(12, 6.5), constrained_layout=True)
    for axis, path, title in zip(axes, [simulation_path, replay_path], [
            "MuJoCo: three cycles, measured joints follow skill commands",
            "Recorded episode 004: playback continues; supervisor holds after missing place entry"]):
        with np.load(path) as data:
            axis.plot(data["time"], data["q_command"][:, 0], label="Command yaw", lw=1.7)
            axis.plot(data["time"], data["q_reference"][:, 0], label="Simulated / recorded yaw", lw=1.2, alpha=.8)
            states = data["skill"]
            for name, color in [("PICK_ACT", "#4baf80"), ("PLACE_ACT", "#ae7bd3"), ("HOLD_LOADED", "#e7994d")]:
                selected = np.asarray(states) == name
                indices = np.flatnonzero(selected)
                if len(indices):
                    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
                    for i, group in enumerate(groups):
                        axis.axvspan(data["time"][group[0]], data["time"][group[-1]], color=color,
                                     alpha=.16, label=name if i == 0 else None)
        axis.set(title=title, xlabel="Time (s)", ylabel="Waist yaw (rad)")
        axis.grid(alpha=.2)
        axis.legend(loc="upper right", fontsize=8, ncol=2)
    figure.savefig(root / "yaw_comparison.png", dpi=150)
    figure.savefig(root / "yaw_comparison.svg")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--simulation", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    simulation_file = args.simulation / "simulation_report.json"
    replay_file = args.replay / "replay_report.json"
    simulation = json.loads(simulation_file.read_text())
    replay = json.loads(replay_file.read_text())
    if simulation["status"] != "passed" or replay["status"] != "completed_shadow_evaluation":
        raise ValueError("Report requires finished simulation and replay artifacts")
    if not replay["implementation_unchanged_during_run"]:
        raise ValueError("Replay implementation changed during evaluation")
    xml = ET.parse(root / "framework_pytest.xml")
    suites = list(xml.getroot().iter("testsuite"))
    tests = {key: sum(int(s.get(key, 0)) for s in suites) for key in ("tests", "failures", "errors", "skipped")}
    if tests["failures"] or tests["errors"]:
        raise ValueError("Behavior checks contain failures")
    videos = {}
    titles = {"nominal": "정상 3회 반복", "stop_empty": "빈손 정지: 감속 후 중립 복귀",
              "stop_held": "적재 상태 정지: 감속 후 자세 유지", "replay_004": "원본 검증004: place 진입 보류"}
    for name, title in titles.items():
        receipt_path = root / "videos" / name / "render_receipt.json"
        receipt = json.loads(receipt_path.read_text())
        if digest(receipt["video"]) != receipt["video_sha256"]:
            raise ValueError("Rendered video hash mismatch")
        videos[name] = dict(title=title, receipt=str(receipt_path), video=receipt["video"],
                            sha256=receipt["video_sha256"], seconds=receipt["duration_seconds"])
    nominal = simulation["results"][0]
    summary = {
        "status": "completed_offline_framework_validation", "physical_robot_commands": 0,
        "hardware_ready": False, "actual_act_evaluated_in_this_experiment": False,
        "tests": tests, "simulation_passed": simulation["passed_scenarios"],
        "simulation_scenarios": simulation["scenario_count"], "mj_step_calls": simulation["mj_step_calls"],
        "nominal_completed_cycles": nominal["completed_cycles"],
        "nominal_joint_tracking_rmse_rad": nominal["joint_tracking_rmse_rad"],
        "max_command_velocity_rad_s": max(x["maximum_command_velocity_rad_s"] for x in simulation["results"]),
        "max_command_acceleration_rad_s2": max(x["maximum_command_acceleration_rad_s2"] for x in simulation["results"]),
        "replay_summary": replay["summary"], "videos": videos,
        "limits": ["ACT success supplied by explicit prototypes/recorded actions",
                   "Contact and object signals are controlled fixtures, not verified image perception",
                   "MuJoCo uses fixed base, ideal servo and disabled collisions; no payload-contact/balance/torque validation",
                   "Original-time replay does not react to commands and did not complete a full cycle"],
        "inputs": {str(p): digest(p) for p in (simulation_file, replay_file, root / "framework_pytest.xml")},
    }
    plot_yaw(root, args.simulation / "nominal_three_cycles/trajectory.npz", args.replay / "assumed_success/episode_004.npz")
    (root / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    scenario_rows = [(x["scenario"], "통과" if x["passed"] else "실패", x["final_state"],
                      x["completed_cycles"], " → ".join(c["skill"] for c in x["policy_invocations"]) or "없음")
                     for x in simulation["results"]]
    replay_rows = [(name, x["episodes"], x["episodes_invoking_pick"], x["episodes_invoking_place"],
                    x["completed_cycles"], " / ".join(f"{k}: {v}" for k, v in x["final_states"].items()))
                   for name, x in replay["summary"].items()]
    media = "".join(f'<article><h3>{title}</h3><video controls preload="metadata" src="videos/{name}/skill_motion.mp4"></video></article>'
                    for name, title in titles.items())
    page = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Pick/place 감독기 검증</title><style>
body{{font:16px/1.65 system-ui,sans-serif;max-width:1180px;margin:32px auto;padding:0 20px;color:#243047;background:#f6f8fb}}
h1,h2,h3{{line-height:1.3;color:#132640}}h2{{margin-top:38px}}.banner,article{{background:white;border:1px solid #dce3ed;border-radius:12px;padding:20px;margin:18px 0}}
.metrics{{font-size:21px;font-weight:650}}table{{width:100%;border-collapse:collapse;background:white;font-size:14px}}th,td{{padding:9px;border:1px solid #dde4ed;text-align:left;vertical-align:top}}th{{background:#eaf0f8}}
video,img{{width:100%;max-width:100%;border-radius:6px}}code{{background:#e8edf4;padding:2px 4px}}a{{color:#235ca8}}.note{{border-left:4px solid #d39b3b;padding-left:14px}}</style>
<h1>Pick/place 감독기 구현과 오프라인 검증</h1>
<div class="banner"><div class="metrics">코드 {tests['tests']}개 통과 · MuJoCo {simulation['passed_scenarios']}/{simulation['scenario_count']} · 정상 반복 3회 · 실제 로봇 명령 0회</div>
<p>ACT와 관절 연결 스킬을 선택하고, 파지·해제·물체·목적지 근거에 따라 진행·대기·감속·복귀를 결정한다.</p></div>
<p><b>구현:</b> 시각을 맞춘 센서 입력과 비동기 추론, 독립100Hz 명령 실행기, 회차·물체·공간별 유효기간이 있는 증거, 조건부 반복 감독기.
Pick yaw +0.844 → 운반 자세 → place yaw −1.266 → 정상 해제 확인 → 중립0 순서다.</p>
<p class="note"><b>검증 범위:</b> ACT 성공은 가정했다. 시뮬레이터는 실제 관절 동역학을 계산하지만 고정 base·이상적 서보·비충돌 모델이며,
촉각과 물체 상태는 명시적 시험 입력이다. 상자를 실제로 잡는 접촉 물리, 균형, 영상 인식, 실물 작업 성공을 검증한 결과가 아니다.</p>
<h2>시뮬레이터와 원본 재생의 차이</h2>
<img src="yaw_comparison.png" alt="명령과 관측 waist yaw 비교">
<p>원본 validation6에서는 pick 6/6, place 0/6이었다. 안전한 진입 조건을 통과하지 못해 보류했다.
현재 속도 제한에서 연결 궤적은 약7.9초가 필요하지만, 녹화 속 진입 자세는 더 먼저 지나간다.
원본 재생은 명령에 따라 다음 관측이 바뀌지 않으며, 이 결과를 전체 작업 성공으로 세지 않았다.
MuJoCo에서는 관절이 연결 명령을 따라가므로 실제 진입 도착을 확인한 뒤 다음 모델을 호출했다.</p>
<h2>동작 영상</h2>{media}
<h2>시뮬레이터 시험</h2>{table(['사례','판정','마지막 감독 상태','완료 회차','ACT 호출 순서'], scenario_rows)}
<p>실제 mj_step {simulation['mj_step_calls']:,}회. 정상 반복의 관절 추종 RMSE {nominal['joint_tracking_rmse_rad']:.5f} rad,
최대 오차 {nominal['maximum_joint_tracking_error_rad']:.5f} rad. 명령 제한은 0.5 rad/s와1 rad/s²를 수치 오차 범위에서 만족했다.
실제 시뮬레이터 관절의 속도·가속도 제한 인증과 구분한다.</p>
<p>센서가 멈추면 감독 상태는 새 관측을 기다리는 STOPPING일 수 있다. 감독기가 멈추면 마지막 상태 표시가 PICK_ACT일 수 있지만,
독립 실행기는 명령 만료 후 감속해 HOLD에 도달한다. 상태 이름만으로 이동 중이라고 판단하지 않는다.</p>
<h2>원본 146개 재생</h2>{table(['증거 모드/분할','원본 수','Pick 호출','Place 호출','완료 회차','최종 상태'], replay_rows)}
<p>교정된 원시 촉각과 장면 라벨이 없는 기본 모드에서는 모든146개에서 ACT를 차단했다.
가정 모드에서는 현재 기록 action이 ACT를 대신하며, 학습된 자세 완료 신호 이후에만 성공 시험 입력을 만든다.
원본 q와 시각을 그대로 사용했고 미래 macro 구간은 감독기 입력으로 사용하지 않았다. 이번 실험에서 실제 ACT 추론이나 재학습은 하지 않았다.</p>
<h2>기록</h2><p><a href="report.json">통합 JSON</a> · <a href="{args.simulation.relative_to(root)}/simulation_report.json">시뮬레이터 상세</a> ·
<a href="{args.replay.relative_to(root)}/replay_report.json">원본 재생 상세</a> · <a href="framework_pytest.xml">코드 검사</a> ·
<a href="realtime/watchdog_receipt.json">독립 감속 기록</a> · <a href="yaw_comparison.svg">그래프 SVG</a></p>
<p>기존 학습과 원본 데이터를 보존했다. 실제 운용에는 교정된 촉각과 장면 추적기의 SceneSignals 연결 및 별도의 실제 로봇 검증이 필요하다.</p></html>'''
    (root / "report.html").write_text(page)
    print(json.dumps({"report": str(root / "report.html"), "tests": tests,
                      "simulation": f"{simulation['passed_scenarios']}/{simulation['scenario_count']}"}))


if __name__ == "__main__":
    main()
