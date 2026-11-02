"""Audit saved offline artifacts and produce one local report with playable videos."""

import argparse
import hashlib
from html import escape
import json
from pathlib import Path

import numpy as np

from skill_orchestration.evaluate import evaluation_splits


def read(path):
    return json.loads(path.read_text())


def build(root):
    progress = read(root / "progress/report.json")
    partition = read(root / "analysis_data/partition.json")
    selected_hash = hashlib.sha256((root / "progress/selected.json").read_bytes()).hexdigest()
    assert selected_hash == progress["selected_artifact_sha256"]
    sparse = read(root / "sparse_actions_external/evaluation.json")
    assert sparse["completed_samples"] == sparse["expected_samples"] == 834
    assert set(sparse["source_episode_ids"]) == set(partition["external"])
    assert not sparse["ground_truth_action_used_as_input"]
    runs = {}
    for folder in ("shadow_real", "shadow_validation"):
        result = read(root / folder / "evaluation.json")
        assert result["checkpoint_sha256"] == sparse["checkpoint_sha256"]
        assert not result["macro_boundaries_used_for_dispatch"] and not result["recorded_actions_used_for_dispatch"]
        for episode in result["episodes"]:
            index = episode["source_episode_index"]
            assert index not in runs
            episode.update(evaluation_splits(index, result["model_size"], partition))
            assert episode["act_split"] != "training"
            trajectory = np.load(episode["trajectory"], allow_pickle=False)
            assert np.isfinite(trajectory["q_command"]).all()
            assert episode["within_joint_limits"]
            assert episode["max_command_velocity_rad_s"] <= 1.0 + 1e-7
            assert episode["max_nonhold_command_acceleration_rad_s2"] <= 2.0 + 1e-7
            runs[index] = episode
    assert all(runs[i]["final_phase"] == "DONE" for i in partition["validation"])
    assert runs[119]["act_calls"] == {"pick": 0, "place": 0}
    assert runs[68]["act_calls"]["place"] == 0
    videos = []
    for index in (4, 60, 68):
        folder = root / "videos" / f"episode_{index:03d}"
        render = read(folder / "render_receipt.json")
        video = folder / "skill_motion.mp4"
        assert render["video_sha256"] == hashlib.sha256(video.read_bytes()).hexdigest()
        assert render["input_sha256"] == hashlib.sha256(Path(runs[index]["trajectory"]).read_bytes()).hexdigest()
        assert render["frames"] == runs[index]["frames"]
        assert render["mj_step_calls"] == render["hardware_commands"] == 0
        videos.append({"source_episode_index": index, "path": str(video.relative_to(root)),
                       "frames": render["frames"], "duration_seconds": render["duration_seconds"],
                       "final_phase": runs[index]["final_phase"]})
    comparison = []
    for method in ("pose_rule", "logistic", "mlp"):
        row = progress["legal_sequence_results"][method]
        comparison.append({"method": method, "validation_timely_pairs": row["validation"]["both_handoffs_within_1s"],
                           "external_timely_pairs": row["external"]["both_handoffs_within_1s"]})
    full_validation_calls = sum(sum(runs[i]["act_calls"].values()) for i in partition["validation"])
    weighted_error = sum(runs[i]["actual_act_raw_arm_mae_rad"] * sum(runs[i]["act_calls"].values()) for i in partition["validation"]) / full_validation_calls
    summary = {
        "scope": "Offline implementation and validation; physical deployment readiness is not established",
        "source_episode_count": 200, "source_frames": 131422,
        "partition_counts": {k: len(v) for k, v in partition.items() if isinstance(v, list)},
        "architecture": "legal skill graph + small causal progress MLP + resident pick/place ACT + bounded joint bridges",
        "selected_progress_sha256": selected_hash, "supervisor_comparison": comparison,
        "causal_external": progress["legal_sequence_results"]["selected"]["external"],
        "actual_full_validation": {"source_ids": partition["validation"], "completed_recorded_cycles": 6,
                                   "actual_act_calls": full_validation_calls, "arm_mae_rad": weighted_error,
                                   "scope": "continuous temporal-ensemble ACT on prerecorded observations, contact gate explicitly bypassed"},
        "actual_shadow_episodes": list(runs.values()),
        "independent_external_actions": {"episodes": 139, "samples": 834, "metrics": sparse["summary"],
                                         "scope": sparse["scope"], "reset_before_every_sample": True},
        "gpu_policy_bank": sparse["policy_bank"], "videos": videos,
        "validation_negative_findings": [
            "External supervisor: six pick entries and27place entries missed (sixplace inheritedpickmiss), twoearlyplace transitions",
            "Independent external ACT armerror exceeds hold-current-state baseline; this does not establish physical task performance",
            "Recorded observations do not change in response to commands; rendering is kinematic, without boxcontact orbalance dynamics",
            "Contact success labels absent; default runtime requires separate evidence, bypassed only in offline diagnostics",
        ],
        "data_reproduction": str(root / "reproduction_verification.json"),
        "physical_robot_commands": 0, "artifact_audit": "passed",
    }
    (root / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    rows = "".join(f"<tr><td>{escape(r['method'])}</td><td>{r['validation_timely_pairs']}/6</td><td>{r['external_timely_pairs']}/139</td></tr>" for r in comparison)
    titles = {4: "기존 검증 · 원본 index004", 60: "학습에 없던 시연 · 원본 index060", 68: "Place 진입 거부 사례 · 원본 index068"}
    clips = "".join(f"<article><h2>{titles[v['source_episode_index']]}</h2><video controls preload='metadata' src='{escape(v['path'])}'></video><p>{v['frames']} frames · {v['duration_seconds']:.2f}s · 마지막 상태 {escape(v['final_phase'])}</p></article>" for v in videos)
    arm = sparse["summary"]["all"]["arms14"]
    html = f"""<!doctype html><html lang='ko'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>
<title>Pick · Place Skill Validation</title><style>
body{{font:17px/1.65 system-ui,sans-serif;background:#101721;color:#e6edf5;max-width:1100px;margin:auto;padding:30px}}
h1,h2{{line-height:1.3}} .flow,article,.metric{{padding:22px;background:#1b2735;border-radius:12px;margin:22px 0}}
.warning{{border-left:4px solid #f3bb68;padding:14px 20px;background:#302b24}} video{{width:100%;border-radius:8px}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:12px;border-bottom:1px solid #425165}}
a{{color:#8dc7ff}} small{{color:#a5b7cb}}
</style><h1>Pick·Place 스킬 실행기와 검증 영상</h1>
<p>두 60개 ACT best 모델을 GPU에 상주시킨 상태에서 정책과 관절 이동 스킬을 호출했습니다.</p>
<div class='flow'>중립 → 허리·팔 정렬 → PICK ACT → 운반 자세 유지·yaw 회전 → PLACE ACT → 중립 복귀</div>
<p class='warning'>오프라인 연결 구조 검증은 완료했습니다. 실제 작업 성공을 입증한 결과는 아닙니다.
영상의 왼쪽은 기록 관절, 오른쪽은 실제 ACT·연결 스킬 명령입니다. 입력 영상은 녹화본이고 물체 접촉·균형은 시뮬레이션하지 않았습니다.</p>
<h2>전환 판정 비교</h2><p>두 종료 시점 모두 원본 ±1초 안에 일치한 에피소드 수입니다. 물리적 성공률이 아닙니다.</p>
<table><tr><th>방법</th><th>기존 검증</th><th>미학습 원본</th></tr>{rows}</table>
<p>MLP 외부 결과: pick 진입 누락6, place 진입 누락27(앞선pick누락6포함), place 조기전환2.
임계값을 외부 평가에 맞춰 조정하지 않았습니다.</p>
<h2>실제 ACT 추론</h2><p>기존 검증6개 전체 실행은 중립 복귀까지 완료했고 실제ACT호출은 {full_validation_calls}회였습니다.
별도 미학습139개·834개 독립 프레임의 팔14축 MAE는 ACT <strong>{arm['act']['mae_rad']:.5f}rad</strong>,
현재자세유지 기준선 <strong>{arm['hold_current_measured_state']['mae_rad']:.5f}rad</strong>입니다.
현재 ACT가 이 기준선보다 오차가 커서 실기 적용 성능이 충분하다고 결론내릴 수 없습니다.
정지 기준선은 작업을 완수하지 못하며, 이 수치는 표본마다 초기화한 단일관측 지표입니다.</p>
{clips}<p><a href='report.json'>전체 수치·전환 로그 참조</a> · <a href='progress/causal_events.csv'>전 에피소드 전환 결과</a> ·
<a href='sparse_actions_external/per_frame_errors.csv'>834개 ACT 오차</a></p>
<small>Fit48 / calibration6 / validation6 / external139 / neutral-negative1. 실제 로봇 명령0회.</small></html>"""
    (root / "report.html").write_text(html)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    summary = build(args.root)
    print(json.dumps({"artifact_audit": summary["artifact_audit"], "full_validation": summary["actual_full_validation"], "report": str(args.root / "report.html")}, indent=2))


if __name__ == "__main__":
    main()
