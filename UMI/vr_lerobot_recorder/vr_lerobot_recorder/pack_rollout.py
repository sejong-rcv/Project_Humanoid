"""raw rollout run 디렉토리 → LeRobotDataset v3.0 팩 + task 매핑 + push.

rollout_recorder(ROS2 py3.10)가 남긴 raw(rollout_raw/v1)를 lerobot venv(py3.12)에서
변환한다. task 는 소스 데이터셋(v3.0) meta 에서 에피소드별로 읽는다(스펙 §5).
result != success 에피소드는 자동 제외. 팩은 raw 불변이므로 언제든 재실행 가능.

사용:
  .venv/bin/python -m vr_lerobot_recorder.pack_rollout --run-dir <dir> [--push]
      [--repo-id u/n] [--source <root|repo_id>] [--root DIR] [--tasks-json f.json]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ARM_JOINTS = [f"arm_l_joint{i}" for i in range(1, 8)] + \
             [f"arm_r_joint{i}" for i in range(1, 8)]


def resolve_tasks(episode_rows):
    """[{'episode_index': i, 'tasks': [...]}...] → {i: 첫 task}. 빈 tasks 는 생략."""
    out = {}
    for row in episode_rows:
        ts = row.get("tasks") or []
        if ts:
            out[int(row["episode_index"])] = str(ts[0])
    return out


def load_source_tasks(source):
    """source(로컬 dataset root 또는 HF repo_id) → {episode_index: task}."""
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    p = Path(source).expanduser()
    if p.exists():
        meta = LeRobotDatasetMetadata(repo_id=p.name, root=p)
    else:
        meta = LeRobotDatasetMetadata(repo_id=source)
    eps = meta.episodes
    rows = list(eps.values()) if isinstance(eps, dict) else list(eps)
    return resolve_tasks(rows)


def build_features(cam_shapes):
    feats = {
        "action": {"dtype": "float32", "shape": (14,), "names": ARM_JOINTS},
        "observation.state": {"dtype": "float32", "shape": (14,),
                              "names": ARM_JOINTS},
    }
    for name, (h, w) in sorted(cam_shapes.items()):
        feats[f"observation.images.{name}"] = {
            "dtype": "video", "shape": (h, w, 3),
            "names": ["height", "width", "channels"]}
    return feats


def _episode_dirs(run_dir):
    """meta.json 있는 하위 디렉토리(eid 정렬). (dir, meta) 목록."""
    out = []
    for d in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        mp = d / "meta.json"
        if mp.exists():
            out.append((d, json.loads(mp.read_text())))
    return out


def _read_rgb(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _probe_cam_shapes(ok, cam_names):
    """ok 중 카메라 **전부**의 frame 0 을 읽을 수 있는 첫 에피소드로 {cam: (h, w)}.

    프로브 실패 에피소드는 건너뛴다 — 본 루프에서 평소대로 거부되어 manifest.rejected
    에 남는다(스펙 §6: 에피소드 단위 거부, 나머지는 계속). 전부 실패하면 None.
    """
    for d, _ in ok:
        shapes = {}
        try:
            for c in cam_names:
                h, w = _read_rgb(d / "cams" / c / "000000.jpg").shape[:2]
                shapes[c] = (h, w)
        except (FileNotFoundError, ValueError):
            continue
        return shapes
    return None


def _free_root(root, repo_id):
    """비어 있는 출력 root 를 고른다. 기존 출력은 절대 지우거나 건드리지 않는다.

    LeRobotDataset.create 는 root 를 exist_ok=False 로 mkdir 하므로 같은 root 재사용은
    FileExistsError 로 죽는다. 스펙 §5("팩은 언제든 재실행 가능 — raw 불변, 출력은 새
    디렉토리")대로 이미 존재하면 <root>-repack-N (N=2,3,…) 중 첫 빈 경로를 쓴다.
    """
    from lerobot.utils.constants import HF_LEROBOT_HOME
    base = Path(root) if root is not None else Path(HF_LEROBOT_HOME) / repo_id
    if not base.exists():
        return base
    n = 2
    while (cand := base.with_name(f"{base.name}-repack-{n}")).exists():
        n += 1
    print(f"[pack] 기존 출력 존재 → 새 디렉토리 사용: {cand}")
    return cand


def manifest_card_section(manifest):
    """manifest → 데이터셋 카드에 붙일 소스 매핑 표 마크다운(스펙 §5 추적성)."""
    lines = ["## Source episode mapping", "",
             "| episode_index | source_eid | task |", "|---|---|---|"]
    for e in manifest["episodes"]:
        lines.append(f"| {e['episode_index']} | {e['source_eid']} | {e['task']} |")
    if manifest["rejected"]:
        lines += ["", f"Rejected during pack: {len(manifest['rejected'])} "
                      "episode(s) — see `pack_manifest.json`."]
    return "\n".join(lines) + "\n"


def _append_card_section(repo_id, manifest):
    """push 된 데이터셋 카드에 매핑 표를 덧붙인다.

    push 자체는 이미 성공했으므로 카드 갱신 실패는 경고로만 남기고 팩을 죽이지 않는다.
    huggingface_hub 1.24.0 확인: DatasetCard.repo_type=='dataset' 이라 load 는 repo_id
    만으로 되고, .text 는 YAML 헤더를 뺀 본문 인스턴스 속성이다.
    """
    try:
        from huggingface_hub import DatasetCard
        card = DatasetCard.load(repo_id)
        card.text += "\n" + manifest_card_section(manifest)
        card.push_to_hub(repo_id, repo_type="dataset")
        print("[pack] 데이터셋 카드에 소스 매핑 표 추가")
    except Exception as e:
        print(f"[경고] 데이터셋 카드 갱신 실패(push 자체는 성공): {e}")


def pack_run(run_dir, repo_id=None, source=None, root=None, push=False,
             tasks=None):
    """raw run 디렉토리를 LeRobotDataset 으로 팩. manifest dict 반환.

    tasks: {episode_index: task} 직접 주입(테스트/오버라이드). None 이면
    source(기본 run_meta.source_dataset)에서 load_source_tasks 로 읽는다.
    """
    from lerobot.datasets import LeRobotDataset, VideoEncodingManager

    run_dir = Path(run_dir)
    run_meta = json.loads((run_dir / "run_meta.json").read_text())
    repo_id = repo_id or run_meta["repo_id"]
    cam_names = sorted(run_meta["cameras"])
    if tasks is None:
        tasks = load_source_tasks(source or run_meta["source_dataset"])

    ok = [(d, m) for d, m in _episode_dirs(run_dir) if m.get("result") == "success"]
    manifest = {"repo_id": repo_id, "root": None, "episodes": [], "rejected": []}
    if not ok:
        print("[pack] success 에피소드 0개 — 팩할 것이 없음")
        (run_dir / "pack_manifest.json").write_text(
            json.dumps(manifest, indent=1, ensure_ascii=False))
        return manifest

    cam_shapes = _probe_cam_shapes(ok, cam_names)
    if cam_shapes is None:
        for d, _ in ok:
            manifest["rejected"].append(
                {"source_eid": d.name,
                 "reason": "frame 0 이미지 없음 — 카메라 형상 미확인"})
        print("[pack] 모든 success 에피소드의 frame 0 이미지 누락 — 팩할 것이 없음")
        (run_dir / "pack_manifest.json").write_text(
            json.dumps(manifest, indent=1, ensure_ascii=False))
        return manifest
    features = build_features(cam_shapes)

    root = _free_root(root, repo_id)
    manifest["root"] = str(root)
    dataset = LeRobotDataset.create(
        repo_id, int(run_meta["fps"]), root=root,
        robot_type=run_meta.get("robot_type", "rcv_worker"),
        features=features, use_videos=True)

    with VideoEncodingManager(dataset):
        for d, m in ok:
            idx = int(d.name.rsplit("_", 1)[-1])
            task = tasks.get(idx)
            if task is None:
                manifest["rejected"].append(
                    {"source_eid": d.name,
                     "reason": f"소스 meta 에 episode_index={idx} 의 task 없음"})
                print(f"[pack] {d.name}: 거부 — task 미해석")
                continue
            ticks = [json.loads(line) for line in
                     (d / "ticks.jsonl").read_text().splitlines() if line]
            if not ticks:
                manifest["rejected"].append(
                    {"source_eid": d.name, "reason": "tick 0개"})
                continue
            try:
                for rec in ticks:
                    if any(v is None for v in rec["q_meas"]):
                        raise ValueError(f"tick {rec['i']}: q_meas 에 None")
                    frame = {
                        "action": np.asarray(rec["q_cmd"], np.float32),
                        "observation.state": np.asarray(rec["q_meas"],
                                                        np.float32),
                        "task": task,
                    }
                    for c in cam_names:
                        frame[f"observation.images.{c}"] = _read_rgb(
                            d / "cams" / c / f"{rec['i']:06d}.jpg")
                    dataset.add_frame(frame)
            except (FileNotFoundError, ValueError) as e:
                dataset.clear_episode_buffer()
                manifest["rejected"].append(
                    {"source_eid": d.name, "reason": str(e)})
                print(f"[pack] {d.name}: 거부 — {e}")
                continue
            dataset.save_episode()
            manifest["episodes"].append(
                {"episode_index": dataset.num_episodes - 1,
                 "source_eid": d.name, "task": task})
            print(f"[pack] {d.name} → episode {dataset.num_episodes - 1} "
                  f"({len(ticks)}f, task={task!r})")

    dataset.finalize()
    (run_dir / "pack_manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"[pack] 완료: {len(manifest['episodes'])} 에피소드, "
          f"거부 {len(manifest['rejected'])} → {dataset.root}")
    if push:
        if manifest["episodes"]:
            dataset.push_to_hub(private=False)
            print(f"[pack] push 완료: https://huggingface.co/datasets/{repo_id}")
            _append_card_section(repo_id, manifest)
        else:
            print("[pack] push 생략 — 에피소드 0개")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--repo-id", default=None, help="기본: run_meta.json 의 repo_id")
    ap.add_argument("--source", default=None,
                    help="task 소스 데이터셋 root/repo_id (기본: run_meta)")
    ap.add_argument("--root", default=None, help="로컬 데이터셋 저장 경로")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--tasks-json", default=None,
                    help='{"0": "task", ...} 직접 지정 (테스트/오버라이드)')
    args = ap.parse_args()
    tasks = None
    if args.tasks_json:
        tasks = {int(k): v for k, v in
                 json.loads(Path(args.tasks_json).read_text()).items()}
    try:
        manifest = pack_run(Path(args.run_dir), repo_id=args.repo_id,
                            source=args.source, root=args.root,
                            push=args.push, tasks=tasks)
    except Exception as e:
        print(f"[pack 실패] {e}")
        sys.exit(1)
    sys.exit(0 if manifest["episodes"] else 2)


if __name__ == "__main__":
    main()
