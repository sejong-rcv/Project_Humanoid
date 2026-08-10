"""Isaac Lab HDF5 → LeRobot v3 데이터셋.

**conda env ``lerobot``(py3.12 / lerobot 0.5.2)에서 실행한다** — sim에 의존하지 않는다:

  source /home/rcv/miniconda3/etc/profile.d/conda.sh && conda activate lerobot
  python scripts/convert_to_lerobot.py --hdf5 <녹화.hdf5> --root <출력 디렉토리>

입력 = ``record.py``가 쓴 HDF5 (``data/demo_N/obs/joint_pos`` 51D, ``data/demo_N/actions`` 39D).
출력 = ``observation.state`` + ``action``만 담은 데이터셋. 카메라 RGB는 없다 — XR teleop 세션이
성능상 카메라를 제거하기 때문이다(계획서 "스펙 대비 범위 노트").

리샘플링: 녹화 프레임 간격 = ``env.step`` 1회 = ``sim.dt × decimation`` = 0.02 s → **50 Hz**다
(계획서가 가정한 30 Hz가 아니다 — ``step_hz``는 벽시계 속도만 제한하고 프레임 간 sim 시간은
바꾸지 못한다). 50 Hz는 15 Hz의 정수배가 아니므로 정수 subsample 대신 1/fps 간격 시점마다 가장
가까운 원본 프레임을 고른다(타임스탬프 오차 ≤ 원본 주기의 절반 = 10 ms). 원본 주기는 HDF5의
``data.attrs["env_args"]/sim_args``에서 읽는다.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

STATE_KEY = "obs/joint_pos"
ACTION_KEY = "actions"
TASK = "igris_free_manipulation"  # LeRobot의 태스크(자연어 지시) 라벨

parser = argparse.ArgumentParser(description="Isaac Lab HDF5 -> LeRobot v3 데이터셋")
parser.add_argument("--hdf5", type=Path, required=True, help="record.py가 쓴 HDF5")
parser.add_argument("--repo_id", type=str, default="local/igris_c_teleop_v0")
parser.add_argument("--root", type=Path, required=True, help="출력 데이터셋 루트 디렉토리")
parser.add_argument("--fps", type=int, default=15, help="출력 데이터셋 프레임레이트")
args = parser.parse_args()


def resample_indices(n_src: int, source_hz: float, fps: int) -> np.ndarray:
    """1/fps 간격 시점마다 가장 가까운 원본 프레임 인덱스."""
    n_out = int(np.floor((n_src - 1) * fps / source_hz)) + 1
    return np.clip(np.rint(np.arange(n_out) * source_hz / fps).astype(int), 0, n_src - 1)


with h5py.File(args.hdf5, "r") as f:
    demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))
    if not demos:
        raise SystemExit(f"[FAIL] {args.hdf5}에 에피소드가 없다")

    sim_args = json.loads(f["data"].attrs["env_args"]).get("sim_args")
    if sim_args is None:
        raise SystemExit("[FAIL] HDF5에 sim_args가 없다 — record.py로 녹화한 파일인지 확인할 것")
    source_hz = 1.0 / (sim_args["dt"] * sim_args["decimation"])

    first = f[f"data/{demos[0]}"]
    state_dim = first[STATE_KEY].shape[1]
    action_dim = first[ACTION_KEY].shape[1]
    print(f"[convert] {len(demos)} 에피소드 | 원본 {source_hz:.1f}Hz → {args.fps}Hz | "
          f"state {state_dim}D, action {action_dim}D")

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        root=args.root,
        features={
            "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": None},
            "action": {"dtype": "float32", "shape": (action_dim,), "names": None},
        },
        use_videos=False,
    )

    for demo in demos:
        g = f[f"data/{demo}"]
        state = np.asarray(g[STATE_KEY], dtype=np.float32)
        actions = np.asarray(g[ACTION_KEY], dtype=np.float32)
        indices = resample_indices(min(len(state), len(actions)), source_hz, args.fps)
        for i in indices:
            dataset.add_frame({"observation.state": state[i], "action": actions[i], "task": TASK})
        dataset.save_episode()
        print(f"[convert]   {demo}: {len(state)} → {len(indices)} 프레임")

# finalize()를 빼면 parquet footer 메타데이터가 안 써져서 데이터셋을 다시 열 수 없다.
dataset.finalize()
print(f"[OK] LeRobot 데이터셋: {args.root} ({len(demos)} 에피소드)")
