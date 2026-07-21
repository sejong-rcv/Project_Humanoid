import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from umi_verifier.types import EpisodeMeta, TrajectoryFrame, Pose

class LeRobotDatasetSource:
    def __init__(self, root, cfg: dict):
        self.root = Path(root)
        self.cols = cfg["lerobot"]["columns"]
        info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = float(info["fps"])
        self._files = sorted(self.root.glob("data/chunk-*/episode_*.parquet"))

    def episodes(self):
        for f in self._files:
            n = pq.ParquetFile(f).metadata.num_rows
            yield EpisodeMeta(episode_id=f.stem, num_frames=n, fps=self.fps)

    def frames(self, episode_id: str):
        f = next(p for p in self._files if p.stem == episode_id)
        tbl = pq.read_table(f)
        ts = tbl[self.cols["timestamp"]].to_pylist()
        lp = tbl[self.cols["left_pose"]].to_pylist()
        rp = tbl[self.cols["right_pose"]].to_pylist()
        lg = tbl[self.cols["left_grip"]].to_pylist() if self.cols["left_grip"] in tbl.column_names else [None] * len(ts)
        rg = tbl[self.cols["right_grip"]].to_pylist() if self.cols["right_grip"] in tbl.column_names else [None] * len(ts)
        for i in range(len(ts)):
            yield TrajectoryFrame(
                t=float(ts[i]),
                left_pose=Pose.from_array7(lp[i]), right_pose=Pose.from_array7(rp[i]),
                left_grip=lg[i], right_grip=rg[i])
