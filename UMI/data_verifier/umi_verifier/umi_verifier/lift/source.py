"""head_pose 컬럼까지 읽는 LeRobot 소스 (add-on — 기존 lerobot_source.py 무수정).

packed 데이터셋(convert_v3_packed_head 출력)의 head_pose(7f [x,y,z,qw,qx,qy,qz])를
HeadTrajectoryFrame.head_pose 로 담는다. 컬럼이 없으면 명확히 실패한다 —
lift 파이프라인은 head 없이 동작할 수 없다.
"""
import pyarrow.parquet as pq

from umi_verifier.lift.types import HeadTrajectoryFrame
from umi_verifier.sources.lerobot_source import LeRobotDatasetSource
from umi_verifier.types import Pose


class LeRobotHeadSource(LeRobotDatasetSource):
    def frames(self, episode_id: str):
        f = next(p for p in self._files if p.stem == episode_id)
        tbl = pq.read_table(f)
        head_col = self.cols.get("head_pose", "head_pose")
        if head_col not in tbl.column_names:
            raise ValueError(f"{f.name}: head_pose 컬럼({head_col!r}) 없음 — "
                             "convert_v3_packed_head 로 변환한 데이터셋인지 확인")
        heads = tbl[head_col].to_pylist()
        for i, fr in enumerate(super().frames(episode_id)):
            yield HeadTrajectoryFrame(
                t=fr.t, left_pose=fr.left_pose, right_pose=fr.right_pose,
                left_grip=fr.left_grip, right_grip=fr.right_grip,
                head_pose=Pose.from_array7(heads[i]))
