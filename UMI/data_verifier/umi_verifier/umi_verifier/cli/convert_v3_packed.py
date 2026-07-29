"""LeRobot v3 packed-EE 데이터셋 → umi_verifier LeRobotDatasetSource 형식 변환.

입력: v3 data/chunk-*/file-*.parquet, 컬럼 `action`(16f: L[x,y,z,qx,qy,qz,qw,grip] + R[동일])
출력: <out>/meta/info.json {"fps": ...} + <out>/data/chunk-000/episode_{i:06d}.parquet
      컬럼: timestamp, left_ee_pose(7f [x,y,z,qw,qx,qy,qz]), right_ee_pose, left_gripper, right_gripper
주의: 쿼터니언 재배열 xyzw(입력) → wxyz(파이프라인 Pose 규약).

사용: ~/isaacsim/python.sh -m umi_verifier.cli.convert_v3_packed <v3_snapshot_dir> <out_dir> [--field action|observation.state]
주의: 왼쪽 EE z-180 보정(구 --left-z180)은 2026-07-13 VR 송신쪽 수정으로 제거됨 — 송신기가
      이미 정합된 쿼터니언을 내보내므로 변환은 순서 재배열(xyzw→wxyz)만 한다. 송신 수정
      이전에 기록된 구 데이터셋은 좌 EE 가 z-플립된 상태임에 유의.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    argv = sys.argv[1:]
    src, out = Path(argv[0]), Path(argv[1])
    field = argv[3] if len(argv) > 3 and argv[2] == "--field" else "action"
    fps = json.loads((src / "meta" / "info.json").read_text())["fps"]
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta" / "info.json").write_text(json.dumps({"fps": fps}))

    for f in sorted(glob.glob(str(src / "data" / "chunk-*" / "*.parquet"))):
        tbl = pq.read_table(f)
        a = np.array(tbl[field].to_pylist(), dtype=np.float64)      # (N,16)
        ts = np.array(tbl["timestamp"].to_pylist(), dtype=np.float64)
        eps = np.array(tbl["episode_index"].to_pylist())
        assert a.shape[1] == 16, a.shape
        for e in sorted(set(eps.tolist())):
            m = eps == e
            L, R = a[m, 0:8], a[m, 8:16]

            def pose7(P):  # [x,y,z,qx,qy,qz,qw] → [x,y,z,qw,qx,qy,qz], 쿼터니언 정규화
                q = P[:, [6, 3, 4, 5]]
                q /= np.linalg.norm(q, axis=1, keepdims=True)
                return np.concatenate([P[:, :3], q], axis=1)

            l7, r7 = pose7(L), pose7(R)
            t = ts[m] - ts[m][0]
            outtbl = pa.table({
                "timestamp": t,
                "left_ee_pose": list(l7),
                "right_ee_pose": list(r7),
                "left_gripper": L[:, 7],
                "right_gripper": R[:, 7],
            })
            dst = out / "data" / "chunk-000" / f"episode_{int(e):06d}.parquet"
            pq.write_table(outtbl, dst)
            # 검증용 요약
            hd = np.linalg.norm(l7[:, :3] - r7[:, :3], axis=1)
            v = np.linalg.norm(np.diff(l7[:, :3], axis=0), axis=1) / np.maximum(np.diff(t), 1e-9)
            print(f"ep{e}: {m.sum()}f {t[-1]:.1f}s | hand_dist [{hd.min():.3f},{hd.max():.3f}] "
                  f"| Lz [{l7[:,2].min():.3f},{l7[:,2].max():.3f}] Rz [{r7[:,2].min():.3f},{r7[:,2].max():.3f}] "
                  f"| L max_speed {v.max():.3f} m/s | NaN {int(np.isnan(a[m]).sum())} → {dst.name}")


if __name__ == "__main__":
    main()
