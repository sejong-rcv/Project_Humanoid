import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from umi_verifier.cli.convert_v3_packed_head import convert


def _v3(root, n=4):
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"fps": 15}))
    rows = []
    for i in range(n):
        ee = [0.6, 0.2, 0.95, 0.0, 0.0, 0.0, 1.0, 0.0]              # xyzw 항등회전 + grip
        head = [0.13, -0.01, 1.4 + 0.01 * i, 0.0, 0.3, 0.0, 0.954]  # 미정규화 quat
        rows.append(ee + ee + head)
    tbl = pa.table({"action": rows,
                    "timestamp": [i / 15 for i in range(n)],
                    "episode_index": [0] * n})
    pq.write_table(tbl, root / "data" / "chunk-000" / "file-000.parquet")


def test_convert_head(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _v3(src)
    written = convert(src, out)
    assert [p.name for p in written] == ["episode_000000.parquet"]
    tbl = pq.read_table(written[0])
    assert "head_pose" in tbl.column_names
    h = np.array(tbl["head_pose"].to_pylist())
    assert h.shape == (4, 7)
    # xyzw → wxyz 재배열: w(입력 마지막)가 인덱스 3 으로 + 정규화
    assert h[0, 3] == pytest.approx(0.954 / np.linalg.norm([0.0, 0.3, 0.0, 0.954]))
    assert np.allclose(np.linalg.norm(h[:, 3:], axis=1), 1.0)
    assert h[3, 2] == pytest.approx(1.43)
    assert json.loads((out / "meta" / "info.json").read_text())["fps"] == 15


def test_wrong_action_width_asserts(tmp_path):
    """16f(구 EE-only) 데이터셋은 23f assert 로 즉시 실패해야 한다."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "meta").mkdir()
    (src / "data" / "chunk-000").mkdir(parents=True)
    (src / "meta" / "info.json").write_text(json.dumps({"fps": 15}))
    ee = [0.6, 0.2, 0.95, 0.0, 0.0, 0.0, 1.0, 0.0]
    tbl = pa.table({"action": [ee + ee], "timestamp": [0.0], "episode_index": [0]})
    pq.write_table(tbl, src / "data" / "chunk-000" / "file-000.parquet")
    with pytest.raises(AssertionError, match="23f"):
        convert(src, out)
