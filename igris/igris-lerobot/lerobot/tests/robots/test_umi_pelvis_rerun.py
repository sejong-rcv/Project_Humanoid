"""Run: uv run --no-sync --with yourdfpy python tests/robots/test_umi_pelvis_rerun.py."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/igris"))
from view_umi_pelvis_rerun import align_to_pelvis, pelvis_basis, pose_matrices


def check():
    # Different tracker/EE orientations must not turn an upward lift sideways.
    raw = np.array([[2, -1, 1.5, 0, 0, 1, 0], [2.2, -1.3, 1.6, 0.5, 0.5, 0.5, 0.5]])
    original = raw.copy()
    anchor = pose_matrices([[0.3, 0.2, 0.15, 0, 0, 0, 1]])[0]
    pair = {"left": raw.copy(), "right": raw.copy()}
    pair["right"][:, 2] -= 0.4
    basis = pelvis_basis(pair)
    np.testing.assert_allclose(basis @ [0, 1, 0], [0, 0, 1])
    np.testing.assert_allclose(basis @ [0, 0, 1], [0, 1, 0])
    np.testing.assert_allclose(np.linalg.det(basis), 1)
    aligned = align_to_pelvis(raw, anchor, basis)
    np.testing.assert_allclose(aligned[0], [0.3, 0.2, 0.15, 0, 0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(aligned[1, :3], [0.1, 0.3, -0.15], atol=1e-6)
    source = pose_matrices(raw)
    actual = pose_matrices(aligned)
    np.testing.assert_allclose(
        actual[:, :3, :3] @ actual[0, :3, :3].T,
        basis @ source[:, :3, :3] @ source[0, :3, :3].T @ basis.T,
        atol=1e-6,
    )
    np.testing.assert_array_equal(raw, original)
    shifted_world = raw.copy()
    shifted_world[:, :3] += [10, -3, 2]
    np.testing.assert_allclose(align_to_pelvis(shifted_world, anchor, basis), aligned, atol=1e-6)
    try:
        align_to_pelvis(np.zeros((2, 7)), anchor, basis)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid source quaternions were accepted")
    print("Pelvis anchoring, common gravity axis, orientation deltas and source preservation passed")


if __name__ == "__main__":
    check()
