import numpy as np
import pytest


def test_measured_triangle_and_bisector_are_preserved():
    from experiments.preview_workcell_layout import layout_geometry
    g = layout_geometry()
    v, a, b = g['vertex'], g['roll_measure'], g['pallet_measure']
    assert np.linalg.norm(a-v) == pytest.approx(.29)
    assert np.linalg.norm(b-v) == pytest.approx(.32)
    assert np.linalg.norm(a-b) == pytest.approx(.41)
    assert np.linalg.norm(v) == pytest.approx(.32)
    assert v[0] > 0 and v[1] == 0
    assert g['roll_direction'][1] == pytest.approx(-g['pallet_direction'][1])
    assert np.dot(g['roll_normal'], -v) < 0  # volumes away from robot wedge
    assert np.dot(g['pallet_normal'], -v) < 0


def test_mirror_keeps_dimensions_and_open_front():
    from experiments.preview_workcell_layout import layout_geometry, rolltainer_beams
    a, b = layout_geometry(), layout_geometry(roll_left=False)
    for name in ('roll_measure', 'pallet_measure'):
        np.testing.assert_allclose(a[name]*[1,-1,1], b[name])
    beams = rolltainer_beams(.025)
    # No upper front crossbar, wall or central front post is invented.
    for center, size in beams:
        assert not (center[1] == 0 and center[2] > .1 and size[0] > .5)
    assert max(c[2]+s[2]/2 for c,s in beams) == pytest.approx(1.7)
