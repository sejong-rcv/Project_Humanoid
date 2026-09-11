import numpy as np
import pytest
import trimesh


def test_minimal_model_has_one_box_and_two_capsules_without_inflation():
    from igris_pyroki.collision_mesh_fit import minimal_upper_body_primitives, primitive_mesh, load_link_mesh
    shapes = minimal_upper_body_primitives()
    assert set(shapes) == {'torso', 'l_upper_arm', 'r_upper_arm'}
    assert [shapes[n]['shape'] for n in shapes] == ['box', 'capsule', 'capsule']
    for name, spec in shapes.items():
        visual = load_link_mesh(name)
        rendered = primitive_mesh(spec)
        np.testing.assert_allclose(rendered.bounds.mean(0), visual.bounds.mean(0), atol=1e-6)
        assert np.all(rendered.bounds[0] >= visual.bounds[0]-1e-6)
        assert np.all(rendered.bounds[1] <= visual.bounds[1]+1e-6)
    # Total capsule length includes both hemispheres, not a cylinder plus extra caps.
    assert .175 < primitive_mesh(shapes['l_upper_arm']).extents[2] < .177


def test_partition_cover_includes_box_interior_and_surface():
    from igris_pyroki.collision_mesh_fit import fit_mesh_spheres, sphere_clearances
    mesh = trimesh.creation.box(extents=[2, 2, 2])
    result = fit_mesh_spheres(mesh, (2, 1, 1))
    assert len(result['radii']) == 2
    np.testing.assert_allclose(sorted(result['radii']), [1.500001]*2, atol=1e-6)
    xyz = np.linspace(-1, 1, 17)
    points = np.stack(np.meshgrid(xyz, xyz, xyz), axis=-1).reshape(-1, 3)
    assert sphere_clearances(points, result).max() < 1e-8


def test_fit_uses_link_local_visual_scale_and_origin():
    from igris_pyroki.collision_mesh_fit import load_link_mesh
    mesh = load_link_mesh('l_upper_arm')
    np.testing.assert_allclose(mesh.bounds[:, 2], [-.23904709, -.063], atol=1e-6)
    assert .09 < mesh.extents[0] < .11


def test_refit_keeps_other_links_and_does_not_mutate_base():
    from copy import deepcopy
    from igris_pyroki.collision_mesh_fit import refit_upper_body, load_link_mesh, sphere_clearances
    from igris_pyroki.solver import COLLISION_SPHERES
    before = deepcopy(COLLISION_SPHERES)
    result = refit_upper_body(before, torso_grid=(2, 2, 3), arm_grid=(1, 1, 4))
    assert before == COLLISION_SPHERES
    for link in before:
        if link in ('torso', 'l_upper_arm', 'r_upper_arm'):
            assert sphere_clearances(load_link_mesh(link).vertices, result[link]).max() <= 1e-8
        else:
            assert result[link] == before[link]


def test_empty_model_marks_every_point_uncovered():
    from igris_pyroki.collision_mesh_fit import sphere_clearances
    assert np.all(np.isposinf(sphere_clearances(np.zeros((3, 3)), {'centers': [], 'radii': []})))


def test_surface_preview_sampling_is_bounded_and_reproducible():
    from igris_pyroki.collision_mesh_fit import mesh_surface_points
    mesh = trimesh.creation.box(extents=[1, 1, 1])
    a = mesh_surface_points(mesh)
    assert len(a) <= 20000+len(mesh.vertices)
    np.testing.assert_array_equal(a, mesh_surface_points(mesh))
    assert all(any(np.array_equal(v, p) for p in a[:len(mesh.vertices)]) for v in mesh.vertices)


@pytest.mark.parametrize('grid', [(0, 1, 1), (1.5, 1, 1), (1, 1), (True, 1, 1)])
def test_invalid_partition_is_rejected(grid):
    from igris_pyroki.collision_mesh_fit import fit_mesh_spheres
    with pytest.raises(ValueError, match='grid'):
        fit_mesh_spheres(trimesh.creation.box(), grid)
