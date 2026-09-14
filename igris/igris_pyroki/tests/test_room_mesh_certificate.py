import importlib.util
from pathlib import Path
import numpy as np


def module():
    path=Path(__file__).parents[1]/'experiments/room_mesh_certificate.py'
    assert path.exists(), 'mesh certificate not implemented'
    spec=importlib.util.spec_from_file_location('room_mesh_certificate',path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def test_certificate_separates_boxes_and_never_accepts_overlap():
    m=module()
    a=np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])
    assert m.separation_lower_bound(a,a+[1.01,0,0]) >= .009999
    assert m.separation_lower_bound(a,a+[.9,0,0]) <= 0


def test_partition_retains_every_triangle_in_a_convex_cell():
    m=module()
    v=np.array([[0.,0,0],[1,0,0],[1,1,0],[0,1,0]])
    f=np.array([[0,1,2],[0,2,3]])
    cells=m.mesh_cells(v,f,depth=4)
    for face in f:
        assert any(all(np.any(np.all(cell==p,axis=1)) for p in v[face]) for cell in cells)


def test_snapshot_box_transform_preserves_mesh_shape_and_center():
    m=module()
    points=np.array([[-1.,-1.,-1.],[1.,1.,1.]])
    transform=np.eye(4);transform[:3,3]=[3.,4.,5.]
    actual=m.points_in_anchor(points,dict(size_m=[2.,4.,6.],local_matrix=transform.tolist()))
    np.testing.assert_allclose(actual,[[2.,2.,2.],[4.,6.,8.]])
