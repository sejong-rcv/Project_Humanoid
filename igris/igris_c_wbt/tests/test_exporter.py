import numpy as np
import onnx
import pytest
import torch
from tensordict import TensorDict

from igris_c_wbt.utils.exporter import csv, export_student_onnx


def make_student(obs_dim=1601, act_dim=23):
    from rsl_rl.models import MLPModel
    obs = TensorDict({"student": torch.randn(4, obs_dim)}, batch_size=[4])
    m = MLPModel(obs, {"student": ["student"]}, "student", act_dim, hidden_dims=[512, 512, 256, 128], activation="elu",
                 obs_normalization=True, distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.1})
    with torch.no_grad():
        m.obs_normalizer._mean.normal_(); m.obs_normalizer._std.uniform_(0.5, 2.0)
    return m.eval()


def test_export_graph_contract(tmp_path):
    m = make_student()
    meta = {"joint_names": "a,b", "action_scale": "0.25", "observation_history_lengths": csv([20] * 5 + [1] * 7)}
    path = export_student_onnx(m, str(tmp_path / "student.onnx"), meta)
    g = onnx.load(path)
    assert [i.name for i in g.graph.input] == ["obs"] and [o.name for o in g.graph.output] == ["actions"]
    assert [d.dim_value for d in g.graph.input[0].type.tensor_type.shape.dim] == [1, 1601]
    assert [d.dim_value for d in g.graph.output[0].type.tensor_type.shape.dim] == [1, 23]
    assert {op.version for op in g.opset_import if op.domain == ""} == {18}
    assert {p.key: p.value for p in g.metadata_props}["action_scale"] == "0.25"
    assert {p.key: p.value for p in g.metadata_props}["observation_history_lengths"].startswith("20.000,20.000")
    ops = {n.op_type for n in g.graph.node}
    assert {"Sub", "Div", "Gemm", "Elu"} <= ops


def test_export_matches_torch(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    m = make_student()
    path = export_student_onnx(m, str(tmp_path / "s.onnx"))
    x = torch.randn(1, 1601)
    with torch.no_grad():
        ref = m(TensorDict({"student": x}, batch_size=[1])).numpy()
    out = ort.InferenceSession(path).run(None, {"obs": x.numpy()})[0]
    assert np.allclose(out, ref, atol=1e-4)


def test_csv_format():
    assert csv([1, 2.5, -0.33333]) == "1.000,2.500,-0.333"
