"""The optional compiler must never publish incomplete output as a complete policy."""
import hashlib
import json

import pytest

from tools import export_rk3576 as rk


@pytest.fixture
def bundle(tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    root = tmp_path / "bundle"
    root.mkdir()
    outputs = ["target_rad", "next_memory", "next_phase", "mean"]
    meta = dict(format="t1_joint_onnx_v1", dt_s=.02, outputs=outputs, source_iteration=10,
                source_sha256="test", profile="compact", verification=dict(ticks=50), graphs={})
    info = lambda k: h.make_tensor_value_info(k, onnx.TensorProto.FLOAT, [1])
    for key in ("fresh", "hold"):
        nodes = [h.make_node("Identity", ["x"], [k]) for k in outputs]
        graph = h.make_graph(nodes, key, [info("x")], [info(k) for k in outputs])
        data = h.make_model(graph).SerializeToString()
        (root / f"{key}.onnx").write_bytes(data)
        meta["graphs"][key] = dict(inputs=["x"], bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    (root / "manifest.json").write_text(json.dumps(meta))
    return root, tmp_path / "rk"


def test_mismatched_graph_rejected_before_compile(bundle):
    root, out = bundle
    (root / "hold.onnx").write_bytes(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        rk.export(root, out)
    assert not out.exists()


def test_failure_in_second_graph_leaves_no_partial_policy(bundle, monkeypatch):
    def fail_second(source, target):
        if source.stem == "hold":
            raise RuntimeError("Compiler failed")
        target.write_bytes(b"compiled")

    root, out = bundle
    monkeypatch.setattr(rk, "_compile", fail_second)
    with pytest.raises(RuntimeError, match="Compiler failed"):
        rk.export(root, out)
    assert not out.exists()


def test_size_limit_and_explicit_board_status(bundle, monkeypatch):
    root, out = bundle
    monkeypatch.setattr(rk, "_compile", lambda src, dst: dst.write_bytes(bytes(7_500_000)))
    with pytest.raises(ValueError, match="15 MB"):
        rk.export(root, out)
    assert not out.exists()
    monkeypatch.setattr(rk, "_compile", lambda src, dst: dst.write_bytes(b"compiled"))
    result = rk.export(root, out)
    assert set(result["graphs"]) == {"fresh", "hold"}
    assert result["hardware_verified"] is False
    with pytest.raises(FileExistsError):
        rk.export(root, out)
