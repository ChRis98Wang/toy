"""End-to-end smoke check on a random V2 student, no training or GPU."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_export_and_runtime(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch = pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[3]
    if not (root / "assets/t1.xml").is_file():
        pytest.skip("Requires the original T1 XML")
    from . import export_onnx, onnx_runner, rl_gait_init
    model, ck = rl_gait_init.fresh(SimpleNamespace(toy_root=root, seed=12, num_envs=32))
    path, out = tmp_path / "student.pt", tmp_path / "bundle"
    torch.save(dict(ck, student=model.state_dict()), path)
    meta = export_onnx.export(path, out, ticks=25)
    assert meta["verification"]["ticks"] == 35
    assert meta["verification"]["max_command_error_rad"] <= 1e-4
    runtime = onnx_runner.OnnxStudent(out)
    first, repeated, hold = list(export_onnx._samples(3))
    with pytest.raises(ValueError, match="First tick"):
        runtime.step(**hold)
    other = onnx_runner.OnnxStudent(out)
    for runner in (runtime, other):
        assert runner.step(**first).shape == (12,)
    no_frame = dict(hold, time_s=repeated["time_s"], omega=repeated["omega"],
                    gravity=repeated["gravity"], q=repeated["q"], qd=repeated["qd"], command=repeated["command"])
    np.testing.assert_array_equal(runtime.step(**repeated), other.step(**no_frame))
    np.testing.assert_array_equal(runtime.memory, other.memory)
    with pytest.raises(TimeoutError):
        for i in range(100):
            runtime.step(**dict(hold, time_s=hold["time_s"] + i * .02))
    with pytest.raises(FileExistsError):
        export_onnx.export(path, out)
    (out / "fresh.onnx").write_bytes(b"broken")
    with pytest.raises(ValueError, match="manifest"):
        onnx_runner.OnnxStudent(out)
