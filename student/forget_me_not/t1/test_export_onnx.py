"""End-to-end smoke check on random V2, V3 and V4 students, no training or GPU."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("trajectory", [False, True, "v4"])
def test_export_and_runtime(tmp_path, trajectory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch = pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[3]
    if not (root / "assets/t1.xml").is_file():
        pytest.skip("Requires the original T1 XML")
    from . import export_onnx, onnx_runner, rl_gait_init
    model, ck = rl_gait_init.fresh(SimpleNamespace(toy_root=root, seed=12, num_envs=32))
    if trajectory:
        from . import spatial_actor
        from .distill_policy import JointStudent
        from .landing_bank import TRAJECTORY_VERSION
        ck["profile"] = "compact"
        ck["config"].update(profile="compact", parallel_footholds=TRAJECTORY_VERSION, risk_grad_mode="isolated")
        torch.manual_seed(12)
        model = JointStudent("compact", model.lo, model.hi, sync_read=True, foot_memory=True,
                             future_risk=True, adaptive_distill=True)
        model.enable_risk_windows()
        model.enable_risk_field("future", detach_memory=True)
        model.risk_field.sole = True
        model.risk_field.enable_parallel_footholds(TRAJECTORY_VERSION)
        spatial_actor.install(model, ck["frequency"], inputs="full", motion_k=True)
        model.spatial_actor.motion.risk_grad_mode = "isolated"
    if trajectory == "v4":
        ck["config"]["v4_bias"] = "normal"
        model.spatial_actor.landing_reader.enable_bias("normal", ck["frequency"])
        model.spatial_actor.landing_reader.v4_beta.fill_(2.)
        with torch.no_grad():
            model.risk_field.paths.point.weight[:, -1].mul_(30)
    path, out = tmp_path / "student.pt", tmp_path / "bundle"
    torch.save(dict(ck, student=model.state_dict()), path)
    meta = export_onnx.export(path, out, ticks=25)
    assert meta["verification"]["ticks"] == 35
    assert meta["verification"]["max_command_error_rad"] <= 1e-4
    if trajectory:
        assert meta["profile"] == "compact"
        assert meta["model_bytes"] == sum(p.stat().st_size for p in out.glob("*.onnx")) + (out/"weights.bin").stat().st_size
        assert meta["model_bytes"] < min(meta["inline_bytes"], 15_000_000)
    else:
        assert meta["model_bytes"] == meta["inline_bytes"] and "weights" not in meta
    if trajectory == "v4":
        assert meta["v4_bias"] == "normal" and meta["v4_beta"] == 2.
        assert sum(f.stat().st_size for f in out.iterdir() if f.is_file()) < 15_000_000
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
    if trajectory:
        (out/"weights.bin").write_bytes(b"broken")
        with pytest.raises(ValueError, match="Shared weights"):
            onnx_runner.OnnxStudent(out)
