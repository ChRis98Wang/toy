"""Export a complete, state-explicit, single-robot K-Motion student for ONNX Runtime."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import warnings

import numpy as np
import torch
from torch import nn
from torch.onnx.symbolic_helper import parse_args

from . import depth, distill, gait, k_motion, onnx_runner, tof_reduce
from .distill_policy import JointController, student_observation
from .landing_bank import PATH_VERSION, TRAJECTORY_VERSION

OPSET = 18
INPUTS = ["omega", "gravity", "q", "qd", "command", "depth_m", "age_s", "memory", "phase", "previous_rad"]


class Tick(nn.Module):
    """Specialize the two real camera-delivery paths at batch one."""

    def __init__(self, controller, fresh):
        super().__init__()
        self.net = controller.policy
        self.increment = gait.DT * controller.frequency
        self.fresh = fresh

    def forward(self, omega, gravity, q, qd, command, depth_m, age_s, memory, phase, previous_rad):
        obs = student_observation(omega, gravity, q, qd, previous_rad, phase)
        mean, updated, _ = self.net.act(
            obs, command, depth_m, torch.tensor([self.fresh]), memory,
            fresh_ids=[0] if self.fresh else [], depth_age_s=age_s)
        return self.net.decode(mean, proprio=obs, command=command), updated, (phase + self.increment) % 1., mean


@parse_args("v", "i", "v", "v", "s", "b")
def _max_scatter(graph, values, axis, index, updates, reduction, include_self):
    # The legacy exporter adds a scalar-rank If for this op. For these two
    # known rank-2 rasterizers it loses a dimension at batch one.
    if not include_self or reduction != "amax" or axis != 1:
        raise ValueError("Unexpected spatial reduction")
    return graph.op("ScatterElements", values, index, updates, axis_i=axis, reduction_s="max")


def _graph(controller, directory, name):
    import onnx
    path = directory / (name + ".onnx")
    inputs = (torch.zeros(1, 3), torch.tensor([[0., 0., -1.]]), controller.previous_q_command,
              torch.zeros(1, 12), torch.tensor([[.8, 0., 0., 1., 18.]]),
              torch.ones(1, *tof_reduce.POLICY_SHAPE), torch.tensor([.08]), controller.memory,
              controller.phase, controller.previous_q_command.clone())
    module = Tick(controller, name == "fresh").eval()
    with torch.no_grad(), warnings.catch_warnings():
        # All Python size decisions are fixed for a single lane per graph.
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        torch.onnx.export(module, inputs, path, input_names=INPUTS, output_names=onnx_runner.OUTPUTS,
                          opset_version=OPSET, dynamo=False, external_data=False)
    onnx.checker.check_model(str(path), full_check=True)
    model = onnx.load(path)
    names = [v.name for v in model.graph.input]
    if names != [x for x in INPUTS if name == "fresh" or x != "depth_m"]:
        raise ValueError(f"Unexpected {name} inputs {names}")
    if any(n.domain not in ("", "ai.onnx") for n in model.graph.node):
        raise ValueError("Nonstandard ONNX operators")
    if any("critic" in w.name or "training_value" in w.name for w in model.graph.initializer):
        raise ValueError("Unexpected training weights")
    return dict(inputs=names, sha256=distill.digest(path), bytes=path.stat().st_size)


def _samples(n):
    # Deterministic metric plane with moving blocks, missing pixels and noisy depth.
    rng = np.random.default_rng(73)
    mount, pitch = depth.camera_pose("tof_v25")
    rays, lengths = depth._rays(pitch, "tof_v25", raw=True)
    down = (-rays[:, 2] * lengths).reshape(tof_reduce.RAW_SHAPE)
    plane = np.minimum((.4 + mount[2]) / down.clip(.01), depth.FAR)
    for i in range(n):
        now = 2. + gait.DT * i
        tilt = .025 * np.sin(i * .09)
        yaw = .25 * np.sin(i * .05)
        packet = dict(time_s=now, omega=rng.normal(0., .1, 3), gravity=[np.sin(tilt), 0., -np.cos(tilt)],
                      q=gait.HOME + rng.normal(0., .06, 12), qd=rng.normal(0., .6, 12),
                      command=[.75, .1, np.sin(yaw), np.cos(yaw), max(0., 18. - i * gait.DT)])
        if i % 5 == 0:
            z = plane + rng.normal(0., .001, plane.shape)
            x = 90 + (i * 3) % 100
            z[147:158, x:x + 14] *= .86
            z[130:134, 132:141] = np.nan
            frame = z.astype(np.float32)
            stamp = now - (.04, .08, .12)[(i // 5) % 3]
        if i % 5 in (0, 1):  # repeated stamp must not write another token
            packet.update(depth_m=frame, depth_time_s=stamp)
        yield packet


def verify(controller, directory, ticks, *, reference=False):
    """Both runners close their own state and previous-target loops."""
    runtime = onnx_runner.OnnxStudent(directory, reference=reference)
    command_max = state_max = 0.
    for phase, length in ((0., ticks), (.5, 10)):
        runtime.reset(phase)
        controller.reset(phase)
        for i, packet in enumerate(_samples(length)):
            target = controller.step(**packet)
            actual = runtime.step(**packet)
            err = float(np.abs(actual - target).max())
            diff = float(np.abs(runtime.memory - controller.memory.numpy()).max())
            if not (err <= 1.e-4 and diff <= 1.e-3 and
                    np.allclose(runtime.phase, controller.phase.numpy(), atol=1e-6, rtol=0.)):
                raise RuntimeError(f"Tick {i}, reset phase {phase}, target error {err} rad, state error {diff}")
            command_max, state_max = max(command_max, err), max(state_max, diff)
    fresh = (ticks + 4) // 5 + 2
    return dict(ticks=ticks + 10, resets=2, fresh_ticks=fresh, hold_ticks=ticks + 10 - fresh,
                engine="onnx.reference" if reference else "onnxruntime.cpu",
                max_command_error_rad=command_max, max_state_error=state_max)


def export(checkpoint, out, ticks=250, *, inline=False, reference=False, require_zero_ik=False):
    import onnx
    if not reference:
        import onnxruntime

    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {out}")
    if ticks < 25:
        raise ValueError("At least 25 verification ticks required")
    model, ck = distill.read_student(checkpoint)
    if require_zero_ik and model.ik_alpha:
        raise ValueError("This checkpoint still uses IK assistance")
    cfg = ck["config"]
    if (cfg.get("motion_k") != k_motion.VERSION or cfg.get("mixed_variant") != "K"
            or cfg.get("k_inputs") not in ("concat", "full")
            or cfg.get("parallel_footholds") not in (None, PATH_VERSION, TRAJECTORY_VERSION)
            or cfg.get("gait") != ("trot" if cfg.get("v5_direct") else "trot-precision")
            or cfg.get("risk_map_mode") != "anchored"
            or not model.sync_read or model.camera != "tof_v25"):
        raise ValueError("Expected K-Motion-Concat, K-Motion-Full, K-Footholds-V2 or K-Trajectory-Risk")
    if cfg.get("robot_sha256") != distill.digest(gait.MJCF):
        raise ValueError("Use the same assets/t1.xml as the source checkpoint")
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite student weights")
    c = JointController(model, frequency=ck["frequency"])
    if torch.count_nonzero(c.memory) or c.phase.item() != 0.:
        raise ValueError("Unsupported initial state")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        torch.onnx.register_custom_op_symbolic("aten::scatter_reduce", _max_scatter, OPSET)
        try:
            graphs = {name: _graph(c, stage, name) for name in ("fresh", "hold")}
        finally:
            torch.onnx.unregister_custom_op_symbolic("aten::scatter_reduce", OPSET)
        before = sum(g["bytes"] for g in graphs.values())
        weights = None
        if not inline and cfg.get("parallel_footholds") == TRAJECTORY_VERSION:
            from .onnx_storage import share
            weights = share(stage, graphs)
        for module in (onnx_runner, tof_reduce):
            shutil.copyfile(module.__file__, stage / Path(module.__file__).name)
        meta = dict(format=onnx_runner.FORMAT, opset=OPSET, graphs=graphs,
                    source_sha256=ck["sha256"], source_iteration=ck["iteration"],
                    profile=ck["profile"], k_inputs=cfg["k_inputs"], parallel_footholds=cfg.get("parallel_footholds"),
                    robot_sha256=cfg["robot_sha256"], dt_s=gait.DT, gait_hz=c.frequency,
                    motor_order=list(gait.MOTORS), home_rad=model.home.tolist(),
                    lo_rad=model.lo.tolist(), hi_rad=model.hi.tolist(),
                    memory_width=c.memory.shape[1], depth="V25 optical Z metres 190x288 to 42x72",
                    command=["x_h_m", "y_h_m", "sin_dyaw", "cos_dyaw", "remaining_s"],
                    outputs=onnx_runner.OUTPUTS, max_age_s=c.max_age_s, timeout_s=c.timeout_s,
                    versions=dict(torch=str(torch.__version__), onnx=onnx.__version__, ort=None if reference else onnxruntime.__version__))
        if cfg.get("v5_direct"):
            meta.update(v5_direct=True, student_clock=cfg["student_clock"], ik_alpha=model.ik_alpha,
                        teacher_fraction=0., risk_beta=model.spatial_actor.landing_reader.v4_beta.item(),
                        assisted=model.ik_alpha > 0., ik_pure_updates=model.ik_fade.pure_updates
                        if model.ik_fade is not None else ck["iteration"])
        if "v4_bias" in cfg:
            meta.update(v4_bias=cfg["v4_bias"], v4_beta=model.spatial_actor.landing_reader.v4_beta.item())
        if "v5_foot_rank" in cfg:
            meta["v5_foot_rank"] = cfg["v5_foot_rank"]
        if weights:
            meta["weights"] = weights
        meta["inline_bytes"] = before
        meta["model_bytes"] = sum(g["bytes"] for g in graphs.values()) + (weights["bytes"] if weights else 0)
        manifest = stage / "manifest.json"
        manifest.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        meta["verification"] = verify(c, stage, ticks, reference=reference)
        manifest.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        # Account for every shipped file, including the two standalone Python helpers.
        total = sum(f.stat().st_size for f in stage.iterdir() if f.is_file())
        if ck["profile"] == "compact" and total > 15_000_000:
            raise ValueError(f"Compact bundle exceeds 15 MB ({total} bytes). Use shared FP32 weights.")
        stage.rename(out)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ticks", type=int, default=250)
    p.add_argument("--require-zero-ik", action="store_true", help="Reject a checkpoint with IK assistance")
    p.add_argument("--inline", action="store_true", help="Embed independent FP32 data in both V3 graphs")
    p.add_argument("--reference", action="store_true",
                   help="Check with the ONNX reference evaluator instead of ONNX Runtime")
    args = p.parse_args()
    torch.set_num_threads(1)
    meta = export(args.checkpoint, args.out, args.ticks, inline=args.inline, reference=args.reference,
                  require_zero_ik=args.require_zero_ik)
    print(json.dumps(dict(out=str(args.out), graphs=meta["graphs"], weights=meta.get("weights"),
                          inline_bytes=meta["inline_bytes"], model_bytes=meta["model_bytes"],
                          bundle_bytes=sum(p.stat().st_size for p in args.out.iterdir() if p.is_file()),
                          **meta["verification"]), indent=2))


if __name__ == "__main__":
    main()
