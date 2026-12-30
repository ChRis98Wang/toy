"""Offline 50 Hz Toy inference from one exported bundle. No PyTorch or motor transport."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from .tof_reduce import FAR, NEAR, POLICY_SHAPE, RAW_SHAPE, reduce_depth
else:  # Standalone copy in the export directory.
    from tof_reduce import FAR, NEAR, POLICY_SHAPE, RAW_SHAPE, reduce_depth

FORMAT = "t1_joint_onnx_v1"
DT = .02
OUTPUTS = ["target_rad", "next_memory", "next_phase", "mean"]


def _vec(values, length, name):
    x = np.asarray(values, dtype=np.float64)
    if x.shape != (length,) or not np.isfinite(x).all() or np.abs(x).max() > np.finfo(np.float32).max:
        raise ValueError(f"Expected {length} finite float32 values for {name}")
    return x


class OnnxStudent:
    """One independent instance per robot. Use exposure timestamps in the tick clock."""

    def __init__(self, directory, *, reference=False):
        if reference:
            import onnx
            from onnx.reference import ReferenceEvaluator
            from onnx.reference.op_run import OpRun
            from onnx.reference.ops.op_grid_sample import GridSample as ReferenceGrid

            class GridSample(ReferenceGrid):
                # The opset 16-19 spelling in this 2D graph is "bilinear".
                # ONNX 1.22's evaluator uses the equivalent opset 20 name.
                op_domain = ""

                def _run(self, X, grid, mode=None, padding_mode=None, align_corners=None):
                    return super()._run(X, grid, "linear" if mode == "bilinear" else mode,
                                        padding_mode, align_corners)

            class GatherElements(OpRun):
                # ONNX 1.22 uses numpy.choose, which is limited to 64 arrays.
                # The memory bank gathers from hundreds of slots.
                op_domain = ""

                def _run(self, data, indices, axis=0):
                    axis %= data.ndim
                    region = tuple(slice(None) if d == axis else slice(0, n)
                                   for d, n in enumerate(indices.shape))
                    return (np.take_along_axis(data[region], indices, axis=axis),)
        else:
            import onnxruntime as ort

        root = Path(directory)
        meta = json.loads((root / "manifest.json").read_text())
        if meta["format"] != FORMAT or meta["dt_s"] != DT or len(meta["motor_order"]) != 12:
            raise ValueError("Incompatible Toy bundle")
        self.meta = meta
        self.sessions = {}
        if not reference:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
        if "weights" in meta:
            weights = meta["weights"]
            if weights["file"] != "weights.bin":
                raise ValueError("Invalid external weights file")
            with (root / "weights.bin").open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != weights["sha256"]:
                    raise ValueError("Shared weights do not match manifest")
        elif (root / "weights.bin").exists():
            raise ValueError("Unexpected shared weights without manifest entry")
        for name in ("fresh", "hold"):
            path = root / (name + ".onnx")
            with path.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != meta["graphs"][name]["sha256"]:
                    raise ValueError(f"{name} graph does not match manifest")
            if reference:
                session = ReferenceEvaluator(onnx.load(path), new_ops=[GatherElements, GridSample])
                inputs, outputs = session.input_names, session.output_names
            else:
                session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
                inputs = [x.name for x in session.get_inputs()]
                outputs = [x.name for x in session.get_outputs()]
            if outputs != OUTPUTS or inputs != meta["graphs"][name]["inputs"]:
                raise ValueError("Inconsistent graph contract")
            self.sessions[name] = session
        self.lo, self.hi = (np.array(meta[key], np.float32) for key in ("lo_rad", "hi_rad"))
        self.reset()

    def reset(self, phase=0.):
        if not 0. <= phase < 1.:
            raise ValueError("Invalid phase")
        self.memory = np.zeros((1, self.meta["memory_width"]), dtype=np.float32)
        self.phase = np.array([phase], dtype=np.float32)
        self.previous_q_command = np.array([self.meta["home_rad"]], dtype=np.float32)
        self.time_s = self.depth_time_s = None

    def step(self, *, time_s, omega, gravity, q, qd, command, depth_m=None, depth_time_s=None):
        """Return 12 absolute radians. Hold reuses the visual latent and ages all state."""
        if not math.isfinite(time_s) or (self.time_s is not None and abs(time_s - self.time_s - DT) > DT / 2):
            raise ValueError("Expected consecutive 50 Hz ticks. Reset after a discontinuity")
        gravity = _vec(gravity, 3, "gravity")
        command = _vec(command, 5, "waypoint")
        if abs(np.linalg.norm(gravity) - 1.) > .05:
            raise ValueError("Expected unit projected gravity")
        if (math.hypot(*command[:2]) > 5.000001 or abs(math.hypot(*command[2:4]) - 1.) > 1e-4
                or command[4] < 0.):
            raise ValueError("Invalid waypoint, heading or time")
        values = dict(omega=_vec(omega, 3, "omega"), gravity=gravity, q=_vec(q, 12, "q"),
                      qd=_vec(qd, 12, "qd"), command=command)
        feed = {k: v[None].astype(np.float32) for k, v in values.items()}
        if (depth_m is None) != (depth_time_s is None):
            raise ValueError("Depth and its exposure time must arrive together")
        stamp = self.depth_time_s
        graph = "hold"
        if depth_time_s is not None:
            if not math.isfinite(depth_time_s) or depth_time_s > time_s:
                raise ValueError("Invalid exposure timestamp")
            if (stamp is None or depth_time_s > stamp) and time_s - depth_time_s <= self.meta["max_age_s"]:
                z = np.asarray(depth_m, dtype=np.float32)
                if z.shape == RAW_SHAPE:
                    z = reduce_depth(np, z)
                if (z.shape != POLICY_SHAPE or not ((z >= NEAR) & (z <= FAR)).all()
                        or not (z < FAR).any()):
                    raise ValueError("Expected valid optical Z in metres")
                feed["depth_m"] = z[None]
                graph, stamp = "fresh", depth_time_s
        if stamp is None:
            raise ValueError("First tick needs a recent ToF frame")
        if time_s - stamp > self.meta["timeout_s"]:
            raise TimeoutError("ToF timeout. Reset before starting a new sequence")
        feed.update(age_s=np.array([time_s - stamp], np.float32), memory=self.memory,
                    phase=self.phase, previous_rad=self.previous_q_command)
        target, memory, phase, mean = self.sessions[graph].run(OUTPUTS, feed)
        if (target.shape != (1, 12) or memory.shape != self.memory.shape or phase.shape != (1,)
                or not all(np.isfinite(x).all() for x in (target, memory, phase, mean))
                or not 0 <= phase[0] < 1 or (target < self.lo).any() or (target > self.hi).any()):
            raise FloatingPointError("Invalid output. Discard this tick and reset")
        self.time_s, self.depth_time_s = time_s, stamp
        self.memory, self.phase, self.previous_q_command = memory, phase, target
        return target[0].copy()
