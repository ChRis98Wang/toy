"""Per-scene inference graphs and optional sampling diagnostics for Toy students."""
import time

import torch


def _clone(x):
    if isinstance(x, dict):
        return {key: _clone(value) for key, value in x.items()}
    if isinstance(x, tuple):
        return tuple(_clone(item) for item in x)
    return x.clone(memory_format=torch.contiguous_format)


def _copy(dst, src):
    if isinstance(dst, tuple):
        for to, value in zip(dst, src, strict=True):
            _copy(to, value)
    else:
        if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
            raise ValueError("Teacher input changed inside a scene")
        dst.copy_(src)


class StaticGraph:
    """One deterministic, frozen teacher operation on the Lab Torch/Warp stream.

    Reuse only with address-stable map buffers. Keep camera randomness, the physics
    step, resets, control-authority draws and all optimizer work outside capture.
    Inputs must include every mutable tensor used by the operation.
    """

    def __init__(self):
        self.warm = self.replays = 0
        self.graph = None
        self.validate_next = False

    @torch.no_grad()
    def run(self, fn, *inputs):
        if self.warm < 3:
            result = fn(*inputs)
            self.warm += 1
            return result
        first = self.graph is None
        if first:
            stream = torch.cuda.current_stream()
            if stream == torch.cuda.default_stream():
                raise RuntimeError("Run teacher graphs on the Lab side stream")
            reference = fn(*inputs)
            self.inputs = _clone(inputs)
            fn(*self.inputs)  # warm any kernels specific to the contiguous layout
            self.graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
                    self.outputs = fn(*self.inputs)
            except RuntimeError as exc:
                # An invalidated capture may poison the CUDA RNG even for a
                # deterministic graph. Never retry in this process.
                raise RuntimeError("Teacher capture failed. Restart with --no-teacher-graph") from exc
        else:
            _copy(self.inputs, inputs)
            if self.replays == 1 or self.validate_next:
                reference = fn(*inputs)
        self.graph.replay()
        self.replays += 1
        if self.replays <= 2 or self.validate_next:
            torch.testing.assert_close(self.outputs, reference, rtol=1.e-5, atol=1.e-6)
            self.validate_next = False
        # Rollout rows and the current foot lock outlive the next replay.
        return _clone(self.outputs)


class SampleClock:
    """Collect stream intervals without a host wait per tick. Read after the update."""

    def __init__(self, device):
        self.cuda = torch.device(device).type == "cuda"
        self.intervals = []
        self.previous = self._stamp()

    def _stamp(self):
        if not self.cuda:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def end(self, stage):
        now = self._stamp()
        self.intervals.append((stage, self.previous, now))
        self.previous = now

    def seconds(self):
        totals = {}
        for stage, start, end in self.intervals:
            key = f"sample_{stage}_s"
            duration = start.elapsed_time(end) * .001 if self.cuda else end - start
            totals[key] = totals.get(key, 0.) + duration
        return {key: round(seconds, 6) for key, seconds in totals.items()}


@torch.enable_grad()
def benchmark_odometry(actor, ticks, lanes):
    """Choose once per trainer. Do not advance DR, Adam, rollout state or sampler RNG.

    The best cuDNN kernel depends on the board and batch size. Compare the
    same staggered resets, including host planning, weights and backward.
    """
    import statistics
    import numpy as np
    from .packed import make_replay_plan, odometer_steps

    device = actor.odo_gru_input.weight.device
    if ticks < 10 or lanes < 8 or lanes > 128:
        return False, {}
    flags = np.zeros((ticks, lanes), dtype=bool)
    rows = np.arange(0, lanes, 2)
    flags[np.linspace(0, ticks - 2, len(rows), dtype=int), rows] = True
    cuts = (np.flatnonzero(flags[:-1].any(axis=1)) + 1).tolist()
    done = torch.from_numpy(flags).to(device)
    rng = torch.Generator(device=device).manual_seed(31)
    p = torch.randn(ticks, lanes, 44, generator=rng, device=device)
    init = torch.randn(lanes, actor.odometer_side_state_dim, generator=rng, device=device)
    init[:, -1] = 1.
    weight = torch.randn(ticks, lanes, 3, generator=rng, device=device)
    inputs = [v for name, v in actor.named_parameters() if name.startswith("odo_") and v.requires_grad]
    if not inputs:
        return False, {}

    def run(packed):
        plan = make_replay_plan(flags, device) if packed else cuts
        out = odometer_steps(actor, p, init, done, plan)
        return out.detach(), torch.autograd.grad(out, inputs, weight)

    def sync():
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()

    with torch.inference_mode(False):
        dense_y, dense_grad = run(False)
        packed_y, packed_grad = run(True)
        if not torch.allclose(dense_y, packed_y, atol=3e-6, rtol=3e-5) or not all(
            torch.allclose(x, y, atol=2e-5, rtol=3e-4) for x, y in zip(dense_grad, packed_grad)
        ):
            return False, {"odometry_probe_match": False}
        times = {False: [], True: []}
        sync()
        for i in range(5):
            for packed in ((True, False) if i % 2 else (False, True)):
                start = time.perf_counter()
                run(packed)
                sync()
                times[packed].append(1000. * (time.perf_counter() - start))
        dense_ms, packed_ms = (statistics.median(times[k]) for k in (False, True))
        return packed_ms < .90 * dense_ms, dict(odometry_probe_match=True, odometry_dense_ms=round(dense_ms, 4),
                                                odometry_packed_ms=round(packed_ms, 4))
