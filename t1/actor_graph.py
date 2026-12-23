"""One reusable graph for the full differentiable rollout. Optimizers stay eager."""

from __future__ import annotations

from contextlib import contextmanager
import os
import traceback
from types import SimpleNamespace
import warnings

import torch


@contextmanager
def timed_defaults(cuda):
    """Keep speed defaults local to CUDA timed training, including error paths."""
    settings = {"WM_BATCH": "1024", "IMAGINATION_BATCH": "4096", "TOY_CUDA_GRAPH": "1",
                "TOY_COMPILE": "1"}
    unset = [name for name in settings if cuda and name not in os.environ]
    try:
        for name in unset:
            os.environ[name] = settings[name]
        yield
    finally:
        for name in unset:
            os.environ.pop(name, None)


def count(name, default):
    value = int(os.environ.get(name, default))
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def lab_microbatch(batch):
    """Keep one fixed graph shape. Leave room for the desktop on a shared 4090."""
    default = batch
    while default > 2048 and default % 2 == 0:
        default //= 2
    size = min(batch, count("IMAGINATION_MICROBATCH", default))
    if batch % size:
        raise ValueError("Lab CUDA graph IMAGINATION_MICROBATCH must divide IMAGINATION_BATCH")
    return size


def resolve_lab_graph(backend, cuda, requested):
    """Require both graphs on Lab CUDA unless explicitly running a diagnostic."""
    available = backend == "isaaclab" and cuda
    if requested and not available:
        raise ValueError("--lab-graph requires --backend isaaclab and CUDA")
    if not available or requested is False:
        return False
    if os.getenv("TOY_CUDA_GRAPH", "1") != "1":
        raise ValueError("Lab CUDA requires TOY_CUDA_GRAPH=1. Remove the old override.")
    lab_microbatch(count("IMAGINATION_BATCH", 4096))
    return True


def schedule_inputs(task, device):
    """Update the same addresses every iteration, including during a linear ramp."""
    s = task.schedule
    values = (s.gait, s.target, s.approach, getattr(s, "wheel", 1.),
              getattr(task, "contact_cost_scale", 0.))
    if getattr(task, "_schedule_values", None) != values:
        src = torch.tensor(values, dtype=torch.float32, device="cpu")
        if not hasattr(task, "_schedule_buffer"):
            task._schedule_buffer = src.to(device)
            task._reward_schedule = SimpleNamespace(**dict(zip(
                ("gait", "target", "approach", "wheel", "contact"), task._schedule_buffer.unbind()
            )))
        else:
            task._schedule_buffer.copy_(src, non_blocking=True)
        task._schedule_values = values


# Initial observations and past hits only. Keep targets, episode statistics and
# supervised fit labels out of the graph's input staging area.
_KEYS = frozenset(("s", "prev_action", "phase", "contact", "route", "held",
                   "prev_residual", "forward_history", "remaining", "done",
                   "wheel_params", "wheel_toy_hit"))


def _inputs(batch):
    return {k: v for k, v in batch.items() if k in _KEYS or k.startswith("dr_")}


def _tensors(data):
    for key in sorted(data):
        obj = data[key]
        yield from (obj if isinstance(obj, tuple) else (obj,))


def _signature(data):
    return tuple(sorted(data)), tuple((t.shape, t.dtype, t.device) for t in _tensors(data))


def _clone(data):
    return {k: tuple(x.clone() for x in v) if isinstance(v, tuple) else v.clone()
            for k, v in data.items()}


def _copy(dest, data):
    for target, source in zip(_tensors(dest), _tensors(data), strict=True):
        target.copy_(source)


def _backward(agent, batch, starts):
    loss, features, targets, alive, metrics = agent._imagine(batch, starts)
    loss.backward()
    return features, targets, alive, metrics


def _end_invalid_pool(device, pool):
    """Undo only an unfinished native allocation scope on the pinned Torch 2.9."""
    if not torch.__version__.startswith("2.9.") or torch.cuda.get_allocator_backend() != "native":
        return
    # cudaStreamEndCapture can throw before CUDAGraph calls endAllocateToPool.
    # Use our own handle, never the simulator's or a shared allocator pool.
    try:
        torch._C._cuda_endAllocateToPool(device, pool)
    except RuntimeError as err:
        if "not currently recording" in str(err):
            return  # Already closed by the runtime. Never release it twice.
        raise
    torch._C._cuda_releasePool(device, pool)


@contextmanager
def _capture(graph, stream):
    device = torch.cuda.current_device()
    generator = torch.cuda.default_generators[device]
    # The default generator is registered even without random ops. A failed
    # capture_end can leave its state marked as capturing (pytorch#171263).
    # Saving just the seed/offset, or a reference to that state, is insufficient.
    backup = generator.clone_state()
    pool = torch.cuda.graph_pool_handle()
    try:
        with torch.cuda.graph(graph, stream=stream, pool=pool):
            yield
    except BaseException as exc:
        generator.graphsafe_set_state(backup)
        if "cudaErrorStreamCaptureInvalidated" in str(exc) or "previous error during capture" in str(exc):
            _end_invalid_pool(device, pool)
        raise


class ActorGraph:
    """Replay at fixed addresses, with new starts, live weights, labels and CUDA RNG.

    Three *real* updates prime the side stream. Capturing records work without
    performing a second optimizer step. Rebuild on new terrain or scan mode.
    """

    def __init__(self, device):
        self.enabled = device.type == "cuda" and os.getenv("TOY_CUDA_GRAPH", "0") == "1"
        self.required = False
        self.stream = None
        self.captures = self.replays = 0
        self.reset()
        self.status = "idle" if self.enabled else "off"

    def reset(self):
        self.key = self.graph = self.batch = self.ids = self.outputs = self.grads = None
        self.warmed = 0

    def run(self, agent, batch, starts, *, first_chunk=True, last_chunk=True):
        if not self.enabled:
            if self.required:
                raise RuntimeError("Required Actor CUDA graph is disabled")
            return _backward(agent, batch, starts)
        device, task = agent.device, agent.task
        inputs = _inputs(batch)
        schedule_inputs(task, device)
        key = (id(task), agent.fpm_active, getattr(agent, "toy_risk_mode", "off"),
               getattr(task, "contact_cost_scale", 0.) > 0, task.reward_profile,
               getattr(task, "deadline_weight", 0.), getattr(task, "hard_hit_weight", 0.),
               getattr(task, "hard_hit_model", "gap"), getattr(task, "risk_feedback", True),
               tuple(agent.models), len(starts), _signature(inputs))
        if self.key != key:
            self.reset()
            self.key = key
        with torch.cuda.device(device):
            current = torch.cuda.current_stream(device)
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=device)
            self.stream.wait_stream(current)
            try:
                with torch.cuda.stream(self.stream):
                    if self.warmed < 3:
                        self.status = "warming"
                        result = _backward(agent, inputs, starts)
                        # Count real updates, never capture in the middle of one.
                        self.warmed += int(last_chunk)
                    else:
                        self.status = "capturing" if self.graph is None else "replay"
                        result = self._replay(agent, inputs, starts, first_chunk=first_chunk)
            finally:
                current.wait_stream(self.stream)
            # The critic and optimizer use these tensors on the caller stream.
            # Protect both eager and captured output storage from early reuse.
            x, y, alive, metrics = result
            for t in (x, y, alive, *metrics.values(), *(p.grad for p in agent.policy.parameters())):
                if t is not None:
                    t.record_stream(current)
            return result

    def _replay(self, agent, inputs, starts, *, first_chunk=True):
        params = tuple(agent.policy.parameters())
        if self.graph is None:
            try:
                self.batch, self.ids = _clone(inputs), starts.clone()
                self.graph = torch.cuda.CUDAGraph()
                # The caller cleared .grad to None. Backward writes fresh graph-
                # owned gradients on each replay, even after clipping last time.
                with _capture(self.graph, self.stream):
                    self.outputs = _backward(agent, self.batch, self.ids)
                self.grads = tuple(p.grad for p in params)
                self.captures += 1
            except RuntimeError as exc:
                # Only capture failures may fall back. Never rerun a failed
                # replay or silently apply an optimizer update twice.
                self.reset()
                agent.optimizers["policy"].zero_grad(set_to_none=True)
                self.enabled, self.status = False, "capture_failed"
                if self.required or torch.cuda.is_current_stream_capturing():
                    raise
                # capture_end often reports only "previous error during capture".
                # Preserve the original operator and traceback as well.
                warnings.warn("Actor graph disabled, using eager execution:\n" +
                              "".join(traceback.format_exception(exc)), RuntimeWarning)
            if self.graph is None:
                # Outside the exception handler so the failed tape can die.
                return _backward(agent, inputs, starts)
        else:
            # The rollout is immutable until every start group has run.
            if first_chunk:
                _copy(self.batch, inputs)
            self.ids.copy_(starts)
        self.graph.replay()
        self.status = "replay"
        self.replays += 1
        for p, grad in zip(params, self.grads, strict=True):
            p.grad = grad
        x, target, alive, report = self.outputs
        return x, target, alive, dict(report)
