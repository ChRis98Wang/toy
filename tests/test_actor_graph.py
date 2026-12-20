"""Fast-path contracts. The hardware test must really replay, not fall back."""
import os
from types import SimpleNamespace

import pytest
import torch

from t1.actor_graph import ActorGraph, _clone, _copy, _inputs, _signature, count, schedule_inputs, timed_defaults
from t1.eth.foothold import foothold_labels
from t1.learner import Learner
from t1.task import Task


def test_live_buffers_and_replay_contract(monkeypatch):
    monkeypatch.setenv("TOY_CUDA_GRAPH", "1")
    assert not ActorGraph(torch.device("cpu")).enabled
    task = SimpleNamespace(schedule=SimpleNamespace(gait=.2, approach=.4, target=.3), contact_cost_scale=.5)
    schedule_inputs(task, "cpu")
    slot = task._reward_schedule
    task.schedule.gait = .6
    task.contact_cost_scale = .43
    schedule_inputs(task, "cpu")
    assert slot.gait.item() == pytest.approx(.6) and slot.contact.item() == pytest.approx(.43)
    batch = dict(s=(torch.ones(2, 3),), done=torch.zeros(2, 3, dtype=torch.bool),
                 dr_obs_delay=torch.ones(2, 3), label=torch.tensor(1.))
    static = _clone(_inputs(batch))
    assert "label" not in static
    assert _signature(static) == _signature(_inputs(batch))
    batch["s"][0].fill_(4)
    assert static["s"][0].mean() == 1
    _copy(static, _inputs(batch))
    assert static["s"][0].mean() == 4
    assert _signature(static) != _signature(dict(static, held=torch.ones(3)))
    monkeypatch.setenv("WM_BATCH", "0")
    with pytest.raises(ValueError, match="WM_BATCH"):
        count("WM_BATCH", 256)


def test_batched_touchdown_scan_respects_terminal_landing():
    rng = torch.Generator().manual_seed(91)
    t, n = 40, 7
    foot = torch.randn(t, n, 4, 3, generator=rng)
    after = torch.randn(t, n, 4, 3, generator=rng)
    rotation = torch.eye(3).expand(t, n, 3, 3)
    done = torch.rand(t, n, generator=rng) > .77
    hit = torch.rand(t, n, 4, generator=rng) > .85
    done[3] = True
    hit[3, :, 0], hit[3, :, 1], hit[4, :, 1] = True, False, True
    values, valid = foothold_labels(foot, after, rotation, torch.zeros_like(hit).float(), hit.float(), done)
    latch, known = torch.zeros_like(after[0, ..., :2]), torch.zeros_like(hit[0])
    for k in reversed(range(t)):
        known = (known & ~done[k, :, None]) | hit[k]
        latch = torch.where(hit[k, ..., None], after[k, ..., :2], latch)
        assert torch.equal(known, valid[k])
        torch.testing.assert_close(values[k], torch.where(known[..., None], latch - foot[k, ..., :2], 0.))


def test_oom_retries_same_starts_once_before_optimizer(monkeypatch):
    agent = Learner.__new__(Learner)
    ids = torch.arange(8)
    agent.device = torch.device("cuda")
    agent.imagination_microbatch = 8
    agent.actor_graph = ActorGraph(agent.device)
    calls = []
    agent._starts = lambda batch: ids
    agent.optimizers = {"policy": SimpleNamespace(zero_grad=lambda **kwargs: None)}
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def run(batch, starts):
        assert starts is ids
        calls.append(agent.imagination_microbatch)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("test")
        return "ok"

    agent._actor_chunks = run
    with pytest.warns(RuntimeWarning, match="retrying"):
        assert agent._actor_backward({}) == "ok"
    assert calls == [8, 4]
    calls.clear()
    agent.actor_graph.required = True
    agent.imagination_microbatch = 8
    with pytest.raises(torch.cuda.OutOfMemoryError):
        agent._actor_backward({})
    assert calls == [8]


def _actor_case(d, gait):
    from t1.waypoints import FanSampler

    task = Task(device=d, toys=8, dr_profile="deploy", waypoint_mode="fan",
                reward_profile="trot-clearance", gait=gait)
    if gait == "cat-smooth":
        task.contact_cost_scale = .5
        task.forward_start = True
    agent = Learner(task, d, hidden=32)
    if gait == "trot":
        agent.configure_toy_risk("expected")
    agent.fpm_active = False
    for module in agent.models.values():
        if module is not agent.policy:
            module.requires_grad_(False)
    p = torch.tensor([[[.0, .0, .38]]], device=d).repeat(1, 8, 1)
    s = (p, torch.eye(3, device=d).expand(1, 8, 3, 3), p*0, p*0,
         agent.task.home.repeat(1, 8, 1), torch.zeros(1, 8, 14, device=d))
    batch = dict(s=s, prev_action=torch.zeros(1, 8, 12, device=d),
                 phase=torch.linspace(0., .92, 8, device=d)[None, :],
                 contact=torch.ones(1, 8, 4, device=d), remaining=torch.ones(1, 8, device=d)*8.,
                 done=torch.zeros(1, 8, device=d, dtype=torch.bool))
    ids = torch.arange(8, device=d)
    batch.update(route=FanSampler(1, False, d).initial(s),
                 dr_previous=torch.cat([t.flatten(2) for t in s], -1),
                 dr_bias=torch.zeros(1, 8, 17, device=d),
                 dr_intensity=torch.ones(1, 8, device=d),
                 dr_obs_delay=torch.zeros(1, 8, device=d, dtype=torch.bool))
    schedule_inputs(task, d)
    return agent, batch, ids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph needs actual hardware")
@pytest.mark.parametrize("gait", ["trot", "cat-smooth"])
def test_full_horizon_cuda_graph_replays_new_data_and_gradients(monkeypatch, gait):
    monkeypatch.setenv("TOY_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGINATION_BATCH", "8")
    monkeypatch.setenv("IMAGINATION_MICROBATCH", "8")
    torch.manual_seed(994)
    d = torch.device("cuda:0")
    agent, batch, ids = _actor_case(d, gait)
    p = batch["s"][0]

    def sample():
        x, y, mask, stats = agent._actor_chunks(batch, ids)
        grads = torch.cat([par.grad.flatten() for par in agent.policy.parameters()])
        return x.clone(), y.clone(), mask.clone(), stats["imagined_return"].clone(), grads
    for _ in range(3):
        sample()
    for i in range(2):
        ids = ids.roll(1)
        p[..., 0].add_(.05)
        agent.actor_graph.enabled = False
        before = torch.cuda.get_rng_state(d)
        expected = sample()
        after = torch.cuda.get_rng_state(d)
        assert not torch.equal(before, after)
        torch.cuda.set_rng_state(before, d)
        agent.actor_graph.enabled = True
        actual = sample()
        assert torch.equal(after, torch.cuda.get_rng_state(d))
        assert agent.actor_graph.replays == i + 1
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-4)
        torch.nn.utils.clip_grad_norm_(agent.policy.parameters(), 1.)
        agent.optimizers["policy"].step()
    agent.fpm_active = True
    sample()
    assert agent.actor_graph.status == "warming" and agent.actor_graph.graph is None
    for _ in range(4):
        sample()
    assert agent.actor_graph.status == "replay"
    assert (agent.actor_graph.captures, agent.actor_graph.replays) == (2, 4)


def test_cuda_timed_defaults_never_leak(monkeypatch):
    for key in ("WM_BATCH", "IMAGINATION_BATCH", "TOY_COMPILE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TOY_CUDA_GRAPH", "0")
    with pytest.raises(RuntimeError, match="early exit"), timed_defaults(True):
        assert count("WM_BATCH", 1) == 1024
        assert count("IMAGINATION_BATCH", 1) == 4096
        assert os.environ["TOY_COMPILE"] == "1"
        assert os.environ["TOY_CUDA_GRAPH"] == "0"
        raise RuntimeError("early exit")
    with timed_defaults(False):
        assert "WM_BATCH" not in os.environ and "IMAGINATION_BATCH" not in os.environ
        assert "TOY_COMPILE" not in os.environ and os.environ["TOY_CUDA_GRAPH"] == "0"


@pytest.mark.parametrize("channels", [2, 3, 4])
def test_contact_probability_and_gradient_at_certain_hits(channels):
    from t1.wheel_dynamics import any_contact

    p = torch.rand(8, 2, channels, dtype=torch.double)
    p[0].zero_()
    p[1, :, 0] = 1.
    p[2, :, :2] = 1.
    p.requires_grad_()
    expected = 1. - (1. - p).prod(-1)
    actual = any_contact(p)
    torch.testing.assert_close(actual, expected)
    weights = torch.randn_like(expected)
    torch.testing.assert_close(torch.autograd.grad(actual, p, weights),
                               torch.autograd.grad(expected, p, weights))


@pytest.mark.parametrize("gait", ["trot", "cat-smooth"])
def test_imagination_has_no_hidden_scalar_reads(gait):
    # Profiler, not TorchDispatchMode: tensor subclasses take a different
    # prod_backward path that masks the synchronizing item() in Torch 2.9.
    agent, batch, ids = _actor_case(torch.device("cpu"), gait)
    agent.horizon = 2  # profile a recurrent slice, including the backward pass
    for active in (False, True):
        agent.fpm_active = active
        with torch.autograd.profiler.profile(use_kineto=False) as prof:
            agent._actor_chunks(batch, ids)
        blocked = {"aten::item", "aten::_local_scalar_dense", "aten::nonzero"}
        assert not blocked.intersection(e.name for e in prof.function_events)
        del prof


def test_invalidated_capture_restores_rng_before_eager_retry(monkeypatch):
    from contextlib import contextmanager
    from t1 import actor_graph

    closed = []
    gen = torch.Generator().manual_seed(71)
    clean = gen.clone_state()
    pool = (0, 19)
    cuda = torch.cuda
    monkeypatch.setattr(cuda, "current_device", lambda: 1)
    monkeypatch.setattr(cuda, "default_generators", (None, SimpleNamespace(
        clone_state=gen.clone_state, graphsafe_set_state=lambda g: gen.set_state(g.get_state()))))
    monkeypatch.setattr(cuda, "graph_pool_handle", lambda: pool)
    monkeypatch.setattr(cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(cuda, "CUDAGraph", object)
    monkeypatch.setattr(actor_graph, "_end_invalid_pool", lambda dev, h: closed.append((dev, h)))

    @contextmanager
    def invalidated(*args, **kwargs):
        assert kwargs["pool"] == pool
        try:
            yield
        finally:
            raise RuntimeError("cudaErrorStreamCaptureInvalidated")

    monkeypatch.setattr(cuda, "graph", invalidated)
    policy = torch.nn.Linear(1, 1, bias=False)
    starts = torch.arange(5)
    calls = []

    def imagine(data, ids):
        calls.append(ids.clone())
        noise = torch.randn(5, 1, generator=gen)
        if len(calls) == 1:
            policy.weight.grad = torch.full_like(policy.weight, 1e6)
            raise RuntimeError("original operator")
        assert policy.weight.grad is None
        return policy(noise).sum(), noise, noise, noise, {}

    agent = SimpleNamespace(policy=policy, optimizers={"policy": policy}, _imagine=imagine)
    graph = ActorGraph(torch.device("cpu"))
    graph.enabled = True
    with pytest.warns(RuntimeWarning, match="original operator"):
        noise, *_ = graph._replay(agent, {}, starts)
    assert not graph.enabled and graph.graph is None and graph.status == "capture_failed"
    assert graph.replays == 0 and closed == [(1, pool)]
    torch.testing.assert_close(calls, [starts, starts])
    torch.testing.assert_close(noise, torch.randn(5, 1, generator=clean))
    torch.testing.assert_close(policy.weight.grad, noise.sum().reshape(1, 1))
    policy.zero_grad(set_to_none=True)  # The caller clears gradients before the next update.
    graph.run(agent, {}, starts)
    torch.randn(5, 1, generator=clean)
    assert torch.equal(gen.get_state(), clean.get_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA stream invalidation")
def test_cuda_capture_failure_allows_subsequent_random_draws():
    from t1.actor_graph import _capture

    d = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=d)
    torch.randn(8, device=d)
    before = torch.cuda.get_rng_state(d)
    with torch.cuda.stream(stream), pytest.raises(RuntimeError, match="(?i)captur"):
        with _capture(torch.cuda.CUDAGraph(), stream):
            torch.randn(8, device=d).sum().item()  # invalidate on purpose
    assert torch.equal(torch.cuda.get_rng_state(d), before)
    assert torch.isfinite(torch.randn(8, device=d)).all()


def test_cleanup_is_limited_to_unfinished_private_pool(monkeypatch):
    from t1.actor_graph import _end_invalid_pool

    closed = []
    pool = (0, 7)
    monkeypatch.setattr(torch, "__version__", "2.9.0+cu128")
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")

    def end(device, handle):
        if closed:
            raise RuntimeError("endAllocatePool: not currently recording to mempool_id")
        closed.append(("end", device, handle))

    monkeypatch.setattr(torch._C, "_cuda_endAllocateToPool", end, raising=False)
    monkeypatch.setattr(torch._C, "_cuda_releasePool",
                        lambda d, p: closed.append(("release", d, p)), raising=False)
    _end_invalid_pool(1, pool)
    _end_invalid_pool(1, pool)
    assert closed == [("end", 1, pool), ("release", 1, pool)]
