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


@pytest.mark.parametrize("required", [True, False])
def test_oom_retries_same_starts_once_before_optimizer(monkeypatch, required):
    agent = Learner.__new__(Learner)
    ids = torch.arange(8)
    agent.device = torch.device("cuda")
    agent.imagination_microbatch = 8
    agent.actor_graph = ActorGraph(agent.device)
    agent.actor_graph.required = required
    agent.actor_graph.status = "warming"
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


@pytest.mark.parametrize("status", ["capturing", "capture_failed", "replay"])
def test_required_graph_does_not_retry_oom_after_warming(status):
    agent = Learner.__new__(Learner)
    agent.device = torch.device("cuda")
    agent.actor_graph = ActorGraph(agent.device)
    agent.actor_graph.required = True
    agent.actor_graph.status = status
    agent.imagination_microbatch = 4
    agent._starts = lambda batch: torch.arange(8)

    def fail(batch, ids):
        raise torch.cuda.OutOfMemoryError("do not retry")

    agent._actor_chunks = fail
    with pytest.raises(torch.cuda.OutOfMemoryError, match="do not retry"):
        agent._actor_backward({})


def test_graph_chunks_copy_static_outputs_before_reuse():
    agent = Learner.__new__(Learner)
    agent.policy = torch.nn.Linear(1, 1, bias=False)
    agent.optimizers = {"policy": torch.optim.SGD(agent.policy.parameters(), lr=.1)}
    agent.imagination_microbatch = 2
    calls = []
    x, y, mask = torch.zeros(2, 2, 1), torch.zeros(2, 2), torch.zeros(2, 2, dtype=torch.bool)
    grad = torch.zeros_like(agent.policy.weight)
    report = dict(imagined_return=torch.tensor(0.), imagined_reward=torch.tensor(0.),
                  imagination_batch=torch.tensor(2.))

    def run(learner, batch, ids, *, first_chunk, last_chunk):
        calls.append((first_chunk, last_chunk))
        assert learner.policy.weight.grad is None
        learner.policy.weight.grad = grad.fill_(ids.float().mean())
        x[..., 0].copy_(ids)
        y.copy_(ids * 3)
        mask[0].fill_(True)
        mask[1].copy_(ids < 2)
        report["imagined_return"].copy_(ids.float().mean())
        report["imagined_reward"].copy_(y[mask].mean())
        return x, y, mask, report

    agent.actor_graph = SimpleNamespace(required=True, enabled=True, run=run)
    ids = torch.tensor([0, 1, 4, 5, 2, 3])
    features, target, alive, stats = agent._actor_chunks({}, ids)
    assert calls == [(True, False), (False, False), (False, True)]
    assert features[0, :, 0].tolist() == ids.tolist()
    assert target[1].tolist() == (3 * ids).tolist()
    assert torch.equal(alive[1], ids < 2)
    assert stats["imagined_reward"] == target[alive].mean()
    assert stats["imagined_return"] == ids.float().mean()
    assert stats["imagination_batch"] == 6 and stats["imagination_microbatch"] == 2
    grad.zero_()
    assert agent.policy.weight.grad.item() == pytest.approx(2.5)


def _actor_case(d):
    from t1.waypoints import FanSampler

    task = Task(device=d, toys=8, dr_profile="deploy", waypoint_mode="fan",
                reward_profile="stable-progress", gait="cat-smooth")
    task.contact_cost_scale = .5
    agent = Learner(task, d, hidden=32)
    agent._add_contact_risk()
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


def test_cpu_full_horizon_split_matches_one_actor_update(monkeypatch):
    """Run real Cat + Risk BPTT through the graph aggregation path without CUDA."""
    from t1.actor_graph import _backward

    torch.manual_seed(994)
    agent, batch, ids = _actor_case(torch.device("cpu"))
    batch["dr_intensity"].zero_()  # Ignore differences in grouping of noise draws.
    batch["remaining"][0, :3] = torch.tensor([.02, .10, .16])
    agent.actor_graph.required = True
    monkeypatch.setattr(agent.actor_graph, "run",
                        lambda agent, batch, starts, **kwargs: _backward(agent, batch, starts))

    def run(micro):
        agent.imagination_microbatch = micro
        x, y, mask, stats = agent._actor_chunks(batch, ids)
        assert stats.pop("imagination_microbatch") == micro
        grads = torch.cat([p.grad.flatten() for p in agent.policy.parameters()])
        assert grads.norm() > 0 and len(x) == 32
        return x, y, mask, stats, grads

    torch.testing.assert_close(run(4), run(8), atol=2e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph needs actual hardware")
@pytest.mark.parametrize("micro", [8, 4])
def test_full_horizon_cuda_graph_replays_new_data_and_gradients(monkeypatch, micro):
    monkeypatch.setenv("TOY_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGINATION_BATCH", "8")
    monkeypatch.setenv("IMAGINATION_MICROBATCH", str(micro))
    torch.manual_seed(994)
    d = torch.device("cuda:0")
    agent, batch, ids = _actor_case(d)
    agent.actor_graph.required = True
    p = batch["s"][0]

    def sample():
        x, y, mask, stats = agent._actor_chunks(batch, ids)
        grads = torch.cat([par.grad.flatten() for par in agent.policy.parameters()])
        return x.clone(), y.clone(), mask.clone(), stats["imagined_return"].clone(), grads
    for _ in range(3):
        sample()
    assert agent.actor_graph.warmed == 3 and agent.actor_graph.captures == 0
    for i in range(2):
        ids = ids.roll(1)
        p[..., 0].add_(.05)
        agent.actor_graph.enabled = agent.actor_graph.required = False
        before = torch.cuda.get_rng_state(d)
        expected = sample()
        after = torch.cuda.get_rng_state(d)
        assert not torch.equal(before, after)
        torch.cuda.set_rng_state(before, d)
        agent.actor_graph.enabled = agent.actor_graph.required = True
        actual = sample()
        assert torch.equal(after, torch.cuda.get_rng_state(d))
        assert agent.actor_graph.replays == (i + 1) * (8 // micro)
        assert agent.actor_graph.captures == 1
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-4)
        torch.nn.utils.clip_grad_norm_(agent.policy.parameters(), 1.)
        agent.optimizers["policy"].step()
    agent.fpm_active = True
    sample()
    assert agent.actor_graph.status == "warming" and agent.actor_graph.graph is None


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


def test_imagination_has_no_hidden_scalar_reads():
    # Profiler, not TorchDispatchMode: tensor subclasses take a different
    # prod_backward path that masks the synchronizing item() in Torch 2.9.
    agent, batch, ids = _actor_case(torch.device("cpu"))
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
