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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph needs actual hardware")
def test_full_horizon_cuda_graph_replays_new_data_and_gradients(monkeypatch):
    monkeypatch.setenv("TOY_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGINATION_BATCH", "8")
    monkeypatch.setenv("IMAGINATION_MICROBATCH", "8")
    torch.manual_seed(994)
    d = torch.device("cuda:0")
    agent = Learner(Task(device=d, toys=8), d, hidden=32)
    for module in (agent.wm, agent.critic, agent.fpm):
        module.requires_grad_(False)
    p = torch.tensor([[[.0, .0, .38]]], device=d).repeat(1, 8, 1)
    s = (p, torch.eye(3, device=d).expand(1, 8, 3, 3), p*0, p*0,
         agent.task.home.repeat(1, 8, 1), torch.zeros(1, 8, 14, device=d))
    batch = dict(s=s, prev_action=torch.zeros(1, 8, 12, device=d),
                 phase=torch.linspace(0., .92, 8, device=d)[None, :],
                 contact=torch.ones(1, 8, 4, device=d), remaining=torch.ones(1, 8, device=d)*8.,
                 done=torch.zeros(1, 8, device=d, dtype=torch.bool))
    ids = torch.arange(8, device=d)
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
        expected = sample()
        agent.actor_graph.enabled = True
        actual = sample()
        assert agent.actor_graph.replays == i + 1
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-4)
        torch.nn.utils.clip_grad_norm_(agent.policy.parameters(), 1.)
        agent.optimizers["policy"].step()
    agent.fpm_active = False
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
