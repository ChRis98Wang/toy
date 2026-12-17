"""Warm-up of the Trot residual policy's WM and FPM, using real physics labels."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from qyro_t1.registry import KD, TASK
from t1.learner import Learner
from t1.sim import Simulator
from t1.task import Task
from t1.train import stack
from t1.warmup import TrainingPhases, Warmup
from tools.strict_timed import init_from


def test_tgi_phases_do_not_restart_at_stage_or_resume():
    cfg = Warmup()
    phases = TrainingPhases(cfg)
    agent = SimpleNamespace(wm_window=8)
    for i, warm, active in [(1, True, False), (300, True, False),
                            (301, False, False), (1500, False, False), (1501, False, True)]:
        fill = phases.begin(agent, i, reset=i == 301)
        assert fill == (64 if i == 1 else 0)
        assert phases.warming is warm and agent.fpm_active is active
        assert cfg.policy_iteration(i) == max(i - 300, 0)
    saved = dict(warmup=asdict(cfg))
    assert Warmup.resolve(SimpleNamespace(), saved) == cfg
    with pytest.raises(ValueError, match="must match"):
        Warmup.resolve(SimpleNamespace(fpm_bootstrap=301), saved)


def test_warmup_fits_models_without_changing_actor_or_critic(monkeypatch):
    torch.manual_seed(31)
    t = Task(toys=0)
    sim = Simulator(t, 2, "cpu")
    agent = Learner(t, "cpu", hidden=16)
    cfg = Warmup(warmup_wm_batches=2, warmup_fpm_steps=2)
    phases = TrainingPhases(cfg)
    fill = phases.begin(agent, 1)
    agent.wm_batch = 8
    before = {k: {n: v.clone() for n, v in model.state_dict().items()}
              for k, model in agent.models.items()}
    batch = stack([sim.step(.1 * torch.randn(2, 12))[0] for _ in range(fill + 40)])
    assert not agent.fpm_active
    result = phases.update(agent, batch)
    assert result["wm_updates"] == result["fpm_updates"] == 2
    assert result["bptt_steps"] == 0 and "policy_loss" not in result
    assert result["fpm_label_share"] > 0
    for name in ("policy", "critic"):
        assert not agent.optimizers[name].state
        torch.testing.assert_close(agent.models[name].state_dict(), before[name], atol=0, rtol=0)
    for name in ("wm", "fpm"):
        assert agent.optimizers[name].state
        assert any(not torch.equal(p, before[name][n]) for n, p in agent.models[name].named_parameters())
    # The observation stays at 396 inputs and must not query the learned
    # predictor even though its weights changed during the preceding fit.
    with monkeypatch.context() as m:
        m.setattr(agent.fpm, "forward", lambda _: pytest.fail("premature activation"))
        obs = agent.proprio(sim.state(), sim.prev, sim.phase)
        extra = agent._scan(sim.state(), obs)
    assert extra.shape == (2, 340)
    torch.testing.assert_close(extra[:, -16:-8].reshape(2, 4, 2), t.envelope.center.expand(2, 4, 2))
    # The first policy batch on a new scene is only 40 rows, yet FPM must
    # keep learning. Guard coordinates before the 8 target deltas (+3 gaps for V).
    agent.policy_batch = 2
    assert phases.begin(agent, 301, reset=True) == 0
    sim.reset()
    result = phases.update(agent, stack([sim.step(.1 * torch.randn(2, 12))[0] for _ in range(40)]))
    assert result["fpm_updates"] == 2 and result["bptt_steps"] == 32
    assert result["policy_iteration"] == 1 and result["replay_steps"] == 40
    assert (agent.policy.extra_norm.var[-16:-8] >= .05**2).all()
    assert (agent.critic.norm.var[-19:-11] >= .05**2).all()


def test_pre_wheel_transfer_only_reuses_actor_and_foothold_predictor():
    t = Task(toys=0)
    source, target = Learner(t, "cpu"), Learner(t, "cpu")
    state = source.state_dict()
    state.pop("wheel_wm_version")
    state["wm"] = {"net.0.weight": torch.zeros(1)}
    ck = dict(task=TASK, hidden=1024, wheel_kd=KD, learner=state)
    before = target.wm.net[0].weight.detach().clone()
    assert not init_from(target, SimpleNamespace(settings=TASK, kd=KD), ck)
    torch.testing.assert_close(target.wm.net[0].weight, before)
    for key in ("policy", "fpm"):
        torch.testing.assert_close(target.models[key].state_dict(), state[key])
    target.load_state_dict(state)
    assert not target.wm_available
    with pytest.raises(ValueError, match="evaluation-only"):
        target.update({})
