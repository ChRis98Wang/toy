"""Exercise the actual supervised losses, freeze boundary and both scan modes."""
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from t1.learner import Learner
from t1.sim import Simulator
from t1.task import Task
from t1.train import stack
from t1.warmup import ModelReplay, TrainingPhases, Warmup


def test_schedule_resume_and_layout_reset():
    cfg = Warmup()
    restored = Warmup.resolve(SimpleNamespace(), {"warmup": asdict(cfg)})
    assert restored == cfg
    with pytest.raises(ValueError, match="match"):
        Warmup.resolve(SimpleNamespace(wm_only_iters=0), {"warmup": asdict(cfg)})
    with pytest.raises(ValueError):
        Warmup(fpm_bootstrap=-1)
    phases = TrainingPhases(restored)
    agent = SimpleNamespace(wm_window=8)
    for i, name, count, use in (
        (1, "model_warmup", 0, False), (300, "model_warmup", 0, False),
        (301, "fixed_scan", 1, False), (1500, "fixed_scan", 1200, False),
        (1501, "learned_scan", 1201, True),
    ):
        assert phases.begin(agent, i, reset=i == 301) == (64 if i == 1 else 0)
        assert (cfg.phase(i), cfg.policy_iteration(i), agent.fpm_active) == (name, count, use)
    assert phases.replay is None
    assert TrainingPhases(cfg).begin(agent, 252) == 64
    assert TrainingPhases(cfg).begin(agent, 301) == 0


def test_replay_window_is_chronological_and_layout_local():
    replay = ModelReplay()
    for a, b in [(0, 104), (104, 144), (144, 230), (230, 466)]:
        row = torch.arange(a, b)
        out = replay.append(dict(phase=row, s=(row, row + 1), reward=row))
        assert "reward" not in out
        torch.testing.assert_close(out["phase"], torch.arange(max(b - 200, 0), b))
        torch.testing.assert_close(out["s"][1], out["phase"] + 1)
    phases = TrainingPhases(Warmup())
    phases.replay = replay
    phases.begin(SimpleNamespace(wm_window=8), 400, reset=True)
    assert not phases.replay.data


def test_real_warmup_then_resume_and_activate():
    torch.manual_seed(17)
    task = Task("cpu", toys=0, gait="cat-smooth")
    sim = Simulator(task, 3, "cpu")
    agent = Learner(task, "cpu", hidden=32)
    agent.wm_batch = 12
    cfg = Warmup(warmup_wm_batches=2, warmup_fpm_steps=2)
    phases = TrainingPhases(cfg)
    before = {name: {k: v.clone() for k, v in m.state_dict().items()} for name, m in agent.models.items()}
    n = phases.begin(agent, 300) + 40
    batch = stack([sim.step(.1 * torch.randn(3, 12))[0] for _ in range(n)])
    result = phases.update(agent, batch)
    assert result["wm_updates"] == result["fpm_updates"] == 2
    assert result["fpm_label_share"] > 0 and result["replay_steps"] == 104
    assert result["wm_window"] == 8 and result["bptt_steps"] == 0 and "policy_grad" not in result
    for name in ("policy", "critic"):
        torch.testing.assert_close(agent.models[name].state_dict(), before[name], rtol=0, atol=0)
        assert not agent.optimizers[name].state
    for name in ("wm", "fpm"):
        assert any(not torch.equal(before[name][k], v) for k, v in agent.models[name].named_parameters())
    clone = Learner(task, "cpu", hidden=32)
    clone.load_state_dict(agent.state_dict())
    clone.policy_batch = 4
    clone.wm_batch = 8
    assert not clone.fpm_active
    for i in (301, 1501):
        phases = TrainingPhases(cfg)
        phases.begin(clone, i, reset=True)
        result = phases.update(clone, batch)
        assert result["fpm_active"] == (i == 1501)
        assert result["bptt_steps"] == 32 and result["wm_window"] == 8
        assert result["policy_grad"] > 0 and result["critic_loss"] > 0
        assert clone.optimizers["policy"].state and clone.optimizers["critic"].state


def test_no_fpm_step_on_missing_contacts_or_short_history():
    task = Task("cpu", toys=0, gait="cat-smooth")
    sim = Simulator(task, 2, "cpu")
    agent = Learner(task, "cpu", hidden=16)
    agent.wm_batch = 4
    row = sim.step(torch.zeros(2, 12))[0]
    phases = TrainingPhases(Warmup(warmup_wm_batches=1))
    for i in (1, 2):
        phases.begin(agent, i)
        batch = stack([row] * 60)
        batch["contact"].fill_(1)
        batch["next_contact"].fill_(1)
        if i == 1:
            batch["contact"][0] = 0  # A label exists, but not enough time rows yet.
            batch["done"][0] = True
        else:
            phases.replay.data["contact"].fill_(1)
        result = phases.update(agent, batch)
        assert result["fpm_updates"] == 0 and not agent.optimizers["fpm"].state


def test_precision_fixed_scan_and_old_ik_warm_start(monkeypatch):
    from t1.gait import gait_settings
    from tools.strict_timed import init_from

    settings = gait_settings("cat-smooth")
    task = Task("cpu", toys=0, **settings)
    sim = Simulator(task, 2, "cpu")
    agent = Learner(task, "cpu", hidden=16)
    assert agent.policy.net[0].in_features == 396
    old = agent.state_dict()
    old.pop("wheel_wm_version")
    old.pop("fpm_active")
    old["wm"] = {"incompatible_old_weight": torch.ones(1)}
    ck = dict(learner=old, hidden=1024, task=settings, wheel_kd=.5)
    new = Learner(task, "cpu", hidden=16)
    before = {k: v.clone() for k, v in new.wm.state_dict().items()}
    assert not init_from(new, SimpleNamespace(kd=.5, settings=settings), ck)
    torch.testing.assert_close(new.wm.state_dict(), before)
    torch.testing.assert_close(new.fpm.state_dict(), agent.fpm.state_dict())
    torch.testing.assert_close(new.policy.state_dict(), agent.policy.state_dict())
    with pytest.raises(ValueError, match="Wheel WM"):
        new.load_state_dict(old)
    new.load_state_dict(old, inference=True)
    assert not new.wm_available and new.fpm_active

    TrainingPhases(Warmup()).begin(agent, 301)
    monkeypatch.setattr(agent.fpm, "forward", lambda *args: pytest.fail("FPM accessed in fixed scan mode"))
    state = sim.state()
    obs = agent.proprio(state, torch.zeros(2, 12), torch.zeros(2))
    scan = agent._scan(state, obs)
    assert scan.shape == (2, 4 * 9 * 9 + 16)
    torch.testing.assert_close(scan[:, -16:-8], task.bootstrap_xy.flatten().expand(2, -1))
