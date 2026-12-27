"""K joint policy trust check. No robot asset, GPU or trained checkpoint required."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from . import distill, distill_loss, distill_ppo, distill_rollout, k_guard
from .packed import packed_replay
from .test_k_rollout import collected, geometry  # noqa: F401


def _optimizer():
    params = [torch.nn.Parameter(torch.zeros(2)) for _ in range(3)]
    optimizer = torch.optim.Adam([{"params": [p]} for p in params], lr=.1)
    for p in params:
        p.grad = torch.ones_like(p)
    return optimizer, params


def test_kl_is_joint_and_excludes_invalid_and_deterministic():
    mask = torch.tensor([[True, False], [False, True]])
    issued = torch.zeros(2, 2, 12)
    means = issued + .02
    means[~mask] = float("nan")
    assert k_guard.exact_sum(means, issued, mask, .02).item() == pytest.approx(12.)
    with pytest.raises(ValueError):
        k_guard.exact_sum(means, issued[..., :1], mask, .02)


def test_backtracking_keeps_one_adam_tick_and_checkpoint_rate():
    opt, (actor, critic, odo) = _optimizer()
    result = k_guard.guarded_step(opt, lambda: (float(actor.square().sum() * 20.), 0., 0.), .02)
    assert result["ppo_backtracks"] == 1
    assert result["ppo_exact_kl_after"] == pytest.approx(.01)
    assert result["ppo_kl_proposed"] == pytest.approx(.4)
    assert critic[0].item() == pytest.approx(-.1)
    assert actor[0].item() == pytest.approx(-result["actor_lr_effective"])
    assert torch.equal(actor, odo)
    assert all(s["step"] == 1 for s in opt.state.values())
    restored, _ = _optimizer()
    restored.load_state_dict(opt.state_dict())
    for i in (0, 2):
        assert 0 < restored.param_groups[i]["k_lr_factor"] == result["k_lr_factor_next"] < 1
    assert "k_lr_factor" not in restored.param_groups[1]


@pytest.mark.parametrize("initialize", [False, True])
@pytest.mark.parametrize("kl,error", [(1., RuntimeError), (float("nan"), FloatingPointError)])
def test_failed_trial_rolls_back_all_parameters_and_moments(initialize, kl, error):
    opt, params = _optimizer()
    if initialize:
        opt.step()
    snapshot, state = [p.detach().clone() for p in params], deepcopy(opt.state_dict())
    with pytest.raises(error):
        k_guard.guarded_step(opt, lambda: (kl, 0., 0.), .02)
    torch.testing.assert_close(params, snapshot, atol=0., rtol=0.)
    torch.testing.assert_close(opt.state_dict(), state, atol=0., rtol=0.)


@pytest.mark.parametrize("mode", ["wheel-risk", "map-concat", "warmup"])
def test_real_k_rollout_mean_and_accepted_kl(geometry, monkeypatch, mode):
    monkeypatch.setattr(distill_rollout.Stream, "stable_k", True, raising=False)
    model, ppo, init, batch, _ = collected.__wrapped__(geometry, monkeypatch, SimpleNamespace(param=mode))
    batch["adaptive_distill"] = batch["valid"]
    model.train()
    model.critic.requires_grad_(True)
    opts = SimpleNamespace(device="cpu", lr=2.e-4, terrain_weight=.02, risk_weight=0., foothold_weight=.01)
    opt, heads = distill._training_modules(model, opts, SimpleNamespace(risk_mix=0.))

    def update():
        return distill_loss.update_student(model, opt, init, batch, 2, heads=heads, swing_weight=2.,
                                           delta_weight=.3, ppo=ppo, precision_distill=True, imitation_scale=.5,
                                           early_warning=True, stable_k=True)
    assert batch["issued_mean"].shape == batch["action"].shape
    mask = distill_ppo.policy_mask(batch)
    if mode != "warmup":
        old = batch["issued_mean"]
        batch["issued_mean"] = old + .1
        with pytest.raises(RuntimeError, match="before Adam"):
            update()
        assert not opt.state
        batch["issued_mean"] = old
    metrics = update()
    assert metrics["student_updates"] == 1
    if mode == "warmup":
        assert not mask.any() and "ppo_exact_kl_after" not in metrics
        return
    with torch.no_grad():
        mean = packed_replay(model, init, batch)["mean"]
        expected = .5 * ((mean - old)[mask] / ppo.std).square().sum(-1).mean()
    assert metrics["ppo_exact_kl_before"] < 1.e-7
    assert metrics["ppo_exact_kl_after"] == pytest.approx(expected.item(), abs=1.e-6)
    assert metrics["ppo_exact_kl_after"] <= ppo.target_kl < metrics["ppo_kl_proposed"]
    assert metrics["ppo_backtracks"] >= 1 and metrics["ppo_samples"] == int(mask.sum())
