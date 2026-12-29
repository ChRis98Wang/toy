"""Asymmetric PPO invariants on T1 geometry and real student replay."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from . import distill_loss, distill_rollout, rl_finetune
from . import distill_ppo as ppo
from . import rl_critic as critic
from .test_candidate_risk import geometry  # noqa: F401
from .test_rl_rollout import _simulation, _student


def _state(n):
    from t1 import robot

    home = torch.tensor(robot.QPOS0).expand(n, -1)
    v = torch.zeros(n, 3)
    return home[:, :3], torch.eye(3).repeat(n, 1, 1), v, v, home[:, 7:], torch.zeros(n, 14)


def _context(legs, n):
    legs.task.half_width = 1.0
    legs.rear_limit = -0.3
    legs.remaining = torch.full((n,), 20.0)
    legs.dynamics.sim = SimpleNamespace(model=SimpleNamespace(geom_friction=torch.ones(n, 1, 3)))
    legs.dynamics.floor = 0
    legs.feedback.obs_ticks = torch.zeros(n)
    legs.episodes = SimpleNamespace(events=torch.zeros(n, dtype=torch.long), peak=torch.zeros(n))


def test_geometry_tracks_axle_and_counters_are_pre_action():
    from t1 import robot

    state = _state(1)
    legs = SimpleNamespace(
        task=SimpleNamespace(), dynamics=SimpleNamespace(), feedback=SimpleNamespace(cmd_ticks=torch.ones(1))
    )
    _context(legs, 1)
    raw = critic.snapshot(legs, state)
    legs.episodes.events.fill_(3)
    legs.episodes.peak.fill_(61.0)
    legs.feedback.cmd_ticks.zero_()
    assert raw[0, -1] == 1 and raw[0, -3] == 0.0
    assert critic.snapshot(legs, state)[0, -1] == 0.0
    hm = SimpleNamespace(
        h=torch.zeros(401, 401), toy_margin=torch.ones(401, 401), ox=-1.0, oy=-1.0, res=0.005, nx=401, ny=401
    )
    x = critic.encode(raw.requires_grad_(), hm)
    assert not x.requires_grad and x.shape == (1, critic.WIDTH)
    feet, _, _, axes = robot.kinematics(state[0], state[1], state[4])
    center = feet[0, 2, :2] - critic.HUB_OFFSET * axes[0, 9, :2]
    i, j = ((center + 1.0) / 0.005).round().long()
    hm.h[i, j] = 0.065
    hm.toy_margin[i, j] = 0.0
    diff = (critic.encode(raw, hm) - x)[0, -180:].reshape(2, 10, 9)
    assert diff[0, 4, 1] > 0.9 and diff[1, 4, 1] == -1
    assert not diff[:, 2, 1].any() and not diff[:, 5, 1].any()


@pytest.mark.parametrize("weights", [critic.EQUAL, (1., 1., 1.25), (.8, 1.3, 1.6)])
def test_split_gae_equals_scalar_across_done_and_invalid_gaps(weights):
    torch.manual_seed(73)
    single = _student("motion")
    split = deepcopy(single)
    before = torch.get_rng_state()
    critic.attach(single, "privileged", adv_weights=weights)
    critic.attach(split, "privileged-split", adv_weights=weights)
    assert torch.equal(before, torch.get_rng_state())
    n = (12, 5)
    b = {
        "valid": torch.rand(n) > 0.1,
        "takeover": torch.zeros(n, dtype=torch.bool),
        "action": torch.randn(*n, 12),
        "logp": torch.zeros(n),
        "reward": torch.randn(n),
        "done": torch.rand(n) < 0.25,
        "ppo_lane": torch.rand(n) > 0.25,
        "proprio": torch.randn(*n, 44),
        "command": torch.randn(*n, 5),
        "privileged": torch.rand(*n, critic.WIDTH),
        "critic_parts": torch.randn(*n, 2),
    }
    with pytest.raises(ValueError, match="privileged"):
        ppo.value(single, b["proprio"], b["command"])
    assert torch.allclose(
        ppo.value(single, b["proprio"], b["command"], b["privileged"]),
        critic.combine(ppo.value(split, b["proprio"], b["command"], b["privileged"]), weights),
    )
    mask = ppo.policy_mask(b)
    b["critic_parts"][~mask] = float("nan")
    boot = torch.randn(5, 3)
    a = ppo.prepare(single, dict(b, bootstrap=critic.combine(boot, weights)), int(mask.sum()), ppo.PPOConfig())
    c = ppo.prepare(split, dict(b, bootstrap=boot), int(mask.sum()), ppo.PPOConfig())
    torch.testing.assert_close(a["ppo_adv"], c["ppo_adv"])
    torch.testing.assert_close(a["ppo_returns"], critic.combine(c["ppo_returns"], weights))
    assert not c["ppo_adv"].requires_grad and not c["ppo_returns"].requires_grad
    if weights != critic.EQUAL:
        with pytest.raises(ValueError, match="weighted"):
            ppo.prepare(single, dict({k: v for k, v in b.items() if k != "critic_parts"}, bootstrap=boot.sum(-1)),
                        int(mask.sum()), ppo.PPOConfig())
    assert not c["ppo_adv"][~mask].any()
    # The value error cannot train sensors, memory, policy or the original value net.
    inputs = [b[k].requires_grad_() for k in ("proprio", "command", "privileged")]
    ppo.value(split, *inputs).sum().backward()
    assert all(t.grad is None for t in inputs)
    assert all(p.grad is None for k, p in split.named_parameters() if not k.startswith("training_value."))
    assert split.training_value[0].weight.grad[:, 49:].abs().sum() > 0.0


@pytest.mark.parametrize("mode", critic.MODES[1:])
@pytest.mark.parametrize("weights", [critic.EQUAL, (1., 1., 1.25)])
def test_student_stream_with_privileged_update(geometry, monkeypatch, mode, weights):  # noqa: F811
    from .test_distill_d_replay import FootMemoryReplayTest

    fixture = FootMemoryReplayTest()
    fixture.setUp()
    model = _student("motion").eval()
    env, sensors = _simulation(geometry, monkeypatch, model, fixture.batch)
    _context(env.legs, 3)
    pose = _state(3)
    env.legs.state = lambda: pose
    env.legs.plan_inputs = lambda: (None, pose)
    cfg = ppo.PPOConfig(weight=1.0, epochs=1, std=0.02)
    args = SimpleNamespace(critic=mode, adv_weights=weights, resume=False, lr=1.0e-5, terrain_weight=0.0, risk_weight=0.0)
    opt, _, _ = rl_finetune.modules(model, {"config": {"motion_k": True}}, args)
    assert set(opt.param_groups[1]["params"]) == set(model.training_value.parameters())
    stream = distill_rollout.Stream(
        env, None, model, 2, "v25", ppo=cfg, rl_only=True, fast_distill=True, heavy_probability=0.7
    )
    stream.anticipate_toys = True
    stream._sensors = sensors
    stream.set_rl_roles(2)
    initial, b, _ = stream.collect(9, 0, 0.0)
    assert b["privileged"].shape == (9, 3, critic.WIDTH)
    assert "privileged" not in distill_loss._replay_inputs(model, b)
    assert b["issued_onsets"].shape == (9, 3, 2, 4, 2)
    split = mode == "privileged-split"
    assert b["bootstrap"].shape == ((3, 3) if split else (3,))
    if split:
        parts = critic.split_reward(b["reward"], b["critic_parts"])
        torch.testing.assert_close(parts.sum(-1), b["reward"])
        torch.testing.assert_close(parts[..., 1], -4.0 * b["done"])
        torch.testing.assert_close(parts[..., 2], torch.full((9, 3), -0.25))
    b["leg_toy_peak_n"].zero_()
    b["leg_toy_peak_n"][4, :, 3] = 80.0
    model.train()
    metrics = distill_loss.update_student(
        model,
        opt,
        initial,
        b,
        2,
        ppo=cfg,
        rl_only=True,
        imitation_scale=0.0,
        heads=None,
        stable_k=True,
        early_warning=True,
        motion_k=True,
        audit_history=True,
    )
    assert metrics["ppo_exact_kl_before"] < 1.0e-5 and metrics["ppo_exact_kl_after"] <= cfg.target_kl
    assert metrics["toy_anticipation_loss"] > 0.0
    assert "toy_80_120_rear_hard_samples" in metrics
    assert ("ppo_value_toy_loss" in metrics) == split
    assert metrics["ppo_weighted_reward"] == pytest.approx(metrics["ppo_reward"] - (weights[2]-1.)*.25, abs=1.e-5)
    assert model.training_value[0].weight[:, 49:].abs().sum() > 0.0


@pytest.mark.parametrize("bad", [(1., 1.), (1., 1., 0.), (-1., 1., 1.), (1., float("inf"), 1.),
                                 (1., 1., float("nan")), (True, 1., 1.)])
def test_invalid_advantage_weights(bad):
    with pytest.raises(ValueError, match="finite positive"):
        critic.weights(bad)


def test_weight_tilts_policy_but_preserves_unscaled_split_targets():
    model = _student("motion")
    critic.attach(model, "privileged-split")
    for p in model.training_value.parameters():
        p.detach().zero_()
    n = (1, 3)
    parts = torch.tensor([[[1., 0.], [0., -1.], [0., 0.]]])
    reward = torch.tensor([[1., -1., -1.]], requires_grad=True)
    b = dict(reward=reward, critic_parts=parts, valid=torch.ones(n, dtype=torch.bool),
             done=torch.ones(n, dtype=torch.bool), takeover=torch.zeros(n, dtype=torch.bool),
             proprio=torch.zeros(*n, 44), command=torch.zeros(*n, 5), action=torch.zeros(*n, 12),
             privileged=torch.zeros(*n, critic.WIDTH), logp=torch.zeros(n), bootstrap=torch.zeros(3, 3))
    baseline = ppo.prepare(model, b, 3, ppo.PPOConfig())
    model.training_value.adv_weights = (1., 1., 1.25)
    result = ppo.prepare(model, b, 3, ppo.PPOConfig())
    torch.testing.assert_close(result["ppo_returns"], baseline["ppo_returns"])
    expected = torch.tensor([[1., -1., -1.25]])
    torch.testing.assert_close(result["ppo_adv"], (expected-expected.mean()) / expected.std(unbiased=False))
    assert result["ppo_adv"][0, 2] < result["ppo_adv"][0, 1]
    assert not result["ppo_adv"].requires_grad
