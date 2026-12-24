"""Check phase isolation and controller weights on real packed CPU replay."""
import pytest
import torch

from . import test_mix_g_train
from .distill_aux import MemoryHeads
from .distill_fk import trajectory_weights
from .distill_h_loss import balance_actions
from .distill_loss import update_student
from .distill_policy import JointStudent
from .distill_protocol import prepare_actions, protocol_config
from .train import make_optimizer


def test_group_mass_preserves_focus_and_caps_rare_states():
    demo = torch.tensor([[False, False, True, True, True]])
    weights = torch.tensor([[1., 3., 8., 8., 0.]])
    adjusted = balance_actions(weights, demo, 10)
    torch.testing.assert_close(adjusted, torch.tensor([[1.5, 4.5, 2., 2., 0.]]))
    # Teacher-free rollouts retain the same relative precision emphasis.
    torch.testing.assert_close(balance_actions(weights, ~demo, 10), weights / 2)
    for fixed in (torch.zeros_like(demo), torch.ones_like(demo)):
        torch.testing.assert_close(balance_actions(weights, fixed, 10), weights / 2)
    rare = torch.tensor([[1., 0., 99., 0., 0.]])
    torch.testing.assert_close(balance_actions(rare, demo, 100), torch.tensor([[4., 0., 96., 0., 0.]]))
    assert not balance_actions(rare * 0., demo, 100).any()


def test_balances_touchdown_separately_and_ignores_broken_pairs():
    valid = torch.ones(2, 6, dtype=torch.bool)
    swing = torch.zeros(2, 6, 4, dtype=torch.bool)
    swing[0, :, 3] = True
    takeover = valid.clone()
    takeover[:, 0] = False
    pair = valid[:1].clone()
    pair[0, -1] = False
    target = torch.zeros(2, 6, 12)
    batch = dict(valid=valid, adaptive_distill=valid, takeover=takeover, teacher=target,
                 measured_q=target, swing=swing)
    result = trajectory_weights(batch, pair, 12, balance=True)
    for name in ("fk_swing_weight", "fk_edge_weight"):
        assert result[name].sum().item() == pytest.approx(12.)
        assert result[name][:, 0].sum().item() == pytest.approx(.60 * 12)
    assert not result["fk_edge_weight"][:, -1].any()


def _fixture():
    torch.manual_seed(923)
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True)
    prepare_actions(model, protocol_config("H", {}, False), 3.2)
    dummy = test_mix_g_train._Rollout(None, None, model, None, None)
    initial, batch, _ = dummy.collect(9, 0, 1., False)
    batch["adaptive_distill"] = batch["valid"]
    heads = MemoryHeads(model.actor.memory_dim, .02, 0., 0., foothold_weight=.01, support=True)
    opt = make_optimizer(model, 0.)
    opt.add_param_group(dict(params=heads.parameters()))
    return model, initial, batch, heads, opt


def test_perception_only_leaves_actuation_and_forecast_out_of_adam():
    model, initial, batch, heads, opt = _fixture()
    stats = update_student(model, opt, initial, batch, 2, heads=heads, precision_distill=True,
                           swing_weight=2., delta_weight=.3, h_phase="perception")
    assert stats["h_student_action_share"] == stats["future_risk_samples"] == 0
    assert not ({"joint_loss", "fk_loss", "delta_loss", "future_risk_loss"} & stats.keys())
    for key in ("terrain_loss", "support_bce", "candidate_bce", "foothold_loss", "odometer_loss"):
        assert stats[key] > 0.
    for inactive in (model.actor.module, model.candidates.mapper, model.future_risk, model.foot_memory.mapper):
        for param in inactive.parameters():
            assert param.grad is None and param not in opt.state
    assert model.candidates.predict.weight.grad.abs().max() > 0.
    assert heads.terrain.weight.grad.abs().max() > 0.
    assert any(p.grad is not None and p.grad.abs().max() > 0. for p in model.actor.observation_encoders.parameters())
    batch["takeover"][0, 0] = False
    with pytest.raises(ValueError, match="teacher-controlled"):
        update_student(model, opt, initial, batch, heads=heads, precision_distill=True, h_phase="perception")


def test_autonomous_action_floor_uses_rollout_not_microbatch_counts():
    model, initial, batch, heads, opt = _fixture()
    batch["takeover"][:, 0] = False
    batch["leg_toy_peak_n"][batch["takeover"]] = 120.
    batch["leg_toy_peak_n"][2, 0, 2] = 90.
    # Only ticks 0 and 1 in lane 0 precede a hard strike.
    for phase, size in (("imitation", 1), ("handoff", 3)):
        stats = update_student(model, opt, initial, batch, size, heads=heads, precision_distill=True,
                               swing_weight=2., delta_weight=.3, h_phase=phase)
        assert stats["h_student_action_share"] == pytest.approx(.60)
        assert stats["prehard_steps"] == 2
        assert stats["future_hard_rate_RR"] == 0.
        assert stats["future_hard_rate_RL"] > 0.
        assert stats["fk_touchdown_count"] == 12
        if size == 1:
            first = stats
        else:
            for name in ("joint_loss", "fk_loss", "fk_swing_loss", "fk_touchdown_loss", "delta_loss", "loss"):
                assert stats[name] == pytest.approx(first[name], rel=1.e-4, abs=1.e-6)
