"""Opt-in PPO penalties on measured transitions. CPU only, no simulator or assets."""
from itertools import product

import pytest
import torch

from .distill_ppo import gae, policy_mask
from .distill_touchdown import landing_carry
from .mix_i import impact_costs


def _batch(ticks=1, lanes=1):
    shape = (ticks, lanes)
    return dict(body_peak_n=torch.zeros(shape), wheel_peak_n=torch.zeros(*shape, 2),
                leg_toy_peak_n=torch.zeros(*shape, 4), swing=torch.zeros(*shape, 4, dtype=torch.bool),
                landing_observed=torch.zeros(*shape, 4, dtype=torch.bool),
                landing_error_world=torch.zeros(*shape, 4, 2))


def test_additive_costs_leave_baseline_and_masked_returns_unchanged():
    batch = _batch(1, 4)
    batch.update(valid=torch.tensor([[True, True, True, False]]),
                 takeover=torch.tensor([[False, True, False, False]]),
                 ppo_lane=torch.tensor([[True, False, False, True]]))
    # One rear wheel hit in commanded swing and a first support 3 cm off.
    for key in ("wheel_peak_n", "leg_toy_peak_n", "landing_observed", "swing"):
        batch[key][..., -1] = True if batch[key].dtype == torch.bool else 180.
    batch["body_peak_n"].fill_(180.)
    batch["landing_error_world"][..., -1, 1] = .03
    baseline = impact_costs(batch)
    assert list(baseline) == ["impact_hard", "impact_excess", "rear_contact", "touchdown"]
    torch.testing.assert_close(sum(baseline.values()), torch.full((1, 4), .274))
    weights = dict(precision=.02, swing=.06, wheel=.06)
    for flags in product((False, True), repeat=3):
        opts = dict(zip(weights, flags))
        costs = impact_costs(batch, **opts)
        for key, value in baseline.items():
            assert torch.equal(costs[key], value)
        extras = {key for key, on in opts.items() if on}
        assert costs.keys() - baseline.keys() == extras
        reward = -sum(costs.values())
        _, returns = gae(reward, torch.zeros_like(reward), torch.zeros(4), batch["valid"],
                         policy_mask(batch), .99, .95)
        expected = -.274 - sum(weights[k] for k in extras)
        torch.testing.assert_close(returns, torch.tensor([[expected, 0., 0., 0.]]))


def test_precision_first_support_only_across_rollouts():
    def chunk(ticks):
        batch = _batch(ticks, 1)
        batch.update(foot_contact=torch.zeros_like(batch["swing"]),
                     foothold_valid=torch.ones_like(batch["swing"]),
                     valid=torch.ones(ticks, 1, dtype=torch.bool),
                     takeover=torch.zeros(ticks, 1, dtype=torch.bool),
                     measured_q=torch.zeros(ticks, 1, 12), landing_rotation=torch.zeros(ticks, 1, 2, 3))
        return batch

    start = chunk(1)
    start["swing"].fill_(True)
    batch = chunk(3)
    batch["landing_initial_air"] = landing_carry(start)
    batch["foot_contact"][::2] = True  # support, unload, rebound
    batch["landing_error_world"][:, 0, :, 0] = torch.tensor([.01, .03, .10, .30])
    batch["foothold_valid"][..., 3] = False
    landing_carry(batch)
    assert batch["landing_observed"].sum() == 3
    costs = impact_costs(batch, precision=True)
    torch.testing.assert_close(costs["precision"][:, 0], torch.tensor([.06, 0., 0.]))


def test_swing_clock_and_wheel_provenance():
    batch = _batch(1, 5)
    # Stance front hit, grazing swing, loaded swing, both wheels and shank-only.
    batch["leg_toy_peak_n"][0] = torch.tensor([[200., 0., 0., 0.], [.5, 30.25, 0., 0.],
                                                [0., 0., 60., 0.], [0., 0., 60., 61.],
                                                [0., 0., 200., 0.]])
    batch["wheel_peak_n"][0, 2:4] = torch.tensor([[.5, 0.], [60., 61.]])
    batch["body_peak_n"] = batch["leg_toy_peak_n"].amax(-1)
    batch["swing"][0, 1:, :] = True
    batch["foot_contact"] = torch.ones_like(batch["swing"])
    costs = impact_costs(batch, swing=True, wheel=True)
    torch.testing.assert_close(costs["swing"][0], torch.tensor([0., .03, .04, .10, .06]))
    torch.testing.assert_close(costs["wheel"][0], torch.tensor([0., 0., 0., .10, 0.]))


def test_incomplete_signals_fail_closed():
    batch = _batch()
    batch.pop("wheel_peak_n")
    batch.pop("body_peak_n")
    assert list(impact_costs(batch)) == ["impact_excess", "rear_contact", "touchdown"]
    for name in ("precision", "swing", "wheel"):
        with pytest.raises(ValueError, match="impact_v3"):
            impact_costs(batch, **{name: True})
    batch = _batch()
    batch.pop("leg_toy_peak_n")
    assert "wheel" in impact_costs(batch, wheel=True)
    with pytest.raises(ValueError, match="swing"):
        impact_costs(batch, swing=True)
    batch["landing_error_world"] = torch.zeros(1, 1, 4, 3)
    with pytest.raises(ValueError, match="XY"):
        impact_costs(batch, precision=True)
