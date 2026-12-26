"""PPO impact diagnostics must count only the actions used for policy updates."""
import torch

from .distill_rollout import _apply_impact


def test_activity_mask_and_landing_counts():
    valid = torch.tensor([[True, True, False, True, True]])
    flags = torch.ones(1, 5, 4, dtype=torch.bool)
    batch = dict(valid=valid, takeover=torch.tensor([[False, False, False, True, False]]),
                 ppo_lane=torch.tensor([[True, False, True, True, True]]), reward=torch.zeros(1, 5),
                 point_active=flags, swing=flags, landing_observed=flags.clone(),
                 landing_expected=flags.int(), landing_error_world=torch.full((1, 5, 4, 2), .05),
                 wheel_peak_n=torch.full((1, 5, 2), 70.), leg_toy_peak_n=torch.full((1, 5, 4), 70.),
                 body_peak_n=torch.full((1, 5), 70.))
    for key in ("wheel_peak_n", "leg_toy_peak_n", "landing_error_world"):
        batch[key][0, 4].zero_()
    batch["landing_observed"][0, 4, 0] = False
    stats = _apply_impact(batch, ("precision", "swing", "wheel"))
    for term, mean in (("precision", .08), ("swing", .12), ("wheel", .06)):
        assert stats[f"mix_i_cost_{term}_ticks"] == 1
        torch.testing.assert_close(stats[f"mix_i_cost_{term}"], torch.tensor(mean))
    assert stats["mix_i_precision_observed"] == 7
    assert stats["mix_i_precision_expected"] == 8
    assert stats["mix_i_point_draws"] == 8
