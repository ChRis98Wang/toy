"""One active Risk policy, detached diagnostics, and a paired physical-domain check."""
from types import SimpleNamespace

import pytest
import torch

from tools.cat_diagnostics import arrival_counts, dr_probe, risk_readout
from tools import graph_resume as migration


def test_real_arrivals_are_disjoint_at_gentle_thresholds():
    episodes = [dict(goal=g, toy_events=n, peak_toy_force_n=f) for g, n, f in (
        (True, 2, 60.), (True, 0, 0.), (True, 3, 60.), (True, 2, 60.01),
        (True, 3, 60.01), (False, 4, 100.))]
    assert arrival_counts(episodes) == dict(arrival_gentle=2, arrival_peak_only=1,
                                           arrival_events_only=1, arrival_both=1)
    assert sum(arrival_counts([]).values()) == 0


def test_shadow_is_same_path_reward_and_skill_uses_real_contact_rate():
    assert not risk_readout({})
    losses = dict(imagined_contact_risk_cost=.25, imagined_reward=2., real_toy_rate=.5, risk_brier=.125)
    assert risk_readout(losses) == dict(imagined_shadow_reward=2.25, risk_brier_skill=.5)
    assert losses["imagined_reward"] == 2.
    for p in (0., 1.):
        assert risk_readout(dict(losses, real_toy_rate=p))["risk_brier_skill"] is None


def test_aligned_domain_and_policy_history_are_kept_together():
    # Each state identifies the original lane. A wrong encoder adds one
    # discrepancy, a complete domain swap changes the explicit PD path too.
    x = torch.arange(4.).reshape(1, 4, 1)
    batch = dict(done=torch.zeros(1, 4, dtype=torch.bool), s=(x,), next_s=(2 * x,),
                 dr_physics=x, dr_delay=x / 5, wheel_params=x + 2, dr_prev_target=x + 10,
                 phase=x, action=x + 1, prev_action=x - 1)
    calls = []

    def transition(state, action, prev, phase, dr, previous_target, latent, *, inputs):
        assert not torch.is_grad_enabled()
        assert inputs is state
        assert torch.equal(phase, state[0])
        assert torch.equal(action, phase + 1) and torch.equal(prev, phase - 1)
        assert torch.equal(previous_target, phase + 10)
        assert torch.equal(dr["dr_prev_target"], previous_target)
        assert torch.equal(dr["wheel_params"], dr["dr_physics"] + 2)
        assert torch.equal(dr["dr_delay"], dr["dr_physics"] / 5)
        calls.append(1)
        return ((latent + dr["dr_physics"],),), None

    agent = SimpleNamespace(
        wm_batch=4, error_floor=torch.tensor(.1), task=SimpleNamespace(wm_inputs=lambda s: s),
        wm=SimpleNamespace(out_norm=SimpleNamespace(std=lambda: torch.tensor(1.)),
                           targets=lambda s, p: s[0] - p[0]),
        _transition=transition, _physics_latent=lambda dr: dr["dr_physics"])
    rng = torch.get_rng_state()
    obs = dr_probe(agent, batch, 25)
    assert torch.equal(rng, torch.get_rng_state()) and len(calls) == 3
    assert obs["wm_probe_n"] == 4 and obs["wm_probe_dyn1"] == 0
    assert obs["wm_probe_swapped_dr_dyn1"] == 4 * obs["wm_probe_swapped_code_dyn1"] > 0
    agent.wm_batch = 1
    assert dr_probe(agent, batch, 25) == {"wm_probe_n": 0}


@pytest.mark.parametrize("continuing", [True, False])
def test_only_verified_runner_pair_can_resume_across_hub_guard(continuing):
    from tools.strict_timed import digest

    old = next(k for k, v in migration._HUB_RUNNERS.items() if v == digest(continuing))
    assert not migration.graph_resume(dict(runner=old), digest(not continuing))
    assert not migration.graph_resume(dict(runner="unrelated"), digest(continuing))
