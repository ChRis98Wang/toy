"""Replay a five-tick solver buffer on CPU, including the last tick and an autoreset."""
from types import SimpleNamespace

import torch

from qyro_t1.contacts import ToyEpisodes
from .distill_rollout import Stream
from .mix_i import impact_costs
from .test_distill_starts import reset_controller  # noqa: F401


def test_wheel_and_all_body_impacts_survive_reset(reset_controller):
    legs = reset_controller
    n = legs.n
    legs.collect_body_peaks = True
    legs.labels = legs.foothold_labels = legs.terrain_labels = legs.contact_labels = False
    legs.lo, legs.hi = -1., 1.
    legs.task.advance = lambda phase: phase
    legs.task.half_width, legs.task.finish_lead_m, legs.task.fan_fov_deg = 1., .15, 112
    legs._env = SimpleNamespace(episode_length_buf=torch.zeros(n), max_episode_length=10)
    legs.dynamics.apply = lambda rotation: None
    legs.episodes = ToyEpisodes(n, "cpu", 1, .004)
    legs.wheel_labels = SimpleNamespace(begin_step=lambda: None)
    legs.fast_contacts = SimpleNamespace(body_peaks=torch.zeros(n, 13), toy_peaks=torch.zeros(n, 1),
                                         forces=torch.zeros(n, 13, 4))
    legs.reset()
    ticks = torch.zeros(5, n, 13)
    ticks[0, 0, 2] = 60.    # RL wheel at the threshold
    ticks[1, 1, 6] = 180.   # RL shank
    ticks[2, 2, 11] = 180.  # RR upper leg
    ticks[3, 3, 12] = 420.  # chassis only
    ticks[4, 4, 3] = 180.   # RR wheel at the very last substep
    ticks[0, 5, 2] = .5

    def step(command):
        legs.process_actions(command)
        for tick in ticks:
            legs.apply_actions()
            legs.fast_contacts.body_peaks.copy_(tick)
        legs.finish_step()
        legs.reset(torch.tensor([4]))

    stream = Stream.__new__(Stream)
    stream.env = SimpleNamespace(legs=legs, step=step)
    stream.fast = stream.adaptive = stream.collect_leg_peaks = stream.measure_forecast = False
    stream.model = SimpleNamespace(home=torch.zeros(12))
    stream.state = torch.zeros(n, 1)
    stream.ppo = stream.impact_penalty = True
    stream.clock = stream.navigation = stream.teacher = None
    stream._student = lambda *a, **k: (torch.zeros(n, 12), {})
    stream.ppo_lanes = torch.ones(n, dtype=torch.bool)
    stream.wheel_impact = True
    row = stream._step(0, 0.)
    assert row["wheel_peak_n"].shape == (n, 2)
    assert legs.info["leg_toy_peak_n"][:5, 2:].tolist() == [[60., 0.], [180., 0.], [0., 180.],
                                                            [0., 0.], [0., 180.]]
    stream.wheel_impact = False
    old = stream._step(1, 0.)
    ticks.zero_()
    stream._step(2, 0.)
    assert not legs.wheel_peak_n.any() and not legs.body_peak_n.any()
    assert row["wheel_peak_n"][:5].tolist() == [[60., 0.], [0., 0.], [0., 0.], [0., 0.], [0., 180.]]
    assert row["body_peak_n"][:5].tolist() == [60., 180., 180., 420., 180.]
    assert "wheel_peak_n" not in old
    torch.testing.assert_close((row["reward"] - old["reward"])[:5], torch.tensor([0., .1, .1, 0., .1]))
    row.update(landing_observed=torch.zeros(n, 4, dtype=torch.bool), landing_error_world=torch.zeros(n, 4, 2))
    costs = impact_costs(row)
    torch.testing.assert_close(costs["rear_contact"][:6], torch.tensor([.04, 0., 0., 0., .10, 0.]))
    torch.testing.assert_close(costs["impact_hard"][:6], torch.tensor([0., .1, .1, .1, .1, 0.]))
    torch.testing.assert_close(costs["impact_excess"][:6], torch.tensor([0., .05, .05, .10, .05, 0.]))
