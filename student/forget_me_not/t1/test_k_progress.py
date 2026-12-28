"""Exercise the real K collector and fan waypoint switch without the Lab solver."""
import sys
from types import SimpleNamespace

import pytest
import torch

from .distill_protocol import SPATIAL_ACTOR
from .distill_rollout import Stream, traversal_reward
from .test_distill_starts import reset_controller  # noqa: F401


@pytest.mark.parametrize("motion", [False, True])
def test_ppo_progress_uses_pre_switch_waypoint_and_preserves_dx(reset_controller, monkeypatch, motion):
    legs = reset_controller
    n = legs.n
    z = torch.zeros(n)
    legs._env = SimpleNamespace(episode_length_buf=z.clone(), max_episode_length=10)
    legs._env.episode_length_buf[2] = 10
    legs.feedback.reset(torch.arange(n), torch.ones(n))
    legs.reset()
    legs.task.half_width, legs.task.fan_fov_deg, legs.task.finish_lead_m = 1.1, 112, .15
    legs.task.advance = lambda phase: phase
    legs.task.toys = []
    legs.route[:, :2] = torch.tensor([.5, 0.])
    legs.route[:3, :2] = torch.tensor([.09, .12])  # 15 cm away
    legs.accum, legs._leg_peaks = 0., None
    legs.external_block = z.bool()
    legs.foothold_labels = legs.terrain_labels = legs.contact_labels = False
    legs.sample_forces = lambda: torch.zeros(n, 13, 4)
    legs.episodes = SimpleNamespace(finish_step=lambda dx: dict(
        toy_events=z, toy_contact_s=z, toy_event_severity_delta=z, episode_toy_events=z,
        episode_peak_toy_force_n=z))
    legs.plan_inputs = lambda: (None, legs.state())

    def step(command):
        legs.target = command
        legs.before = legs.pending_plan[0]
        legs.qpos[:, 0] += .012
        legs.qpos[:3, 1] += torch.tensor([.016, -.04, .016])
        legs.finish_step()
        # Lab resets a terminal lane before the PPO collector reads its reward.
        assert legs.route[0, 0] != .09 and legs.route[1, 0] == .09
        legs.route[2].zero_()
        legs.qpos[2].zero_()

    monkeypatch.setitem(sys.modules, __package__ + ".distill_camera",
                        SimpleNamespace(ToyCamera=lambda *a, **kw: SimpleNamespace()))
    command = torch.zeros(n, 12)
    swing = torch.zeros(n, 4, dtype=torch.bool)
    teacher = SimpleNamespace(plan_step=lambda *a: (command, None, swing, ~swing))
    model = SimpleNamespace(initial=lambda n: torch.zeros(n, 1), home=command[0], action_profile=SPATIAL_ACTOR)
    env = SimpleNamespace(num_envs=n, legs=legs, device="cpu", step=step)
    stream = Stream(env, teacher, model, 42, None, ppo=True, fast_distill=True, precision_distill=True)
    stream._student = lambda *a, **kw: (command, {})
    if motion:
        stream.motion_k = True
    stream.set_mix_i(SimpleNamespace(phase="late", beta=0.), 42)
    row = stream._step(0, 0.)
    assert ("step_closing_m" in legs.info) == motion and "step_closing_m" not in row
    torch.testing.assert_close(row["step_dx_m"], z + .012)
    expected = 5. * (z + .012) - .005
    if motion:
        expected[:3] = 5. * (.8 * torch.tensor([.02, .15 - (.078**2 + .16**2)**.5, .02]) + .2 * .012) - .005
    expected[2] -= 2.
    torch.testing.assert_close(row["reward"], expected)
    legs.info["leg_toy_peak_n"] = torch.full((n, 4), 61.)
    torch.testing.assert_close(traversal_reward(legs.info, impact=True, motion_k=motion), expected - .10)
