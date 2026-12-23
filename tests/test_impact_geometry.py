"""Per-probe closing speeds for the optional conditional hard-hit model."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from t1 import robot
from t1.contact_geometry import grouped_gaps, sweep_with_endpoint
from t1.sim import DT
from t1.task import Task


def _sweep(monkeypatch, query, start, end):
    # Use probe centers directly to isolate the distance and time sampling.
    def probes(p, rotation, q, *, whole_body):
        assert whole_body
        return p[..., :4, :], p, p.new_full((25,), .01)

    monkeypatch.setattr(robot, "toy_probes", probes)
    task = SimpleNamespace(toy_field=SimpleNamespace(query=query))
    states = [(p, None, None, None, None) for p in (start, end)]
    original = sweep_with_endpoint(task, *states)
    measured = sweep_with_endpoint(task, *states, closing_dt=DT)
    assert len(original) == 4
    torch.testing.assert_close(measured[:4], original, rtol=0, atol=0)
    return measured[-1]


def test_closing_sign_units_and_gradients(monkeypatch):
    a = torch.zeros(2, 4, 25, 3, dtype=torch.float64)
    b = a.clone()
    b[:, 0, :, 0] = -.01   # approach at 0.5 m/s
    b[:, 1, :, 0] = .01    # separation
    b[:, 2, :, 1] = .01    # tangential motion
    # Last lane is stationary. Do not generate NaN derivatives of norm(0).
    closing = _sweep(monkeypatch, lambda x: x[..., 0], a.requires_grad_(), b.requires_grad_())
    assert closing.shape == (2, 4, 25)
    torch.testing.assert_close(closing[:, 0], torch.full_like(closing[:, 0], .5))
    assert not closing[:, 1:].any()
    closing.sum().backward()
    for grad, sign in ((a.grad, 1.), (b.grad, -1.)):
        expected = torch.zeros_like(grad)
        expected[:, 0, :, 0] = sign / DT
        torch.testing.assert_close(grad, expected)


def test_peak_before_midpoint_and_grid_jump_bound(monkeypatch):
    a = torch.zeros(1, 25, 3)
    b = a.clone()
    a[..., 0], b[..., 0] = -.005, .015
    # First 20 probes see the dip at t=.25. The final five only see
    # equal or increasing distances at t=0, .5 and 1.
    closing = _sweep(monkeypatch, lambda x: x[..., 0].abs(), a, b)
    torch.testing.assert_close(closing[..., :20], torch.ones_like(closing[..., :20]))
    torch.testing.assert_close(closing[..., 20:], torch.zeros_like(closing[..., 20:]))
    # Discontinuous distance across a cell boundary must not create a
    # fictitious speed greater than the probe's linear travel per second.
    bounded = _sweep(monkeypatch, lambda x: (x[..., 0] < 0).float(), a, b)
    torch.testing.assert_close(bounded, torch.ones_like(bounded))


def test_task_emits_closing_only_for_opted_in_sweeps():
    task = Task(seed=101, toys=16, gait="trot-precision")
    assert task.hard_hit_model == "gap"
    p = torch.tensor([[toy.x, toy.y, .4] for toy in task.toys[:2]])
    q = task.home.repeat(2, 1)
    s = p, torch.eye(3).repeat(2, 1, 1), p * 0, p * 0, q, q * 0
    end = (p + torch.tensor([.01, 0., 0.])).requires_grad_()
    action, load = torch.zeros(2, 12), torch.ones(2, 4)
    args = s, (end, *s[1:]), action, action, torch.zeros(2), load, load
    task.hard_hit_weight = 1.
    original = task.reward(*args, sweep=True, return_endpoint=True)
    assert "probe_closing" not in original[-1]
    task.hard_hit_model = "closing"
    assert "probe_closing" not in task.reward(*args)[-1]
    task.hard_hit_weight = 0.
    assert "probe_closing" not in task.reward(*args, sweep=True)[-1]
    task.hard_hit_weight = 1.
    result = task.reward(*args, sweep=True, return_endpoint=True)
    closing = result[-1].pop("probe_closing")
    assert closing.shape == (2, 25) and closing.requires_grad
    torch.testing.assert_close(result, original, rtol=0, atol=0)


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(), reason="private MJCF")
def test_lab_impact_probes_match_pre_reset_transition():
    pytest.importorskip("isaaclab")
    from qyro_t1.lab_env import LabEnv

    args = SimpleNamespace(device="cpu", num_envs=2, gait="trot-precision", dr_profile="deploy",
                           continue_on_contact=True, limit_n=.5, waypoint_mode="fan",
                           lab_graph=False, physics_wm="timed")
    env = LabEnv(args, seed=101, count=8, warming=False)
    try:
        env.reset()
        legs = env.legs
        legs.task.hard_hit_weight = 1.
        env.step(torch.zeros(2, 12))
        assert "hard_gaps" not in legs.transition and "hard_closing" not in legs.transition
        legs.task.hard_hit_model = "closing"
        env.episode_length_buf[0] = env.max_episode_length - 1
        env.step(torch.zeros(2, 12))
        row = legs.transition
        assert row["done"].tolist() == [True, False]
        assert "probe_gaps" not in legs.info and "probe_closing" not in legs.info
        _, _, gaps, _, speeds = sweep_with_endpoint(legs.task, row["s"], row["next_s"], closing_dt=DT)
        torch.testing.assert_close(row["hard_gaps"], gaps)
        torch.testing.assert_close(row["hard_closing"], speeds)
        torch.testing.assert_close(row["toy_gaps"], grouped_gaps(gaps))
    finally:
        env.close()
