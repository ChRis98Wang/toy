"""The continuing course keeps the four-beat reward and adds a local force gradient."""

import torch

from t1 import robot
from t1.contact_cost import body_gaps, imagined_cost
from t1.gait import Cat
from t1.sim import DT
from t1.task import Task


def test_cat_sweep_preserves_stable_progress_and_senses_all_bodies():
    task = Task("cpu", toys=16, gait="cat")
    assert isinstance(task.gait, Cat) and task.reward_profile == "stable-progress"
    assert task.contact_cost_scale == 0
    phase = torch.arange(4) / 4 + 0.1
    p = torch.tensor([[toy.x, toy.y, 0.37] for toy in task.toys[:4]])
    rotation = torch.eye(3).repeat(4, 1, 1)

    def state(pos, clock):
        joints = task.home.repeat(4, 1)
        joints[:, robot.ACTUATED_INDICES] = task.gait.reference(clock)
        return pos, rotation, pos * 0, pos * 0, joints, joints * 0

    start = state(p, phase)
    next_phase = task.advance(phase)
    end = state(p + torch.tensor([0.004, 0., 0.]), next_phase)
    action = torch.zeros(4, 12)
    args = (start, end, action, action, phase, task.gait.clock(phase)[0], task.gait.clock(next_phase)[0])
    strict = task.reward(*args)
    assert "probe_gaps" not in strict[-1]
    task.contact_cost_scale = 1.
    continuing = task.reward(*args, sweep=True)
    probes = continuing[-1].pop("probe_gaps")
    assert probes.shape == (4, 25) and torch.isfinite(probes).all()
    torch.testing.assert_close(strict, continuing, rtol=0, atol=0)


def test_each_swept_probe_penalizes_its_own_force_head_and_reaches_geometry():
    # Forefeet, front shanks (two stations), rear hubs, wheel arcs, rear
    # shanks, thighs, base. Put exactly one probe close to a toy per row.
    heads = torch.tensor([0, 1, 4, 5, 4, 5, 6, 7] + [2] * 5 + [3] * 5 + [6, 7, 8, 9, 10, 11, 12])
    rows = torch.arange(25)
    probes = torch.full((25, 25), 0.5)
    probes[rows, rows] = 0.001
    gaps = body_gaps(probes.requires_grad_())
    assert gaps.shape == (25, 13)
    assert torch.equal(gaps.argmin(-1), heads)
    force = torch.zeros(25, 13, 3)
    force[..., 2] = 50
    cost, occupancy = imagined_cost(gaps, force.requires_grad_(), 0., DT)
    assert (cost > 0).all() and not occupancy.requires_grad
    cost.sum().backward()
    assert (probes.grad.diagonal() < 0).all()
    assert (force.grad[rows, heads, 2] > 0).all()
    assert torch.equal((force.grad[..., 2] > 0).sum(-1), torch.ones_like(rows))
