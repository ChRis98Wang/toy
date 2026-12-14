import torch

from t1.task import launch_stability_delta


def test_launch_delta_prefers_stable_progress_and_is_zero_outside_launch():
    p0 = torch.tensor([[0.10, 0, 0.37], [0.10, 0, 0.37], [0.60, 0, 0.37]])
    p = p0 + torch.tensor([[0.004, 0, 0], [0.004, 0, -0.11], [0.004, 0, -0.11]])
    R = torch.eye(3).expand(3, -1, -1).clone()
    R[1:, 2, 2] = 0.81
    w = torch.tensor([[0.1, 0, 0], [2.4, 0, 0], [2.4, 0, 0]])
    delta = launch_stability_delta(p0, p, R, w, torch.full((3,), 0.8))
    assert delta[0] == 0
    assert delta[1] < -2
    assert delta[2] == 0


def test_launch_delta_backpropagates_finite_recovery_directions():
    p0 = torch.tensor([[0.10, 0, 0.37]])
    p = torch.tensor([[0.104, 0, 0.26]], requires_grad=True)
    R = torch.eye(3).unsqueeze(0).clone()
    R[0, 2, 2] = 0.91
    R.requires_grad_()
    w = torch.tensor([[2.4, 0, 0]], requires_grad=True)
    launch_stability_delta(p0, p, R, w, torch.ones(1)).sum().backward()
    assert torch.isfinite(w.grad).all()
    assert w.grad[0, 0] < 0
    assert p.grad[0, 2] > 0
    assert R.grad[0, 2, 2] > 0


def test_task_profiles_share_action_observation_and_termination_contract():
    from t1.task import Task

    task = Task(toys=0, reward_profile="legacy")
    p0 = torch.tensor([[0.10, 0, 0.37], [0.10, 0, 0.37]])
    p = torch.tensor([[0.104, 0, 0.26], [0.104, 0, 0.19]])
    eye = torch.eye(3).expand(2, -1, -1)
    zero = torch.zeros(2, 3)
    q = task.home.expand(2, -1)
    state = (p0, eye, zero, zero, q, torch.zeros_like(q))
    next_state = (p, eye, zero, zero, q, torch.zeros_like(q))
    action = prev = torch.zeros(2, 12)
    phase = torch.tensor([0., 0.5])
    contact = torch.ones(2, 4, dtype=torch.bool)
    obs = task.proprio(state, prev, phase)
    targets = task.targets(phase, action)
    baseline = task.reward(state, next_state, action, prev, phase, contact, contact)
    task.reward_profile = "launch-stability"
    candidate = task.reward(state, next_state, action, prev, phase, contact, contact)
    assert torch.equal(obs, task.proprio(state, prev, phase))
    assert torch.equal(targets, task.targets(phase, action))
    assert torch.equal(baseline[1], candidate[1])
    assert torch.equal(baseline[2], candidate[2])
    assert torch.equal(candidate[3]["fall"], torch.tensor([False, True]))
    assert (candidate[0] < baseline[0]).all()
