"""The deployed policy needs proprioception, heights and FPM, never a planner."""

from io import BytesIO
from types import SimpleNamespace

import pytest
import torch

from qyro_t1.runner import TgiRunner
from t1 import leg_ik, robot, world_reference
from t1.learner import Learner
from t1.task import Task


def state(task):
    p = torch.tensor([[0., 0., .38]])
    q = task.home[None]
    return p, torch.eye(3)[None], p * 0, p * 0, q, q * 0


def test_act_and_joint_targets_work_with_all_guidance_disabled(monkeypatch):
    task = Task(toys=16, seed=101)

    def forbidden(*args, **kwargs):
        raise AssertionError("Deployed actions cannot depend on a privileged target or IK")

    for obj, names in (
        (task, ("aim", "safe_target", "reference_action")),
        (task.gait, ("reference", "joint_targets")),
        (world_reference, ("prepare", "compose", "reachable", "extra_lift")),
        (leg_ik, ("solve",)),
    ):
        for name in names:
            monkeypatch.setattr(obj, name, forbidden)
    agent = Learner(task, "cpu", hidden=16)
    S = state(task)
    S[1][0, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
    toy = task.toys[3]
    S[0][0, :2] += torch.tensor([toy.x, toy.y]) - task.feet(S)[0, 0, :2]
    phase, left = torch.tensor([.18]), torch.tensor([4.25])
    prev = torch.linspace(-.15, .15, 12)[None]
    obs = task.proprio(S, prev, phase, left)
    # Force a non-zero displacement in the local heading frame.
    local = torch.tensor([[[.02, -.01], [.03, .01], [-.02, .03], [0., .04]]])
    with torch.no_grad():
        agent.fpm.net[-1].bias.copy_(local.flatten())
    heading = S[1][:, :2, :2]
    heights = task.scan(S, local @ heading.transpose(-1, -2))
    xy = (task.feet(S)[..., :2] - S[0][:, None, :2]) @ heading + local
    assert heights.amax() > heights.amin()
    expected = torch.cat((heights, xy.flatten(-2)), -1)
    torch.testing.assert_close(agent._scan(S, obs), expected)
    action = agent.act(S, prev, phase, remaining=left)
    torch.testing.assert_close(action, task.clip_action(agent.policy(obs, expected)))
    for offset in (0., .5):
        q = task.targets(phase + offset, action)
        torch.testing.assert_close(q, task.action_home + task.scale * action)
        torch.testing.assert_close(task.targets(phase + offset, action * 0), torch.tensor([robot.HOME]))


@pytest.mark.parametrize("leg,beat", [(2, 0.), (0, .25), (3, .50), (1, .75)])
def test_held_plan_is_visible_to_critic_only(leg, beat):
    task = Task(toys=0)
    agent = Learner(task, "cpu", hidden=16)
    S = state(task)
    phase, prev = torch.tensor([beat + .18]), torch.zeros(1, 12)
    obs = task.proprio(S, prev, phase)
    plan = task.aim(*S[:2], torch.tensor([beat + .01]))
    shifted = plan.clone()
    shifted[:, leg, 0] += .02
    torch.testing.assert_close(agent._scan(S, obs, plan, phase=phase),
                               agent._scan(S, obs, shifted, phase=phase), atol=0., rtol=0.)
    torch.testing.assert_close(agent.act(S, prev, phase, plan),
                               agent.act(S, prev, phase, shifted), atol=0., rtol=0.)
    contact = torch.ones(1, 4)
    a = agent._critic_features(S, prev, phase, contact, held=plan)
    b = agent._critic_features(S, prev, phase, contact, held=shifted)
    change = torch.zeros_like(a)
    change[:, -11 + 2 * leg] = .02  # Active leg x in the privileged XY deltas
    torch.testing.assert_close(b - a, change)


def test_exploration_clips_before_the_action_enters_history(monkeypatch):
    task = Task(toys=0)
    agent = Learner(task, "cpu", hidden=16)
    S, phase = state(task), torch.tensor([.18])
    for field in (task.action_home, task.scale, task.action_low, task.action_high):
        assert field.shape == (12,)
    lo, hi = robot.action_limits(task.home)
    prev = torch.zeros(1, 12)
    for sign in (-1., 1.):
        monkeypatch.setattr(torch, "randn_like", lambda x: torch.full_like(x, sign))
        action = agent.act(S, prev, phase, noise_std=10.)
        q = (task.action_home + sign * task.scale).clamp(lo.flatten(), hi.flatten())
        assert action.abs().max() <= 1.
        torch.testing.assert_close(task.targets(phase, action), q[None])
        torch.testing.assert_close(action, ((q - task.action_home) / task.scale)[None])
        torch.testing.assert_close(task.proprio(S, action, phase)[:, 37:49], action)
        prev = action


def test_direct_checkpoint_roundtrip():
    task = Task(toys=0)
    agent = Learner(task, "cpu", hidden=16)
    S, phase, prev = state(task), torch.tensor([.18]), torch.zeros(1, 12)
    archive = BytesIO()
    torch.save(agent.state_dict(), archive)
    archive.seek(0)
    saved = torch.load(archive, map_location="cpu", weights_only=True)
    assert saved["action_contract"] == "direct_joint_v1"
    clone = Learner(task, "cpu", hidden=16)
    clone.load_state_dict(saved)
    torch.testing.assert_close(agent.act(S, prev, phase), clone.act(S, prev, phase))


def test_runner_inference_needs_only_the_supplied_actor_tensor():
    task = Task(toys=0)
    agent = Learner(task, "cpu", hidden=16)
    # No simulator state, plan, clock or action history on the mock runner.
    runner = SimpleNamespace(agent=agent)
    infer = TgiRunner.get_inference_policy(runner, device="cpu")
    packed = torch.linspace(-1., 1., 2 * 388).view(2, 388)
    expected = task.clip_action(agent.policy(packed[:, :56], packed[:, 56:]))
    privileged = torch.full((2, 453), float("nan"))
    for obs in (packed, {"actor": packed, "critic": privileged},
                {"policy": packed, "critic": privileged}):
        actual = infer(obs)
        assert not actual.requires_grad
        torch.testing.assert_close(actual, expected)
    for invalid in (torch.zeros(2, 396), privileged):
        with pytest.raises(ValueError, match="388"):
            infer(invalid)
