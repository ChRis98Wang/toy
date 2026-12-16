"""CPU FP32 replay of a full guided update on synthetic transitions.

Uses the installed T1 code and model's home pose, without a physics rollout.
These checks exercise numerical equivalence and BPTT, not locomotion quality.
"""

import json
import math
import unittest
from unittest.mock import patch

import torch

from qyro_t1.guidance import Guidance
from t1 import plan as planning, robot
from t1.learner import Learner
from t1.task import Task
from t1.train import stack
from tools.strict_timed import GuidedLearner


def _state(task, tick, phase):
    p = torch.tensor([[1.004, 0., .4], [.18, 0., .4], [.92, 0., .4]])
    p[:, 0] += tick * .004
    R = torch.eye(3).expand(len(p), -1, -1)
    v = torch.tensor([.2, 0., 0.]).expand_as(p)
    q = task.home.repeat(len(p), 1)
    q[:, robot.ACTUATED_INDICES] = task.gait.reference(phase)
    return p, R, v, torch.zeros_like(v), q, torch.zeros_like(q)


@torch.no_grad()
def _replay(task):
    """One fixed paired input across variants, including mid-swing states."""
    phase = torch.tensor([0., .5, .5])
    n = len(phase)
    state, prev, contact = _state(task, 0, phase), torch.zeros(n, 12), torch.ones(n, 4)
    generator = torch.Generator().manual_seed(73)
    if task.variant == "B":
        plan = planning.prepare(task, state, phase, planning.initial(task, n, layout_id=101))
    else:
        guidance = Guidance(task, n)
    rows = []
    for tick in range(18):
        phase1 = task.advance(phase)
        state1 = _state(task, tick + 1, phase1)
        contact1 = task.gait.clock(phase1)[0].float()
        action = torch.randn(n, 12, generator=generator) * .01
        snapshots, options = {}, {}
        if task.variant == "B":
            teacher, valid = planning.teacher(task, state, phase, plan)
            # Inject an invalid leg. Its arbitrary label must not affect the loss.
            valid[0, 1] = False
            teacher[0, 3:6] = 100.
            after, events = planning.settle(plan, contact1)
            next_plan = planning.prepare(task, state1, phase1, after)
            snapshots.update({"plan_" + k: v for k, v in plan.items()})
            snapshots.update({"next_plan_" + k: v for k, v in next_plan.items()})
            options.update(locked=(plan["goal_w"][..., :2], plan["valid"]),
                           score_mask=events["touchdown"])
            plan = next_plan
        else:
            teacher = guidance.act(state, phase)
            valid = ~guidance.blocked.any(-1)
        reward, done, bad, _ = task.reward(
            state, state1, action, prev, phase, contact, contact1, **options,
        )
        rows.append(dict(s=state, next_s=state1, action=action, prev_action=prev,
                         reward=reward, done=done, contact=contact, next_contact=contact1,
                         phase=phase, forces=torch.zeros(n, 13, 3), bad=bad,
                         teacher=teacher, teacher_valid=valid, **snapshots))
        state, phase, contact, prev = state1, phase1, contact1, action
    return stack(rows)


def _update(variant, toys):
    torch.manual_seed(20)
    task = Task("cpu", seed=101, toys=toys, variant=variant)
    learner = GuidedLearner(task, "cpu")
    # Keep network sizes and both time horizons, shrink only sample counts.
    learner.policy_batch, learner.wm_batch, learner.teacher_weight = 8, 12, 16.
    batch = _replay(task)
    teacher_predictions, imagined = [], []
    reward_fn = task.reward
    first_action = late_grad = None

    def capture_teacher_batch(module, inputs, output):
        if inputs[0].ndim == 3:
            teacher_predictions.append(output.detach())

    def capture_reward(*args, **kwargs):
        nonlocal first_action, late_grad
        result = reward_fn(*args, **kwargs)
        if variant == "B" and not imagined:
            first_action = args[2]
        if variant == "B" and len(imagined) == 31:
            # The teacher can generate a nonzero policy gradient by itself.
            # Differentiate the final reward w.r.t. the first action directly,
            # excluding paths already cut by a bad touchdown or termination.
            live = ~torch.stack([done | bad for _, done, bad in imagined]).any(0)
            grad, = torch.autograd.grad((result[0] * live).sum(), first_action, retain_graph=True)
            late_grad = grad.norm().item()
        imagined.append(tuple(t.detach() for t in result[:3]))
        return result

    hook = learner.policy.register_forward_hook(capture_teacher_batch)
    try:
        with patch.object(task, "reward", capture_reward):
            stats = learner.update(batch)
    finally:
        hook.remove()
    assert stats["bptt_steps"] == 32 and stats["wm_window"] == 8
    if variant == "B":
        assert late_grad is not None and late_grad > 0
        stats["late_grad"] = late_grad
    assert all(math.isfinite(value) for value in stats.values())
    assert stats["policy_grad"] > 0 and len(teacher_predictions) == 1
    assert len(imagined) == 32
    error = (teacher_predictions[0] - batch["teacher"]).square()
    if variant == "B":
        error = error.unflatten(-1, (4, 3))
    expected = error[batch["teacher_valid"]].mean()
    torch.testing.assert_close(expected, torch.tensor(stats["teacher_mse"]))
    gradients = torch.cat([p.grad.flatten() for p in learner.policy.parameters()])
    params = torch.cat([p.detach().flatten() for p in learner.policy.parameters()])
    r, done, bad = map(torch.stack, zip(*imagined))
    return stats, dict(reward=batch["reward"], done=batch["done"], bad=batch["bad"],
                       imagined_reward=r, imagined_done=done, imagined_bad=bad,
                       actor_grad=gradients, actor_params=params)


class TestPairedUpdate(unittest.TestCase):
    def setUp(self):
        threads, rng = torch.get_num_threads(), torch.get_rng_state()
        self.addCleanup(torch.set_num_threads, threads)
        self.addCleanup(torch.set_rng_state, rng)
        torch.set_num_threads(1)

    def test_paired_updates(self):
        for toys in (16, 96):
            with self.subTest(toys=toys):
                a, ref = _update("A", toys)
                a1, got = _update("A1", toys)
                b, _ = _update("B", toys)
                record = dict(toys=toys, layout=101, synthetic=True,
                              b_last_reward_to_first_action_l2=b["late_grad"],
                              grad_norm=[s["policy_grad"] for s in (a, a1, b)])
                for key in ("reward", "done", "bad", "imagined_reward", "imagined_done", "imagined_bad"):
                    torch.testing.assert_close(ref[key], got[key], atol=0, rtol=0)
                for key in ("actor_grad", "actor_params"):
                    x, y = ref[key], got[key]
                    record[key + "_max_abs"] = (x - y).abs().max().item()
                    record[key + "_rel_l2"] = ((x - y).norm() / x.norm().clamp_min(1e-12)).item()
                    torch.testing.assert_close(x, y, atol=3e-6, rtol=1e-5)
                print(json.dumps(record, allow_nan=False))

    def test_mid_swing_target_and_no_future_leak(self):
        task = Task("cpu", seed=101, toys=96, variant="B")
        learner = Learner(task, "cpu")
        learner.policy_batch = 3
        batch = _replay(task)
        phase, state = batch["phase"][7], tuple(x[7] for x in batch["s"])
        plan = planning.index(learner._plan(batch), 7)
        moved = planning.snapshot(plan)
        self.assertTrue(plan["valid"][0, 0])
        moved["goal_w"][0, 0, 1] += .03
        obs = task.proprio(state, batch["prev_action"][7], phase)
        scan_delta = learner._scan(state, obs, moved) - learner._scan(state, obs, plan)
        expected = torch.zeros_like(scan_delta)
        expected[0, -7] = .03  # First leg's yaw-frame Y at yaw = 0.
        torch.testing.assert_close(scan_delta, expected)
        # With fixed draws the imagined objective must be independent of ALL
        # real successor labels, including the next plan used by the real critic.
        with torch.no_grad():
            torch.manual_seed(5)
            before = learner._imagine(batch)[0]
            pruned = {k: v for k, v in batch.items() if not k.startswith("next_")}
            torch.manual_seed(5)
            after = learner._imagine(pruned)[0]
        torch.testing.assert_close(after, before, rtol=0., atol=0.)
