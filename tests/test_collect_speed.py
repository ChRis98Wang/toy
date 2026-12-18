"""Collection optimizations retain tick timing, wheel isolation and DR semantics."""

import torch

from t1.dynamics import _pulse_wrench
from t1.feedback import CMD_TICKS, Feedback


def test_batched_delays_match_tick_by_tick_after_partial_reset():
    n = len(CMD_TICKS)
    fb = Feedback(torch.arange(12).float(), n, "cpu", 42, paired=False)
    for step in range(2):
        if step:
            fb.reset(torch.tensor([1, 4]), torch.ones(n))
        fb.cmd_ticks[:] = torch.tensor(CMD_TICKS)
        old = fb.previous_target.clone()
        target = torch.arange(n * 12).view(n, 12).float() + 20 * (1 + step)
        sequence = fb.command_sequence(target)
        assert torch.equal(fb.previous_target, old)
        for tick in range(5):
            expected = torch.where(fb.cmd_ticks[:, None] > tick, old, target)
            sent = fb.command(target, tick, sequence=sequence)
            assert torch.equal(sent, expected)
            assert torch.equal(fb.previous_target, old if tick < 4 else target)


def test_substep_wrench_half_tick_and_rotated_axes():
    # 180 degrees around world Z flips X and Y in both force and torque.
    q = torch.tensor([[0., 0., 0., 1.]]).expand(5, -1)
    pulse = torch.arange(1., 7.).expand(5, -1)
    start = torch.ones(5, dtype=torch.long)
    ticks = torch.tensor([0, 1, 12, 13, 14])
    actual = _pulse_wrench(q, pulse, ticks, start, 12.5)
    rotated = torch.tensor([-1., -2., 3., -4., -5., 6.])
    expected = torch.tensor([0., 1., 1., .5, 0.])[:, None] * rotated
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_apply_actions_keeps_wheels_passive_and_sends_expected_delays():
    from types import SimpleNamespace

    from qyro_t1.control import LegAction
    from t1 import robot

    n = len(CMD_TICKS)
    fb = Feedback(torch.arange(12).float(), n, "cpu", 42, paired=False)
    fb.cmd_ticks[:] = torch.tensor(CMD_TICKS)
    target = torch.arange(n * 12).reshape(n, 12).float() + 20
    joints = torch.full((n, 14), -1.)
    entity = SimpleNamespace(data=SimpleNamespace(joint_pos_target=joints))
    actor = SimpleNamespace(
        substep=0, accum=0., dynamics=None, feedback=fb, target=target,
        _commands=fb.command_sequence(target), actuated=torch.tensor(robot.ACTUATED_INDICES),
        _entity=entity, sample_forces=lambda: 0.,
    )
    for tick in range(5):
        LegAction.apply_actions(actor)
        expected = torch.where(fb.cmd_ticks[:, None] > tick, fb.home, target)
        torch.testing.assert_close(joints[:, robot.ACTUATED_INDICES], expected, rtol=0, atol=0)
        assert (joints[:, robot.WHEEL_INDICES] == -1.).all()
