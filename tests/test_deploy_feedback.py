"""Sensor, latency and replay invariants for the deploy profile."""

import json

import torch

from t1.feedback import Feedback, delay_state, noisy_state


def state(n, x):
    base = torch.full((n, 3), float(x))
    joints = torch.full((n, 14), float(x))
    return base, torch.eye(3).repeat(n, 1, 1), base.clone(), base.clone(), joints, joints.clone()


def feedback(n, *, paired=False, intensity=1.0):
    f = Feedback(torch.arange(12).float(), n, "cpu", 51, paired)
    f.reset(torch.arange(n), torch.full((n,), intensity))
    return f


def test_delayed_command_uses_actual_substeps_and_preserves_other_lanes():
    f = feedback(5)
    f.cmd_ticks[:] = torch.tensor([0, 2, 3, 4, 5])
    first = torch.full((5, 12), -1.)
    second = torch.full((5, 12), -2.)
    sent = torch.stack([f.command(first, i) for i in range(5)])
    for lane, ticks in enumerate(f.cmd_ticks.tolist()):
        assert (sent[:ticks, lane] == f.home).all()
        assert (sent[ticks:, lane] == first[lane]).all()
    f.reset(torch.tensor([2]), torch.ones(5))
    f.cmd_ticks[2] = 3
    previous = first.clone()
    previous[2] = f.home
    for i in range(5):
        expected = torch.where(f.cmd_ticks[:, None] > i, previous, second)
        assert torch.equal(f.command(second, i), expected)


def test_feedback_delay_no_cross_episode_or_state_corruption():
    f = feedback(3, intensity=0.)
    assert not (f.cmd_ticks.any() or f.obs_ticks.any() or f.bias.any())
    f.obs_ticks[:] = torch.tensor([1, 0, 1])
    first = state(3, 1.)
    assert all(torch.equal(a, b) for a, b in zip(f.observe(first), first))
    # Mutate the caller's buffers after sensing. History retains a private sample.
    first[4].add_(5.)
    next_state = state(3, 2.)
    measured = f.observe(next_state)
    assert measured[4][:, 0].tolist() == [1., 2., 1.]
    assert (next_state[4] == 2.).all()
    f.reset(torch.tensor([0]), torch.zeros(3))
    f.obs_ticks[0] = 1
    assert f.observe(state(3, 3.))[4][:, 0].tolist() == [3., 3., 2.]
    assert torch.equal(measured[4][:, 0], torch.tensor([1., 2., 1.]))


def test_training_draws_noise_scales_and_rotation():
    n = 2048
    f = feedback(n)
    assert set(f.cmd_ticks.tolist()) == {0, 2, 3, 4, 5}
    assert set(f.obs_ticks.tolist()) == {0, 1}
    assert 0.009 < f.bias[:, :2].abs().max() <= 0.010
    assert not f.bias[:, 2].any()
    assert 0.004 < f.bias[:, 3:].abs().max() <= 0.005
    biases = f.bias.clone()
    clean = state(n, 0.)
    p, R, v, w, q, qd = f.observe(clean)
    assert torch.equal(p, clean[0])
    torch.testing.assert_close(R.transpose(-1, -2) @ R, clean[1])
    torch.testing.assert_close(torch.linalg.det(R), torch.ones(n))
    assert 0.0045 < (q - biases[:, 3:]).std() < 0.0055
    assert 0.018 < v.std() < 0.022 and 0.045 < w.std() < 0.055
    assert 0.09 < qd.std() < 0.11
    assert not torch.equal(f.observe(clean)[4], q)
    assert torch.equal(f.bias, biases)
    saved = f.report()
    json.dumps(saved, allow_nan=False)
    assert saved["readback_first_lanes"]["command_delay_ms"] == (4 * f.cmd_ticks[:4]).tolist()
    assert saved["readback_first_lanes"]["imu_bias_rad"] == biases[:4, :3].tolist()


def test_paired_noise_and_delays_follow_episode_age_across_resets():
    group, replay = feedback(3, paired=True), feedback(1, paired=True)
    saved = group.report()
    for name, values in replay.report()["readback_first_lanes"].items():
        assert saved["readback_first_lanes"][name] == values * 3
    frames = []
    for step in range(6):
        if step == 3:
            group.reset(torch.tensor([0]), torch.ones(3))
            assert saved == group.report()
        frames.append(replay.observe(state(1, 0.)))
        observed = group.observe(state(3, 0.))
        for x, reference, reset in zip(observed, frames[-1], frames[step % 3]):
            torch.testing.assert_close(x[1:], reference.expand_as(x[1:]))
            torch.testing.assert_close(x[:1], reset)


def test_imagined_sensor_gradients_use_selected_frame():
    now, old = (tuple(x.requires_grad_() for x in state(2, k)) for k in (1., 0.))
    frame = delay_state(now, old, torch.tensor([False, True]))
    measured = noisy_state(frame, torch.zeros(2, 17), torch.ones(2))
    sum(x.sum() for x in measured).backward()
    for current, previous in zip(now, old):
        assert current.grad[0].abs().sum() > 0 and not current.grad[1].any()
        assert previous.grad[1].abs().sum() > 0 and not previous.grad[0].any()
