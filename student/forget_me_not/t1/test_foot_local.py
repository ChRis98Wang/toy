"""Local ToF reads from the internal clock, detached odometry and measured depth."""
import math

import pytest
import torch

from .foot_memory import (BANK_SIZE, GRAVITY_TICKS, POINTS, SLOTS, TTL,
                          FootMemory, touchdown_centres)
from .gait import DT
from .lab_tof import reduce_depth
from .test_footprint_tof import _scene


def _clock(phase):
    p = phase.new_zeros(*phase.shape, 44)
    angle = phase * math.tau
    p[..., -2], p[..., -1] = angle.sin(), angle.cos()
    return p


@pytest.mark.parametrize("speed,hz", [(.60, 1.92), (.80, 2.56), (1., 3.20)])
def test_queries_match_nominal_trot_and_bounded_remaining_travel(speed, hz):
    from t1 import robot
    from t1.gait import PrecisionTrot

    gait = PrecisionTrot("cpu", frequency=hz, speed=speed)
    q = torch.zeros(4, len(robot.JOINT_NAMES))
    q[:, robot.ACTUATED_INDICES] = gait.reference(gait.touchdown_phases())
    leg = torch.arange(4)
    nominal = robot.feet(torch.zeros(3), torch.eye(3), q)[leg, leg, :2]
    # Cross both lift-offs, traverse swing, and sample double support.
    phase = torch.tensor([.035, .17, .42, .535, .71, .935])[:, None].expand(-1, 3)
    p = _clock(phase).requires_grad_()
    step = torch.zeros(*phase.shape, 3)
    step[..., 0] = DT * torch.tensor([-1., .75 * speed, 2.])
    centres = touchdown_centres(p, step.requires_grad_(), hz)
    assert not centres.requires_grad
    u = gait._leg_phase((phase + DT * hz) % 1.)
    remaining = torch.where(u < gait._leg_phase(phase), .40, (.40 - u).clamp_min(0.))
    actual_speed = speed * torch.tensor([.5, .75, 1.])
    expected = nominal.expand_as(centres).clone()
    expected[..., 0] += remaining * actual_speed[:, None] / hz
    torch.testing.assert_close(centres, expected, atol=2.e-6, rtol=0.)
    torch.testing.assert_close(centres[0], touchdown_centres(p[0], step[0], hz))


def test_local_read_slots_unknown_overlap_and_controls():
    mem = FootMemory()
    bank = torch.zeros(2, SLOTS, 4)
    p = _clock(torch.tensor([.035, .535]))
    step = torch.tensor([[.02, 0., 0.]]).repeat(2, 1)
    centre = touchdown_centres(p, step, 3.2)
    # Distant preview alone cannot certify the unseen ground at any foot.
    bank[:, 0] = torch.tensor([.68, .15, 1., 0.])
    old = mem.read(bank)
    assert old.any()
    mem.local_read, mem.frequency = True, 3.2
    with pytest.raises(ValueError, match="proprioception"):
        mem.read(bank)
    assert not mem.read(bank, p, step).any()
    mem.read_mode = "grid"
    torch.testing.assert_close(mem.read(bank, p, step), old, atol=0., rtol=0.)
    mem.read_mode = "all"
    # One support and one raised return per leg in the same quadrant.
    bank[:, 16:20, :2] = centre + .003
    bank[:, 16:20, 2:] = torch.tensor([.92, .65])
    bank[:, 20:24, :2] = centre + .064
    bank[:, 20:24, 2:] = torch.tensor([-.95, .42])
    bank[:, 24:28, :2] = centre - .015
    bank[:, 24:28, 2:] = torch.tensor([1., TTL])
    slots = mem.read(bank, p, step).view(2, 2, 4, 4, 4)
    torch.testing.assert_close(slots[:, 0, :, 3], bank[:, 16:20])
    torch.testing.assert_close(slots[:, 1, :, 3], bank[:, 20:24])
    assert not slots[:, :, :, :3].any()
    # On the left, a front stance and a forward-reaching rear wheel share
    # part of the same patch. Never let exclusive ownership hide a rim hazard.
    bank.zero_()
    bank[1, 0] = torch.tensor([.12, .15, -.9, .1])
    read = mem.read(bank, p, step).view(2, 2, 4, 4, 4)
    assert not read[0].any()
    assert read[1, 1, :, :, 2].lt(0).any(-1).tolist() == [True, False, True, False]
    bank[:, POINTS] = torch.tensor([.22, .15, 1., .5])
    mem.read_mode = "latest"
    torch.testing.assert_close(mem.read(bank, p, step), read.flatten(1))
    mem.read_mode = "off"
    assert not mem.read(bank, p, step).any()


def test_rear_read_keeps_nearby_history_on_a_moving_flat_floor():
    # Analytical horizontal floor at 0.38 m. Ideal 0.5 m/s odometry, 10 Hz
    # ToF and 80 ms exposure lag. No terrain labels or simulator state.
    mem = FootMemory()
    mem.local_read, mem.frequency = True, 3.2
    raw, gravity, _ = _scene(raw=True)
    depth = reduce_depth(raw[None])
    state = torch.zeros(1, BANK_SIZE)
    window = torch.zeros(1, GRAVITY_TICKS, 3)
    window[..., 0] = .5 * DT
    p = _clock(torch.tensor([.035]))
    centre = touchdown_centres(p, window[:, -1], 3.2)[0, 2]

    def nearest(x):
        return (x[x[:, 2] > 0., :2] - centre).norm(dim=-1).min()

    for tick in range(150):
        ids = [0] if tick % 5 == 0 else []
        age = torch.tensor([.08 if tick else 0.])
        state = mem.update(state, gravity[None], window, depth, age, ids)
        points = mem.points(state)
        if tick == 0:
            assert not mem.read(points, p, window[:, -1]).any()
        if tick < 145:
            continue
        nearby = mem.read(points, p, window[:, -1]).reshape(2, 4, 4, 4)[0, 2]
        mem.read_mode = "grid"
        grid = mem.read(points).reshape(-1, 4)
        mem.read_mode = "all"
        torch.testing.assert_close(nearest(nearby), nearest(points[0]))
        assert nearest(nearby) < .025 and nearest(grid) > .065


@torch.no_grad()
def test_local_sensor_snapshot_replays_across_delayed_frames_and_reset():
    from .distill_policy import JointStudent
    from .packed import packed_replay
    from .test_distill_d_replay import FootMemoryReplayTest

    fixture = FootMemoryReplayTest()
    fixture.setUp()
    batch = fixture.batch
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True)
    model.enable_candidates(3.2)
    model.eval()
    model.actor.odo_head.bias[0] = 2.
    model.foot_memory.mapper[-1].weight.normal_(0., .1)
    model.candidates.mapper.weight.normal_(0., .1)
    # Start partway through a rollout. The nine-tick chunk alone is too
    # short to walk from the camera's field of view to a front landing.
    initial = model.initial(3)
    points = model.foothold_points(initial)[:, :POINTS]
    points[..., :3] = model.foot_memory.sensor(batch["depth"][0], batch["proprio"][0, :, 3:6])
    points[..., 0] -= .56
    points[..., 3] = .56
    state = initial.clone()
    actions, choices, reads = [], [], []
    for tick, done in enumerate(batch["done"]):
        obs = {k: v[tick] for k, v in batch.items() if k != "done"}
        mean, online, aux = model.act(**obs, state=state)
        action, state, choice = model.sample_inplace(obs, state, obs["fresh"].nonzero().flatten())
        torch.testing.assert_close(action, mean, rtol=1.e-4, atol=5.e-6)
        torch.testing.assert_close(state, online, rtol=1.e-4, atol=5.e-6)
        read = model.foot_memory.cached(state).clone()
        expected = model.foot_memory.read(model.foothold_points(state), obs["proprio"], aux["step"])
        torch.testing.assert_close(read, expected)
        actions.append(action)
        choices.append(choice)
        reads.append(read)
        state[done] = 0.
    batch.update(choice=torch.stack(choices), foot_read=torch.stack(reads))
    confidence = batch["foot_read"][..., 2::4]
    assert (confidence > 0).any() and (confidence < 0).any()
    assert not batch["foot_read"][3:6, 1].any()
    replayed = packed_replay(model, initial, batch)
    torch.testing.assert_close(replayed["mean"], torch.stack(actions), rtol=1.e-4, atol=5.e-6)
