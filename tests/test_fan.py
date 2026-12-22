"""Geometric and replay invariants of the world-locked fan command."""

import argparse
import math

import torch

from t1.waypoints import FanSampler, GOAL_X, HALF_LANE, add_option, advance


def state(n, x=0., y=0., yaw=0.):
    z = torch.zeros(n)
    p = torch.stack((z + x, z + y, z + .38), -1)
    a = torch.deg2rad(z + yaw)
    c, s = a.cos(), a.sin()
    R = torch.stack((c, -s, z, s, c, z, z, z, z + 1), -1).reshape(n, 3, 3)
    return p, R, torch.zeros(n, 3), torch.zeros(n, 3), torch.zeros(n, 14), torch.zeros(n, 14)


def test_straight_default_and_fan_option():
    parser = argparse.ArgumentParser()
    add_option(parser)
    assert parser.parse_args([]).waypoint_mode == "straight"
    assert parser.parse_args(["--waypoint-mode", "fan"]).waypoint_mode == "fan"
    assert advance(None, state(2)) is None


def test_fan_forward_distribution_and_feasible_sectors():
    n = 30000
    fan = FanSampler(101, False, "cpu", finish_lead_m=0., fan_fov_deg=60)
    route = fan.initial(state(n))
    angle = route[:, 2].rad2deg()
    assert angle.abs().max() <= 30.001
    assert (angle.histc(3, -30, 30) / n - 1 / 3).abs().max() < .012
    distance = route[:, :2].norm(dim=-1)
    assert .55 - 1e-6 <= distance.min() < .56 and .89 < distance.max() <= .90 + 1e-6
    assert .40 < route[:, 1].abs().max() <= HALF_LANE
    # Near the left wall, only a partial center and the entire right sector
    # remain feasible. The count split must not follow their angular widths.
    edge = fan.initial(state(n, y=HALF_LANE - .05))
    angle = edge[:, 2].rad2deg()
    assert angle.max() < 6. and angle.min() > -30.001
    assert .485 < (angle < -10.).float().mean() < .515
    assert edge[:, 1].abs().max() < HALF_LANE
    assert (edge[:, 1] > HALF_LANE - .0001).float().mean() < .01


def test_fan_relative_heading_recovery_and_finish_ray():
    fan = FanSampler(203, False, "cpu", finish_lead_m=0., fan_fov_deg=60)
    # The body is turning inward so its full relative fan is feasible.
    turn = fan.initial(state(4096, y=-.18, yaw=18.))
    relative = turn[:, 2].rad2deg() - 18.
    assert relative.min() >= -30.001 and relative.max() <= 30.001
    assert relative.min() < -29. and relative.max() > 29.
    # Facing away from the finish or sideways out of the field.
    y = torch.tensor([.94, -.94, .25, -.25])
    recovered = fan.initial(state(4, y=y, yaw=torch.tensor([90., -90., 179., -179.])))
    assert (recovered[:, 0] > 0.).all()
    assert (recovered[:, 1].abs() < y.abs()).all()
    assert (recovered[:, 1].abs() <= HALF_LANE).all()
    assert recovered[:, 2].rad2deg().abs().max() <= 50.001
    # Successive turns cannot accumulate into sideways or reverse motion.
    turning = fan.initial(state(2048, yaw=65.))
    assert (turning[:, 2].rad2deg() >= 34.999).all()
    assert (turning[:, 2].rad2deg() <= 50.001).all()
    # Starting outside the goal corridor near the finish requires an inward
    # heading, even though the remaining x distance is shorter than 55 cm.
    last = fan.initial(state(4096, x=3., y=.88, yaw=-20.))
    assert (last[:, 0] == GOAL_X).all()
    assert last[:, 1].abs().max() <= HALF_LANE
    torch.testing.assert_close(last[:, 1], .88 + (GOAL_X - 3.) * last[:, 2].tan())
    assert torch.equal(advance(last, state(4096, x=3.14)), last)
    # Beyond the desired inset, a final 1 cm in X cannot recover 10 cm laterally.
    close = fan.initial(state(2, x=3.11, y=.95, yaw=0.))
    torch.testing.assert_close(close[:, 2].rad2deg(), torch.full((2,), -50.))
    torch.testing.assert_close(close[:, 1], .95 + .01 * close[:, 2].tan())


def test_fan_switch_radius_passing_and_batch_replay():
    start = state(4)
    fan = FanSampler(91, False, "cpu")
    route = fan.initial(start)
    saved = route.clone()
    gx, gy = route[:, 0], route[:, 1]
    # Hold outside the radius. Switch near the goal or past it despite y error.
    x = gx + torch.tensor([-.15, -.13, .01, -.10])
    y = gy + torch.tensor([0., 0., .20, .11])
    moved = state(4, x=x, y=y, yaw=8.)
    moved[0].requires_grad_()
    updated = advance(route, moved)
    assert not updated.requires_grad
    assert torch.equal(route, saved)
    assert torch.equal(updated[[0, 3]], saved[[0, 3]])
    assert (updated[[1, 2], 0] > gx[[1, 2]]).all()
    assert torch.equal(updated[[1, 2], 3:5], moved[0][[1, 2], :2])
    # New resets consume RNG draws but cannot change a previous rollout's route.
    fan.initial(start)
    idx = torch.tensor([2, 2, 0, 1])
    replay = advance(route[idx], tuple(x[idx] for x in moved))
    assert torch.equal(replay, updated[idx])


def test_fan_reproducible_initial_keys_and_paired_resets():
    fan = FanSampler(741, True, "cpu")
    paired = fan.initial(state(6))
    assert torch.equal(fan.initial(state(1)).expand_as(paired), paired)
    first = FanSampler(741, False, "cpu").initial(state(6))
    assert torch.equal(FanSampler(741, False, "cpu").initial(state(6)), first)
    assert first[:, 5].unique().numel() == 6
    assert torch.equal(first[:, 5], first[:, 5].long().float())


def test_v25_sectors_lane_and_virtual_guide():
    n = 30000
    fan = FanSampler(101, False, "cpu")
    first = fan.initial(state(n))
    angle = first[:, 2].rad2deg()
    assert -56.001 <= angle.min() < -55 and 55 < angle.max() <= 56.001
    assert (angle.histc(3, -56, 56) / n - 1 / 3).abs().max() < .012
    assert first[:, 1].abs().max() <= HALF_LANE
    # Even near the end, an intermediate must not be created beyond the gate.
    g = torch.Generator().manual_seed(518)
    pos = state(n, x=torch.rand(n, generator=g) * GOAL_X,
                y=torch.rand(n, generator=g) * 1.92 - .96,
                yaw=torch.rand(n, generator=g) * 360. - 180.)
    route = fan.initial(pos)
    assert torch.isfinite(route).all() and (route[:, 0] > pos[0][:, 0]).all()
    assert route[:, 1].abs().max() <= HALF_LANE
    final = route[:, 0] >= GOAL_X
    torch.testing.assert_close(route[final, 0], torch.full_like(route[final, 0], 3.27))
    assert torch.equal(advance(route, state(n, x=3.15))[final], route[final])


def test_finish_lead_ab_preserves_rng_and_crossing_on_unclipped_ray():
    def compare(x):
        return [FanSampler(707, False, "cpu", fan_fov_deg=60, finish_lead_m=lead)
                .initial(state(512, x=x)) for lead in (0., .15)]
    old, new = compare(.1)
    assert torch.equal(old, new)
    old, new = compare(3.)
    assert torch.equal(old[:, 2:], new[:, 2:])
    assert (new[:, 0] == 3.27).all()
    torch.testing.assert_close(new[:, 1], old[:, 1] + .15 * old[:, 2].tan())
