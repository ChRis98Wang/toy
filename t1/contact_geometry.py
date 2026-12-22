"""Differentiable clearance and placement signals for real and imagined steps."""

import torch

from . import robot


def sweep(task, state, successor):
    """25 sphere probes, in robot.toy_probes order."""
    return sweep_with_endpoint(task, state, successor)[:3]


def sweep_with_endpoint(task, state, successor):
    """Return the raw successor gaps separately from the swept minima."""
    _, a, _ = robot.toy_probes(state[0], state[1], state[4], whole_body=True)
    feet, b, radii = robot.toy_probes(successor[0], successor[1], successor[4], whole_body=True)
    gap = task.toy_field.query(torch.stack(((a + b) * .5, b), -3)) - radii
    # Maintain the old two-sample, 18-probe statistic for stable-progress.
    coarse = gap[..., :18].amin((-2, -1))
    # Subdivide the swept distal links, including the rear hubs and wheel arcs.
    a, b = a[..., :20, :], b[..., :20, :]
    mid = torch.stack((torch.lerp(a, b, .25), torch.lerp(a, b, .75)), -3)
    fine = torch.minimum(gap[..., :20], task.toy_field.query(mid) - radii[:20])
    return feet, coarse, torch.cat((fine.amin(-2), gap[..., 20:].amin(-2)), -1), gap[..., 1, :]


def grouped_gaps(probes):
    """Forefeet, front shanks, other bodies. Same three features as ToyRisk."""
    return torch.stack((probes[..., :2].amin(-1), probes[..., 2:6].amin(-1),
                        probes[..., 6:].amin(-1)), -1)


def approach_cost(probes):
    """Each foot and shank has its own gradient, even on simultaneous approaches."""
    rims = probes[..., 8:18].unflatten(-1, (2, 5)).amin(-1)
    feet = torch.cat((probes[..., :2], rims), -1)
    front = torch.minimum(probes[..., 2:4], probes[..., 4:6])
    rear = torch.minimum(probes[..., 6:8], probes[..., 18:20])
    shanks = torch.cat((front, rear), -1)
    return (.24 * torch.sigmoid((.020 - feet) / .010)
            + .18 * torch.sigmoid((.020 - shanks) / .010)).sum(-1)


def placement_cost(tracking, valid, rising, settling):
    """Keep a linear corrective tail beyond the old 12 cm cutoff."""
    units = tracking / .040
    distance = units.clamp_max(3.) + .35 * (units - 3.).relu()
    return ((rising + settling) * valid * distance).sum(-1)


def precision_reward(error, plan, load, landing, support, hit, ik_valid):
    """Smooth close-range signal in addition to the long-range placement penalty."""
    locked = (plan[..., 2] > 0) & (plan[..., 6] >= 0)
    valid = locked & ik_valid & ~hit & (support >= .35)
    # Half credit at 2 cm. Keep the gradient around the 1 cm reporting threshold.
    return (valid * landing.square() * load * support / (1. + (error / .020).square())).sum(-1)


def target_window_cost(gait, phase, plan, error):
    """Guide the locked goal near touchdown, even if the WM predicts no load."""
    dt = (gait._leg_phase(phase) - (1. - gait.duty)) / gait.hz
    before = min(.080, .5 * (1. - gait.duty) / gait.hz)
    early = (-dt / before).relu()
    weight = (1. - early - (dt / .080).relu()).relu()
    # Allow the last few cm of natural forward reach. A negative extra lift
    # denotes a support leg with no preceding swing or an expired lock.
    active = (plan[..., 2] > 0) & (plan[..., 6] >= 0)
    miss = (error - .040 * early.square()).relu()
    smooth = (miss.square() + .005**2).sqrt() - .005
    return .30 * (weight * active * smooth / .040).sum(-1)
