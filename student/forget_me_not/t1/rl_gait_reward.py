"""Training-only Trot guidance. No reference pose, teacher or policy-side inputs."""
import torch


@torch.no_grad()
def snapshot(phase, ground_z, feet, position, rotation, angle_delta, closing):
    """Own the pre-reset transition. One copy per tick, score a rollout at once."""
    return torch.cat((phase[..., None], ground_z, feet.flatten(-2), position,
                      rotation.flatten(-2), angle_delta, closing[..., None]), -1)


@torch.no_grad()
def apply_guidance(task, batch, weight):
    """Charge PPO lanes only. Report phase agreement on deterministic lanes only.

    All components are bounded costs. The most an idle policy could earn from
    gait alone is zero, and the maximum extra cost at gamma=.99 is 1.7 discounted
    units, below the existing exit/fall charges of 3/4. The unchanged traversal
    reward pays .05 per tick for 0.5 m/s of aligned motion, before the time cost.
    """
    from t1.gait_cost import local_feet

    if not .05 <= weight <= 1.:
        raise ValueError("Expected gait weight between .05 and 1.")
    sample = batch.pop("gait_sample")
    phase, force, feet, p, R, delta, closing = sample.split((1, 4, 12, 3, 9, 12, 1), -1)
    feet, R = feet.unflatten(-1, (4, 3)), R.unflatten(-1, (3, 3))
    expected, _ = task.gait.contact_clock(phase.squeeze(-1))
    # Force is solved *floor-only* bottom-sector Fz, averaged across five ticks.
    # A sole on a toy (even with concurrent floor support) earns neither correct
    # stance nor correct swing. Other leg strikes keep their real impact costs.
    clean = batch["sole_toy_peak_n"] <= .5
    loaded = force > 2.
    agreement = torch.where(loaded, expected, 1. - expected) * clean
    match = agreement.mean(-1)
    # FL/RR and FR/RL. Both partners must unload or carry their own share.
    pair = torch.minimum(agreement[..., :2], agreement[..., 2:].flip(-1)).mean(-1)
    z = feet[..., 2].clamp_min(0.)
    # A soft lower bound at mid-swing. No target XY, upper bound on clearance,
    # or foot speed penalty that would suppress rolling of the passive wheels.
    lift = (1. - expected).square()
    drag = (lift * (1. - clean * (z / .03).clamp_max(1.))).mean(-1)
    span = task.envelope.cost(local_feet(feet[..., :2], p, R)).clamp(0., 1.)
    tilt = ((.98 - R[..., 2, 2]) / .18).clamp(0., 1.)
    height = (((p[..., 2] - .38).abs() - .055) / .08).clamp(0., 1.)
    # Penalize only large physical joint steps. Exclude both passive axes.
    rapid = ((delta.abs() - .12) / .16).clamp(0., 1.).mean(-1)
    # A shallow deadlock penalty up to 0.3 m/s toward the same waypoint.
    # The slope continues through zero so rocking does not help at low speed.
    slow = (1. - closing.squeeze(-1) / .006).clamp(0., 2.)
    clock = .006 * (1. - match) + .003 * (1. - pair) + .003 * drag
    regularizer = .001 * (span + torch.maximum(tilt, height) + rapid + slow)
    cost = weight * clock + regularizer

    valid = batch["valid"] & ~batch["takeover"]
    greedy, ppo = valid & ~batch["ppo_lane"], valid & batch["ppo_lane"]
    charged = torch.where(ppo, cost, 0.)
    batch["reward"].sub_(charged)
    n = greedy.sum()
    # Report the unambiguous halves of the soft clock separately. Consistency
    # above uses every valid leg, including phase exchanges and terminal ticks.
    stance = greedy[..., None] & (expected >= .75)
    swing = greedy[..., None] & (expected <= .25)
    swings = swing.sum().clamp_min(1)
    return dict(
        gait_leg_ticks=4 * n, gait_stance_ticks=stance.sum(), gait_swing_ticks=swing.sum(),
        gait_consistency=torch.where(greedy, match, 0.).sum() / n.clamp_min(1),
        gait_stance_support=(stance & loaded & clean).sum() / stance.sum().clamp_min(1),
        gait_swing_unloaded=(swing & ~loaded & clean).sum() / swings,
        gait_swing_clearance_m=torch.where(swing, z, 0.).sum() / swings,
        gait_cost=torch.where(greedy, cost, 0.).sum() / n.clamp_min(1),
        gait_ppo_cost=charged.sum() / ppo.sum().clamp_min(1))
