"""Training-only open-loop, same-leg landing interventions for T1 physics forks.

Nothing here runs in the student or receives toy locations. Target XY is a
diagnostic for the intervention, never a substitute for a measured landing.
"""

import torch

from .sole_field import CONTACT_N


ARMS = ("nominal", "repeat", "forward", "backward", "left", "right")
OFFSET_M = .045  # > 1 raster cell, including for the two wheels
SUBSTEPS = 5


def capture_wrench(legs):
    """Read the applied wrench only after the live actuator callback."""
    lane, tape = legs._fork_capture
    tape.append(legs.sim.data.xfrc_applied.index_select(0, lane))


@torch.no_grad()
def early_swing(legs, prior_surface):
    """[N,4] rising half of the upcoming precision swing, already unloaded."""
    phase = legs.task.advance(legs.phase)
    gait = legs.task.gait
    stance, _, _ = gait.clock(phase)
    _, swing, _ = gait.swing(phase)
    return (~stance & (swing <= .5) & (prior_surface >= 0.)
            & (prior_surface <= CONTACT_N))


@torch.no_grad()
def touchdown_tick(legs, steps=10):
    """[N,4] first commanded stance index, 0-based. No stance returns steps."""
    # Use exactly the task's advancement (including wrap and floating-point
    # rounding). Only call on a fork, not on every training control tick.
    phase = legs.phase
    phases = []
    for _ in range(steps):
        phase = legs.task.advance(phase)
        phases.append(phase)
    stance, _, _ = legs.task.gait.clock(torch.stack(phases))
    tick = torch.arange(steps, device=phase.device)[:, None, None]
    return torch.where(stance, tick, steps).amin(0)


@torch.no_grad()
def create(targets, base, rotation, leg, lo, hi, cmd_ticks, previous, *, touchdown):
    """Build [T,5,G,6,12] delayed commands, [G,6] eligibility, intended world XY.

    targets[T,G,12] is the recorded bounded nominal command before latency.
    base and rotation are true pre-step poses for that tape. leg, cmd_ticks,
    touchdown are [G]. The two controls repeat the exact nominal sequence.
    Invalid interventions replay nominal and must be excluded by the caller.
    """
    from t1 import leg_ik, robot

    steps, groups, _ = targets.shape
    if (targets.shape[-1] != 12 or base.shape != (steps, groups, 3)
            or rotation.shape != (steps, groups, 3, 3) or previous.shape != (groups, 12)
            or leg.shape != (groups,) or cmd_ticks.shape != leg.shape or touchdown.shape != leg.shape):
        raise ValueError("Malformed T1 fork command tape")
    device = targets.device
    lo, hi = lo.reshape(12), hi.reshape(12)
    valid = ((leg >= 0) & (leg < 4) & (cmd_ticks >= 0) & (cmd_ticks <= SUBSTEPS)
             & (touchdown >= 2) & (touchdown < steps))
    valid &= (torch.isfinite(targets) & (targets >= lo) & (targets <= hi)).all((0, 2))
    valid &= (torch.isfinite(previous) & (previous >= lo) & (previous <= hi)).all(-1)
    targets = targets.nan_to_num().clamp(lo, hi)
    previous = previous.nan_to_num().clamp(lo, hi)

    group = torch.arange(groups, device=device)
    foot = leg.long().clamp(0, 3)
    td = touchdown.long().clamp(0, steps - 1)
    time = torch.arange(steps, device=device)[:, None]
    q = targets.new_zeros(steps, groups, 14)
    q[..., robot.ACTUATED_INDICES] = targets
    xyz = robot.feet(base, rotation, q)
    # Fix XY directions in the heading frame at the branch point. Preserve
    # nominal vertical motion even with pitch, roll, translation or yaw.
    forward = rotation[0, :, :2, 0]
    length = forward.norm(dim=-1, keepdim=True)
    valid &= length[:, 0] > 1e-6
    forward = forward / length.clamp_min(1e-6)
    left = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    shift = OFFSET_M * torch.stack((forward, -forward, left, -left), 1)
    origin = xyz[td, group, foot, :2].unsqueeze(1)
    intended = torch.cat((origin.expand(-1, 2, -1), origin + shift), 1)
    valid &= torch.isfinite(intended).all((1, 2))

    # Start at zero just before tick 0. Reach the full shift one command
    # ahead of stance so a 5-substep command delay still leaves time to land.
    u = ((time + 1) / td.clamp_min(1)).clamp_max(1.)
    blend = u.square() * (3. - 2. * u)
    offset = torch.nn.functional.pad(shift, (0, 1))
    # IK is separable. Evaluate all legs together and keep the chosen leg.
    desired = xyz[:, :, None] + (blend[..., None, None] * offset)[:, :, :, None]
    solved, reachable, _ = leg_ik.solve(base[:, :, None], rotation[:, :, None], desired)
    selected = (torch.arange(4, device=device) == foot[:, None])[None, :, None, :]
    nominal = targets[:, :, None, :]
    moved = torch.where(selected[..., None], solved, nominal.unflatten(-1, (4, 3))).flatten(-2)
    in_range = ((moved >= lo) & (moved <= hi)).all(-1)
    ok = (reachable | ~selected).all(-1) & in_range
    # After stance hold the terminal joint residual on the nominal tape.
    # Later support IK does not determine feasibility of the swing.
    before = (time <= td)[..., None]
    feasible = valid[:, None] & (ok | ~before).all(0)
    delta = (moved - nominal)[td, group]
    moved = torch.where(before[..., None], moved, (nominal + delta).clamp(lo, hi))
    moved = torch.where(feasible[None, :, :, None], moved, nominal)
    sequence = torch.cat((nominal.expand(-1, -1, 2, -1), moved), 2)
    feasible = torch.cat((valid[:, None].expand(-1, 2), feasible), 1)

    # Same delay line as Feedback.command_sequence. All arms share history
    # at tick 0, then each arm uses its own preceding command.
    history = torch.cat((previous[None, :, None].expand(1, -1, len(ARMS), -1), sequence[:-1]))
    delayed = torch.arange(SUBSTEPS, device=device)[:, None] < cmd_ticks
    ctrl = torch.where(delayed[None, :, :, None, None], history[:, None], sequence[:, None])
    return ctrl, feasible, intended.nan_to_num()
