"""Training-only open-loop, same-leg landing interventions for T1 physics forks.

Nothing here runs in the student or receives toy locations. Target XY is a
diagnostic for the intervention, never a substitute for a measured landing.
"""

import torch

from .landing_geometry import EXTRA_LIFT_M, OFFSET_M, candidate_xy
from .sole_field import CONTACT_N


ARMS = ("nominal", "repeat", "forward", "backward", "left", "right")
SUBSTEPS = 5


def capture_wrench(legs):
    """Read the solver inputs only after the live actuator callback."""
    lane, tape, *control = legs._fork_capture
    tape.append(legs.sim.data.xfrc_applied.index_select(0, lane))
    if control:
        control[0].append(legs.sim.data.ctrl.index_select(0, lane))


@torch.no_grad()
def early_swing(legs, prior_surface):
    """[N,4] rising half of the upcoming precision swing, already unloaded."""
    phase = legs.task.advance(legs.phase)
    gait = legs.task.gait
    if getattr(gait, "name", None) == "trot":
        from .rl_clock import FORK_TICKS, HZ, SLOW, path_phase
        if gait.hz != HZ or gait.duty != SLOW["duty"]:
            raise ValueError("Trot path timing differs from the actor contract")
        progress = gait._leg_phase(phase)
        can_land = touchdown_tick(legs, FORK_TICKS) < FORK_TICKS
        return (path_phase(progress) & can_land
                & (prior_surface >= 0.) & (prior_surface <= CONTACT_N))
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
def live_controls(ctrl, applied, keep):
    """Use the two observed controls and verify the fork's shared delay line."""
    ticks, _, groups, _, _ = ctrl.shape
    if applied.shape != ctrl.shape[:3] + ctrl.shape[-1:] or keep.shape != (ticks, groups):
        raise ValueError("Expected observed controls [ticks,substeps,groups,actuators] and valid prefix")
    ref = ctrl[:, :, :, :2]
    measured = applied.unsqueeze(-2)
    active = keep[:, None, :, None, None]
    error = (ref - measured).abs().nan_to_num(nan=torch.inf, posinf=torch.inf, neginf=torch.inf)
    error = torch.where(active, error, 0.)
    ok = error.eq(0.).all((0, 1, 3, 4))
    ref.copy_(torch.where(active & ok[None, None, :, None, None], measured, ref))
    return ok, error.amax((0, 1, 4))


@torch.no_grad()
def create(targets, base, rotation, leg, lo, hi, cmd_ticks, previous, *, touchdown, centres=None, return_first=False):
    """Build [T,5,G,K,12] delayed commands, [G,K] eligibility, intended world XY.

    targets[T,G,12] is the recorded bounded nominal command before latency.
    base and rotation are true pre-step poses for that tape. leg, cmd_ticks,
    touchdown are [G]. The two controls repeat the exact nominal sequence.
    The legacy six-arm trial offsets the recorded touchdown. Supplying the
    student's pre-action heading-frame centres[G,2] instead tests the five
    exact sensor queries, each at two swing heights. Infeasible interventions
    replay nominal and must be excluded by the caller.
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
    # Fix XY directions in the heading frame at the branch point.
    forward = rotation[0, :, :2, 0]
    length = forward.norm(dim=-1, keepdim=True)
    valid &= length[:, 0] > 1e-6
    forward = forward / length.clamp_min(1e-6)
    left = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    origin = xyz[td, group, foot, :2].unsqueeze(1)
    if centres is None:
        shift = OFFSET_M * torch.stack((forward, -forward, left, -left), 1)
        goals = origin + shift
    else:
        if centres.shape != (groups, 2):
            raise ValueError("Expected pre-action centres [G,2]")
        x, y = candidate_xy(centres.float()).unbind(-1)
        world_xy = base[0, :, None, :2] + x[..., None] * forward[:, None] + y[..., None] * left[:, None]
        goals = world_xy.repeat_interleave(2, dim=1)
        shift = goals - origin
    intended = torch.cat((origin.expand(-1, 2, -1), goals), 1)
    valid &= torch.isfinite(intended).all((1, 2))

    # Start at zero just before tick 0. Reach the full shift one command
    # ahead of stance so a 5-substep command delay still leaves time to land.
    u = ((time + 1) / td.clamp_min(1)).clamp_max(1.)
    blend = u.square() * (3. - 2. * u)
    offset = blend[..., None, None] * torch.nn.functional.pad(shift, (0, 1))
    if centres is not None:
        # A smooth 30 mm crest with zero value and slope at both ends.
        # For a pair, the intended position and post-landing commands match.
        arch = (4. * u * (1. - u)).square()
        offset[..., 1::2, 2] = EXTRA_LIFT_M * arch[..., None]
    # IK is separable. Evaluate all legs together and keep the chosen leg.
    desired = xyz[:, :, None] + offset[:, :, :, None]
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
    history = torch.cat((previous[None, :, None].expand(1, -1, sequence.size(2), -1), sequence[:-1]))
    delayed = torch.arange(SUBSTEPS, device=device)[:, None] < cmd_ticks
    ctrl = torch.where(delayed[None, :, :, None, None], history[:, None], sequence[:, None])
    result = ctrl, feasible, intended.nan_to_num()
    # The Actor issues a target before the command-delay queue. At long
    # latency the first applied substep may be identical for every arm.
    return (*result, sequence[0]) if return_first else result
