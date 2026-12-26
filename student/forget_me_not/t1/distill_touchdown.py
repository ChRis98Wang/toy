"""First physical support per commanded swing, training labels and evaluation only."""
import torch
from torch.nn import functional as F

UNSAFE_M = .05
MAX_CORRECTION_M = .02
RESIDUAL_WEIGHT = .25


def _next(x):
    return torch.cat((x[1:], torch.zeros_like(x[:1])))


def _resolve(waiting, lift, rise, active, terminal):
    """Close an open swing once, even if support chatters or the plan is invalid."""
    expired = waiting & (lift | ~active)
    hit = waiting & rise & ~lift & active
    pending = active & (waiting | lift) & ~hit
    finished = expired.int() + hit + (pending & terminal)
    return hit, finished, pending & ~terminal


@torch.no_grad()
def landing_carry(batch, *, use_student=True):
    """Annotate a complete rollout once. Carry three bits per lane and leg.

    Prefix scan over the last event before each row replaces a Python loop
    over all control ticks. The last lift arms the detector. A support edge,
    terminal transition, invalid sample or change of controller disarms it.
    """
    contact, swing = batch["foot_contact"], batch["swing"]
    valid = batch["valid"] & ~batch["takeover"]
    if "adaptive_distill" in batch:
        valid &= batch["adaptive_distill"]
    valid &= torch.isfinite(batch["measured_q"]).all(-1)
    valid &= torch.isfinite(batch["landing_rotation"]).all((-2, -1))
    active = valid[..., None]
    done = batch.get("done")
    terminal = torch.zeros_like(active) if done is None else done[..., None]
    keep = active & ~terminal
    state = batch.get("landing_initial_air")
    if state is None:
        initial = air = pending = torch.zeros_like(contact[:1])
    else:
        initial, air, pending = state.unbind(-1)
    lift = active & swing & ~torch.cat((initial, (swing & keep)[:-1]))
    rise = contact & torch.cat((air, (~contact & keep)[:-1]))
    time = torch.arange(1, len(swing) + 1, device=swing.device)[:, None, None]
    mark = lift | rise | terminal | ~active
    last = torch.where(mark, time, 0).cummax(0).values
    waiting = torch.cat((pending, lift & keep)).gather(0, last)
    prior = torch.cat((pending, waiting[:-1]))
    hit, finished, waiting = _resolve(prior, lift, rise, active, terminal)
    observed = hit & batch["foothold_valid"] & torch.isfinite(batch["landing_error_world"]).all(-1)
    batch.update(landing_observed=observed, landing_expected=finished)
    autonomous = "student_landing_valid" in batch
    if autonomous:
        # Keep A-T above as a diagnostic only. A-S needs neither a teacher
        # plan nor agreement with the teacher's preferred cell.
        # Do not keep pulling a landed foot at a later scheduled edge.
        batch["student_landing_valid"] = batch["student_landing_valid"] & (waiting | hit)
        batch["student_landing_observed"] = hit & batch["student_landing_valid"]
    if "landing_command" in batch:
        # Next closure of *this* swing. Credit is local to the replay, but
        # the measurement above includes swings started in the prior replay.
        stop = (mark & ~lift) | _next(lift)
        end = torch.where(stop, time, len(swing)).flip(0).cummin(0).values.flip(0) - 1
        if autonomous and use_student:
            usable = waiting & swing & batch["student_landing_valid"]
            usable &= batch["student_landing_observed"].gather(0, end)
        else:
            usable = waiting & swing & batch["foothold_valid"] & observed.gather(0, end)
            if "plan_consistent" in batch:
                usable &= batch["plan_consistent"]
        batch["landing_credit_tick"] = torch.where(usable, end, -1)
    return torch.stack((swing[-1:] & keep[-1:], ~contact[-1:] & keep[-1:], waiting[-1:]), -1)


@torch.no_grad()
def credit_targets(batch, command_feet):
    """Bounded local FK correction of the issued pre-impact swing command.

    Use the recorded autonomous command as the fixed linearization point.
    An XY miss is expressed in the corresponding heading via the measured
    rotation. No gradient through the simulator or the student rollout.
    """
    index = batch["landing_credit_tick"]
    goal = batch["student_landing_error_world" if "student_landing_valid" in batch else "landing_error_world"]
    error = goal.gather(0, index.clamp_min(0)[..., None].expand_as(goal))
    usable = index >= 0
    error = torch.where(usable[..., None], error, 0.)
    distance = error.norm(dim=-1)
    gain = 1. + (distance / UNSAFE_M).clamp_max(1.)
    correction = error * (MAX_CORRECTION_M / distance.clamp_min(MAX_CORRECTION_M))[..., None]
    # Partition the final pre-impact weight between adjacent issued commands
    # in proportion to the five physics ticks spent on the delayed command.
    final = usable & ~_next(usable)
    delay = batch["landing_delay_ticks"].float()[..., None] / 5.
    weight = final * (1. - delay) + _next(final * delay) * usable
    issued = batch["landing_command"]
    finite = torch.isfinite(issued).all(-1)
    weight = weight * finite[..., None]
    origin = command_feet(torch.where(finite[..., None], issued, 0.))
    rot = torch.where(usable.any(-1)[..., None, None], batch["landing_rotation"], 0.)
    return gain, weight, origin - correction @ rot


def residual_loss(predicted, batch):
    error = F.smooth_l1_loss(predicted, batch["landing_target"], beta=.01, reduction="none")
    return (error.mean(-1) * batch["landing_credit_weight"]).sum()


class LandingObserver:
    """Independent no-update evaluation. No state from this object reaches the actor."""

    def __init__(self, legs):
        self.held = torch.zeros_like(legs.held)
        self.waiting = self.swing = self.air = torch.zeros_like(legs.contact, dtype=torch.bool)
        self.totals = legs.phase.new_zeros(4)

    @torch.no_grad()
    def __call__(self, legs, after, forces, foot_hits):
        from t1 import world_reference
        from .distill_aux import foothold_label

        self.held = world_reference.prepare(legs.task, legs.before, legs.phase, self.held, route=legs.route)
        _, valid = foothold_label(self.held, legs.before[1])
        support = legs.foot_support(forces)
        swing = ~legs.task.gait.clock(legs.task.advance(legs.phase))[0]
        miss = (legs.task.feet(after)[..., :2] - self.held[..., :2]).norm(dim=-1)
        terminal = (legs.info["goal"] | legs.info["fall"] | legs.info["outside"] | legs.info["timeout"])
        hit, expected, self.waiting = _resolve(self.waiting, swing & ~self.swing, support & self.air,
                                               torch.ones_like(self.air), terminal[:, None])
        self.swing, self.air = swing, ~support
        observed = hit & valid & torch.isfinite(miss)
        return dict(landing_count=observed.sum(-1), landing_expected=expected.sum(-1),
                    landing_unsafe=(observed & (miss > UNSAFE_M)).sum(-1),
                    landing_sum_cm=torch.where(observed, miss, 0.).sum(-1) * 100.)

    def record(self, info, pending):
        usable = pending & ~info["numeric_reset"]
        keys = ("landing_count", "landing_sum_cm", "landing_expected", "landing_unsafe")
        self.totals += torch.stack([(info[k] * usable).sum() for k in keys])

    def report(self):
        count, total, expected, unsafe = self.totals.tolist()
        result = dict(landing_observed_count=int(count), landing_expected_count=int(expected),
                      landing_unsafe_count=int(unsafe))
        if expected:
            result["landing_coverage"] = count / expected
        if count:
            result["landing_observed_error_cm"] = total / count
        return result
