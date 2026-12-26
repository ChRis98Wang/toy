"""Mix I. Shared student, disjoint demonstrator, greedy and on-policy lanes."""
from random import Random

import torch

from .distill_mix import MixedLayout

VERSION = "mix_i_v1"
LEVELS = (4, 8, 12, 16, 24, 32, 48, 64, 80)
# Teacher, deterministic DAgger, stochastic PPO. Counts only change at map resets.
SHARES = {"early": (.30, .50, .20), "middle": (.10, .50, .40), "late": (0., .40, .60)}
PRACTICE = ((8, 12, 16), (16, 24, 32), (48, 64, 80))
REPLAY = ("point_step", "point_index", "point_active", "point_lock")


class MixI:
    dr_floor_stage = 4

    def __init__(self, seed, layout_iters, until, state=None):
        self.seed, self.layout_iters, self.until = seed, layout_iters, until
        self.iteration = 0 if state is None else state["iteration"]
        if (min(layout_iters, until) < 1 or not 0 <= self.iteration <= until
                or (state is not None and state != self.state_dict())):
            raise ValueError("Mix I checkpoint and schedule disagree")

    def state_dict(self):
        return dict(version=VERSION, seed=self.seed, layout_iters=self.layout_iters,
                    until=self.until, iteration=self.iteration)

    def current(self, iteration):
        if iteration != self.iteration + 1:
            raise ValueError("Mix I requires sequential collection")
        layout, step = divmod(self.iteration, self.layout_iters)
        # Cap teacher authority by elapsed layouts, never by a pass streak.
        span = max(1, min(20, (self.until + 10 * self.layout_iters - 1) // (10 * self.layout_iters)))
        phase = "early" if layout < span else "middle" if layout < 3 * span else "late"
        cycle, slot = divmod(layout, 12)
        # Freeze the entire permutation, including repeats, even at a phase boundary.
        extra = 0 if cycle * 12 < span else 1 if cycle * 12 < 3 * span else 2
        order = list(LEVELS + PRACTICE[extra])
        Random((self.seed << 32) + cycle).shuffle(order)
        if cycle == 0:
            i = order.index(16)
            order[0], order[i] = order[i], order[0]
        full, heavy = (1., 1.) if cycle % 2 else (.75, .70)
        return MixedLayout(layout, step, order[slot], full, heavy, SHARES[phase][0], phase,
                           min(1., self.iteration / max(1, self.until - 1)))

    def advance(self, iteration, evidence, demos):
        active = self.current(iteration)
        self.iteration = iteration
        _, greedy, ppo = SHARES[active.phase]
        return dict(mix_i=VERSION, mix_i_greedy_target=greedy, mix_i_ppo_target=ppo,
                    mix_i_full_dr=active.full == 1.)


def roles(n, phase, seed, device):
    if n < 3:
        raise ValueError("Mix I needs at least three lanes")
    teacher, _, explore = SHARES[phase]
    order = torch.randperm(n, device=device, generator=torch.Generator(device=device).manual_seed(seed))
    demos = max(int(teacher > 0.), round(teacher * n))
    samples = min(n - demos - 1, max(1, round(explore * n)))
    return order < demos, order >= n - samples


class PointPolicy:
    """Conditional categorical action at lift. Replay the issued lock, never redraw it."""

    def __init__(self, *, lanes=None, rng=None, replay=None):
        self.lanes, self.rng, self.replay = lanes, rng, replay

    def choose(self, scores, support, lift, step):
        feasible = support > 0
        logits = scores.masked_fill(~feasible, -torch.inf)
        logits = torch.where(feasible.any(-1, keepdim=True), logits, 0.)
        if self.replay is None:
            self.active = lift & self.lanes[:, None] & feasible.any(-1)
            # Gumbel-max needs no CPU synchronization on all-hidden rows.
            noise = torch.empty_like(logits).exponential_(generator=self.rng).clamp_min_(1.e-30).log_()
            index = (logits - torch.where(self.active[..., None], noise, 0.)).argmax(-1)
            self.step, self.index = step.detach().clone(), index.to(torch.uint8)
        else:
            index = self.replay["point_index"].long()
            self.active = self.replay["point_active"]
        chosen = logits.log_softmax(-1).gather(-1, index[..., None]).squeeze(-1)
        self.logp = torch.where(self.active, chosen, 0.).sum(-1)
        return index

    def record(self, row):
        row.update(ppo_lane=self.lanes, point_step=self.step, point_index=self.index,
                   point_active=self.active, point_lock=self.lock)


def _contact_cost(peaks):
    """Charge each affected limb per control tick, including sub-60 N grazes."""
    ramp = ((peaks - .5) / (60. - .5)).clamp(0., 1.)
    return torch.where((peaks > .5) & torch.isfinite(peaks), .02 + .02 * ramp + .02 * (peaks > 60.), 0.)


@torch.no_grad()
def impact_costs(batch, *, precision=False, swing=False, wheel=False):
    """Measured costs before the PPO lane mask and GAE.

    The optional terms add to impact_v3. A rear wheel hit during commanded
    swing belongs to both ablations when both are enabled.
    """
    costs = {}
    if (precision or swing or wheel) and not {"wheel_peak_n", "body_peak_n"} <= batch.keys():
        raise ValueError("Optional Mix I costs require impact_v3 wheel and body peaks")
    if "wheel_peak_n" in batch:
        peak, wheels = batch["body_peak_n"], batch["wheel_peak_n"]
        if wheels.shape != (*peak.shape, 2) or peak.shape != batch["landing_observed"].shape[:-1]:
            raise ValueError("Expected one all-body peak and two rear wheel peaks per tick and lane")
        rear = wheels.amax(-1)
        costs["impact_hard"] = .10 * (peak > 60.)
    else:
        # Existing Mix I checkpoints already pay a leg-only hard penalty in traversal_reward.
        legs = batch["leg_toy_peak_n"]
        peak, rear = legs.amax(-1), legs[..., 2:].amax(-1)
    observed = batch["landing_observed"]
    if precision and (observed.dtype != torch.bool or observed.shape != (*peak.shape, 4)
                      or batch["landing_error_world"].shape != (*peak.shape, 4, 2)):
        raise ValueError("Expected four first-support masks and XY errors per tick and lane")
    excess = ((peak - 60.) / 120.).clamp(0., 2.)
    miss = batch["landing_error_world"].norm(dim=-1)
    landing = torch.where(observed, (miss / .05).clamp_max(2.), 0.).sum(-1)
    costs.update(impact_excess=.05 * excess, rear_contact=.04 * (rear > .5) + .06 * (rear > 60.),
                 touchdown=.04 * landing)
    if precision:
        # landing_carry marks only the first measured support against a valid
        # frozen teacher target, including swings spanning a rollout boundary.
        penalty = ((miss - .01) / .04).clamp(0., 1.)
        costs["precision"] = .04 * torch.where(observed & torch.isfinite(miss), penalty, 0.).sum(-1)
    if swing:
        # Teacher.plan_step snapshots the phase of the executed command.
        # A toy can itself produce upward support, so do not gate on unloading.
        active, legs = batch.get("swing"), batch.get("leg_toy_peak_n")
        if (active is None or legs is None or active.dtype != torch.bool
                or active.shape != (*peak.shape, 4) or legs.shape != active.shape):
            raise ValueError("Expected four swing masks and leg toy peaks per tick and lane")
        costs["swing"] = torch.where(active, _contact_cost(legs), 0.).sum(-1)
    if wheel:
        # Keep both measured wheels separate from rear shanks, hips and chassis.
        costs["wheel"] = _contact_cost(wheels).sum(-1)
    return costs
