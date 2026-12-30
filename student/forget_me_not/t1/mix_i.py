"""Mix I. Shared student, disjoint demonstrator, greedy and on-policy lanes."""
from random import Random

import torch

from .distill_mix import MixedLayout

VERSION = "mix_i_v1"
LEVELS = (4, 8, 12, 16, 24, 32, 48, 64, 80)
# Teacher, deterministic DAgger, stochastic PPO. Counts only change at map resets.
SHARES = {"warmup": (.80, .20, 0.), "early": (.30, .50, .20),
          "middle": (.10, .50, .40), "late": (0., .40, .60)}
K_WARMUP = 250
STABLE_K = "k_guarded_v1"
PRACTICE = ((8, 12, 16), (16, 24, 32), (48, 64, 80))
REPLAY = ("point_step", "point_index", "point_active", "point_lock")


class MixI:
    dr_floor_stage = 4

    def __init__(self, seed, layout_iters, until, state=None, *, k_scratch=False, stable_k=False):
        self.seed, self.layout_iters, self.until = seed, layout_iters, until
        self.k_scratch = k_scratch
        if stable_k and not k_scratch:
            raise ValueError("Stable K requires a fresh K run")
        self.stable_k = stable_k
        if k_scratch and layout_iters != 25:
            raise ValueError("Fresh K requires 25-iteration layouts")
        self.iteration = 0 if state is None else state["iteration"]
        if (min(layout_iters, until) < 1 or not 0 <= self.iteration <= until
                or (state is not None and state != self.state_dict())):
            raise ValueError("Mix I checkpoint and schedule disagree")

    def state_dict(self):
        state = dict(version=VERSION, seed=self.seed, layout_iters=self.layout_iters,
                     until=self.until, iteration=self.iteration)
        if self.k_scratch:
            state["k_scratch"] = True
        if self.stable_k:
            state["stable_k"] = STABLE_K
        return state

    def current(self, iteration):
        if iteration != self.iteration + 1:
            raise ValueError("Mix I requires sequential collection")
        layout, step = divmod(self.iteration, self.layout_iters)
        # Cap teacher authority by elapsed layouts, never by a pass streak.
        # A short scratch run is a prefix of the long run, including DR and roles.
        block = 10 * self.layout_iters
        span = 20 if self.k_scratch else max(1, min(20, (self.until + block - 1) // block))
        phase = "early" if layout < span else "middle" if layout < 3 * span else "late"
        if self.k_scratch and iteration <= K_WARMUP:
            phase = "warmup"
        if self.stable_k:
            # Change only control ownership. Keep the layout and DR stream paired.
            phase = ("warmup" if iteration <= 500 else "early" if iteration <= 1500
                     else "middle" if iteration <= 3000 else "late")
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


def scratch_lr(iteration, base_lr):
    """A pure imitation warm-up decays to the joint training rate."""
    if iteration >= K_WARMUP:
        return base_lr
    return base_lr * (1. + 9. * (K_WARMUP - iteration) / (K_WARMUP - 1))


def roles(n, phase, seed, device, *, sampled=None):
    if n < 3:
        raise ValueError("Mix I needs at least three lanes")
    teacher, _, explore = SHARES[phase]
    order = torch.randperm(n, device=device, generator=torch.Generator(device=device).manual_seed(seed))
    demos = min(n - 1, max(int(teacher > 0.), round(teacher * n)))
    samples = min(n - demos - 1, max(int(explore > 0.), round(explore * n)))
    if sampled is not None:
        if phase != "late" or not 0 < sampled < n:
            raise ValueError("Expected both on-policy and deterministic student lanes")
        samples = sampled
    return order < demos, order >= n - samples


class PointPolicy:
    """Conditional categorical action at lift. Replay the issued lock, never redraw it."""

    def __init__(self, *, lanes=None, rng=None, replay=None, record_distribution=False):
        self.lanes, self.rng, self.replay = lanes, rng, replay
        self.record_distribution = record_distribution or (replay is not None and "issued_point_logprobs" in replay)

    def choose(self, scores, support, lift, step):
        feasible = support > 0
        logits = scores.masked_fill(~feasible, -torch.inf)
        logits = torch.where(feasible.any(-1, keepdim=True), logits, 0.)
        if self.replay is None:
            self.lift = lift  # Includes deterministic lanes, unlike the categorical draw mask.
            self.active = lift & self.lanes[:, None] & feasible.any(-1)
            # Gumbel-max needs no CPU synchronization on all-hidden rows.
            noise = torch.empty_like(logits).exponential_(generator=self.rng).clamp_min_(1.e-30).log_()
            index = (logits - torch.where(self.active[..., None], noise, 0.)).argmax(-1)
            self.step, self.index = step.detach().clone(), index.to(torch.uint8)
        else:
            index = self.replay["point_index"].long()
            self.active = self.replay["point_active"]
        logprobs = logits.log_softmax(-1)
        if self.record_distribution:
            # Cache all feasible alternatives for the KL check. Only the
            # selected log probability below carries a policy gradient.
            self.logprobs = logprobs.detach()
        chosen = logprobs.gather(-1, index[..., None]).squeeze(-1)
        self.logp = torch.where(self.active, chosen, 0.).sum(-1)
        return index

    def record(self, row):
        row.update(ppo_lane=self.lanes, point_step=self.step, point_index=self.index,
                   point_active=self.active, point_lock=self.lock)
        if self.record_distribution:
            row["issued_point_logprobs"] = self.logprobs


@torch.no_grad()
def impact_costs(batch, *, track_landing=True):
    """Charge actual impacts. Only point-based policies track a landing target."""
    costs = {}
    if not track_landing and not {"wheel_peak_n", "body_peak_n"} <= batch.keys():
        raise ValueError("Joint-only PPO requires measured body and wheel peaks")
    if "wheel_peak_n" in batch:
        peak = batch["body_peak_n"]
        # Use a single rear cost on the union. Keep tire-only diagnostics
        # comparable to older runs, including on simultaneous contact.
        wheels = batch.get("wheel_assembly_peak_n", batch["wheel_peak_n"])
        shape = batch["landing_observed"].shape[:-1] if track_landing else batch["valid"].shape
        if wheels.shape != (*peak.shape, 2) or peak.shape != shape:
            raise ValueError("Expected one all-body peak and two rear wheel peaks per tick and lane")
        rear = wheels.amax(-1)
        costs["impact_hard"] = .10 * (peak > 60.)
    else:
        # Existing Mix I checkpoints already pay a leg-only hard penalty in traversal_reward.
        legs = batch["leg_toy_peak_n"]
        peak, rear = legs.amax(-1), legs[..., 2:].amax(-1)
    excess = ((peak - 60.) / 120.).clamp(0., 2.)
    measured = dict(impact_excess=.05 * excess, rear_contact=.04 * (rear > .5) + .06 * (rear > 60.))
    if not track_landing:
        # K has no target cell. Keep all measured costs even after the
        # teacher's motion labels have fully faded.
        return dict(**costs, **measured)
    if "student_landing_error_world" in batch:
        miss = batch["student_landing_error_world"].norm(dim=-1)
        observed = batch["student_landing_observed"]
        # A visible but obstructed choice must not evade all cost by failing
        # the safety gate. Charge the capped miss once, at the decision.
        costs["unsafe_choice"] = .08 * batch["student_landing_unsafe"].sum(-1)
    else:
        miss = batch["landing_error_world"].norm(dim=-1)
        observed = batch["landing_observed"]
    landing = torch.where(observed, (miss / .05).clamp_max(2.), 0.).sum(-1)
    return dict(**costs, **measured, touchdown=.04 * landing)
