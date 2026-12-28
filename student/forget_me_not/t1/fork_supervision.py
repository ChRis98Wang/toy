"""Training-only matched trials. No gradients, actor inputs, or PPO returns from the solver."""
import torch
from torch.nn import functional as F

from .fork_actions import ARMS, SUBSTEPS, create, early_swing, touchdown_tick
from .landing_bank import PARALLEL_VERSION as VERSION
from .sole_field import CELLS, CONTACT_N, H, MAX_FRAME_TICKS, W, _landing_cell


TICKS = 10
MAX_GROUPS = 128
FORK_WEIGHT = .01  # independently normalized sole and limb likelihoods
CHANNELS = 5
PIXELS = CHANNELS * CELLS


def _selected(values, leg):
    # [tick,group,arm,leg,...] -> [tick,group,arm,...]
    group = torch.arange(len(leg), device=leg.device)
    return values.transpose(1, 2)[:, :, group, leg].transpose(1, 2)


def _first(mask):
    return mask & (mask.long().cumsum(0) == 1)


def _through_stop(stop):
    return (stop.long().cumsum(0) - stop.long()) == 0


@torch.no_grad()
def pack(batch, pose, start, lane, leg, active, feasible, intended, trial, stop):
    """Use only the last pre-intervention frame. No post-intervention depth or map.

    lane is unique even for inactive padding. Positives observed before a fall
    are evidence, missing landings are never evidence of safety. The duplicate
    is a consistency test only. Original sole events already train via sole_sums.
    """
    valid, fresh, done = (batch[k] for k in ("valid", "fresh", "done"))
    n = valid.shape[1]
    student = valid & ~batch["takeover"] & ~batch["ppo_lane"]
    anchor = slice(start, start + TICKS)
    if not 1 <= start <= len(valid) - TICKS or feasible.shape != (len(lane), len(ARMS)):
        raise ValueError("Bad fork window or arm count")
    # No controls/forces from a different episode, teacher or exploration.
    good = student[anchor, lane].all(0) & ~done[start:start+TICKS-1, lane].any(0)
    good &= student[start-1, lane] & ~done[start-1, lane]
    ticks = torch.arange(start+1, device=lane.device)[:, None]
    source = torch.where(fresh[:start+1, lane], ticks, -1).amax(0)
    barrier = ~student[:start, lane] | done[:start, lane]
    good &= (source > torch.where(barrier, ticks[:-1], -1).amax(0))
    good &= start - source < MAX_FRAME_TICKS
    frame = fresh[:start+1, lane].sum(0) - 1
    origin = pose[source.clamp_min(0), lane, :4].float()
    eligible = active & good
    surface, toy, limb, xy = (_selected(trial[k], leg) for k in
                              ("sole_surface_peak_n", "sole_toy_peak_n", "leg_toy_peak_n", "sole_xy"))
    fault = trial["fault"] | ~torch.isfinite(xy).all(-1)
    for force in (surface, toy, limb):
        fault = fault | ~torch.isfinite(force) | (force < 0)
    # A/A and nominal-to-live parity are independent checks. An identical
    # pair of wrongly initialized copies must not be treated as evidence.
    same = (xy[:, :, 0] - xy[:, :, 1]).norm(dim=-1) <= 1e-4
    live = (xy[:, :, 0] - batch["sole_xy"][anchor, lane, leg]).norm(dim=-1) <= .002
    for force, key in ((surface, "sole_surface_peak_n"), (toy, "sole_toy_peak_n"),
                       (limb, "leg_toy_peak_n")):
        present = force > CONTACT_N
        same &= present[:, :, 0] == present[:, :, 1]
        measured = batch[key][anchor, lane, leg]
        live &= (present[:, :, 0] == (measured > CONTACT_N)) & torch.isfinite(measured) & (measured >= 0)
    live &= ~stop[:, :, 0] | done[anchor, lane]
    same &= stop[:, :, 0] == stop[:, :, 1]
    same = same.all(0) & ~fault[:, :, :2].any((0, 2))
    live = live.all(0)
    accepted = eligible & same & live & feasible[:, 0] & feasible[:, 1]
    arm = torch.arange(len(ARMS), device=lane.device)[None, :]
    alive = _through_stop(stop)
    landing = _first(alive & (surface > CONTACT_N))
    path = alive & _through_stop(landing)
    reached = landing.any(0)
    achieved = torch.where(landing[..., None], xy, 0.).sum(0)
    sole_hit = (landing & (toy > CONTACT_N)).any(0)
    leg_hit = (path & ((limb > CONTACT_N) | (toy > CONTACT_N))).any(0)
    useful = (accepted[:, None] & feasible & (arm != 1) & ~(fault & path).any(0)
              & torch.isfinite(intended).all(-1))
    # Require a matched intervention, not just the original command.
    useful &= useful[:, 2:].any(-1, keepdim=True)
    sole_cell, sole_inside = _landing_cell(achieved, origin)
    leg_cell, leg_inside = _landing_cell(intended, origin)
    sole_mask = useful & reached & sole_inside & (arm >= 2)
    leg_mask = useful & leg_inside & (leg_hit | reached)
    labels = {}
    for name, mask, cell, y in (("sole", sole_mask, sole_cell, sole_hit),
                                ("leg", leg_mask, leg_cell + (leg[:, None]+1)*CELLS, leg_hit)):
        index = frame[:, None]*PIXELS + cell
        weight = mask.float() * (valid.sum().float() / mask.sum().clamp_min(1))
        for key, value in (("index", torch.where(mask, index, 0)), ("target", mask & y), ("weight", weight)):
            data = value.new_zeros(len(ARMS), n)
            data[:, lane] = value.T
            labels["fork_" + name + "_" + key] = data

    previous = torch.tril(torch.ones(len(ARMS), len(ARMS), device=lane.device, dtype=torch.bool), -1)
    landed = useful & reached & sole_inside
    repeated = ((sole_cell[:, :, None] == sole_cell[:, None, :]) & previous & landed[:, None]).any(-1)
    distinct = (landed & ~repeated).sum(1)
    stats = dict(fork_sampled=active.sum(), fork_eligible=eligible.sum(),
                 fork_aa_mismatch=(eligible & ~same).sum(), fork_live_mismatch=(eligible & ~live).sum(),
                 fork_ik_reject=(eligible[:, None] & ~feasible[:, 2:]).sum(),
                 fork_fault_arms=(eligible[:, None] & fault.any(0)).sum(),
                 fork_groups=useful.any(1).sum(), fork_multi_cell_groups=(distinct >= 2).sum(),
                 fork_unique_landings=distinct.sum(), fork_no_landing=(useful & ~reached).sum(),
                 fork_leg_only=(leg_mask & reached & leg_hit & ~sole_hit).sum(),
                 fork_mixed_leg_groups=((leg_mask & leg_hit).any(1) & (leg_mask & ~leg_hit).any(1)).sum(),
                 fork_mixed_sole_groups=((landed & sole_hit).any(1) & (landed & ~sole_hit).any(1)).sum(),
                 fork_landed=landed.sum(), fork_tracking_sum_m=torch.where(
                     landed, (achieved-intended).norm(dim=-1), 0.).sum())
    return labels, stats


def fork_sums(logits, batch):
    """Only real solver outcomes train the map head. Normalize before lane splitting."""
    if logits.ndim != 5 or logits.shape[2:] != (CHANNELS, H, W):
        raise ValueError("Expected five-channel landing logits [F,N,5,32,24]")
    lane = torch.arange(logits.shape[1], device=logits.device)
    scores, terms = {}, []
    for name in ("fork_sole_", "fork_leg_"):
        idx, y, w = (batch[name+k].detach() for k in ("index", "target", "weight"))
        z = logits.flatten(2)[idx // PIXELS, lane, idx % PIXELS]
        z = torch.where(w > 0, z.float(), 0.)
        loss = (F.binary_cross_entropy_with_logits(z, y.float(), reduction="none") * w).sum()
        p = z.detach().sigmoid()
        for key, v in dict(loss=loss.detach(), count=(w > 0).sum(), actual=(y*w).sum(),
                           pred=(p*w).sum(), brier=((p-y.float()).square()*w).sum()).items():
            scores[name+key] = v
        # Conditional concordance only within one matched leg trial. No
        # ranking gradients: learn an unweighted Bernoulli probability.
        pos, neg = (w > 0) & y.bool(), (w > 0) & ~y.bool()
        pairs = pos[:, None] & neg[None, :] & (idx[:, None] != idx[None, :])
        diff = z.detach()[:, None] - z.detach()[None, :]
        scores[name+"pairs"] = pairs.sum()
        scores[name+"correct"] = ((diff.sign()+1.) * .5 * pairs).sum()
        terms.append(FORK_WEIGHT * loss)
    return sum(terms), scores


class Collector:
    """One rotating anchor per rollout. The solver lives as long as the resident scene."""

    def __init__(self, env):
        from .fork_physics import ParallelPhysics
        self.groups = min(env.num_envs, MAX_GROUPS)
        self.physics = ParallelPhysics(env, self.groups, len(ARMS))

    def schedule(self, steps, control_steps):
        if steps < TICKS + 6:
            raise ValueError("Parallel landing trials require at least 16 control steps")
        self.iteration = control_steps // steps
        self.start = 6 + (17*self.iteration) % (steps - TICKS - 5)
        self.tape = []

    @torch.no_grad()
    def _snapshot(self, env, previous):
        legs = env.legs
        eligible = early_swing(legs, previous["sole_surface_peak_n"])
        eligible &= (previous["valid"] & ~previous["done"] & ~previous["takeover"]
                     & ~previous["ppo_lane"])[:, None]
        # Sample with a private generator so physics, policy and DR streams stay untouched.
        rng = torch.Generator(device=eligible.device).manual_seed(51413 + self.iteration)
        score = torch.rand(eligible.shape, device=eligible.device, generator=rng) + 2.*eligible
        best, foot = score.max(-1)
        values, lane = torch.topk(best, self.groups)
        self.lane, self.active = lane, values >= 2.
        self.leg = foot[lane]
        self.td = touchdown_tick(legs, TICKS)[lane, self.leg]
        self.previous = legs.feedback.previous_target[lane]
        self.delay = legs.feedback.cmd_ticks[lane]
        self.remaining = env.max_episode_length - env.episode_length_buf[lane]
        self.rear = torch.as_tensor(legs.rear_limit, device=lane.device).expand(env.num_envs)[lane]
        self.physics.snapshot(lane)

    def step(self, stream, rows, tick, control_steps, beta):
        if not self.start <= tick < self.start + TICKS:
            return stream._step(control_steps + tick, beta)
        env = stream.env
        if tick == self.start:
            self._snapshot(env, rows[-1])
        legs = env.legs
        p, R = legs.state()[:2]
        base, rot = p[self.lane], R[self.lane]
        forces = []
        legs._fork_capture = self.lane, forces
        try:
            row = stream._step(control_steps + tick, beta)
        finally:
            legs._fork_capture = None
        if len(forces) != SUBSTEPS:
            raise RuntimeError("Missing applied wrench samples in T1 landing trial")
        self.tape.append((legs.target[self.lane], base, rot, torch.stack(forces)))
        return row

    @torch.no_grad()
    def finish(self, env, batch, pose, physical):
        from t1.course import FINISH
        targets, base, rotation, xfrc = (torch.stack(x) for x in zip(*self.tape, strict=True))
        self.tape.clear()
        # Do not apply the next episode's commands to a terminated snapshot.
        ending = batch["done"][self.start:self.start+TICKS, self.lane]
        keep = _through_stop(ending)
        tick = torch.arange(TICKS, device=targets.device)[:, None]
        idx = torch.where(keep, tick, 0).cummax(0).values
        g = torch.arange(self.groups, device=targets.device)
        ctrl, feasible, intended = create(
            targets[idx, g], base[idx, g], rotation[idx, g], self.leg, env.legs.lo,
            env.legs.hi, self.delay, self.previous, touchdown=self.td)
        xfrc = torch.where(keep[:, None, :, None, None], xfrc, 0.)
        feasible &= torch.isfinite(xfrc).all((0, 1, 3, 4))[:, None]
        trial = self.physics.run(ctrl, xfrc.nan_to_num(nan=0., posinf=0., neginf=0.))
        x, y, z = trial["base"].unbind(-1)
        trial["fault"] |= ~torch.isfinite(trial["base"]).all(-1) | ~torch.isfinite(trial["upright"])
        stop = ((z < .205) | (trial["upright"] < .62) | (y.abs() > env.legs.task.half_width - .14)
                | (x < self.rear[:, None]) | (x > FINISH + .22) | ((tick+1) >= self.remaining)[..., None])
        labels, stats = pack(batch, pose, self.start, self.lane, self.leg, self.active,
                             feasible, intended, trial, stop)
        batch.update(labels)
        physical.update(stats)
