"""Training-only matched trials. No gradients, actor inputs, or PPO returns from the solver."""
import math

import torch
from torch.nn import functional as F

from .fork_actions import ARMS, SUBSTEPS, create, early_swing, live_controls, touchdown_tick
from .landing_bank import FINE_H, FINE_W, PARALLEL_VERSION as VERSION
from .landing_geometry import PATH_ARMS, POINTS
from .rl_clock import FORK_TICKS as TICKS
from .sole_field import CELLS, CONTACT_N, H, MAX_FRAME_TICKS, W, _landing_cell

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


def _prefix(batch, anchor, lane):
    """Stop inclusively at live termination, exclusively at invalid or non-student control."""
    deterministic = (batch["valid"][anchor, lane] & ~batch["takeover"][anchor, lane]
                     & ~batch["ppo_lane"][anchor, lane])
    return deterministic & _through_stop(batch["done"][anchor, lane] | ~deterministic)


def _path_stats(stats, leg, valid, hit, late, intended, actual, read_address, patch_address):
    """Use complete or known-positive outcomes. Never compare a miss as a safe path."""
    ordinary, raised = slice(2, None, 2), slice(3, None, 2)
    both = valid[:, ordinary] & valid[:, raised]
    changed = both & (hit[:, ordinary] != hit[:, raised])
    paired = valid[:, :1] & valid[:, 2:]
    stats.update(fork_late_only=late[:, 2:].sum(), fork_path_pairs=both.sum(),
                 fork_path_changed=changed.sum(), fork_path_better=(changed & hit[:, ordinary]).sum(),
                 fork_path_worse=(changed & hit[:, raised]).sum(), fork_nominal_pairs=paired.sum(),
                 fork_nominal_better=(paired & hit[:, :1] & ~hit[:, 2:]).sum(),
                 fork_nominal_worse=(paired & ~hit[:, :1] & hit[:, 2:]).sum())
    if read_address is None:
        return
    if read_address.shape != (len(leg), len(POINTS)):
        raise ValueError("Expected five issued source-cell addresses per monitored leg")
    # Count each feasible attempted arm for intent, and each actual touchdown for
    # achieved coverage. Unknown and out-of-crop targets count against coverage.
    queries = [("intent", intended, read_address), ("actual", actual, read_address)]
    if patch_address is not None:
        if patch_address.shape != (len(leg), len(POINTS), 25):
            raise ValueError("Expected five 5x5 source patches per monitored leg")
        queries.append(("patch", actual, patch_address.flatten(1)))
    by_leg = leg[:, None, None] == torch.arange(4, device=leg.device)
    for key, (cell, keep, inside), addresses in queries:
        read = ((cell[:, 2:, None] == addresses[:, None]).any(-1) & inside[:, 2:])
        mask = keep[:, 2:, None] & by_leg
        hits = (mask & read[..., None]).sum((0, 1))
        count = mask.sum((0, 1))
        for i, foot in enumerate(("fl", "fr", "rl", "rr")):
            if key != "patch":  # Share actual_count for both touchdown metrics.
                stats[f"fork_read_{foot}_{key}_count"] = count[i]
            stats[f"fork_read_{foot}_{key}_hits"] = hits[i]


@torch.no_grad()
def pack(batch, pose, start, lane, leg, active, feasible, intended, trial, stop, *,
         read_address=None, patch_address=None, forecast=None, first=None, foot_rank=False,
         direct=False):
    """Use only the last pre-intervention frame. No post-intervention depth or map.

    lane is unique even for inactive padding. Positives observed before a fall
    are evidence, missing landings are never evidence of safety. The duplicate
    is a consistency test only. Original sole events already train via sole_sums.
    """
    valid, fresh, done = (batch[k] for k in ("valid", "fresh", "done"))
    n = valid.shape[1]
    student = valid & ~batch["takeover"] & ~batch["ppo_lane"]
    anchor = slice(start, start + TICKS)
    dynamic = feasible.shape == (len(lane), len(PATH_ARMS))
    trajectory = forecast is not None
    if (foot_rank and not trajectory) or (direct and not foot_rank):
        raise ValueError("Four-foot ranking needs matched trajectory trials")
    if trajectory != (first is not None) or (trajectory and not dynamic):
        raise ValueError("Trajectory trials need issued predictions and matching commands")
    arms = len(PATH_ARMS) if dynamic else len(ARMS)
    if (not 1 <= start <= len(valid) - TICKS or feasible.shape != (len(lane), arms)
            or intended.shape != (len(lane), arms, 2) or stop.shape != (TICKS, len(lane), arms)):
        raise ValueError("Bad fork window or arm count")
    prefix = _prefix(batch, anchor, lane)
    good = prefix[0].clone() if dynamic else prefix.all(0)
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
    if trajectory:
        from .trajectory_risk import HARD_N, pack_trials
        hard = torch.maximum(toy, limb) > HARD_N
        measured = torch.maximum(batch["sole_toy_peak_n"][anchor, lane, leg],
                                 batch["leg_toy_peak_n"][anchor, lane, leg])
        same &= hard[:, :, 0] == hard[:, :, 1]
        live &= hard[:, :, 0] == (measured > HARD_N)
    if foot_rank:
        from .foot_rank import parity
        aa, measured_match = parity(batch, trial, anchor, lane, prefix)
        same &= aa[None]
        live &= measured_match[None]
        foot = _selected(trial["foot_toy_peak_n"], leg)
        fault |= ~torch.isfinite(foot) | (foot < 0.)
        # FOOT is a subset of leg. Cover fixtures as well as real solver samples.
        foot = torch.maximum(foot, toy)
        limb = torch.maximum(limb, foot)
        hard = limb > HARD_N
    if direct:
        refs = trial["sole_xy"][:, :, :2]
        measured = batch["sole_xy"][anchor, lane, None]
        error = (refs - measured).norm(dim=-1)
        aa_error = (refs[:, :, 0] - refs[:, :, 1]).norm(dim=-1)
        same &= (aa_error <= 1e-4).all(-1)
        live &= (error <= .002).all((-2, -1))
    live &= ~stop[:, :, 0] | done[anchor, lane]
    same &= stop[:, :, 0] == stop[:, :, 1]
    same = ((same & ~fault[:, :, :2].any(2)) | ~prefix).all(0)
    live = (live | ~prefix).all(0)
    accepted = eligible & same & live & feasible[:, 0] & feasible[:, 1]
    arm = torch.arange(arms, device=lane.device)[None, :]
    alive = _through_stop(stop)
    if dynamic:
        # Preserve evidence *before* a faulty step, never use outcomes on it or after it.
        alive &= prefix[..., None]
        fault &= alive
        alive &= fault.long().cumsum(0) == 0
    landing = _first(alive & (surface > CONTACT_N))
    swing = alive & _through_stop(landing)
    path = alive if dynamic else swing
    reached = landing.any(0)
    achieved = torch.where(landing[..., None], xy, 0.).sum(0)
    sole_hit = (landing & (toy > CONTACT_N)).any(0)
    contact = (limb > CONTACT_N) | (toy > CONTACT_N)
    leg_hit = (path & contact).any(0)
    useful = (accepted[:, None] & feasible & (arm != 1) & torch.isfinite(intended).all(-1))
    useful &= alive[0] if dynamic else ~(fault & path).any(0)
    # Require a matched intervention, not just the original command.
    useful &= useful[:, 2:].any(-1, keepdim=True)
    sole_cell, sole_inside = _landing_cell(achieved, origin, fine=dynamic)
    leg_cell, leg_inside = _landing_cell(intended, origin, fine=dynamic)
    landed = useful & reached & sole_inside
    sole_mask = landed & (arm >= 2)
    if trajectory:
        complete = useful & reached & alive[-1] & ~stop[-1] & ~done[start+TICKS-1, lane, None]
        known = useful & (leg_hit | complete)
        leg_mask = known & (arm >= 2)
        sole_index = frame[:, None] * (FINE_H * FINE_W) + sole_cell
        # Spatial map labels still use the realized contact cell. No
        # censored negative from the V3 forks enters this map either.
        landed &= complete | sole_hit
        sole_mask = landed & (arm >= 2)
        # Keep the static map conditioned on first bottom support. Only the
        # trajectory head covers all toe, tread and sidewall hits over 200 ms.
        first_event = (alive & (foot > CONTACT_N)).any(0) if foot_rank else sole_hit
        events = torch.stack((first_event, leg_hit, (alive & hard).any(0)), -1)
    elif dynamic:
        # The query describes one *attempt*, even if the realised landing
        # misses the target. A safe label requires all ten ticks and a load.
        known = useful & (leg_hit | (reached & alive[-1]))
        leg_mask = known & (arm >= 2)
        sole_index = frame[:, None] * (FINE_H * FINE_W) + sole_cell
        # The two arcs at a point have one prediction. On a complete
        # discordant pair their joint BCE target is exactly 0.5. Retain
        # real positives if the partner was censored, never impute a miss.
        leg_index = (start * 4 + leg[:, None]) * len(POINTS) + (arm - 2) // 2
    else:
        leg_mask = useful & leg_inside & (leg_hit | reached)
        sole_index = frame[:, None] * PIXELS + sole_cell
        leg_index = frame[:, None] * PIXELS + leg_cell + (leg[:, None]+1)*CELLS

    labels = {}
    planes = [("sole", sole_mask, sole_index, sole_hit)]
    if trajectory:
        labels.update(pack_trials(valid.sum(), n, start, lane, leg, useful, complete, events, forecast, first))
        if foot_rank:
            from .foot_rank import valid_comparisons, rank_scales
            labels["v5_allowed"] = valid_comparisons(trial, leg, alive, complete, events, n, lane)
            labels["traj_rank_scale"] = rank_scales(labels, valid.sum().float())
        other = torch.maximum(trial["sole_toy_peak_n"], trial["leg_toy_peak_n"]).amax(0)[:, 2:]
        other = other.masked_fill(leg[:, None, None] == torch.arange(4, device=lane.device), 0.)
        peaks = other.new_zeros(arms - 2, n, 4)
        peaks[:, lane] = other.transpose(0, 1)
        labels["traj_other_peak"] = peaks
    else:
        planes.append(("leg", leg_mask, leg_index, leg_hit))
    for name, mask, index, y in planes:
        weight = mask.float() * (valid.sum().float() / mask.sum().clamp_min(1))
        # Include the nominal landing for matched ordering only. It already
        # contributes to the natural-landing likelihood at its own source time.
        rank = landed if dynamic and name == "sole" else mask
        values = dict(index=torch.where(rank, index, 0), target=rank & y, weight=weight)
        if dynamic and name == "sole":
            values["rank"] = rank
        for key, value in values.items():
            data = value.new_zeros(arms, n)
            data[:, lane] = value.T
            labels["fork_" + name + "_" + key] = data

    previous = torch.tril(torch.ones(arms, arms, device=lane.device, dtype=torch.bool), -1)
    repeated = ((sole_cell[:, :, None] == sole_cell[:, None, :]) & previous & landed[:, None]).any(-1)
    distinct = (landed & ~repeated).sum(1)
    mixed = (landed & sole_hit).any(1) & (landed & ~sole_hit).any(1)
    if dynamic:
        mixed &= distinct >= 2
    stats = dict(fork_sampled=active.sum(), fork_eligible=eligible.sum(),
                 fork_aa_mismatch=(eligible & ~same).sum(), fork_live_mismatch=(eligible & ~live).sum(),
                 fork_ik_reject=(eligible[:, None] & ~feasible[:, 2:]).sum(),
                 fork_fault_arms=(eligible[:, None] & fault.any(0)).sum(),
                 fork_groups=useful.any(1).sum(), fork_multi_cell_groups=(distinct >= 2).sum(),
                 fork_unique_landings=distinct.sum(), fork_no_landing=(useful & ~reached).sum(),
                 fork_leg_only=(leg_mask & reached & leg_hit & ~sole_hit).sum(),
                 fork_mixed_leg_groups=((leg_mask & leg_hit).any(1) & (leg_mask & ~leg_hit).any(1)).sum(),
                 fork_mixed_sole_groups=mixed.sum(),
                 fork_landed=landed.sum(), fork_tracking_sum_m=torch.where(
                     landed, (achieved-intended).norm(dim=-1), 0.).sum())
    if dynamic:
        stats["fork_censored_groups"] = (eligible & ~prefix[-1]).sum()
        late = known & leg_hit & reached & ~(swing & contact).any(0)
        _path_stats(stats, leg, known, leg_hit, late, (leg_cell, useful, leg_inside),
                    (sole_cell, useful & reached, sole_inside), read_address, patch_address)
    if direct:
        from .foot_rank import FEET
        from .trajectory_risk import HEADS

        labelled = labels["traj_weight"][:, lane] > 0.
        target = labels["traj_target"][:, lane]
        interventions = complete[:, 2:]
        provisioned = eligible[:, None] & feasible[:, 2:]
        paired = interventions[:, ::2] & interventions[:, 1::2]
        for i, error_by_arm in enumerate(error.unbind(2)):
            measured_error = torch.where(
                (eligible[None, :, None] & prefix[..., None]) & torch.isfinite(error_by_arm),
                error_by_arm, 0.)
            stats[f"fork_ref{i}_max_sole_xy_error_m"] = measured_error.amax()
        sources = useful.any(-1)
        stats.update(fork_valid_sources=sources.sum(), fork_reference_ticks=(accepted & prefix).sum(),
                     fork_feasible_arms=provisioned.sum(), fork_complete_arms=interventions.sum(),
                     fork_complete_path_pairs=paired.sum(),
                     fork_complete_5x2_sources=interventions.all(-1).sum())
        for i, foot_name in enumerate(FEET):
            selected = (leg == i)[None, :, None]
            stats[f"fork_{foot_name}_valid_sources"] = (sources & (leg == i)).sum()
            stats[f"fork_{foot_name}_path_pairs"] = (paired & selected[0]).sum()
            for j, head in enumerate(HEADS):
                by_foot = (labelled & selected)[..., j]
                hit = target[..., j]
                stats[f"fork_{foot_name}_{head}_positive"] = (by_foot & hit).sum()
                stats[f"fork_{foot_name}_{head}_negative"] = (by_foot & ~hit).sum()
    return labels, stats


def fork_sums(logits, batch, path_logits=None):
    """Gather sole scores at pre-action frame, path scores at exact intervention tick."""
    from .trajectory_risk import HEADS, QUERIES, trajectory_sums
    dynamic = path_logits is not None
    trajectory = "traj_index" in batch
    if trajectory and not dynamic:
        raise ValueError("Missing trajectory predictions")
    if dynamic:
        shape = (QUERIES, len(HEADS)) if trajectory else (len(POINTS),)
        if (logits.ndim != 4 or logits.shape[2:] != (FINE_H, FINE_W)
                or path_logits.shape[1:] != (logits.shape[1], 4, *shape)
                or "fork_sole_rank" not in batch):
            raise ValueError("Expected fine sole logits and matched path logits")
    elif logits.ndim != 5 or logits.shape[2:] != (CHANNELS, H, W):
        raise ValueError("Expected five-channel landing logits [F,N,5,32,24]")
    lane = torch.arange(logits.shape[1], device=logits.device)
    scores, terms = {}, []
    if trajectory:
        loss, scores = trajectory_sums(path_logits, batch)
        terms.append(FORK_WEIGHT * loss)
    for name in (("fork_sole_",) if trajectory else ("fork_sole_", "fork_leg_")):
        idx, y, w = (batch[name+k].detach() for k in ("index", "target", "weight"))
        table = (path_logits if dynamic and name == "fork_leg_" else logits).flatten(2)
        width = table.shape[-1]
        raw = table[idx // width, lane, idx % width].float()
        z = torch.where(w > 0, raw, 0.)
        loss = (F.binary_cross_entropy_with_logits(z, y.float(), reduction="none") * w).sum()
        p = z.detach().sigmoid()
        for key, v in dict(loss=loss.detach(), count=(w > 0).sum(), actual=(y*w).sum(),
                           pred=(p*w).sum(), brier=((p-y.float()).square()*w).sum()).items():
            scores[name+key] = v
        # Conditional concordance only within one matched leg trial. No
        # ranking gradients: learn an unweighted Bernoulli probability.
        rank = batch.get(name + "rank", w > 0)
        pos, neg = rank & y.bool(), rank & ~y.bool()
        pairs = pos[:, None] & neg[None, :] & (idx[:, None] != idx[None, :])
        scores_raw = torch.where(rank, raw.detach(), 0.)
        diff = scores_raw[:, None] - scores_raw[None, :]
        scores[name+"pairs"] = pairs.sum()
        scores[name+"correct"] = ((diff.sign()+1.) * .5 * pairs).sum()
        terms.append(FORK_WEIGHT * loss)
    return sum(terms), scores


class Collector:
    """One rotating anchor per rollout. The solver lives as long as the resident scene."""

    def __init__(self, env, *, path=False, foot_rank=False, v5_direct=False):
        if v5_direct and not (path and foot_rank):
            raise ValueError("Direct V5 requires the four-foot trajectory collector")
        self.foot_rank = foot_rank
        self.v5_direct = v5_direct
        from .fork_physics import ParallelPhysics
        self.path = path
        self.forecast = None
        self.centres = self.read_address = self.patch_address = None
        arms = len(PATH_ARMS) if path else len(ARMS)
        self.groups = min(env.num_envs, MAX_GROUPS * len(ARMS) // arms)
        self.physics = ParallelPhysics(env, self.groups, arms)

    def schedule(self, steps, control_steps, *, phase=None, sampled=None):
        if steps < TICKS + 6:
            raise ValueError("Parallel landing trials require at least 16 control steps")
        self.iteration = control_steps // steps
        span = steps - TICKS - 5
        rotation = (17*self.iteration) % span
        self.start = 6 + rotation
        if getattr(self, "v5_direct", False):
            from .rl_clock import DT, HZ, SLOW, path_phase
            if phase is None or sampled is None or phase.ndim != 1 or phase.shape != sampled.shape:
                raise ValueError("V5-Direct forks need the current student clocks and roles")
            # A clock-blind anchor misses most slow-swing trials, especially
            # after synchronized resets. Rotate the tie-break, keep ONE tape,
            # and use only clocks known before this rollout. The two diagonal
            # pairs differ by half a cycle. Resets/unloading are rechecked live.
            slots = 6 + (torch.arange(span, device=phase.device) + rotation) % span
            upcoming = phase.detach()[None] + (slots[:, None] + 1) * (HZ * DT)
            progress = (upcoming - .5 * (SLOW["duty"] - .5)).remainder(.5)
            usable = path_phase(progress) & ~sampled[None]
            self.start = int(slots[usable.sum(1).argmax()])
        self.tape = []
        self.applied = []
        self.clock_error = []

    @torch.no_grad()
    def _snapshot(self, env, previous):
        legs = env.legs
        eligible = early_swing(legs, previous["sole_surface_peak_n"])
        eligible &= (previous["valid"] & ~previous["done"] & ~previous["takeover"]
                     & ~previous["ppo_lane"])[:, None]
        # Sample with a private generator so physics, policy and DR streams stay untouched.
        rng = torch.Generator(device=eligible.device).manual_seed(51413 + self.iteration)
        if self.foot_rank:
            from .foot_rank import balanced_sources
            lane, self.leg, self.active = balanced_sources(eligible, rng, self.groups)
        else:
            score = torch.rand(eligible.shape, device=eligible.device, generator=rng) + 2.*eligible
            best, foot = score.max(-1)
            values, lane = torch.topk(best, self.groups)
            self.active = values >= 2.
            self.leg = foot[lane]
        self.lane = lane
        self.td = touchdown_tick(legs, TICKS)[lane, self.leg]
        self.previous = legs.feedback.previous_target[lane]
        self.delay = legs.feedback.cmd_ticks[lane]
        self.remaining = env.max_episode_length - env.episode_length_buf[lane]
        self.rear = torch.as_tensor(legs.rear_limit, device=lane.device).expand(env.num_envs)[lane]
        self.physics.snapshot(lane)

    @torch.no_grad()
    def _capture_queries(self, field):
        # Record what was actually queried, before IK/physics filtering. Count
        # each candidate once even if multiple slots or both heights are valid.
        self.centres = field._last_centres.detach()[self.lane, self.leg]
        self.read_address = field._last_addresses.detach()[self.lane, self.leg]
        self.patch_address = field._last_patch_addresses.detach()[self.lane, self.leg]
        tokens = field._last_map_read.detach().reshape(-1, 4, len(POINTS), 8)
        safety = tokens[self.lane, self.leg, :, 0]
        known = (safety >= 0.) & (safety <= 1.)
        if getattr(field, "trajectory_footholds", False):
            self.forecast = field._last_trajectory[self.lane, self.leg].clone()
            self.forecast[..., 3] *= known.repeat_interleave(2, dim=1)
        self.query_known = (known & self.active[:, None]).sum()
        self.query_total = self.active.sum() * len(POINTS)

    def step(self, stream, rows, tick, control_steps, beta):
        if not self.start <= tick < self.start + TICKS:
            return stream._step(control_steps + tick, beta)
        env = stream.env
        if tick == self.start:
            self._snapshot(env, rows[-1])
        legs = env.legs
        p, R = legs.state()[:2]
        base, rot = p[self.lane], R[self.lane]
        forces, applied = [], []
        if self.v5_direct:
            phase = legs.phase[self.lane] * math.tau
            expected_clock = torch.stack((phase.sin(), phase.cos()), dim=-1)
            legs._fork_capture = self.lane, forces, applied
        else:
            legs._fork_capture = self.lane, forces
        try:
            row = stream._step(control_steps + tick, beta)
        finally:
            legs._fork_capture = None
        if self.path and tick == self.start:
            self._capture_queries(stream.model.risk_field)
        if len(forces) != SUBSTEPS:
            raise RuntimeError("Missing applied wrench samples in T1 landing trial")
        if self.v5_direct:
            if len(applied) != SUBSTEPS:
                raise RuntimeError("Missing applied motor samples in V5 landing trial")
            self.applied.append(torch.stack(applied))
            self.clock_error.append((row["proprio"][self.lane, -2:] - expected_clock).abs().amax(-1))
        self.tape.append((legs.target[self.lane], base, rot, torch.stack(forces)))
        return row

    @torch.no_grad()
    def finish(self, env, batch, pose, physical):
        from t1.course import FINISH
        targets, base, rotation, xfrc = (torch.stack(x) for x in zip(*self.tape, strict=True))
        self.tape.clear()
        # Do not apply the next episode's commands to a terminated snapshot.
        anchor = slice(self.start, self.start + TICKS)
        keep = (_prefix(batch, anchor, self.lane) if self.path
                else _through_stop(batch["done"][anchor, self.lane]))
        tick = torch.arange(TICKS, device=targets.device)[:, None]
        idx = torch.where(keep, tick, 0).cummax(0).values
        g = torch.arange(self.groups, device=targets.device)
        commands = create(
            targets[idx, g], base[idx, g], rotation[idx, g], self.leg, env.legs.lo,
            env.legs.hi, self.delay, self.previous, touchdown=self.td, centres=self.centres,
            return_first=self.forecast is not None)
        ctrl, feasible, intended = commands[:3]
        if self.v5_direct:
            delay_ok, error = live_controls(ctrl, torch.stack(self.applied), keep)
            clock_error = torch.stack(self.clock_error)
            clock_ok = (~keep | (clock_error <= 1e-6)).all(0)
            checked = self.active & keep.any(0)
            physical.update(fork_ref_delay_mismatch=(checked & ~delay_ok).sum(),
                            fork_anchor_tick=targets.new_tensor(self.start),
                            fork_ref_clock_mismatch=(checked & ~clock_ok).sum(),
                            fork_ref_nonzero_delay=(checked & delay_ok & (self.delay > 0)).sum())
            for arm, arm_error in enumerate(error.unbind(-1)):
                physical[f"fork_ref{arm}_max_applied_error_rad"] = torch.where(
                    checked & torch.isfinite(arm_error), arm_error, 0.).amax()
            self.applied.clear()
            self.clock_error.clear()
            feasible &= (delay_ok & clock_ok)[:, None]
        xfrc = torch.where(keep[:, None, :, None, None], xfrc, 0.)
        feasible &= torch.isfinite(xfrc).all((0, 1, 3, 4))[:, None]
        trial = self.physics.run(ctrl, xfrc.nan_to_num(nan=0., posinf=0., neginf=0.))
        x, y, z = trial["base"].unbind(-1)
        trial["fault"] |= ~torch.isfinite(trial["base"]).all(-1) | ~torch.isfinite(trial["upright"])
        stop = ((z < .205) | (trial["upright"] < .62) | (y.abs() > env.legs.task.half_width - .14)
                | (x < self.rear[:, None]) | (x > FINISH + .22) | ((tick+1) >= self.remaining)[..., None])
        labels, stats = pack(batch, pose, self.start, self.lane, self.leg, self.active,
                             feasible, intended, trial, stop, read_address=self.read_address,
                             patch_address=self.patch_address, forecast=self.forecast,
                             first=commands[3] if self.forecast is not None else None,
                             foot_rank=self.foot_rank, direct=self.v5_direct)
        batch.update(labels)
        if self.path:
            stats.update(fork_query_known=self.query_known, fork_query_total=self.query_total)
        physical.update(stats)
