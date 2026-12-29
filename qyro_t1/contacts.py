"""Strict step guards and per-toy, per-episode contact accounting."""

import math

import torch

DEFAULT_LIMIT_N = 0.5


class LegToyPeaks:
    """Max single-contact force per leg in one control interval, in newtons.

    The solver reuses its by-body buffer after each physics tick. Keep our
    own maxima and reduce the three body groups only once, at the last tick.
    """

    def __init__(self):
        self._peak = None

    def observe_peaks(self, by_body):
        # contact_groups() packs foot/wheel, shank and upper limb as three
        # FL/FR/RL/RR quartets. The last channel belongs to the chassis.
        if by_body.ndim != 2 or by_body.shape[1] != 13:
            raise ValueError("Expected toy-contact peaks [N,13] by body")
        if self._peak is None:
            self._peak = by_body.clone()
        else:
            torch.maximum(self._peak, by_body, out=self._peak)

    def foot_peaks(self):
        """Only toy forces on FOOT bodies, before the step buffer is released."""
        if self._peak is None:
            raise RuntimeError("No toy force samples in this control interval")
        return self._peak[:, :4]

    def finish_step(self, *, include_body=False):
        """Optionally return the two wheel peaks and the peak across all 13 bodies."""
        if self._peak is None:
            raise RuntimeError("No toy force samples in this control interval")
        bodies, self._peak = self._peak, None
        peaks = bodies[:, :12].unflatten(-1, (3, 4)).amax(1)
        if include_body:
            # Slots 2/3 are RL/RR wheels. Rear knees and hips also contribute
            # to the leg forecast, but must never trigger the wheel penalty.
            return peaks, bodies[:, 2:4], bodies.amax(-1)
        return peaks


class ToyContacts:
    def __init__(self, n, device, limit_n):
        if not math.isfinite(limit_n) or limit_n < 0:
            raise ValueError("The toy force limit must be finite and nonnegative")
        self.n, self.limit_n = n, limit_n
        self.peak = torch.zeros(n, device=device)
        self.first = torch.zeros(n, dtype=torch.long, device=device)
        self.body = torch.full_like(self.first, -1)
        self.first_force = torch.zeros_like(self.peak)
        self.foot_hits = None

    def sample(self, substep, pairs, worlds, valid, force, *, episodes=None, toy_ids=None):
        # A single contact is a 3-D force, excluding torque. Do not sum against
        # other contacts or average a short impact over the five physics steps.
        a, b = pairs.unbind(-1)
        robot = torch.maximum(a, b)
        keep = valid & (torch.minimum(a, b) == -2) & (robot >= 0)
        index = worlds.long().clamp(0, self.n - 1) * 13 + robot.clamp_min(0)
        magnitudes = torch.where(keep, force.norm(dim=-1), 0.0)
        if episodes is not None:
            episodes.observe(worlds, toy_ids, magnitudes, self.limit_n)
        maximum = force.new_zeros(self.n * 13)
        maximum.scatter_reduce_(0, index, magnitudes, reduce="amax")
        self.observe_peaks(substep, maximum.view(self.n, 13), record_feet=episodes is not None)

    def observe_peaks(self, substep, by_body, *, record_feet):
        """Consume the maximum single toy contact per body in this physics tick."""
        if record_feet:
            foot_hits = by_body[:, :4] > self.limit_n
            self.foot_hits = foot_hits if self.foot_hits is None else self.foot_hits | foot_hits
        peak, body = by_body.max(dim=-1)
        crossed = (self.first == 0) & (peak > self.limit_n)
        self.first = torch.where(crossed, substep, self.first)
        self.first_force = torch.where(crossed, peak, self.first_force)
        self.body = torch.where(crossed, body, self.body)
        self.peak = torch.maximum(self.peak, peak)

    def terminate(self, reward, done, info):
        failed = self.first > 0
        # Contact has priority over goal. The same failure cost as falling is
        # applied once. A real done also stops the critic's return bootstrap.
        bonus = 10.0 * (failed & info["goal"]).float()
        penalty = 8.0 * (failed & ~(info["fall"] | info["outside"])).float()
        info.update(
            goal=info["goal"] & ~failed,
            toy_termination=failed,
            peak_toy_force_n=self.peak,
            first_toy_substep=self.first,
            first_toy_body=self.body,
            first_toy_force_n=self.first_force,
        )
        return reward - bonus - penalty, done | failed


class ToyEpisodes:
    """Track impacts for each (world, toy) with a 20 ms release debounce.

    A new event starts immediately on a threshold crossing. The same toy
    must stay at or below threshold for 20 ms before another event can start.
    The grace period contributes neither contact time nor impulse.

    Use one persistent instance per environment batch. A ToyContacts guard
    supplies the masked solver magnitudes each physics substep. begin_step()
    clears only the control-step counters. finish_step() snapshots them along
    with the episode totals before the manager can reset individual worlds.
    """

    def __init__(self, n, device, num_toys, dt):
        if num_toys < 0 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a nonnegative toy count and a positive physics timestep")
        self.n, self.num_toys, self.dt = n, num_toys, dt
        self.active_peak = torch.zeros((n, num_toys), device=device)
        self.release_ticks = math.ceil(0.020 / dt)
        self.quiet_ticks = torch.zeros_like(self.active_peak, dtype=torch.int32)
        self.seen = torch.zeros_like(self.active_peak, dtype=torch.bool)
        self.steps = torch.zeros(n, dtype=torch.long, device=device)
        self.events = torch.zeros_like(self.steps)
        self.contact_ticks = torch.zeros_like(self.steps)
        self.peak = torch.zeros(n, device=device)
        self.peak_sum = torch.zeros_like(self.peak)
        self.impulse = torch.zeros_like(self.peak)
        self.dx = torch.zeros_like(self.peak)
        self.begin_step()

    def reset(self, ids=None):
        ids = slice(None) if ids is None else ids
        for value in (
            self.active_peak, self.quiet_ticks, self.seen, self.steps, self.events,
            self.contact_ticks, self.peak, self.peak_sum, self.impulse, self.dx,
        ):
            value[ids] = 0

    def begin_step(self):
        self.new_events = torch.zeros_like(self.steps)
        self.ticks = torch.zeros_like(self.steps)
        self.peak_delta = torch.zeros_like(self.peak)
        self.severity_delta = torch.zeros_like(self.peak)
        self.step_impulse = torch.zeros_like(self.peak)

    def observe(self, worlds, toy_ids, magnitudes, limit_n):
        if not self.num_toys:
            return
        if toy_ids is None:
            raise ValueError("Episode accounting requires toy indices for the contact buffer")
        # Many points or robot bodies may contact one toy. Use the strongest
        # single contact on it, even when the geom order flips between ticks.
        valid = (worlds >= 0) & (worlds < self.n) & (toy_ids >= 0) & (toy_ids < self.num_toys)
        index = worlds.long() * self.num_toys + toy_ids.long()
        force = torch.zeros_like(self.active_peak)
        force.view(-1).scatter_reduce_(
            0, index.clamp(0, force.numel() - 1),
            torch.where(valid & (magnitudes > limit_n), magnitudes, 0.0), reduce="amax",
        )
        self.observe_peaks(force)

    def observe_peaks(self, force):
        """Consume thresholded per-toy maxima, including a zero for each quiet tick."""
        if not self.num_toys:
            return
        hit = force > 0
        self.new_events += (hit & (self.active_peak == 0)).sum(-1)
        self.seen |= hit
        # Time is wall time with any toy contact. Impulse is a scalar proxy,
        # integrating the per-toy maxima, not a vector resultant on the body.
        self.ticks += hit.any(-1)
        self.step_impulse += force.sum(-1) * self.dt
        self.peak = torch.maximum(self.peak, force.amax(-1))
        # Pay only for increases in the running event peak. The increments
        # telescope across control steps to peak and log1p(peak / 20 N).
        delta = (force - self.active_peak).clamp_min(0)
        self.peak_delta += delta.sum(-1)
        self.severity_delta += torch.log1p(delta / (20.0 + self.active_peak)).sum(-1)
        self.quiet_ticks = torch.where(hit, 0, self.quiet_ticks + 1)
        self.active_peak = torch.maximum(self.active_peak, force).masked_fill_(
            self.quiet_ticks >= self.release_ticks, 0.0
        )

    def finish_step(self, dx):
        """Return per-world metrics and toy identity masks, safe across autoreset."""
        self.steps += 1
        self.events += self.new_events
        self.contact_ticks += self.ticks
        self.peak_sum += self.peak_delta
        self.impulse += self.step_impulse
        self.dx += dx
        return dict(
            toy_events=self.new_events,
            toy_contact_s=self.ticks * self.dt,
            toy_event_peak_delta_n=self.peak_delta,
            toy_event_severity_delta=self.severity_delta,
            toy_impulse_ns=self.step_impulse,
            episode_steps=self.steps.clone(),
            episode_dx_m=self.dx.clone(),
            episode_toy_events=self.events.clone(),
            episode_unique_toys=self.seen.sum(-1),
            episode_toy_mask=self.seen.clone(),
            episode_toy_contact_s=self.contact_ticks * self.dt,
            episode_peak_toy_force_n=self.peak.clone(),
            episode_mean_event_peak_n=self.peak_sum / self.events.clamp_min(1),
            episode_toy_impulse_ns=self.impulse.clone(),
        )
