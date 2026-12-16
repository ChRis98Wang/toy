"""Shared PLANC transition logic. All poses use the world axes relative to each environment.

Call obs after reset, then begin(action), substep(...) ten times, finish(state).
A contact sample represents 2 ms of *solver reaction in N*, not impulse. The
adapter supplies pose and contact data. This module never imports a simulator.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import math
from time import perf_counter

import torch

from .foothold import safe_landing
from .model import DT as PHYS_DT, SUBSTEPS
from .reference import radii, rotate
from .rewards import CLF, CONFIG, clearance_cost, task_reward

DIMS = {"student_a": 131, "student_b": 151, "teacher": 187, "critic": 187}


class Profiler:
    """Optional per-stage timing. Flush only at the end of a measurement block."""
    def __init__(self, device):
        self.device = torch.device(device)
        self.enabled = False
        self.data = {}

    def section(self, key):
        return self._measure(key) if self.enabled else nullcontext()

    @contextmanager
    def _measure(self, key):
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(stream)
            yield
            b.record(stream)
            event = a, b
        else:
            start = perf_counter()
            yield
            event = 1e3 * (perf_counter() - start)
        self.data.setdefault(key + "_ms", []).append(event)

    def flush(self):
        cuda = self.device.type == "cuda"
        if cuda and self.data:
            torch.cuda.synchronize(self.device)
        stats = {k: sum(a.elapsed_time(b) for a, b in items) if cuda else sum(items)
                 for k, items in self.data.items()}
        self.data.clear()
        return stats


def yaw_of(s):
    return torch.atan2(s["R"][:, 1, 0], s["R"][:, 0, 0])


def local_height(base, yaw, toys, grid):
    """Conservative cell maxima, 9x9, 8 x 6 cm cells. Include narrow toys."""
    n = len(base)
    if not toys.shape[1]:
        return base.new_zeros(n, len(grid))
    pts = rotate(grid.expand(n, -1, -1), yaw) + base[:, None]
    # World-axis bounding box of each yaw-aligned pixel.
    c, sn = yaw.cos().abs()[:, None, None], yaw.sin().abs()[:, None, None]
    hx, hy = .04 * c + .03 * sn, .04 * sn + .03 * c
    span = max(1, 2_000_000 // (len(grid) * toys.shape[1]))
    maxima = []
    for i in range(0, n, span):
        sl = slice(i, i + span)
        x, y, rx, ry, h, kind = toys[sl, None].unbind(-1)
        dx = (pts[sl, :, 0, None] - x).abs() - hx[sl]
        dy = (pts[sl, :, 1, None] - y).abs() - hy[sl]
        hit = ((kind == 1) & (dx <= rx) & (dy <= ry)) | (
            (kind == 2) & (dx.relu().square() + dy.relu().square() <= rx.square()))
        maxima.append(torch.where(hit, h, 0.).amax(-1))
    return torch.cat(maxima)


def obs_groups(s, speed, previous, height, contact, planner, noise=0.):
    """Build student A first. Only the explicit 20D target extension enters B."""
    R = s["R"]
    yaw = yaw_of(s)
    cmd = torch.zeros_like(s["v"])
    cmd[:, 0] = speed
    v = (s["v"][:, None] @ R).squeeze(1)
    omega = (s["omega"][:, None] @ R).squeeze(1)
    # Wheel angle has no absolute reference. Retain both passive rates in qd.
    q = torch.cat((s["q"][:, :9], s["q"][:, 10:13]), -1)
    proprio = torch.cat((v, .25 * omega, -R[:, 2], q, .05 * s["qd"]), -1)
    clean = torch.cat((cmd, proprio, previous, 5. * height), -1)
    if noise > 0:
        student = torch.cat((cmd, proprio + noise * torch.randn_like(proprio), previous,
                             5. * height + noise * torch.randn_like(height)), -1)
    else:
        student = clean
    valid = planner.valid
    goals = rotate(planner.goal_w - s["base"][:, None], -yaw)
    remaining = ((planner.t_td - planner.time[:, None]) / .30).clamp(0., 1.)
    targets = torch.cat((goals, remaining[..., None], valid[..., None].float()), -1)
    targets = targets.masked_fill(~valid[..., None], 0.).flatten(1)
    p, dp, com, dc = planner.references()
    phase = planner.phase * (2. * math.pi)
    ref = torch.cat((rotate(p - s["feet"], -yaw).flatten(1),
                     rotate(dp, -yaw).flatten(1),
                     rotate(com - s["rom"][:, :3], -yaw), rotate(dc, -yaw)), -1)
    teacher = torch.cat((clean, targets, phase.sin()[:, None], phase.cos()[:, None],
                         contact.float(), ref), -1)
    return {"student_a": student, "student_b": torch.cat((student, targets), -1),
            "teacher": teacher, "critic": teacher}


class Runtime:
    """Batched reference clock, contact accounting, observation views and CLF rewards."""
    def __init__(self, n, device, toys, *, speed=.20, strict=True, noise=0., planner=None):
        if planner is None:
            from .plan import Planner
            planner = Planner(n, device)
        self.n, self.device, self.planner = n, torch.device(device), planner
        self.profiler = Profiler(device)
        planner.profiler = self.profiler
        self.clf = CLF(n, device)
        self.strict, self.noise = strict, noise
        self.toys = toys.to(self.device, dtype=torch.float32).expand(n, -1, 6)
        self.speed = torch.as_tensor(speed, device=device, dtype=torch.float32).expand(n).clone()
        self.cruise = self.speed.clone()
        self.start_stop = False
        self.previous = self.toys.new_zeros((n, 12))
        self.contact = torch.ones(n, 4, device=device, dtype=torch.bool)
        x, y = torch.meshgrid(torch.linspace(-.27, .37, 9, device=device),
                              torch.linspace(-.24, .24, 9, device=device), indexing="ij")
        self.grid = torch.stack((x, y, torch.zeros_like(x)), -1).reshape(-1, 3)
        self.floor_n = self.previous.new_empty(n, SUBSTEPS, 4)
        self.foot_hit = torch.empty_like(self.floor_n, dtype=torch.bool)
        self.struck = torch.zeros_like(self.contact)
        self.sample_peak = self.previous.new_empty(n, SUBSTEPS)
        self.peak_pair = torch.empty_like(self.sample_peak, dtype=torch.long)
        self.toy_hit = torch.empty(n, SUBSTEPS, self.toys.shape[1], device=device, dtype=torch.bool)
        self.soles = self.previous.new_empty(n, SUBSTEPS, 4, 3)
        self.pressure = torch.empty_like(self.soles)
        self.axes = torch.empty_like(self.soles)
        self.radii = radii(self.soles)
        self.debounce = round(CONFIG["debounce_s"] / PHYS_DT)
        if self.debounce != SUBSTEPS:
            raise ValueError("Event counting assumes a one-control-step debounce window")
        self.quiet = torch.full((n, self.toys.shape[1]), SUBSTEPS, dtype=torch.long, device=device)
        self.ticks = torch.zeros(n, dtype=torch.long, device=device)
        self.totals = {key: torch.zeros_like(self.ticks) for key in ("events", "first_body", "first_toy")}
        self.totals.update({key: self.previous.new_zeros(n) for key in
                            ("peak_n", "first_time_s", "first_force_n", "contact_s")})
        self.last = {}
        self._running = False
        self.reset(slice(None))

    @torch.no_grad()
    def reset(self, ids, phase=0.):
        if ids is None or isinstance(ids, slice):
            ids = torch.arange(self.n, device=self.device)[slice(None) if ids is None else ids]
        self.planner.reset(ids, phase=phase)
        self.clf.reset(ids)
        self.previous[ids] = 0.
        self.contact[ids] = True
        self.struck[ids] = False
        self.ticks[ids] = 0
        self.quiet[ids] = SUBSTEPS
        for key, value in self.totals.items():
            value[ids] = -1 if key in ("first_body", "first_toy", "first_time_s") else 0
        self._groups, self._prepared = None, False

    def _prepare(self, s):
        if self._prepared:
            return
        if self.start_stop:
            # Local clock: accelerate over 0.4 s, brake from 3.6 s, hold
            # for half a second, then resume. Never rewrite a swing target.
            t = self.ticks * (SUBSTEPS * PHYS_DT)
            ramp = torch.minimum(t / .4, torch.maximum((4.-t)/.4, (t-4.5)/.4)).clamp(0., 1.)
            self.speed = self.cruise * ramp
        with self.profiler.section("plan"):
            self.planner.prepare(s["base"], yaw_of(s), s["feet"], self.toys,
                                 self.speed, s["rom"], s["geometry"])
        self._base_x = s["base"][:, 0].clone()
        self._prepared = True

    @torch.no_grad()
    def obs(self, state, view):
        self._prepare(state)
        if self._groups is None:
            with self.profiler.section("observe"):
                h = local_height(state["base"], yaw_of(state), self.toys, self.grid)
                self._groups = obs_groups(state, self.speed, self.previous, h, self.contact,
                                          self.planner, self.noise)
        return self._groups[{"A": "student_a", "B": "student_b"}.get(view, view)]

    @torch.no_grad()
    def begin(self, action):
        if not self._prepared or self._running:
            raise RuntimeError("Call obs before begin, and finish the preceding control step.")
        self._running = True
        self._i = 0
        self._has_axes = True
        self.action = action.clone()

    @torch.no_grad()
    def substep(self, floor_fz, toy_force, foot_position, pressure_center=None, foot_axis=None):
        """Record sole proxies (centre minus radius), optional pressure centres and axes.

        toy_force [B,body,toy] is the per-pair maximum individual force magnitude
        with the first four bodies in FL, FR, RL, RR order.
        """
        if not self._running or self._i >= SUBSTEPS:
            raise RuntimeError("Expected one solver sample at each of ten substeps")
        i = self._i
        with self.profiler.section("contact"):
            self.floor_n[:, i].copy_(floor_fz)
            self.soles[:, i].copy_(foot_position)
            if pressure_center is None:
                self.pressure[:, i].fill_(torch.nan)
            else:
                self.pressure[:, i].copy_(pressure_center)
            if foot_axis is not None:
                self.axes[:, i].copy_(foot_axis)
            else:
                self._has_axes = False
            if self.toys.shape[1]:
                self.foot_hit[:, i].copy_(toy_force[:, :4].amax(-1) > CONFIG["toy_n"])
                self.toy_hit[:, i].copy_(toy_force.amax(1) > CONFIG["toy_n"])
                torch.max(toy_force.flatten(1), 1, out=(self.sample_peak[:, i], self.peak_pair[:, i]))
        self._i += 1

    def _collisions(self):
        """Reduce all ten independent solver samples together, preserving the first hit."""
        count = self.toys.shape[1]
        if not count:
            self.foot_hit.zero_()
            return self.previous.new_zeros(self.n), self.previous.new_zeros(self.n)
        totals = self.totals
        # A toy can begin at most one new event in ten samples. The number of
        # quiet samples between its last and next hit includes both windows.
        seen, leading = self.toy_hit.max(1)
        events = (seen & (leading + self.quiet >= self.debounce)).sum(-1)
        trailing = self.toy_hit.flip(1).max(1).indices
        self.quiet = trailing.masked_fill_(~seen, SUBSTEPS)
        hit = self.sample_peak > CONFIG["toy_n"]
        collision, index = hit.max(1)
        first = collision & (totals["first_body"] < 0)
        force = self.sample_peak.gather(1, index[:, None]).squeeze(1)
        pair = self.peak_pair.gather(1, index[:, None]).squeeze(1)
        values = dict(first_body=pair // count, first_toy=pair % count,
                      first_time_s=(self.ticks * SUBSTEPS + index + 1) * PHYS_DT, first_force_n=force)
        for key, value in values.items():
            totals[key] = torch.where(first, value, totals[key])
        peak = self.sample_peak.amax(1)
        duration = hit.sum(1) * PHYS_DT
        totals["events"] += events
        totals["peak_n"] = torch.maximum(totals["peak_n"], peak)
        totals["contact_s"] += duration
        penalty = (events.float() + CONFIG["peak_weight"] * peak.clamp_max(CONFIG["peak_clip_n"]) * collision
                   + CONFIG["duration_weight"] * duration)
        return peak, penalty

    @torch.no_grad()
    def finish(self, state):
        if not self._running or self._i != SUBSTEPS:
            raise RuntimeError("Incomplete 500 Hz contact trace")
        self._running = False
        self._groups = None
        self._prepared = False
        p = self.planner
        with self.profiler.section("contact"):
            peak, penalty = self._collisions()
            collision = peak > CONFIG["toy_n"]
        with self.profiler.section("reward"):
            ids, valid = p.plan_id.clone(), p.valid.clone()
            goal_w = p.goal_w.clone()
            blocked = p.blocked.clone()
            t0 = p.time[:, None] - p.t_td
            refs = p.references(after=True)
            old_x = self._base_x
            floor = self.floor_n >= CONFIG["floor_n"]
            switched = (floor[:, 0] != self.contact) | (floor[:, 1:] != floor[:, :-1]).any(1)
            self.contact = floor[:, -1].clone()
            tracking = self.clf.step(state, refs, valid, ids, self.contact, switched)
            event = p.step(self.floor_n, self.foot_hit)
            td, missed, sub = event["touchdown"], event["missed"], event["touchdown_substep"]
            index = sub.long().clamp_min(0)[:, None, :, None].expand(-1, 1, -1, 3)
            sole = self.soles.gather(1, index).squeeze(1)
            pressure = self.pressure.gather(1, index).squeeze(1).masked_fill(~td[..., None], torch.nan)
            axle = self.axes.gather(1, index).squeeze(1) if self._has_axes else state.get("foot_axis")
            safe = td & safe_landing(sole, yaw_of(state), self.toys, axle=axle)
            measured = td & pressure.isfinite().all(-1)
            center = sole.clone()
            center[..., 2] += self.radii
            center.masked_fill_(~td[..., None], torch.nan)
            err = (pressure[..., :2] - goal_w[..., :2]).norm(dim=-1).masked_fill(~measured, torch.nan)
            center_err = (center[..., :2] - goal_w[..., :2]).norm(dim=-1)
            timing = (t0 + (sub + 1) * PHYS_DT).masked_fill(~td, torch.nan)
            self.ticks += 1
            # In continue-on-contact mode, a strike earlier in this swing
            # must still suppress its touchdown bonus after forces return to zero.
            struck = self.struck | collision[:, None]
            self.struck = struck & p.valid
            base = state["base"]
            fall = (base[:, 2] < .205) | (state["R"][:, 2, 2] < .62)
            outside = (base[:, 1].abs() > .41) | (base[:, 0] < -.30)
            fail = fall | outside | blocked | (collision & self.strict)
            goal = (base[:, 0] > 3.12) & ~fail
        # The next policy input sees the newly committed pair. Terminate a
        # blocked plan on this transition, before requesting a control action.
        applied_speed = self.speed
        self._prepare(state)
        with self.profiler.section("reward"):
            blocked |= p.blocked & ~(fail | goal)
            fail |= blocked
            eligible = safe & ~struck & ~fail[:, None]
            score, terms = task_reward(
                state, tracking=tracking, speed=applied_speed, delta_x=base[:, 0] - old_x,
                contact=self.contact, landing=eligible, err=torch.where(measured, err, center_err),
                missed=missed, penalty=penalty, clearance=clearance_cost(state, self.toys),
                action=self.action, previous=self.previous, goal=goal, fail=fail)
            self.previous = self.action
            self.last = dict(reward=score, fail=fail, goal=goal, blocked=blocked, fall=fall, outside=outside,
                             collision=collision, x_m=base[:, 0].clone(), plan_id=ids, valid=valid,
                             touchdown=td, touchdown_substep=sub, missed=missed, measured=measured, safe=safe,
                             center_w=center, pressure_w=pressure, goal_w=goal_w, error_m=err,
                             center_error_m=center_err, time_error_s=timing, step_peak_n=peak,
                             **{k: v.clone() for k, v in self.totals.items()}, **terms)
        return self.last
