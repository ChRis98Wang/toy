"""Shared simulator and imagined T1 objective. Sole order is FL FR RL RR."""

import math

import torch

from . import contact_geometry, gait_cost, robot, world_reference
from .foothold_safety import footprint_safe
from . import wheel_dynamics
from .wheel_geometry import WheelGeometry
from .course import FINISH, course_half_width, fields, footprint_parts, layout
from .eth.field import GeometryField
from .eth.rotations import yaw_mat
from .eth.terrain import TerrainFeatures
from .foot_scan import FOOT_SCAN_AXIS, LEGACY_AXIS
from .gait import Cat, PrecisionTrot, SmoothCat, Trot
from .compile_utils import compile_cuda
from .sim import DT
from .precision import LandingClearance
from .waypoints import GOAL_X, FAN_FOV_DEG, FINISH_LEAD_M


DEFAULT_REWARD = "stable-progress"
REWARD_PROFILES = ("legacy", "launch-stability", DEFAULT_REWARD)


def launch_stability_delta(p0, p, R, w, motion):
    """Penalize unstable launch and discount only forward reward on poor posture.

    Uses pose/velocity already present in real and imagined state; no new policy
    inputs, termination gates, clocks, or collision semantics. The initial
    course segment is spatial, not an episode-age proxy for mixed resets.
    """
    launch = ((0.55 - p0[..., 0]) / 0.20).clamp(0.0, 1.0)
    tilt = ((math.cos(math.radians(12)) - R[..., 2, 2]) / 0.18).clamp(0.0, 1.0)
    low = ((0.30 - p[..., 2]) / 0.09).clamp(0.0, 1.0)
    tumble = ((w[..., :2].norm(dim=-1) - 1.2) / 3.0).clamp(0.0, 1.0)
    forward_reward = 1.4 * motion + 2.0 * (p[..., 0] - p0[..., 0]).clamp_min(0.0)
    return -launch * (
        2.4 * tilt + 2.0 * low + 0.5 * tumble + torch.maximum(tilt, low) * forward_reward
    )


def stable_progress(dx, p, R, w, speed, failed):
    """Reward upright survival and signed course progress in real and imagined steps."""
    # A binary survival bonus alone has no direct gradient through imagination.
    stability = torch.exp(
        -(1.0 - R[..., 2, 2]).clamp_min(0.0) / 0.08
        - ((p[..., 2] - 0.38) / 0.085).square()
        - w[..., :2].square().sum(-1) / 2.5**2
    )
    survival = 0.5 * stability
    # At 0.20 m/s one control step is 4 mm. There is no extra credit for
    # lunging. Do not attenuate reverse travel with tilt (rocking exploit).
    fraction = ((dx / (speed * DT)).clamp_max(1.0) if torch.is_tensor(speed) or speed > 0
                else torch.zeros_like(dx))
    progress = 1.5 * torch.where(fraction > 0, stability * fraction, fraction)
    return survival.masked_fill(failed, 0.0), progress.masked_fill(failed, 0.0)


def deadline_delta(x0, x1, remaining, failed):
    """Signed reduction of bounded finish-line lag across one control interval.

    Budget 0.19 m/s of net X (allow some turning at the 0.20 m/s gait).
    Potential differences telescope. A failed exit pays the worst possible
    final deficit, so truncating a late trajectory cannot erase its debt.
    """
    before = (GOAL_X - x0 - .19 * remaining).relu()
    after = (GOAL_X - x1 - .19 * (remaining - DT).clamp_min(0.)).relu()
    a, b = before.square(), after.square()
    potential = a / (a + .20 ** 2)
    terminal = torch.where(failed, 1., b / (b + .20 ** 2))
    return potential - terminal, after


class ToyFootprint:
    """Exact XY projections of the collision geoms used by MJCF."""

    def __init__(self, toys, device):
        toys = list(footprint_parts(toys))
        self.center = torch.tensor([(t.x, t.y) for t in toys], device=device).reshape(-1, 2)
        self.size = torch.tensor([(t.a, t.b) for t in toys], device=device).reshape(-1, 2)
        self.box = torch.tensor([t.kind == "box" for t in toys], device=device, dtype=torch.bool)
        angles = [getattr(t, "yaw", 0.) if t.kind == "box" else 0. for t in toys]
        self.orientation = None
        if any(angles):
            self.orientation = torch.tensor([(math.cos(a), math.sin(a)) for a in angles], device=device)

    def contains(self, xy):
        occupied = ~torch.isfinite(xy).all(-1)
        # One micrometre avoids misclassifying a boundary after float32 transforms.
        # This is only numerical tolerance, not a foot-radius buffer.
        tolerance = 1e-6
        for start in range(0, len(self.center), 16):
            i = slice(start, start + 16)
            delta = xy.unsqueeze(-2) - self.center[i]
            if self.orientation is not None:
                c, s = self.orientation[i].unbind(-1)
                x, y = delta.unbind(-1)
                delta = torch.stack((c * x + s * y, c * y - s * x), -1)
            box = (delta.abs() <= self.size[i] + tolerance).all(-1)
            circle = delta.square().sum(-1) <= (self.size[i, 0] + tolerance).square()
            occupied = occupied | torch.where(self.box[i], box, circle).any(-1)
        return occupied


class Task:
    def __init__(
        self, device="cpu", seed=7, toys=112, frequency=None, duty=None, speed=None, lift=None,
        *, dr_profile="off", waypoint_mode="straight", reward_profile=DEFAULT_REWARD, gait="trot",
        finish_lead_m=FINISH_LEAD_M, fan_fov_deg=FAN_FOV_DEG, toy_shapes="classic", adaptive_speed=False,
        teacher_v2=False,
    ):
        if reward_profile not in REWARD_PROFILES:
            raise ValueError(f"Unknown reward profile: {reward_profile}")
        self.reward_profile = reward_profile
        # Unscheduled evaluations retain the full objective.
        self.schedule = gait_cost.TrainingSchedule()
        self.risk_feedback = True
        self.event_weight = 2.5
        self.deadline_weight = 0.
        self.hard_hit_weight = 0.
        self.hard_hit_model = "gap"
        self.precision_weight = 0.
        self.contact_cost_scale = 0.0  # Opt in via the continuing contact curriculum.
        self.waypoint_mode = waypoint_mode
        self.finish_lead_m = finish_lead_m
        self.fan_fov_deg = fan_fov_deg
        self.half_width = course_half_width(waypoint_mode)
        self.toy_shapes = toy_shapes
        self.teacher_v2 = teacher_v2
        self.toys = layout(seed, toys, dr_profile, self.half_width, toy_shapes)
        self.adaptive_speed = adaptive_speed
        self.toy_footprint = ToyFootprint(self.toys, device)
        gaits = {"trot": Trot, "cat": Cat, "cat-smooth": SmoothCat, "trot-precision": PrecisionTrot}
        self.smooth = gait in ("cat-smooth", "trot-precision")
        if gait not in gaits:
            raise ValueError(f"Unknown gait: {gait}")
        self.gait = gaits[gait](device, frequency, duty, speed, lift)
        self.hm, self.field = fields(self.toys, device, half_width=self.half_width)
        # Keep normal ground support out of the swing-path proximity cost.
        # Height samples are a proxy only. Strict termination still uses MuJoCo forces.
        self.toy_field = GeometryField(
            self.hm.h.masked_fill(self.hm.h == 0, -1.0), (self.hm.ox, self.hm.oy), self.hm.res, window=5
        ) if self.toys else None
        self.features = TerrainFeatures(self.hm, device)
        names = [leg + "_" + kind for kind in ("shank", "thigh") for leg in ("LF", "RF", "LH", "RH")]
        self.features.add_contacts(
            self.field,
            torch.tensor(robot.BODY_RADII, device=device),
            names + ["base"],
            "shank:tolerated,thigh:forbidden",
        )
        self.wheel_kd = .5
        inertia, friction, mu_bounds = wheel_dynamics.axle_properties(with_material=True)
        self.axle_inertia = self.hm.h.new_tensor(inertia)
        self.wheel_mu = self.hm.h.new_tensor(friction)
        self.wheel_strip = self.features._rect((-.1, .1, 9), (-.015, .015, 3), device)
        self.wheel_geometry = WheelGeometry(self.toys, device, mu_bounds=mu_bounds)
        self.wm_dim = self.features.wm_dim + wheel_dynamics.FEATURES
        self.joint_mask = torch.zeros(13, 14, device=device)
        for i, j in enumerate((0, 3, 6, 10)):
            self.joint_mask[i, j : j + (3 if i < 2 else 4)] = 1
            self.joint_mask[i + 4, j : j + 3] = 1
            self.joint_mask[i + 8, j : j + 2] = 1
        self.home = torch.tensor(robot.QPOS0[7:], device=device, dtype=torch.float32)
        self.scale = torch.tensor([0.20, 0.28, 0.32] * 4, device=device)
        self.patch = self.features._rect(FOOT_SCAN_AXIS, FOOT_SCAN_AXIS, device)
        # Only old checkpoints may select the original grid at inference.
        self.legacy_patch = self.features._rect(LEGACY_AXIS, LEGACY_AXIS, device)
        self.nominal = torch.tensor(
            [[0.18, 0.16615], [0.18, -0.16615], [-0.18, 0.134065], [-0.18, -0.134365]], device=device
        )
        self.nominal[:, 0] += self.gait.center + 0.5 * self.gait.stride
        if isinstance(self.gait, (Cat, PrecisionTrot)):
            # Each leg lands at a different point in the lateral weight shift.
            # Use that leg's FK once so guidance and reward share the same origin.
            phase = self.gait.touchdown_phases()
            q = self.home.repeat(4, 1)
            q[:, robot.ACTUATED_INDICES] = self.gait.reference(phase)
            soles = robot.feet(q.new_zeros(3), torch.eye(3, device=device), q)
            idx = torch.arange(4, device=device)
            self.nominal = soles[idx, idx, :2]
        # Measure simultaneous pair widths. In cat gait the nominal touchdown
        # positions include lateral weight shifts at four different instants.
        neutral = robot.feet(self.home.new_zeros(3), torch.eye(3, device=device), torch.zeros_like(self.home))
        self.envelope = gait_cost.GaitEnvelope(self.gait, self.nominal, neutral[:, 1])
        self.footprint = self.features.foot_grid[None].expand(4, -1, -1).clone()
        self.footprint[:2] *= 0.72
        self.footprint[2:, :, 0] *= 1.8
        self.footprint[2:, :, 1] *= 0.6
        # Use the same 49 candidates for footprint checks and landing IK.
        self.candidates = self.features._rect((-0.09, 0.09, 7), (-0.075, 0.075, 7), device)

        self.landing_clearance = LandingClearance(self) if self.smooth else None

    def advance(self, phase):
        return (phase + DT * self.gait.hz) % 1.0

    def targets(self, phase, action):
        return self.gait.reference(phase) + self.scale * action

    def feet(self, S):
        return robot.feet(S[0], S[1], S[4])

    def wm_inputs(self, S):
        p, R, _, _, q, _ = S
        fp, cp, org, ax = robot.kinematics(p, R, q)
        tf, _, _, _, _, geo = self.features.wm_features(p, R, fp, cp)
        extra, wheel = wheel_dynamics.wheel_inputs(self, S, fp, org, ax, yaw_mat(R))
        # Replace both old sphere slots. The other 11 contacts keep their order.
        return torch.cat((tf, extra), -1), dict(geo, org=org, ax=ax, wheel=wheel)

    def terrain(self, S):
        return self.wm_inputs(S)[0]

    def critic_scan(self, S):
        return self.features.critic_scan(S[0], S[1])

    def waypoint(self, S, remaining=None, route=None):
        """ETH yaw-frame displacement, heading sin/cos and remaining episode seconds."""
        p, R = S[:2]
        yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
        c, s = yaw.cos(), yaw.sin()
        if route is None:
            dx, dy = FINISH + 0.22 - p[..., 0], -p[..., 1]
            sin_error, cos_error = -s, c
        else:
            dx, dy = (route[..., :2] - p[..., :2]).unbind(-1)
            error = route[..., 2] - yaw
            sin_error, cos_error = error.sin(), error.cos()
        gain = (5.0 / (dx.square() + dy.square() + 1e-8).sqrt()).clamp_max(1.)
        # Offline single-state probes start at t=0.
        if remaining is None:
            remaining = torch.full_like(yaw, 18.)
        return torch.stack(((dx * c + dy * s) * gain, (dy * c - dx * s) * gain,
                            sin_error, cos_error, remaining.clamp_min(0.).expand_as(yaw)), -1)

    def proprio(self, S, prev, phase, remaining=None, route=None, *, legacy=False):
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        angle = phase * (2 * math.pi)
        if legacy:
            cmd = torch.stack((self.gait.speed - v[..., 0], -p[..., 1], -R[..., 1, 0]), -1)
        else:
            cmd = self.waypoint(S, remaining, route=route)
        # No commands to the wheels. Wrap absolute travel angles for proprioception.
        dq = q - self.home
        return torch.cat(
            (
                (Rt @ v[..., None]).squeeze(-1),
                0.2 * (Rt @ w[..., None]).squeeze(-1),
                -R[..., 2, :],
                dq.sin(),
                0.05 * qd,
                prev,
                angle.sin()[..., None],
                angle.cos()[..., None],
                cmd,
            ),
            -1,
        )

    def scan(self, S, offsets, *, patch=None):
        # Four yaw-aligned FPM scans, as in tgi_anymal/mdp/interface.py.
        p, R = S[:2]
        xy = self.feet(S)[..., :2] + offsets
        patch = self.patch if patch is None else patch
        pts = xy.unsqueeze(-2) + (patch @ yaw_mat(R)[..., :2, :2].transpose(-1, -2)).unsqueeze(-3)
        h = self.hm.query(pts)
        return (p[..., 2, None, None] - h - 0.4).clamp(-1.0, 1.0).flatten(-2)

    @torch.no_grad()
    def safe_target(self, p, R, lead=None):
        rot = yaw_mat(R)[..., :2, :2].transpose(-1, -2)
        nominal = p[..., None, :2] + self.nominal @ rot
        if lead is not None:
            nominal = nominal + lead[..., None] * rot[..., None, 0, :]
        candidates = nominal.unsqueeze(-2) + (self.candidates @ rot).unsqueeze(-3)
        # Choose near the nominal reach, strongly preferring flat free space.
        score = self.hm.query_support(candidates) - 28 * self.candidates.square().sum(-1)
        if self.smooth and self.landing_clearance.field is not None:
            # Prefer a margin around a legal target, including both ends of a rear wheel.
            clearance = self.landing_clearance.field.query(candidates)
            rear = candidates[..., 2:, :, :]
            along = 0.055 * rot[..., None, None, 0, :]
            rim = torch.minimum(self.landing_clearance.field.query(rear + along), self.landing_clearance.field.query(rear - along))
            if self.landing_clearance.hub_field is not None:
                # Express the housing margin on the tire's centre-line scale.
                rim = torch.minimum(rim, self.landing_clearance.hub_gap(rear, rot) + .018)
            clearance[..., 2:, :] = torch.minimum(clearance[..., 2:, :], rim)
            score = score - 1.5 * ((0.036 - clearance) / 0.036).clamp(0., 1.)
        # Prefer natural width among legal footholds, never veto evasive offsets.
        score = score - self.envelope.candidate_cost(self.candidates)
        legal = footprint_safe(self, candidates, R)
        # Remove the predicted base translation separately for each leg.
        relative = candidates
        if lead is not None:
            relative = candidates - lead[..., None, None] * rot[..., None, None, 0, :]
        legal &= world_reference.reachable(relative, p, R)
        valid = legal.any(-1)
        i = score.masked_fill(~legal, -torch.inf).argmax(-1, keepdim=True)
        selected = candidates.gather(-2, i[..., None].expand(*i.shape, 2)).squeeze(-2)
        # NaN is deliberately invalid, not an arbitrary candidate or world origin.
        return selected.masked_fill(~valid[..., None], float("nan")), valid

    @torch.no_grad()
    def pace(self, p, R, alignment):
        """Along-track setpoint from the current pose, before selecting or scoring a foot.

        No route search. Estimate clearance at the four nominal touchdown
        outlines at cruise. Never use the resulting state to lower its own
        reward target. The phase clock remains fixed for student deployment.
        """
        cap = self.gait.speed
        turn = ((alignment - .5) / .45).clamp(0., 1.)
        heading = yaw_mat(R)[..., :2, :2].transpose(-1, -2)
        xy = p[..., None, :2] + self.nominal @ heading
        travel = cap * (1. - self.gait.duty) / self.gait.hz
        preview = xy + travel * heading[..., None, 0, :]
        gap = self.landing_clearance.gap(preview, R).amin(-1)
        room = ((gap - .005) / .050).clamp(0., 1.)
        return cap * (.5 + .5 * torch.minimum(turn, room))

    def commanded_speed(self, p, R, route):
        if not self.adaptive_speed:
            return None
        if route is None or not self.smooth:
            raise ValueError("Adaptive pace requires a precision gait and a fan route")
        yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
        return self.pace(p, R, (route[..., 2] - yaw).cos())

    def aim(self, p, R, phase, held=None, *, pace=None):
        """World XY and validity. Keep one choice through swing and the touchdown lag."""
        u, swing, fresh, keep = world_reference.timing(self, phase)
        remaining = (swing - u).clamp_min(0.)
        speed = self.gait.speed if pace is None else pace[..., None]
        lead = torch.where(fresh, swing, remaining) * (speed / self.gait.hz)
        target, valid = self.safe_target(p, R, lead)
        # The candidate index is discrete. Recover its local coordinates
        # without gradients, then keep the derivative of the lift-off pose.
        heading = yaw_mat(R)[..., :2, :2]
        with torch.no_grad():
            offset = torch.where(valid[..., None], target - p[..., None, :2], 0.) @ heading
        target = p[..., None, :2] + offset @ heading.transpose(-1, -2)
        # A negative flag is a blocked swing. Zero means no previous target.
        flag = torch.where(valid, 1., -1.)
        plan = torch.cat((target.nan_to_num(), flag.unsqueeze(-1)), -1)
        if held is not None:
            keep = keep & (held[..., 2] != 0)
            plan = torch.where(keep[..., None], held[..., :3], plan)
        return plan

    def path_clearance(self, S, S1, *, sweep=False):
        """Keep the two-sample API for baseline diagnostics."""
        if sweep:
            return contact_geometry.sweep(self, S, S1)
        _, start, _ = robot.toy_probes(S[0], S[1], S[4])
        fp, end, radii = robot.toy_probes(S1[0], S1[1], S1[4])
        samples = torch.stack(((start + end) * .5, end), -3)
        return fp, (self.toy_field.query(samples) - radii).amin((-2, -1))

    def reward(
        self, S, S1, action, prev, phase, contact, next_contact, *,
        external_failure=None, sweep=False, held=None,
        remaining=None, prev_residual=None, decision=None, reference_action=None, ik_valid=None,
        route=None, return_endpoint=False,
    ):
        p, R, v, w, q, qd = S1
        stable = self.reward_profile == DEFAULT_REWARD
        if sweep and (not stable or self.toy_field is None):
            raise ValueError("Swept contact costs need stable-progress and a nonempty toy field")
        approach = torch.zeros_like(p[..., 0])
        endpoint = None
        if stable and self.toy_field is not None:
            closing = sweep and self.hard_hit_weight > 0 and self.hard_hit_model == "closing"
            swept = contact_geometry.sweep_with_endpoint(self, S, S1, closing_dt=DT if closing else None)
            fp, gap, probes, endpoint = swept[:4]
            approach = contact_geometry.approach_cost(probes)
            # One grid cell of warning before a likely contact, including swing.
            # Bound the slope at 5 reward units/m so a single close probe
            # cannot overwhelm the other feet's clearance gradients.
            proximity = 0.24 * torch.sigmoid((self.hm.res - gap) / 0.012)
        else:
            fp = self.feet(S1)
            proximity = torch.zeros_like(p[..., 0])
        foot_xy = fp[..., :2]
        rot = yaw_mat(R)[..., :2, :2].transpose(-1, -2)
        footprint = foot_xy.unsqueeze(-2) + self.footprint @ rot.unsqueeze(-3)
        support = self.hm.query_support(footprint).mean(-1)
        maxh = self.hm.query(footprint).amax(-1)
        # When replaying an actual transition, recover the applied correction
        # from its command. In imagination reuse the exact differentiable base.
        plan = decision if decision is not None else world_reference.prepare(self, S, phase, held, route=route)
        if reference_action is None:
            reference_action, ik_valid = world_reference.compose(
                self, S, phase, plan, torch.zeros_like(action)
            )
        residual = action - reference_action
        previous = prev_residual if prev_residual is not None else prev
        before = self.feet(S) if self.smooth else None
        margin = self.landing_clearance.gap(fp, R) if self.smooth else None
        # Pass the changing weights as graph inputs, never specialize on update number.
        schedule = getattr(self, "_reward_schedule", None) or self.schedule
        if self.deadline_weight and (not stable or route is None or remaining is None):
            raise ValueError("Deadline shaping requires stable-progress, fan waypoints and a countdown")
        reward, done, bad, info = self._reward_terms(
            p, R, v, w, S[0], residual, previous, ik_valid, phase, contact, next_contact,
            external_failure, route, fp, before, margin, rot, support, maxh, plan, proximity,
            stable, approach, schedule.gait, schedule.target, schedule.approach,
            remaining if self.deadline_weight else None, self.commanded_speed(S[0], S[1], route),
        )
        if return_endpoint and endpoint is not None:
            info["endpoint_gaps"] = endpoint
        if sweep:
            info["probe_gaps"] = probes
            if closing:
                info["probe_closing"] = swept[4]
        return reward, done, bad, info

    @compile_cuda
    def _reward_terms(
        self, p, R, v, w, p0, residual, previous, ik_valid, phase, contact, next_contact,
        external_failure, route, fp, before, margin, rot, support, maxh, plan, proximity,
        stable, approach, gait_scale, target_scale, approach_scale, remaining, pace,
    ):
        """Fuse dense tensor arithmetic after FK, terrain lookup and target selection."""
        foot_xy = fp[..., :2]
        safe_xy, target_valid = plan[..., :2], plan[..., 2] > 0
        safe_xy = torch.where(target_valid[..., None], safe_xy, foot_xy.detach())
        error = (foot_xy - safe_xy).norm(dim=-1)
        next_phase = self.advance(phase)
        stance, wave, _ = self.gait.clock(next_phase)
        c = next_contact.float()
        td = (contact < 0.5) & (c >= 0.5)
        hit = maxh > 0.006
        if self.smooth:
            overlap = margin <= 0.
            hit = hit | overlap
        bad = (td & (hit | (support < 0.35))).any(-1)
        # The event gates BPTT. The soft losses also apply between discrete events.
        sync = 1.0 - (c - stance.float()).abs().mean(-1)
        height = wave * (self.gait.lift + maxh * 0.55)
        if stable:
            # A broader swing near obstacles asks for clearance before the apex
            # and keeps it on descent. Leave stance and open ground unchanged.
            arc = (wave + 1e-12).sqrt() - 1e-6
            height = (height + 0.020 * arc * (1.0 - support)).clamp_max(0.13)
            # Do not pull a lifted swing leg back down just before the obstacle.
            # The clearance plan is held for the whole swing, unlike maxh.
            extra = plan[..., 6].relu() * target_valid
            arc_floor = wave * (self.gait.lift + extra)
            height = torch.maximum(height, arc_floor)
        step_clearance = (fp[..., 2] - height).abs().mean(-1)
        quality = 1.4 * support + target_valid * torch.exp(-(error / 0.045).square()) - 1.0
        fall = (p[..., 2] < 0.205) | (R[..., 2, 2] < 0.62)
        outside = (p[..., 1].abs() > self.half_width - 0.14) | (p[..., 0] < -0.3)
        dx = p[..., 0] - p0[..., 0]
        along, across = v[..., 0], v[..., 1]
        lateral, alignment = p[..., 1], R[..., 0, 0]
        if route is not None:
            # Score both endpoints against the same waypoint. Switching is done
            # after this transition, so there is no reset bonus or distance jump.
            goal_xy, yaw, origin = route[..., :2], route[..., 2], route[..., 3:5]
            distance = (goal_xy - p[..., :2]).norm(dim=-1)
            closing = (goal_xy - p0[..., :2]).norm(dim=-1) - distance
            # Signed progress cancels out-and-back motion. Retain a share of
            # course progress towards the fixed finish line even during turns.
            dx = 0.8 * closing + 0.2 * dx
            co, si = yaw.cos(), yaw.sin()
            along, across = along * co + across * si, across * co - along * si
            offset = p[..., :2] - origin
            lateral = offset[..., 1] * co - offset[..., 0] * si
            alignment = R[..., 0, 0] * co + R[..., 1, 0] * si
        target_speed = self.gait.speed if pace is None else pace
        if not stable:
            survival = torch.zeros_like(dx)
            progress = 2.0 * dx
            clock_reward = 0.9 * sync
            rising = (1 - contact.float()) * c
            if self.smooth:
                _, landing = self.gait.contact_clock(next_phase)
        else:
            failed = fall | outside
            if external_failure is not None:
                failed = failed | external_failure
            survival, progress = stable_progress(dx, p, R, w, target_speed, failed)
            expected, landing = self.gait.contact_clock(next_phase)
            # Expected agreement for binary contacts or WM contact probabilities.
            clock_reward = 1.2 * (expected * c + (1 - expected) * (1 - c)).mean(-1)
            # Constant partial load in the WM is not a series of new touchdowns.
            rising = (c - contact.float()).relu()
            quality = torch.where(quality > 0, quality * landing, quality)
        if self.smooth:
            # A close match to the centre target cannot make a wheel-edge hit good.
            quality = torch.where(overlap, quality.clamp_max(0.), quality)
        touchdown = (rising * quality).sum(-1)
        risk = (c * (1.0 - support)).mean(-1)
        motion = torch.exp(
            -(gait_cost.speed_error(self.gait, along, target_speed) / 0.23).square() - (across / 0.25).square()
        )
        posture = (1.0 - R[..., 2, 2]).clamp_min(0.0) + 6.0 * (p[..., 2] - 0.37).square()
        reward = (
            1.4 * motion
            + clock_reward
            + 1.6 * touchdown
            - 2.8 * risk
            - 7.0 * step_clearance
            - 2.5 * posture
            - 0.035 * w.square().sum(-1)
            - 0.1 * residual.square().mean(-1)
            - 0.08 * (residual - previous).square().mean(-1)
            - 1.5 * lateral.square()
            + 0.35 * alignment
            - proximity - approach_scale * approach
            + survival
            + progress
        )
        diagnostics = {}
        if self.smooth:
            foot_cost = self.landing_clearance.cost(margin, contact, c)
            # Only penalise translation of loaded forefeet. The rear wheels roll.
            velocity = (fp - before) / DT
            sustained = contact[..., :2].float() * c[..., :2]
            speed = velocity[..., :2, :2].norm(dim=-1)
            slip = (sustained * speed).sum(-1) / sustained.sum(-1).clamp_min(1.)
            # Track the locked point at load onset and during settling. No XY
            # penalty for an unloaded leg passing over a toy during swing.
            tracking = torch.sqrt(error.square() + 0.005**2) - 0.005
            settling = landing.square() * c
            placement = contact_geometry.placement_cost(tracking, target_valid, rising, settling)
            impact = (rising * velocity[..., 2].abs().clamp_max(2.)).sum(-1)
            reward = reward - foot_cost - 0.55 * placement - 0.8 * slip - 0.4 * impact
            if self.precision_weight:
                # Reward a loaded, clean, accurately placed foot only around its
                # scheduled landing. No extra credit for repeated contact edges.
                precision = contact_geometry.precision_reward(
                    error, plan, c, landing, support, hit, ik_valid,
                ) * self.precision_weight * target_scale
                reward = reward + precision
                diagnostics["precision_reward"] = precision
            reward = reward - 0.15 * (residual - previous).square().mean(-1)
            diagnostics.update(
                landing_toy_cost=foot_cost, stance_slip_mps=slip, landing_cost=placement,
                landing_overlap=overlap & td,
            )
        if pace is not None:
            diagnostics["pace_mps"] = pace
        if stable and self.gait.speed > 0:
            window_cost = contact_geometry.target_window_cost(self.gait, next_phase, plan, error)
            reward = reward - target_scale * window_cost
            diagnostics["target_window_cost"] = window_cost
            local = (foot_xy - p[..., None, :2]) @ rot.transpose(-1, -2)
            spread = self.envelope.cost(local)
            timing = gait_cost.phase_cost(expected, c, fp[..., 2])
            coordination = gait_cost.coordination_cost(self.gait, expected, c)
            reward = reward - gait_scale * (spread + timing + coordination)
            diagnostics.update(spread_cost=spread, phase_cost=timing, coordination_cost=coordination)
        if self.reward_profile != "legacy":
            reward = reward + launch_stability_delta(p0, p, R, w, motion)
        if route is not None:
            side = R[..., 1, 0] * co - R[..., 0, 0] * si
            diagnostics.update(
                route_progress_mps=closing / DT, route_along_mps=along,
                route_cross_track_m=lateral.abs(), route_distance_m=distance,
                route_yaw_error_rad=torch.atan2(side, alignment).abs(),
            )
            if remaining is not None:
                delta, lag = deadline_delta(p0[..., 0], p[..., 0], remaining, failed)
                extra = self.deadline_weight * delta
                reward = reward + extra
                diagnostics.update(route_deadline_reward=extra, route_deadline_lag_m=lag,
                                   route_deadline_late_share=(lag > 0).float())
        goal = (p[..., 0] > FINISH + 0.22) & ~outside & ~fall
        done = fall | outside | goal
        reward = reward - 8.0 * (fall | outside).float() + 10.0 * goal.float()
        return (
            reward,
            done,
            bad,
            dict(
                touchdown=td,
                error=error,
                target_valid=target_valid,
                landing_plan=plan,
                residual=residual,
                ik_valid=ik_valid,
                unsafe=hit,
                fall=fall,
                goal=goal,
                outside=outside,
                sync=sync,
                proximity_cost=proximity,
                approach_cost=approach,
                clock_reward=clock_reward,
                touchdown_reward=1.6 * touchdown,
                survival_reward=survival,
                progress_reward=progress,
                support=support,
                **diagnostics,
            ),
        )
