"""Shared simulator and imagined T1 objective. Sole order is FL FR RL RR."""

import math

import torch

from . import forward_reward, gait_cost, robot, world_reference
from .foothold_safety import footprint_safe
from . import wheel_dynamics
from .wheel_geometry import WheelGeometry
from .course import FINISH, course_half_width, fields, layout
from .eth.field import GeometryField
from .eth.rotations import yaw_mat
from .eth.terrain import TerrainFeatures
from .gait import SmoothCat, Trot
from .compile_utils import compile_cuda
from .sim import DT
from .precision import LandingClearance


ACTION_CONTRACT = "direct_joint_v1"
STABLE_PROGRESS = "stable-progress"
# Both experiments use the same cost weights. The gait object supplies the timing.
TROT_CLEARANCE = "trot-clearance"
DEFAULT_REWARD = TROT_CLEARANCE
REWARD_PROFILES = ("legacy", "launch-stability", STABLE_PROGRESS, TROT_CLEARANCE)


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
    fraction = (dx / (speed * DT)).clamp_max(1.0) if speed > 0 else torch.zeros_like(dx)
    progress = 1.5 * torch.where(fraction > 0, stability * fraction, fraction)
    return survival.masked_fill(failed, 0.0), progress.masked_fill(failed, 0.0)


class ToyFootprint:
    """Exact XY projections of the same axis-aligned collision geoms used by MJCF."""

    def __init__(self, toys, device):
        self.center = torch.tensor([(t.x, t.y) for t in toys], device=device).reshape(-1, 2)
        self.size = torch.tensor([(t.a, t.b) for t in toys], device=device).reshape(-1, 2)
        self.box = torch.tensor([t.kind == "box" for t in toys], device=device, dtype=torch.bool)

    def contains(self, xy):
        occupied = ~torch.isfinite(xy).all(-1)
        # One micrometre avoids misclassifying a boundary after float32 transforms.
        # This is only numerical tolerance, not a foot-radius buffer.
        tolerance = 1e-6
        for start in range(0, len(self.center), 16):
            i = slice(start, start + 16)
            delta = (xy.unsqueeze(-2) - self.center[i]).abs()
            box = (delta <= self.size[i] + tolerance).all(-1)
            circle = delta.square().sum(-1) <= (self.size[i, 0] + tolerance).square()
            occupied = occupied | torch.where(self.box[i], box, circle).any(-1)
        return occupied


class Task:
    def __init__(
        self, device="cpu", seed=7, toys=112, frequency=None, duty=None, speed=None, lift=None,
        *, dr_profile="off", waypoint_mode="straight", reward_profile=DEFAULT_REWARD, precision=True, gait=Trot.name
    ):
        if reward_profile not in REWARD_PROFILES:
            raise ValueError(f"Unknown reward profile: {reward_profile}")
        self.reward_profile = reward_profile
        self.precision = precision
        self.forward_start = False  # enabled by the continuing-contact environment
        self.contact_cost_scale = 0.0  # opt in via the mjlab continuation curriculum
        self.waypoint_mode = waypoint_mode
        self.half_width = course_half_width(waypoint_mode)
        self.toys = layout(seed, toys, dr_profile, self.half_width)
        self.toy_footprint = ToyFootprint(self.toys, device)
        clocks = {Trot.name: Trot, SmoothCat.name: SmoothCat}
        if gait not in clocks:
            raise ValueError(f"Unknown gait {gait}")
        settings = dict(frequency=frequency, duty=duty, speed=speed, lift=lift)
        self.gait = clocks[gait](device, **{k: v for k, v in settings.items() if v is not None})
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
        self.schedule = gait_cost.TrainingSchedule()
        self.wheel_kd = .5
        inertia, friction = wheel_dynamics.axle_properties()
        self.axle_inertia = self.hm.h.new_tensor(inertia)
        self.wheel_mu = self.hm.h.new_tensor(friction)
        self.wheel_strip = self.features._rect((-.1, .1, 9), (-.015, .015, 3), device)
        self.wheel_geometry = WheelGeometry(self.toys, device)
        self.wm_dim = self.features.wm_dim + wheel_dynamics.FEATURES
        self.joint_mask = torch.zeros(13, 14, device=device)
        for i, j in enumerate((0, 3, 6, 10)):
            self.joint_mask[i, j : j + (3 if i < 2 else 4)] = 1
            self.joint_mask[i + 4, j : j + 3] = 1
            self.joint_mask[i + 8, j : j + 2] = 1
        self.home = torch.tensor(robot.QPOS0[7:], device=device, dtype=torch.float32)
        self.action_home = self.home[list(robot.ACTUATED_INDICES)]
        self.scale = torch.tensor([0.40, 0.90, 1.20] * 4, device=device)
        lo, hi = robot.action_limits(self.action_home)
        self.action_low = ((lo.flatten() - self.action_home) / self.scale).clamp_min(-1.)
        self.action_high = ((hi.flatten() - self.action_home) / self.scale).clamp_max(1.)
        if (self.action_low > 0).any() or (self.action_high < 0).any():
            raise ValueError("T1 home pose must be inside every joint and actuator limit")
        side = 9 if precision else 5
        self.patch = self.features._rect((-0.1, 0.1, side), (-0.1, 0.1, side), device)
        if gait == SmoothCat.name:
            # Each touchdown is at a different point in the lateral weight transfer.
            hip_xy = self.home.new_tensor(robot._HIP_OFFSETS)[:, :2]
            self.nominal = hip_xy + self.gait.touchdown_offsets()
        else:
            self.nominal = torch.tensor(
                [[0.18, 0.16615], [0.18, -0.16615], [-0.18, 0.134065], [-0.18, -0.134365]], device=device
            )
            self.nominal[:, 0] += self.gait.center + 0.5 * self.gait.stride
        # Simultaneous zero-roll widths from FK, independent of the cat's weight transfer.
        neutral = robot.feet(self.home.new_zeros(3), torch.eye(3, device=device), torch.zeros_like(self.home))
        self.envelope = gait_cost.GaitEnvelope(self.gait, self.nominal, neutral[:, 1])
        self.footprint = self.features.foot_grid[None].expand(4, -1, -1).clone()
        self.footprint[:2] *= 0.72
        self.footprint[2:, :, 0] *= 1.8
        self.footprint[2:, :, 1] *= 0.6
        # Use the same 49 candidates for footprint checks and landing IK.
        self.candidates = self.features._rect((-0.09, 0.09, 7), (-0.075, 0.075, 7), device)

        self.lateral_preference = self.envelope.candidate_cost(self.candidates)
        self.landing_clearance = LandingClearance(self) if precision else None

    def advance(self, phase):
        return (phase + DT * self.gait.hz) % 1.0

    def clip_action(self, action):
        """Normalized command used by the simulator, WM and previous-action input."""
        return action.clamp(self.action_low, self.action_high)

    def targets(self, phase, action):
        """Phase is an observation only. Zero action always commands the fixed home pose."""
        return self.action_home + self.scale * self.clip_action(action)

    def encode_targets(self, target):
        return self.clip_action((target - self.action_home) / self.scale)

    def reference_action(self, next_phase):
        """Explicit evaluation baseline only."""
        return self.encode_targets(self.gait.reference(next_phase))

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

    def proprio(self, S, prev, phase, remaining=None, route=None):
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        angle = phase * (2 * math.pi)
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

    def scan(self, S, offsets):
        return self.scan_at(S, self.feet(S)[..., :2] + offsets)

    def scan_at(self, S, xy):
        """Four yaw-aligned patches around fixed or predicted world XY centres."""
        p, R = S[:2]
        pts = xy.unsqueeze(-2) + (self.patch @ yaw_mat(R)[..., :2, :2].transpose(-1, -2)).unsqueeze(-3)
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
        if self.precision and self.landing_clearance.field is not None:
            # Prefer a margin around a legal target, including both ends of a rear wheel.
            clearance = self.landing_clearance.field.query(candidates)
            rear = candidates[..., 2:, :, :]
            along = 0.055 * rot[..., None, None, 0, :]
            rim = torch.minimum(self.landing_clearance.field.query(rear + along), self.landing_clearance.field.query(rear - along))
            clearance[..., 2:, :] = torch.minimum(clearance[..., 2:, :], rim)
            score = score - 1.5 * ((0.036 - clearance) / 0.036).clamp(0., 1.)
        if self.forward_start:
            score = score - self.lateral_preference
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

    def aim(self, p, R, phase, held=None):
        """World XY and validity. Keep one choice through swing and the touchdown lag."""
        u, swing, fresh, keep = world_reference.timing(self, phase)
        remaining = (swing - u).clamp_min(0.)
        lead = torch.where(fresh, swing, remaining) * (self.gait.speed / self.gait.hz)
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

    def path_clearance(self, S, S1, *, grouped=False, per_probe=False):
        """Differentiable sweep proxy, independent of the five solver force samples."""
        return self._path_clearance(S, S1, grouped=grouped, per_probe=per_probe)[:2]

    def _path_clearance(self, S, S1, *, grouped, per_probe):
        _, start, _ = robot.toy_probes(S[0], S[1], S[4], whole_body=grouped)
        fp, end, radii = robot.toy_probes(S1[0], S1[1], S1[4], whole_body=grouped)
        samples = torch.stack(((start + end) * 0.5, end), dim=-3)
        gap = self.toy_field.query(samples) - radii
        if not grouped:
            return fp, gap.amin(dim=(-2, -1)), None
        # Densify the swing sweep for forefeet, shanks, hubs and both wheel rims.
        a, b = start[..., :20, :], end[..., :20, :]
        extra = torch.stack((torch.lerp(a, b, 0.25), torch.lerp(a, b, 0.75)), dim=-3)
        fine = torch.minimum(gap[..., :20], self.toy_field.query(extra) - radii[:20])
        swept = torch.cat((fine.amin(-2), gap[..., 20:].amin(-2)), -1)
        if not per_probe:
            swept = torch.stack((
                swept[..., :2].amin(-1), swept[..., 2:6].amin(-1), swept[..., 6:].amin(-1),
            ), dim=-1)
        # The critic needs the unswept successor, before any time reduction.
        return fp, swept, gap[..., 1, :]

    def reward(
        self, S, S1, action, prev, phase, contact, next_contact, *,
        external_failure=None, sweep=False, return_toy_gaps=False, held=None,
        remaining=None, decision=None, net_vx=None,
        route=None, return_endpoint=False,
    ):
        p, R, v, w, q, qd = S1
        clearance = self.reward_profile == TROT_CLEARANCE
        if return_toy_gaps and not clearance:
            raise ValueError("Toy risk requires trot-clearance")
        stable = clearance or self.reward_profile == STABLE_PROGRESS
        forward = self.forward_start and clearance and self.gait.speed > 0
        if sweep and (not clearance or self.toy_field is None):
            raise ValueError("Swept contact costs need trot-clearance and a nonempty toy field")
        endpoint = None
        if stable and self.toy_field is not None:
            fp, gaps, endpoint = self._path_clearance(S, S1, grouped=clearance, per_probe=sweep or forward)
            if sweep or forward:
                probes = gaps
                gaps = torch.stack([x.amin(-1) for x in (probes[..., :2], probes[..., 2:6], probes[..., 6:])], -1)
            gap = gaps.amin(-1) if clearance else gaps
            # One grid cell of warning before a likely contact, including swing.
            # Bound the slope at 5 reward units/m so a single close probe
            # cannot overwhelm the other feet's clearance gradients.
            proximity = 0.24 * torch.sigmoid((self.hm.res - gap) / 0.012)
            if clearance:
                # Retain a front-leg gradient even if a rear wheel is closer.
                front_gap = gaps[..., :2].amin(-1)
                proximity = proximity + 0.48 * torch.sigmoid((0.020 - front_gap) / 0.012)
        else:
            fp = self.feet(S1)
            proximity = torch.zeros_like(p[..., 0])
            if return_toy_gaps:
                gaps = p.new_full((*p.shape[:-1], 3), 0.6)
        foot_xy = fp[..., :2]
        rot = yaw_mat(R)[..., :2, :2].transpose(-1, -2)
        footprint = foot_xy.unsqueeze(-2) + self.footprint @ rot.unsqueeze(-3)
        support = self.hm.query_support(footprint).mean(-1)
        maxh = self.hm.query(footprint).amax(-1)
        # The locked world XY is privileged supervision for landing quality only.
        plan = decision if decision is not None else self.aim(S[0], S[1], phase, held)
        before = self.feet(S) if forward or self.precision else None
        margin = self.landing_clearance.gap(fp, R) if self.precision else None
        # Pass the changing weights as graph inputs, never specialize on update number.
        schedule = getattr(self, "_reward_schedule", None) or self.schedule
        approach_probes = probes if forward and self.toy_field is not None else None
        reward, done, bad, info = self._reward_terms(
            p, R, v, w, S[0], action, prev, phase, contact, next_contact,
            external_failure, route, fp, before, margin, rot, support, maxh, plan, proximity,
            stable, clearance, forward, net_vx, approach_probes, schedule.gait, schedule.target, schedule.approach,
        )
        if return_endpoint and endpoint is not None:
            info["endpoint_gaps"] = endpoint
        if sweep:
            info["probe_gaps"] = probes
        if return_toy_gaps:
            info["toy_gaps"] = gaps
        return reward, done, bad, info

    @compile_cuda
    def _reward_terms(
        self, p, R, v, w, p0, action, prev, phase, contact, next_contact,
        external_failure, route, fp, before, margin, rot, support, maxh, plan, proximity,
        stable, clearance, forward, net_vx, probes, gait_scale, target_scale, approach_scale,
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
        if self.precision:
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
        if forward:
            step_clearance = forward_reward.clearance_error(stance, fp[..., 2], height)
        else:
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
        if not stable:
            survival = torch.zeros_like(dx)
            progress = 2.0 * dx
            clock_reward = 0.9 * sync
            rising = (1 - contact.float()) * c
            if self.precision:
                _, landing = self.gait.contact_clock(next_phase)
        else:
            failed = fall | outside
            if external_failure is not None:
                failed = failed | external_failure
            survival, progress = stable_progress(dx, p, R, w, self.gait.speed, failed)
            expected, landing = self.gait.contact_clock(next_phase)
            # Expected agreement for binary contacts or WM contact probabilities.
            clock_reward = 1.2 * (expected * c + (1 - expected) * (1 - c)).mean(-1)
            if clearance and self.gait.speed > 0:
                # Half credit at rest, full at the commanded speed. Signed so
                # alternating small forward/backward motions do not farm credit.
                pace = (dx / (self.gait.speed * DT)).clamp(-1.0, 1.0)
                factor = 0.5 * (1.0 + pace)
                survival = survival * factor
                if forward:
                    # At rest the clock still teaches unloading. All feet on the
                    # ground give zero clock credit, for both trot and cat.
                    clock_reward = forward_reward.unloading_reward(expected, c)
                    progress = 1.5 * progress
                else:
                    clock_reward = clock_reward * factor
                    progress = 1.25 * progress
            if clearance:
                clock_reward = clock_reward.masked_fill(failed, 0.0)
            # Constant partial load in the WM is not a series of new touchdowns.
            rising = (c - contact.float()).relu()
            quality = torch.where(quality > 0, quality * landing, quality)
        if self.precision:
            # A close match to the centre target cannot make a wheel-edge hit good.
            quality = torch.where(overlap, quality.clamp_max(0.), quality)
        touchdown = (rising * quality).sum(-1)
        risk = (c * (1.0 - support)).mean(-1)
        motion = torch.exp(
            -((along - self.gait.speed) / 0.23).square() - (across / 0.25).square()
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
            - 0.1 * action.square().mean(-1)
            - 0.08 * (action - prev).square().mean(-1)
            - 1.5 * lateral.square()
            + 0.35 * alignment
            - proximity
            + survival
            + progress
        )
        diagnostics = {}
        if forward or self.precision:
            velocity = (fp - before) / DT
        if forward:
            # A single transition has only its own displacement available.
            # Collectors and imagination supply the causal rolling estimate.
            if net_vx is None:
                net_vx = (p[..., 0] - p0[..., 0]) / DT
            stride_speed, stride_velocity = dx / DT, velocity
            if route is not None:
                # Keep anti-stall history in world X, but measure swing and
                # push in the segment frame. Rotate both body and feet.
                delta = p[..., :2] - p0[..., :2]
                stride_speed = (delta[..., 0] * co + delta[..., 1] * si) / DT
                fx, fy, fz = velocity.unbind(-1)
                stride_velocity = torch.stack((
                    fx * co[..., None] + fy * si[..., None],
                    fy * co[..., None] - fx * si[..., None], fz,
                ), -1)
            move, push = forward_reward.stride_rewards(
                stride_speed, stride_velocity, fp[..., 2], stance, wave, expected, contact.float(), c,
            )
            move = move.masked_fill(failed, 0.)
            push = push.masked_fill(failed, 0.)
            stall = forward_reward.stall_reward(net_vx).masked_fill(failed, 0.)
            # Use the same post-step geometry for physical rollouts and BPTT.
            local = (foot_xy - p[..., None, :2]) @ rot.transpose(-1, -2)
            spread = self.envelope.cost(local)
            phase_error = gait_cost.phase_cost(expected, c, fp[..., 2])
            approach = gait_cost.approach_cost(probes) if probes is not None else torch.zeros_like(dx)
            reward = reward + stall + move + push
            reward = reward - gait_scale * (spread + phase_error) - approach_scale * approach
            diagnostics.update(
                spread_cost=spread, phase_cost=phase_error, approach_cost=approach,
                net_vx=net_vx, stall_reward=stall, swing_forward_reward=move,
                push_reward=push, height_reward=-7.0 * step_clearance,
            )
        if self.precision:
            foot_cost = self.landing_clearance.cost(margin, contact, c)
            # Only penalise translation of loaded forefeet. The rear wheels roll.
            sustained = contact[..., :2].float() * c[..., :2]
            speed = velocity[..., :2, :2].norm(dim=-1)
            slip = (sustained * speed).sum(-1) / sustained.sum(-1).clamp_min(1.)
            tracking = torch.sqrt(error.square() + 0.005**2) - 0.005
            if forward:
                # Keep the spatial gradient beyond 12.5 cm, even without a contact edge.
                placement = gait_cost.landing_cost(self.gait, next_phase, tracking, target_valid)
            else:
                settling = landing.square() * c
                placement = ((rising + settling) * target_valid * (tracking / 0.04).clamp_max(3.)).sum(-1)
            impact = (rising * velocity[..., 2].abs().clamp_max(2.)).sum(-1)
            reward = reward - foot_cost - 0.55 * (target_scale if forward else 1.) * placement - 0.8 * slip - 0.4 * impact
            reward = reward - 0.15 * (action - prev).square().mean(-1)
            diagnostics.update(
                landing_toy_cost=foot_cost, stance_slip_mps=slip, landing_cost=placement,
                landing_overlap=overlap & td,
            )
        if self.reward_profile != "legacy":
            reward = reward + launch_stability_delta(p0, p, R, w, motion)
        if route is not None:
            side = R[..., 1, 0] * co - R[..., 0, 0] * si
            diagnostics.update(
                route_progress_mps=closing / DT, route_along_mps=along,
                route_cross_track_m=lateral.abs(), route_distance_m=distance,
                route_yaw_error_rad=torch.atan2(side, alignment).abs(),
            )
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
                unsafe=hit,
                fall=fall,
                goal=goal,
                outside=outside,
                sync=sync,
                proximity_cost=proximity,
                clock_reward=clock_reward,
                touchdown_reward=1.6 * touchdown,
                survival_reward=survival,
                progress_reward=progress,
                support=support,
                **diagnostics,
            ),
        )
