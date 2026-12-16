"""Shared simulator and imagined T1 objective. Sole order is FL FR RL RR."""

import math

import torch

from . import robot
from .course import FINISH, HALF_WIDTH, fields, layout
from .eth.field import GeometryField
from .eth.rotations import yaw_mat
from .eth.terrain import TerrainFeatures
from .gait import Trot
from .sim import DT
from .spatial import IndexedToyFootprint, ToyFootprint


STABLE_PROGRESS = "stable-progress"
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


class Task:
    def __init__(
        self, device="cpu", seed=7, toys=112, frequency=1.65, duty=0.60, speed=0.20, lift=0.079,
        *, dr_profile="off", reward_profile=DEFAULT_REWARD, variant="A"
    ):
        if reward_profile not in REWARD_PROFILES:
            raise ValueError(f"Unknown reward profile: {reward_profile}")
        self.reward_profile = reward_profile
        self.contact_cost_scale = 0.0  # opt in via the mjlab continuation curriculum
        self.toys = layout(seed, toys, dr_profile)
        self.device = device
        self.set_variant(variant)
        self.gait = Trot(device, frequency, duty, speed, lift)
        self.hm, self.field = fields(self.toys, device)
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
        self.wm_dim = self.features.wm_dim
        self.joint_mask = torch.zeros(13, 14, device=device)
        for i, j in enumerate((0, 3, 6, 10)):
            self.joint_mask[i, j : j + (3 if i < 2 else 4)] = 1
            self.joint_mask[i + 4, j : j + 3] = 1
            self.joint_mask[i + 8, j : j + 2] = 1
        self.home = torch.tensor(robot.QPOS0[7:], device=device, dtype=torch.float32)
        self.scale = torch.tensor([0.20, 0.28, 0.32] * 4, device=device)
        self.patch = self.features._rect((-0.1, 0.1, 5), (-0.1, 0.1, 5), device)
        self.nominal = torch.tensor(
            [[0.18, 0.16615], [0.18, -0.16615], [-0.18, 0.134065], [-0.18, -0.134365]], device=device
        )
        self.nominal[:, 0] += self.gait.center + 0.5 * self.gait.stride
        self.footprint = self.features.foot_grid[None].expand(4, -1, -1).clone()
        self.footprint[:2] *= 0.72
        self.footprint[2:, :, 0] *= 1.8
        self.footprint[2:, :, 1] *= 0.6
        # Candidate safety is precomputed once for this static heightmap.
        self.candidates = self.features._rect((-0.09, 0.09, 7), (-0.075, 0.075, 7), device)

    def set_variant(self, variant):
        if variant not in ("A", "A1", "B"):
            raise ValueError(f"Unknown T1 variant: {variant}")
        self.variant = variant
        footprint = ToyFootprint if variant == "A" else IndexedToyFootprint
        self.toy_footprint = footprint(self.toys, self.device)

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
        # Replace the two spherical rear proxies with finite-width cylinder
        # support points in the direction returned by ETH's terrain field.
        axis = ax[..., [9, 13], :]
        normal = geo["n"][..., 2:4, :]
        along = (axis * normal).sum(-1, keepdim=True)
        radial = normal - along * axis
        ray = 0.07 * torch.nn.functional.normalize(radial, dim=-1) + 0.015 * along.sign() * axis
        centers = fp[..., 2:, :] + fp.new_tensor([0.0, 0.0, 0.07])
        extent = (ray * normal).sum(-1)
        phi = geo["phi"]
        x = geo["x"]
        return tf, dict(
            geo,
            org=org,
            ax=ax,
            phi=torch.cat((phi[..., :2], phi[..., 2:4] + 0.07 - extent, phi[..., 4:]), -1),
            x=torch.cat((x[..., :2, :], centers - ray, x[..., 4:, :]), -2),
        )

    def terrain(self, S):
        return self.wm_inputs(S)[0]

    def critic_scan(self, S):
        return self.features.critic_scan(S[0], S[1])

    def proprio(self, S, prev, phase):
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        angle = phase * (2 * math.pi)
        cmd = torch.stack((self.gait.speed - v[..., 0], -p[..., 1], -R[..., 1, 0]), -1)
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

    def scan(self, S, offsets, *, feet=None):
        # 4 x 5 x 5 yaw-aligned FPM scans, as in tgi_anymal/mdp/interface.py.
        p, R = S[:2]
        xy = (self.feet(S) if feet is None else feet)[..., :2] + offsets
        pts = xy.unsqueeze(-2) + (self.patch @ yaw_mat(R)[..., :2, :2].transpose(-1, -2)).unsqueeze(-3)
        h = self.hm.query(pts)
        return (p[..., 2, None, None] - h - 0.4).clamp(-1.0, 1.0).flatten(-2)

    @torch.no_grad()
    def safe_target(self, p, R, *, return_index=False):
        rot = yaw_mat(R)[..., :2, :2].transpose(-1, -2)
        nominal = p[..., None, :2] + self.nominal @ rot
        candidates = nominal.unsqueeze(-2) + (self.candidates @ rot).unsqueeze(-3)
        return self._choose(candidates, return_index)

    def _choose(self, candidates, return_index=False):
        # Choose near the nominal reach, strongly preferring flat free space.
        score = self.hm.query_support(candidates) - 28 * self.candidates.square().sum(-1)
        legal = ~self.toy_footprint.contains(candidates)
        valid = legal.any(-1)
        i = score.masked_fill(~legal, -torch.inf).argmax(-1, keepdim=True)
        selected = candidates.gather(-2, i[..., None].expand(*i.shape, 2)).squeeze(-2)
        # NaN is deliberately invalid, not an arbitrary candidate or world origin.
        result = selected.masked_fill(~valid[..., None], float("nan")), valid
        if return_index:
            return (*result, i.squeeze(-1).masked_fill(~valid, -1))
        return result

    @torch.no_grad()
    def preview(self, p, R, locked=None):
        """Preview only uncommitted legs. Preserve world coordinates of every lock.

        Supports batched and time-major states. Chunking caps temporary search
        tensors for the real rollout. No cache is retained across state changes.
        """
        p2 = p.reshape(-1, 3)
        R2 = R.reshape(-1, 3, 3)
        if locked is not None:
            goals = locked[0].reshape(-1, 4, 2)
            active = locked[1].reshape(-1, 4)
        parts = []
        for start in range(0, len(p2), 2048):
            sl = slice(start, start + 2048)
            if locked is None:
                parts.append(self.safe_target(p2[sl], R2[sl]))
                continue
            # B keeps support-leg previews. Compact BEFORE the 49-point search:
            # a committed leg must not get a second independently selected goal.
            xy, valid = goals[sl].clone(), active[sl].clone()
            env, leg = (~valid).nonzero(as_tuple=True)
            if env.numel():
                rot = yaw_mat(R2[sl])[..., :2, :2].transpose(-1, -2)
                nominal = p2[sl, None, :2] + self.nominal @ rot
                candidates = nominal[env, leg, None, :] + (self.candidates @ rot)[env]
                xy[env, leg], valid[env, leg] = self._choose(candidates)
            parts.append((xy, valid))
        if not parts:
            return (p.new_empty((*p.shape[:-1], 4, 2)),
                    p.new_empty((*p.shape[:-1], 4), dtype=torch.bool))
        xy, valid = zip(*parts)
        return torch.cat(xy).reshape(*p.shape[:-1], 4, 2), torch.cat(valid).reshape(*p.shape[:-1], 4)

    def path_clearance(self, S, S1, *, grouped=False, per_probe=False, cache=None):
        """Differentiable sweep proxy, independent of the five solver force samples."""
        _, start, _ = robot.toy_probes(S[0], S[1], S[4], whole_body=grouped)
        fp, end, radii = robot.toy_probes(S1[0], S1[1], S1[4], whole_body=grouped)
        samples = torch.stack(((start + end) * 0.5, end), dim=-3)
        gap = self.toy_field.query(samples) - radii
        if not grouped:
            return fp, gap.amin(dim=(-2, -1))
        if cache is not None:
            # Critic observes this instant, not the swept minimum used by the
            # reward. Retain the differentiable endpoint of the same query.
            g = gap[..., -1, :]
            cache["end_gaps"] = torch.stack(
                [x.amin(-1) for x in (g[..., :2], g[..., 2:6], g[..., 6:])], -1
            )
        # The fastest-moving probes can cross a toy between the two samples.
        a, b = start[..., :6, :], end[..., :6, :]
        extra = torch.stack((torch.lerp(a, b, 0.25), torch.lerp(a, b, 0.75)), dim=-3)
        front = torch.minimum(gap[..., :6], self.toy_field.query(extra) - radii[:6])
        if per_probe:
            # Reuse the same queries for the force proxy in imagination.
            return fp, torch.cat((front.amin(-2), gap[..., 6:].amin(-2)), dim=-1)
        return fp, torch.stack((
            front[..., :2].amin(dim=(-2, -1)), front[..., 2:].amin(dim=(-2, -1)),
            gap[..., 6:].amin(dim=(-2, -1)),
        ), dim=-1)

    @staticmethod
    def terminal(S1):
        """Natural endpoints, independent of toy contacts or planner status."""
        p, R = S1[:2]
        fall = (p[..., 2] < 0.205) | (R[..., 2, 2] < 0.62)
        outside = (p[..., 1].abs() > HALF_WIDTH - 0.14) | (p[..., 0] < -0.3)
        goal = (p[..., 0] > FINISH + 0.22) & ~outside & ~fall
        return fall, outside, goal

    def reward(self, S, S1, action, prev, phase, contact, next_contact, *,
               external_failure=None, sweep=False, locked=None, score_mask=None, return_cache=False):
        p, R, v, w, q, qd = S1
        cache = {}
        clearance = self.reward_profile == TROT_CLEARANCE
        stable = clearance or self.reward_profile == STABLE_PROGRESS
        if sweep and (not clearance or self.toy_field is None):
            raise ValueError("Swept contact costs need trot-clearance and a nonempty toy field")
        if stable and self.toy_field is not None:
            fp, gaps = self.path_clearance(
                S, S1, grouped=clearance, per_probe=sweep, cache=cache if return_cache else None,
            )
            if sweep:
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
        foot_xy = fp[..., :2]
        rot = yaw_mat(R)[..., :2, :2].transpose(-1, -2)
        footprint = foot_xy.unsqueeze(-2) + self.footprint @ rot.unsqueeze(-3)
        support = self.hm.query_support(footprint).mean(-1)
        maxh = self.hm.query(footprint).amax(-1)
        if locked is None:
            if self.variant == "B":
                raise ValueError("Variant B rewards require the executed plan (goal_xy_w, valid)")
            safe_xy, target_valid = self.safe_target(p, R)
        else:
            # Score the plan that produced the action, never the newly prepared plan.
            safe_xy, target_valid = locked[0].detach(), locked[1]
        if return_cache:
            cache["feet"] = fp  # preserve the gradient for the subsequent scan
            if locked is None:
                cache["choice"] = (safe_xy, target_valid)  # keep raw NaNs, NOT the reward fallback
        safe_xy = torch.where(target_valid[..., None], safe_xy, foot_xy.detach())
        error = (foot_xy - safe_xy).norm(dim=-1)
        next_phase = self.advance(phase)
        stance, wave, _ = self.gait.clock(next_phase)
        c = next_contact.float()
        td = (contact < 0.5) & (c >= 0.5)
        hit = maxh > 0.006
        bad = (td & (hit | (support < 0.35))).any(-1)
        # The event gates BPTT. The soft losses also apply between discrete events.
        sync = 1.0 - (c - stance.float()).abs().mean(-1)
        height = wave * (self.gait.lift + maxh * 0.55)
        if stable:
            # A broader swing near obstacles asks for clearance before the apex
            # and keeps it on descent. Leave stance and open ground unchanged.
            arc = (wave + 1e-12).sqrt() - 1e-6
            height = (height + 0.020 * arc * (1.0 - support)).clamp_max(0.13)
        step_clearance = (fp[..., 2] - height).abs().mean(-1)
        quality = 1.4 * support + target_valid * torch.exp(-(error / 0.045).square()) - 1.0
        fall, outside, goal = self.terminal(S1)
        dx = p[..., 0] - S[0][..., 0]
        if not stable:
            survival = torch.zeros_like(dx)
            progress = 2.0 * dx
            clock_reward = 0.9 * sync
            rising = (1 - contact.float()) * c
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
                clock_reward = clock_reward * factor
                progress = 1.25 * progress
            if clearance:
                clock_reward = clock_reward.masked_fill(failed, 0.0)
            # Constant partial load in the WM is not a series of new touchdowns.
            rising = (c - contact.float()).relu()
            quality = torch.where(quality > 0, quality * landing, quality)
        if locked is not None:
            # No positive touchdown reward for support previews, toy impacts,
            # repeated contacts or feet that never left the floor. Preserve the
            # continuous negative safety signal on every leg.
            eligible = target_valid if score_mask is None else target_valid & score_mask
            quality = torch.where(eligible, quality, quality.clamp_max(0.0))
        touchdown = (rising * quality).sum(-1)
        risk = (c * (1.0 - support)).mean(-1)
        motion = torch.exp(
            -((v[..., 0] - self.gait.speed) / 0.23).square() - (v[..., 1] / 0.25).square()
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
            - 1.5 * p[..., 1].square()
            + 0.35 * R[..., 0, 0]
            - proximity
            + survival
            + progress
        )
        if self.reward_profile != "legacy":
            reward = reward + launch_stability_delta(S[0], p, R, w, motion)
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
                **({"probe_gaps": probes} if sweep else {}),
                **cache,
            ),
        )
