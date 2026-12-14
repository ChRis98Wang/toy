"""Experimental, policy-independent swing and placement ablations for T1."""

import torch
from t1.eth.rotations import yaw_mat
from t1.task import TROT_CLEARANCE


class Guidance:
    """Latch a reachable terrain offset at lift-off and track it through stance."""

    def __init__(self, task, count):
        self.task = task
        self.offset = task.nominal.new_zeros((count, 4, 2))
        self.start = torch.zeros_like(self.offset)
        self.last = torch.ones((count, 4), device=self.offset.device, dtype=torch.bool)
        self.blocked = torch.zeros_like(self.last)
        self.target_xy = torch.full_like(self.offset, float("nan"))
        self.swing_height = self.offset.new_zeros((count, 4))
        self.along = torch.linspace(0, 1, 17, device=self.offset.device)[:, None]

    def _swept_height(self, state, heading, end):
        """Highest rasterized toy under the moving sole, including both ends."""
        t = self.task
        start = t.feet(state)[..., :2]
        centers = torch.lerp(start.unsqueeze(-2), end.unsqueeze(-2), self.along)
        footprint = t.footprint @ heading.transpose(-1, -2).unsqueeze(1)
        points = centers.unsqueeze(-2) + footprint.unsqueeze(-3)
        return t.hm.query_nearest(points).amax((-1, -2))

    @torch.no_grad()
    def act(self, state, phase, placement=True, clearance=True):
        t, gait = self.task, self.task.gait
        next_phase = t.advance(phase)
        stance, wave, progress = gait.clock(next_phase)
        lift = self.last & ~stance
        self.last = stance
        adaptive = clearance and t.reward_profile == TROT_CLEARANCE and gait.name == "trot"
        if (placement or adaptive) and lift.any():
            p, R = state[:2]
            heading = yaw_mat(R)[..., :2, :2]
            # Extrapolate only to the next landing, and keep a fixed
            # target across the entire swing to avoid changing gaps in midair.
            lead = (1 - gait.duty) * gait.speed / gait.hz
            landing = p.clone()
            landing[:, :2] += lead * heading[..., :, 0]
            if placement:
                chosen, valid = t.safe_target(landing, R)
                self.blocked = torch.where(lift, ~valid, self.blocked)
                self.target_xy = torch.where(lift[..., None], chosen, self.target_xy)
                use = lift & valid
                local = (chosen - landing[:, None, :2]) @ heading - t.nominal
                self.start = torch.where(use[..., None], self.offset, self.start)
                self.offset = torch.where(use[..., None], local, self.offset)
            if adaptive:
                # Clearance-only ablation follows nominal XY without issuing a target.
                end = landing[:, None, :2] + (t.nominal + self.offset) @ heading.transpose(-1, -2)
                height = self._swept_height(state, heading, end)
                self.swing_height = torch.where(lift, height, self.swing_height)
        path = torch.where(stance, 1.0, progress)
        delta = torch.lerp(self.start, self.offset, path[..., None])
        if adaptive:
            # Keep full lift over the obstacle even after the sole has passed it.
            # Front shanks need clearance on ascent and descent. Preserve XY
            # timing and bound the nominal 79 mm swing plus boost to 121 mm.
            risk = (self.swing_height / 0.035).clamp(0, 1).masked_fill(stance, 0)
            extra = risk * wave.sqrt()
            extra[:, :2] *= 0.042 * (1.75 - 0.75 * wave[:, :2])
            extra[:, 2:] *= gait.extra_lift
            if gait.lift > 0:
                wave = wave + extra / gait.lift
        target = gait.joint_targets(next_phase, wave, progress, delta, clearance and not adaptive)
        residual = ((target - gait.reference(next_phase)) / t.scale).clamp(-1, 1)
        # No new placement for a blocked swing. Caller can request an exact hold.
        return residual.masked_fill(self.blocked.any(-1, keepdim=True), 0.0)
