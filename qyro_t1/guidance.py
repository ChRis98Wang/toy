"""Experimental, policy-independent swing and placement ablations for T1."""

import torch
from t1.eth.rotations import yaw_mat


class Guidance:
    """Latch a reachable terrain offset at lift-off and track it through stance."""

    def __init__(self, task, count):
        self.task = task
        self.offset = task.nominal.new_zeros((count, 4, 2))
        self.start = torch.zeros_like(self.offset)
        self.last = torch.ones((count, 4), device=self.offset.device, dtype=torch.bool)
        self.blocked = torch.zeros_like(self.last)
        self.target_xy = torch.full_like(self.offset, float("nan"))

    @torch.no_grad()
    def act(self, state, phase, placement=True, clearance=True):
        t, gait = self.task, self.task.gait
        next_phase = t.advance(phase)
        stance, wave, progress = gait.clock(next_phase)
        lift = self.last & ~stance
        self.last = stance
        if placement and lift.any():
            p, R = state[:2]
            heading = yaw_mat(R)[..., :2, :2]
            # Extrapolate only to the next diagonal landing, and keep a fixed
            # target across the entire swing to avoid changing gaps in midair.
            lead = (1 - gait.duty) * gait.speed / gait.hz
            landing = p.clone()
            landing[:, :2] += lead * heading[..., :, 0]
            chosen, valid = t.safe_target(landing, R)
            self.blocked = torch.where(lift, ~valid, self.blocked)
            self.target_xy = torch.where(lift[..., None], chosen, self.target_xy)
            use = lift & valid
            local = (chosen - landing[:, None, :2]) @ heading - t.nominal
            self.start = torch.where(use[..., None], self.offset, self.start)
            self.offset = torch.where(use[..., None], local, self.offset)
        path = torch.where(stance, 1.0, progress)
        delta = torch.lerp(self.start, self.offset, path[..., None])
        dx = gait.x + (progress - 0.5) * gait.stride + delta[..., 0]
        # Broaden the swing arc without discontinuities at stance changes.
        extra = 0.035 * wave.sqrt() if clearance else 0.0
        dz = gait.z - gait.lift * wave - extra
        roll = torch.atan2(delta[..., 1], dz)
        a, b = gait.l1, gait.l2
        knee = -torch.acos(
            ((dx.square() + dz.square() - a * a - b * b) / (2 * a * b)).clamp(-0.999, 0.999)
        )
        pitch = torch.atan2(-dx, dz) - torch.atan2(b * knee.sin(), a + b * knee.cos())
        target = torch.stack((roll, pitch, knee - gait.bias), -1).flatten(-2)
        residual = ((target - gait.reference(next_phase)) / t.scale).clamp(-1, 1)
        # No new placement for a blocked swing. Caller can request an exact hold.
        return residual.masked_fill(self.blocked.any(-1, keepdim=True), 0.0)
