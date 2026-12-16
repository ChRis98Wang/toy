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
        self.raise_by = torch.zeros_like(self.offset[..., 0])
        self.target_xy = torch.full_like(self.offset, float("nan"))

    @torch.no_grad()
    def act(self, state, phase, placement=True, clearance=True):
        t, gait = self.task, self.task.gait
        next_phase = t.advance(phase)
        stance, wave, progress = gait.clock(next_phase)
        lift = self.last & ~stance
        self.last = stance
        if (placement or t.smooth) and lift.any():
            p, R = state[:2]
            heading = yaw_mat(R)[..., :2, :2]
            # Extrapolate only to the next landing, and keep a fixed
            # target across the entire swing to avoid changing gaps in midair.
            lead = (1 - gait.duty) * gait.speed / gait.hz
            landing = p.clone()
            landing[:, :2] += lead * heading[..., :, 0]
            chosen, valid = t.safe_target(landing, R)
            if t.smooth:
                if not placement:
                    chosen = landing[:, None, :2] + t.nominal @ heading.transpose(-1, -2)
                    valid = torch.ones_like(valid)
                start_xy = t.feet(state)[..., :2]
                end_xy = torch.where(valid[..., None], chosen, start_xy)
                rise = t.landing_clearance.lift(t, start_xy, end_xy, R)
                self.raise_by = torch.where(lift, rise, self.raise_by)
            self.blocked = torch.where(lift, ~valid, self.blocked)
            self.target_xy = torch.where(lift[..., None], chosen, self.target_xy)
            use = lift & valid
            local = (chosen - landing[:, None, :2]) @ heading - t.nominal
            self.start = torch.where(use[..., None], self.offset, self.start)
            self.offset = torch.where(use[..., None], local, self.offset)
        path = torch.where(stance, 1.0, progress)
        if t.smooth:
            path = gait.swing(next_phase)[2]
            if clearance:
                clearance = self.raise_by
        delta = torch.lerp(self.start, self.offset, path[..., None])
        target = gait.joint_targets(next_phase, wave, progress, delta, clearance)
        residual = ((target - gait.reference(next_phase)) / t.scale).clamp(-1, 1)
        # No new placement for a blocked swing. Caller can request an exact hold.
        return residual.masked_fill(self.blocked.any(-1, keepdim=True), 0.0)
