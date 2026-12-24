"""Mix E holds a student-predicted displacement in the horizontal world frame for one stride."""
import math

import torch

from .distill_plan_head import PlanAction
from .gait import DT

VERSION = "swing_lock_v1"


def _rotate(xy, yaw):
    # Transform the same horizontal vector to the new body heading. The origins
    # cancel for (landing - lift-off), so robot translation must not enter here.
    x, y = xy.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c*x + s*y, c*y - s*x), -1)


def _smooth(x):
    u = x.clamp(0., 1.)
    return u.square() * (3. - 2.*u)


class LockedPlanAction(PlanAction):
    """Per-leg state = XY in 10 cm units and phase flag (0 empty, 1 swing, 2 release)."""

    state_size = 4 * 3

    def __init__(self, memory_dim, frequency):
        super().__init__(memory_dim, frequency)
        # Make old strict B loaders fail instead of silently dropping the lock.
        self.register_buffer("_swing_lock_v1", torch.ones((), dtype=torch.uint8))

    def forward(self, *args):
        raise ValueError("Mix E needs the per-environment lock state. Use online() or replay().")

    @torch.no_grad()
    def _timing(self, p):
        sine, cosine = p[..., -2:].unbind(-1)
        upcoming = (torch.atan2(sine, cosine) / math.tau + DT * self.frequency) % 1.
        u = (upcoming[..., None] + self._offsets - .05) % 1.
        valid = ((sine != 0.) | (cosine != 0.))[..., None]
        swing = valid & (u < .40)
        since_land = (u - .40) / self.frequency
        active = valid & (since_land < .08)
        # Retain the full correction for the first scheduled touchdown tick.
        gate = _smooth(u / .40) * (1. - _smooth((since_land - DT) / (.08 - DT)))
        return swing, active, gate

    def online(self, memory, p, cmd, step, state):
        """Propose at every tick for a static CUDA workload, commit once per swing."""
        proposal = self.predict_xy(memory, p, cmd)
        with torch.no_grad():
            swing, active, gate = self._timing(p)
            previous = state.unflatten(-1, (4, 3))
            status = previous[..., 2]
            write = swing & (status != 1.)
            held = active & ((status > 0.) | write)
            carried = _rotate(previous[..., :2], step[..., 2:3])
            xy = torch.where(write[..., None], proposal, carried)
            xy = torch.where(held[..., None], xy, 0.)
            flag = torch.where(swing, 1., 2.) * held
            locked = torch.cat((xy, flag[..., None]), -1).flatten(-2)
        return self.map_plan(xy, p, cmd, gate), locked

    def replay(self, memory, p, cmd, heading, initial, done):
        """Parallel causal lookup. The prefix yaw already resets *after* each done tick."""
        proposal = self.predict_xy(memory, p, cmd)
        with torch.no_grad():
            swing, active, gate = self._timing(p)
            start = initial.unflatten(-1, (4, 3))
            flag = start[..., 2]
            reset = torch.cat((torch.zeros_like(done[:1]), done[:-1]), 0)[..., None]
            previous = torch.cat(((flag == 1.)[None], swing[:-1]), 0)
            write = swing & (~previous | reset)
            # Index 0 denotes the state entering this rollout. An empty write
            # at reset or release expiry erases any earlier proposal.
            ticks = torch.arange(1, len(done) + 1, device=p.device)[:, None, None]
            source = torch.where(write | ~active | reset, ticks, 0).cummax(0).values
            held = torch.cat(((flag > 0.)[None], write), 0).gather(0, source)
            proposals = torch.cat((start[None, ..., :2], proposal), 0)
            selected = proposals.gather(0, source[..., None].expand(*source.shape, 2))
            yaw = torch.cat((torch.zeros_like(heading[:1]), heading), 0)[..., None].expand_as(proposals[..., 0])
            xy = _rotate(selected, heading[..., None] - yaw.gather(0, source))
            xy = torch.where(held[..., None], xy, 0.)
        return self.map_plan(xy, p, cmd, gate), xy * .1, held
