"""Student-only evaluation probes applied after camera DR and delivery."""

import torch

from .tof_reduce import FAR


class DepthProbe:
    """Preserve camera timing and lane isolation while testing visual dependence.

    Lagged mode seeds a lane with its first delivery. At the next delivery it
    holds the first frame, then emits the previous delivery, with its actual
    age. Dropped frames never advance the queue. The camera owns the input
    buffers and must remain unchanged for DR checks.
    """

    def __init__(self, mode, dt):
        if mode not in ("blank", "lagged"):
            raise ValueError("Expected a blank or lagged ToF probe")
        self.mode, self.dt = mode, dt
        self._count = None

    @torch.no_grad()
    def apply(self, obs, reset, fresh_ids):
        depth, fresh = obs["depth"], obs["fresh"]
        if self.mode == "blank":
            # Invalid optical Z in the T1 policy input, not a short-range hit.
            obs["depth"] = torch.full_like(depth, FAR)
            return fresh_ids

        if self._count is None:
            self._count = torch.zeros_like(fresh, dtype=torch.uint8)
            self._held = self._queued = torch.full_like(depth, FAR)
            self._held_age = self._queued_age = depth.new_zeros(len(depth))

        count = self._count.masked_fill(reset, 0)
        first = fresh & (count == 0)
        publish = fresh & (count != 1)
        self._count = (count + fresh).clamp_max_(2)
        # Age held/queued exposures on every control tick, including drops.
        # Neither the rollout observer nor the teacher contributes to the FIFO.
        incoming = torch.where(first[:, None, None], depth, self._queued)
        held = self._held.masked_fill(reset[:, None, None], FAR)
        self._held = torch.where(publish[:, None, None], incoming, held)
        self._queued = torch.where(fresh[:, None, None], depth,
                                   self._queued.masked_fill(reset[:, None, None], FAR))
        if "depth_age_s" in obs:
            age = obs["depth_age_s"]
            previous = (self._queued_age + self.dt).masked_fill(reset, 0.)
            current = (self._held_age + self.dt).masked_fill(reset, 0.)
            self._held_age = torch.where(publish, torch.where(first, age, previous), current)
            self._queued_age = torch.where(fresh, age, previous)
            obs["depth_age_s"] = self._held_age
        obs["depth"], obs["fresh"] = self._held, publish
        # The functional evaluator slices lanes on the host using this list.
        return publish.nonzero().flatten().tolist() if len(fresh_ids) else []
