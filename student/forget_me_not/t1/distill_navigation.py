"""Student-side waypoint estimation error for simulated traversals only."""
import math

import torch

from .waypoint import MAX_DISTANCE


POSITION_M = .02
HEADING_DEG = 2.


# Uncalibrated simulation priors. Keep the original per-episode bias in
# addition to packet delay, missed updates and transient range errors.
MAX_PERIOD = 5
MAX_DELAY = 3
DROP_PROB = .03
JUMP_PROB = .01
JUMP_M = .05


def describe(packets=False):
    spec = dict(position_per_axis_m=POSITION_M, heading_deg=HEADING_DEG,
                distribution="uniform symmetric per episode, scaled by physical intensity",
                frame="heading", calibration="simulation prior", source="student command only")
    if packets:
        spec.update(packet_period_ticks=[1, MAX_PERIOD], packet_delay_ticks=[0, MAX_DELAY],
                    drop_probability=DROP_PROB, jump_probability=JUMP_PROB, jump_per_axis_m=JUMP_M,
                    clock_hz=50, timing="hold latest local packet, countdown remains live")
    return spec


class NavigationBias:
    """A constant heading-frame offset and heading error, independent per lane."""

    def __init__(self, seed, intensity):
        self.rng = torch.Generator(device=intensity.device).manual_seed(int(seed) + 0x4E4156)
        self.limits = intensity.new_tensor([POSITION_M, POSITION_M, math.radians(HEADING_DEG)])
        self.error = self._draw(intensity)

    def _draw(self, intensity):
        x = torch.rand(len(intensity), 3, device=intensity.device, generator=self.rng)
        return (2 * x - 1.) * self.limits * intensity[:, None]

    def reset(self, mask, intensity):
        self.error = torch.where(mask[:, None], self._draw(intensity), self.error)

    def __call__(self, command, *, preview=False):
        x, y, sine, cosine, remaining = command.unbind(-1)
        dx, dy, heading = self.error.unbind(-1)
        c, s = heading.cos(), heading.sin()
        x, y = x - dx, y - dy
        gain = (MAX_DISTANCE / (x.square() + y.square() + 1.e-8).sqrt()).clamp_max(1.)
        return torch.stack(((x*c + y*s)*gain, (y*c - x*s)*gain, sine*c - cosine*s,
                            cosine*c + sine*s, remaining), -1)


class NavigationPackets(NavigationBias):
    """Delayed local UWB packets for simulation. No world pose or map input."""

    def __init__(self, seed, intensity):
        super().__init__(seed, intensity)
        self.period = self._period(intensity)
        self.tick = torch.zeros_like(self.period)
        self.stamp = torch.full_like(self.period, -1)
        self.lanes = torch.arange(len(intensity), device=intensity.device)
        self.intensity = intensity
        self.history = intensity.new_zeros(len(intensity), MAX_DELAY + 1, 4)
        self.held = self.history[:, 0].clone()
        self.preview = None

    def _period(self, intensity):
        return 1 + torch.randint(MAX_PERIOD, intensity.shape, generator=self.rng, device=intensity.device)

    def reset(self, mask, intensity):
        super().reset(mask, intensity)
        self.period = torch.where(mask, self._period(intensity), self.period)
        self.tick = self.tick.masked_fill(mask, 0)
        self.stamp = self.stamp.masked_fill(mask, -1)
        self.intensity = intensity
        self.preview = None

    def __call__(self, command, *, preview=False):
        # PPO bootstraps on the very next observation. Consume that packet only
        # once, with identical timing and noise at the next rollout boundary.
        if self.preview is not None:
            result = self.preview
            if not preview:
                self.preview = None
            return result
        packet = super().__call__(command)[:, :4]
        first = self.tick == 0
        self.history = torch.cat((packet[:, None], self.history[:, :-1]), 1)
        self.history = torch.where(first[:, None, None], packet[:, None], self.history)
        delay, drop, jump, dx, dy = torch.rand(5, len(packet), device=packet.device,
                                              generator=self.rng).unbind(0)
        age = (delay * (MAX_DELAY + 1)).long().minimum(self.tick)
        delayed = self.history[self.lanes, age]
        stamp = self.tick - age
        noise = (2. * torch.stack((dx, dy), -1) - 1.) * JUMP_M
        xy = delayed[:, :2] + noise * (jump < JUMP_PROB * self.intensity)[:, None]
        xy = xy * (MAX_DISTANCE / xy.norm(dim=-1, keepdim=True).clamp_min(MAX_DISTANCE))
        due = first | ((self.tick.remainder(self.period) == 0) & (drop >= DROP_PROB * self.intensity))
        # Out-of-order or duplicate readings cannot overwrite a newer fix.
        due &= stamp > self.stamp
        self.stamp = torch.where(due, stamp, self.stamp)
        self.held = torch.where(due[:, None], torch.cat((xy, delayed[:, 2:]), -1), self.held)
        self.tick += 1
        result = torch.cat((self.held, command[:, 4:]), -1)
        if preview:
            self.preview = result
        return result
