"""Diagonal trot in FL, FR, RL, RR order. Phase is measured in cycles."""

import math
import torch


class Trot:
    def __init__(self, device, frequency=1.65, duty=0.60, speed=0.20, lift=0.079):
        if not (
            0.5 <= duty < 0.85 and 0.5 <= frequency <= 4 and 0 <= speed <= 0.5 and 0 <= lift <= 0.13
        ):
            raise ValueError(
                "Expected duty [0.5,0.85), frequency [0.5,4], speed [0,0.5], lift [0,0.13]"
            )
        self.hz, self.duty, self.speed, self.lift = frequency, duty, speed, lift
        self.shifts = torch.tensor([0.0, 0.5, 0.5, 0.0], device=device)
        self.l1 = torch.tensor([0.215, 0.215, 0.235, 0.235], device=device)
        shank = math.hypot(0.021555, 0.21228)
        self.l2 = torch.tensor([shank, shank, 0.245, 0.245], device=device)
        self.bias = torch.tensor([math.atan2(0.021555, 0.21228)] * 2 + [0.0] * 2, device=device)
        self.z = torch.tensor([0.378, 0.378, 0.330, 0.330], device=device)
        # Calibration for the T1 passive rear wheels, kp=80 and kv=4. Limit
        # the stride for unusually low cadence, avoid an offset at rest.
        self.center = -0.055 * min(speed / 0.2, 1.0)
        self.stride = min(2.0 * speed * duty / frequency, 0.18)
        self.x = torch.tensor([0.0066, 0.0066, -0.0068, -0.0068], device=device) + self.center

    def clock(self, phase):
        # A brief double support window surrounds each diagonal transfer.
        u = (phase[..., None] + self.shifts - 0.5 * (self.duty - 0.5)) % 1.0
        t = (u / (1.0 - self.duty)).clamp(0.0, 1.0)
        stance = u >= 1.0 - self.duty
        wave = torch.sin(math.pi * t).square()
        progress = torch.where(stance, (1.0 - u) / self.duty, t * t * (3.0 - 2.0 * t))
        return stance, wave, progress

    def reference(self, phase):
        """Sagittal IK for a modest trot; the policy controls 12 residuals."""
        _, wave, progress = self.clock(phase)
        dx = self.x + (progress - 0.5) * self.stride
        dz = self.z - self.lift * wave
        a, b = self.l1, self.l2
        knee = -torch.acos(
            ((dx.square() + dz.square() - a * a - b * b) / (2 * a * b)).clamp(-0.999, 0.999)
        )
        pitch = torch.atan2(-dx, dz) - torch.atan2(b * knee.sin(), a + b * knee.cos())
        return torch.stack((torch.zeros_like(knee), pitch, knee - self.bias), -1).flatten(-2)
