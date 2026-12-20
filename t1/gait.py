"""Four-beat cat and diagonal trot clocks in FL, FR, RL, RR order. Phase is measured in cycles."""

import math
import torch


class Trot:
    name = "trot"
    extra_lift = 0.045
    offsets = (0., 0.5, 0.5, 0.)
    beat = 0.5
    center_at_speed = -0.055
    max_stride = 0.18

    def __init__(self, device, frequency=1.65, duty=0.60, speed=0.20, lift=0.079):
        if not (
            0.5 <= duty < 0.85 and 0.5 <= frequency <= 4 and 0 <= speed <= 0.5 and 0 <= lift <= 0.13
        ):
            raise ValueError(
                "Expected duty [0.5,0.85), frequency [0.5,4], speed [0,0.5], lift [0,0.13]"
            )
        self.hz, self.duty, self.speed, self.lift = frequency, duty, speed, lift
        self.shifts = torch.tensor(self.offsets, device=device)
        self.l1 = torch.tensor([0.215, 0.215, 0.235, 0.235], device=device)
        shank = math.hypot(0.021555, 0.21228)
        self.l2 = torch.tensor([shank, shank, 0.245, 0.245], device=device)
        self.bias = torch.tensor([math.atan2(0.021555, 0.21228)] * 2 + [0.0] * 2, device=device)
        self.z = torch.tensor([0.378, 0.378, 0.330, 0.330], device=device)
        # Calibration for the T1 passive rear wheels, kp=80 and kv=4. Limit
        # the stride for unusually low cadence, avoid an offset at rest.
        self.center = self.center_at_speed * min(speed / 0.2, 1.0)
        self.stride = min(2.0 * speed * duty / frequency, self.max_stride)
        self.x = torch.tensor([0.0066, 0.0066, -0.0068, -0.0068], device=device) + self.center

    def touchdown_phases(self):
        """Cycle phase at the end of each leg's swing, in FL FR RL RR order."""
        return ((self.beat + 1.0 - self.duty) * 0.5 - self.shifts) % 1.0

    def _leg_phase(self, phase):
        # Center the all-feet-down interval on each beat, including both starts.
        return (phase[..., None] + self.shifts - 0.5 * (self.duty - (1.0 - self.beat))) % 1.0

    def clock(self, phase):
        u = self._leg_phase(phase)
        t = (u / (1.0 - self.duty)).clamp(0.0, 1.0)
        stance = u >= 1.0 - self.duty
        wave = torch.sin(math.pi * t).square()
        progress = torch.where(stance, (1.0 - u) / self.duty, t * t * (3.0 - 2.0 * t))
        return stance, wave, progress

    def contact_clock(self, phase):
        """Soft stance and landing scores. The IK and binary clock stay unchanged."""
        swing = 1.0 - self.duty
        # Allow for leg tracking lag (~30 ms at nominal cadence). Rear wheels can
        # touch early and front feet late. Apply the same time lag to each leg.
        lag = min(0.03 * self.hz, 0.15 * swing)
        u = self._leg_phase(phase - lag)
        # Circular signed distance to the swing interval. Smooth both transfers
        # across the wrap so that a one-step timing error has a small cost.
        margin = ((u - swing / 2 + 0.5) % 1.0 - 0.5).abs() - swing / 2
        width = min(0.10, swing / 3)
        t = (0.5 + margin / (2 * width)).clamp(0.0, 1.0)
        stance = t.square() * (3.0 - 2.0 * t)
        error = (u - swing + 0.5) % 1.0 - 0.5
        landing = torch.exp(-(error / min(0.15, swing / 2)).square())
        return stance, landing

    def reference(self, phase):
        """Joint targets for the explicitly requested open-loop baseline only."""
        _, wave, progress = self.clock(phase)
        return self.joint_targets(phase, wave, progress)

    def joint_targets(self, phase, wave, progress, delta=None, clearance=False):
        dx = self.x + (progress - 0.5) * self.stride
        extra = self.extra_lift * wave.sqrt() if clearance is True else clearance * wave
        dz = self.z - self.lift * wave - extra
        if delta is not None:
            dx = dx + delta[..., 0]
            roll = torch.atan2(delta[..., 1], dz)
        else:
            roll = torch.zeros_like(dx)
        a, b = self.l1, self.l2
        knee = -torch.acos(
            ((dx.square() + dz.square() - a * a - b * b) / (2 * a * b)).clamp(-0.999, 0.999)
        )
        pitch = torch.atan2(-dx, dz) - torch.atan2(b * knee.sin(), a + b * knee.cos())
        return torch.stack((roll, pitch, knee - self.bias), -1).flatten(-2)


class SmoothCat(Trot):
    """RL, FL, RR, FR. The learning objective reads the clock, never joint targets."""

    name = "cat-smooth"
    offsets = (0.75, 0.25, 0., 0.5)
    beat = 0.25
    center_at_speed = -0.085
    max_stride = 0.19
    frequency = 0.86
    stance_fraction = 0.793
    step_height = 0.085
    nominal_speed = 0.20

    def __init__(self, device, frequency=frequency, duty=stance_fraction,
                 speed=nominal_speed, lift=step_height):
        if duty < 0.75:
            raise ValueError("Four-beat cat requires duty >= 0.75 to avoid overlapping swings")
        super().__init__(device, frequency, duty, speed, lift)
        self.reach_bias = torch.tensor([0.25, 0.25, 0., 0.], device=device)
        self.hip_y = torch.tensor([0.10615, -0.10615, 0.077065, -0.077365], device=device)

    def touchdown_offsets(self):
        """Foot XY relative to each hip at its own touchdown, for reward targets only.

        At touchdown the horizontal stroke is complete and lift is zero. Compute
        this geometry directly, without generating a reference action or calling IK.
        """
        dy = 0.020 * torch.sin(2 * math.pi * self.touchdown_phases())
        return torch.stack((self.x + 0.5 * self.stride, self.hip_y + dy), dim=-1)

    def swing(self, phase):
        u = self._leg_phase(phase)
        t = (u / (1.0 - self.duty)).clamp(0., 1.)
        tau = t + self.reach_bias * t * (1.0 - t)
        blend = tau.pow(3) * (10.0 - 15.0 * tau + 6.0 * tau.square())
        return u, t, blend

    def clock(self, phase):
        u, t, blend = self.swing(phase)
        stance = u >= 1.0 - self.duty
        wave = torch.sin(math.pi * t).square()
        # Match stance velocity at both ends, including at the phase wrap.
        a = (1.0 - self.duty) / self.duty
        progress = torch.where(stance, (1.0 - u) / self.duty, (1.0 + a) * blend - a * t)
        return stance, wave * (1.0 + 0.35 * (1.0 - wave)), progress

    def joint_targets(self, phase, wave, progress, delta=None, clearance=False):
        dx = self.x + (progress - 0.5) * self.stride
        dy = 0.020 * torch.sin(2 * math.pi * phase[..., None])
        if delta is not None:
            dx = dx + delta[..., 0]
            dy = dy + delta[..., 1]
        lift = self.extra_lift * clearance if isinstance(clearance, bool) else clearance
        depth = self.z - (self.lift + lift) * wave
        # Roll rotates a laterally offset leg. Solve roll and sagittal reach
        # together to keep the requested depth fixed through weight transfer.
        dz = (depth.square() + dy.square() + 2 * self.hip_y * dy).clamp_min(1e-6).sqrt()
        roll = torch.atan2(self.hip_y + dy, depth) - torch.atan2(self.hip_y, dz)
        a, b = self.l1, self.l2
        cos_knee = (dx.square() + dz.square() - a.square() - b.square()) / (2 * a * b)
        knee = -torch.acos(cos_knee.clamp(-0.999, 0.999))
        pitch = torch.atan2(-dx, dz) - torch.atan2(b * knee.sin(), a + b * knee.cos())
        return torch.stack((roll, pitch, knee - self.bias), -1).flatten(-2)
