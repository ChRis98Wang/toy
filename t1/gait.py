"""T1 reference gaits in FL, FR, RL, RR order. Phase is measured in cycles."""

import math
import torch


_PRESETS = {
    "trot": dict(frequency=1.65, duty=0.60, speed=0.20, lift=0.079),
    "cat-smooth": dict(frequency=0.86, duty=0.793, speed=0.20, lift=0.085),
    "trot-precision": dict(frequency=3.20, duty=0.60, speed=1.00, lift=0.079),
    "cat": dict(frequency=0.80, duty=0.8075, speed=0.20, lift=0.125),
}
GAITS = tuple(_PRESETS)

# Keep all existing clocks. Above .50 m/s the Cat switches from exclusive
# swings to staggered diagonal overlap (see SmoothCat). Reserve >=120 ms of
# swing at 50 Hz while keeping v * duty / Hz <= 19 cm of support travel.
CAT_CLOCKS = {0.20: (0.86, 0.793), 0.30: (1.20, 0.76),
              0.40: (1.60, 0.76), 0.50: (2.00, 0.76),
              0.60: (2.28, 0.72), 0.70: (2.56, 0.69),
              0.80: (2.80, 0.66), 0.90: (3.00, 0.63), 1.00: (3.20, 0.60)}


TROT_CLOCKS = {.60: (1.92, .60), .80: (2.56, .60), 1.: (3.20, .60)}
TEACHER_CLOCKS = {"cat-smooth": CAT_CLOCKS, "trot-precision": TROT_CLOCKS}


def gait_settings(name, *, teacher_speed=None):
    if name not in _PRESETS:
        raise ValueError(f"Unknown gait: {name}")
    if teacher_speed is not None:
        if teacher_speed not in TEACHER_CLOCKS.get(name, {}):
            raise ValueError("Unsupported teacher speed for this gait")
        frequency, duty = TEACHER_CLOCKS[name][teacher_speed]
        return dict(_PRESETS[name], gait=name, speed=teacher_speed, frequency=frequency, duty=duty)
    # Preserve the task dictionary used by checkpoints predating gait selection.
    return dict(_PRESETS[name]) if name == "trot" else dict(_PRESETS[name], gait=name)


def gait_key(task):
    return (task.get("gait", "trot"), *(task[k] for k in ("frequency", "duty", "speed", "lift")))


def teacher_clock_matches(task):
    speed = task.get("speed")
    name = task.get("gait")
    return (speed in TEACHER_CLOCKS.get(name, {})
            and gait_key(task) == gait_key(gait_settings(name, teacher_speed=speed)))


class Trot:
    name = "trot"
    offsets = (0.0, 0.5, 0.5, 0.0)
    beat = 0.5
    start_phase = 0.
    center_at_speed = -0.055
    max_stride = 0.18
    max_speed = .5
    extra_lift = 0.035

    def __init__(self, device, frequency=None, duty=None, speed=None, lift=None):
        defaults = _PRESETS[self.name]
        frequency = defaults["frequency"] if frequency is None else frequency
        duty = defaults["duty"] if duty is None else duty
        speed = defaults["speed"] if speed is None else speed
        lift = defaults["lift"] if lift is None else lift
        if not (
            0.5 <= duty < 0.85 and 0.5 <= frequency <= 4 and 0 <= speed <= self.max_speed and 0 <= lift <= 0.13
        ):
            raise ValueError(
                f"Expected duty [0.5,0.85), frequency [0.5,4], speed [0,{self.max_speed}], lift [0,0.13]"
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

    def _reach_time(self, t):
        return t

    def clock(self, phase):
        u = self._leg_phase(phase)
        t = (u / (1.0 - self.duty)).clamp(0.0, 1.0)
        stance = u >= 1.0 - self.duty
        wave = torch.sin(math.pi * t).square()
        t = self._reach_time(t)
        progress = torch.where(stance, (1.0 - u) / self.duty, t * t * (3.0 - 2.0 * t))
        return stance, wave, progress

    def contact_clock(self, phase):
        """Soft stance and landing scores. The IK and binary clock stay unchanged."""
        swing = 1.0 - self.duty
        # Allow for leg tracking lag (~30 ms at nominal cadence). Rear wheels can
        # touch early and front feet late. Use the same lag for each leg.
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
        """The policy controls 12 residuals around the same IK used by the teacher."""
        _, wave, progress = self.clock(phase)
        return self.joint_targets(phase, wave, progress)

    def _lateral(self, phase, dz):
        return torch.zeros_like(dz)

    def joint_targets(self, phase, wave, progress, delta=None, clearance=False):
        dx = self.x + (progress - 0.5) * self.stride
        # The cat preset already includes most of the clearance in its reference.
        extra = self.extra_lift * wave.sqrt() if clearance else 0.0
        dz = self.z - self.lift * wave - extra
        dy = self._lateral(phase, dz)
        if delta is not None:
            dx = dx + delta[..., 0]
            dy = dy + delta[..., 1]
        roll = torch.atan2(dy, dz)
        a, b = self.l1, self.l2
        knee = -torch.acos(
            ((dx.square() + dz.square() - a * a - b * b) / (2 * a * b)).clamp(-0.999, 0.999)
        )
        pitch = torch.atan2(-dx, dz) - torch.atan2(b * knee.sin(), a + b * knee.cos())
        return torch.stack((roll, pitch, knee - self.bias), -1).flatten(-2)


class Cat(Trot):
    """Four beats per cycle. Swing RL, FL, RR, FR with a short transfer between legs."""

    name = "cat"
    offsets = (0.75, 0.25, 0.0, 0.5)
    beat = 0.25
    center_at_speed = -0.085
    max_stride = 0.19
    extra_lift = 0.005
    diagonal_overlap = False

    def __init__(self, device, frequency=None, duty=None, speed=None, lift=None):
        super().__init__(device, frequency, duty, speed, lift)
        if self.duty < 0.75 and not self.diagonal_overlap:
            raise ValueError("Cat duty must be at least 0.75 to avoid overlapping swings")

        # A loaded foreleg trails its target at touchdown. Finish reaching
        # during swing, then lower the foot without sliding its target forward.
        self.reach_rate = torch.tensor([1.65, 1.65, 1.0, 1.0], device=device)

    def _reach_time(self, t):
        return (t * self.reach_rate).clamp_max(1.0)

    def clock(self, phase):
        stance, wave, progress = super().clock(phase)
        # Broaden the arc while preserving its peak and zero endpoint slopes.
        return stance, wave * (1.0 + 0.85 * (1.0 - wave)), progress

    def _lateral(self, phase, dz):
        # Shift load away from the lifting side. Half a cycle mirrors the roll.
        return 0.030 * torch.sin(2 * math.pi * phase[..., None])


class _PrecisionSwing:
    """Velocity-matched swing and laterally offset hip IK for precision teachers."""

    sway = .020
    extra_lift = 0.045

    def __init__(self, device, frequency=None, duty=None, speed=None, lift=None):
        super().__init__(device, frequency, duty, speed, lift)
        self.reach_bias = torch.tensor([0.25, 0.25, 0., 0.], device=device)
        # Fixed lateral distance between hip-roll axis and sole centre.
        self.hip_y = torch.tensor([0.10615, -0.10615, 0.077065, -0.077365], device=device)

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
        dy = self.sway * torch.sin(2 * math.pi * phase[..., None])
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


class SmoothCat(_PrecisionSwing, Cat):
    """Four beats with a light open-ground step and extra clearance over toys."""

    name = "cat-smooth"
    max_speed = 1.

    def __init__(self, device, frequency=None, duty=None, speed=None, lift=None):
        if speed is not None and speed > .50:
            if CAT_CLOCKS.get(speed) != (frequency, duty):
                raise ValueError("Fast Cat requires a registered speed, frequency and duty")
            # Keep RL -> FL -> RR -> FR. A uniform quarter-cycle spacing
            # would lift BOTH feet on the same side once duty falls below
            # .75. Delay each forefoot until its ipsilateral rear is down,
            # retaining one percent of a cycle for that handoff.
            self.diagonal_overlap = True
            self.beat = 1. - duty + .01
            # Keep FL and FR at the exact old phases for Actor, FPM and WM.
            # Advance only the rears by .04 cycles on the first speed change,
            # then .03 per level. Start on the four-foot handoffs, not mid-air.
            shift = self.beat - .25
            self.offsets = (.75, .25, shift, .5 + shift)
            self.start_phase = .25
            # Do not increase the nominal lateral acceleration with cadence.
            self.sway = .020 * (2. / frequency) ** 2
        super().__init__(device, frequency, duty, speed, lift)


class PrecisionTrot(_PrecisionSwing, Trot):
    """Diagonal support without Cat's side-to-side weight transfer."""

    name = "trot-precision"
    max_stride = .19
    max_speed = 1.
    sway = 0.
