"""Per-episode command latency and policy feedback for Toy deploy DR."""

import torch

from .domain import DEPLOY_VERSION, sub_seed
from .eth.rotations import so3_exp

# Policy updates every 20 ms. A target may only change on a 4 ms simulation tick.
CMD_TICKS = (0, 2, 3, 4, 5)
IMU_BIAS = 0.010
ENCODER_BIAS = 0.005
ROT_STD = 0.005
POS_STD = 0.005
VEL_STD = 0.020
GYRO_STD = 0.050
JOINT_VEL_STD = 0.100
NOISE_DIM = 37  # Rotation vector, v, w, q (14), qd (14).


def delay_state(state, previous, delayed):
    """Pick the previous control sample per lane, retaining imagination gradients."""
    mask = delayed[..., None]
    return tuple(
        torch.where(mask[..., None] if i == 1 else mask, old, now)
        for i, (now, old) in enumerate(zip(state, previous))
    )


def noisy_state(state, bias, intensity, noise=None):
    """Sensor model shared with imagination. Bias already includes episode strength."""
    p, R, v, w, q, qd = state
    if noise is None:
        noise = torch.randn(*p.shape[:-1], NOISE_DIM, dtype=p.dtype, device=p.device)
    dr, dv, dw, dq, dqd = (noise * intensity[..., None]).split((3, 3, 3, 14, 14), -1)
    # Small IMU misalignment in body axes also perturbs the gravity projection.
    measured_R = R @ so3_exp(bias[..., :3] + ROT_STD * dr)
    return (
        p,
        measured_R,
        v + VEL_STD * dv,
        w + GYRO_STD * dw,
        q + bias[..., 3:] + POS_STD * dq,
        qd + JOINT_VEL_STD * dqd,
    )


class Feedback:
    """A single per-lane pipeline. The caller samples once per policy step."""

    def __init__(self, home, n, device, seed, paired):
        self.device, self.paired = device, paired
        self.home = home.to(device)
        self.previous_target = self.home.expand(n, 12).clone()
        self.cmd_ticks = torch.zeros(n, dtype=torch.long, device=device)
        self.obs_ticks = torch.zeros_like(self.cmd_ticks)
        self.age = torch.zeros_like(self.cmd_ticks)
        self.previous = self.sensed = None
        self.intensity = self.home.new_zeros(n)
        self.bias = self.home.new_zeros(n, 17)
        self._bounds = self.home.new_tensor([IMU_BIAS, IMU_BIAS, 0.] + [ENCODER_BIAS] * 14)
        self._delays = torch.tensor(CMD_TICKS, device=device)
        self._ticks = torch.arange(5, device=device)[:, None, None]
        domain = "paired-feedback" if paired else "train-feedback"
        self.seed = sub_seed(seed, domain, version=DEPLOY_VERSION)
        self.noise_seed = sub_seed(seed, domain + "-noise", version=DEPLOY_VERSION)
        # Separate streams so that resetting a controller never advances sensor noise.
        draw_device = "cpu" if paired else device
        self._reset_rng = torch.Generator(device=draw_device).manual_seed(self.seed)
        self._noise_rng = torch.Generator(device=draw_device).manual_seed(self.noise_seed)
        self._paired_noise = self.home.new_empty(0, NOISE_DIM)
        self._steps = 0

    def reset(self, ids, intensity):
        if not len(ids):
            return
        rows = 1 if self.paired else len(ids)
        if self.paired:
            self._reset_rng.manual_seed(self.seed)
            if len(ids) == len(self.age):
                self._steps = 0  # Looped playback reuses the existing noise table.
        draws = torch.rand(
            rows, 20, device=self._reset_rng.device, generator=self._reset_rng,
            dtype=self.home.dtype,
        ).to(self.device)
        scale = intensity[ids]
        self.intensity[ids] = scale
        self.bias[ids] = (2 * draws[:, :17] - 1) * self._bounds * scale[:, None]
        # Low-intensity episodes more often have a short transport path.
        delay = self._delays[(draws[:, 17] * len(CMD_TICKS)).long()]
        self.cmd_ticks[ids] = torch.where(draws[:, 18] < scale, delay, 0)
        self.obs_ticks[ids] = (draws[:, 19] < 0.5 * scale).long()
        self.previous_target[ids] = self.home
        self.age[ids] = 0

    def command_sequence(self, target):
        """Resolve all physics ticks in one broadcast without advancing the delay line."""
        return torch.where(self._ticks < self.cmd_ticks[:, None], self.previous_target, target)

    def command(self, target, substep, *, sequence=None):
        """Apply the old target for exactly cmd_ticks of the five physics steps."""
        sent = (sequence[substep] if sequence is not None else
                torch.where(self.cmd_ticks[:, None] > substep, self.previous_target, target))
        if substep == 4:
            self.previous_target.copy_(target)
        return sent

    def _noise(self):
        opts = dict(device=self._noise_rng.device, generator=self._noise_rng, dtype=self.home.dtype)
        if not self.paired:
            return torch.randn(len(self.age), NOISE_DIM, **opts)
        # Paired replay uses a common CPU-generated sequence indexed by episode age,
        # even if lanes terminate asynchronously. Extend without synchronising CUDA.
        if self._steps == len(self._paired_noise):
            block = torch.randn(1024, NOISE_DIM, **opts).to(self.device)
            self._paired_noise = torch.cat((self._paired_noise, block))
        self._steps += 1
        return self._paired_noise[self.age]

    def observe(self, state):
        delayed = (self.obs_ticks > 0) & (self.age > 0)
        previous = state if self.previous is None else self.previous
        self.sensed = delay_state(state, previous, delayed)
        self.previous = tuple(x.clone() for x in state)
        noise = self._noise()
        self.age.add_(1)
        return noisy_state(self.sensed, self.bias, self.intensity, noise)

    def refresh_reset(self, state, ids, cached):
        """Refresh a manual partial reset without advancing the other sensors."""
        if not len(ids):
            return
        clean = tuple(x[ids] for x in state)
        # No transport history on the very first frame of an episode.
        sample = noisy_state(clean, self.bias[ids], self.intensity[ids], self._noise()[ids])
        for previous, sensed, observed, value, measured in zip(
            self.previous, self.sensed, cached, clean, sample
        ):
            previous[ids] = sensed[ids] = value
            observed[ids] = measured
        self.age[ids] = 1

    def report(self):
        def lanes(x):
            return x[:4].detach().cpu().tolist()

        return {
            "seed": self.seed,
            "noise_seed": self.noise_seed,
            "paired_by_episode_age": self.paired,
            "command_delay_ms": [4 * ticks for ticks in CMD_TICKS],
            "observation_delay_ms": [0, 20],
            "delay_sampling": "uniform per episode, bypass each delay with probability 1 - intensity",
            "noise_scaling": "episode intensity multiplies biases and standard deviations",
            "bias_abs_rad": {"imu_roll_pitch": IMU_BIAS, "encoder": ENCODER_BIAS},
            "gaussian_std": {
                "imu_body_rotation_rad": ROT_STD,
                "joint_position_rad": POS_STD,
                "linear_velocity_m_s": VEL_STD,
                "angular_velocity_rad_s": GYRO_STD,
                "joint_velocity_rad_s": JOINT_VEL_STD,
            },
            "readback_first_lanes": {
                "intensity": lanes(self.intensity),
                "command_delay_ms": lanes(self.cmd_ticks * 4),
                "observation_delay_ms": lanes(self.obs_ticks * 20),
                "imu_bias_rad": lanes(self.bias[:, :3]),
                "encoder_bias_rad": lanes(self.bias[:, 3:]),
            },
        }
