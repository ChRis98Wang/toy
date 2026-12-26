"""Simulation-only disturbances for Mix I. No calibration or hidden state goes to the actor."""
import numpy as np
import torch
import torch.nn.functional as F

from .tof_reduce import FAR, NEAR, RAW_SHAPE

STRESS_SHARE = .25
MOUNT_M = .010
PITCH_DELTA = (-4.5, 4.)
BASE_COM_M = .05
PAYLOAD_KG = (-.5, 3.)
MOTOR_SCALE = (.8, 1.2)
NOISE = (.30, .075, .015, 2.25)  # rad/s, projected gravity, rad, rad/s


def describe(dr):
    """Report actual training ranges separately from the V25 defaults."""
    dr["domains"].update(base_added_mass_kg_after_scale=PAYLOAD_KG, base_com_abs_m=BASE_COM_M,
                         leg_motor_scale=MOTOR_SCALE)
    dr["feedback"].update(command_delay_ms=[0, 4, 8, 12, 16, 20],
                          student_delay_ms="Independent IMU/encoder 2..8 ms or existing 0/20 ms",
                          student_extra_uniform_abs=dict(zip(("gyro", "gravity", "q", "qd"), NOISE)))
    dr["vision"].update(
        heavy_pose_override=dict(mount_abs_m=MOUNT_M, pitch_delta_deg=PITCH_DELTA),
        raw_stress=dict(share_of_heavy=STRESS_SHARE, bias_abs_m=.02, sigma_coeff_abs=.05,
                        sigma_depth_cap_m=2., edge_m=.08, edge_dropout=.85, hole_scale=8,
                        hole_threshold=.58, hole_probability=.5, hole_update=.1))


class OpticalStress:
    """An extra raw-depth corruption pass on a subset of strong episodes.

    Keep the renderer, optical-Z convention and delivery clock. Never modify a
    cached exposure. Draw only for arriving rows and retain low-resolution holes.
    """
    def __init__(self, count, device, seed):
        self.device = device
        self.rng = np.random.default_rng([seed, 0x564953])
        self.noise = torch.Generator(device=device).manual_seed(int(self.rng.integers(2**62)))
        self.selected = np.zeros(count, bool)
        self.coefficients = torch.zeros(count, 4, device=device)
        self.holes = torch.empty(count, 1, *(n // 8 for n in RAW_SHAPE), device=device)

    def reset(self, reset, params):
        # The existing uniform V25 pose draws already contain all the randomness
        # required. Scale reset rows once, leaving the other calibrations intact.
        ids = np.flatnonzero(reset)
        strong = ids[params["strength"][ids] == 1.]
        params["mount"][strong] *= MOUNT_M / .003
        params["pitch"][strong] = np.interp(params["pitch"][strong], [-3., 3.], PITCH_DELTA)
        self.selected[ids] = False
        active = strong[self.rng.random(len(strong)) < STRESS_SHARE]
        if len(active):
            self.selected[active] = True
            ix = torch.from_numpy(active).to(self.device, non_blocking=True)
            coeff = self.rng.uniform(-1., 1., (len(ix), 4)) * [.02, .05, .05, .05]
            self.coefficients[ix] = torch.from_numpy(coeff.astype(np.float32)).to(self.device, non_blocking=True)
            self.holes[ix] = torch.rand(len(ix), *self.holes.shape[1:], device=self.device, generator=self.noise)

    def apply(self, raw, fresh, lanes):
        """In-place before either V25 path. Selection uses the existing CPU schedule."""
        rows = np.flatnonzero(self.selected[fresh])
        if not len(rows):
            return
        rows = torch.from_numpy(rows).to(self.device, non_blocking=True)
        ids = lanes[rows]
        z = raw.index_select(0, rows)
        valid = torch.isfinite(z) & (z >= NEAR) & (z < FAR)
        z.masked_fill_(~valid, FAR)
        # Detect edges before adding white noise to avoid classifying a flat floor
        # as an edge. Radius-one dilation matches a three-pixel neighbourhood.
        smooth = F.avg_pool2d(z[:, None], 3, 1, 1, count_include_pad=False)
        dx, dy = smooth.diff(dim=3).abs(), smooth.diff(dim=2).abs()
        grad = F.pad(dx, (1, 0)) + F.pad(dx, (0, 1)) + F.pad(dy, (0, 0, 1, 0)) + F.pad(dy, (0, 0, 0, 1))
        edge = F.max_pool2d(grad, 3, 1, 1)[:, 0] >= .08
        field = self.holes.index_select(0, ids)
        field.lerp_(torch.rand(field.shape, device=self.device, generator=self.noise), .1)
        self.holes.index_copy_(0, ids, field)
        hole = F.interpolate(field, size=RAW_SHAPE, mode="bilinear", align_corners=False)[:, 0] >= .58
        valid &= ~(edge & (torch.rand(z.shape, device=self.device, generator=self.noise) < .85))
        valid &= ~(hole & (torch.rand(z.shape, device=self.device, generator=self.noise) < .5))
        bias, c0, c1, c2 = self.coefficients[ids, :, None, None].unbind(1)
        # Only the polynomial's argument is capped. Preserve the full V25 range.
        d = z.clamp_max(2.)
        sigma = (c0 + d * (c1 + d * c2)).abs()
        z.add_(bias).addcmul_(sigma, torch.randn(z.shape, device=self.device, generator=self.noise))
        raw.index_copy_(0, rows, z.masked_fill_(~valid, FAR))


class SensorHistory:
    """Delay only the student's physical readings. Never delay its clock or previous output."""
    def __init__(self, legs, seed):
        self.rng = torch.Generator(device=legs.device).manual_seed(seed + 91301)
        self.lags = torch.zeros(legs.n, 2, device=legs.device)
        self.bounds = self.lags.new_tensor([NOISE[0]] * 3 + [NOISE[1]] * 3 + [NOISE[2]] * 12 + [NOISE[3]] * 12)
        self.valid = torch.zeros(legs.n, 1, dtype=torch.bool, device=legs.device)
        self.history = self.lags.new_zeros(2, legs.n, 30)
        self.pending = None

    def reset(self, ids, fb):
        draws = torch.rand(len(ids), 4, device=self.lags.device, generator=self.rng)
        # Keep every long-latency lane. Add a short path to the bypass population.
        short = (fb.obs_ticks[ids] == 0) & (draws[:, 2] < fb.intensity[ids])
        self.lags[ids] = torch.where(short[:, None], 2 + (7 * draws[:, :2]).floor(), 0.)
        extra = (fb.cmd_ticks[ids] == 0) & (draws[:, 3] < .5 * fb.intensity[ids])
        fb.cmd_ticks[ids] += extra.long()
        self.valid[ids] = False

    def record(self, legs):
        from t1.eth.rotations import quat_to_mat
        # Pre-substep 4/5 is 8/4 ms before the next control tick.
        q, dq = legs.qpos, legs.qvel
        self.history[4 - legs.substep].copy_(torch.cat((
            dq[:, 3:6], -quat_to_mat(q[:, 3:7])[:, 2], q[:, 7:].index_select(1, legs.actuated),
            dq[:, 6:].index_select(1, legs.actuated)), -1))
        if legs.substep == 4:
            self.valid.fill_(True)

    def apply(self, proprio, legs, preview):
        fb = legs.feedback
        _, rot, _, omega, q, qd = fb.sensed
        now = torch.cat(((rot.transpose(1, 2) @ omega[..., None]).squeeze(-1), -rot[:, 2],
                         q.index_select(1, legs.actuated), qd.index_select(1, legs.actuated)), -1)
        lag = torch.cat((self.lags[:, :1].expand(-1, 6), self.lags[:, 1:].expand(-1, 24)), -1) / 4.
        shift = (self.history[0] - now) * lag.clamp_max(1.)
        shift.addcmul_(self.history[1] - self.history[0], (lag - 1.).clamp_min(0.))
        if self.pending is None:
            self.pending = torch.empty_like(now).uniform_(-1., 1., generator=self.rng)
        proprio[:, :30] += torch.where(self.valid, shift, 0.) + self.pending * self.bounds * fb.intensity[:, None]
        # Match the controller's unit vector contract with perturbed IMU tilt.
        proprio[:, 3:6] = F.normalize(proprio[:, 3:6], dim=-1)
        if not preview:  # bootstrap and the next rollout must observe the same sample
            self.pending = None
