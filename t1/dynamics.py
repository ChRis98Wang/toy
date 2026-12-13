"""T1 per-episode dynamics shared by mjlab training, paired evaluation and replay."""

import math

import torch

from .domain import DYNAMICS_VERSION, sub_seed
from .eth.rotations import quat_to_mat

# Match the T1 Newton reference ranges in SI units. These are simulation priors.
GAIN_SCALE = (0.8, 1.2)
INERTIAL_SCALE = (0.9, 1.1)
COM_BOUND_M = 0.003
GROUND_FRICTION = (0.5, 4.5)
GROUND_RESTITUTION = (0.0, 0.5)
FORCE_BOUND_N = (1.0, 1.0, 1.0)
TORQUE_BOUND_NM = (12.5, 3.0, 3.0)
PULSE_DURATION_S = 0.050
MODEL_FIELDS = (
    "body_mass",
    "body_inertia",
    "body_ipos",
    "actuator_gainprm",
    "actuator_biasprm",
    "geom_friction",
    "geom_solref",
)


def damping_ratio(restitution):
    """Linear damped-impact approximation, not a measured MuJoCo bounce coefficient."""
    decay = -restitution.clamp_min(1e-12).log()
    ratio = decay / torch.sqrt(math.pi**2 + decay.square())
    return torch.where(restitution > 0, ratio, 1.0)


class EpisodeDynamics:
    """Own the base wrench channel and randomize only the lanes being reset."""

    def __init__(self, sim, *, seed, paired, episode_ticks):
        self.sim = sim
        native = sim.mj_model
        self.device = sim.data.qpos.device
        self.paired = paired
        self.seed = sub_seed(
            seed,
            "paired-dynamics" if paired else "train-dynamics",
            version=DYNAMICS_VERSION,
        )
        # Evaluation draws on CPU so a local replay can reproduce CUDA evaluation inputs.
        self.rng = torch.Generator(device="cpu" if paired else self.device).manual_seed(
            self.seed
        )
        prefix = "robot/" if native.body(1).name.startswith("robot/") else ""
        self.base = native.body(prefix + "BASELINK").id
        self.floor = native.geom(prefix + "floor").id
        if (
            native.nu != 12
            or native.nbody != 18
            or native.geom_priority[self.floor] != 1
        ):
            raise ValueError("Expected one T1, 12 leg actuators and a priority-1 floor")
        self.pulse_ticks = PULSE_DURATION_S / native.opt.timestep
        self.latest_start = max(0, episode_ticks - math.ceil(self.pulse_ticks))
        self.tick = torch.zeros(sim.num_envs, dtype=torch.long, device=self.device)
        self.start = torch.zeros_like(self.tick)
        self.restitution = torch.zeros(sim.num_envs, device=self.device)
        self.bounds = torch.tensor(
            (*FORCE_BOUND_N, *TORQUE_BOUND_NM), device=self.device
        )
        self.pulse = torch.zeros((sim.num_envs, 6), device=self.device)
        self.wrench = sim.data.xfrc_applied[:, self.base, :]

    def reset(self, ids):
        if not len(ids):
            return
        # Paired controllers, phases and replay all see the very same draw for a seed.
        rows = 1 if self.paired else len(ids)
        if self.paired:
            self.rng.manual_seed(self.seed)

        def sample(bounds, *shape):
            lo, hi = bounds
            values = torch.empty((rows, *shape), device=self.rng.device)
            return values.uniform_(lo, hi, generator=self.rng).to(self.device)

        default = self.sim.get_default_field
        model = self.sim.model
        links = self.sim.mj_model.nbody - 1  # Keep the world body fixed.
        model.body_mass[ids, 1:] = default("body_mass")[1:] * sample(
            INERTIAL_SCALE, links
        )
        model.body_inertia[ids, 1:] = default("body_inertia")[1:] * sample(
            INERTIAL_SCALE, links, 1
        )
        model.body_ipos[ids, 1:] = default("body_ipos")[1:] + sample(
            (-COM_BOUND_M, COM_BOUND_M), links, 3
        )

        # XML position servo: kp * ctrl - kp * q - kd * qdot. Leave limits and wheels alone.
        kp, kd = sample(GAIN_SCALE, 2, self.sim.mj_model.nu).unbind(1)
        model.actuator_gainprm[ids, :, 0] = default("actuator_gainprm")[:, 0] * kp
        model.actuator_biasprm[ids, :, 1] = default("actuator_biasprm")[:, 1] * kp
        model.actuator_biasprm[ids, :, 2] = default("actuator_biasprm")[:, 2] * kd
        model.geom_friction[ids, self.floor, 0] = sample(GROUND_FRICTION)
        e = sample(GROUND_RESTITUTION)
        self.restitution[ids] = e
        model.geom_solref[ids, self.floor, 1] = damping_ratio(e)

        self.tick[ids] = 0
        self.wrench[ids] = 0
        self.start[ids] = torch.randint(
            self.latest_start + 1, (rows,), device=self.rng.device, generator=self.rng
        ).to(self.device)
        self.pulse[ids] = sample((-1.0, 1.0), 6) * self.bounds

    def apply(self, base_quat):
        # 50 ms at 250 Hz = 12 full steps and half amplitude on step 13.
        age = self.tick - self.start
        weight = (self.pulse_ticks - age).clamp(0, 1) * (age >= 0)
        local = (self.pulse * weight[:, None]).view(-1, 2, 3)
        world = torch.bmm(local, quat_to_mat(base_quat).transpose(1, 2))
        self.wrench.copy_(world.flatten(1))
        self.tick.add_(1)

    def report(self):
        m = self.sim.model

        def lanes(tensor):
            return tensor[:4].detach().cpu().tolist()

        return {
            "sample": "shared per seed"
            if self.paired
            else "independent per environment reset",
            "dynamics_seed": self.seed,
            "domains": {
                "mass_scale": INERTIAL_SCALE,
                "principal_inertia_scale": INERTIAL_SCALE,
                "com_offset_m_per_axis": (-COM_BOUND_M, COM_BOUND_M),
                "leg_kp_scale": GAIN_SCALE,
                "leg_kd_scale": GAIN_SCALE,
                "floor_friction": GROUND_FRICTION,
                "floor_restitution_target": GROUND_RESTITUTION,
                "restitution_model": "linear impact approximation via solref damping ratio",
                "pulse_force_abs_n": FORCE_BOUND_N,
                "pulse_torque_abs_nm": TORQUE_BOUND_NM,
                "pulse_duration_s": PULSE_DURATION_S,
                "pulse_ticks": self.pulse_ticks,
            },
            "readback_first_lanes": {
                "body_mass_kg": lanes(m.body_mass[:, 1:]),
                "body_principal_inertia_kg_m2": lanes(m.body_inertia[:, 1:]),
                "body_com_m": lanes(m.body_ipos[:, 1:]),
                "leg_kp": lanes(m.actuator_gainprm[:, :, 0]),
                "leg_kd": lanes(-m.actuator_biasprm[:, :, 2]),
                "floor_friction": lanes(m.geom_friction[:, self.floor, 0]),
                "floor_restitution_target": lanes(self.restitution),
                "floor_solref": lanes(m.geom_solref[:, self.floor]),
                "pulse_start_tick": lanes(self.start),
                "pulse_force_n_torque_nm_body_frame": lanes(self.pulse),
            },
            "unmodeled": [
                "physical depth/ToF",
                "additional initial-state noise",
                "sensor delay/noise",
            ],
        }
