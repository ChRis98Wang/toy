"""T1 per-episode dynamics shared by mjlab training, paired evaluation and replay."""

import math

import torch

from .compile_utils import compile_cuda
from .domain import DYNAMICS_VERSION, sub_seed
from .eth.rotations import quat_to_mat
from .physics_context import pack_context, torque_limits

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


@compile_cuda
def _pulse_wrench(base_quat, pulse, tick, start, pulse_ticks):
    """Pure body-to-world conversion. Keep the solver write and clocks in eager mode."""
    age = tick - start
    weight = (pulse_ticks - age).clamp(0, 1) * (age >= 0)
    local = (pulse * weight[:, None]).view(-1, 2, 3)
    return torch.bmm(local, quat_to_mat(base_quat).transpose(1, 2)).flatten(1)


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
        self.wrench.copy_(_pulse_wrench(
            base_quat, self.pulse, self.tick, self.start, self.pulse_ticks
        ))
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


# Broader, uncalibrated simulation priors. Keep the v2 draws above reproducible.
DEPLOY_SCALE = (0.8, 1.2)
BASE_PAYLOAD_KG = (-0.5, 1.0)
MOTOR_SCALE = (0.9, 1.2)
PD_OFFSET_RAD = 0.01
DEPLOY_COM_M = 0.010
# Additive terms keep nominally zero MJCF coefficients randomizable. Units
# are N m s/rad, kg m² (reflected to the joint) and N m, respectively.
LEG_ADDITIONS = {"dof_damping": 0.05, "dof_armature": 0.002, "dof_frictionloss": 0.10}
DEPLOY_FIELDS = MODEL_FIELDS + tuple(LEG_ADDITIONS)
LOW_MU = (0.1, 1.5)
HIGH_MU = (1.5, 4.5)
LOW_MU_SHARE = 0.75
ROLLING_RATIO = (0.005, 0.03)
WEAK_SHARE = 0.25
WEAK_SCALE = 0.2
PULSE_PERIOD_S = (3.0, 6.0)
INITIAL_LEG_RAD = 0.2
INITIAL_WHEEL_RAD_S = 2.0


class DeployDynamics(EpisodeDynamics):
    """Randomize the real solver per reset. Keep the two wheel joints passive."""

    def __init__(self, sim, *, seed, paired, episode_ticks):
        from . import robot
        from .domain import DEPLOY_VERSION

        super().__init__(sim, seed=seed, paired=paired, episode_ticks=episode_ticks)
        self.seed = sub_seed(seed, "paired-deploy" if paired else "train-deploy",
                             version=DEPLOY_VERSION)
        self.rng.manual_seed(self.seed)
        m = sim.mj_model
        if m.geom_condim[self.floor] != 6:
            raise ValueError("Deploy needs a condim=6 floor for rolling friction")
        self.radius = robot.RADII[2]
        self.leg_dofs = [6 + i for i in robot.ACTUATED_INDICES]
        self.wheel_dofs = [6 + i for i in robot.WHEEL_INDICES]
        self.wheel_links = m.dof_bodyid[self.wheel_dofs].tolist()
        if m.body_mass[self.base] * DEPLOY_SCALE[0] + BASE_PAYLOAD_KG[0] <= 0:
            raise ValueError("Base too light for the deploy payload range")
        # The wheel is a leaf. Scaling its mass and principal inertias by a
        # common factor scales all of M_ii except the fixed rotor armature.
        if hasattr(sim.mj_data, "qM"):
            inertia = sim.mj_data.qM[m.dof_Madr[self.wheel_dofs]]
        else:
            import mujoco
            import numpy as np
            dense = np.empty((m.nv,m.nv))
            mujoco.mj_fullM(m, sim.mj_data, dense)
            inertia = dense[self.wheel_dofs,self.wheel_dofs]
        self.fixed_share = torch.as_tensor(
            m.dof_armature[self.wheel_dofs] / inertia, dtype=torch.float32, device=self.device
        )
        # Keep the Python lists above for NumPy model inspection. Index live
        # solver arrays only with device tensors, including during partial resets.
        self._leg_dofs = torch.tensor(self.leg_dofs, device=self.device)
        self._leg_qpos = self._leg_dofs + 1
        self._wheel_dofs = torch.tensor(self.wheel_dofs, device=self.device)
        self._wheel_axes = torch.tensor(robot.WHEEL_INDICES, device=self.device)
        self._wheel_links = torch.tensor(self.wheel_links, device=self.device)
        self._hub_offset = None
        self.hub_guard = torch.zeros(sim.num_envs, dtype=torch.bool, device=self.device)
        self._wheel_mass = self._wheel_links - 1
        self._wheel_default = sim.get_default_field("body_inertia")[self._wheel_links, 0]
        self.intensity = torch.ones_like(self.restitution)
        self.payload = torch.zeros_like(self.restitution)
        self.motor = self.pulse.new_ones(sim.num_envs, 12)
        self.offset = torch.zeros_like(self.motor)
        self.init_leg = torch.zeros_like(self.motor)
        self.init_wheel = self.pulse.new_zeros(sim.num_envs, 2)
        self.init_lift = torch.zeros_like(self.restitution)
        self.period = torch.ones_like(self.tick)
        self.period_bounds = tuple(round(s / m.opt.timestep) for s in PULSE_PERIOD_S)
        toy = [i for i in range(m.ngeom) if m.geom(i).name.split("/")[-1].startswith("toy_")]
        self.toy_xyz = self.pulse.new_tensor(m.geom_pos[toy])
        self.toy_radius = self.pulse.new_tensor(m.geom_rbound[toy])
        self._physics = None  # Allocate only for the physics-conditioned WM.

    def reset(self, ids):
        if not len(ids):
            return
        rows = 1 if self.paired else len(ids)
        if self.paired:
            self.rng.manual_seed(self.seed)

        def uniform(bounds=(0., 1.), *shape):
            return torch.empty((rows, *shape), device=self.rng.device).uniform_(
                *bounds, generator=self.rng
            ).to(self.device)

        strength = torch.where(uniform() < WEAK_SHARE, WEAK_SCALE, 1.)
        self.intensity[ids] = strength
        scale = strength[:, None]
        default = self.sim.get_default_field
        model = self.sim.model
        count = self.sim.mj_model.nbody - 1
        mass = 1 + scale * (uniform(DEPLOY_SCALE, count) - 1)
        inertia = 1 + scale * (uniform(DEPLOY_SCALE, count) - 1)
        com = scale[..., None] * uniform((-DEPLOY_COM_M, DEPLOY_COM_M), count, 3)
        wheel = self._wheel_mass
        mass[:, wheel] = inertia[:, wheel]
        com[:, wheel] = 0  # Do not introduce an eccentric spinning mass.
        base_com = getattr(self, "base_com_m", DEPLOY_COM_M)
        if base_com != DEPLOY_COM_M:
            com[:, self.base - 1] *= base_com / DEPLOY_COM_M
        payload = strength * uniform(getattr(self, "payload_kg", BASE_PAYLOAD_KG))
        self.payload[ids] = payload
        link_mass = default("body_mass")[1:] * mass
        link_mass[:, self.base - 1] += payload
        model.body_mass[ids, 1:] = link_mass
        model.body_inertia[ids, 1:] = default("body_inertia")[1:] * inertia[..., None]
        model.body_ipos[ids, 1:] = default("body_ipos")[1:] + com

        # Position servo effort = motor * (kp * (ctrl - q + offset) - kd * qdot).
        # The bias goes inside the PD error, separate from sensor zero offsets.
        motor = 1 + scale * (uniform(getattr(self, "motor_scale", MOTOR_SCALE), 12) - 1)
        kp, kd = (1 + scale[:, None] * (uniform(GAIN_SCALE, 2, 12) - 1)).unbind(1)
        offset = scale * uniform((-PD_OFFSET_RAD, PD_OFFSET_RAD), 12)
        self.motor[ids], self.offset[ids] = motor, offset
        gain = default("actuator_gainprm")[:, 0] * kp * motor
        model.actuator_gainprm[ids, :, 0] = gain
        model.actuator_biasprm[ids, :, 0] = gain * offset
        model.actuator_biasprm[ids, :, 1] = -gain
        model.actuator_biasprm[ids, :, 2] = default("actuator_biasprm")[:, 2] * kd * motor
        for field, upper in LEG_ADDITIONS.items():
            nominal = default(field)[self._leg_dofs]
            varied = nominal * uniform(DEPLOY_SCALE, 12) + uniform((0., upper), 12)
            getattr(model, field)[ids[:, None], self._leg_dofs] = nominal + scale * (varied - nominal)

        mu = torch.where(uniform() < LOW_MU_SHARE, uniform(LOW_MU), uniform(HIGH_MU))
        model.geom_friction[ids, self.floor, 0] = 1 + strength * (mu - 1)
        # MuJoCo's rolling coefficient has units of length (torque / load).
        # Treat the reference range as a dimensionless prior, not a measured match.
        rolling = ROLLING_RATIO[0] + strength * (uniform(ROLLING_RATIO) - ROLLING_RATIO[0])
        model.geom_friction[ids, self.floor, 2] = rolling * self.radius
        e = strength * uniform(GROUND_RESTITUTION)
        self.restitution[ids] = e
        model.geom_solref[ids, self.floor, 1] = damping_ratio(e)

        self.init_leg[ids] = scale * uniform((-INITIAL_LEG_RAD, INITIAL_LEG_RAD), 12)
        self.init_wheel[ids] = scale * uniform((-INITIAL_WHEEL_RAD_S, INITIAL_WHEEL_RAD_S), 2)
        self.tick[ids] = 0
        self.wrench[ids] = 0
        lo, hi = self.period_bounds
        period = torch.randint(lo, hi + 1, (rows,), device=self.rng.device, generator=self.rng)
        period = period.to(self.device)
        self.period[ids] = period
        self.start[ids] = (uniform() * period.clamp_max(self.latest_start + 1)).long()
        self.pulse[ids] = scale * uniform((-1., 1.), 6) * self.bounds
        if self._physics is not None:
            self._physics[ids] = self._read_physics(ids)

    def _read_physics(self, ids):
        """Read back the live per-world solver fields after a deploy reset."""
        default, model = self.sim.get_default_field, self.sim.model
        payload = self.payload[ids]
        mass = model.body_mass[ids, 1:]  # Tensor indexing makes this an independent copy.
        mass[:, self.base - 1] -= payload
        mass = mass / default("body_mass")[1:].clamp_min(1e-12)
        inertia = model.body_inertia[ids, 1:, 0] / default("body_inertia")[1:, 0].clamp_min(1e-12)
        ratio = self.fixed_share + (1 - self.fixed_share) * inertia[:, self._wheel_mass]
        passive = []
        for field, upper in LEG_ADDITIONS.items():
            nominal = default(field)[self._leg_dofs]
            actual = getattr(model, field)[ids[:, None], self._leg_dofs]
            passive.append((actual - nominal) / (.2 * nominal + upper))
        return pack_context(
            kp=model.actuator_gainprm[ids, :, 0], kd=-model.actuator_biasprm[ids, :, 2],
            offset=self.offset[ids], limits=self._physics_limits, mass=mass, inertia=inertia,
            com=model.body_ipos[ids, 1:] - default("body_ipos")[1:], payload=payload,
            passive=passive, restitution=self.restitution[ids],
            wheel=torch.cat((ratio, model.geom_friction[ids, self.floor, :3:2]), dim=-1),
        )

    def physics_context(self):
        """Snapshot the old episode's parameters before automatic partial resets."""
        if self._physics is None:
            # A first inference-mode rollout can be followed by ordinary resets.
            with torch.inference_mode(False), torch.no_grad():
                self._physics_limits = torque_limits(self.sim.mj_model, self.device)
                self._physics = self._read_physics(torch.arange(self.sim.num_envs, device=self.device))
        return self._physics.clone()

    def apply(self, base_quat):
        super().apply(base_quat)
        # Only advance this lane's schedule once its 50 ms pulse has ended.
        self.start.add_(self.period * (self.tick == self.start + math.ceil(self.pulse_ticks)))

    def _rear_hubs_close(self, origins, axle):
        if self._hub_offset is None:
            m = self.sim.mj_model
            # Inboard shank cylinders are coaxial with the wheel joints. Use
            # the solver's own offsets and sizes, including the left/right signs.
            prefix = "robot/" if m.body(1).name.startswith("robot/") else ""
            hubs = [m.geom(prefix + leg + "_knee_1").id for leg in ("RL", "RR")]
            self._hub_offset = self.pulse.new_tensor(m.geom_pos[hubs, 1] - m.body_pos[self.wheel_links, 1])
            self._hub_radius, self._hub_half = self.pulse.new_tensor(m.geom_size[hubs, :2]).unbind(-1)
        # A floor-safe joint draw can still put the rear hubs inside each
        # other. Require a separating plane along their centre line, with
        # 1 mm clearance. Only reset candidates are filtered, never actions.
        hub = origins + self._hub_offset[:, None] * axle
        delta = hub[:, 0] - hub[:, 1]
        normal = torch.nn.functional.normalize(delta, dim=-1)
        cosine = (normal[:, None] * axle).sum(-1).abs().clamp_max(1)
        extent = self._hub_half * cosine + self._hub_radius * (1 - cosine.square()).sqrt()
        return delta.norm(dim=-1) < extent.sum(-1) + .001

    def initialise(self, ids):
        """Called after nominal spawn selection. Avoid burying a tilted rim at reset."""
        from . import robot

        if not len(ids):
            return
        data = self.sim.data
        pose = data.qpos[ids]
        leg = self._leg_qpos
        home = pose[:, leg]
        from .leg_ik import limits
        lo, hi = limits(pose)
        pose[:, leg] = (home + self.init_leg[ids]).clamp(lo.flatten(), hi.flatten())
        pos, rot, q = pose[:, :3], quat_to_mat(pose[:, 3:7]), pose[:, 7:]
        feet, _, origins, axes = robot.kinematics(pos, rot, q)
        axle = axes[:, self._wheel_axes]
        unsafe = self._rear_hubs_close(origins[:, self._wheel_axes], axle)
        self.hub_guard[ids] = unsafe
        z = feet[..., 2].clone()
        # Support of a finite cylinder along world -Z, including both rim edges.
        az = axle[..., 2].abs().clamp_max(1)
        z[:, 2:] += robot.RADII[2] * (1 - (1 - az.square()).sqrt()) - 0.015 * az
        lift = (0.001 - z.amin(-1)).clamp_min(0)
        pose[:, 2] += lift
        if self.toy_xyz.numel():
            # Mixed starts were collision-checked at the nominal pose. Keep
            # that pose when the jittered limb probes might enter a toy.
            _, probes, radii = robot.toy_probes(pos, rot, q, whole_body=True)
            distance = torch.cdist(probes, self.toy_xyz, compute_mode="donot_use_mm_for_euclid_dist")
            near = (distance <= radii[:, None] + self.toy_radius + 0.005).any(dim=(1, 2))
            unsafe = unsafe | near
        pose = torch.where(unsafe[:, None], data.qpos[ids], pose)
        lift = torch.where(unsafe, 0., lift)
        data.qpos[ids] = pose
        data.qvel[ids[:, None], self._wheel_dofs] = self.init_wheel[ids]
        self.init_leg[ids] = pose[:, leg] - home
        self.init_lift[ids] = lift

    def wheel_params(self):
        """WM inputs [RL, RR effective inertia ratios, floor mu, rolling lever in m]."""
        m = self.sim.model
        factor = m.body_inertia[:, self._wheel_links, 0] / self._wheel_default
        ratio = self.fixed_share + (1 - self.fixed_share) * factor
        return torch.cat((ratio, m.geom_friction[:, self.floor, :3:2]), -1)

    def report(self):
        data = super().report()
        data["domains"].update({
            "weak_episode_share": WEAK_SHARE,
            "weak_scale_about_nominal": WEAK_SCALE,
            "mass_scale": DEPLOY_SCALE,
            "base_added_mass_kg_after_scale": BASE_PAYLOAD_KG,
            "principal_inertia_scale": DEPLOY_SCALE,
            "com_offset_m_per_axis": (-DEPLOY_COM_M, DEPLOY_COM_M),
            "wheels": "mass and inertia scaled together, COM and passive joint properties fixed",
            "leg_motor_scale": MOTOR_SCALE,
            "leg_pd_offset_rad": (-PD_OFFSET_RAD, PD_OFFSET_RAD),
            "leg_passive_scale": DEPLOY_SCALE,
            "leg_passive_add_uniform_zero_to_si": LEG_ADDITIONS,
            "floor_friction": (LOW_MU[0], HIGH_MU[1]),
            "floor_friction_mixture": ((LOW_MU_SHARE, LOW_MU), (1 - LOW_MU_SHARE, HIGH_MU)),
            "floor_priority": 1,
            "floor_condim": 6,
            "floor_torsion_lever_m": float(self.sim.mj_model.geom_friction[self.floor, 1]),
            "floor_rolling_ratio_prior": ROLLING_RATIO,
            "floor_rolling_lever_m": tuple(x * self.radius for x in ROLLING_RATIO),
            "rolling_model": "ratio times rear radius, weak draws shrink to lower limit. Applies to all floor contacts",
            "pulse_period_s": PULSE_PERIOD_S,
            "initial_leg_offset_rad": (-INITIAL_LEG_RAD, INITIAL_LEG_RAD),
            "initial_wheel_speed_rad_s": (-INITIAL_WHEEL_RAD_S, INITIAL_WHEEL_RAD_S),
            "initial_pose_guard": "joint limits, floor lift, nominal pose near toys or overlapping rear hubs",
        })
        m = self.sim.model
        samples = {
            "intensity": self.intensity,
            "base_added_mass_kg": self.payload,
            "leg_motor_scale": self.motor,
            "leg_pd_offset_rad": self.offset,
            "leg_servo_bias_nm": m.actuator_biasprm[..., 0],
            **{name: getattr(m, name)[:, self._leg_dofs] for name in LEG_ADDITIONS},
            "wheel_damping": m.dof_damping[:, self._wheel_dofs],
            "floor_rolling_lever_m": m.geom_friction[:, self.floor, 2],
            "wheel_inertia_ratios": self.wheel_params()[:, :2],
            "initial_leg_offset_rad": self.init_leg,
            "initial_wheel_speed_rad_s": self.init_wheel,
            "initial_base_lift_m": self.init_lift,
            "initial_rear_hub_guard": self.hub_guard,
            "pulse_period_ticks": self.period,
        }
        data["readback_first_lanes"].update({
            name: value[:4].detach().cpu().tolist() for name, value in samples.items()
        })
        data["unmodeled"] = ["physical depth/ToF", "explicit WM torsion about the floor normal"]
        return data
