"""Read-only diagnostics of the actual action and its matching mjlab transition."""

from dataclasses import dataclass
from math import isqrt

import numpy as np
import torch
import warp as wp

from qyro_t1.contacts import ToyContacts
from t1 import robot
from t1.eth.rotations import yaw_mat
from t1.sim import SUBSTEPS, Simulator
from t1.world_reference import limit_action
from t1.task import Task

BODIES = (
    "FL-foot",
    "FR-foot",
    "RL-wheel",
    "RR-wheel",
    *(f"{leg}-shank" for leg in robot.LEGS),
    *(f"{leg}-thigh" for leg in robot.LEGS),
    "base",
)


class PlayTask(Task):
    """Tap the actual policy scan call, without running another FPM or choosing a reward target."""

    @classmethod
    def from_task(cls, task):
        """Share the loaded actor's terrain and gait without resampling the Lab scene."""
        view = cls.__new__(cls)
        vars(view).update(vars(task))
        return view

    def proprio(self, state, prev, phase, remaining=None, *, legacy=False, route=None):
        self.observed = super().proprio(state, prev, phase, remaining=remaining, legacy=legacy, route=route)
        return self.observed

    def scan(self, state, offsets, *, patch=None):
        patch = self.patch if patch is None else patch
        values = super().scan(state, offsets, patch=patch)
        self.scan_values = values
        # Offsets have already been rotated from yaw-local to world XY by Learner._scan.
        self.scan_feet = self.feet(state)
        xy = self.scan_feet[..., :2] + offsets
        rotation = yaw_mat(state[1])[..., :2, :2].transpose(-1, -2)
        points = xy.unsqueeze(-2) + (patch @ rotation).unsqueeze(-3)
        self.scan_xyz = torch.cat((points, self.hm.query(points)[..., None]), -1)
        return values

    def scan_frame(self, fpm_active):
        centers = array(self.scan_feet)
        centers[:, 2] += np.asarray(robot.RADII)
        return FootScan(array(self.scan_xyz), centers, fpm_active)


@dataclass
class FootScan:
    xyz: np.ndarray
    centers: np.ndarray
    fpm_active: bool


class PlaySimulator(Simulator):
    """For display only, locate each group's resultant using force-weighted contact positions."""

    def __init__(
        self, task, kd, mixed_start=False, limit_n=None, *, dynamics_seed=None, dr_profile=None, fan_seed=None, steps=900,
        continue_on_contact=False, contact_cone="pyramidal", firm_floor=False,
    ):
        self.limit_n = limit_n
        self.continue_on_contact = continue_on_contact
        self.toy_contacts = None
        super().__init__(
            task, 1, "cpu", kd, mixed_start=mixed_start, episode_steps=steps,
            replay_dynamics_seed=dynamics_seed, replay_profile=dr_profile, replay_fan_seed=fan_seed,
            replay_cone=contact_cone, replay_firm_floor=firm_floor,
        )
        self.positions = wp.to_torch(self.sim.wp_data.contact.pos)
        self.weighted = torch.zeros(13, 4)

    def forces(self):
        result = super().forces()
        if self.toy_contacts is not None:
            self.substep += 1
            pairs = self.groups[self.geom.long().clamp(0, len(self.groups) - 1)]
            self.toy_contacts.sample(
                self.substep, pairs, self.world, self.ids < self.count[0], self.wrench[:, :3]
            )
        n = int(self.count[0])
        if n:
            pair = self.groups[self.geom[:n].long()]
            use = (pair[:, 0] < 0) ^ (pair[:, 1] < 0)
            indices = pair[use].amax(-1)
            f = self.wrench[:n, :3][use].norm(dim=-1, keepdim=True)
            self.weighted.index_add_(0, indices, torch.cat((self.positions[:n][use] * f, f), -1))
        return result

    def step(self, action):
        self.weighted.zero_()
        self.substep = 0
        if self.limit_n is not None:
            self.toy_contacts = ToyContacts(1, self.device, self.limit_n)
        row, info = super().step(action)
        if self.toy_contacts is not None and self.continue_on_contact:
            # Retain first-contact telemetry without ending a continuing route.
            hit = self.toy_contacts
            info.update(
                toy_termination=torch.zeros_like(row["done"]), peak_toy_force_n=hit.peak,
                first_toy_substep=hit.first, first_toy_body=hit.body, first_toy_force_n=hit.first_force,
            )
        elif self.toy_contacts is not None:
            old = row["done"]
            row["reward"], row["done"] = self.toy_contacts.terminate(row["reward"], old, info)
            if bool((row["done"] & ~old).any()):
                self.reset()
        return row, info


def array(tensor):
    return tensor[0].detach().cpu().numpy().copy()


@dataclass
class Frame:
    # World coordinates. The FPM output is XY only. Z comes from the height query.
    obs: np.ndarray
    scan: np.ndarray | None
    xyz: np.ndarray | None
    centers: np.ndarray
    axes: np.ndarray
    point: np.ndarray
    gap: np.ndarray
    predicted: np.ndarray | None
    load: np.ndarray | None
    predicted_state: tuple | None
    measured: np.ndarray | None = None
    measured_point: np.ndarray | None = None
    errors: np.ndarray | None = None
    legacy: bool = False
    fpm_active: bool = True
    remaining_s: float = 0.
    wheel_point: np.ndarray | None = None
    wheel_gap: np.ndarray | None = None
    wheel_force: np.ndarray | None = None
    wheel_torque: np.ndarray | None = None
    measured_wheel: np.ndarray | None = None
    measured_torque: np.ndarray | None = None


    @property
    def fpm(self):
        return None if self.xyz is None else self.xyz[:, self.xyz.shape[1] // 2]

    def finish(self, env, row):
        # Match s_t,a_t to the *same* training targets as the supervised world model.
        self.measured = array(row["forces"])
        toy = array(row["wheel_toy_forces"])
        floor = array(row["wheel_forces"])[:, :1] - toy[:, :1]
        self.measured_wheel = np.concatenate((floor, toy), axis=1)
        self.measured_torque = array(row["wheel_torque"])
        mass = env.weighted[:, 3:].numpy()
        self.measured_point = np.where(
            mass > 1e-7, env.weighted[:, :3].numpy() / np.maximum(mass, 1e-7), self.point
        )
        if self.predicted_state is not None:
            self.errors = np.array(
                [(self.predicted_state[k] - row["next_s"][k]).norm().item() for k in (0, 2, 3)]
            )

    def report(self):
        return dict(
            proprio=self.obs.tolist(),
            actor_command=self.obs[51:].tolist(),
            remaining_s=self.remaining_s,
            fpm_active=self.fpm_active,
            fpm_xyz_m=None if not self.fpm_active or self.fpm is None else self.fpm.tolist(),
            scan_xyz_m=None if self.xyz is None else self.xyz.tolist(),
            scan_input=None if self.scan is None else self.scan.tolist(),
            bodies=list(BODIES),
            wm_force_N=None if self.predicted is None else self.predicted.tolist(),
            mj_force_N=None if self.measured is None else self.measured.tolist(),
            wm_contact_xyz_m=self.point.tolist(),
            wheel_contact_xyz_m=self.wheel_point.tolist(),
            wheel_gap_m=self.wheel_gap.tolist(),
            wm_wheel_force_N=None if self.wheel_force is None else self.wheel_force.tolist(),
            mj_wheel_force_N=None if self.measured_wheel is None else self.measured_wheel.tolist(),
            wm_wheel_torque_Nm=None if self.wheel_torque is None else self.wheel_torque.tolist(),
            mj_wheel_torque_Nm=None if self.measured_torque is None else self.measured_torque.tolist(),
            mj_force_centroid_m=None
            if self.measured_point is None
            else self.measured_point.tolist(),
            wm_load=None if self.load is None else self.load.tolist(),
            next_state_errors_m_mps_radps=None if self.errors is None else self.errors.tolist(),
        )


@torch.no_grad()
def predict(env, model, state):
    """Make one actual decision and a separate feed-forward physics prediction."""
    task = env.task
    xyz = scan = force = load = successor = None
    observed = env.feedback.observe(state) if env.feedback is not None else state
    if model is None:
        task.proprio(observed, env.prev, env.phase, remaining=env.remaining, route=env.route)
        action = torch.zeros_like(env.prev)
    else:
        action = model.act(observed, env.prev, env.phase, env.held, remaining=env.remaining, route=env.route)
        xyz = array(task.scan_xyz)
        side = isqrt(xyz.shape[1])
        scan = array(task.scan_values).reshape(4, side, side)
    action = limit_action(task, task.advance(env.phase), action)
    terrain, geo = task.wm_inputs(state)
    points, gaps = array(geo["x"]), array(geo["phi"])
    wheel_point, wheel_gap = array(geo["wheel"]["point"]), array(geo["wheel"]["gap"])
    # The 13-body summary keeps one representative point per wheel. The
    # viewer and dump retain the actual independent patches and forces.
    closest = (np.arange(2), wheel_gap.argmin(axis=-1))
    points[2:4], gaps[2:4] = wheel_point[closest], wheel_gap[closest]
    wheel_force = wheel_torque = None
    # Policy-only playback is valid without a deploy reset. Never feed raw
    # actions to a torque-conditioned WM or fabricate nominal DR features.
    if model is not None and model.wm_available and (not model.physics_dim or env.feedback is not None):
        dr = {}
        if env.feedback is not None:
            dr.update(wheel_params=env.dynamics.wheel_params(),
                      dr_prev_target=env.feedback.previous_target,
                      dr_delay=env.feedback.cmd_ticks[:, None] / SUBSTEPS)
            if model.physics_dim:
                dr["dr_physics"] = env.dynamics.physics_context()
        prediction, _ = model._transition(
            state, action, env.prev, env.phase, dr, dr.get("dr_prev_target"),
            model._physics_latent(dr), inputs=(terrain, geo),
        )
        successor, _, f, prob, wheel = prediction
        wheel_force, wheel_torque = array(wheel["force"]), array(wheel["torque"])
        force, load = array(f), array(prob)
    foot, body, _, axes = robot.kinematics(state[0], state[1], state[4])
    centers = array(foot)
    centers[:, 2] += np.array(robot.RADII)
    frame = Frame(
        array(task.observed),
        scan,
        xyz,
        np.vstack([centers, array(body)]),
        array(axes)[[9, 13]],
        points,
        gaps,
        force,
        load,
        successor,
        legacy=model is not None and model.legacy,
        fpm_active=model is not None and model.fpm_active,
        remaining_s=float(env.remaining[0]),
        wheel_point=wheel_point, wheel_gap=wheel_gap, wheel_force=wheel_force, wheel_torque=wheel_torque,
    )
    return action, frame
