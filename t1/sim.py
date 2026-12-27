"""mjlab/MuJoCo Warp simulation and force-supervised transition collection."""

from __future__ import annotations

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from . import robot, waypoints
from .course import scene_xml
from .dynamics import DeployDynamics, EpisodeDynamics
from .eth.rotations import quat_to_mat
from .feedback import Feedback
from .wheel_labels import WheelLabels
from .world_reference import WIDTH, limit_action

LEGS = ("FL", "FR", "RL", "RR")
DT = 0.02
SUBSTEPS = 5


def replay_waypoint_mode(checkpoint, override=None):
    """A missing mode denotes the original straight course."""
    ck = checkpoint or {}
    mode = override or ck.get("waypoint_mode", ck.get("task", {}).get("waypoint_mode", "straight"))
    if mode != "fan" and ck.get("record", {}).get("adaptive_speed"):
        raise ValueError("Adaptive teachers require --waypoint-mode fan")
    return mode


def replay_task_config(ck):
    """Recover the scene and the policy's foothold preview from the same checkpoint."""
    keys = ("finish_lead_m", "fan_fov_deg", "toy_shapes", "adaptive_speed", "teacher_v2")
    saved = ck.get("record", {})
    return {**ck["task"], **{k: saved[k] for k in keys if k in saved}}


def create_model(toys, wheel_kd=0.5, *, dr_profile=None, dynamics=False, contact_cone="pyramidal"):
    if contact_cone not in ("pyramidal", "elliptic"):
        raise ValueError("Unknown contact cone")
    if dr_profile is None:
        dr_profile = "dynamics" if dynamics else "off"
    model = mujoco.MjModel.from_xml_string(
        scene_xml(robot.robot_xml(wheel_kd), toys, dr_profile=dr_profile)
    )
    from mjlab.sim import MujocoCfg
    cfg = MujocoCfg(timestep=DT / SUBSTEPS, iterations=12, ls_iterations=8, ccd_iterations=32, cone=contact_cone)
    cfg.apply(model)
    names = tuple(model.joint(int(j)).name for j in model.actuator_trnid[:, 0])
    if model.nu != 12 or names != tuple(robot.ACTUATED_JOINT_NAMES):
        raise ValueError(f"Unexpected leg controls {names}")
    return model, cfg


def contact_groups(m):
    """Group geometry IDs in ETH ordering. All world geoms are ground or toys."""
    groups = []
    for i in range(m.ngeom):
        body = m.body(int(m.geom_bodyid[i])).name
        if m.geom_bodyid[i] == 0:
            groups.append(-2 if m.geom(i).name.startswith("toy_") else -1)
        elif body[:2] in LEGS:
            limb = LEGS.index(body[:2])
            groups.append(limb + (0 if "FOOT" in body else 4 if "KNEE" in body else 8))
        else:
            groups.append(12)
    return groups


class Simulator:
    def __init__(
        self, task, num_envs, device, wheel_kd=0.5, episode_steps=900, mixed_start=False,
        *, replay_dynamics_seed=None, replay_profile=None, replay_fan_seed=None, replay_cone="pyramidal",
        replay_firm_floor=False,
    ):
        self.task, self.n, self.device = task, num_envs, device
        self.task.wheel_kd = wheel_kd
        self.max_steps = episode_steps
        self.toy_contacts = None  # Optional strict guard used during interactive replay.
        if replay_profile is None:
            replay_profile = "dynamics" if replay_dynamics_seed is not None else "off"
        if replay_profile not in ("off", "dynamics", "deploy"):
            raise ValueError(f"Unsupported replay profile {replay_profile}")
        if (replay_profile == "off") != (replay_dynamics_seed is None):
            raise ValueError("Supply a dynamics seed exactly when replay DR is enabled")
        self.model, cfg = create_model(task.toys, wheel_kd, dr_profile=replay_profile, contact_cone=replay_cone)
        if replay_firm_floor:
            if replay_profile != "off":
                raise ValueError("Firm floor is only for nominal playback without DR")
            # Change only contacts with this plane, never toy material or limb geometry.
            floor = self.model.geom("floor")
            floor.priority[0] = 1
            floor.solref[0] = .010
        from mjlab.sim import Simulation, SimulationCfg
        self.sim = Simulation(
            num_envs, SimulationCfg(mujoco=cfg, nconmax=64, njmax=256), model=self.model, device=device
        )
        self.sampler = self.route = None
        if replay_fan_seed is not None:
            self.sampler = waypoints.FanSampler(seed=replay_fan_seed, paired=True, device=device,
                                                finish_lead_m=task.finish_lead_m, fan_fov_deg=task.fan_fov_deg)
        self.dynamics = self.feedback = None
        if replay_dynamics_seed is not None:
            if num_envs != 1:
                raise ValueError("For batched dynamics use the registered mjlab task")
            dynamics = EpisodeDynamics
            if replay_profile == "deploy":
                dynamics = DeployDynamics
                self.feedback = Feedback(
                    task.home[list(robot.ACTUATED_INDICES)], num_envs, device, replay_dynamics_seed, paired=True
                )
            self.dynamics = dynamics(
                self.sim, seed=replay_dynamics_seed, paired=True, episode_ticks=episode_steps * SUBSTEPS
            )
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.phase = torch.zeros(num_envs, device=device)
        self.held = self.phase.new_zeros(num_envs, 4, WIDTH)
        self.prev = torch.zeros(num_envs, 12, device=device)
        self.prev_residual = self.prev.clone()
        self.initial = torch.tensor(robot.QPOS0, device=device, dtype=torch.float32)
        self.groups = torch.tensor(contact_groups(self.model), device=device)
        self.ctrl_lo, self.ctrl_hi = torch.tensor(
            self.model.actuator_ctrlrange.T, device=device, dtype=torch.float32
        )
        d = self.sim.wp_data
        self.qpos, self.qvel, self.ctrl = map(wp.to_torch, (d.qpos, d.qvel, d.ctrl))
        self.geom, self.world, self.count = map(
            wp.to_torch, (d.contact.geom, d.contact.worldid, d.nacon)
        )
        self.ids = torch.arange(len(self.geom), dtype=torch.int32, device=device)
        self.wp_ids = wp.from_torch(self.ids)
        self.raw = wp.zeros(len(self.geom), dtype=wp.spatial_vector, device=device)
        self.wrench = wp.to_torch(self.raw)
        self.wheel_labels = WheelLabels(self.groups, self.model.jnt_bodyid[0], self.n)
        self.contact = torch.ones(num_envs, 4, device=device)
        self.spawns = self.find_spawns() if mixed_start and task.toys else None
        self.reset()

    @property
    def remaining(self):
        """Seconds left before step(), including the upcoming control interval."""
        return (self.max_steps - self.steps).clamp_min(0) * DT

    def find_spawns(self):
        # Accept only poses that do not intersect *any* toy in MuJoCo.
        d = mujoco.MjData(self.model)
        groups = contact_groups(self.model)
        d.qpos[:] = robot.QPOS0
        points = []
        # Cover both sides of the wider training field during mixed-start warm-up.
        spacing = .15 if self.task.waypoint_mode == "fan" else .039
        for i in range(56):
            for j in range(-4, 5):
                d.qpos[:2] = (0.38 + i * 0.034, j * spacing)
                mujoco.mj_forward(self.model, d)
                if not any(groups[g] == -2 for pair in d.contact.geom for g in pair):
                    points.append(d.qpos[:2].tolist())
        if not points:
            raise RuntimeError("No collision-free starts in the toy field")
        return torch.tensor(points, device=self.device, dtype=torch.float32)

    def reset(self, ids=None):
        self.sim.reset(ids)
        if self.dynamics is not None:
            lanes = torch.arange(self.n, device=self.device) if ids is None else ids
            self.dynamics.reset(lanes)
            from mjlab.managers.event_manager import RecomputeLevel
            self.sim.recompute_constants(RecomputeLevel.set_const)
        idx = slice(None) if ids is None else ids
        self.held[idx] = 0.
        self.qpos[idx] = self.initial
        self.qvel[idx] = 0
        self.prev[idx] = self.prev_residual[idx] = 0
        self.steps[idx] = 0
        self.contact[idx] = 1.0
        # Start on either diagonal. Keep the initial double support window.
        n = self.n if ids is None else len(ids)
        if self.spawns is not None:
            starts = self.spawns[torch.randint(len(self.spawns), (n,), device=self.device)]
            inside = torch.rand(n, 1, device=self.device) < 0.65
            self.qpos[idx, :2] = torch.where(inside, starts, 0.0)
        self.phase[idx] = self.task.gait.start_phase + torch.randint(0, 2, (n,), device=self.device).float() * 0.5
        self.ctrl[idx] = self.task.gait.reference(self.phase[idx])
        if self.feedback is not None:
            self.dynamics.initialise(lanes)
            self.feedback.reset(lanes, self.dynamics.intensity)
            self.feedback.previous_target[lanes] = self.ctrl[lanes]
        if self.sampler is not None:
            route = self.sampler.initial(tuple(x[idx] for x in self.state()))
            if self.route is None:
                self.route = route
            else:
                self.route[idx] = route

    def state(self):
        pos, vel = self.qpos.clone(), self.qvel.clone()
        R = quat_to_mat(pos[:, 3:7])
        return (pos[:, :3], R, vel[:, :3], (R @ vel[:, 3:6, None]).squeeze(-1), pos[:, 7:], vel[:, 6:])

    def forces(self):
        """Decode real contact solver forces and sum them on the robot, in world coordinates."""
        mjw.contact_force(self.sim.wp_model, self.sim.wp_data, self.wp_ids, True, self.raw)
        limit = self.toy_contacts.limit_n if self.toy_contacts is not None else 0.5
        self.wheel_labels.sample(self.sim.wp_data, self.raw, limit)
        valid = self.ids < self.count[0]
        pair = self.groups[self.geom.long().clamp(0, len(self.groups) - 1)]
        g0, g1 = pair.unbind(-1)
        valid = valid & ((g0 < 0) ^ (g1 < 0))
        idx = self.world.long().clamp(0, self.n - 1) * 13 + torch.maximum(g0, g1).clamp_min(0)
        signed = torch.where((g1 >= 0)[:, None], self.wrench[:, :3], -self.wrench[:, :3])
        f = torch.where(valid[:, None], signed, 0.0)
        toy = ((g0 == -2) | (g1 == -2)) & valid & (f.square().sum(-1) > 0.25)
        accum = torch.zeros(self.n * 13, 4, device=self.device)
        accum.index_add_(0, idx, torch.cat((f, toy.float().unsqueeze(-1)), -1))
        return accum.view(self.n, 13, 4)

    @torch.no_grad()
    def step(self, a):
        s, prev, phase, contact = self.state(), self.prev, self.phase, self.contact
        remaining = self.remaining
        phase1 = self.task.advance(phase)
        a = limit_action(self.task, phase1, a)
        target = self.task.targets(phase1, a).clamp(self.ctrl_lo, self.ctrl_hi)
        if self.feedback is None:
            self.ctrl[:] = target
        else:
            previous_target = self.feedback.previous_target.clone()
        self.wheel_labels.begin_step()
        acc = 0.0
        for tick in range(SUBSTEPS):
            if self.feedback is not None:
                self.ctrl[:] = self.feedback.command(target, tick)
            if self.dynamics is not None:
                self.dynamics.apply(self.qpos[:, 3:7])
            self.sim.step()
            acc = acc + self.forces()
        force = acc[..., :3] / SUBSTEPS
        toy = acc[..., 3] > 0
        s1 = self.state()
        c1, wheel = self.wheel_labels.finish_step(force, SUBSTEPS)
        reward, done, bad, info = self.task.reward(
            s, s1, a, prev, phase, contact, c1,
            prev_residual=self.prev_residual, remaining=remaining, held=self.held,
            external_failure=self.toy_contacts.first > 0 if self.toy_contacts is not None else None,
            route=self.route,
        )
        info["qpos"] = self.qpos.clone()
        self.steps += 1
        done = done | (self.steps >= self.max_steps)
        info["toy_hit"] = toy.any(-1)
        info["foot_toy"] = toy[:, :4]
        info["timeout"] = self.steps >= self.max_steps
        batch = dict(
            s=s,
            next_s=s1,
            action=a,
            prev_action=prev,
            prev_residual=self.prev_residual,
            phase=phase,
            remaining=remaining,
            contact=contact,
            next_contact=c1,
            forces=force,
            reward=reward,
            done=done,
            **wheel,
        )
        batch.update(held=self.held, next_held=info["landing_plan"])
        if self.feedback is not None:
            fb = self.feedback
            batch.update(
                wheel_params=self.dynamics.wheel_params(), dr_prev_target=previous_target,
                dr_delay=fb.cmd_ticks[:, None] / SUBSTEPS, dr_obs_delay=fb.obs_ticks.bool(),
                dr_bias=fb.bias.clone(), dr_intensity=fb.intensity.clone(),
                dr_previous=torch.cat([x.flatten(1) for x in (fb.sensed or s)], -1),
            )
            if getattr(self.task, "physics_wm", False):
                batch["dr_physics"] = self.dynamics.physics_context()
        if self.route is not None:
            batch["route"] = self.route
            self.route = waypoints.advance(self.route, s1, finish_lead_m=self.task.finish_lead_m,
                                           fan_fov_deg=self.task.fan_fov_deg)
            batch["next_route"] = self.route.clone()
        self.held = info["landing_plan"].clone()
        self.prev_residual = info["residual"].clone()
        self.prev, self.phase, self.contact = a.clone(), phase1.clone(), c1.clone()
        ids = done.nonzero(as_tuple=True)[0]
        if ids.numel():
            self.reset(ids)
        return batch, info
