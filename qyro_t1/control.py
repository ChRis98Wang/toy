"""Adapter from mjlab's manager lifecycle to the original T1 objective and force decoder."""

import numpy as np
import torch
import warp as wp
from mjlab.managers.action_manager import ActionTerm

from t1 import robot, waypoints
from t1.learner import Learner
from t1.sim import DT, SUBSTEPS, Simulator, contact_groups, create_model
from t1.task import Task
from t1.wheel_labels import WheelLabels
from t1.world_reference import WIDTH, limit_action
from .contacts import ToyContacts


class LegAction(ActionTerm):
    action_dim = 12
    # These methods operate on the same MuJoCo Warp arrays as the original collector.
    state = Simulator.state
    forces = Simulator.forces
    find_spawns = Simulator.find_spawns

    def __init__(self, cfg, env, settings, kd):
        super().__init__(cfg, env)
        self.settings, self.kd = settings, kd
        self.task = Task(self.device, **settings, dr_profile=cfg.dr_profile, waypoint_mode=cfg.waypoint_mode)
        self.task.wheel_kd = kd
        self.agent = Learner(self.task, self.device)
        self.n, self.sim = env.num_envs, env.sim
        self.dynamics = self.feedback = self._observed = None
        if cfg.waypoint_mode not in ("straight", "fan"):
            raise ValueError(f"Unknown waypoint mode: {cfg.waypoint_mode}")
        self.fan = (waypoints.FanSampler(cfg.layout_seed, cfg.paired, self.device)
                    if cfg.waypoint_mode == "fan" else None)
        self.route = None
        self.model, _ = create_model(self.task.toys, kd)
        # mjlab prefixes names with 'robot/'. Confirm indices before using the
        # unprefixed model to assign ground, toy and 13 robot contact groups.
        actual = self.sim.mj_model
        for kind, count in (("joint", "njnt"), ("geom", "ngeom"), ("actuator", "nu")):

            def names(m):
                return [
                    getattr(m, kind)(i).name.removeprefix("robot/")
                    for i in range(getattr(m, count))
                ]

            if names(self.model) != names(actual):
                raise ValueError(f"Unexpected mjlab {kind} order")
        if not (np.array_equal(self.model.geom_size, actual.geom_size)
                and np.array_equal(self.model.geom_pos, actual.geom_pos)):
            raise ValueError("Toy collision geometry differs from the task height map")
        if not np.array_equal(self.model.geom_bodyid, actual.geom_bodyid):
            raise ValueError("Contact body order changed")
        if env.cfg.decimation != SUBSTEPS or not np.isclose(env.step_dt, DT):
            raise ValueError("T1 checkpoints require five 4 ms substeps")
        self.groups = torch.tensor(contact_groups(self.model), device=self.device)
        # Keep joint indices on the solver's device across all five substeps.
        self.actuated = torch.tensor(robot.ACTUATED_INDICES, device=self.device)
        self.lo, self.hi = torch.tensor(
            self.model.actuator_ctrlrange.T, device=self.device, dtype=torch.float32
        )
        data = self.sim.wp_data
        self.qpos, self.qvel = map(wp.to_torch, (data.qpos, data.qvel))
        self.geom, self.world, self.count = map(
            wp.to_torch, (data.contact.geom, data.contact.worldid, data.nacon)
        )
        self.ids = torch.arange(len(self.geom), dtype=torch.int32, device=self.device)
        self.wp_ids = wp.from_torch(self.ids)
        self.raw = wp.zeros(len(self.geom), dtype=wp.spatial_vector, device=self.device)
        self.wrench = wp.to_torch(self.raw)
        self.wheel_labels = WheelLabels(self.groups, self.model.jnt_bodyid[0], self.n)
        self.spawns = self.find_spawns() if cfg.mixed_start and self.task.toys else None
        self.initial = torch.tensor(robot.QPOS0, device=self.device, dtype=torch.float32)
        self.prev = torch.zeros(self.n, self.action_dim, device=self.device)
        self.prev_residual = self.prev.clone()
        self.action = self.prev.clone()
        self.contact = torch.ones(self.n, 4, device=self.device)
        self.phase = torch.zeros(self.n, device=self.device)
        self.held = self.phase.new_zeros(self.n, 4, WIDTH)
        self.external_block = torch.zeros(self.n, dtype=torch.bool, device=self.device)

    @property
    def remaining(self):
        """Seconds left at observation time, including the upcoming control interval."""
        return (self._env.max_episode_length - self._env.episode_length_buf).clamp_min(0) * DT

    @property
    def raw_action(self):
        return self.action

    def reset(self, env_ids=None):
        ids = torch.arange(self.n, device=self.device) if env_ids is None else env_ids
        if isinstance(ids, slice):
            ids = torch.arange(self.n, device=self.device)[ids]
        self.held[ids] = 0.
        self.qpos[ids] = self.initial
        self.qvel[ids] = 0
        self.prev[ids] = self.prev_residual[ids] = self.action[ids] = 0
        self.contact[ids] = 1
        n = len(ids)
        if self.spawns is not None:
            starts = self.spawns[torch.randint(len(self.spawns), (n,), device=self.device)]
            inside = torch.rand(n, 1, device=self.device) < self.cfg.interior_probability
            self.qpos[ids, :2] = torch.where(inside, starts, 0.0)
        self.phase[ids] = torch.randint(0, 2, (n,), device=self.device).float() * 0.5
        if self.feedback is not None:
            # mjlab reset events run before the nominal pose is installed.
            self.dynamics.initialise(ids)
            if self._observed is not None and n < self.n:
                self.feedback.refresh_reset(self.state(), ids, self._observed)
            else:
                self._observed = None
        if self.fan is not None and n:
            if self.route is None:
                self.route = self.phase.new_zeros(self.n, 6)
            self.route[ids] = self.fan.initial(tuple(x[ids] for x in self.state()))
        self.sync_target(ids)

    def sync_target(self, ids=None):
        """Synchronize the delay line after choosing the episode's start phase."""
        if ids is None:
            ids = torch.arange(self.n, device=self.device)
        targets = self._entity.data.joint_pos_target
        targets[ids[:, None], self.actuated] = self.task.gait.reference(
            self.phase[ids]
        )

        if self.feedback is not None:
            self.feedback.previous_target[ids] = targets[ids[:, None], self.actuated]

    @torch.no_grad()
    def policy_state(self):
        """Reuse the same sensor sample for mjlab observations and the rollout."""
        if self.feedback is None:
            return self.state()
        if self._observed is None:
            self._observed = self.feedback.observe(self.state())
        return self._observed

    @torch.no_grad()
    def actor_obs(self):
        state = self.policy_state()
        obs = self.agent.proprio(state, self.prev, self.phase, route=self.route, remaining=self.remaining)
        return torch.cat((obs, self.agent._scan(state, obs, self.held, phase=self.phase)), -1)

    @torch.no_grad()
    def critic_obs(self):
        return self.agent._critic_features(
            self.state(), self.prev, self.phase, self.contact, held=self.held, route=self.route, remaining=self.remaining,
        )

    def process_actions(self, actions):
        self.before = self.state()
        if self.feedback is not None:
            self.policy_state()
            self.previous_target = self.feedback.previous_target.clone()
            self._observed = None
        # mjlab increments episode_length_buf before finish_step.
        self.before_remaining = self.remaining
        self.next_phase = self.task.advance(self.phase)
        # The action contains the IK displacement as well as the policy correction.
        self.action = limit_action(self.task, self.next_phase, actions)
        target = self.task.targets(self.next_phase, self.action).clamp(self.lo, self.hi)
        # An explicit guidance failure requests a short hold before termination.
        self.target_blocked = self.external_block.clone()
        self.external_block.zero_()
        self.target = torch.where(
            self.target_blocked[:, None], self.before[4].index_select(1, self.actuated), target
        )
        if self.feedback is not None:
            self._commands = self.feedback.command_sequence(self.target)
        self.wheel_labels.begin_step()
        self.substep = 0
        self.accum = 0.0
        self.toy_contacts = (
            ToyContacts(self.n, self.device, self.cfg.limit_n)
            if self.cfg.limit_n is not None
            else None
        )

    def sample_forces(self):
        result = self.forces()
        if self.toy_contacts is not None:
            # Simulator.forces populated the solver wrench buffer for this substep.
            pairs = self.groups[self.geom.long().clamp(0, len(self.groups) - 1)]
            self.toy_contacts.sample(
                self.substep, pairs, self.world, self.ids < self.count[0], self.wrench[:, :3]
            )
        return result

    def apply_actions(self):
        # Called *before* each physics step. The last sample is taken in finish_step.
        if self.substep:
            self.accum = self.accum + self.sample_forces()
        self.substep += 1
        if self.dynamics is not None:
            self.dynamics.apply(self.qpos[:, 3:7])
        sent = (self.target if self.feedback is None
                else self.feedback.command(self.target, self.substep - 1, sequence=self._commands))
        self._entity.data.joint_pos_target.index_copy_(1, self.actuated, sent)

    def finish_step(self):
        acc = self.accum + self.sample_forces()
        force, toy = acc[..., :3] / SUBSTEPS, acc[..., 3] > 0
        after = self.state()
        contact, wheel = self.wheel_labels.finish_step(force, SUBSTEPS)
        # The solver has now sampled all five substeps. Suppress the two new
        # bonuses even on a simultaneous goal without changing failure priority.
        collision = self.toy_contacts.first > 0 if self.toy_contacts is not None else False
        failed = self.target_blocked | collision
        reward, done, _, self.info = self.task.reward(
            self.before, after, self.action, self.prev, self.phase, self.contact, contact,
            prev_residual=self.prev_residual, remaining=self.before_remaining,
            external_failure=failed, route=self.route, held=self.held,
            return_toy_gaps=self.agent.toy_risk_mode != "off",
        )
        # Charge a failure once even if a blocked target, goal and impact coincide.
        already_failed = self.info["fall"] | self.info["outside"] | collision
        reward = reward - 8.0 * (self.target_blocked & ~already_failed).float()
        reward = reward - 10.0 * (self.target_blocked & self.info["goal"]).float()
        done = done | self.target_blocked
        self.info["target_blocked"] = self.target_blocked
        self.info["goal"] = self.info["goal"] & ~self.target_blocked
        end = done
        if self.toy_contacts is not None:
            reward, done = self.toy_contacts.terminate(reward, done, self.info)
            end = done & ~self.info["toy_termination"]
        timeout = self._env.episode_length_buf >= self._env.max_episode_length
        self.info.update(toy_hit=toy.any(-1), foot_toy=toy[:, :4], timeout=timeout)
        # Preserve terminal data before mjlab resets any subset of the batch.
        self.transition = dict(
            s=self.before,
            next_s=after,
            action=self.action.clone(),
            prev_action=self.prev,
            prev_residual=self.prev_residual,
            phase=self.phase,
            remaining=self.before_remaining,
            contact=self.contact,
            next_contact=contact,
            forces=force, **wheel,
            reward=reward,
            done=done | timeout,
            held=self.held, next_held=self.info["landing_plan"],
        )
        self.held = self.info["landing_plan"].clone()
        self.prev_residual = self.info["residual"].clone()
        if "toy_gaps" in self.info:
            if self.toy_contacts is None:
                raise ValueError("Toy risk requires strict solver contact labels")
            # Latch before automatic reset. A timeout or blocked target is not a hit.
            self.transition.update(
                toy_gaps=self.info["toy_gaps"], toy_termination=self.info["toy_termination"]
            )
        if self.route is not None:
            # Snapshot both sides of a switch before any lane auto-resets.
            next_route = waypoints.advance(self.route, after)
            self.transition.update(route=self.route, next_route=next_route)
            self.route = next_route.clone()
        if self.feedback is not None:
            fb = self.feedback
            self.transition.update(
                wheel_params=self.dynamics.wheel_params(), dr_prev_target=self.previous_target,
                dr_delay=fb.cmd_ticks[:, None] / SUBSTEPS, dr_obs_delay=fb.obs_ticks.bool(),
                dr_bias=fb.bias.clone(), dr_intensity=fb.intensity.clone(),
                dr_previous=torch.cat([part.flatten(1) for part in fb.sensed], -1),
            )
        self.prev, self.phase, self.contact = self.action.clone(), self.next_phase, contact.clone()
        return end
