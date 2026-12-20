"""Shared Toy action, contact and transition logic for both simulation backends."""

import numpy as np
import torch
import warp as wp


from t1 import robot, waypoints
from t1.forward_history import advance_history, empty_history
from t1.learner import Learner
from t1.sim import DT, SUBSTEPS, Simulator, contact_groups, create_model
from t1.task import Task
from t1.wheel_labels import WheelLabels
from t1.wheel_dynamics import stumble_cost
from .contacts import ToyContacts, ToyEpisodes
from t1.contact_cost import collision_cost


class LegControl:
    action_dim = 12
    # These methods operate on the same MuJoCo Warp arrays as the original collector.
    state = Simulator.state
    forces = Simulator.forces
    find_spawns = Simulator.find_spawns

    def setup(self, cfg, env, settings, kd):
        self.settings, self.kd = settings, kd
        self.task = Task(self.device, **settings, dr_profile=cfg.dr_profile, waypoint_mode=cfg.waypoint_mode)
        self.task.wheel_kd = kd
        self.agent = None if getattr(env, "lab_backend", False) else Learner(self.task, self.device)
        self.n, self.sim = env.num_envs, env.sim
        self.dynamics = self.feedback = self._observed = None
        if cfg.waypoint_mode not in ("straight", "fan"):
            raise ValueError(f"Unknown waypoint mode: {cfg.waypoint_mode}")
        self.fan = (waypoints.FanSampler(cfg.layout_seed, cfg.paired, self.device)
                    if cfg.waypoint_mode == "fan" else None)
        self.route = None
        if getattr(env, "lab_backend", False):
            self.model = self.sim.mj_model
        else:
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
        self.episodes = None
        if cfg.continue_on_contact:
            self.task.contact_cost_scale = 1.0
            self.task.forward_start = True
            self.episodes = ToyEpisodes(self.n, self.device, len(self.task.toys), DT / SUBSTEPS)
            # Geometry order was checked above. The floor and robot map to -1.
            ids = np.full(self.model.ngeom, -1, dtype=np.int64)
            for index in range(len(self.task.toys)):
                ids[self.model.geom(f"toy_{index:03d}").id] = index
            self.toy_indices = torch.as_tensor(ids, device=self.device)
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
        self.action = self.prev.clone()
        self.contact = torch.ones(self.n, 4, device=self.device)
        self.phase = torch.zeros(self.n, device=self.device)
        if self.task.forward_start:
            self.forward_history = empty_history(self.phase)
        self.held = self.phase.new_zeros(self.n, 4, 3)  # training-only world XY and validity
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
        if self.episodes is not None:
            self.episodes.reset(ids)
        if self.task.forward_start:
            self.forward_history[ids] = 0.
        self.held[ids] = 0.
        self.qpos[ids] = self.initial
        self.qvel[ids] = 0
        self.prev[ids] = self.action[ids] = 0
        self.contact[ids] = 1
        n = len(ids)
        if self.spawns is not None:
            starts = self.spawns[torch.randint(len(self.spawns), (n,), device=self.device)]
            inside = torch.rand(n, 1, device=self.device) < 0.65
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
        targets[ids[:, None], self.actuated] = self.task.action_home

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
        return torch.cat((obs, self.agent._scan(state, obs)), -1)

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
        self.action = self.task.clip_action(actions)
        target = self.task.targets(self.next_phase, self.action).clamp(self.lo, self.hi)
        # An explicit guidance failure requests a short hold before termination.
        self.target_blocked = self.external_block.clone()
        self.external_block.zero_()
        self.target = torch.where(
            self.target_blocked[:, None], self.before[4].index_select(1, self.actuated), target
        )
        if self.feedback is not None:
            self._commands = self.feedback.command_sequence(self.target)
        if self.episodes is not None:
            self.episodes.begin_step()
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
            geom = self.geom.long().clamp(0, len(self.groups) - 1)
            pairs = self.groups[geom]
            toy_ids = None
            if self.episodes is not None:
                toy_ids = self.toy_indices[geom].amax(-1)
            self.toy_contacts.sample(
                self.substep, pairs, self.world, self.ids < self.count[0], self.wrench[:, :3],
                episodes=self.episodes, toy_ids=toy_ids,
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
        if getattr(self._env,"lab_backend",False):
            self.sim.data.ctrl.copy_(sent)
        else:
            self._entity.data.joint_pos_target.index_copy_(1, self.actuated, sent)

    def finish_step(self):
        acc = self.accum + self.sample_forces()
        force, toy = acc[..., :3] / SUBSTEPS, acc[..., 3] > 0
        after = self.state()
        contact, wheel = self.wheel_labels.finish_step(force, SUBSTEPS)
        # The solver has sampled all five substeps. Suppress survival, progress
        # and clock credit on a strict collision, even on a simultaneous goal.
        strict = self.toy_contacts is not None and self.episodes is None
        risk = self.agent.toy_risk_mode != "off"
        if risk and not strict:
            raise ValueError("Toy risk requires strict solver contact labels")
        collision = self.toy_contacts.first > 0 if strict else False
        failed = self.target_blocked | collision
        window = {}
        if self.task.forward_start:
            dx = after[0][:, 0] - self.before[0][:, 0]
            window["net_vx"], next_history = advance_history(self.forward_history, dx)
        reward, done, _, self.info = self.task.reward(
            self.before, after, self.action, self.prev, self.phase, self.contact, contact,
            remaining=self.before_remaining,
            external_failure=failed, route=self.route, held=self.held, return_toy_gaps=risk, **window,
        )
        # Charge a failure once even if a blocked target, goal and impact coincide.
        already_failed = self.info["fall"] | self.info["outside"] | collision
        reward = reward - 8.0 * (self.target_blocked & ~already_failed).float()
        reward = reward - 10.0 * (self.target_blocked & self.info["goal"]).float()
        done = done | self.target_blocked
        self.info["target_blocked"] = self.target_blocked
        self.info["goal"] = self.info["goal"] & ~self.target_blocked
        end = done
        if self.episodes is not None:
            guard = self.toy_contacts
            episode = self.episodes.finish_step(after[0][:, 0] - self.before[0][:, 0])
            cost = self.task.contact_cost_scale * collision_cost(
                episode["toy_events"], episode["toy_event_severity_delta"],
                episode["toy_contact_s"], episode["toy_impulse_ns"],
            )
            # Keep progress, the goal and the transition to the next control
            # step. A fall, an exit or a blocked target still ends the episode.
            stumble = self.task.schedule.wheel * stumble_cost(wheel["wheel_toy_hit"])
            cost = cost + stumble
            self.info["wheel_stumble_cost"] = stumble
            reward = reward - cost
            self.info.update(
                **episode, toy_collision_cost=cost,
                toy_termination=torch.zeros_like(done),
                first_toy_substep=guard.first, first_toy_body=guard.body,
                first_toy_force_n=guard.first_force, peak_toy_force_n=guard.peak,
            )
        elif strict:
            reward, done = self.toy_contacts.terminate(reward, done, self.info)
            end = done & ~self.info["toy_termination"]
        timeout = self._env.episode_length_buf >= self._env.max_episode_length
        self.info.update(toy_hit=toy.any(-1), foot_toy=toy[:, :4], timeout=timeout)
        if self.episodes is not None:
            self.info.update(toy_hit=guard.first > 0, foot_toy=guard.foot_hits)
        # Preserve terminal data before mjlab resets any subset of the batch.
        self.transition = dict(
            s=self.before,
            next_s=after,
            action=self.action.clone(),
            prev_action=self.prev,
            phase=self.phase,
            remaining=self.before_remaining,
            contact=self.contact,
            next_contact=contact,
            forces=force,
            reward=reward,
            done=done | timeout,
            **wheel,
        )
        if risk:
            # Snapshot the actual force-threshold crossing before auto-reset.
            # Timeouts, blocked targets and ordinary floor contacts are not hits.
            self.transition.update(
                toy_gaps=self.info["toy_gaps"], toy_termination=self.info["toy_termination"],
            )
        if self.task.forward_start:
            # Store the pre-action window so an imagined rollout can branch here.
            self.transition["forward_history"] = self.forward_history
            self.forward_history = next_history
        self.transition.update(held=self.held, next_held=self.info["landing_plan"])
        self.held = self.info["landing_plan"].clone()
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
