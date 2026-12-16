"""Adapter from mjlab's manager lifecycle to the original T1 objective and force decoder."""

import numpy as np
import torch
import warp as wp
from mjlab.managers.action_manager import ActionTerm

from t1 import robot, plan as planning
from t1.learner import Learner
from t1.sim import DT, SUBSTEPS, Simulator, contact_groups, create_model
from t1.task import Task
from .contacts import ToyContacts, ToyEpisodes
from t1.contact_cost import collision_cost


class LegAction(ActionTerm):
    action_dim = 12
    # These methods operate on the same MuJoCo Warp arrays as the original collector.
    state = Simulator.state
    forces = Simulator.forces
    find_spawns = Simulator.find_spawns

    def __init__(self, cfg, env, settings, kd):
        super().__init__(cfg, env)
        self.settings, self.kd = settings, kd
        self.task = Task(self.device, **settings, dr_profile=cfg.dr_profile)
        self.agent = Learner(self.task, self.device)
        self.n, self.sim = env.num_envs, env.sim
        self.dynamics = None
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
        self.episodes = None
        if cfg.continue_on_contact:
            self.task.contact_cost_scale = 1.0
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
        self.spawns = self.find_spawns() if cfg.mixed_start and self.task.toys else None
        self.initial = torch.tensor(robot.QPOS0, device=self.device, dtype=torch.float32)
        self.prev = torch.zeros(self.n, self.action_dim, device=self.device)
        self.action = self.prev.clone()
        self.contact = torch.ones(self.n, 4, device=self.device)
        self.phase = torch.zeros(self.n, device=self.device)
        self.external_block = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.plan = None
        self.ground = self.contact.clone()

    def set_variant(self, variant):
        """Select once before reset. Old mjlab runners still default to A."""
        self.task.set_variant(variant)
        self.plan = planning.initial(self.task, self.n, self.cfg.layout_seed) if variant == "B" else None

    def decision(self, state):
        # Standard resets are in double support. All subsequent lift-offs are
        # prepared in finish_step, before actions for a new tick are requested.
        return self.plan

    @property
    def raw_action(self):
        return self.action

    def reset(self, env_ids=None):
        ids = torch.arange(self.n, device=self.device) if env_ids is None else env_ids
        if isinstance(ids, slice):
            ids = torch.arange(self.n, device=self.device)[ids]
        if self.episodes is not None:
            self.episodes.reset(ids)
        if self.plan is not None:
            self.plan = planning.reset(self.plan, ids)
            self.ground[ids] = 1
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
        targets = self._entity.data.joint_pos_target
        targets[ids[:, None], list(robot.ACTUATED_INDICES)] = self.task.gait.reference(
            self.phase[ids]
        )

    @torch.no_grad()
    def actor_obs(self):
        state = self.state()
        obs = self.task.proprio(state, self.prev, self.phase)
        return torch.cat((obs, self.agent._scan(state, obs, self.plan)), -1)

    @torch.no_grad()
    def critic_obs(self):
        state = self.state()
        scan = None
        if self.plan is not None:
            obs = self.task.proprio(state, self.prev, self.phase)
            scan = self.agent._scan(state, obs, self.plan)
        return self.agent._critic_features(state, self.prev, self.phase, self.contact, scan)

    def process_actions(self, actions):
        self.before = self.state()
        self.action = actions.clamp(-1, 1)
        self.next_phase = self.task.advance(self.phase)
        target = self.task.targets(self.next_phase, self.action).clamp(self.lo, self.hi)
        # Only explicit guidance can refuse to issue a new point. The learned
        # policy has no XY setpoint and keeps its existing joint-space rules.
        self.target_blocked = self.external_block.clone()
        self.external_block.zero_()
        self.target = torch.where(
            self.target_blocked[:, None], self.before[4][:, list(robot.ACTUATED_INDICES)], target
        )
        if self.episodes is not None:
            self.episodes.begin_step()
        self.substep = 0
        self.accum = 0.0
        self.floor_load = None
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
            if self.plan is not None:
                # Decode floor reactions independently. A toe resting on a toy
                # can load the joint, but is not a successful ground touchdown.
                a, b = pairs.unbind(-1)
                foot = torch.maximum(a, b)
                floor = (self.ids < self.count[0]) & (torch.minimum(a, b) == -1) & (foot >= 0) & (foot < 4)
                flat = self.world.long().clamp(0, self.n - 1) * 4 + foot.clamp(0, 3)
                fz = torch.where(b >= 0, self.wrench[:, 2], -self.wrench[:, 2])
                if self.floor_load is None:
                    self.floor_load = fz.new_zeros(self.n * 4)
                self.floor_load.index_add_(0, flat, fz.masked_fill(~floor, 0.0))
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
        self._entity.data.joint_pos_target[:, list(robot.ACTUATED_INDICES)] = self.target

    def finish_step(self):
        acc = self.accum + self.sample_forces()
        force, toy = acc[..., :3] / SUBSTEPS, acc[..., 3] > 0
        after = self.state()
        contact = (force[:, :4, 2] > 2.0).float()
        # The solver has now sampled all five substeps. Suppress the two new
        # bonuses even on a simultaneous goal without changing failure priority.
        strict = self.toy_contacts is not None and self.episodes is None
        collision = self.toy_contacts.first > 0 if strict else False
        failed = self.target_blocked | collision
        options = {}
        if self.plan is not None:
            if self.floor_load is None:
                raise RuntimeError("B requires toy and floor force decoding. Set limit_n.")
            floor = self.floor_load.view(self.n, 4) > 2.0 * SUBSTEPS
            hits = self.toy_contacts.foot_hits if self.episodes is not None else toy[:, :4]
            settled, events = planning.settle(self.plan, floor, hits)
            next_plan = planning.prepare(self.task, after, self.next_phase, settled)
            # A blocked next decision closes the current executed transition.
            # Never add a fictitious zero-action hold or replace a natural end.
            fall, outside, goal = self.task.terminal(after)
            self.target_blocked |= next_plan["blocked"].any(-1) & ~(fall | outside | goal | failed)
            failed = self.target_blocked | collision
            options.update(locked=(self.plan["goal_w"][..., :2], self.plan["valid"]),
                           score_mask=events["touchdown"])
        reward, done, _, self.info = self.task.reward(
            self.before, after, self.action, self.prev, self.phase, self.contact, contact,
            external_failure=failed, **options,
        )
        if self.plan is not None:
            self.info.update({"plan_" + name: value for name, value in events.items()})
            self.info["touchdown"] = events["touchdown"]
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
            contact=self.contact,
            next_contact=contact,
            forces=force,
            reward=reward,
            done=done | timeout,
        )
        if self.plan is not None:
            # Plan operations, including reset, are functional. Copy once at
            # the replay boundary to keep terminal rows independent of reset.
            for prefix, snap in (("plan_", self.plan), ("next_plan_", next_plan)):
                self.transition.update({prefix + k: v for k, v in planning.snapshot(snap).items()})
            self.transition["ground"] = self.ground
            self.ground = (floor & ~hits).float()
            self.transition["next_ground"] = self.ground.clone()
            self.plan = next_plan
        self.prev, self.phase, self.contact = self.action.clone(), self.next_phase, contact.clone()
        return end
