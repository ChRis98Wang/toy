"""Isaac Lab 3.1 headless collector. TGI owns the learning loop."""

import gc
import json
from types import SimpleNamespace
import torch
import warp as wp
import mujoco_warp as mjw
from isaaclab.sim import SimulationContext
from t1 import robot
from t1.course import layout, scene_xml, course_half_width
from t1.domain import PROFILES, sub_seed
from t1.dynamics import DeployDynamics, EpisodeDynamics, DEPLOY_FIELDS, MODEL_FIELDS
from t1.feedback import Feedback
from t1.gait import gait_settings
from t1.waypoints import FAN_FOV_DEG, FINISH_LEAD_M
from t1.sim import DT, SUBSTEPS
from .leg_control import LegControl
from .lab_contacts import FastContacts
from .lab_physics import context


def _release_cuda_pools(device):
    """Drain deferred graph frees once per layout, outside both captures."""
    dev = wp.get_device(str(device))
    # Warp's async allocator and its captured allocations have separate
    # caches. Temporarily return unused async pages at the sync below.
    threshold = wp.get_mempool_release_threshold(dev) if dev.is_mempool_supported else 0
    if threshold:
        wp.set_mempool_release_threshold(dev, 0)
    try:
        wp.synchronize_device(dev)
        torch.cuda.empty_cache()
        # Graph destruction callbacks are asynchronous. A second Warp sync
        # drains deferred actions, which a Torch stream sync alone won't do.
        wp.synchronize_device(dev)
        # Warp 1.20.1 exposes cudaDeviceGraphMemTrim through its native core.
        from warp._src import context as warp_context
        trim = getattr(warp_context.runtime.core, "wp_cuda_device_graph_mem_trim", None)
        if trim is not None:
            trim(dev.ordinal)
    finally:
        if threshold:
            wp.set_mempool_release_threshold(dev, threshold)


def release_scene(env, agent, phases):
    """Drop scene ownership before allocating the next MJWarp solver workspace."""
    device = agent.device
    cuda = device.type == "cuda"
    if cuda:
        free_before = torch.cuda.mem_get_info(device)[0]
    env.close()
    # Single-batch replay may leave .grad pointing into the graph's private pool.
    # All optimizers have stepped and zero their own gradients on the next update.
    for optimizer in agent.optimizers.values():
        optimizer.zero_grad(set_to_none=True)
    agent.actor_graph.reset()
    agent.task = None
    # TrainingPhases.begin(reset=True) would otherwise discard this *after*
    # constructing the next scene. Never join rollouts across layouts.
    phases.replay = None
    gc.collect()
    if not cuda:
        return {}
    with torch.cuda.device(device):
        _release_cuda_pools(device)
        free_after = torch.cuda.mem_get_info(device)[0]
    return dict(lab_free_before_release_mib=round(free_before / 2**20, 1),
                lab_free_after_release_mib=round(free_after / 2**20, 1))


class LaneReset:
    """Fixed-address Warp reset and derived DR constants. Resample DR outside the graph."""

    def __init__(self, sim, enabled, dynamics):
        self.sim, self.enabled, self.dynamics = sim, enabled, dynamics
        self.mask = torch.empty(sim.num_envs, dtype=torch.bool, device=sim.data.qpos.device)
        self.wp_mask = wp.from_torch(self.mask)
        self.graph = None
        self.warm = False
        self.replays = 0

    def _clear(self):
        sim = self.sim
        mjw.reset_data(sim.wp_model, sim.wp_data, self.wp_mask)
        if self.dynamics:
            # set_const always restores qpos. Only qpos/qvel are consumed
            # before the next solver step recomputes kinematics for all lanes.
            mjw.set_const(sim.wp_model, sim.wp_data, restore=False)

    def __call__(self, mask):
        self.mask.copy_(mask)
        if not self.enabled or not self.warm:
            self._clear()
            self.warm = True
        else:
            if self.graph is None:
                self.graph = self.sim.capture(self._clear)
            wp.capture_launch(self.graph)
            self.replays += 1


class LabEnv:
    lab_backend = True
    step_dt = DT
    physics_dt = DT / SUBSTEPS
    max_episode_length = 900

    def __init__(self, args, seed, count, warming):
        self.device, self.num_envs = device, n = args.device, args.num_envs
        seconds = getattr(args, "episode_seconds", None)
        if seconds is not None:
            if seconds not in (18, 20, 22):
                raise ValueError("Expected an 18, 20 or 22 second simulated episode")
            self.max_episode_length = round(seconds / DT)
        gait = getattr(args, "direct_clock", None)
        if gait is None:
            gait = gait_settings(args.gait, teacher_speed=getattr(args, "teacher_speed", None))
        self.cfg = SimpleNamespace(decimation=SUBSTEPS)
        self.fault_path = args.out / "numeric_faults.jsonl" if getattr(args, "out", None) else None
        self.begin_rollout(0)
        self.profile = profile = args.dr_profile
        if getattr(args, "physics_wm", "baseline") != "baseline" and profile != "deploy":
            raise ValueError("Conditioned world models require deploy DR")
        if args.continue_on_contact and args.limit_n is None:
            raise ValueError("Continuing through toy contacts requires a force threshold")
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=device)
        toy_shapes = getattr(args, "toy_shapes", "classic")
        front_square = getattr(args, "front_square", False)
        toys = layout(seed, count, profile, half_width=course_half_width(args.waypoint_mode),
                      toy_shapes=toy_shapes, front_square=front_square)
        self.resident_mix = getattr(args, "resident_mix", False)
        self.resident_capacity = getattr(args, "resident_capacity", 80)
        physical = toys
        if self.resident_mix:
            from .lab_layout import pool_layout
            physical = pool_layout(toys, toy_shapes, capacity=self.resident_capacity)
        xml = scene_xml(robot.robot_xml(0.5), physical, dr_profile=profile, seed=seed)
        fields = (
            DEPLOY_FIELDS
            if profile == "deploy"
            else MODEL_FIELDS
            if profile == "dynamics"
            else ("geom_friction",)
        )
        self.contact_cone = getattr(args, "contact_cone", None) or "pyramidal"
        self.ctx = context(xml, n, device, self.physics_dt, fields, args.lab_graph,
                           contact_cone=self.contact_cone)
        try:
            self.sim = self.ctx.backend_manager
            self.ctx.reset()
            m = self.sim.mj_model
            if (m.nq, m.nv, m.nu) != (21, 20, 12) or tuple(
                m.joint(i).name for i in range(1, m.njnt)
            ) != robot.JOINT_NAMES:
                raise ValueError("Incorrect T1 joint layout")
            if tuple(m.joint(int(i)).name for i in m.actuator_trnid[:, 0]) != robot.ACTUATED_JOINT_NAMES:
                raise ValueError("Incorrect T1 actuator order")
            self.action_manager = self
            self.legs = legs = LegControl()
            legs.cfg = SimpleNamespace(
                layout_seed=seed,
                paired=False,
                toy_shapes=toy_shapes, front_square=front_square,
                teacher_v2=getattr(args, "teacher_v2", False),
                adaptive_speed=getattr(args, "adaptive_speed", False),
                finish_lead_m=getattr(args, "finish_lead_m", FINISH_LEAD_M),
                fan_fov_deg=getattr(args, "fan_fov_deg", FAN_FOV_DEG),
                waypoint_mode=args.waypoint_mode,
                dr_profile=profile,
                limit_n=args.limit_n,
                continue_on_contact=args.continue_on_contact,
                mixed_start=warming if args.continue_on_contact else True,
            )
            legs.device, legs._env = device, self
            legs.setup(
                legs.cfg,
                self,
                dict(seed=seed, toys=count, **gait),
                0.5,
            )
            legs.task.physics_wm = getattr(args, "physics_wm", "baseline") != "baseline"
            if legs.episodes is not None:
                if self.resident_mix:
                    from .contacts import ToyEpisodes
                    # FastContacts captures both the stride and the toy ID pointer.
                    # The stride covers every logical toy, excluding unused parked slots.
                    legs.episodes = ToyEpisodes(n, device, self.resident_capacity, DT / SUBSTEPS)
                legs.fast_contacts = FastContacts(legs)
                self.sim.post_step = legs.fast_contacts.sample
            if list(legs.task.toys) != list(toys):
                raise ValueError("TGI map differs from solver layout")
            if profile in ("deploy", "dynamics"):
                cls = DeployDynamics if profile == "deploy" else EpisodeDynamics
                legs.dynamics = cls(
                    self.sim, seed=seed, paired=False, episode_ticks=self.max_episode_length * SUBSTEPS
                )
                if profile == "deploy":
                    legs.feedback = Feedback(
                        legs.initial[7:].index_select(0, legs.actuated), n, device, seed, False
                    )
            elif profile in PROFILES:
                self.rng = torch.Generator(device=device).manual_seed(sub_seed(seed, "train-material"))
            self.reset_lanes = LaneReset(self.sim, args.lab_graph, legs.dynamics is not None)
        except BaseException:
            self.close()
            raise

    def get_term(self, name):
        if name != "legs":
            raise KeyError(name)
        return self.legs

    def reset(self, mask=None, *, ids=None):
        self.last_auto_reset = None  # Manual resets and new layouts invalidate the host mirror.
        sim, legs = self.sim, self.legs
        if mask is None:
            ids = torch.arange(self.num_envs, device=self.device)
            sim.reset()
        else:
            if ids is None:
                ids = mask.nonzero(as_tuple=True)[0]
            if not len(ids):
                return
        self.episode_length_buf[ids] = 0
        if legs.dynamics is not None:
            legs.dynamics.reset(ids)
            if legs.feedback is not None:
                legs.feedback.reset(ids, legs.dynamics.intensity)
            if mask is None:
                mjw.set_const(sim.wp_model, sim.wp_data, restore=False)
        elif self.profile in PROFILES:
            lo, hi = PROFILES[self.profile].tangential_scale
            scale = lo + (hi - lo) * torch.rand((len(ids), 1), device=self.device, generator=self.rng)
            sim.model.geom_friction[ids, :, 0] = sim.get_default_field("geom_friction")[:, 0] * scale
        if mask is not None:
            self.reset_lanes(mask)
        legs.reset(ids)
        if legs.feedback is not None:
            legs.policy_state()

    def begin_rollout(self, iteration):
        self.iteration = iteration
        self.tick = self.numeric_resets = self.epa_resets = 0
        self.rejected = set()
        self.reset_before = self.reset_lanes.replays if hasattr(self, "reset_lanes") else 0

    def fault_stats(self):
        return dict(numeric_reset=self.numeric_resets, epa_reset=self.epa_resets,
                    excluded_lanes=len(self.rejected), reset_replays_this_iter=self.reset_lanes.replays - self.reset_before,
                    **self.sim.faults.stats())

    def _isolate(self, bad, fatal, invalid_action):
        ids = bad.nonzero(as_tuple=True)[0]
        details = self.sim.faults.describe(ids)
        self.numeric_resets += len(ids)
        self.epa_resets += int(((self.sim.faults.history[:, ids] & int(mjw.OverflowType.EPA_HORIZON)) != 0).any(0).sum())
        self.rejected.update(ids.tolist())
        abort = bool(fatal.any() | invalid_action.any()) or self.numeric_resets > max(2, self.num_envs // 100)
        abort = abort or not self.iteration or len(self.rejected) == self.num_envs
        event = dict(iteration=self.iteration, step=self.tick, fatal=abort, details=details,
                     invalid_actions=invalid_action.nonzero(as_tuple=True)[0].tolist())
        if self.fault_path:
            with self.fault_path.open("a") as f:
                print(json.dumps(event), file=f)
        if abort:
            raise RuntimeError(f"Unusable MJWarp rollout at update {self.iteration}, step {self.tick}: {details[:3]}")
        # These lanes are removed from all learner inputs. Record failed
        # episodes before reset, never a goal based on a missing collision.
        row, info = self.legs.transition, self.legs.info

        def finite(x):
            if isinstance(x, tuple):
                return tuple(map(finite, x))
            return torch.nan_to_num(x, nan=0., posinf=0., neginf=0.) if x.is_floating_point() else x

        for data in (row, info):
            data.update({name: finite(value) for name, value in data.items()})
        for name in ("goal", "outside", "fall", "timeout", "target_blocked"):
            info[name][ids] = False
        row["done"][ids] = True
        row["reward"][ids] = -8.

    @torch.no_grad()
    def step(self, action):
        legs = self.legs
        self.tick += 1
        invalid_action = ~torch.isfinite(action).all(-1)
        if getattr(legs, "student_only", False):
            # JointControl verifies the original command before any physics.
            legs.process_actions(action)
        else:
            legs.process_actions(torch.where(invalid_action[:, None], 0., action))
        graph = self.sim.graph
        if graph is None:
            # The first interval primes kernels. The next captures the
            # device step. Both still run the normal Lab host callbacks.
            for _ in range(SUBSTEPS):
                legs.apply_actions()
                self.ctx.step(render=False)
        else:
            # Reuse one solver graph. Write delay, push, and contact state
            # between ticks. Batch the Lab 3.1 host bookkeeping once per action.
            for _ in range(SUBSTEPS):
                legs.apply_actions()
                wp.capture_launch(graph)
            self.ctx.after_replay(SUBSTEPS)
        self.episode_length_buf.add_(1)
        fatal, local = self.sim.check_step()
        # Quarantine any non-finite state before FK and map indexing.
        bad = fatal | local | invalid_action
        legs.qpos.copy_(torch.where(bad[:, None], legs.initial, legs.qpos))
        legs.qvel.masked_fill_(bad[:, None], 0.)
        legs.finish_step()
        row = legs.transition
        bad = bad | ~torch.isfinite(row["reward"]) | ~torch.isfinite(row["forces"]).all((1, 2))
        legs.info["numeric_reset"] = bad.clone()
        # One mask read, shared with ordinary auto-reset. No per-substep
        # device-to-host read. Host diagnostics run only on exceptional steps.
        done = row["done"] | bad
        host_done, host_bad = torch.stack((done, bad)).cpu()
        if host_bad.any():
            self._isolate(bad, fatal, invalid_action)
        indices = host_done.nonzero(as_tuple=True)[0]
        self.last_auto_reset = None
        if len(indices):
            self.reset(done, ids=indices.to(self.device, non_blocking=True))
            # The camera needs these same host flags on the next tick. _isolate
            # has marked all bad rows done. Tie the mirror to this transition.
            self.last_auto_reset = (row["done"], host_done.numpy())

    def close(self):
        if self.ctx is None:
            return
        # Warp owns the buffers referenced by both scene-specific graphs.
        # Finish all readers before breaking the graph and callback references.
        if torch.device(self.device).type == "cuda":
            wp.synchronize_device(self.device)
        reset = getattr(self, "reset_lanes", None)
        if reset is not None:
            reset.graph = None
        if SimulationContext.instance() is self.ctx:
            SimulationContext.clear_instance()
        self.reset_lanes = self.action_manager = self.legs = self.sim = self.ctx = None
