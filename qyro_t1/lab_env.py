"""Isaac Lab 3.1 headless collector. TGI owns the learning loop."""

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
from t1.sim import DT, SUBSTEPS
from .leg_control import LegControl
from .lab_physics import context


class LabEnv:
    lab_backend = True
    step_dt = DT
    physics_dt = DT / SUBSTEPS
    max_episode_length = 900

    def __init__(self, args, seed, count, warming):
        self.device, self.num_envs = device, n = args.device, args.num_envs
        self.cfg = SimpleNamespace(decimation=SUBSTEPS)
        self.profile = profile = args.dr_profile
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=device)
        toys = layout(seed, count, profile, half_width=course_half_width(args.waypoint_mode))
        xml = scene_xml(robot.robot_xml(0.5), toys, dr_profile=profile, seed=seed)
        fields = (
            DEPLOY_FIELDS
            if profile == "deploy"
            else MODEL_FIELDS
            if profile == "dynamics"
            else ("geom_friction",)
        )
        self.ctx = context(xml, n, device, self.physics_dt, fields, args.lab_graph)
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
                waypoint_mode=args.waypoint_mode,
                dr_profile=profile,
                limit_n=args.limit_n,
                continue_on_contact=args.continue_on_contact,
                mixed_start=warming if args.continue_on_contact else True,
            )
            legs.device, legs._env = device, self
            self.target = torch.zeros((n, 14), device=device)
            legs._entity = SimpleNamespace(data=SimpleNamespace(joint_pos_target=self.target))
            legs.setup(
                legs.cfg,
                self,
                dict(
                    seed=seed, toys=count, frequency=1.65, duty=0.6, speed=0.20, lift=0.079, precision=True
                ),
                0.5,
            )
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
        except BaseException:
            self.close()
            raise

    def get_term(self, name):
        if name != "legs":
            raise KeyError(name)
        return self.legs

    def reset(self, mask=None):
        sim, legs = self.sim, self.legs
        if mask is None:
            ids = torch.arange(self.num_envs, device=self.device)
            sim.reset()
        else:
            ids = mask.nonzero(as_tuple=True)[0]
            if not len(ids):
                return
            mjw.reset_data(sim.wp_model, sim.wp_data, wp.from_torch(mask.contiguous()))
        self.episode_length_buf[ids] = 0
        if legs.dynamics is not None:
            legs.dynamics.reset(ids)
            if legs.feedback is not None:
                legs.feedback.reset(ids, legs.dynamics.intensity)
            mjw.set_const(sim.wp_model, sim.wp_data)
        elif self.profile in PROFILES:
            lo, hi = PROFILES[self.profile].tangential_scale
            scale = lo + (hi - lo) * torch.rand((len(ids), 1), device=self.device, generator=self.rng)
            sim.model.geom_friction[ids, :, 0] = sim.get_default_field("geom_friction")[:, 0] * scale
        legs.reset(ids)
        if legs.feedback is not None:
            legs.policy_state()

    @torch.no_grad()
    def step(self, action):
        legs = self.legs
        legs.process_actions(action)
        for _ in range(SUBSTEPS):
            legs.apply_actions()
            self.ctx.step(render=False)
        self.episode_length_buf.add_(1)
        legs.finish_step()
        self.reset(legs.transition["done"])

    def close(self):
        # Warp owns the buffers referenced by the scene-specific physics graph.
        if torch.device(self.device).type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        SimulationContext.clear_instance()
