"""Isaac Lab 3.x / Newton MJWarp. One policy step consists of ten instrumented physics steps."""
from dataclasses import MISSING
import torch

import isaaclab.sim as sim
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg, ArticulationCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg, mdp
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from ..model import DT, SUBSTEPS, CONTROL_DT, MOTORS, WHEELS

ACTIVE = [name + "_Joint" for name in MOTORS]
HOME = (0., .47006664, -1.08029492) * 2 + (0., .85539023, -1.62556761) * 2
LIMITS = [(-.43633,.43633), (-1.1868,4.3284), (-2.5831,2.5831)] * 2 + [
    (-1.5359,1.5359), (.034907,3.1067), (-2.4958,-.20944),
    (-1.57202,1.5359), (.034907,3.1067), (-2.4958,-.20944),
]


def _observe(env, view):
    return env.planc_runtime.obs(env.read_state(), view)


def _reward(env):
    return env.planc_info["reward"]


def _done(env):
    # First termination term runs just after the tenth scene.update().
    env.sample_contacts()
    if env.sample_count != SUBSTEPS:
        raise RuntimeError("Expected exactly ten Newton contact samples per control step")
    env.state = None
    env.planc_info = env.planc_runtime.finish(env.read_state())
    return env.planc_info["fail"] | env.planc_info["goal"]


class T1PositionAction(JointPositionAction):
    def apply_actions(self):
        # Ticks 1..9 are sampled immediately before applying the next held target.
        if self._env.started:
            self._env.sample_contacts()
        self._env.started = True
        self._env.timer = self._env.planc_runtime.profiler.section("physics")
        self._env.timer.__enter__()
        self._asset.actuators.target_command.set_position_index(
            value=self.processed_actions, joint_ids=self._joint_ids)


@configclass
class Targets:
    targets: mdp.JointPositionActionCfg = MISSING


@configclass
class View(ObservationGroupCfg):
    features: ObservationTermCfg = ObservationTermCfg(func=_observe)


def _obstacle(name, pos, **size):
    cls = sim.CuboidCfg if "size" in size else sim.CylinderCfg
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=cls(**size, collision_props=[sim.UsdPhysicsCollisionCfg(collision_enabled=True)]),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


def config(asset, num_envs, device, seed, rows):
    scene = InteractiveSceneCfg(num_envs=num_envs, env_spacing=6.)
    scene.robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot", spawn=sim.UsdFileCfg(usd_path=asset),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,.408), joint_pos=dict(zip(ACTIVE, HOME))),
        actuators={
            "legs": IdealPDActuatorCfg(joint_names_expr=ACTIVE, stiffness=80., damping=4.,
                                       actuator_effort_limit=32., joint_effort_limit=32.),
            "wheels": ImplicitActuatorCfg(joint_names_expr=list(WHEELS), stiffness=0., damping=.5),
        })
    scene.floor = _obstacle("Floor", (1.5, 0., -.05), size=(5.5, 3., .1))
    for i, (x, y, a, b, h, kind) in enumerate(rows):
        size = {"size": (2*a, 2*b, h)} if kind == 1 else {"radius": a, "height": h}
        name = f"Toy_{i:03d}"
        setattr(scene, name, _obstacle(name, (x,y,h/2), **size))
    solver = MJWarpSolverCfg(nconmax=96, njmax=512, integrator="implicitfast", use_mujoco_contacts=True)
    physics = NewtonCfg(solver_cfg=solver, num_substeps=1, use_cuda_graph=device.startswith("cuda"))
    action = mdp.JointPositionActionCfg(
        class_type=T1PositionAction, asset_name="robot", joint_names=ACTIVE, preserve_order=True,
        use_default_offset=True, scale=dict(zip(ACTIVE, (.25, .50, .75)*4)), clip=dict(zip(ACTIVE, LIMITS)))
    views = {key: View(features=ObservationTermCfg(func=_observe, params={"view": key}))
             for key in ("teacher", "critic", "student_a", "student_b")}
    cfg = ManagerBasedRLEnvCfg(
        sim=sim.SimulationCfg(dt=DT, render_interval=SUBSTEPS, physics=physics, device=device),
        seed=seed, scene=scene, decimation=SUBSTEPS, episode_length_s=20.,
        actions=Targets(targets=action), observations=views,
        rewards={"planc": RewardTermCfg(func=_reward, weight=1./CONTROL_DT)},
        terminations={"outcome": TerminationTermCfg(func=_done),
                      "timeout": TerminationTermCfg(func=mdp.time_out, time_out=True)})
    cfg.planc_layout = rows
    return cfg


class T1Env(ManagerBasedRLEnv):
    launch = None

    def __init__(self, cfg, phase, layout, speed, strict, noise, **kwargs):
        self.phase, self.layout = phase, layout
        self.options = dict(speed=speed, strict=strict, noise=noise)
        super().__init__(cfg, **kwargs)

    def load_managers(self):
        from .bridge import Bridge
        from ..runtime import Runtime

        physics = self.sim.physics_manager
        # Newton normally fuses decimation and only exposes the last contact sample.
        physics.set_decimation(1)
        self._physics_handles_decimation = False
        physics.add_contact_sensor(body_names_expr=".*/BASELINK")
        self.bridge = Bridge(self.scene["robot"], self.scene.env_origins, physics, len(self.layout))
        rows = torch.tensor(self.layout, device=self.device).reshape(1, -1, 6)
        self.planc_runtime = Runtime(self.num_envs, self.device, rows.expand(self.num_envs, -1, -1), **self.options)
        self.state, self.planc_info = None, {}
        super().load_managers()

    def read_state(self):
        if self.state is None:
            self.state = self.bridge.state()
        return self.state

    def _reset_idx(self, env_ids):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        if self.phase == "paired":
            phase = (env_ids % 2) * .5
        elif self.phase is None:
            phase = torch.rand(len(env_ids), device=self.device)
        else:
            phase = float(self.phase)
        self.planc_runtime.reset(env_ids, phase=phase)
        self.state = None
        super()._reset_idx(env_ids)

    def sample_contacts(self):
        self.timer.__exit__(None, None, None)
        with self.planc_runtime.profiler.section("contact_decode"):
            sample = self.bridge.contacts()
        self.planc_runtime.substep(*sample)
        self.sample_count += 1

    def step(self, action):
        self.started, self.sample_count = False, 0
        self.planc_runtime.begin(action)
        obs, reward, terminated, truncated, extras = super().step(action)
        return obs, reward, terminated, truncated, {**extras, "planc": self.planc_info}

    def close(self):
        try:
            super().close()
        finally:
            if self.launch is not None:
                self.launch.close()
                self.launch = None
