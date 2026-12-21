"""Register the dense course with mjlab. Keep t1.sim imports lazy during discovery."""

from dataclasses import dataclass
from functools import partial
from xml.etree import ElementTree as ET

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlBaseRunnerCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.viewer import ViewerConfig

from t1 import robot
from t1.course import course_half_width, layout, scene_xml
from t1.gait import gait_key, gait_settings
from . import STRICT_ID, TASK_ID
from .contacts import DEFAULT_LIMIT_N
from .domain import events
from .runner import TgiRunner

# The same layout and gait must be used for the MJCF and all neural terrain queries.
TASK = dict(seed=7, toys=112, **gait_settings("trot"))
KD = 0.5


def resolve_gait(requested, checkpoints, *, continuing=False, training=False):
    """All lanes in a registered task share a single reference trajectory."""
    if not checkpoints:
        if training and requested in (None, "cat"):
            if requested == "cat":
                print("Fresh --gait cat runs use cat-smooth (9x9). Old checkpoints retain their original gait.")
            return "cat-smooth"
        return requested or ("cat-smooth" if continuing else "trot")
    name = requested or checkpoints[0]["task"].get("gait", "trot")
    expected = gait_key(gait_settings(name))
    for ck in checkpoints:
        if gait_key(ck["task"]) != expected or ck["wheel_kd"] != KD:
            raise ValueError(
                f"Checkpoint gait or damping differs from {name}. "
                "Use the matching --gait and evaluate different gaits separately."
            )
    return name


def make_spec(seed=7, count=112, dr_profile="off", waypoint_mode="straight"):
    toys = layout(seed, count, dr_profile, half_width=course_half_width(waypoint_mode))
    root = ET.fromstring(scene_xml(robot.robot_xml(KD), toys, dr_profile=dr_profile, seed=seed))
    # Scene.attach does not propagate entity options. Set them on MujocoCfg.
    root.remove(root.find("option"))
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


@dataclass(kw_only=True)
class LegActionCfg(ActionTermCfg):
    mixed_start: bool = True
    continue_on_contact: bool = False
    limit_n: float | None = None
    layout_seed: int = 7
    toy_count: int = 112
    dr_profile: str = "off"
    waypoint_mode: str = "straight"
    paired: bool = False
    gait: str = "trot"

    def build(self, env):
        from .control import LegAction

        settings = dict(seed=self.layout_seed, toys=self.toy_count, **gait_settings(self.gait))
        return LegAction(self, env, settings, KD)


def collector_phase(env):
    """Timed training reads transitions directly and discards mjlab's observations."""
    legs = env.action_manager.get_term("legs")
    if legs.feedback is not None:
        # Keep the same post-reset sensor sample and delay history as actor_obs.
        # The timed policy consumes the cached state on its next call.
        legs.policy_state()
    return legs.phase[:, None]


def actor_obs(env):
    return env.action_manager.get_term("legs").actor_obs()


def critic_obs(env):
    return env.action_manager.get_term("legs").critic_obs()


def finish_step(env):
    # mjlab computes termination before rewards and automatic resets.
    return env.action_manager.get_term("legs").finish_step()


def reward(env):
    return env.action_manager.get_term("legs").transition["reward"]


def toy_contact(env):
    return env.action_manager.get_term("legs").info["toy_termination"]


def env_cfg(
    play=False, *, waypoint_mode="straight", limit_n=None, seed=7, toys=112,
    dr_profile="off", gait="trot", continue_on_contact=False, collect_only=False,
):
    if collect_only and play:
        raise ValueError("collect_only is for timed training, not playback")
    groups = (("collector", collector_phase),) if collect_only else (("actor", actor_obs), ("critic", critic_obs))
    if continue_on_contact and limit_n is None:
        raise ValueError("Continuing through toy contacts requires a force threshold")
    strict = limit_n is not None
    terminations = {"end": TerminationTermCfg(func=finish_step)}
    if strict and not continue_on_contact:
        terminations["toy_contact"] = TerminationTermCfg(func=toy_contact)
    terminations["time_out"] = TerminationTermCfg(func=mdp.time_out, time_out=True)
    entity = EntityCfg(
        spec_fn=make_spec if (seed, toys, dr_profile, waypoint_mode) == (7, 112, "off", "straight")
        else partial(make_spec, seed, toys, dr_profile, waypoint_mode),
        init_state=EntityCfg.InitialStateCfg(joint_pos=None),
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(target_names_expr=robot.ACTUATED_JOINT_NAMES),)
        ),
    )
    return ManagerBasedRlEnvCfg(
        seed=7,
        scene=SceneCfg(num_envs=1 if play else 64, entities={"robot": entity}),
        sim=SimulationCfg(
            mujoco=MujocoCfg(
                timestep=0.004,
                integrator="implicitfast",
                iterations=12,
                ls_iterations=8,
                ccd_iterations=32,
            ),
            nconmax=64,
            njmax=256,
        ),
        decimation=5,
        episode_length_s=18.0,
        events=events(dr_profile, seed, play),
        actions={
            "legs": LegActionCfg(
                entity_name="robot",
                mixed_start=not play,
                continue_on_contact=continue_on_contact,
                limit_n=limit_n,
                layout_seed=seed,
                toy_count=toys,
                dr_profile=dr_profile,
                waypoint_mode=waypoint_mode,
                paired=play,
                gait=gait,
            )
        },
        observations={
            name: ObservationGroupCfg(terms={"features": ObservationTermCfg(func=func)})
            for name, func in groups
        },
        terminations=terminations,
        scale_rewards_by_dt=False,
        rewards={"tgi": RewardTermCfg(func=reward, weight=1.0)},
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_ROOT,
            entity_name="robot",
            distance=1.8,
            elevation=-22.0,
        ),
    )


for task_id, limit_n in ((TASK_ID, None), (STRICT_ID, DEFAULT_LIMIT_N)):
    register_mjlab_task(
        task_id,
        env_cfg=env_cfg(limit_n=limit_n),
        play_env_cfg=env_cfg(play=True, limit_n=limit_n),
        rl_cfg=RslRlBaseRunnerCfg(
            seed=7,
            num_steps_per_env=40,
            max_iterations=10,
            experiment_name="qyro_t1_foothold" + ("_strict" if limit_n is not None else ""),
            logger="tensorboard",
            save_interval=5,
            upload_model=False,
            clip_actions=None,
            load_checkpoint="latest.pt",
        ),
        runner_cls=TgiRunner,
    )
