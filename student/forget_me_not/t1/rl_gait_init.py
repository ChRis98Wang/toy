"""Fresh V5 compact or legacy V2 for direct PPO. No teacher or policy files."""

from dataclasses import asdict
from types import SimpleNamespace

import torch

from t1 import leg_ik
from t1.gait import gait_settings

from . import (distill, distill_fade, distill_navigation, foot_memory, future_risk,
               gait, k_motion, lead_warning, mix_i, risk_field, risk_windows, spatial_actor)
from . import rl_clock
from .distill_aux import SUPPORT_WEIGHT
from .distill_policy import ADAPTIVE_V2, FORMAT, JointStudent
from .distill_ppo import PPOConfig
from .distill_protocol import SPATIAL_ACTOR
from .landing_bank import PATH_VERSION, TRAJECTORY_VERSION
from .foot_rank import VERSION as FOOT_RANK


def fresh(args):
    """Match read_student's CPU return contract without a source checkpoint."""
    robot = distill.digest(args.toy_root / "assets/t1.xml")
    if robot != distill.digest(gait.MJCF):
        raise ValueError("The launch and student T1 robot XML must match")
    geometry = distill._vision_geometry(SimpleNamespace(
        sync_read=True, robot_mesh_dir=getattr(args, "robot_mesh_dir", None)))
    v5 = getattr(args, "v5_direct", False)
    mode = getattr(args, "gait_mode", None)
    if v5 and mode not in rl_clock.MODES:
        raise ValueError("V5-Direct requires an explicit student clock")
    clock = rl_clock.SLOW if v5 else gait_settings("trot-precision")
    std = getattr(args, "std", None)
    kl = getattr(args, "target_kl", None)
    ppo = PPOConfig(weight=1., epochs=1, std=.18 if std is None else std,
                    target_kl=.02 if kl is None else kl)
    # The joint controller validates these historical architecture and timing
    # keys on reload. teacher_speed is the gait clock's speed, not a policy.
    # The shared support decoder requires the legacy offset head to exist.
    # RL freezes that head and never asks for, or imitates, any plan target.
    cfg = dict(
        profile="paper", task=distill.TASK, preset=distill.SYNC_PRESET, robot_sha256=robot,
        seed=args.seed, num_envs=args.num_envs, steps=128, layout_iters=25,
        gait=clock["gait"], teacher_speed=clock["speed"], adaptive_speed=not mode,
        fan_fov_deg=112, finish_lead_m=.15, start_mode="mixed", toy_shapes="rich",
        progressive_timeout=False, contact_cone=distill._student_cone(True),
        sync_read=True, vision_geometry=geometry, vision_seed_mode="layout",
        dr_profile="deploy", vision_dr="v25", progressive_dr=True,
        student_navigation_dr=distill_navigation.describe(packets=True),
        mixed_variant="K", mix_i=mix_i.VERSION, k_scratch=True,
        action_profile=SPATIAL_ACTOR, k_inputs="full", motion_k=k_motion.VERSION,
        adaptive_distill=ADAPTIVE_V2, fade_distill=distill_fade.SPATIAL_VERSION,
        stable_k=mix_i.STABLE_K, ppo_reward="impact_v3", ppo=asdict(ppo),
        foot_memory=foot_memory.VERSION, future_risk=future_risk.VERSION,
        future_risk_steps=future_risk.HORIZON, future_risk_weight=future_risk.WEIGHT,
        risk_windows=risk_windows.VERSION, early_warning=lead_warning.VERSION,
        k_clean_warning=lead_warning.CLEAN_VERSION, risk_field=risk_field.VERSION,
        risk_field_mode="future", risk_map_mode="anchored", field_rank="off",
        parallel_footholds=PATH_VERSION, risk_field_detach_memory=True, risk_grad_mode="shared",
        risk_weight=0., terrain_weight=.02, support_weight=SUPPORT_WEIGHT, foothold_weight=.01,
    )
    if v5:
        cfg.update(profile="compact", parallel_footholds=TRAJECTORY_VERSION, v4_bias="normal",
                   v5_foot_rank=FOOT_RANK, v5_direct=True, front_square=True, risk_grad_mode="isolated")
    if mode:
        cfg["student_clock"] = rl_clock.contract(mode)
    distill_fade.validate(cfg)
    # The same joint/control limit intersection as JointControl in Lab.
    lo, hi = leg_ik.limits(torch.empty((), dtype=torch.float32, device="cpu"))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        # T1Policy already uses orthogonal gain .01 and zero output bias.
        model = JointStudent(cfg["profile"], lo, hi, sync_read=True, foot_memory=True,
                             future_risk=True, adaptive_distill=True)
        model.enable_risk_windows()
        model.enable_risk_field(cfg["risk_field_mode"], detach_memory=True)
        model.risk_field.sole = True
        model.risk_field.enable_parallel_footholds(cfg["parallel_footholds"])
        model.risk_field.v5_foot_rank = v5
        spatial_actor.install(model, clock["frequency"], inputs=cfg["k_inputs"], motion_k=True)
        model.spatial_actor.motion.risk_grad_mode = cfg["risk_grad_mode"]
        if v5:
            model.spatial_actor.landing_reader.enable_bias(cfg["v4_bias"], clock["frequency"])
        if mode:
            rl_clock.install(model, mode)
        model.critic.requires_grad_(True)
    return model, dict(format=FORMAT, profile=cfg["profile"], frequency=clock["frequency"],
                       config=cfg, iteration=0, sha256=None)
