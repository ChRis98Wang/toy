"""Standalone on-policy RL, initialized from the original student inference contract.

Training-only assets stay out of student.pt. No teacher, no plan cloning,
no off-policy transitions and no intervening evaluation jobs.
"""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from random import Random
import time

import torch

from . import distill, rl_clock, rl_critic, rl_gait_course, rl_parallel, v5_course, v5_parallel
from .action_risk import MULTI, VERSION as ACTION_RISK
from .distill_mix import MixedLayout
from .distill_policy import FORMAT
from .distill_ppo import PPOConfig
from .distill_protocol import K_INPUTS, SINGLE_LOCK, packet_history
from .landing_bank import PARALLEL_VERSION, PATH_VERSION, TRAJECTORY_VERSION
from .mix_i import LEVELS, SHARES
from .vision_dr import V25_RAMP_STEPS

VERSION = "student_ppo_v1"
LAYOUT_ITERS = 25
STEPS = 128
# Preserve each inference contract, including models with identical dashboard names.
MIX = {v: "Mix-" + v for v in ("A", "B", "C", "D", "E", "F", "H")}
K = {v: v.title() for v in K_INPUTS}
FORKS = {PARALLEL_VERSION: "K-Footholds-V1", PATH_VERSION: "K-Footholds-V2",
         TRAJECTORY_VERSION: "K-Trajectory-Risk"}
RISK = {ACTION_RISK: "Action-Risk", MULTI: "Action-Risk-Multistep"}


def experiment(ck):
    """Resolve *after* strict tensor, actuator and architecture validation."""
    cfg = ck["config"]
    variant = cfg.get("mixed_variant")
    if cfg.get("vision_dr") != "v25" or cfg.get("dr_profile") != "deploy":
        raise ValueError("Expected the deploy/V25 student contract")
    if cfg.get("task", distill.TASK) != distill.TASK or not cfg.get("robot_sha256"):
        raise ValueError("Missing Toy robot identity")
    if variant == "K":
        mode = K[cfg.get("k_inputs", "full")]
        if "v5_foot_rank" in cfg:
            return "K-Trajectory-V5-Foot-Rank"
        if "v4_bias" in cfg:
            return "K-Trajectory-V4-" + cfg["v4_bias"]
        if "parallel_footholds" in cfg:
            return FORKS[cfg["parallel_footholds"]]
        if "action_risk" in cfg:
            return RISK[cfg["action_risk"]] + "-" + mode
        return ("K-Motion-" if "motion_k" in cfg else "K-") + mode
    if variant not in MIX:
        raise ValueError("Unregistered Toy student variant")
    if ck["profile"] == "m":
        return "Memory-M"
    if cfg.get("action_profile") == SINGLE_LOCK:
        return "Single-Lock"
    if cfg.get("mix_i"):
        return f"Mix-I-{variant}-{cfg.get('risk_map_mode', 'legacy')}-{cfg.get('field_rank', 'off')}"
    return MIX[variant]


def layout(iteration, seed):
    index, tick = divmod(iteration - 1, LAYOUT_ITERS)
    counts = [*LEVELS, 48, 64, 80]
    cycle, slot = divmod(index, len(counts))
    Random((seed << 32) + cycle).shuffle(counts)
    # Same distribution from the first rollout and after a resume/extension.
    return MixedLayout(index, tick, counts[slot], 1., 1., 0., "late", 1.)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory-mode", choices=("learn", "verify", "control", "guided"),
                        help="Trajectory V3 only. Default learns predictions without a preference term.")
    parser.add_argument("--trajectory-toys", type=int, choices=LEVELS,
                        help="Validate and guide only this density (default 48)")
    parser.add_argument("--v5-direct", action="store_true", help="Fresh compact V5 PPO, no teacher")
    parser.add_argument("--gait-mode", choices=rl_clock.MODES, help="V5-Direct defaults to slow-ik. CPU control: slow")
    parser.add_argument("--direct-gait", action="store_true", help="Fresh V2 PPO with soft Trot guidance")
    parser.add_argument("--gpus", type=rl_parallel.devices, default=(),
                        help="Physical GPU IDs, e.g. 1,3. V5-Direct splits --num-envs across all cards.")
    parser.add_argument("--envs-per-gpu", "--num-envs-per-gpu", type=int, help="V5 only, explicit per-rank size")
    parser.add_argument("--cpu-workers", type=int, default=1, choices=(1, 2),
                        help="V5 CPU validation only. Two processes use Gloo.")
    parser.add_argument("student", type=Path, nargs="?", help="Original student.pt or latest.pt")
    parser.add_argument("--toy-root", type=Path, required=True)
    parser.add_argument("--plan", action="store_true", help="Read-only CPU checkpoint inspection")
    parser.add_argument("--source-sha256", help="Fail if the initial distilled checkpoint changed after preview")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue this RL directory's latest.pt")
    parser.add_argument("--front-square", action="store_true",
                        help="Migrate a legacy run on resume. New runs already use the front square.")
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--robot-mesh-dir", type=Path)
    parser.add_argument("--batch-envs", type=int, default=32)
    parser.add_argument("--num-envs", type=int, help="V5-Direct global total (default 1024), otherwise per GPU")
    parser.add_argument("--iters", type=int, help="Total RL iterations (50000 direct, 5000 finetune)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--std", type=float)
    parser.add_argument("--target-kl", type=float)
    parser.add_argument("--critic", choices=rl_critic.MODES, help="Training-only RL value function")
    parser.add_argument("--adv-weights", type=float, nargs=3, metavar=("NAV", "FALL", "TOY"),
                        help="Privileged A/B objective weights, in navigation, fall, toy order. Default 1 1 1.")
    parser.add_argument("--anticipate-toys", action="store_true", default=None,
                        help="Additional per-leg first-contact and hard-impact timing supervision")
    args = parser.parse_args(argv)
    if args.v5_direct:
        v5_parallel.configure_batch(parser, args)
        if (args.direct_gait or args.anticipate_toys or args.source_sha256 is not None
                or args.trajectory_mode not in (None, "learn") or args.trajectory_toys is not None):
            parser.error("V5-Direct is scratch PPO with the isolated V5 risk objective")
        args.direct_gait = True
        if not args.resume:
            args.gait_mode = args.gait_mode or "slow-ik"
        if not args.plan and args.device != "cpu" and (
                args.iters not in (None, 50000)
                or args.gait_mode == "slow"):
            parser.error("V5-Direct CUDA requires slow-ik and 50000 updates")
    elif args.gait_mode or args.envs_per_gpu is not None or args.cpu_workers != 1:
        parser.error("--gait-mode, --envs-per-gpu and --cpu-workers require v5-direct")
    if not args.plan and args.out is None:
        parser.error("Set --out to a new directory or use --plan")
    if args.direct_gait:
        if args.student or (args.resume and not args.out):
            parser.error("rl-gait starts from scratch. Use --resume --out DIR for a saved gait run")
        if args.resume:
            args.student = args.out / "latest.pt"
        else:
            args.num_envs = 1024 if args.num_envs is None else args.num_envs
            args.seed = 31517 if args.seed is None else args.seed
        if args.std is not None and not .035 <= args.std <= .5:
            parser.error("Direct PPO initial --std must be in [.035, .5]")
    elif args.student is None:
        parser.error("rl-finetune requires an existing student checkpoint")
    if args.iters is None:
        args.iters = 50000 if args.direct_gait else 5000
    if args.iters < 1 or args.batch_envs < 1:
        parser.error("Positive iteration and batch sizes required")
    return args


def configure(args, model, ck):
    cfg = ck["config"]
    name = experiment(ck)
    previous = cfg.get("rl_finetune")
    if args.source_sha256 is not None and (args.resume or args.direct_gait or args.source_sha256 != ck["sha256"]):
        raise ValueError("--source-sha256 must match the original distilled student at RL initialization")
    if args.resume != ("rl_finetune" in cfg):
        raise ValueError("Use --resume only for an existing RL latest.pt")
    if args.resume:
        if (not previous or previous.get("version") != VERSION or "optimizer" not in ck
                or args.student.name != "latest.pt" or args.student.is_symlink()
                or (args.out and args.student.resolve().parent != args.out.resolve())):
            raise ValueError("Resume the original RL run with its own latest.pt and optimizer")
        if not args.plan and args.iters <= ck["iteration"]:
            raise ValueError("--iters must exceed the saved RL iteration")
    old = previous or {}
    if args.resume and args.direct_gait != ("gait_schedule" in old):
        raise ValueError("Use the original rl-gait or rl-finetune entry to resume")
    v5 = getattr(args, "v5_direct", False)
    if v5 != bool(cfg.get("v5_direct")):
        raise ValueError("V5-Direct requires its own entry and checkpoint")
    if v5:
        if name != "K-Trajectory-V5-Foot-Rank" or ck["profile"] != "compact":
            raise ValueError("Expected compact V5-Direct")
        args.gait_mode = args.gait_mode or cfg["student_clock"]["mode"]
        if not args.plan and args.device != "cpu" and args.gait_mode != "slow-ik":
            raise ValueError("The unassisted control is CPU only")
    elif args.direct_gait and name != "K-Footholds-V2":
        raise ValueError("Direct Trot training requires K-Footholds-V2")
    defaults = dict(num_envs=cfg["num_envs"], seed=82517, lr=1e-4 if args.direct_gait else 3e-5,
                    std=cfg.get("ppo", {}).get("std", .02), target_kl=.02)
    for key, default in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, old.get(key, default))
    if v5 and not args.plan and args.device != "cpu" and (args.out / "FIXTURE_ONLY.txt").exists():
        raise ValueError("Cannot use a CPU probe for training")
    if not (args.num_envs >= 3 and 0 <= args.seed and args.seed + (args.iters - 1) // LAYOUT_ITERS < 2**31
            and 0 < args.lr <= .01
            and 0 < args.std <= .5 and 0 < args.target_kl <= .5):
        raise ValueError("Invalid sizes, seed, lr, std or target_kl")
    # One Adam proposal per rollout, with post-update replay/backtracking.
    ppo = PPOConfig(weight=1., std=args.std, epochs=1, target_kl=args.target_kl)
    spec = dict(version=VERSION, experiment=name, source_sha256=old.get("source_sha256", ck["sha256"]),
                source_iteration=old.get("source_iteration", ck["iteration"]),
                steps=STEPS, layout_iters=LAYOUT_ITERS, ppo=asdict(ppo),
                risk_grad_mode=cfg.get("risk_grad_mode", "shared") if "motion_k" in cfg else None,
                risk_field_detach_memory=cfg.get("risk_field_detach_memory", False),
                **{key: getattr(args, key) for key in defaults})
    old_square = old.get("front_square", False)
    if args.resume and old_square != cfg.get("front_square", False):
        raise ValueError("Saved PPO layout and student metadata disagree")
    args.migrate_square = bool(args.resume and getattr(args, "front_square", False) and not old_square)
    args.front_square = not args.resume or old_square or args.migrate_square
    if args.front_square or "front_square" in old:
        spec["front_square"] = args.front_square
    if "front_square_from" in old:
        spec["front_square_from"] = old["front_square_from"]
    if args.migrate_square:
        # Preserve source identity, optimizer, KL schedule and team size.
        spec["front_square_from"] = ck["iteration"] + 1
        previous = dict(previous, front_square=True, front_square_from=spec["front_square_from"])
    args.critic = args.critic or old.get("critic", "standard")
    if args.anticipate_toys is None:
        args.anticipate_toys = old.get("anticipate_toys", False)
    if args.critic not in rl_critic.MODES or (args.direct_gait and args.critic != "standard"):
        raise ValueError("Privileged critic modes are for rl-finetune without gait shaping")
    requested = getattr(args, "adv_weights", None)
    if args.critic == "standard" and requested is not None:
        raise ValueError("--adv-weights requires --critic privileged or privileged-split")
    args.adv_weights = rl_critic.weights(old.get("adv_weights", rl_critic.EQUAL) if requested is None else requested)
    if args.critic != "standard":
        # Legacy checkpoints omitted the field and always used equal weights.
        if not args.resume or "adv_weights" in old or args.adv_weights != rl_critic.EQUAL:
            spec["adv_weights"] = list(args.adv_weights)
        spec.update(critic=args.critic, critic_features=rl_critic.VERSION, privileged_width=rl_critic.WIDTH,
                    batch_envs=args.batch_envs,
                    value_heads=3 if args.critic == "privileged-split" else 1)
    if args.anticipate_toys:
        from .toy_anticipation import VERSION as ANTICIPATION
        if ("early_warning" not in cfg or model.future_risk is None or model.future_risk.windows is None
                or model.spatial_actor is None):
            raise ValueError("--anticipate-toys requires a K student with nested early warnings")
        spec.update(anticipate_toys=True, anticipation_version=ANTICIPATION)
    nproc = args.world_size if v5 else max(len(args.gpus), 1)
    if nproc > 1:
        if args.seed + (nproc-1) * 1000003 + (args.iters-1)//LAYOUT_ITERS >= 2**31:
            raise ValueError("Multi-GPU seed out of range")
        spec["world_size"] = nproc
        if v5:
            spec.update(v5_parallel.plan(args, STEPS))
    if cfg.get("parallel_footholds") == TRAJECTORY_VERSION:
        args.trajectory_mode = args.trajectory_mode or old.get("trajectory_mode", "learn")
        if "v4_bias" in cfg and args.trajectory_mode == "guided":
            raise ValueError("V4 attention isolation excludes additional V3 action-preference guidance")
        args.trajectory_toys = None if v5 else args.trajectory_toys or old.get("trajectory_toys", 48)
        spec.update(trajectory_mode=args.trajectory_mode, trajectory_toys=args.trajectory_toys)
        if args.trajectory_mode != "learn":
            from .trajectory_guide import holdout_seeds
            holdout_seeds(cfg, args, ck["iteration"] if args.resume else 0, nproc)
    elif getattr(args, "trajectory_mode", None) or getattr(args, "trajectory_toys", None):
        raise ValueError("Trajectory experiments require a distilled K-Trajectory-Risk checkpoint")
    args.gait_guidance = args.direct_gait
    if args.direct_gait:
        spec.update(gait_schedule=rl_gait_course.VERSION, initialization="random", experiment=name + "-RL-Gait")
        if v5:
            clock = rl_clock.contract(args.gait_mode)
            if (clock != cfg.get("student_clock") or model.foot_memory.frequency != ck["frequency"]
                    or ck["frequency"] != clock["frequency"]):
                raise ValueError("Cannot change the V5-Direct clock on resume")
            spec.update(gait_schedule=v5_course.VERSION, student_clock=clock, experiment="V5-Direct",
                        profile=ck["profile"], v5_foot_rank=cfg["v5_foot_rank"], v4_bias=cfg["v4_bias"],
                        densities=list(v5_course.DENSITIES), v5_direct=True)
        args.resident_capacity = 80 if v5 else 96
        if args.resume:
            (v5_course if v5 else rl_gait_course).Course.restore(ck)
    if args.resume and previous != spec:
        raise ValueError("Cannot change the RL configuration on resume")
    args.eval = args.eval_teacher = False
    args.rl_only = args.progressive_dr = True
    args.lab_graph = args.device.startswith("cuda")
    args.sync_read = model.sync_read
    args.packet_dr = packet_history(cfg)
    args.mix_i = bool(cfg.get("mix_i"))
    args.start_mode = cfg.get("start_mode", "standard")
    args.teacher_speed = cfg.get("teacher_speed", .2)
    args.student_gait = cfg.get("gait")
    args.adaptive_speed = cfg.get("adaptive_speed", False)
    args.toy_shapes = cfg.get("toy_shapes", "classic")
    args.progressive_timeout = cfg.get("progressive_timeout", False)
    args.finish_lead_m = cfg.get("finish_lead_m", 0.)
    args.fan_fov_deg = cfg.get("fan_fov_deg", 60)
    args.contact_cone = distill._student_cone(model.sync_read)
    args.spatial_v2 = model.candidates is not None or model.spatial_actor is not None
    args.terrain_weight = cfg.get("terrain_weight", 0.)
    args.risk_weight = cfg.get("risk_weight", 0.)
    args.foothold_weight = 0.
    args.vision_dr = "v25"
    args.wheel_assembly = cfg.get("k_inputs") == "wheel-risk"
    args.collect_sole = cfg.get("action_risk") == MULTI or "parallel_footholds" in cfg
    robot = args.toy_root / "assets/t1.xml"
    if not args.plan or robot.exists():
        if cfg["robot_sha256"] != distill.digest(robot):
            raise ValueError("Wrong T1 robot XML for this student")
    if not args.plan or args.robot_mesh_dir:
        distill._vision_geometry(args, cfg)
    return spec, ppo


def modules(model, ck, args):
    from .distill_aux import MemoryHeads
    from .train import make_optimizer

    cfg = ck["config"]
    if args.critic != "standard":
        if args.resume and not isinstance(ck.get("training_value"), dict):
            raise ValueError("Missing privileged critic in RL checkpoint")
        rl_critic.attach(model, args.critic, ck["training_value"] if args.resume else None,
                         adv_weights=getattr(args, "adv_weights", rl_critic.EQUAL))
    else:
        model.critic.requires_grad_(True)
    # All action paths, including the legacy plan mapper, must be covered
    # by actor backtracking. Never add a shared parameter to Adam twice.
    if model.plan_action is not None:
        model.plan_action.predictor.requires_grad_(False)
    optimizer = make_optimizer(model, args.lr, exclude=model.critic.parameters() if args.critic != "standard" else ())
    heads = None
    if args.terrain_weight or args.risk_weight:
        heads = MemoryHeads(model.actor.memory_dim, args.terrain_weight, args.risk_weight, 0.,
                            foothold_weight=cfg.get("foothold_weight", 0.),
                            support=model.adaptive_distill).to(args.device)
        if model.plan_action is not None:
            heads.foothold = model.plan_action.predictor
        if args.resume or "auxiliary" in ck:
            heads.load_state_dict(ck["auxiliary"], strict=True)
        if heads.foothold is not None:
            heads.foothold.requires_grad_(False)
        optimizer.add_param_group(dict(params=[p for p in heads.parameters() if p.requires_grad]))
    if "motion_k" in cfg:
        from .k_guard import separate_risk_group
        separate_risk_group(optimizer, model)
        if getattr(args, "trajectory_mode", None) in ("control", "guided", "verify"):
            # Preserve optimizer group order on resume. With grad=None Adam
            # leaves the weights and moment clocks of the frozen field alone.
            model.risk_field.requires_grad_(False)
    action_risk = None
    if "action_risk" in cfg:
        from .action_risk import ActionRiskTrainer
        action_risk = ActionRiskTrainer(model, ck if args.resume else None, version=cfg["action_risk"])
        if not args.resume and "action_risk" in ck:
            action_risk.head.load_state_dict(ck["action_risk"]["head"], strict=True)
        if action_risk.guide is not None:
            raise ValueError("No pre-finetune guidance receipt applies to a new policy")
    if args.resume:
        optimizer.load_state_dict(ck["optimizer"])
    return optimizer, heads, action_risk


def _module_name(name):
    if name.startswith("training_value."):
        return "critic"
    if name.startswith("risk_field.paths."):
        return "path_risk"
    if name.startswith("spatial_actor."):
        part = name.split(".")[1]
        return part if part in ("landing_reader", "map_encoder", "motion") else "spatial_actor"
    if name.startswith("actor.odo_"):
        return "odometry"
    if name.startswith("actor.observation_encoders."):
        return "depth"
    if name.startswith(("actor.module.", "actor.residual_encoder.")):
        return "actor"
    if name.startswith("actor."):
        return "transformer"
    return name.split(".", 1)[0]


@torch.no_grad()
def _audit(model, heads, risk):
    """Net displacement after backtracking. Not a measure of prediction quality."""
    groups = {}
    seen = set()
    for net, prefix in ((model, ""), (heads, "aux_"), (risk.head if risk else None, "action_risk")):
        if net is None:
            continue
        for name, p in net.named_parameters():
            if p in seen:
                continue
            seen.add(p)
            key = prefix if prefix == "action_risk" else prefix + _module_name(name)
            groups.setdefault("rl_delta_" + key + "_l2", []).append((p, p.detach().clone()))

    @torch.no_grad()
    def report():
        norms = [torch.stack([(p - old).float().square().sum() for p, old in group]).sum().sqrt()
                 for group in groups.values()]
        return dict(zip(groups, torch.stack(norms).tolist()))
    return report


def checkpoint(out, model, ck, spec, iteration, optimizer, heads, risk, course=None, foot_guard=None):
    # Keep the original architecture switches for JointController, play and eval.
    payload = dict(format=FORMAT, profile=ck["profile"], frequency=ck["frequency"], iteration=iteration,
                   config=dict(ck["config"], rl_finetune=spec),
                   student={k: v for k, v in model.state_dict().items() if not k.startswith("training_value.")})
    if "front_square" in spec:
        payload["config"]["front_square"] = spec["front_square"]
    if course is not None:
        payload["gait_course"] = course.dump()
        if model.ik_fade is not None:
            if model.ik_fade.iteration != iteration:
                raise ValueError("Refusing out-of-sync IK checkpoint")
            payload["ik_fade"] = model.ik_fade.dump()
    if foot_guard is not None and spec.get("v5_direct") and foot_guard.beta:
        from .trajectory_guard import validate_active
        validate_active(foot_guard.beta, foot_guard.stats)
        payload["risk_gate"] = dict(foot_guard.stats)
    train = dict(payload, optimizer=optimizer.state_dict(),
                 steps_collected=iteration * spec["num_envs"] * spec.get("world_size", 1) * STEPS)
    if foot_guard is not None and spec.get("v5_direct"):
        train["risk_guard"] = foot_guard.dump()
    if hasattr(model, "training_value"):
        train["training_value"] = model.training_value.state_dict()
    if heads is not None:
        train["auxiliary"] = heads.state_dict()
    if risk is not None:
        train["action_risk"] = risk.state_dict()
    distill.save(out / "latest.pt", train)
    distill.save(out / "student.pt", payload)


def _resume_metrics(path, start):
    """Keep any uncheckpointed suffix for diagnosis without duplicate live iterations."""
    distill._resume_tail(path)
    if not path.exists():
        return
    with path.open("r+b") as log:
        while line := log.readline():
            if json.loads(line)["iteration"] > start:
                log.seek(-len(line), os.SEEK_CUR)
                tail = log.read()
                path.with_name("uncommitted-%d.jsonl" % time.time_ns()).write_bytes(tail)
                log.seek(-len(tail), os.SEEK_CUR)
                log.truncate()
                break


def _course(args, ck):
    module = v5_course if getattr(args, "v5_direct", False) else rl_gait_course
    return module.Course.restore(ck) if args.resume else module.Course(args.seed)


def train(args, model, ck, spec, ppo, team=None):
    from .distill_env import scene
    from .distill_loss import update_student
    from .distill_rollout import Stream

    cfg = ck["config"]
    start = through = live = ck["iteration"] if args.resume else 0
    rank = team.rank if team else 0
    primary = rank == 0
    distributed_v5 = team is not None and getattr(args, "v5_direct", False)
    root_out = args.out
    course = None
    if args.direct_gait:
        course = _course(args, ck)
        if args.migrate_square:
            course.passed = 0
            course.pending = [[0] * 8 for _ in course.pending]
    if team:
        # All workers passed the empty-directory guard. Extra ranks own only
        # their local sensor/domain manifests, fault files and diagnostics.
        team.verify(json.dumps([ck["sha256"], spec, cfg], sort_keys=True))
        if not primary or distributed_v5:
            rank_out = root_out / f"rank-{rank:02d}"
            rank_out.mkdir(exist_ok=args.resume)
            if not primary:
                args.out = rank_out
    # A dashboard scanning for metrics.jsonl must count this policy only once.
    metrics_path = args.out / ("metrics.jsonl" if primary else "worker.jsonl")
    if args.resume:
        manifest = args.out / "rl.json"
        on_disk = json.loads(manifest.read_text()) if manifest.is_file() else None
        if on_disk != spec:
            if not args.migrate_square or on_disk != cfg["rl_finetune"]:
                raise ValueError("This directory does not match the saved RL manifest")
            # Atomic per-rank publication. A retry before the first new
            # checkpoint accepts the same migration, never another recipe.
            tmp = manifest.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
            tmp.replace(manifest)
        _resume_metrics(metrics_path, start)
    else:
        (args.out / "rl.json").write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
    torch.manual_seed(args.seed)
    model.to(args.device)
    optimizer, heads, risk = modules(model, ck, args)
    if team:
        team.initialize(optimizer)
        if risk is not None:
            team.initialize(risk.optimizer)
    for key in ("optimizer", "auxiliary", "action_risk", "training_value"):
        ck.pop(key, None)
    motion = "motion_k" in cfg
    env = stream = None
    stage = "layout"
    run_start = time.monotonic()
    previous_start = None
    trajectory = spec.get("trajectory_mode")
    # A trainable V5 risk model must continue to earn its bias on new RL
    # layouts. Never alter the saved beta for inference or frozen validation.
    foot_guard = None
    if "v5_foot_rank" in cfg and trajectory == "learn":
        from .trajectory_guard import Guard
        foot_guard = Guard(cfg["v4_bias"])
        if args.resume and cfg.get("v5_direct"):
            foot_guard.restore(ck["risk_guard"], model.spatial_actor.landing_reader, args.device)

    def start_layout(active, seed):
        nonlocal env, stream
        args.mixed_layout = active
        torch.manual_seed(seed)
        env = scene(args, seed, active.toys, None, resident=env)
        distill._model_limits(model, env.legs)
        if stream is None:
            stream = Stream(env, None, model, seed, args.vision_dr, rl_only=True,
                            vision_seed_mode=cfg.get("vision_seed_mode", "legacy"),
                            heavy_probability=active.heavy, ppo=ppo, fast_distill=True,
                            fused_tof=args.lab_graph)
            stream.anticipate_toys = args.anticipate_toys
            stream.v5_foot_rank = "v5_foot_rank" in cfg
            stream.v5_direct = cfg.get("v5_direct", False)
        else:
            stream.start_layout(seed, active.heavy)
        if stream.v5_direct and team:
            stream.set_rl_roles(seed, sampled=v5_parallel.sampled_lanes(args.num_envs, team.size, rank))
        else:
            stream.set_rl_roles(seed)
        if stream.v5_direct and (stream.takeover.any() or not stream.ppo_lanes.any()
                                 or stream.ppo_lanes.all()):
            raise RuntimeError("V5-Direct requires independent deterministic and sampled student lanes")

    def holdout(seed, step):
        # Reuse the resident scene, but reset the episode, all memory and
        # sensor generators before each held-out layout and before training.
        if step == 0:
            active = replace(layout(1, args.seed), toys=args.trajectory_toys)
            start_layout(active, seed)
            stream.ppo_lanes.zero_()
        env.begin_rollout(step + 1)
        model.eval()
        _, trials, checks = stream.collect(STEPS, V25_RAMP_STEPS + step * STEPS, 0.)
        distill._verify_graph(env, args.lab_graph)
        if checks["teacher_fraction"] or trials["ppo_lane"].any() or trials["takeover"].any():
            raise RuntimeError("Trajectory verification requires deterministic student control")
        return trials

    try:
        if trajectory in ("verify", "guided", "control"):
            from .trajectory_guide import holdout_seeds, verify
            stage = "trajectory_validation"
            seeds = holdout_seeds(cfg, args, start, team.size if team else 1)
            report = verify(seeds, team, holdout)
            report.update(checkpoint=ck["sha256"], toys=args.trajectory_toys, full_dr=True,
                          mode=trajectory, starting_iteration=start)
            path = args.out / f"trajectory-validation-{start}.json"
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            if primary:
                print(json.dumps(report, allow_nan=False), flush=True)
            if trajectory == "verify":
                distill._progress(args.out, start, through, "finished", live_iteration=live)
                return
            if trajectory == "guided" and not report["passed"]:
                raise RuntimeError(f"Trajectory validation failed before any RL update. See {path}")
            run_start = time.monotonic()
        for i in range(start + 1, args.iters + 1):
            t0 = time.monotonic()
            if team:
                team.start()
            if args.lab_graph:
                torch.cuda.reset_peak_memory_stats()
            active = args.mixed_layout = course.layout() if course else layout(i, args.seed)
            seed = args.seed + active.layout + rank * 1000003
            if course:
                ppo = replace(ppo, std=course.std(args.std))
            if i == start + 1 or active.layout_steps == 0:
                stage = "layout"
                distill._progress(args.out, start, through, "running", live_iteration=live, phase=stage,
                                  layout=active.layout, toys=active.toys, active_iteration=i)
                start_layout(active, seed)
                if foot_guard is not None and (active.layout_steps == 0 or not cfg.get("v5_direct")):
                    if not active.toys:
                        foot_guard.rows.clear()
                    foot_guard.activate(model.spatial_actor.landing_reader, not active.toys)
            if course:
                stream.gait_weight = course.weight
                stream.ppo = ppo
            stage = "collect"
            env.begin_rollout(i)
            model.eval()
            before = env.sim.replays
            initial, batch, scores = stream.collect(STEPS, V25_RAMP_STEPS + (i - 1) * STEPS, 0.)
            if foot_guard is not None and active.toys:
                foot_guard.observe(batch, active.layout_steps + 1 == LAYOUT_ITERS, team,
                                   sync_pending=distributed_v5)
            distill._verify_graph(env, args.lab_graph)
            t1 = time.monotonic()
            stage = "update"
            model.train()
            if trajectory in ("control", "guided"):
                model.risk_field.eval()
                if trajectory == "guided" and active.toys == args.trajectory_toys:
                    from .trajectory_guide import preferences
                    batch.update(preferences(batch))
            for group in optimizer.param_groups:
                group["lr"] = args.lr * group.get("k_lr_factor", 1.)
            if risk is not None:
                risk.begin(i, active.toys, 1., 1.)
            audit = i == start + 1 or i % 100 == 0
            deltas = _audit(model, heads, risk) if audit else None
            if args.anticipate_toys and "issued_onsets" not in batch:
                raise RuntimeError("Missing action-time toy forecasts")
            metrics = update_student(
                model, optimizer, initial, batch, args.batch_envs, heads=heads, ppo=ppo, rl_only=True,
                imitation_scale=0., motion_k=motion, stable_k="stable_k" in cfg,
                early_warning="early_warning" in cfg, action_risk=risk,
                packed_odometry=args.lab_graph, audit_history=motion and audit, team=team)
            if deltas is not None:
                metrics.update(deltas())
                del deltas
            del batch, initial
            if not metrics["student_updates"]:
                raise RuntimeError("No valid PPO actions in rollout")
            if args.lab_graph:
                torch.cuda.current_stream().synchronize()
            end = time.monotonic()
            domain = scores.pop("domain")
            demos = scores.pop("teacher_only")
            if scores.pop("teacher_fraction") or demos["episodes"]:
                raise RuntimeError("Unexpected teacher-controlled transition")
            greedy = {k.removeprefix("mix_i_greedy_"): v for k, v in domain.items()
                      if k.startswith("mix_i_greedy_")}
            if "episodes" not in greedy:
                raise RuntimeError("Missing deterministic student diagnostics")
            faults = env.fault_stats()
            if distributed_v5:
                risk_totals = metrics.pop("global_risk", {})
                local = dict(domain, **metrics, student_only=greedy.copy(), student_all=scores.copy())
                local.update({k: v for k, v in scores.items() if k.startswith("gait_")})
                diagnostics = v5_parallel.diagnostics(team, metrics, domain, scores, seed, faults)
            perf = rl_parallel.performance(team, args, metrics, scores, greedy, t1 - t0, end - t1, domain)
            if distributed_v5:
                perf.update(diagnostics, global_batch=STEPS * perf["global_envs"], envs_per_rank=args.num_envs,
                            global_sampled_lanes=spec["global_sampled_lanes"],
                            global_deterministic_lanes=spec["global_deterministic_lanes"],
                            global_peak_allocated_mib=sum(perf["gpu_peak_mib"]))
            # Includes earlier checkpoints, logging, graph captures and wall wait.
            perf["wall_steps_per_second"] = round(
                (i - start) * STEPS * perf["global_envs"] / (time.monotonic() - run_start))
            if previous_start is not None:
                perf["previous_iteration_s"] = t0 - previous_start
            previous_start = t0
            if args.gpus:
                perf.update(gpu_ids=args.gpus, physical_gpu=args.gpus[rank])
            if team:
                domain.update({"mix_i_greedy_" + key: value for key, value in greedy.items()})
                perf.update(rank=rank, diagnostic_scope="local",
                            episode_scope="global", kl_scope="rank_max")
            if course:
                # Only change the deterministic actuator map after replay,
                # auxiliary gradients and the full KL guard have completed.
                if getattr(args, "gait_mode", None):
                    perf.update(gait_mode=args.gait_mode, gait_hz=ck["frequency"],
                                nominal_speed_mps=cfg["teacher_speed"], stance_duty=rl_clock.SLOW["duty"])
                    if model.ik_fade is not None:
                        perf.update(model.ik_fade.advance(i, course.fading))
                        perf["ik_schedule"] = spec["student_clock"]["ik"]
                    else:
                        perf.update(ik_alpha=0., ik_next_alpha=0., ik_pure_updates=i)
                perf.update(course.advance(i, greedy, scores["gait_leg_ticks"], scores["gait_consistency"]))
                perf.update(ppo_std=ppo.std, **{k: v for k, v in scores.items() if k.startswith("gait_")})
            tags = {key: cfg[key] for key in ("mixed_variant", "action_profile", "k_inputs", "motion_k",
                    "risk_grad_mode", "action_risk", "parallel_footholds", "risk_map_mode", "field_rank",
                    "risk_field_mode", "risk_field", "v5_foot_rank", "gait", "teacher_iteration", "teacher_toys") if key in cfg}
            if trajectory:
                tags.update(trajectory_mode=trajectory, trajectory_toys=active.toys if cfg.get("v5_direct") else args.trajectory_toys,
                            landing_memory="trajectory_transformer_v3")
                if "v4_bias" in cfg:
                    tags.update(landing_memory="trajectory_transformer_v4", v4_bias=cfg["v4_bias"],
                                v4_beta=model.spatial_actor.landing_reader.v4_beta.item())
                if foot_guard is not None:
                    tags.update(foot_guard.stats, risk_field_target="sole_20mm_foot_leg_hard_200ms")
                if cfg.get("v5_direct"):
                    physics_dt = env.sim.mj_model.opt.timestep
                    tags.update(v5_direct=True, device=args.device, risk_beta=tags["v4_beta"],
                                assisted=perf["ik_alpha"] > 0., risk_supervision=bool(active.toys),
                                physics_dt_s=physics_dt, physics_hz=1. / physics_dt, control_hz=1. / env.step_dt,
                                deterministic_lanes=int((~stream.ppo_lanes).sum()),
                                sampled_lanes=int(stream.ppo_lanes.sum()))
                metrics.setdefault("trajectory_guided_samples", 0)
            if args.critic != "standard":
                tags.update({f"adv_{k}_weight": w for k, w in zip(rl_critic.HEADS, args.adv_weights, strict=True)})
            record = dict(iteration=i, seed=seed, toys=active.toys, pid=os.getpid(), layout=active.layout,
                          task=distill.TASK, rl_finetune=VERSION, experiment=spec["experiment"],
                          critic=args.critic, anticipate_toys=args.anticipate_toys,
                          anticipation_scope="global" if args.anticipate_toys else None,
                          source_iteration=spec["source_iteration"], source_sha256=spec["source_sha256"],
                          student_phase="ppo", curriculum="mixed",
                          mixed_phase="late", num_envs=args.num_envs, rollout=STEPS, profile=ck["profile"],
                          teacher_probability=0., teacher_fraction=0., teacher_only=demos, imitation_scale=0.,
                          mix_i_greedy_target=SHARES["late"][1], mix_i_ppo_target=SHARES["late"][2],
                          dr_profile="deploy", vision_dr=args.vision_dr, contact_cone=args.contact_cone,
                          dr_physics_full_target=active.full, dr_vision_heavy_target=active.heavy,
                          start_mode=args.start_mode, toy_shapes=args.toy_shapes, front_square=args.front_square,
                          student_only=greedy, student_all=scores,
                          steps=i * STEPS * perf["global_envs"], sample_s=t1 - t0, update_s=end - t1,
                          elapsed_s=end - t0, steps_per_second=round(STEPS * args.num_envs / (end - t0)),
                          learning_rate=metrics["actor_lr_effective"], base_learning_rate=args.lr,
                          physics_replays_this_iter=env.sim.replays - before,
                          **tags, **domain, **metrics, **perf, **faults)
            if distributed_v5:
                # No rank may move to another course, actuator map, Adam schedule
                # or risk gate while its peers expect the current protocol.
                team.verify(json.dumps([course.dump(), model.ik_fade.dump() if model.ik_fade else None,
                                        foot_guard.stats, ppo.std, metrics["ppo_backtracks"],
                                        [(g["lr"], g.get("k_lr_factor")) for g in optimizer.param_groups]],
                                       sort_keys=True, allow_nan=False))
                worker = dict(record, **local)
                worker.update(episode_scope="local", risk_scope="local", kl_scope="rank_max",
                              peak_allocated_mib=perf["gpu_peak_mib"][rank])
                with (rank_out / "worker.jsonl").open("a") as f:
                    print(json.dumps(worker, allow_nan=False), file=f)
                record.update(risk_totals)
                record.update(risk_scope="global", numeric_reset=perf["global_numeric_reset"],
                              ppo_samples=perf["global_ppo_samples"], valid_samples=perf["global_valid_samples"],
                              steps_per_second=perf["global_steps_per_second"],
                              sampled_lanes=spec["global_sampled_lanes"],
                              deterministic_lanes=spec["global_deterministic_lanes"])
            if primary or not distributed_v5:
                line = json.dumps(record, allow_nan=False)
                with metrics_path.open("a") as f:
                    print(line, file=f)
                if primary:
                    print(line, flush=True)
            live = i
            if i % LAYOUT_ITERS == 0 or i == args.iters or i == 1:
                stage = "save"
                if primary:
                    checkpoint(args.out, model, ck, spec, i, optimizer, heads, risk, course, foot_guard)
                if team:
                    team.barrier()
                through = i
            distill._progress(args.out, start, through, "running", live_iteration=i, phase="train",
                              layout=active.layout, toys=active.toys)
        distill._progress(args.out, start, through, "finished", live_iteration=live)
    except (Exception, KeyboardInterrupt) as exc:
        distill._progress(args.out, start, through, "error", exc, live_iteration=live, phase=stage)
        raise
    finally:
        if env is not None:
            stream = None
            distill._close(env)


def _execute(args, team):
    if args.direct_gait and not args.resume:
        from .rl_gait_init import fresh
        model, ck = fresh(args)
    else:
        model, ck = distill.read_student(args.student)
    spec, ppo = configure(args, model, ck)
    if args.plan:
        # Materialize the exact optimizer/auxiliary configuration, even without Lab.
        args.device = "cpu"
        modules(model, ck, args)
        gate = None
        if args.direct_gait:
            gate = _course(args, ck)
        first = gate.layout() if gate else layout(ck["iteration"] + 1 if args.resume else 1, args.seed)
        timing = {}
        if getattr(args, "v5_direct", False):
            from .tof_reduce import RAW_SHAPE, POLICY_SHAPE
            from t1.sim import DT, SUBSTEPS
            timing.update(ik_alpha=model.ik_alpha, risk_beta=model.spatial_actor.landing_reader.v4_beta.item(),
                          raw_shape=RAW_SHAPE, policy_shape=POLICY_SHAPE, teacher_fraction=0.,
                          imitation_scale=0., control_hz=1./DT, physics_hz=SUBSTEPS/DT,
                          risk_queries=model.spatial_actor.landing_reader.points,
                          parameters=sum(p.numel() for p in model.parameters()))
        if args.v5_direct:
            spec.update(v5_parallel.plan(args, STEPS))
        else:
            spec["global_envs"] = args.num_envs * max(len(args.gpus), 1)
        print(json.dumps(dict(**spec, **timing, resume=args.resume, until=args.iters,
                              requested_gpus=args.gpus,
                              initial_gait_weight=gate.weight if gate else None,
                              next_std=gate.std(args.std) if gate else args.std,
                              robot_checked=(args.toy_root / "assets/t1.xml").exists(),
                              mesh_required="robot_mesh_sha256" in ck["config"].get("vision_geometry", {}),
                              auxiliary_restored="auxiliary" in ck, action_risk_restored="action_risk" in ck,
                              teacher=False, full_dr=True, first_layout=asdict(first)), indent=2))
        return
    root = distill.resolve_toy(args.toy_root)
    if args.resume and distill.digest(args.student) != ck["sha256"]:
        raise RuntimeError("RL checkpoint changed. Retry with the current latest.pt")
    distill._launch(args, root, runner=lambda: train(args, model, ck, spec, ppo, team))


def main(argv=None):
    args = options(argv)
    if args.v5_direct and int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Use one distill.sh v5-direct launcher per node, without an outer torchrun")
    if args.gpus and args.device != "cuda:0":
        raise ValueError("--gpus requires CUDA")
    if args.plan:
        return rl_parallel.launch(_execute, args)
    args.out.mkdir(parents=True, exist_ok=True)
    with distill._training_lock(args.out):
        rl_parallel.launch(_execute, args)


if __name__ == "__main__":
    main()
