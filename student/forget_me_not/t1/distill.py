# Toy Trot mixed distillation, adapted from ChRis98Wang/forget-me-not eac8f39.
"""Register the single-traverse Toy teacher/student experiment on the T1 Lab CLI."""
import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from .distill_protocol import K_INPUTS, K_MODES, SPATIAL_ACTOR


TASK = "toys-distill"
_SEED_STRIDE = 1000003
SYNC_PRESET = "trot-precision-sync"
DEFAULT_AUX = dict(terrain_weight=.02, risk_weight=.05, foothold_weight=0.)
VISION_SEED_MODES = ("legacy", "layout")
TOY_SHAPES = ("classic", "rich")
# Numeric event tags for readers that cannot recover strings from scalars.
TB_STATES = dict(field_rank=("swept_v1", "off"), task=(TASK,), curriculum=("fixed", "progressive", "mixed"),
                 k_inputs=K_INPUTS, risk_grad_mode=("shared", "isolated", "partial"),
                 action_profile=("base", "latest", "history", "full", "conditioned", "single_lock", "spatial_actor"),
                 risk_map_mode=("legacy", "anchored"),
                 mixed_variant=("A", "B", "C", "D", "E", "F", "K"), mixed_phase=("early", "middle", "late", "warmup"),
                 student_phase=("distill", "ppo", "joint"), adaptive_distill=("adaptive_v1", "adaptive_v2"),
                 start_mode=("mixed", "standard", "approach"),
                 mix_g_decision=("collect", "warmup", "handoff", "insufficient", "fault", "coverage",
                                 "hold", "pass", "promote", "autonomous"),
                 motion_decision=("collect", "passed", "hold", "invalid", "handoff", "promote",
                                  "weak", "recover", "legacy_split"),
                 course_decision=("collect", "hold", "pass", "promote", "complete"),
                 profile=("small", "paper", "compact"), vision_dr=("off", "v25"), vision_seed_mode=VISION_SEED_MODES,
                 toy_shapes=TOY_SHAPES, gait=("cat-smooth", "trot-precision"),
                 contact_cone=("pyramidal", "elliptic"))


def _student_cone(sync_read):
    return "elliptic" if sync_read else "pyramidal"


def _schedule(parser, args):
    """Preserve the old CLI outside the opt-in long Trot rollout."""
    if args.preset:
        if ((args.init_student or args.ppo_from) and not args.adaptive_mix) or args.eval_student or args.eval_teacher or args.select_teacher:
            parser.error(f"--preset {args.preset} is for a new student or its own --resume")
        if args.toys is not None or args.course_max_toys not in (None, 80):
            parser.error(f"--preset {args.preset} requires the 4 to 80 toy curriculum")
        if args.steps is None:
            args.steps = 128
        if args.steps not in (32, 64, 128):
            parser.error("Use 32, 64 or 128 control steps for the precision Trot preset")
        args.course_max_toys = 80
        args.progressive_dr = True
        args.adaptive_course = not args.smoke
        if args.delta_weight is None and not args.resume:
            args.delta_weight = .3
        if args.foothold_weight is None and not args.resume:
            args.foothold_weight = .01
        # Keep map duration and the end of the hand-off fixed in 50 Hz
        # ticks. A control-authority change takes effect on the next reset.
        scale = args.steps // 32
    else:
        scale = 1
        if args.steps is None:
            args.steps = 32
    if args.layout_iters is None:
        args.layout_iters = 100 // scale
    if args.batch_envs is None:
        args.batch_envs = 64 if args.fast_distill else 32 // scale
    if args.teacher_only_iters is None:
        args.teacher_only_iters = math.ceil(250 / scale)
    if args.anneal_iters is None:
        args.anneal_iters = 1250 // scale
    if args.save_every is None:
        args.save_every = 100 // scale
    if args.until is None:
        args.until = 20000 // scale if args.preset else 5000


def _spatial_options(parser, *, play=False):
    parser.add_argument("--front-square", action=argparse.BooleanOptionalAction, default=None,
                        help="Play/eval override. Use --front-square once to move a legacy K run onto the new layout.")
    parser.add_argument("--start-mode", choices=("standard", "mixed", "approach"),
                        default="standard" if play else None,
                        help="Original start, 50/50 mix or a physical 0.50 m approach. Eval defaults to standard.")
    parser.add_argument("--foot-read", choices=("all", "latest", "off", "grid"),
                        help="Use all ToF history, the last frame, no evidence, or the fixed grid on adaptive v2.")
    parser.add_argument("--ablate-candidate", action="store_true",
                        help="Disable the learned candidate correction on adaptive v2.")


def options(argv=None):
    parser = argparse.ArgumentParser(prog="bash distill.sh resume", description=__doc__)
    parser.add_argument("--legacy-mix", action="store_true", help="Reproduce the original mixed experiment")
    parser.add_argument("--mix-i", action="store_true", help="Joint DAgger and PPO from H/E/F")
    parser.add_argument("--adaptive-mix", action="store_true",
                        help="Gate teacher exit, density and DR on student episodes. Use with --fresh-mix, --init-student or --ppo-from")
    parser.add_argument("--fresh-mix", action="store_true", help="Train a new mixed student directly from a frozen teacher")
    parser.add_argument("--fresh-k", choices=K_INPUTS,
                        help="Initialize one direct joint student from scratch. Takes only a frozen teacher.")
    parser.add_argument("--motion-k", action="store_true",
                        help="Fresh K with fast motion fusion, waypoint progress and performance-gated training")
    parser.add_argument("--v4-bias", choices=("off", "normal"),
                        help="V4 compact distillation, off preserves the V3 readout")
    parser.add_argument("--v5-foot-rank", action="store_true",
                        help="Four-foot balanced toy contact ranking on the compact V4 student")
    parser.add_argument("--trajectory-risk", action="store_true",
                        help="Fresh K-Motion Full with ten distinct trajectory queries per leg")
    parser.add_argument("--gpus", help="Synchronize one trajectory student, e.g. 0,1,2,3. Resume with the original GPU count. Envs are per GPU.")
    parser.add_argument("--parallel-footholds", action="store_true",
                        help="Train a fine sole bank and conditional path risks with matched MJWarp trials")
    parser.add_argument("--action-risk-multistep", action="store_true",
                        help="Fit a separate ten-tick, per-leg action response on PPO exploration")
    parser.add_argument("--action-risk", action="store_true",
                        help="Fit an independent action-response head on a fresh K-Motion run")
    parser.add_argument("--action-risk-pairs", type=Path,
                        help="Validate a matched simulation export against the resumed action-risk latest.pt")
    parser.add_argument("--risk-grad-mode", choices=TB_STATES["risk_grad_mode"],
                        help="K-Motion only: risk loss gradient into shared features (1, 0 or 0.1)")
    parser.add_argument("--stable-k", action="store_true",
                        help="Fresh K with guarded Adam, longer demonstrations and clean warning windows")
    parser.add_argument("--early-warning", action="store_true",
                        help="Add first hard-impact timing supervision to fresh K or upgrade a K resume once.")
    parser.add_argument("--wide-risk", action="store_true",
                        help="Transfer a synchronized H or matching E/F checkpoint into this E/F branch")
    parser.add_argument("--risk-field", action="store_true",
                        help="Enable local 2D continuous toy risk probability field (32x24)")
    parser.add_argument("--risk-field-mode", choices=("observe", "future"), default="future",
                        help="Risk field coupling: observe (Phase 1) or future (Phase 2 into FutureRisk)")
    parser.add_argument("--variant", choices=("A", "B", "C", "D", "E", "F"), help="New mixed student only. Default from this checkout")
    parser.add_argument("--teacher-iteration", type=int, help="Reject a frozen teacher from any other iteration")
    parser.add_argument("--teacher-sha256", help="Pin the same frozen snapshot across jobs")
    parser.add_argument("--toy-root", required=True, type=Path, help="Toy C-DR Lab checkout with assets/t1.xml")
    parser.add_argument("--preset", choices=("trot-precision", SYNC_PRESET),
                        help="Trot students with adaptive gates and staged DR, 4 to 80 toys. "
                             "The sync variant uses exposure timing, 50 Hz memory reads and elliptic contacts.")
    parser.add_argument("--teacher", action="append", type=Path, default=[],
                        help="Frozen Waypoint Cat or precision Trot. Repeat with --eval-teacher or --select-teacher.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="Resume a student latest.pt in its own directory")
    mode.add_argument("--init-student", type=Path, help="Reuse a distilled policy in a new run with a fresh course")
    mode.add_argument("--ppo-from", type=Path, help="Start autonomous PPO + imitation from a distilled student")
    parser.add_argument("--ppo-weight", type=float, default=None)
    parser.add_argument("--ppo-std", type=float, default=None, help="Exploration in normalized command units")
    parser.add_argument("--ppo-epochs", type=int, default=None)
    parser.add_argument("--delta-weight", type=float, help="Match adjacent teacher joint-command increments")
    parser.add_argument("--progressive-dr", action="store_true", help="Increase physics and V25 heavy shares by level")
    parser.add_argument("--progressive-timeout", action=argparse.BooleanOptionalAction,
                        help="22 s through 12 toys, 20 s through 32, then 18 s (default for new courses only)")
    parser.add_argument("--finish-lead-m", type=float, choices=(0., .15),
                        help="Lead of the last waypoint beyond the unchanged finish line (default 0.15 m)")
    parser.add_argument("--fan-fov-deg", type=int, choices=(60, 112), help="Full fan angle in degrees (default 112)")
    parser.add_argument("--toy-shapes", choices=TOY_SHAPES,
                        help="Geometry preset. Defaults to the checkpoint's preset, classic for old checkpoints")
    parser.add_argument("--adaptive-course", action="store_true",
                        help="Calibrate from four toys and bound teacher-relative gates by level")
    mode.add_argument("--eval-student", type=Path, help="Evaluate a student without the teacher")
    _spatial_options(parser)
    parser.add_argument("--mask-k-input", choices=("time", "space", "memory", "wheel", "latest", "neutral", "shuffle",
                                                    "sole", "limb", "v5-foot", "v4-off", "v4-first", "v4-shuffle"),
                        help="Full-DR K eval only. Mask a K input or intervene on the V2 landing memory")
    parser.add_argument("--ablate-foot-action", action="store_true",
                        help="Eval only. Suppress the foot-memory joint residual but keep spatial evidence")
    parser.add_argument("--ablate-risk", action="store_true",
                        help="Forecast evaluation only. Remove only the risk-conditioned joint correction")
    parser.add_argument("--ablate-plan", action="store_true",
                        help="Evaluate a plan student with only its swing correction removed")
    parser.add_argument("--eval-risk-map", choices=("legacy", "anchored", "anchored-no-rank"),
                        help="Evaluate the same swept-field student under a specified map propagation mode")
    parser.add_argument("--eval-mix-i-dr", action="store_true",
                        help="Apply the same Mix I sensors and dynamics to a pre-transfer student baseline")
    parser.add_argument("--eval-full-dr", action="store_true",
                        help="Stress-test --eval-student using full deploy physics and heavy V25 on every lane")
    mode.add_argument("--eval-teacher", action="store_true", help="Score teachers on equal first-episode budgets")
    mode.add_argument("--smoke", action="store_true", help="Two short updates in an isolated directory")
    mode.add_argument("--select-teacher", action="store_true",
                      help="Freeze and compare two or more teachers on matched 4/16/64/80-toy layouts")
    parser.add_argument("--teacher-selection", type=Path, help="Use the verified winner in selection.json")
    parser.add_argument("--teacher-toys", type=int,
                        help="Require this training toy count in the frozen teacher. Does not set scene difficulty.")
    parser.add_argument("--demo-fraction", type=float,
                        help="Fraction of lanes reserved for whole teacher episodes per map (new runs: 0.125)")
    parser.add_argument("--plateau-assist", action=argparse.BooleanOptionalAction, default=None,
                        help="Temporarily increase whole-episode demonstrations after repeated gentle-gate misses. "
                             "Off by default, inherited on resume. Only autonomous student episodes can promote.")
    parser.add_argument("--precision-distill", action=argparse.BooleanOptionalAction, default=None,
                        help="Match command-space feet and emphasize the six decisions before student contact. "
                             "Off by default, inherited on resume. Training only.")
    parser.add_argument("--swing-weight", type=float,
                        help="Relative swing/stance joint imitation weight, normalized per step (new runs: 2)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=TB_STATES["profile"], default="paper")
    parser.add_argument("--vision-dr", choices=("v25", "off"), default="v25")
    parser.add_argument("--vision-seed-mode", choices=VISION_SEED_MODES,
                        help="ToF seeds per layout (new runs) or legacy shifted lanes. Student eval defaults to the checkpoint.")
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--lab-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fast-distill", action="store_true",
                        help="Batch frozen plans, update live memories in place and replay larger student chunks")
    parser.add_argument("--teacher-graph", action=argparse.BooleanOptionalAction, default=None,
                        help="Capture deterministic teacher plans and supervision on CUDA (default with --fast-distill)")
    parser.add_argument("--fused-tof", action=argparse.BooleanOptionalAction, default=None,
                        help="Fuse V25 camera processing on CUDA (default with --fast-distill)")
    parser.add_argument("--profile-every", type=int, default=None,
                        help="Time first and every Nth iteration (fast CUDA default 53, 0 disables)")
    parser.add_argument("--dense-odometry", action="store_true",
                        help="Use the original per-reset GRU replay for timing comparisons")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--toys", type=int, help="Fixed toy count. Omit for a course from 4 or evaluation at 64.")
    parser.add_argument("--course-max-toys", type=int, choices=(80, 96),
                        help="Last student level. Defaults to 80 for an 80-toy teacher, otherwise 96.")
    parser.add_argument("--teacher-reference", type=Path, action="append", default=[],
                        help="Optional --eval-teacher evaluation.json to cap thresholds at 24+ toys. Repeat per level.")
    parser.add_argument("--calibrate-course", action="store_true",
                        help="On first reaching each 24+ level, evaluate this frozen teacher on separate deploy layouts")
    parser.add_argument("--layouts", type=int, default=3, help="Holdout layouts per evaluation")
    parser.add_argument("--robot-mesh-dir", type=Path,
                        help="T1-V2 link STLs for exposure-aligned self-occlusion in the sync student camera")
    parser.add_argument("--layout-iters", type=int, help="Training updates per map")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--resize-mixed-from", type=int,
                        help="Confirm the previous lane count when shrinking a mixed student on resume")
    parser.add_argument("--until", type=int, help="Total student iterations")
    parser.add_argument("--stop-after", type=int, help="Pause a new mixed run or a Mix I resume at an absolute iteration, keeping its schedule")
    parser.add_argument("--steps", type=int, help="Rollout length (32 normally, 128 for the Trot preset)")
    parser.add_argument("--batch-envs", type=int, help="Replay lanes per chunk (32 normally, 8 at Trot 128, 64 with --fast-distill)")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--terrain-weight", type=float, help="Training-only foot height loss (new runs: 0.02)")
    parser.add_argument("--foothold-weight", type=float,
                        help="Swing-plan offset supervision (0.01 in the precision preset, otherwise off)")
    parser.add_argument("--risk-weight", type=float, help="Training-only contact BCE (new runs: 0.05)")
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--teacher-only-iters", type=int)
    parser.add_argument("--anneal-iters", type=int)
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.gpus is not None:
        from .rl_parallel import devices
        if not (args.trajectory_risk or args.resume) or args.device != "cuda:0":
            parser.error("--gpus requires a CUDA trajectory run or its --resume checkpoint")
        try:
            args.gpus = devices(args.gpus)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        args.gpus = ()
    if args.v4_bias and (not args.trajectory_risk or args.profile != "compact"):
        parser.error("--v4-bias requires --trajectory-risk and --profile compact")
    if args.v5_foot_rank and args.v4_bias != "normal":
        parser.error("--v5-foot-rank requires --v4-bias normal")
    if args.trajectory_risk:
        if args.risk_grad_mode not in (None, "isolated"):
            parser.error("--trajectory-risk isolates both spatial and temporal prediction gradients")
        args.risk_grad_mode = "isolated"
        if args.action_risk_multistep:
            parser.error("--trajectory-risk already trains a conditional risk model")
        args.parallel_footholds = True
    if args.parallel_footholds:
        if not args.motion_k or args.action_risk or args.fresh_k != "full" or args.resume:
            parser.error("--parallel-footholds requires fresh K-Motion Full without --action-risk")
        # Also accept the old launch spelling, but use one path predictor.
        args.action_risk_multistep = False
    if args.action_risk_multistep:
        if args.fresh_k != "full":
            parser.error("--action-risk-multistep requires --fresh-k full")
        if args.action_risk or args.resume:
            parser.error("--action-risk-multistep is a fresh alternative to --action-risk")
        args.action_risk = True
    if args.action_risk and not args.motion_k:
        parser.error("--action-risk requires a fresh --motion-k. Resumes inherit the fitted head.")
    if args.action_risk_pairs is not None and not args.resume:
        parser.error("--action-risk-pairs requires the exact --resume checkpoint tested in simulation")
    if args.risk_grad_mode is not None and not args.motion_k:
        parser.error("--risk-grad-mode requires a fresh --motion-k run. Resumes use the saved mode.")
    if args.motion_k:
        args.stable_k = True
    if args.stable_k:
        if not args.fresh_k or args.ppo_epochs not in (None, 1):
            parser.error("--stable-k requires --fresh-k and one epoch. Resumes inherit their saved mode.")
        args.early_warning = True
        args.ppo_epochs = 1
    if args.early_warning and not (args.fresh_k or args.resume):
        parser.error("--early-warning requires --fresh-k or a K --resume")
    if args.fresh_k:
        if args.progressive_timeout:
            parser.error("--fresh-k uses the frozen teacher's 18 s waypoint countdown")
        args.progressive_timeout = False
        if (args.variant or args.fresh_mix or args.legacy_mix or args.mix_i or args.wide_risk
                or args.init_student or args.resume or args.ppo_from or args.risk_field_mode != "future"
                or args.steps not in (None, 128) or args.layout_iters not in (None, 25)
                or args.smoke or args.vision_dr != "v25"):
            parser.error("--fresh-k needs a new student, 128 steps, 25-iteration layouts and V25")
        args.variant = "K"
        args.fresh_mix = args.adaptive_mix = args.mix_i = args.risk_field = args.fast_distill = True
        if args.num_envs is None:
            args.num_envs = 1024
    if args.eval_student and (args.demo_fraction or args.teacher_only_iters or args.anneal_iters is not None
                              or args.teacher_iteration is not None or args.teacher_sha256 is not None):
        parser.error("--eval-student accepts no teacher schedule, demonstrations or teacher checkpoint pins")
    if args.legacy_mix and (not args.fresh_mix or args.adaptive_mix):
        parser.error("--legacy-mix only applies to a new baseline, without --adaptive-mix")
    if args.mix_i and not args.fresh_k and not (args.wide_risk and args.risk_field and args.risk_field_mode == "future"
                           and args.fast_distill and args.init_student):
        parser.error("Use distill.sh mix-i STUDENT with swept future risk and packed replay")
    if args.wide_risk and not (args.adaptive_mix and args.init_student):
        parser.error("--wide-risk requires --adaptive-mix and --init-student")
    if args.risk_field and not (args.adaptive_mix and (args.init_student or args.fresh_mix)):
        parser.error("--risk-field requires --adaptive-mix with --init-student or --fresh-mix")
    if args.fresh_mix and not args.legacy_mix:
        args.adaptive_mix = True
    args.default_until = args.until is None
    if args.resize_mixed_from is not None and (
            not args.resume or args.num_envs is None or not 0 < args.num_envs < args.resize_mixed_from):
        parser.error("Resize only a resumed mixed student with an explicit smaller --num-envs")
    if args.adaptive_mix:
        if (sum(bool(x) for x in (args.fresh_mix, args.init_student, args.ppo_from)) != 1
                or args.resume or args.teacher_reference or args.plateau_assist or args.demo_fraction
                or args.adaptive_course or args.calibrate_course or args.vision_dr != "v25"
                or args.preset not in (None, SYNC_PRESET) or args.vision_seed_mode == "legacy"
                or args.teacher_only_iters is not None or args.anneal_iters is not None):
            parser.error("Adaptive mix owns the Trot handoff, V25 and DR. Resume inherits it without --adaptive-mix")
        if (args.precision_distill is False or args.swing_weight == 0 or args.delta_weight == 0
                or args.foothold_weight == 0 or args.terrain_weight == 0 or args.risk_weight):
            parser.error("Adaptive mix needs foot, plan, delta and terrain losses. Use the four-leg forecast instead of --risk-weight")
        args.preset = SYNC_PRESET
        args.precision_distill = not args.ppo_from
        args.risk_weight = args.demo_fraction = 0.
        if args.num_envs is None and not args.smoke:
            args.num_envs = 2048
        if args.until is None:
            args.until = 5000 if args.ppo_from else 50000
    if args.fresh_mix:
        from .distill_variant import VARIANT
        if (args.resume or args.init_student or args.ppo_from or args.eval_student or args.eval_teacher
                or args.select_teacher or args.teacher_reference or args.plateau_assist or args.demo_fraction
                or args.calibrate_course or args.adaptive_course
                or args.vision_dr != "v25" or args.toys is not None):
            parser.error("Fresh Mix requires a new Trot student, V25 and no gates or demo lanes")
        args.variant = args.variant or VARIANT
        args.preset = args.preset or SYNC_PRESET
        if args.variant in ("E", "F"):
            if args.preset != SYNC_PRESET:
                parser.error("Mix E/F require synchronized Trot")
            if args.num_envs is None and not args.smoke:
                args.num_envs = 2048
        if not args.adaptive_mix and args.variant in ("C", "D", "F"):
            if (args.preset != SYNC_PRESET or args.precision_distill or args.swing_weight not in (None, 1.)
                    or args.delta_weight or any(getattr(args, key) for key in DEFAULT_AUX)
                    or args.teacher_only_iters is not None or args.anneal_iters is not None):
                parser.error("Student-only Mix uses synchronized Trot, uniform MSE and no hand-off or auxiliary heads")
            args.precision_distill, args.swing_weight, args.delta_weight = False, 1., 0.
            for key in DEFAULT_AUX:
                setattr(args, key, 0.)
        else:
            if args.precision_distill is False or args.foothold_weight == 0:
                parser.error("Mix A/B/E require precision loss and foot plans")
            args.precision_distill = True
        args.demo_fraction = 0.
        if args.until is None:
            args.until = 50000 if args.variant in ("E", "F") else 10000
    elif args.variant:
        parser.error("--variant applies only to fresh mixed distillation. Resume inherits the saved variant")
    args.default_foothold = args.foothold_weight is None
    if args.foot_read and not args.eval_student:
        parser.error("--foot-read is only for --eval-student")
    if args.ablate_candidate and not args.eval_student:
        parser.error("--ablate-candidate is only for --eval-student")
    if args.mask_k_input and (
        not args.eval_student or not args.eval_full_dr or not args.eval_mix_i_dr
        or args.foot_read or args.ablate_candidate or args.ablate_plan or args.eval_risk_map
        or args.ablate_foot_action or args.ablate_risk
    ):
        parser.error("--mask-k-input requires isolated full Mix I DR student evaluation")
    if args.ablate_foot_action and (
        not args.eval_student or not args.eval_full_dr or not args.eval_mix_i_dr
        or args.foot_read or args.ablate_candidate or args.ablate_plan or args.eval_risk_map
    ):
        parser.error("--ablate-foot-action needs full Mix I student evaluation and only combines with --ablate-risk")
    if args.ablate_risk and not args.eval_student:
        parser.error("--ablate-risk is only for --eval-student")
    if args.ablate_plan and not args.eval_student:
        parser.error("--ablate-plan is only for --eval-student")
    _schedule(parser, args)
    if args.fresh_mix or args.adaptive_mix:
        args.adaptive_course = False
    args.contact_cone = _student_cone(args.preset == SYNC_PRESET)
    if args.lr is None:
        from .k_motion import BASE_LR
        args.lr = BASE_LR if args.motion_k else (1e-5 if args.ppo_from or args.mix_i else 1e-4)
        args.default_lr = True
    else:
        args.default_lr = False
    if args.ppo_from and args.demo_fraction:
        parser.error("PPO forbids teacher demonstrations")
    if not (args.ppo_from or args.mix_i) and any(x is not None for x in (args.ppo_std, args.ppo_epochs, args.ppo_weight)):
        parser.error("Set PPO hyperparameters only at the start of --ppo-from or Mix I")
    if args.delta_weight is not None and (args.delta_weight < 0 or not math.isfinite(args.delta_weight)):
        parser.error("Invalid action delta weight")
    if args.select_teacher:
        if args.toys is not None or args.layouts < 2 or len(args.teacher) < 2:
            parser.error("--select-teacher requires multiple --teacher files, >=2 layouts and no --toys")
        args.eval_teacher = True
    args.eval = args.eval_teacher or args.eval_student is not None
    if not args.eval and args.front_square is False:
        parser.error("--no-front-square is a play/evaluation override only")
    if args.eval and args.start_mode is None:
        args.start_mode = "standard"
    if args.precision_distill and (args.eval or args.ppo_from):
        parser.error("--precision-distill is for supervised distillation only")
    if args.profile_every is None:
        args.profile_every = 53 if args.fast_distill and args.device.startswith("cuda") and not args.eval else 0
    if args.profile_every < 0:
        parser.error("--profile-every must be nonnegative")
    if args.eval and (args.fast_distill or args.teacher_graph or args.fused_tof or args.profile_every):
        parser.error("Distillation optimizations are for training only. Evaluation uses the reference path")
    fast_gpu = args.fast_distill and args.device.startswith("cuda")
    if args.teacher_graph is None:
        args.teacher_graph = fast_gpu
    if args.teacher_graph and not fast_gpu:
        parser.error("--teacher-graph requires --fast-distill on CUDA")
    if args.fused_tof is None:
        args.fused_tof = fast_gpu and args.vision_dr == "v25"
    if args.fused_tof and (args.vision_dr != "v25" or not args.device.startswith("cuda")):
        parser.error("--fused-tof requires V25 on CUDA")
    if args.robot_mesh_dir is not None and (args.eval_teacher or not (
            args.preset == SYNC_PRESET or args.eval_student or args.ppo_from or args.init_student or args.resume)):
        parser.error("--robot-mesh-dir requires a sync student")
    if args.eval_risk_map and (not args.eval_student or not args.eval_mix_i_dr or args.foot_read
                                or args.ablate_candidate or args.ablate_risk or args.ablate_plan):
        parser.error("--eval-risk-map needs --eval-student --eval-mix-i-dr --eval-full-dr without other ablations")
    if args.eval_mix_i_dr and not (args.eval_student and args.eval_full_dr):
        parser.error("--eval-mix-i-dr requires --eval-student and --eval-full-dr")
    if args.eval_full_dr:
        if (not (args.eval_student or args.eval_teacher) or args.select_teacher
                or args.vision_dr != "v25"):
            parser.error("--eval-full-dr needs a teacher or student evaluation with V25")
        args.contact_cone = "elliptic"
        args.full_share = 1.
    if args.eval_teacher and args.vision_seed_mode is not None:
        parser.error("--vision-seed-mode only applies to students")
    args.expected_sha = None
    if args.teacher_selection:
        if args.teacher or args.eval:
            parser.error("--teacher-selection supplies the teacher for training. Do not mix with --teacher or eval")
        choice = json.loads(args.teacher_selection.read_text())
        winner = choice.get("winner")
        if (choice.get("task") != TASK or not winner or not winner.get("eligible")
                or not winner.get("sha256") or not winner.get("checkpoint")):
            parser.error("No qualified frozen teacher in selection report")
        args.teacher = [Path(winner["checkpoint"])]
        args.expected_sha = winner["sha256"]
        chosen = choice.get("toy_shapes", "classic")
        if chosen not in TOY_SHAPES or args.toy_shapes not in (None, chosen):
            parser.error("Use the same toy shapes as the teacher selection")
        args.toy_shapes = chosen
    if args.demo_fraction is not None and not 0 <= args.demo_fraction < 1:
        parser.error("--demo-fraction must be in [0,1)")
    if args.swing_weight is not None and (not math.isfinite(args.swing_weight) or args.swing_weight <= 0):
        parser.error("--swing-weight must be finite and positive")
    for key, default in DEFAULT_AUX.items():
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error("Auxiliary weights must be finite and non-negative")
        if args.eval:
            setattr(args, key, 0.)
        elif value is None and not args.resume:
            setattr(args, key, default)
    args.curriculum = args.toys is None and not args.eval
    if args.plateau_assist and (not args.curriculum or args.ppo_from):
        parser.error("--plateau-assist requires distillation with a student curriculum")
    if not args.resume:
        if args.progressive_timeout is None:
            args.progressive_timeout = args.curriculum
        if args.finish_lead_m is None and not args.preset:
            args.finish_lead_m = .15
        if args.fan_fov_deg is None and not args.preset:
            args.fan_fov_deg = 112
    if args.select_teacher and args.progressive_timeout:
        parser.error("--select-teacher requires the standard 18 s timeout")
    if args.adaptive_course:
        args.calibrate_course = True
    if args.progressive_dr and (not args.curriculum or args.vision_dr != "v25"):
        parser.error("--progressive-dr requires a student course with V25 vision")
    if args.course_max_toys is not None and not args.curriculum:
        parser.error("--course-max-toys requires progressive training without --toys")
    if args.calibrate_course and (not args.curriculum or args.layouts < 2):
        parser.error("--calibrate-course requires progressive training and >=2 layouts")
    if args.teacher_toys is not None and (args.eval_student or not 1 <= args.teacher_toys <= 128):
        parser.error("--teacher-toys requires a teacher and a count between 1 and 128")
    parent = args.resume or args.ppo_from or args.init_student
    if parent and not args.teacher:
        frozen = parent.parent / "frozen_teacher.pt"
        if frozen.is_file():
            args.teacher = [frozen]
    if args.teacher_reference and not args.curriculum:
        parser.error("--teacher-reference requires curriculum training without --toys")
    if args.toys is None:
        args.toys = 4 if args.curriculum else 64
    if args.eval_student:
        if args.teacher:
            parser.error("--eval-student takes no --teacher")
    elif not args.teacher or (not args.eval_teacher and len(args.teacher) != 1):
        parser.error("provide exactly one --teacher for distillation or one or more for --eval-teacher")
    if args.seed is None:
        args.seed = 890001 if args.eval else 31517
    if args.num_envs is None:
        args.num_envs = 4 if args.smoke else 256
    if args.smoke:
        args.until, args.layout_iters, args.steps, args.batch_envs = 2, 1, 12, 4
        args.teacher_only_iters, args.anneal_iters, args.tensorboard = 1, 1, False
        args.out = Path(tempfile.mkdtemp(prefix="t1-toys-distill-"))
    if args.device == "cpu":
        args.lab_graph = False
    if args.stop_after is not None:
        if not (args.fresh_mix or args.adaptive_mix or args.resume) or args.stop_after < 1:
            parser.error("--stop-after needs a mixed run and a positive iteration")
        if not (args.resume and args.default_until) and args.stop_after > args.until:
            parser.error("--stop-after exceeds the run horizon")
    if (not 1 <= args.toys <= 128 or args.seed < 0 or args.teacher_only_iters < 0 or
            min(args.num_envs, args.steps, args.batch_envs, args.until, args.save_every,
                args.anneal_iters, args.layout_iters, args.layouts) < 1 or not math.isfinite(args.lr)
            or args.lr <= 0 or (args.steps < 2 and args.lab_graph)):
        parser.error("Invalid size, schedule, seed, learning rate or toy count")
    if args.gpus:
        last_layout = (args.until - 1) // args.layout_iters
        if last_layout >= _SEED_STRIDE or args.seed + (len(args.gpus) - 1) * _SEED_STRIDE + last_layout >= 2**31:
            parser.error("Overlapping or out-of-range GPU layout seeds")
    if not args.eval and not args.curriculum:
        print("Fixed difficulty (--toys). Omit --toys on a new run for the student curriculum.", flush=True)
    if args.resume:
        args.resume = args.resume.resolve(strict=True)
        if args.resume.name != "latest.pt" or (args.out and args.out.resolve() != args.resume.parent):
            parser.error("Resume from the original training directory's latest.pt")
        args.out = args.resume.parent
    if args.out is None and args.preset == SYNC_PRESET:
        args.out = Path("runs/t1_lab31_toys_distill_sync")
    if args.out is None:
        args.out = Path("runs") / ("t1_lab31_toys_eval_" + time.strftime("%Y%m%d_%H%M%S") if args.eval
                                   else "t1_lab31_toys_distill")
    return args


def resolve_toy(root):
    root = root.expanduser().resolve(strict=True)
    for path in ("t1/learner.py", "qyro_t1/lab_env.py", "assets/t1.xml"):
        if not (root / path).is_file():
            raise FileNotFoundError(f"Missing {root / path}. Use Toy experiment/isaaclab-3.1-cat-c-dr")
    sys.path.insert(0, str(root))
    for name in ("t1", "qyro_t1"):
        module = importlib.import_module(name)
        if Path(module.__file__).resolve().parent != root / name:
            raise ImportError(f"Different checkout already owns {name}")
    return root


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _vision_geometry(args, parent=None):
    """Bind simulated mesh assets to a run, without storing machine-local paths."""
    path = getattr(args, "robot_mesh_dir", None)
    if not args.sync_read and path is not None:
        raise ValueError("Only sync students support T1 link meshes")
    geometry = dict(renderer="warp_toy_mesh" if args.sync_read else "warp_toy_bvh")
    if path is not None:
        filenames = [f"{leg}_{link}_Link.STL" for leg in ("FL", "FR", "RL", "RR")
                     for link in ("HIP_ROLL", "HIP_PITCH", "KNEE", "FOOT")]
        signature = hashlib.sha256()
        for name in filenames:
            signature.update(name.encode() + b"\0" + digest(path / name).encode())
        geometry.update(robot_mesh_sha256=signature.hexdigest())
    if parent is not None and geometry != parent.get("vision_geometry", {"renderer": "warp_toy_bvh"}):
        raise ValueError("Camera geometry changed. Supply the original --robot-mesh-dir for this student")
    args.vision_geometry = geometry
    return geometry


def _check_teacher(args, teacher):
    if getattr(args, "v4_bias", None):
        from .distill_teacher import require_v2_5000
        require_v2_5000(teacher)
    if getattr(args, "fresh_k", None) and teacher.episode_seconds != 18:
        raise ValueError("K requires the original Toy teacher's 18 s waypoint countdown")
    if getattr(args, "teacher_iteration", None) is not None and teacher.iteration != args.teacher_iteration:
        raise ValueError(f"Expected teacher iteration {args.teacher_iteration}, got {teacher.iteration}")
    if getattr(args, "teacher_sha256", None) is not None and teacher.sha256 != args.teacher_sha256:
        raise ValueError("Frozen teacher SHA256 does not match the paired run")
    if args.expected_sha is not None and teacher.sha256 != args.expected_sha:
        raise ValueError("Selected teacher file changed after evaluation")
    if args.teacher_toys is not None and args.teacher_toys != teacher.toys:
        raise ValueError(f"Expected {args.teacher_toys}-toy teacher, checkpoint reports {teacher.toys}")
    if args.preset:
        if teacher.settings["gait"] != "trot-precision":
            raise ValueError("The precision Trot preset requires a trot-precision teacher")
        for key in ("fan_fov_deg", "finish_lead_m", "toy_shapes"):
            field = getattr(teacher, key)
            if getattr(args, key) not in (None, field):
                raise ValueError(f"{key} must match the frozen Trot teacher")
            setattr(args, key, field)


def _training_teacher(args):
    """Pin one opened snapshot even if a live trainer replaces latest.pt."""
    from .distill_teacher import load_teacher

    source = args.teacher[0]
    if args.resume:
        teacher = load_teacher(source, risk=args.risk_weight > 0)
        _check_teacher(args, teacher)
        return teacher
    # Exclusive create also works on shared filesystems without hard links.
    snapshot = args.out / "frozen_teacher.pt"
    with source.open("rb") as src:
        dst = snapshot.open("xb")
        try:
            with dst:
                shutil.copyfileobj(src, dst)
            teacher = load_teacher(snapshot, risk=args.risk_weight > 0)
            _check_teacher(args, teacher)
            return teacher
        except BaseException:
            snapshot.unlink(missing_ok=True)
            raise


def _course(args, teacher_toys, checkpoint):
    from .distill_course import Course, LEGACY_LEVELS

    saved = checkpoint.get("config", {})
    if args.resume:
        if "curriculum" not in saved:
            if args.course_max_toys is not None:
                raise ValueError("A fixed checkpoint cannot resume as a curriculum")
            if args.curriculum:
                args.toys = saved["toys"]
            return None
        if not args.curriculum:
            raise ValueError("Resume a curriculum without --toys")
        course = Course(**checkpoint["course"])
        if course.front_square != args.front_square:
            raise ValueError("Saved course and student Toy layouts disagree")
        if course.contact_cone != args.contact_cone:
            raise ValueError("Saved course and student contact cones disagree")
        if saved["curriculum"] == "student_v1":
            if course.levels != LEGACY_LEVELS:
                raise ValueError("Legacy student course has inconsistent levels")
        elif saved["curriculum"] != "student_v2" or course.levels != Course.start(saved["course_max_toys"]).levels:
            raise ValueError("Saved course levels do not match its training configuration")
        if args.course_max_toys is not None and args.course_max_toys != course.levels[-1]:
            raise ValueError("Cannot change the course ceiling on resume")
        return course
    if args.curriculum:
        return Course.start(args.course_max_toys or (80 if teacher_toys == 80 else 96),
                            adaptive=args.adaptive_course, progressive_dr=args.progressive_dr,
                            progressive_timeout=args.progressive_timeout, finish_lead_m=args.finish_lead_m,
                            fan_fov_deg=args.fan_fov_deg, toy_shapes=args.toy_shapes or "classic",
                            contact_cone=args.contact_cone, front_square=args.front_square)
    return None


def _calibrate(args, course, teacher, layouts):
    """Run once between scenes. Never replace a manual reference or use student samples."""
    if (not layouts or course.toys < course.first_reference or course.toys in course.references
            or course.toys in course.rejected_references):
        return
    if course.episodes or course.streak:
        raise ValueError("Cannot calibrate a partially collected level")
    pinned = args.out / "frozen_teacher.pt"
    if digest(pinned) != teacher.sha256:
        raise ValueError("Frozen teacher changed before course calibration")
    trial = argparse.Namespace(**vars(args))
    trial.teacher, trial.expected_sha = [pinned], teacher.sha256
    trial.eval, trial.eval_teacher = True, True
    trial.progressive_dr = course.progressive_dr
    trial.progressive_timeout = course.progressive_timeout
    trial.finish_lead_m = course.finish_lead_m
    trial.fan_fov_deg = course.fan_fov_deg
    trial.toy_shapes = course.toy_shapes
    trial.contact_cone = course.contact_cone
    trial.toys, trial.layouts, trial.seed = course.toys, layouts, args.seed + 1_000_000
    trial.num_envs = min(256, args.num_envs)
    trial.out = args.out / "calibration" / f"toys-{trial.toys}"
    trial.out.mkdir(parents=True, exist_ok=True)
    path = trial.out / "evaluation.json"
    # A restart between evaluation and the next student save reuses the report.
    if not path.exists():
        print(f"Calibrating {trial.toys} toys with {trial.layouts} deploy layouts", flush=True)
        evaluate(trial)
    data = json.loads(path.read_text())
    entry = data["results"][0]
    rows = entry["layouts"]
    if (len(data["results"]) != 1 or data["toys"] != trial.toys or data["num_envs"] != trial.num_envs
            or data["task"] != TASK or data["mode"] != "teacher" or data["dr"] != "deploy"
            or entry["sha256"] != teacher.sha256
            or [r["seed"] for r in rows] != list(range(trial.seed, trial.seed + trial.layouts))
            or any(r["episodes"] != trial.num_envs for r in rows)
            or any(entry["summary"][k] != sum(r[k] for r in rows)
                   for k in ("episodes", "goals", "gentle_goals", "faults"))):
        raise ValueError("Mismatched teacher calibration layout or sample budget")
    course.check_protocol(data)
    if entry["summary"]["faults"] or entry["summary"]["gentle_goals"] == 0:
        reason = "faults" if entry["summary"]["faults"] else "zero_gentle_goals"
        course.rejected_references[trial.toys] = reason
        print(json.dumps(dict(rejected_reference=str(path), reason=reason, thresholds=course.thresholds())), flush=True)
        return
    course.add_reference(path, teacher.sha256)
    print(json.dumps(dict(teacher_reference=str(path), thresholds=course.thresholds())), flush=True)


def save(path, payload):
    import torch
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def read_student(path):
    import torch
    from t1.gait import gait_settings
    from .distill_course import gait_name
    from .distill_policy import FORMAT, JointStudent

    with path.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        ck = torch.load(source, map_location="cpu", weights_only=True)
    ck["sha256"] = fingerprint
    config = ck.get("config", {})
    speed = config.get("teacher_speed", .2)
    if type(config.get("front_square", False)) is not bool:
        raise ValueError("Invalid front square setting")
    if config.get("toy_shapes", "classic") not in TOY_SHAPES:
        raise ValueError("Unknown student toy shapes")
    if type(config.get("adaptive_speed", False)) is not bool:
        raise ValueError("Invalid student adaptive speed metadata")
    gait = gait_name(speed, config.get("gait"))
    if (ck.get("format") != FORMAT or config.get("gait", gait) != gait
            or ck["frequency"] != gait_settings(gait, teacher_speed=speed)["frequency"]):
        raise ValueError("Expected matching gait and clock in the joint student checkpoint")
    sync_read = config.get("sync_read", False)
    if config.get("preset") and sync_read != (config["preset"] == SYNC_PRESET):
        raise ValueError("Student preset and sync_read metadata disagree")
    if config.get("contact_cone", "pyramidal") != _student_cone(sync_read):
        raise ValueError("Student contact cone and sync_read metadata disagree")
    model = JointStudent.from_payload(ck)
    del ck["student"]
    return model, ck


def probability(args, iteration):
    return max(0., 1. - max(iteration - args.teacher_only_iters, 0) / args.anneal_iters)


def _vision_seed_mode(args, saved):
    # Unmarked checkpoints predate the per-layout streams. Allow an explicit
    # override for matched evaluation, never partway through a training run.
    original = saved.get("vision_seed_mode", "legacy")
    if original not in VISION_SEED_MODES:
        raise ValueError("Unknown saved ToF seed mode")
    if args.resume and args.vision_seed_mode not in (None, original):
        raise ValueError("Cannot change the ToF seed mode on resume")
    return args.vision_seed_mode or (original if args.resume or args.eval_student else "layout")


def _model_limits(model, legs):
    import torch
    if not torch.equal(model.lo, legs.lo) or not torch.equal(model.hi, legs.hi):
        raise ValueError("Joint limits differ from the student's saved actuator contract")


def _close(env):
    from qyro_t1.lab_env import _release_cuda_pools
    env.close()
    gc.collect()
    if env.device.startswith("cuda"):
        _release_cuda_pools(env.device)


def _verify_graph(env, enabled, *, smoke_steps=None, ticks_before=0):
    if not enabled:
        return
    sim = env.sim
    if sim.replays != max(0, sim.ticks - sim.graph_warmup_ticks):
        raise RuntimeError("Unexpected Toy physics CUDA graph replay count")
    # A resident solver keeps its tick count when the camera changes.
    # A zero-length or uncaptured run must not produce a misleading PASS.
    if smoke_steps is not None and (sim.ticks - ticks_before != smoke_steps * env.cfg.decimation or not sim.replays):
        raise RuntimeError(f"Toy smoke did not exercise the full physics graph: {sim.ticks} ticks, {sim.replays} replays")


def _evaluate_full_dr(stream, env, count):
    """Validate each first traversal's live DR tensors before reporting a stress test."""
    strength = env.legs.dynamics.intensity
    if strength.shape != (count,) or not strength.eq(1.).all():
        raise RuntimeError("Expected full deploy physics in every lane before the first tick")

    if stream.model is None:
        return stream.evaluate()

    def check_camera(camera):
        # ActiveToF samples its episode parameters only at the first exposure.
        visual = camera.visual
        strength = visual.params.get("strength") if visual is not None else None
        if (strength is None or strength.shape != (count,) or not visual.enhanced or
                not (strength.eq(1.) & visual.steps.gt(0)).all()):
            raise RuntimeError("Expected full-strength enhanced V25 on every lane at first exposure")

    return stream.evaluate(check_camera=check_camera)


def _apply_spatial_options(model, args):
    """Use identical memory and candidate ablations in evaluation and play."""
    memory = model.foot_memory
    args.collect_sole = getattr(getattr(model, "risk_field", None), "sole", False)
    args.wheel_assembly = getattr(getattr(model, "spatial_actor", None), "wheel_risk", False)
    if getattr(args, "mask_k_input", None):
        if getattr(model, "spatial_actor", None) is None:
            raise ValueError("--mask-k-input requires a K spatial actor")
        inputs = model.spatial_actor.inputs
        spec = K_MODES[inputs]
        if args.mask_k_input in ("latest", "neutral", "shuffle", "sole", "limb") and not getattr(
                getattr(model, "risk_field", None), "path_footholds", False):
            raise ValueError("This ablation requires a V2 parallel-footholds student")
        if ((args.mask_k_input == "memory" and not (spec.has_risk_memory or model.spatial_actor.landing_bank)) or
                (args.mask_k_input == "wheel" and not spec.wheel_risk) or
                (args.mask_k_input == "space" and not spec.spatial) or
                (args.mask_k_input == "time" and spec.temporal == "off")):
            raise ValueError(f"K-{inputs} has no {args.mask_k_input} input to mask")
        if args.mask_k_input == "v5-foot" and not getattr(model.risk_field, "v5_foot_rank", False):
            raise ValueError("v5-foot is specific to a V5 student")
        if args.mask_k_input.startswith("v4-"):
            reader = getattr(model.spatial_actor, "landing_reader", None)
            if getattr(reader, "bias_mode", None) != "normal":
                raise ValueError("V4 ablations require a guided V4 student")
            reader.bias_mode = args.mask_k_input[3:]
        else:
            model.spatial_actor.mask_input = args.mask_k_input
    if getattr(args, "ablate_foot_action", False):
        head = getattr(model, "candidates", None)
        if (memory is None or memory.read_mode != "all" or not memory.local_read or head is None
                or head.ablate or not head.state_size or not head.conditioned or model.plan_action is not None
                or model.future_risk is None or not model.future_risk.enabled):
            raise ValueError("--ablate-foot-action requires a conditioned point lock and active risk and memory")
        memory.action_enabled = False
    if args.foot_read:
        if getattr(getattr(model, "spatial_actor", None), "inputs", None) == "pure":
            raise ValueError("K-Pure has no foot-memory action input")
        if memory is None:
            raise ValueError("--foot-read requires a student with ToF memory")
        if args.foot_read == "grid":
            if not getattr(memory, "local_read", False):
                raise ValueError("--foot-read grid requires an adaptive v2 checkpoint")
            memory.local_read = False
        memory.read_mode = args.foot_read
    if args.ablate_candidate:
        if getattr(model, "candidates", None) is None:
            raise ValueError("--ablate-candidate requires an adaptive v2 checkpoint")
        model.candidates.ablate = True


def _eval_risk_map(model, mode):
    """Override inference only after loading the complete, unmodified checkpoint."""
    from .distill_protocol import SINGLE_LOCK

    field = getattr(model, "risk_field", None)
    candidates = getattr(model, "candidates", None)
    single = getattr(model, "action_profile", None) == SINGLE_LOCK
    if (getattr(field, "map_mode", None) not in ("legacy", "anchored")
            or field.sweep is None or field.control_mode != "future"
            or candidates is None or not candidates.state_size or not candidates.use_risk
            or candidates.ablate or not model.sync_read or (not single and not model.future_risk.enabled)):
        raise ValueError("Risk-map evaluation needs an active swept-field checkpoint with locked candidates")
    field.map_mode = "legacy" if mode == "legacy" else "anchored"
    if mode == "anchored-no-rank":
        # Keep learned candidate risk, support vetoes, plan lock and forecast inputs.
        field.sweep = None


def _landing_summary(rows):
    """Use measured support edges as the denominator across all layouts."""
    if not any("landing_observed_count" in row for row in rows):
        return {}
    count = sum(row["landing_observed_count"] for row in rows)
    result = dict(landing_observed_count=count)
    if count:
        total = math.fsum(row["landing_observed_count"] * row["landing_observed_error_cm"]
                          for row in rows if row["landing_observed_count"])
        result["landing_observed_error_cm"] = total / count
    # Never fabricate coverage for legacy rollouts lacking expected swings.
    if rows and all("landing_expected_count" in row and "landing_unsafe_count" in row for row in rows):
        expected = sum(row["landing_expected_count"] for row in rows)
        result.update(landing_expected_count=expected,
                      landing_unsafe_count=sum(row["landing_unsafe_count"] for row in rows),
                      landing_coverage=count / expected if expected else None)
    return result


def evaluate(args):
    # PPO qualification and teacher calibration also call this directly.
    # Never let a teacher path take precedence over the requested student.
    if args.eval_teacher:
        if args.eval_student is not None or not args.teacher:
            raise ValueError("Teacher evaluation requires only teacher checkpoints")
        from .distill_teacher import load_teacher
        paths = args.teacher
    else:
        if args.eval_student is None or args.teacher or args.demo_fraction:
            raise ValueError("Student evaluation requires only a student checkpoint and no demonstrations")
        paths = [args.eval_student]

    import torch
    from .distill_env import scene
    from .distill_rollout import Stream, report
    from .distill_course import domain_mix, episode_seconds, gait_name

    def add_first_traversals(metrics, rows):
        if all("first_seconds" in row for row in rows):
            seconds = sum(row["first_seconds"] for row in rows)
            distance = sum(row["first_dx_m"] for row in rows)
            metrics.update(first_dx_m=distance, first_seconds=seconds,
                           first_forward_mps=distance / seconds if seconds else None)
        from .foot_rank import FEET
        names = ["rear_hard", "wheel_hard", "wheel_assembly_hard"]
        names += [f"foot_{f}_{event}" for f in FEET for event in ("hit", "hard")]
        for name in names:
            key = f"{name}_episodes"
            if all(key in row for row in rows):
                metrics[key] = sum(row[key] for row in rows)
                episodes = metrics["episodes"]
                metrics[f"{name}_rate"] = metrics[key] / episodes if episodes else None

    results = []
    vision_seed_mode = None
    requested_shapes = args.toy_shapes
    args = argparse.Namespace(**vars(args))
    args.start_mode = getattr(args, "start_mode", None) or "standard"
    full, heavy = domain_mix(args.toys, getattr(args, "progressive_dr", False))
    if args.eval_full_dr:
        full = heavy = 1.
    for path in paths:
        model, teacher = None, None
        if args.eval_teacher:
            args.front_square = bool(getattr(args, "front_square", False))
            teacher = load_teacher(path)
            _check_teacher(args, teacher)
            iteration, sha = teacher.iteration, teacher.sha256
            trained_shapes = teacher.toy_shapes
        else:
            model, ck = read_student(path)
            if getattr(args, "front_square", None) is None:
                args.front_square = ck["config"].get("front_square", False)
            _apply_spatial_options(model, args)
            if getattr(args, "eval_risk_map", None):
                _eval_risk_map(model, args.eval_risk_map)
                if ck["config"].get("robot_sha256") != digest(args.toy_root / "assets/t1.xml"):
                    raise ValueError("Risk-map evaluation needs the original robot XML")
            if args.ablate_risk:
                if model.future_risk is None or not model.future_risk.enabled:
                    raise ValueError("--ablate-risk requires an active risk correction")
                model.future_risk.enabled = False
            if args.ablate_plan:
                if model.plan_action is None:
                    raise ValueError("--ablate-plan requires a plan-conditioned checkpoint")
                model.plan_action = None
            args.sync_read = ck["config"].get("sync_read", False)
            from .distill_protocol import packet_history
            args.packet_dr = packet_history(ck["config"])
            args.mix_i = bool(ck["config"].get("mix_i")) or getattr(args, "eval_mix_i_dr", False)
            _vision_geometry(args, ck["config"])
            args.contact_cone = _student_cone(args.sync_read)
            args.teacher_speed = ck["config"].get("teacher_speed", .2)
            args.student_gait = gait_name(args.teacher_speed, ck["config"].get("gait"))
            args.adaptive_speed = ck["config"].get("adaptive_speed", False)
            trained_shapes = ck["config"].get("toy_shapes", "classic")
            vision_seed_mode = _vision_seed_mode(args, ck["config"])
            iteration, sha = ck["iteration"], ck["sha256"]
            model.to(args.device).eval()
        if results and requested_shapes is None and args.toy_shapes != trained_shapes:
            raise ValueError("Mixed checkpoint toy shapes. Set --toy-shapes for one shared evaluation layout")
        args.toy_shapes = requested_shapes or trained_shapes
        rows, total = [], None
        for i in range(args.layouts):
            seed = args.seed + i
            torch.manual_seed(seed)
            env = scene(args, seed, args.toys, teacher)
            try:
                env.begin_rollout(i + 1)
                if model is not None:
                    _model_limits(model, env.legs)
                stream = Stream(env, teacher, model, seed, args.vision_dr, vision_seed_mode=vision_seed_mode,
                                heavy_probability=heavy if model is not None else None)
                if not args.eval_teacher:
                    stream.require_student_only()
                totals = (_evaluate_full_dr(stream, env, args.num_envs) if args.eval_full_dr
                          else stream.evaluate()).cpu()
                _verify_graph(env, args.lab_graph)
                total = totals if total is None else total + totals
                row = dict(seed=seed, start_mode=args.start_mode, front_square=args.front_square,
                           **report(totals), **env.fault_stats())
                if not args.eval_teacher:
                    row["control_audit"] = stream.control_audit()
                add_first_traversals(row, [{**getattr(stream, "first_speed", {}),
                                            **getattr(stream, "hard_contacts", {})}])
                if getattr(stream, "landing", None) is not None:
                    row.update(stream.landing)
                if getattr(stream, "forecast", None) is not None:
                    row["forecast_120ms"] = stream.forecast
                    row.update(getattr(stream, "window_reports", {}))
                if getattr(stream, "field_report", None) is not None:
                    row["risk_field_report"] = stream.field_report
                rows.append(row)
                print(json.dumps(dict(iteration=iteration, **row)), flush=True)
            finally:
                stream = None
                _close(env)
        aggregate = dict(report(total), **_landing_summary(rows))
        add_first_traversals(aggregate, rows)
        results.append(dict(checkpoint=str(path), sha256=sha, iteration=iteration,
                            trained_toy_shapes=trained_shapes,
                            gait=teacher.settings["gait"] if teacher else args.student_gait,
                            adaptive_speed=teacher.adaptive_speed if teacher else args.adaptive_speed,
                            teacher_speed=teacher.settings["speed"] if teacher else args.teacher_speed,
                            frequency=teacher.frequency if teacher else ck["frequency"],
                            teacher_toys=teacher.toys if teacher else ck["config"].get("teacher_toys"),
                            summary=aggregate, layouts=rows))
        if getattr(model, "spatial_actor", None) is not None:
            results[-1]["k_inputs"] = model.spatial_actor.inputs
            if "v4_bias" in ck["config"]:
                reader = model.spatial_actor.landing_reader
                if "v5_foot_rank" in ck["config"]:
                    results[-1]["v5_foot_rank"] = ck["config"]["v5_foot_rank"]
                results[-1].update(v4_bias=ck["config"]["v4_bias"], v4_read_mode=reader.bias_mode,
                                   v4_beta=reader.v4_beta.item())
            if hasattr(model.spatial_actor, "motion"):
                results[-1]["motion_k"] = ck["config"]["motion_k"]
                results[-1]["risk_grad_mode"] = model.spatial_actor.motion.risk_grad_mode
    # Never promote a run with invalid physics ahead of a fault-free run.
    def rank(entry):
        s = entry["summary"]
        return (s["faults"], -s["clean_goals"], -s["gentle_goals"], -s["goals"],
                s["events_per_episode"], s["mean_peak_n"])
    results.sort(key=rank)
    summary = dict(task=TASK, front_square=args.front_square, mode="teacher" if args.eval_teacher else "student",
                   toys=args.toys, toy_shapes=args.toy_shapes, num_envs=args.num_envs, dr="deploy", vision_dr=args.vision_dr,
                   episode_seconds=episode_seconds(args.toys, args.progressive_timeout), start_mode=args.start_mode,
                   finish_lead_m=args.finish_lead_m, fan_fov_deg=args.fan_fov_deg,
                   physics_full_probability=full, contact_cone=args.contact_cone, eval_full_dr=args.eval_full_dr,
                   mix_i_dr=bool(getattr(args, "mix_i", False)), results=results)
    if not args.eval_teacher:
        overrides = {name: getattr(args, name) for name in (
            "ablate_candidate", "ablate_plan", "ablate_risk", "ablate_foot_action", "foot_read", "eval_risk_map", "mask_k_input"
        ) if getattr(args, name, None)}
        summary.update(student_only=True, policy_overrides=overrides,
                       policy_mode="override" if overrides else "checkpoint",
                       landing_reference="metrics_only" if "landing_observed_count" in aggregate else None)
        if getattr(model, "risk_field", None) is not None:
            summary.update(map_mode=model.risk_field.map_mode, field_rank=model.risk_field.sweep is not None)
        if getattr(args, "eval_risk_map", None):
            summary["eval_risk_map"] = args.eval_risk_map
        summary["action_profile"] = ck["config"].get("action_profile")
        summary["plan_action"] = model.plan_action is not None
        summary["ablate_plan"] = args.ablate_plan
        summary["ablate_risk"] = args.ablate_risk
        summary["ablate_candidate"] = args.ablate_candidate
        summary["adaptive_distill"] = ck["config"].get("adaptive_distill")
        summary["mixed_variant"] = ck["config"].get("mixed_variant")
        if "k_inputs" in results[0]:
            summary["k_inputs"] = results[0]["k_inputs"]
            if "motion_k" in results[0]:
                summary["motion_k"] = results[0]["motion_k"]
                summary["risk_grad_mode"] = results[0]["risk_grad_mode"]
        if model.foot_memory is not None:
            summary["foot_read"] = model.foot_memory.read_mode
        summary["vision_heavy_probability"] = heavy if args.vision_dr == "v25" else 0.
        summary["vision_seed_mode"] = vision_seed_mode
        summary["sync_read"] = args.sync_read
        summary["vision_geometry"] = args.vision_geometry
        if args.sync_read:
            from .distill_navigation import describe
            summary["student_navigation_dr"] = describe(args.packet_dr)
        summary["preset"] = ck["config"].get("preset")
    tmp = args.out / "evaluation.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False))
    tmp.replace(args.out / "evaluation.json")
    for item in results:
        print(item["checkpoint"], json.dumps(item["summary"]), flush=True)
    return summary


def select(args):
    """Snapshot each input once, including a latest.pt updated by atomic rename."""
    from .distill_select import select_teacher

    copies = []
    seen = set()
    for index, source in enumerate(args.teacher):
        path = args.out.resolve() / f"candidate_{index}.pt"
        with source.open("rb") as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        sha = digest(path)
        if sha in seen:
            raise ValueError("Repeated teacher checkpoint. Supply distinct snapshots")
        seen.add(sha)
        copies.append(path)
    reports = []
    for toys in (4, 16, 64, 80):
        level = argparse.Namespace(**vars(args))
        level.toys, level.teacher = toys, copies
        level.out = args.out / f"toys-{toys}"
        level.out.mkdir()
        reports.append(evaluate(level))
    result = dict(task=TASK, toy_shapes=reports[0].get("toy_shapes", "classic"), **select_teacher(reports))
    (args.out / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, allow_nan=False), flush=True)
    if not result["winner"]:
        raise RuntimeError(result["reason"])


def _imitation_config(args, saved):
    # A legacy resume must reproduce its objective and controller schedule.
    for name, baseline, new in (("demo_fraction", 0., .125), ("swing_weight", 1., 2.)):
        if getattr(args, name) is None:
            setattr(args, name, saved.get(name, baseline) if args.resume else new)
    if args.smoke:
        # The assisted smoke case needs one demonstration lane alongside the students.
        args.demo_fraction = 1 / args.num_envs if args.plateau_assist else 0.
    return {k: getattr(args, k) for k, old in (("demo_fraction", 0.), ("swing_weight", 1.))
            if getattr(args, k) != old}


@contextmanager
def _training_lock(out):
    """Own this run through scene initialization, saves and teardown."""
    import errno
    import fcntl

    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    fallback = None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another student process already owns {out}") from error
        except OSError as error:
            # Some network filesystems reject exclusive locks on directories.
            # An atomic sibling directory keeps the empty-output check intact.
            if error.errno not in (errno.ENOTSUP, errno.ENOSYS, errno.EINVAL, errno.EBADF,
                                   errno.EISDIR, errno.ENOLCK):
                raise
            marker = out.resolve().with_name(f".{out.resolve().name}.student-lock")
            try:
                marker.mkdir()
            except FileExistsError as conflict:
                raise RuntimeError(f"Student lock exists: {marker}. Check for a live writer before removal.") from conflict
            fallback = marker
        yield
    finally:
        os.close(fd)
        if fallback is not None:
            fallback.rmdir()


def _resume_tail(path):
    """Keep all complete records. Archive a torn final write before appending."""
    if not path.exists():
        return
    with path.open("r+b") as stream:
        end = stream.seek(0, os.SEEK_END)
        if not end:
            return
        stream.seek(end - 1)
        if stream.read(1) == b"\n":
            return
        pos = end
        while pos:
            start = max(0, pos - 65536)
            stream.seek(start)
            boundary = stream.read(pos - start).rfind(b"\n")
            if boundary != -1:
                pos = start + boundary + 1
                break
            pos = start
        stream.seek(pos)
        tail = stream.read()
        try:
            json.loads(tail)
        except (UnicodeDecodeError, json.JSONDecodeError):
            with path.with_name(f"{path.name}.partial-{time.time_ns()}").open("xb") as backup:
                backup.write(tail)
            stream.truncate(pos)
        else:
            stream.write(b"\n")


def _progress(out, start, through, status, error=None, *, live_iteration=None,
              phase=None, active_iteration=None, layout=None, toys=None):
    data = dict(status=status, start=start, through=through, pid=os.getpid(),
                updated_at=time.time(), phase=phase or status, active_iteration=active_iteration,
                layout=layout, toys=toys, live_iteration=start if live_iteration is None else live_iteration)
    if error:
        data["error"] = type(error).__name__
        data["error_message"] = str(error)[:512]
    path = out / "progress.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def _aux_config(args, saved):
    # Keep legacy optimizer groups and objective on an unmodified resume.
    for key in DEFAULT_AUX:
        if getattr(args, key) is None:
            setattr(args, key, saved.get(key, 0.))
    if not (args.terrain_weight or args.risk_weight or args.foothold_weight):
        return {}
    config = dict(terrain_weight=args.terrain_weight, risk_weight=args.risk_weight,
                  supervision="foot9_contact_v1")
    if args.foothold_weight:
        config.update(foothold_weight=args.foothold_weight, supervision="foot9_contact_plan_v2")
    return config


def _training_modules(model, args, teacher, checkpoint=None):
    import torch
    from .distill_aux import MemoryHeads
    from .train import make_optimizer

    # Preserve the original Adam order. The supervised XY predictor belongs
    # to the existing auxiliary group, even when the policy also reads it.
    plan = model.plan_action
    if plan is not None and not args.foothold_weight:
        raise ValueError("Plan-conditioned training requires foothold supervision")
    optimizer = make_optimizer(model, args.lr, exclude=plan.parameters() if plan is not None else ())
    heads = None
    if args.terrain_weight or args.risk_weight or args.foothold_weight:
        # Keep rollout randomness identical when adding / removing supervision.
        with torch.random.fork_rng(devices=[]):
            heads = MemoryHeads(model.actor.memory_dim, args.terrain_weight, args.risk_weight,
                                .25 * teacher.risk_mix, foothold_weight=args.foothold_weight,
                                support=model.adaptive_distill).to(args.device)
        if plan is not None:
            heads.foothold = plan.predictor
        optimizer.add_param_group(dict(params=heads.parameters()))
        if checkpoint is not None:
            heads.load_state_dict(checkpoint.pop("auxiliary"), strict=True)
    if plan is not None:
        optimizer.add_param_group(dict(params=plan.mapper.parameters()))
    motion = getattr(getattr(model, "spatial_actor", None), "motion", None)
    # Older Motion checkpoints grouped both risk heads with the actor. Load
    # these moments by their original parameter order, then move the parameters.
    legacy = motion is not None and checkpoint is not None and "risk_grad_mode" not in checkpoint["config"]
    if motion is not None:
        from .k_guard import separate_risk_group
        if legacy:
            optimizer.load_state_dict(checkpoint.pop("optimizer"))
        separate_risk_group(optimizer, model)
    if checkpoint is not None and not legacy:
        optimizer.load_state_dict(checkpoint.pop("optimizer"))
        if motion is not None and optimizer.param_groups[-1].get("k_role") != "risk":
            raise ValueError("K-Motion resume is missing its risk optimizer group")
    return optimizer, heads


def _add_plan_action(model, frequency, heads, optimizer, *, locked=False):
    # Build both base students and all auxiliary weights identically. The only
    # new optimizer parameters for B/E are the zero-output plan correction.
    model.enable_plan_action(frequency, locked=locked)
    model.plan_action.predictor = heads.foothold
    optimizer.add_param_group(dict(params=model.plan_action.mapper.parameters()))


def upgrade_plan_checkpoint(ck):
    """Fork one trained Trot snapshot with unchanged outputs and Adam moments."""
    from types import SimpleNamespace
    import torch
    from .distill_policy import JointStudent

    cfg = ck["config"]
    if (cfg.get("preset") not in ("trot-precision", SYNC_PRESET)
            or cfg.get("gait") != "trot-precision" or cfg.get("plan_action")
            or "ppo" in cfg or not cfg.get("foothold_weight", 0.) > 0.
            or not all(key in ck for key in ("optimizer", "auxiliary", "course"))):
        raise ValueError("Expected a baseline precision Trot run with a trained foothold head")
    # Instantiate the old groups rather than editing serialized parameter IDs.
    # The risk label mixing ratio is stateless and only used during training.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg["seed"])
        model = JointStudent.from_payload(ck)
        args = SimpleNamespace(device="cpu", lr=cfg["lr"], **{k: cfg[k] for k in DEFAULT_AUX})
        opt, heads = _training_modules(model, args, SimpleNamespace(risk_mix=1.), dict(ck))
        _add_plan_action(model, ck["frequency"], heads, opt)
    return dict(ck, config=dict(cfg, plan_action=True), student=model.state_dict(),
                auxiliary=heads.state_dict(), optimizer=opt.state_dict())


def mixed_checkpoint(ck, variant, until):
    """Start a new sampling schedule without restarting the student or its Adam state."""
    from .distill_mix import VERSION, schedule

    cfg = ck["config"]
    if (variant not in ("A", "B") or cfg.get("task") != TASK
            or cfg.get("preset") not in ("trot-precision", SYNC_PRESET)
            or cfg.get("gait") != "trot-precision" or cfg.get("plan_action")
            or cfg.get("curriculum") != "student_v2" or cfg.get("course_max_toys") != 80
            or cfg.get("vision_dr") != "v25" or not cfg.get("progressive_dr")
            or not cfg.get("foothold_weight", 0.) > 0. or "ppo" in cfg
            or "layout" not in ck.get("course", {}) or "optimizer" not in ck or "auxiliary" not in ck):
        raise ValueError("Mixed A/B requires a baseline 4–80 precision Trot run with V25 and foot plans")
    spec = dict(start=ck["iteration"], end=until, layout0=ck["course"]["layout"] + 1)
    schedule(spec, cfg["seed"], cfg["layout_iters"], ck["iteration"] + 1)
    result = upgrade_plan_checkpoint(ck) if variant == "B" else dict(ck)
    # Discard old partial windows, calibration and all residual takeover floors.
    # The same frozen teacher still labels every valid student state.
    result.pop("course")
    result.pop("plateau_assist", None)
    config = dict(result["config"], curriculum=VERSION, mixed_schedule=spec, mixed_variant=variant,
                  teacher_only_iters=0, anneal_iters=1)
    for key in ("adaptive_course", "calibration_layouts", "demo_fraction"):
        config.pop(key, None)
    result.update(config=config, precision_distill=True)
    return result


def _mixed_resume(args, saved, ck, model):
    from .distill_mix import VERSION, schedule
    if args.fresh_mix:
        spec = dict(start=0, end=args.until, layout0=0, warmup=args.teacher_only_iters, anneal=args.anneal_iters)
        if args.variant in ("C", "D", "F"):
            # These two boundaries remain in the layout spec for matched seeds only.
            spec["student_only"] = 1
            args.teacher_only_iters = args.anneal_iters = 0
        schedule(spec, args.seed, args.layout_iters, 1)
        return spec
    if saved.get("curriculum") != VERSION:
        return None
    spec = saved["mixed_schedule"]
    schedule(spec, args.seed, args.layout_iters, ck["iteration"] + 1)
    variant = saved.get("mixed_variant")
    student_only = variant in ("C", "D", "F")
    if (not args.curriculum or args.plateau_assist or args.demo_fraction or args.teacher_reference
            or "course" in ck or "plateau_assist" in ck or "ppo" in saved
            or bool(spec.get("student_only")) != student_only
            or bool(saved.get("dagger_mse")) != student_only
            or bool(ck.get("precision_distill")) == student_only
            or (args.precision_distill is not None and args.precision_distill == student_only)
            or (getattr(model, "foot_memory", None) is not None) != (variant in ("D", "F"))
            or (getattr(model, "future_risk", None) is not None) != (variant == "F")
            or variant not in ("A", "B", "C", "D", "E", "F")
            or (model.plan_action is not None) != (variant in ("B", "E"))
            or bool(getattr(model.plan_action, "state_size", 0)) != (variant == "E")):
        raise ValueError("Mixed resume requires the original variant and no extra teacher controls")
    if student_only:
        if (args.preset != SYNC_PRESET or args.swing_weight not in (None, 1.) or args.delta_weight
                or any(getattr(args, k) for k in DEFAULT_AUX) or "auxiliary" in ck):
            raise ValueError("Student-only resume requires the original uniform action loss")
        args.teacher_only_iters = args.anneal_iters = 0
    # --preset enables legacy gates by default. Mixed runs have no gate.
    args.adaptive_course = args.calibrate_course = False
    args.demo_fraction = 0.
    return spec


def _trajectory_resume(args, ck, team):
    """Restore a synchronized trajectory run only from its full, rank-zero checkpoint."""
    from .landing_bank import TRAJECTORY_VERSION

    saved = ck["config"]
    if team:
        team.verify(ck["sha256"])
    size = team.size if team else 1
    if saved.get("distill_world_size", 1) != size:
        raise ValueError("Resume distillation with the original GPU count")
    if saved.get("parallel_footholds") != TRAJECTORY_VERSION:
        if team or args.gpus or "v4_bias" in saved or "v5_foot_rank" in saved:
            raise ValueError("Expected a trajectory distillation checkpoint")
        return
    if (args.resize_mixed_from is not None or args.num_envs != saved["num_envs"]
            or args.steps != saved["steps"]):
        raise ValueError("Trajectory resume requires the same per-GPU lanes and rollout length")
    if ck.get("steps_collected") != ck["iteration"] * size * args.num_envs * args.steps:
        raise ValueError("Invalid global step count in trajectory checkpoint")
    if "optimizer" not in ck or "auxiliary" not in ck:
        raise ValueError("Restore latest.pt with optimizer and auxiliary state, not student.pt")
    if "v4_bias" in saved:
        # Guard history is not in old checkpoints. Start a complete window with
        # beta=0 at the next layout, preserving the saved mode and curriculum.
        if ck["iteration"] % saved["layout_iters"]:
            raise ValueError("V4/V5 resume needs a checkpoint at a layout boundary")
        args.v4_bias = saved["v4_bias"]  # recheck Teacher V2 provenance


def _resume_size(ck, config, resize_from, *, early_warning=False, migrate_square=False):
    """Check the entire saved configuration, except explicit compatible upgrades."""
    from .distill_mix import VERSION

    saved = ck["config"]
    previous = saved["num_envs"]
    initial = ck.get("mixed_initial_envs")
    if initial is not None and (saved.get("curriculum") != VERSION or type(initial) is not int
                                or initial <= previous or "steps_collected" not in ck):
        raise ValueError("Invalid lane history in mixed student")
    expected = saved
    if resize_from is not None:
        if (saved.get("curriculum") != VERSION or previous != resize_from
                or not 0 < config["num_envs"] < previous):
            raise ValueError("Can only shrink a mixed student from its actual saved lane count")
        initial = initial or previous
        expected = dict(saved, num_envs=config["num_envs"])
    if early_warning and "early_warning" not in saved and saved.get("mixed_variant") == "K":
        from .lead_warning import VERSION as LEAD_VERSION
        expected = dict(expected, early_warning=LEAD_VERSION)
    if "motion_k" in saved and "risk_grad_mode" not in saved:
        expected = dict(expected, risk_grad_mode="shared")
    if migrate_square and saved.get("mixed_variant") == "K":
        expected = dict(expected, front_square=True)
    if config != expected:
        raise ValueError("Teacher, robot, schedule or training configuration changed. Use a new directory")
    steps = ck.get("steps_collected", ck["iteration"] * previous * saved["steps"])
    return initial, steps


def _objectives(args, saved):
    """Do not silently change an old optimizer or mix off-policy control into PPO."""
    from .distill_ppo import PPOConfig

    config = {}
    if args.resume and saved.get("preset") != args.preset:
        raise ValueError("Resume with the original --preset setting")
    if args.preset:
        config["preset"] = args.preset
    # Keep the same time, route and geometry in a partially collected window.
    for key, legacy in (("progressive_timeout", False), ("finish_lead_m", 0.), ("fan_fov_deg", 60),
                        ("toy_shapes", "classic")):
        if args.resume:
            original = saved.get(key, legacy)
            if getattr(args, key) not in (None, original):
                raise ValueError(f"Cannot change {key} on resume. Use --init-student")
            setattr(args, key, original)
        if (not args.resume or key in saved) and getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.resume:
        for key in ("adaptive_course", "progressive_dr"):
            if getattr(args, key) and not saved.get(key):
                raise ValueError("Use --init-student to change the curriculum")
            setattr(args, key, saved.get(key, False))
        if args.default_lr:
            args.lr = saved["lr"]
    for key in ("adaptive_course", "progressive_dr"):
        if getattr(args, key):
            config[key] = True
    if args.delta_weight is None:
        args.delta_weight = saved.get("delta_weight", 0.)
    if args.delta_weight:
        if args.steps < 2:
            raise ValueError("Action differences require at least two control steps")
        config["delta_weight"] = args.delta_weight
    ppo = None
    if args.ppo_from or getattr(args, "mix_i", False) or "ppo" in saved:
        settings = {k: getattr(args, "ppo_" + k) for k in ("std", "weight", "epochs")
                    if getattr(args, "ppo_" + k) is not None}
        if getattr(args, "mix_i", False):
            from .mix_i import VERSION
            config["mix_i"] = VERSION
            settings.setdefault("std", .02)
            settings.setdefault("epochs", 2)
        ppo = PPOConfig(**saved.get("ppo", settings))
        if not ppo.weight or args.demo_fraction:
            raise ValueError("PPO requires positive actor weight and no fixed demo pool")
        args.demo_fraction = 0.
        args.teacher_only_iters = 0
        reward = "impact_v2" if args.adaptive_mix else "traversal_v1"
        if getattr(args, "mix_i", False):
            reward = "impact_v3"
        if args.resume:
            reward = saved.get("ppo_reward", "traversal_v1")
        if reward not in ("traversal_v1", "impact_v2", "impact_v3"):
            raise ValueError("Unknown PPO reward")
        config.update(ppo=asdict(ppo), ppo_reward=reward)
    if getattr(args, "fresh_k", None):
        from .distill_fade import SPATIAL_VERSION
        config.update(fade_distill=SPATIAL_VERSION, k_scratch=True, k_inputs=args.fresh_k,
                      action_profile=SPATIAL_ACTOR)
    if args.resume and "fade_distill" in saved:
        from . import distill_fade
        distill_fade.validate(saved)
        config["fade_distill"] = saved["fade_distill"]
    if getattr(args, "early_warning", False) or "early_warning" in saved:
        from .lead_warning import VERSION as LEAD_VERSION
        if not getattr(args, "fresh_k", None) and not (args.resume and saved.get("mixed_variant") == "K"):
            raise ValueError("--early-warning supports K students only")
        if saved.get("early_warning", LEAD_VERSION) != LEAD_VERSION:
            raise ValueError("Unsupported early warning objective in checkpoint")
        config["early_warning"] = LEAD_VERSION
    if getattr(args, "stable_k", False) or "stable_k" in saved:
        from .lead_warning import CLEAN_VERSION
        from .mix_i import STABLE_K
        config.update(stable_k=STABLE_K, k_clean_warning=CLEAN_VERSION)
    if getattr(args, "motion_k", False) or "motion_k" in saved:
        from .k_motion import VERSION as MOTION
        config["motion_k"] = MOTION
        config["risk_grad_mode"] = saved.get("risk_grad_mode", getattr(args, "risk_grad_mode", None) or "shared")
    if getattr(args, "action_risk", False) or "action_risk" in saved:
        from .action_risk import MULTI, VERSION as ACTION_RISK
        fresh = MULTI if getattr(args, "action_risk_multistep", False) else ACTION_RISK
        config["action_risk"] = saved.get("action_risk", fresh)
    if getattr(args, "parallel_footholds", False) or "parallel_footholds" in saved:
        from .landing_bank import PATH_VERSION, TRAJECTORY_VERSION
        version = TRAJECTORY_VERSION if getattr(args, "trajectory_risk", False) else PATH_VERSION
        config.update(parallel_footholds=saved.get("parallel_footholds", version),
                      risk_field_detach_memory=True)
    if getattr(args, "v4_bias", None) or "v4_bias" in saved:
        config["v4_bias"] = saved.get("v4_bias") or args.v4_bias
    if getattr(args, "v5_foot_rank", False) or "v5_foot_rank" in saved:
        from .foot_rank import VERSION
        config["v5_foot_rank"] = saved.get("v5_foot_rank", VERSION)
    if getattr(args, "action_risk_pairs", None) is not None and "action_risk" not in saved:
        raise ValueError("Paired guidance needs an existing K-Motion Action Risk checkpoint")
    if "initial_student" in saved:
        config["initial_student"] = saved["initial_student"]
    return config, ppo


def _upgrade_student(model, ck, variant):
    """Load the original actor exactly. Only absent, zero-output residuals may be new."""
    from .distill_policy import JointStudent
    if (not model.sync_read or ck["config"].get("gait") != "trot-precision"
            or (model.plan_action is not None) != (variant in ("B", "E"))):
        raise ValueError("Upgrade requires a synchronized Trot checkpoint with matching plan head")
    if model.adaptive_distill:
        return model
    upgraded = JointStudent(ck["profile"], model.lo, model.hi, sync_read=True,
                            foot_memory=True, future_risk=True, adaptive_distill=True,
                            plan_frequency=ck["frequency"] if model.plan_action is not None else None,
                            locked_plan=variant == "E")
    missing, unexpected = upgraded.load_state_dict(model.state_dict(), strict=False)
    allowed = tuple(k + "." for k in ("foot_memory", "future_risk") if getattr(model, k) is None)
    if unexpected or any(not key.startswith(allowed) for key in missing):
        raise ValueError("Cannot transfer all student weights")
    return upgraded


def _training_start_mode(args, saved):
    requested = getattr(args, "start_mode", None)
    if args.resume:
        original = saved.get("start_mode", "standard")
        if requested not in (None, original):
            raise ValueError("Cannot change --start-mode on resume")
        requested = original
    mode = requested or ("mixed" if args.spatial_v2 else "standard")
    if mode not in TB_STATES["start_mode"]:
        raise ValueError("Unknown training start mode")
    return mode


def _adaptive_schedule(args, ck, model):
    from .mix_g import MixG, VERSION as V1, WARM_LAYOUTS
    from .mix_adaptive_v2 import MixAdaptiveV2, VERSION as V2
    from .vision_dr import V25_RAMP_STEPS

    cfg = ck.get("config", {})
    args.mix_i = bool(cfg.get("mix_i")) if args.resume else getattr(args, "mix_i", False)
    if args.resume and cfg.get("adaptive_distill") not in TB_STATES["adaptive_distill"]:
        raise ValueError("Use --init-student in a new directory to change distillation mechanism")
    if args.resume and args.default_until:
        args.until = cfg["mixed_schedule"]["end"]
    args.spatial_v2 = not args.resume or cfg["adaptive_distill"] == "adaptive_v2"
    args.start_mode = _training_start_mode(args, cfg)
    if args.ppo_from:
        if cfg.get("adaptive_distill") != "adaptive_v2" or "ppo" in cfg:
            raise ValueError("PPO requires a graduated adaptive v2 student with full-DR autonomous checks")
        state, source_spec = ck.get("mix_g") or {}, cfg.get("mixed_schedule") or {}
        if (source_spec.get("adaptive") != V2 or state.get("until") != source_spec.get("end")
                or any(state.get(key) != cfg.get(key) for key in ("seed", "layout_iters", "dr_floor_stage"))):
            raise ValueError("PPO requires the graduated student's own adaptive schedule")
        MixAdaptiveV2.require_ppo_ready(state, ck.get("iteration"))
    if (args.preset != SYNC_PRESET or not args.curriculum or args.vision_dr != "v25" or
            args.plateau_assist or args.demo_fraction or args.teacher_reference or not args.progressive_dr):
        raise ValueError("Use synchronized precision Trot with V25 and no extra demonstrations")
    variant = cfg.get("mixed_variant") or ("B" if model is not None and model.plan_action is not None else "A")
    if args.fresh_mix:
        variant = args.variant
        if getattr(args, "risk_field", False) and variant not in ("E", "F", "K"):
            raise ValueError("Fresh risk-field training requires Mix E, F or K")
    if getattr(args, "wide_risk", False):
        from .distill_variant import VARIANT
        if args.mix_i and variant == "E":
            VARIANT = "E"  # preserve the separate locked plan head
        if (VARIANT not in ("E", "F") or variant not in (VARIANT, "H")
                or cfg.get("adaptive_distill") != "adaptive_v2" or "ppo" in cfg
                or cfg.get("action_profile") not in ("full", "conditioned")
                or model is None or not model.future_risk.enabled):
            raise ValueError("Use an original H or matching adaptive E/F student with active risk")
        if variant == "H" and VARIANT == "E":
            if "auxiliary" not in ck or not cfg.get("foothold_weight"):
                raise ValueError("H to E needs latest.pt with its supervised foothold head")
            model.enable_plan_action(ck["frequency"], locked=True)
        if model.future_risk.windows is None:
            model.enable_risk_windows()
        variant = VARIANT
    if variant not in TB_STATES["mixed_variant"]:
        raise ValueError("Unknown source student")
    if model is not None and not args.resume:
        model = _upgrade_student(model, ck, variant)
    if getattr(args, "risk_field", False) and model is not None:
        if getattr(model, "risk_field", None) is None:
            model.enable_risk_field(control_mode=args.risk_field_mode)
        # New transfers use anchored evidence. Resume inherits its exact contract.
        model.risk_field.map_mode = "anchored"
        if model.risk_field.control_mode != args.risk_field_mode:
            raise ValueError("Keep the source field mode during transfer")
        if args.risk_field_mode == "future":
            model.enable_sweep()
    args.adaptive_course = args.calibrate_course = False
    args.demo_fraction = 0.
    if args.mix_i:
        from .mix_i import MixI, VERSION
        if not args.fast_distill or args.num_envs < 3 or args.precision_distill is False:
            raise ValueError("Mix I needs --fast-distill, precision supervision and at least three lanes")
        args.precision_distill = True
        args.vision_ramp_offset = V25_RAMP_STEPS
        args.teacher_only_iters = args.anneal_iters = 0
        spec = dict(start=0, end=args.until, warmup=0, anneal=0, adaptive=VERSION)
        state = ck.get("mix_g") if args.resume else None
        if args.resume and (cfg.get("mixed_schedule") != spec or not state
                            or state.get("iteration") != ck["iteration"] or not ck.get("precision_distill")
                            or cfg.get("mix_i") != VERSION or not cfg.get("ppo")
                            or cfg.get("field_rank") not in TB_STATES["field_rank"]
                            or cfg.get("ppo_reward") not in ("impact_v2", "impact_v3")):
            raise ValueError("Mix I resume requires the original checkpoint, horizon and objectives")
        scratch = bool(getattr(args, "fresh_k", None) or cfg.get("k_scratch"))
        stable = bool(getattr(args, "stable_k", False) or cfg.get("stable_k"))
        if getattr(args, "motion_k", False) or "motion_k" in cfg:
            from .k_motion_course import MotionCourse
            return model, variant, spec, MotionCourse(args.seed, args.layout_iters, args.until, state)
        return model, variant, spec, MixI(args.seed, args.layout_iters, args.until, state,
                                          k_scratch=scratch, stable_k=stable)
    # An upgrade from an old PPO checkpoint is a new distillation run.
    autonomous = bool(args.ppo_from or (args.resume and "ppo" in cfg))
    args.teacher_only_iters = 0 if autonomous else WARM_LAYOUTS * args.layout_iters
    args.anneal_iters = 0
    spec = dict(start=0, end=args.until, warmup=args.teacher_only_iters, anneal=0,
                adaptive=V2 if args.spatial_v2 else V1)
    if args.resume and (cfg.get("mixed_schedule") != spec or not ck.get("mix_g")
                        or ck["mix_g"]["iteration"] != ck["iteration"]
                        or bool(ck.get("precision_distill")) != ("ppo" not in cfg)
                        or args.precision_distill not in (None, "ppo" not in cfg)):
        raise ValueError("Adaptive schedule, checkpoint and objective must match")
    state = ck["mix_g"] if args.resume else None
    if args.spatial_v2:
        # Upgrades retain full V25 strength from the first exposure. Regular
        # layout shares never go below the last stage of the previous schedule.
        transferred = "initial_student" in cfg if args.resume else bool(args.init_student or args.ppo_from)
        args.vision_ramp_offset = V25_RAMP_STEPS if transferred else 0
        floor = 4 if transferred else 1
        if args.resume and (cfg.get("dr_floor_stage") != floor
                            or cfg.get("vision_ramp_offset") != args.vision_ramp_offset
                            or "start_mode" not in cfg):
            raise ValueError("Adaptive v2 start or DR schedule does not match its initialization")
        adaptive = MixAdaptiveV2(args.seed, args.layout_iters, args.until, state,
                                 autonomous_only=autonomous, dr_floor_stage=floor,
                                 student_led=bool(getattr(args, "wide_risk", False)
                                                  or getattr(args, "risk_field", False)))
        if args.resume:
            adaptive.invalidate_partial_layout()
    else:
        adaptive = MixG(args.seed, args.layout_iters, args.until, state, autonomous_only=autonomous)
    return model, variant, spec, adaptive


def _parallel_scores(team, args, metrics, scores, sample, update, seed, local_episodes):
    """Reduce episode counts before the shared gate. Keep raw heads local."""
    from . import rl_parallel
    domain = scores["domain"]
    greedy = {k.removeprefix("mix_i_greedy_"): v for k, v in domain.items()
              if k.startswith("mix_i_greedy_")}
    if not {"episodes", "goals", "falls", "outside", "faults"} <= greedy.keys():
        raise RuntimeError("Missing deterministic student diagnostics")
    local_episodes += greedy["episodes"]
    perf = rl_parallel.performance(team, args, metrics, scores, greedy, sample, update, domain)
    domain.update({"mix_i_greedy_" + key: value for key, value in greedy.items()})
    rows = team.gather([local_episodes, scores["teacher_fraction"],
                        *rl_parallel._episode_values(scores["teacher_only"])])
    totals = [sum(column) for column in zip(*rows)]
    scores["teacher_only"] = rl_parallel._episodes(totals[2:])
    scores["teacher_fraction"] = totals[1] / team.size
    perf.update(rank=team.rank, diagnostic_scope="local", episode_scope="global", kl_scope="rank_max",
                gpu_ids=args.gpus, physical_gpu=args.gpus[team.rank],
                layout_seeds=[seed + (i - team.rank) * _SEED_STRIDE for i in range(team.size)],
                gpu_layout_greedy_episodes=[int(row[0]) for row in rows])
    return perf, local_episodes


def train(args, root, team=None):
    import torch
    from . import distill_assist
    from .distill_env import scene
    from .distill_course import STREAK, WINDOW, domain_mix, episode_seconds
    from .distill_loss import update_student
    from .distill_policy import ADAPTIVE_VERSION, ADAPTIVE_V2, FORMAT, JointStudent
    from .distill_rollout import Stream

    rank = team.rank if team else 0
    primary = rank == 0
    if team:
        if not (args.trajectory_risk or args.resume) or len(args.gpus) != team.size:
            raise ValueError("Synchronized distillation requires a trajectory student")
        # Every worker must pass _launch's empty-directory guard before any
        # worker creates a file. Only rank zero pins the teacher snapshot.
        team.verify(str(args.out.resolve()))
        if not primary:
            args.out = args.out / f"rank-{rank:02d}"
            args.out.mkdir(exist_ok=bool(args.resume))
    metrics_path = args.out / ("metrics.jsonl" if primary else "worker.jsonl")
    parent = args.init_student or args.ppo_from
    if parent and args.adaptive_mix:
        # Seed newly introduced residuals and auxiliary heads before any upgrade.
        torch.manual_seed(args.seed)
    model, ck = read_student(args.resume or parent) if args.resume or parent else (None, {})
    if not args.resume and "v4_bias" in ck.get("config", {}):
        raise ValueError("V4 distillation does not allow student transfer.")
    if "rl_finetune" in ck.get("config", {}):
        if "gait_schedule" in ck["config"]["rl_finetune"]:
            raise ValueError("Resume gait RL via distill.sh rl-gait --out DIR --resume")
        raise ValueError("Resume autonomous RL via distill.sh rl-finetune latest.pt --resume")
    if args.resume:
        _trajectory_resume(args, ck, team)
    adaptive = None
    args.spatial_v2 = False
    if args.adaptive_mix or (args.resume and ck["config"].get("adaptive_distill")):
        model, variant, mix, adaptive = _adaptive_schedule(args, ck, model)
    if not adaptive and parent and ck.get("config", {}).get("mixed_variant") == "E":
        raise ValueError("Mix E requires fresh or resume to preserve its lock contract")
    if not adaptive and parent and model.foot_memory is not None:
        raise ValueError("Mix D/F requires fresh or resume, not transfer into a different objective")
    # PPO and --init-student inherit the architecture but start an independent schedule.
    sync_read = model.sync_read if model is not None else args.preset == SYNC_PRESET
    args.sync_read = sync_read
    _vision_geometry(args, ck.get("config"))
    args.contact_cone = _student_cone(sync_read)
    saved = ck.get("config", {}) if args.resume else {}
    # Only an explicit one-way migration may change a live experiment.
    old_square = saved.get("front_square", False)
    migrate_square = bool(args.resume and args.front_square and not old_square)
    if migrate_square:
        if saved.get("mixed_variant") != "K" or not args.mix_i:
            raise ValueError("Front square migration requires a mixed K student")
        if args.action_risk_pairs is not None:
            raise ValueError("Collect new physical pairs after the layout migration")
        if "motion_k" in saved:
            adaptive.reset_layout_evidence()
    args.front_square = not args.resume or old_square or migrate_square
    if not adaptive:
        args.start_mode = _training_start_mode(args, saved)
        mix = _mixed_resume(args, saved, ck, model)
    dagger_mse = bool(mix and mix.get("student_only"))
    memory = None
    if mix and args.device.startswith("cuda"):
        from .distill_memory import MixedMemory
        memory = MixedMemory(torch.cuda, args.device)
    objective, ppo = _objectives(args, saved)
    from .distill_fade import VERSION as LOCK_FADE, teacher_scale
    fade = "fade_distill" in objective
    lock_fade = objective.get("fade_distill") == LOCK_FADE
    if args.precision_distill is None:
        args.precision_distill = bool(args.resume and ck.get("precision_distill", False))
    if args.precision_distill and ppo is not None and not args.mix_i:
        raise ValueError("--precision-distill cannot resume a PPO run")
    if model is not None:
        args.profile = ck["profile"]
        model.critic.requires_grad_(ppo is not None)
        if model.plan_action is not None:
            objective["plan_action"] = True
            if args.default_foothold:
                args.foothold_weight = ck["config"]["foothold_weight"]
    vision_seed_mode = _vision_seed_mode(args, saved)
    auxiliary = _aux_config(args, saved)
    imitation = _imitation_config(args, saved)
    if primary or args.resume:
        # Resume may use an explicit matching teacher outside the copied run.
        # All ranks must load that same source, not a stale run-local snapshot.
        teacher = _training_teacher(args)
        if args.resume and teacher.sha256 != saved["teacher_sha256"]:
            raise ValueError("Frozen teacher SHA256 differs from the resumed checkpoint")
    if team:
        team.barrier()
        if not primary and not args.resume:
            from .distill_teacher import load_teacher
            teacher = load_teacher(args.out.parent / "frozen_teacher.pt", risk=args.risk_weight > 0)
            _check_teacher(args, teacher)
    if args.preset:
        objective.update(toy_shapes=args.toy_shapes, finish_lead_m=args.finish_lead_m, fan_fov_deg=args.fan_fov_deg)
    if args.toy_shapes is None:
        args.toy_shapes = teacher.toy_shapes
        objective["toy_shapes"] = args.toy_shapes
    if model is not None and (ck["frequency"] != teacher.frequency
                              or ck["config"].get("gait", teacher.settings["gait"]) != teacher.settings["gait"]):
        raise ValueError("Teacher and student gait or timing differ")
    if parent:
        source = ck["config"]
        if (source.get("teacher_sha256") != teacher.sha256
                or source.get("robot_sha256") != digest(root / "assets/t1.xml")):
            raise ValueError("Student transfer requires the same frozen teacher and robot")
        objective["initial_student"] = dict(sha256=ck["sha256"], iteration=ck["iteration"])
        if args.ppo_from and adaptive:
            from .distill_holdout import qualify
            # No optimizer or training scene exists yet. The exact student
            # and pinned teacher must pass the independent full-DR run.
            if not source.get("action_profile"):
                raise ValueError("Upgrade the student to first-touch distillation before PPO")
            devices = [torch.cuda.current_device()] if args.device.startswith("cuda") else []
            with torch.random.fork_rng(devices=devices):
                qualify(args, ck, teacher, evaluate)
    course = None if mix else _course(args, teacher.toys, ck)
    assist = distill_assist.configure(args, course, ck, ppo)
    config = {k: getattr(args, k) for k in ("profile", "num_envs", "steps", "seed", "toys", "layout_iters",
                                            "lr", "teacher_only_iters", "anneal_iters", "vision_dr")}
    config.update(auxiliary, **imitation, **objective, task=TASK, dr_profile="deploy", teacher_sha256=teacher.sha256,
                  teacher_iteration=teacher.iteration, robot_sha256=digest(root / "assets/t1.xml"))
    if getattr(teacher, "teacher_v2", False):
        config.update(teacher_v2=True, teacher_trained_shapes=teacher.trained_toy_shapes,
                      teacher_init_iteration=teacher.init_iteration)
    if args.front_square or "front_square" in saved:
        config["front_square"] = args.front_square
    if not args.resume or "start_mode" in saved:
        config["start_mode"] = args.start_mode
    if sync_read:
        from .distill_navigation import describe
        config.update(sync_read=True, student_navigation_dr=describe(), vision_geometry=args.vision_geometry)
    if not args.resume or "contact_cone" in saved:
        config["contact_cone"] = args.contact_cone
    if not args.resume or "vision_seed_mode" in saved:
        config["vision_seed_mode"] = vision_seed_mode
    optimizer = heads = writer = env = stream = action_risk = None
    start = 0
    previously_collected = 0
    mixed_initial_envs = None
    scale_origin = None
    if not args.resume or "teacher_toys" in saved:
        config["teacher_toys"] = teacher.toys
    if not args.resume or "teacher_speed" in saved:
        config["teacher_speed"] = teacher.settings["speed"]
    if not args.resume or "gait" in saved:
        config["gait"] = teacher.settings["gait"]
    if not args.resume or "adaptive_speed" in saved:
        config["adaptive_speed"] = teacher.adaptive_speed
    if mix:
        from .distill_mix import VERSION, schedule
        if adaptive:
            from .distill_aux import SUPPORT_WEIGHT
            config.update(adaptive_distill=ADAPTIVE_V2 if args.spatial_v2 else ADAPTIVE_VERSION,
                          support_weight=SUPPORT_WEIGHT)
            if args.spatial_v2:
                from .candidate_labels import BCE_WEIGHT, RANK_WEIGHT
                from .distill_protocol import packet_history, prepare_actions, protocol_config
                if not args.fresh_k:
                    config.update(protocol_config(variant, ck.get("config", {}), args.resume))
                args.packet_dr = packet_history(config)
                if args.packet_dr:
                    config["student_navigation_dr"] = describe(True)
                    config["initial_depth_history"] = "stationary_timestamped"
                config.update(dr_floor_stage=adaptive.dr_floor_stage, vision_ramp_offset=args.vision_ramp_offset,
                              supervision="touchdown_footprint_v2")
                if variant != "K":
                    config.update(candidate_bce_weight=BCE_WEIGHT, candidate_rank_weight=RANK_WEIGHT)
            first_toys = saved["toys"] if args.resume else adaptive.current(1).toys
        else:
            variant = args.variant if args.fresh_mix else saved["mixed_variant"]
            first_toys = schedule(mix, args.seed, args.layout_iters, 1).toys if args.fresh_mix else saved["toys"]
        config.update(curriculum=VERSION, mixed_schedule=mix, toys=first_toys,
                      mixed_variant=variant, course_max_toys=args.course_max_toys)
        if dagger_mse:
            config["dagger_mse"] = True
        if adaptive or variant == "F":
            from .future_risk import VERSION as RISK_VERSION, WEIGHT, HORIZON
            config.update(future_risk=RISK_VERSION, future_risk_weight=WEIGHT, future_risk_steps=HORIZON)
            new_field = args.fresh_mix and args.risk_field
            if new_field or (model is not None and model.future_risk.windows is not None):
                from .risk_windows import VERSION as WINDOWS_VERSION
                config["risk_windows"] = WINDOWS_VERSION
            if getattr(args, "risk_field", False) or (model is not None and getattr(model, "risk_field", None) is not None):
                from .risk_field import MAP_VERSIONS
                map_mode = "anchored" if new_field else model.risk_field.map_mode
                config["risk_field"] = MAP_VERSIONS[map_mode]
                if not args.resume or "risk_map_mode" in saved:
                    config["risk_map_mode"] = map_mode
                if args.fresh_k:
                    config["field_rank"] = "off"
                elif ((new_field and args.risk_field_mode == "future")
                        or getattr(getattr(model, "risk_field", None), "sweep", None) is not None):
                    config["field_rank"] = "swept_v1"
                elif args.resume and saved.get("field_rank") == "off":
                    config["field_rank"] = "off"
                config["risk_field_mode"] = (
                    model.risk_field.control_mode
                    if model is not None and getattr(model, "risk_field", None) is not None
                    else args.risk_field_mode
                )
        if adaptive or variant in ("D", "F"):
            from .foot_memory import VERSION as FOOT_VERSION
            config["foot_memory"] = FOOT_VERSION
        if variant in ("B", "E"):
            config["plan_action"] = True
        if variant == "E":
            from .locked_plan import VERSION as LOCK_VERSION
            config["plan_lock"] = LOCK_VERSION
    if config.get("k_scratch"):
        from .distill_fade import validate
        if "motion_k" in config:
            from .k_motion import proposal_lr as scratch_lr
        else:
            from .mix_i import scratch_lr
        validate(config)
    calibrate = saved.get("calibration_layouts", 0) if args.resume else (args.layouts if args.calibrate_course else 0)
    if args.calibrate_course and not calibrate:
        raise ValueError("Cannot enable course calibration partway through an existing run")
    if calibrate:
        if not course or calibrate < 2:
            raise ValueError("Calibrating a student course needs at least two layouts")
        config["calibration_layouts"] = calibrate
    if course:
        if (course.progressive_dr != args.progressive_dr or course.adaptive != args.adaptive_course
                or course.progressive_timeout != args.progressive_timeout or course.finish_lead_m != args.finish_lead_m
                or course.fan_fov_deg != args.fan_fov_deg or course.toy_shapes != args.toy_shapes):
            raise ValueError("Saved curriculum differs from its configuration")
        config["curriculum"] = saved.get("curriculum", "student_v2")
        config["toys"] = course.levels[0]
        if config["curriculum"] == "student_v2":
            config["course_max_toys"] = course.levels[-1]
    if team:
        config["distill_world_size"] = team.size
    if args.resume:
        mixed_initial_envs, previously_collected = _resume_size(
            ck, config, args.resize_mixed_from, early_warning=args.early_warning, migrate_square=migrate_square)
        start = ck["iteration"]
        if args.resize_mixed_from:
            print(f"Mixed resume #{start}: {args.resize_mixed_from} -> {args.num_envs} lanes, "
                  f"keeping {previously_collected} collected steps", flush=True)
        scale_origin = ck.get("scale_origin")
        if course:
            if course.layout_steps >= args.layout_iters or course.promoted_at > start:
                raise ValueError("Invalid saved course timing")
        if args.stop_after is not None:
            if not args.mix_i or not start < args.stop_after <= args.until:
                raise ValueError("Bounded resume requires Mix I and a future iteration within the saved horizon")
            if args.stop_after % args.layout_iters and args.stop_after != args.until:
                raise ValueError("Pause on a layout boundary to avoid replaying a partial layout")
        if start >= args.until:
            raise ValueError("Set --until above the saved iteration")
        model.to(args.device)
        optimizer, heads = _training_modules(model, args, teacher, ck)
        if team:
            team.initialize(optimizer)
        if "action_risk" in config:
            from .action_risk import ActionRiskTrainer
            action_risk = ActionRiskTrainer(model, ck, pairs=args.action_risk_pairs, path=args.resume,
                                            version=config["action_risk"])
            del ck["action_risk"]
    elif parent:
        if args.spatial_v2:
            prepare_actions(model, config, teacher.frequency)
        model.to(args.device)
        optimizer, heads = _training_modules(model, args, teacher)
        aux_keys = ("terrain_weight", "risk_weight", "foothold_weight")
        same_heads = all(ck["config"].get(key, 0.) == getattr(args, key) for key in aux_keys)
        if args.wide_risk and ck["config"]["mixed_variant"] == "H" and variant == "E" and not same_heads:
            raise ValueError("Keep H auxiliary weights for transfer to E")
        if (heads is not None and "auxiliary" in ck and same_heads
                and (not adaptive or ck["config"].get("adaptive_distill"))):
            heads.load_state_dict(ck["auxiliary"])
        del ck
    if args.teacher_reference and not course:
        raise ValueError("Teacher references require a curriculum checkpoint")
    for path in args.teacher_reference:
        course.add_reference(path, teacher.sha256)
    if args.resume:
        _resume_tail(metrics_path)
    if team:
        team.verify(json.dumps(config, sort_keys=True))
    if primary and args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(args.out), purge_step=start + 1 if start else None)
    print(json.dumps(dict(out=str(args.out), **config, course=asdict(course) if course else None)), flush=True)
    v4_guard = None
    if "v4_bias" in config:
        from .trajectory_guard import Guard
        v4_guard = Guard(config["v4_bias"])
    through = start or None
    live = start
    iteration = layout = toys = None
    stage = "starting"

    def progress(phase, status="running", error=None):
        _progress(args.out, start, through, status, error, live_iteration=live,
                  phase=phase, active_iteration=iteration, layout=layout, toys=toys)

    try:
        progress("starting", "starting")
        last = args.stop_after or args.until
        prev_start = None
        run_start = time.perf_counter()
        packed_odometry, probe = False, {}
        from .kl_recovery import record_rejection
        rejections = 0
        for iteration in range(start + 1, last + 1):
            stage = "schedule"
            wall_start = time.perf_counter()
            if team:
                team.start()
            layout_build_s = 0.
            if mix:
                active = adaptive.current(iteration) if adaptive else schedule(mix, args.seed, args.layout_iters, iteration)
                if not adaptive:
                    following = schedule(mix, args.seed, args.layout_iters, iteration + 1)
                layout, toys, full, heavy = active.layout, active.toys, active.full, active.heavy
                new_map = active.layout_steps == 0
                args.mixed_layout = active
            else:
                layout = course.layout if course else (iteration - 1) // args.layout_iters
                toys = course.toys if course else args.toys
                full, heavy = domain_mix(toys, args.progressive_dr)
                new_map = course.layout_steps == 0 if course else (iteration - 1) % args.layout_iters == 0
            seed = args.seed + layout + rank * _SEED_STRIDE
            if stream is None or new_map:
                local_episodes = 0
                stage = "layout"
                progress("layout")
                print(f"Layout {layout} | pid={os.getpid()} | iteration={iteration} | "
                      f"toys={toys} | seed={seed} | saved={through}", flush=True)
                build_start = time.perf_counter()
                # Mixed rollouts reuse one simulation and one sampler.
                if env is not None and not mix:
                    stream = None
                    _close(env)
                    env = None
                if course:
                    _calibrate(args, course, teacher, calibrate)
                torch.manual_seed(seed)
                from .action_risk import MULTI
                args.collect_sole = config.get("action_risk") == MULTI or "parallel_footholds" in config
                args.wheel_assembly = config.get("k_inputs") == "wheel-risk"
                env = scene(args, seed, toys, teacher, resident=env)
                if model is None:
                    model = JointStudent(args.profile, env.legs.lo, env.legs.hi, sync_read=sync_read,
                                         foot_memory="foot_memory" in config, future_risk="future_risk" in config,
                                         adaptive_distill=adaptive is not None).to(args.device)
                    if args.spatial_v2 and not args.fresh_k:
                        prepare_actions(model, config, teacher.frequency)
                    if "risk_windows" in config:
                        model.enable_risk_windows()
                    if "risk_field" in config and getattr(model, "risk_field", None) is None:
                        model.enable_risk_field(control_mode=config.get("risk_field_mode", "observe"))
                        model.risk_field.sole = args.collect_sole
                        if "parallel_footholds" in config:
                            model.risk_field.enable_parallel_footholds(config["parallel_footholds"])
                            model.risk_field.v5_foot_rank = "v5_foot_rank" in config
                        if config.get("field_rank") == "swept_v1":
                            model.enable_sweep()
                    if args.fresh_k:
                        from .spatial_actor import install
                        install(model, teacher.frequency, inputs=args.fresh_k, motion_k="motion_k" in config)
                        if "v4_bias" in config:
                            model.spatial_actor.landing_reader.enable_bias(config["v4_bias"], teacher.frequency)
                        if "motion_k" in config:
                            model.spatial_actor.motion.risk_grad_mode = config["risk_grad_mode"]
                        model.critic.requires_grad_(True)
                    optimizer, heads = _training_modules(model, args, teacher)
                    if team:
                        team.initialize(optimizer)
                    if "action_risk" in config:
                        from .action_risk import ActionRiskTrainer
                        action_risk = ActionRiskTrainer(model, version=config["action_risk"])
                    if args.fresh_mix and args.variant in ("B", "E"):
                        _add_plan_action(model, teacher.frequency, heads, optimizer, locked=args.variant == "E")
                _model_limits(model, env.legs)
                if stream is not None:
                    stream.start_layout(seed, heavy)
                else:
                    stream = Stream(env, teacher, model, seed, args.vision_dr,
                                    demo_fraction=args.demo_fraction, vision_seed_mode=vision_seed_mode,
                                    heavy_probability=heavy if args.progressive_dr else None, ppo=ppo,
                                    fast_distill=args.fast_distill, teacher_graph=args.teacher_graph,
                                    fused_tof=args.fused_tof, precision_distill=args.precision_distill,
                                    dagger_mse=dagger_mse)
                    stream.student_led = getattr(adaptive, "student_led", False)
                    stream.impact_penalty = config.get("ppo_reward") == "impact_v2"
                if args.mix_i:
                    stream.fade_distill = lock_fade
                    stream.wheel_impact = config["ppo_reward"] == "impact_v3"
                    stream.stable_k = "stable_k" in config
                    stream.motion_k = "motion_k" in config
                    stream.v5_foot_rank = "v5_foot_rank" in config
                    stream.set_mix_i(active, seed)
                    if config.get("k_scratch"):
                        # Once per layout, after graph capture and several delayed feedback samples.
                        stream.teacher_check_in = 9
                layout_build_s = time.perf_counter() - build_start

            if (iteration == start + 1 and args.fast_distill and args.device.startswith("cuda")
                    and not args.dense_odometry and not args.smoke):
                from .distill_speed import benchmark_odometry
                stage = "odometry_probe"
                model.train()
                packed_odometry, probe = benchmark_odometry(
                    model.actor, args.steps, min(args.num_envs, args.batch_envs))
                if team:
                    packed_odometry = not team.maximum(int(not packed_odometry))[0]
                print(f"Odometry packed={packed_odometry} {probe}", flush=True)
            stage = "collect"
            progress("train")
            env.begin_rollout(iteration)
            beta = active.beta if mix else (probability(args, iteration) if ppo is None else 0.)
            if course and ppo is None:
                beta = max(beta, course.teacher_floor(iteration, args.steps if args.preset else 32))
            base_beta = beta
            if assist is not None:
                beta = max(base_beta, assist.probability)
            model.eval()
            before = env.sim.replays
            ticks_before = env.sim.ticks
            prior_graphs = stream.graph_replays() if args.teacher_graph else {}
            profile = args.profile_every > 0 and (iteration == start + 1 or iteration % args.profile_every == 0)
            if args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            control_steps = (iteration - 1) * args.steps
            if args.spatial_v2:
                control_steps += args.vision_ramp_offset
            elif ppo is not None:
                from .vision_dr import V25_RAMP_STEPS
                control_steps += V25_RAMP_STEPS
            if v4_guard is not None and new_map:
                v4_guard.activate(model.spatial_actor.landing_reader, active.phase == "warmup")
            initial, batch, scores = stream.collect(args.steps, control_steps, beta, profile)
            if v4_guard is not None:
                v4_guard.observe(batch, active.layout_steps + 1 == args.layout_iters, team)
            _verify_graph(env, args.lab_graph, smoke_steps=args.steps if args.smoke else None,
                          ticks_before=ticks_before)
            if args.device.startswith("cuda"):
                free_after_sample, total_bytes = torch.cuda.mem_get_info()
            t1 = time.perf_counter()
            stage = "update"
            model.train()
            if adaptive:
                batch["adaptive_distill"] = batch["valid"]
            stable = "stable_k" in config
            motion_k = "motion_k" in config
            if motion_k:
                scale = adaptive.imitation_scale(iteration)
            else:
                scale = teacher_scale(iteration, stable_k=stable) if fade else 1.
            if config.get("k_scratch"):
                for group in optimizer.param_groups:
                    factor = group.get("k_lr_factor", 1.) if stable else 1.
                    group["lr"] = scratch_lr(iteration, args.lr) * factor
            if action_risk is not None:
                action_risk.begin(iteration, toys, full, heavy, warmup=active.phase == "warmup")
            metrics = update_student(model, optimizer, initial, batch, args.batch_envs,
                                     action_risk=action_risk, team=team,
                                     early_warning="early_warning" in config, stable_k=stable, motion_k=motion_k,
                                     # 101 is coprime with 25, so probes rotate through the layout.
                                     audit_history=config.get("mixed_variant") == "K" and
                                     (rejections > 0 or iteration == start + 1 or (iteration - 501) % 101 == 0
                                      or (motion_k and adaptive.warmup_end == iteration - 1)),
                                     imitation_scale=scale, packed_odometry=packed_odometry,
                                     heads=heads, swing_weight=args.swing_weight,
                                     delta_weight=args.delta_weight, ppo=ppo,
                                     precision_distill=args.precision_distill, dagger_mse=dagger_mse)
            del batch, initial
            rejections = record_rejection(metrics, rejections, iteration)
            if not metrics["student_updates"] and not rejections:
                raise RuntimeError("PPO replay KL exceeded before update" if metrics.get("ppo_kl_stop")
                                   else "No valid teacher samples in rollout")
            if args.device.startswith("cuda"):
                torch.cuda.current_stream().synchronize()
            t2 = time.perf_counter()
            stage = "metrics"
            perf = {}
            if team:
                perf, local_episodes = _parallel_scores(team, args, metrics, scores, t1 - t0, t2 - t1,
                                                        seed, local_episodes)
                perf["wall_steps_per_second"] = round(
                    (iteration - start) * args.steps * perf["global_envs"] / (time.perf_counter() - run_start))
            if adaptive:
                evidence = scores
                if args.spatial_v2:
                    evidence = {**scores, **{key: value for key, value in metrics.items()
                                             if key.startswith("landing_")}}
                if team and active.layout_steps + 1 == args.layout_iters:
                    from .k_motion_course import _MIN_EPISODES
                    if min(perf["gpu_layout_greedy_episodes"]) < _MIN_EPISODES:
                        # Keep the actual global log. A missing/short shard must
                        # still invalidate the layout for promotion on every rank.
                        evidence = dict(evidence, domain={})
                decision = adaptive.advance(iteration, evidence, scores["teacher_only"])
                following = adaptive.current(iteration + 1)
            speed = stream.clock.seconds() if profile else {}
            if args.teacher_graph:
                for key, count in stream.graph_replays().items():
                    speed[key] = count - prior_graphs[key]
            if args.device.startswith("cuda"):
                free_after_update, _ = torch.cuda.mem_get_info()
                speed.update(device_total_mib=round(total_bytes / 2**20, 1),
                             device_sample_used_mib=round((total_bytes-free_after_sample) / 2**20, 1),
                             device_update_used_mib=round((total_bytes-free_after_update) / 2**20, 1),
                             torch_peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                             torch_reserved_peak_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1))
                if memory is not None:
                    speed.update(memory.after_update(free_after_update, following.layout != layout))
            speed.update(perf)
            collected = previously_collected + (iteration - start) * perf.get("global_envs", args.num_envs) * args.steps
            fraction = scores.pop("teacher_fraction")
            if "candidate_geometry_rows" in scores:
                speed["candidate_geometry_rows"] = scores.pop("candidate_geometry_rows")
            demos = scores.pop("teacher_only")
            domains = scores.pop("domain")
            window = course.advance(scores, iteration, args.layout_iters) if course else {}
            if adaptive:
                window.update(decision, adaptive_distill=config["adaptive_distill"],
                              support_weight=config["support_weight"])
            if mix:
                window.update(resident_mix=env.resident_mix, physics_ticks=env.sim.ticks,
                              mixed_variant=config["mixed_variant"], mixed_phase=active.phase, dagger_mse=dagger_mse,
                              mixed_progress=active.progress, mixed_layout=layout,
                              mixed_layout_step=active.layout_steps, next_toys=following.toys,
                              mixed_until=mix["end"], mixed_start=mix["start"])
                if mixed_initial_envs is not None:
                    window["mixed_initial_envs"] = mixed_initial_envs
            if assist is not None:
                window.update(plateau_assist=True, base_teacher_probability=base_beta,
                              **assist.advance(window, demos, args.steps, base_beta))
            if course:
                window.update(course_window=WINDOW, course_required_streak=STREAK, course_max_toys=course.levels[-1])
                if calibrate or toys in course.references:
                    window.update(course_reference_applied=toys in course.references,
                                  course_reference_rejected=course.rejected_references.get(toys))
                if toys in course.references:
                    n, g, q = course.references[toys]
                    window.update(reference_episodes=n, reference_goal_rate=g/n, reference_gentle_rate=q/n)
            next_toys = window.get("next_toys", toys)
            record = dict(iteration=iteration, seed=seed, toys=toys, teacher_probability=beta,
                          pid=os.getpid(), layout_build_s=round(layout_build_s, 5),
                          wall_elapsed_s=round(t2 - wall_start, 5),
                          teacher_toys=teacher.toys, **domains,
                          teacher_speed=teacher.settings["speed"], gait=teacher.settings["gait"], gait_hz=teacher.frequency,
                          adaptive_speed=teacher.adaptive_speed, stance_duty=teacher.settings["duty"],
                          progressive_timeout=args.progressive_timeout, finish_lead_m=args.finish_lead_m,
                          fan_fov_deg=args.fan_fov_deg, toy_shapes=args.toy_shapes,
                          episode_seconds=env.max_episode_length * env.step_dt,
                          max_episode_length=env.max_episode_length,
                          next_episode_seconds=episode_seconds(next_toys, args.progressive_timeout),
                          task=TASK, curriculum="mixed" if mix else ("progressive" if course else "fixed"), **window,
                          student_phase="joint" if args.mix_i else "ppo" if ppo is not None else "distill",
                          start_mode=args.start_mode, front_square=args.front_square,
                          delta_weight=args.delta_weight, adaptive_course=args.adaptive_course,
                          precision_distill=args.precision_distill, plan_action=model.plan_action is not None,
                          progressive_dr=args.progressive_dr, dr_physics_full_target=full,
                          dr_vision_heavy_target=heavy if args.vision_dr == "v25" else 0.,
                          teacher_iteration=teacher.iteration, teacher_sha256=teacher.sha256,
                          teacher_only_iters=args.teacher_only_iters,
                          anneal_iters=args.anneal_iters, teacher_demo_lanes=stream.demo_count,
                          demo_fraction=args.demo_fraction, swing_weight=args.swing_weight, teacher_only=demos,
                          profile=args.profile, vision_dr=args.vision_dr, vision_seed_mode=vision_seed_mode,
                          dr_profile="deploy", preset=args.preset, sync_read=sync_read, contact_cone=args.contact_cone,
                          depth_renderer=args.vision_geometry["renderer"],
                          robot_occlusion="robot_mesh_sha256" in args.vision_geometry,
                          terrain_weight=args.terrain_weight, risk_weight=args.risk_weight,
                          foothold_weight=args.foothold_weight,
                          num_envs=args.num_envs, rollout=args.steps, elapsed_s=round(t2 - t0, 5),
                          student_only=scores, teacher_fraction=fraction,
                          physics_graph_replays=env.sim.replays, physics_replays_this_iter=env.sim.replays - before,
                          fast_distill=args.fast_distill, fused_tof=args.fused_tof, teacher_graph=args.teacher_graph,
                          batch_envs=args.batch_envs, planned_chunks=math.ceil(args.num_envs / args.batch_envs),
                          **speed,
                          sample_s=round(t1 - t0, 5), update_s=round(t2 - t1, 5),
                          steps_per_second=round(args.num_envs * args.steps / (t2 - t0)),
                          steps=collected,
                          **env.fault_stats(), **metrics)
            if action_risk is not None:
                record.update(action_risk=config["action_risk"], action_risk_updates=action_risk.updates,
                              action_risk_stop=action_risk.stop,
                              action_risk_guided=metrics["action_risk_guided_samples"] > 0)
                if action_risk.multistep:
                    record.update(risk_field_target="sole_toy_on_landing_v1", landing_memory="transformer_v1",
                                  multi_pretrain_updates=action_risk.pretrain_updates,
                                  multi_pretrain=action_risk.pretrain)
                    if "parallel_footholds" in config:
                        record.update(parallel_footholds=config["parallel_footholds"], field_to_memory_scale=0.,
                                      risk_field_target="sole_achieved_leg_attempted_v1",
                                      landing_memory="five_channel_transformer_v1")
                if action_risk.evidence:
                    record.update(action_risk_pairs_sha256=action_risk.evidence["pairs_sha256"],
                                  action_risk_validated_toys=action_risk.evidence["toys"])
            if getattr(model.risk_field, "path_footholds", False):
                record.update(parallel_footholds=config["parallel_footholds"], field_to_memory_scale=0.,
                              risk_field_target="sole_20mm_path_200ms", landing_memory="candidate_transformer_v2")
                if model.risk_field.trajectory_footholds:
                    record.update(risk_field_target="sole_20mm_trajectory_200ms",
                                  landing_memory="trajectory_transformer_v3")
                    if v4_guard is not None:
                        record.update(v4_guard.stats, landing_memory="trajectory_transformer_v4",
                                      teacher_v2=True, teacher_trained_shapes=teacher.trained_toy_shapes,
                                      teacher_init_iteration=teacher.init_iteration)
                        if "v5_foot_rank" in config:
                            record.update(v5_foot_rank=config["v5_foot_rank"],
                                          risk_field_target="sole_20mm_foot_leg_hard_200ms")
            if prev_start is not None:
                # Start-to-start includes JSON/progress writes, checkpoint and cache trimming.
                record["previous_iteration_s"] = round(wall_start - prev_start, 5)
            prev_start = wall_start
            record.update(probe, odometry_replay="adaptive" if packed_odometry else "dense")
            if args.mix_i:
                record["impact_version"] = config["ppo_reward"]
                record["imitation_scale"] = scale
                record["landing_target_source"] = "student_lock" if lock_fade else "teacher_plan"
                if variant == "K":
                    record["k_inputs"] = model.spatial_actor.inputs
                    if stable:
                        record.update(stable_k=config["stable_k"], k_clean_warning=config["k_clean_warning"])
                    if "early_warning" in config:
                        from .lead_warning import WEIGHT as LEAD_WEIGHT
                        record.update(early_warning=config["early_warning"], lead80_weight=LEAD_WEIGHT)
                    record.update(k_scratch=bool(config.get("k_scratch")), learning_rate=optimizer.param_groups[0]["lr"])
                    if motion_k:
                        from .k_motion import RISK_GRAD_SCALES
                        proposed = record["learning_rate"]
                        mode = config["risk_grad_mode"]
                        record.update(risk_grad_mode=mode, risk_to_memory_scale=RISK_GRAD_SCALES[mode],
                                      risk_head_lr=metrics.get("risk_lr_effective", optimizer.param_groups[-1]["lr"]))
                        record.update(motion_k=config["motion_k"], actor_lr_proposed=proposed,
                                      learning_rate=metrics.get("actor_lr_effective", proposed),
                                      base_learning_rate=config["lr"], progress_reward="fan_closing_v1")
                    if getattr(stream, "teacher_reference_max_rad", None) is not None:
                        record["teacher_reference_max_rad"] = stream.teacher_reference_max_rad
                    record["landing_target_source"] = "teacher_aux_only" if scale else "diagnostic_only"
                    record["ppo_action"] = "joint_only"
                if fade:
                    record["fade_distill"] = config["fade_distill"]
            if "action_profile" in config:
                record["action_profile"] = config["action_profile"]
            if "future_risk" in config:
                for key in ("future_risk", "future_risk_steps", "future_risk_weight"):
                    record[key] = config[key]
            if "risk_windows" in config:
                record["risk_windows"] = config["risk_windows"]
            if "risk_field" in config:
                record["risk_field"] = config["risk_field"]
                record["risk_map_mode"] = model.risk_field.map_mode
                if "field_rank" in config:
                    record["field_rank"] = config["field_rank"]
                record["risk_field_mode"] = config.get("risk_field_mode", "observe")
            if "plan_lock" in config:
                record["plan_lock"] = config["plan_lock"]
            line = json.dumps(record, allow_nan=False)
            with metrics_path.open("a") as f:
                print(line, file=f)
            live = iteration
            if primary:
                print(line, flush=True)
            if writer:
                for group, entries in (("train", record), ("student_only", scores), ("teacher_only", demos)):
                    for name, value in entries.items():
                        if isinstance(value, (int, float)):
                            writer.add_scalar(f"{group}/{name}", value, iteration)
                        elif group == "train" and name in TB_STATES:
                            writer.add_scalar(f"ToyState/{name}", TB_STATES[name].index(value), iteration)
            decided = following.layout != layout if mix else (course and window["course_decision"] != "collect")
            resized = args.resize_mixed_from is not None and iteration == start + 1
            saving = resized or decided or iteration == last or iteration % args.save_every == 0 or iteration == 1
            if saving and primary:
                stage = "save"
                progress("save")
                payload = dict(format=FORMAT, profile=args.profile, frequency=teacher.frequency, iteration=iteration,
                               config=config, student=model.state_dict())
                if adaptive:
                    payload["mix_g"] = adaptive.state_dict()
                resume = dict(**payload, optimizer=optimizer.state_dict())
                resume["steps_collected"] = collected
                if mixed_initial_envs is not None:
                    resume["mixed_initial_envs"] = mixed_initial_envs
                if scale_origin is not None:
                    resume["scale_origin"] = scale_origin
                if action_risk is not None:
                    resume["action_risk"] = action_risk.state_dict()
                if heads is not None:
                    resume["auxiliary"] = heads.state_dict()
                if course:
                    resume["course"] = asdict(course)
                if assist is not None:
                    resume["plateau_assist"] = asdict(assist)
                if args.precision_distill:
                    resume["precision_distill"] = True
                save(args.out / "latest.pt", resume)
                save(args.out / "student.pt", payload)
                if window.get("mix_v2_ppo_ready"):
                    # A later layout may revoke eligibility. Keep this exact qualified policy.
                    save(args.out / "ppo-ready.pt", resume)
            if saving and team:
                team.barrier()
            if saving:
                through = iteration
            progress("train")
        if args.smoke:
            from .distill_policy import JointController
            JointController.from_checkpoint(args.out / "student.pt")
            print(f"PASS T1 Lab toys-distill | {args.device} | {args.out}", flush=True)
        progress("finished", "finished")
    except (Exception, KeyboardInterrupt) as error:
        progress(stage, "error", error)
        raise
    finally:
        if writer:
            writer.close()
        if env is not None:
            stream = None
            _close(env)


def main(argv=None):
    args = options(argv)
    root = resolve_toy(args.toy_root)
    args.out.mkdir(parents=True, exist_ok=True)
    with nullcontext() if args.eval else _training_lock(args.out):
        if args.gpus:
            from . import rl_parallel
            args.plan = False
            rl_parallel.launch(_execute_distill, args)
        else:
            _launch(args, root)


def _execute_distill(args, team):
    root = resolve_toy(args.toy_root)
    _launch(args, root, runner=lambda: train(args, root, team))


def _launch(args, root, *, runner=None):
    import torch
    import warp as wp

    if args.device.startswith("cuda") and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Expose one assigned CUDA GPU before running the Lab task")
    if not args.resume and any(args.out.iterdir()):
        raise FileExistsError("Choose an empty output directory, or --resume its latest.pt")
    print(f"{TASK} | {args.out}", flush=True)
    wp.init()

    def run():
        if runner is not None:
            runner()
        elif args.select_teacher:
            select(args)
        elif args.eval:
            evaluate(args)
        else:
            train(args, root)

    if args.device.startswith("cuda"):
        with torch.cuda.device(args.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
                run()
                stream.synchronize()
    else:
        run()


if __name__ == "__main__":
    main()
