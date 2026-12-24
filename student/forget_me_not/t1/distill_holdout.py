"""Admission to PPO from an immutable, fully autonomous student checkpoint."""
import json
from argparse import Namespace

from .mix_adaptive_v2 import LEVELS, passes_final_level

LANES = 128
LAYOUTS = 3


def _settings(args, folder, toys, seed, student):
    out = folder / f"{toys:02d}" / ("student" if student else "teacher")
    out.mkdir(parents=True)
    trial = Namespace(**vars(args))
    # Both arms use the same physical scene and deadline. Only the student
    # sees a camera. Run the reference evaluator without any optimizer.
    trial.out, trial.num_envs, trial.layouts = out, LANES, LAYOUTS
    trial.episode_seconds, trial.mixed_layout = 18, None
    trial.toys, trial.seed, trial.start_mode = toys, seed, "standard"
    trial.eval, trial.eval_teacher, trial.eval_full_dr = True, not student, True
    trial.eval_student = args.ppo_from if student else None
    trial.teacher = [] if student else [args.out / "frozen_teacher.pt"]
    trial.preset, trial.sync_read, trial.contact_cone = None, student, "elliptic"
    trial.progressive_dr = trial.progressive_timeout = False
    trial.full_share, trial.vision_dr = 1., "v25"
    trial.vision_seed_mode = "layout" if student else None
    trial.fast_distill = trial.teacher_graph = trial.fused_tof = False
    trial.foot_read = None
    trial.depth_probe = "normal"
    trial.memory_probe = "full"
    trial.ablate_risk = trial.ablate_candidate = trial.ablate_plan = False
    if not student:
        trial.robot_mesh_dir = None
    return trial


def _check(summary, trial, fingerprint):
    expected = dict(mode="teacher" if trial.eval_teacher else "student", dr="deploy",
                    contact_cone="elliptic", physics_full_probability=1., num_envs=LANES,
                    episode_seconds=18, start_mode="standard", toys=trial.toys,
                    toy_shapes=trial.toy_shapes, finish_lead_m=trial.finish_lead_m,
                    fan_fov_deg=trial.fan_fov_deg, eval_full_dr=True)
    if not trial.eval_teacher:
        expected.update(vision_heavy_probability=1., vision_dr="v25", vision_seed_mode="layout",
                        ablate_candidate=False, ablate_risk=False, ablate_plan=False)
    if summary.get("memory_probe", "full") != "full":
        raise ValueError("PPO requires the unmodified memory path")
    if summary.get("depth_probe", "normal") != "normal" or any(summary.get(k) != v for k, v in expected.items()):
        raise ValueError("PPO holdout used an unexpected task or DR configuration")
    entry, = summary["results"]
    rows = entry["layouts"]
    if (entry["sha256"] != fingerprint
            or [r["seed"] for r in rows] != list(range(trial.seed, trial.seed + LAYOUTS))
            or any(r.get("start_mode") != "standard" or r.get("faults") != 0
                   or r.get("episodes") != LANES for r in rows)
            or (not trial.eval_teacher and any(
                not r.get("landing_expected_count") or not r.get("landing_observed_count") for r in rows))
            or entry["summary"]["episodes"] != LANES * LAYOUTS):
        raise ValueError("PPO holdout checkpoint, layouts or episode counts changed")
    return entry


def qualify(args, ck, teacher, evaluate):
    """Re-evaluate both snapshots before the first PPO update. Never trust a cached pass."""
    cfg = ck["config"]
    folder = args.out / "holdout"
    # The training seed advances once per layout. Reserve a disjoint range
    # from both the distillation and planned fine-tuning schedules.
    seed = max(890001, cfg["seed"] + ck["iteration"] // cfg["layout_iters"] + 1,
               args.seed + args.until // args.layout_iters + 1)
    report = dict(student_sha256=ck["sha256"], teacher_sha256=teacher.sha256,
                  student_iteration=ck["iteration"], start_seed=seed, layouts_per_level=LAYOUTS,
                  lanes=LANES, levels=[], passed=False)
    for i, toys in enumerate(LEVELS):
        start = seed + i * LAYOUTS
        pair = []
        for student, sha in ((True, ck["sha256"]), (False, teacher.sha256)):
            trial = _settings(args, folder, toys, start, student)
            pair.append(_check(evaluate(trial), trial, sha))
        student, expert = pair
        if any(student[k] != expert[k] for k in ("gait", "frequency", "teacher_speed", "adaptive_speed")):
            raise ValueError("PPO holdout requires matching teacher and student gait")
        a, b = student["summary"], expert["summary"]
        passed = passes_final_level(a, b)
        report["levels"].append(dict(toys=toys, seed=start, student=a, teacher=b, passed=passed))
        report["passed"] = len(report["levels"]) == len(LEVELS) and passed
        tmp = folder / "qualification.json.tmp"
        tmp.write_text(json.dumps(report, allow_nan=False, indent=2))
        tmp.replace(folder / "qualification.json")
        if not passed:
            raise ValueError(f"Frozen student failed {toys}-toy full-DR holdout. See {folder}/qualification.json")
    return report
