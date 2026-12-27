"""Waypoint Cat experiment settings and one-way transfer from the 07dbf27 course."""

import argparse
import hashlib
from pathlib import Path
import subprocess

from qyro_t1.curriculum import ContactCurriculum
from t1.gait import CAT_CLOCKS, TROT_CLOCKS, TEACHER_CLOCKS
from t1.waypoints import FAN_FOV_DEG, FINISH_LEAD_M


PARENT = "07dbf27a00f9ad1ca86ea27030eafefaa1cf7cff"
RUNNER = "cdeea275b852da4c1186197593c3164b3392ec2be3b66885b93920cee22200c0"
LAB_C_TASK = "cat-waypoint-c-dr"
LAB_TROT_TASK = "trot-waypoint-c-dr"
PRECISION_TASKS = {LAB_C_TASK: "cat-smooth", LAB_TROT_TASK: "trot-precision"}
C_EVENT_WEIGHT = 3.75
HARD_HIT_MODELS = ("gap", "closing")


def teacher_options(parser):
    parser.add_argument("--teacher-speed", type=float, choices=sorted(CAT_CLOCKS.keys() | TROT_CLOCKS.keys()),
                        help="C-DR nominal along-track speed in m/s. Adjusts the gait clock, not playback.")
    parser.add_argument("--speed-ramp-windows", type=int,
                        help="Complete this many layouts per speed before advancing one clock setting")
    parser.add_argument("--precision-weight", type=float,
                        help="Load-gated accuracy reward at touchdown (Trot C-DR 0.25, Cat 0)")
    parser.add_argument("--adaptive-speed", action=argparse.BooleanOptionalAction,
                        help="Modulate the next foothold lead and speed objective from heading and local room")
    parser.add_argument("--teacher-v2", action=argparse.BooleanOptionalAction,
                        help="Use rear assembly touchdown and swing checks for the precision teacher")
    parser.add_argument("--toy-shapes", choices=("classic", "rich", "varied", "mixed-v2"),
                        help="C-DR toy silhouettes. New runs default to rich, old eval checkpoints to classic")
    parser.add_argument("--finish-lead-m", type=float, choices=(0., FINISH_LEAD_M))
    parser.add_argument("--fan-fov-deg", type=int, choices=(60, FAN_FOV_DEG))


def configure_teacher(args, ck):
    """Separate the requested ceiling from the current, checkpointed clock."""
    saved = ck["record"] if ck else {}
    trot = args.lab_task == LAB_TROT_TASK
    fast = trot or (args.lab_task == LAB_C_TASK and (getattr(args, "teacher_speed", None) or 0.) > .5)
    defaults = dict(teacher_v2=False, teacher_speed=1. if trot else .20, speed_ramp_windows=3 if fast else 0,
                    adaptive_speed=fast, fan_fov_deg=FAN_FOV_DEG,
                    finish_lead_m=FINISH_LEAD_M,
                    toy_shapes="rich" if args.lab_task in PRECISION_TASKS and not ck else "classic")
    for key, default in defaults.items():
        value = getattr(args, key, None)
        flag = "--" + key.replace("_", "-")
        if value is not None and args.lab_task not in PRECISION_TASKS:
            raise ValueError(f"{flag} requires --lab-task {LAB_C_TASK} or {LAB_TROT_TASK}")
        previous = saved.get("teacher_speed_cap" if key == "teacher_speed" else key, default)
        if ck and value is not None and value != previous:
            raise ValueError(f"Cannot change {flag} on resume. Use --init-from.")
        setattr(args, key, previous if value is None else value)
    if (args.teacher_v2 or args.toy_shapes in ("varied", "mixed-v2")) and not trot:
        raise ValueError("V2 transfer requires trot-waypoint-c-dr")
    if args.toy_shapes == "unseen":
        raise ValueError("unseen is for evaluation only")
    args.teacher_speed_cap = args.teacher_speed
    clocks = TROT_CLOCKS if trot else CAT_CLOCKS
    if args.teacher_speed_cap not in clocks:
        raise ValueError(f"Choose --teacher-speed from {tuple(clocks)} for this task")
    if args.speed_ramp_windows < 0:
        raise ValueError("--speed-ramp-windows cannot be negative")


def speed_for_layout(start, cap, windows, elapsed_layouts, *, gait):
    """Switch only at a complete layout boundary (new replay, graph and episode clocks)."""
    clocks = tuple(TEACHER_CLOCKS[gait])
    if cap not in clocks or windows < 0 or elapsed_layouts < 0:
        raise ValueError("Invalid teacher speed ramp")
    if not windows:
        return cap
    if start not in clocks or start > cap:
        raise ValueError("Invalid teacher speed ramp")
    return clocks[min(clocks.index(start) + elapsed_layouts // windows, clocks.index(cap))]


def lab_c_settings(args):
    """Keep C comparable. Use the original Lab task for individual ablations."""
    if (args.physics_wm != "timed" or args.dr_profile != "deploy" or args.waypoint_mode != "fan"
            or args.limit_n != .5 or args.risk_feedback not in (None, "on")
            or args.event_weight not in (None, C_EVENT_WEIGHT)):
        raise ValueError(f"{args.lab_task} requires timed, deploy, fan, 0.5 N, risk on and event weight 3.75")
    args.risk_feedback = "on"
    args.event_weight = C_EVENT_WEIGHT
    if args.init_from:
        # A mature C actor was trained with a learned scan centre. A cold
        # world model still needs the full supervised warm-up.
        if args.fpm_bootstrap not in (None, 0):
            raise ValueError("C transfer uses the saved FPM from the first rollout")
        args.fpm_bootstrap = 0


def lab_c_course(ck):
    """Transfer a mature mjlab C or Lab C-DR to a new run without old gate votes."""
    record, learner = ck["record"], ck["learner"]
    mjlab = ck.get("backend", "mjlab") == "mjlab" and learner.get("physics_mode", "baseline") == "baseline"
    lab = (ck.get("backend") == "isaaclab" and ck.get("lab_task") in PRECISION_TASKS
           and learner.get("physics_mode") == "timed")
    if (not (mjlab or lab)
            or not ck.get("continue_on_contact") or ck.get("waypoint_mode") != "fan"
            or ck.get("toy_limit_n") != .5 or not ck.get("contact_curriculum")
            or record.get("reward_profile") != "stable-progress" or record.get("contact_cost_scale") != 1.
            or record.get("event_weight") != C_EVENT_WEIGHT or record.get("risk_feedback") != "on"
            or not learner.get("fpm_active") or "contact_risk" not in learner or "critic" not in learner
            or record.get("actor_lr") != 1e-5 or record.get("gait_cost_scale") != 1.):
        raise ValueError("C transfer requires a mature mjlab C or Lab C-DR checkpoint with full costs and active Risk")
    old = ContactCurriculum.restore(ck["contact_curriculum"], "progressive")
    # A checkpoint at a layout boundary already points to the next seed.
    layout = max(old.layout, record["seed"] - 2000 + 1)
    return ContactCurriculum(level=old.level, layout=layout, mode=old.mode)


def parent_source():
    """Rebuild the parent source hash including the local, private robot model."""
    root = Path(__file__).resolve().parents[1]
    source = hashlib.sha256(b"assets/t1.xml\0" + (root / "assets/t1.xml").read_bytes())
    # Reconstruct the entire archived tree. The Lab branch adds modules that
    # could never appear in the original 07dbf27 checkpoint fingerprint.
    def read_git(*args):
        return subprocess.check_output(
            ["git", "--no-replace-objects", *args], cwd=root, stderr=subprocess.DEVNULL, timeout=10,
        )
    try:
        names = read_git("ls-tree", "-r", "--name-only", "-z", PARENT, "--", "t1").decode().split("\0")
        for path in sorted(Path(name) for name in names if name.endswith(".py")):
            name = path.as_posix()
            source.update(name.encode() + b"\0" + read_git("cat-file", "blob", PARENT + ":" + name))
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Fetch the parent with git fetch origin {PARENT}") from exc
    return source.hexdigest()


def transfer(ck):
    if ck.get("runner") != RUNNER or ck.get("source") != parent_source():
        raise ValueError("Use the original 07dbf27 continuing checkpoint and matching T1 XML")
    learner, record = ck["learner"], ck["record"]
    required = {"policy", "critic", "wm", "fpm", "contact_risk"}
    if not required <= learner.keys() or not required <= learner.get("optimizers", {}).keys():
        raise ValueError("All five networks and optimizers are required")
    if (learner.get("action_contract") != "world_ik_v1" or not learner.get("fpm_active")
            or ck["task"].get("gait") != "cat-smooth" or not ck.get("continue_on_contact")
            or record.get("contact_cost_scale") != 1.0
            or ck["iteration"] <= max(ck["warmup"]["wm_only_iters"], ck["warmup"]["fpm_bootstrap"])):
        raise ValueError("A mature Waypoint Cat checkpoint with fully enabled contact costs is required")
    old = ContactCurriculum.restore(ck["contact_curriculum"], "progressive")
    if old.current()[1] != 32:
        raise ValueError("Select a checkpoint whose saved curriculum is at 32 toys")
    # Do not count the previous rollout's incomplete episodes, votes or elapsed
    # time towards the new reward. Respect a layout advance already in the file.
    layout = max(old.layout, record["seed"] - 2000 + 1)
    course = ContactCurriculum(level=old.level, layout=layout, mode=old.mode)
    segment = dict(parent=PARENT, iteration=ck["iteration"], actor_lr=record["actor_lr"],
                   prior_s=record["run_s"], source=ck["source"])
    return course, segment


def configure(args, ck):
    extending = bool(args.extend_from)
    saved = ck["record"] if ck else {}
    for key in ("deadline_weight", "hard_hit_weight", "precision_weight"):
        flag = "--" + key.replace("_", "-")
        previous = saved.get(key, .25 if not ck and key == "precision_weight" and getattr(args, "lab_task", None) == LAB_TROT_TASK else 0.)
        value = getattr(args, key, None)
        if value is None:
            value = previous
        if type(value) not in (float, int) or not 0 <= value < float("inf"):
            raise ValueError(f"Expected a finite, nonnegative {flag}")
        if value and getattr(args, "lab_task", None) not in PRECISION_TASKS:
            raise ValueError(f"{flag} requires --lab-task {LAB_C_TASK} or {LAB_TROT_TASK}")
        if ck and value != previous:
            raise ValueError(f"Use the saved {flag} on resume or --init-from for a new trial")
        setattr(args, key, value)
    if extending and not args.continue_on_contact:
        raise ValueError("--extend-from requires --continue-on-contact")
    if args.risk_feedback is None:
        args.risk_feedback = saved.get("risk_feedback", "on")
    previous = saved.get("hard_hit_model", "gap")
    model = getattr(args, "hard_hit_model", None)
    if ck and model is not None and model != previous:
        raise ValueError("Use the saved --hard-hit-model on resume or --init-from for a new trial")
    args.hard_hit_model = previous if model is None else model
    if args.hard_hit_model not in HARD_HIT_MODELS:
        raise ValueError(f"Unknown --hard-hit-model: {args.hard_hit_model}")
    if args.hard_hit_model == "closing" and (
        getattr(args, "lab_task", None) not in PRECISION_TASKS or args.risk_feedback != "on"
        or args.hard_hit_weight <= 0
    ):
        raise ValueError("--hard-hit-model closing requires C-DR, --risk-feedback on and a positive --hard-hit-weight")
    if args.event_weight is None:
        args.event_weight = 3.75 if extending else saved.get("event_weight", 2.5)
    if not 0 <= args.event_weight < float("inf"):
        raise ValueError("Expected a finite, nonnegative --event-weight")
    if extending:
        if args.event_weight <= 2.5 or args.risk_feedback != "on":
            raise ValueError("The 32-toy extension changes only event weight. Use --event-weight above 2.5")
        if (args.rollout, args.num_envs) != (saved["rollout"], saved["num_envs"]):
            raise ValueError("Match the original rollout and environment count for the extension")
    elif ck and (args.event_weight != saved.get("event_weight", 2.5)
                 or args.risk_feedback != saved.get("risk_feedback", "on")):
        raise ValueError("Use the saved risk and event settings when resuming")
