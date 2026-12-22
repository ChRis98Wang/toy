"""Waypoint Cat experiment settings and one-way transfer from the 07dbf27 course."""

import hashlib
from pathlib import Path
import subprocess

from qyro_t1.curriculum import ContactCurriculum


PARENT = "07dbf27a00f9ad1ca86ea27030eafefaa1cf7cff"
RUNNER = "cdeea275b852da4c1186197593c3164b3392ec2be3b66885b93920cee22200c0"
LAB_C_TASK = "cat-waypoint-c-dr"
C_EVENT_WEIGHT = 3.75


def lab_c_settings(args):
    """Keep C comparable. Use the original Lab task for individual ablations."""
    if (args.physics_wm != "timed" or args.dr_profile != "deploy" or args.waypoint_mode != "fan"
            or args.limit_n != .5 or args.risk_feedback not in (None, "on")
            or args.event_weight not in (None, C_EVENT_WEIGHT)):
        raise ValueError("cat-waypoint-c-dr requires timed, deploy, fan, 0.5 N, risk on and event weight 3.75")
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
    lab = (ck.get("backend") == "isaaclab" and ck.get("lab_task") == LAB_C_TASK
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
    for key in ("deadline_weight", "hard_hit_weight"):
        flag = "--" + key.replace("_", "-")
        previous = saved.get(key, 0.)
        value = getattr(args, key, None)
        if value is None:
            value = previous
        if type(value) not in (float, int) or not 0 <= value < float("inf"):
            raise ValueError(f"Expected a finite, nonnegative {flag}")
        if value and getattr(args, "lab_task", None) != LAB_C_TASK:
            raise ValueError(f"{flag} requires --lab-task {LAB_C_TASK}")
        if ck and value != previous:
            raise ValueError(f"Use the saved {flag} on resume or --init-from for a new trial")
        setattr(args, key, value)
    if extending and not args.continue_on_contact:
        raise ValueError("--extend-from requires --continue-on-contact")
    if args.risk_feedback is None:
        args.risk_feedback = saved.get("risk_feedback", "on")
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
