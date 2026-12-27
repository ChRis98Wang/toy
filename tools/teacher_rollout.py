"""First-traversal teacher evaluation on a single, process-local Toy layout."""

from contextlib import contextmanager
import gc
from importlib.util import find_spec
from inspect import signature
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


def _settings(ck, num_envs, device, backend, lab_graph, dr_profile, fmn_root, full_share,
              *, episode_seconds=18, finish_lead_m=.15, fan_fov_deg=112, toy_shapes=None, contact_cone=None, teacher_v2=None):
    from t1.domain import EVAL_PROFILES, check_checkpoint

    if ck.get("format") != "qyro_t1_tgi_v1":
        raise ValueError("Expected a Toy qyro_t1_tgi_v1 checkpoint")
    task, record = ck["task"], ck.get("record", {})
    trained = (ck.get("domain") or {}).get("profile", record.get("dr_profile", "off"))
    check_checkpoint(ck, trained)
    profile = trained if dr_profile is None else dr_profile
    if profile not in EVAL_PROFILES:
        raise ValueError(f"Unsupported evaluation DR profile {profile}")
    if full_share is not None and (profile != "deploy" or not 0 <= full_share <= 1):
        raise ValueError("full_share requires deploy DR and a probability in [0, 1]")
    if backend == "auto":
        has_lab = find_spec("qyro_t1.lab_env") is not None
        backend = "isaaclab" if fmn_root else ck.get("backend", "isaaclab" if has_lab else "mjlab")
    if backend == "lab":
        backend = "isaaclab"
    if backend not in ("isaaclab", "mjlab"):
        raise ValueError(f"Unknown teacher backend {backend}")
    if fmn_root and (backend != "isaaclab" or profile != "deploy"):
        raise ValueError("The FMN distillation path requires Isaac Lab and deploy DR")
    if contact_cone is not None and backend != "isaaclab":
        raise ValueError("--contact-cone requires the Isaac Lab backend")
    if contact_cone is None:
        contact_cone = record.get("contact_cone", "pyramidal")
    if contact_cone not in ("elliptic", "pyramidal"):
        raise ValueError(f"Unsupported contact cone {contact_cone!r}")
    if backend == "mjlab" and contact_cone != "pyramidal":
        raise ValueError("Elliptic checkpoints require the Isaac Lab backend")
    if toy_shapes is None:
        toy_shapes = record.get("toy_shapes", "classic")
    if teacher_v2 is None:
        teacher_v2 = record.get("teacher_v2", False)
    if type(teacher_v2) is not bool:
        raise ValueError("Invalid teacher_v2 flag")
    if (teacher_v2 or toy_shapes in ("varied", "mixed-v2", "unseen")) and (
            fmn_root or backend != "isaaclab" or task.get("gait") != "trot-precision"):
        raise ValueError("V2 requires native Isaac Lab Trot Precision, without the legacy FMN adapter")
    if toy_shapes not in ("classic", "rich", "varied", "mixed-v2", "unseen"):
        raise ValueError(f"Unsupported toy shapes {toy_shapes!r}")
    if backend == "mjlab" and toy_shapes != "classic":
        raise ValueError("Rich toy shapes require the Isaac Lab backend")
    if task.get("toys") != record.get("toys", task.get("toys")):
        raise ValueError("Conflicting toy counts in the checkpoint")
    gait = task.get("gait", "trot")
    if gait == "trot-precision" and task.get("speed") is None:
        raise ValueError("A trot-precision checkpoint must specify the trained speed")
    teacher_speed = task.get("speed", .20) if gait in ("cat-smooth", "trot-precision") else None
    lab_task = ck.get("lab_task", record.get("lab_task"))
    if gait == "trot-precision" and lab_task is None:
        lab_task = "trot-waypoint-c-dr"
    limit = ck.get("toy_limit_n", record.get("toy_limit_n", .5))
    if limit is None:
        raise ValueError("A contact evaluation requires a toy force threshold")
    return SimpleNamespace(
        backend=backend, lab_graph=lab_graph and backend == "isaaclab" and device.startswith("cuda"),
        device=device, num_envs=num_envs, out=None, dr_profile=profile, full_share=full_share,
        teacher_speed=teacher_speed, adaptive_speed=record.get("adaptive_speed", False), lab_task=lab_task,
        episode_seconds=episode_seconds, toy_shapes=toy_shapes, contact_cone=contact_cone, teacher_v2=teacher_v2,
        finish_lead_m=finish_lead_m, fan_fov_deg=fan_fov_deg,
        gait=gait, limit_n=limit, waypoint_mode=ck.get("waypoint_mode", "straight"),
        continue_on_contact=ck.get("continue_on_contact", record.get("continue_on_contact", False)),
        eval=True, eval_teacher=True, fmn_root=fmn_root,
    )


@contextmanager
def _domain_mix(share):
    """One scene per worker. Restore the deploy sampler even on a failed reset."""
    from t1 import dynamics

    previous = dynamics.WEAK_SHARE
    try:
        if share is not None:
            dynamics.WEAK_SHARE = 1. - share
        yield
    finally:
        dynamics.WEAK_SHARE = previous


def _mjlab_env(args, toys, seed):
    from mjlab.envs import ManagerBasedRlEnv
    from qyro_t1.registry import env_cfg

    options = dict(seed=seed, toys=toys, dr_profile=args.dr_profile,
                   waypoint_mode=args.waypoint_mode, limit_n=args.limit_n)
    params = signature(env_cfg).parameters
    if "gait" in params:
        options["gait"] = args.gait
    if "continue_on_contact" in params:
        options["continue_on_contact"] = args.continue_on_contact
    elif args.continue_on_contact:
        raise ValueError("This branch supports strict first-contact checkpoints only")
    if "collect_only" in params:
        options["collect_only"] = True
    # play=True pairs every lane to a single draw. Evaluate independent
    # episodes on this layout, all from the start line, without mixed spawns.
    cfg = env_cfg(play=False, **options)
    cfg.scene.num_envs = args.num_envs
    cfg.actions["legs"].mixed_start = False
    return ManagerBasedRlEnv(cfg, device=args.device)


def _native_actor(ck, args, legs):
    from t1.learner import Learner
    from t1.task import Task

    task, saved = legs.task, ck["task"]
    if (ck["wheel_kd"] != legs.kd or saved.get("gait", "trot") != legs.settings.get("gait", "trot")
            or any(saved[k] != legs.settings[k] for k in ("frequency", "speed", "lift", "duty"))):
        raise ValueError("Teacher gait or damping differs from this branch")
    record = ck.get("record", {})
    task.reward_profile = record.get("reward_profile", task.reward_profile)
    # The original Trot registry evaluates legacy 5x5 policies with a separate
    # actor task while retaining its 9x9 scene and terminal scoring.
    width = ck["learner"]["policy"]["extra_norm.mean"].numel()
    if width in (100, 116) and getattr(task, "precision", False):
        task = Task(args.device, **dict(legs.settings, precision=False),
                    dr_profile=args.dr_profile, waypoint_mode=args.waypoint_mode)
    agent = Learner(task, args.device, ck["hidden"])
    kwargs = {"inference": True} if "inference" in signature(agent.load_state_dict).parameters else {}
    agent.load_state_dict(ck["learner"], **kwargs)
    agent.policy.eval()
    agent.fpm.eval()
    # Lab builds no default learner. Some branches read its risk mode during
    # step(). mjlab already owns a separate observation adapter.
    if args.backend == "isaaclab":
        legs.agent = agent

    def act():
        return agent.act(legs.policy_state(), legs.prev, legs.phase, legs.held,
                         route=legs.route, remaining=legs.remaining, noise_std=0.)

    return act


def _fmn_scene(args, checkpoint, seed, toys):
    # Optional parity check for the distillation command, joint limits, history
    # and home-initialised delay line. The native path has no FMN dependency.
    root = Path(args.fmn_root).resolve()
    if not (root / "forget_me_not/t1/distill_env.py").is_file():
        raise ValueError("fmn_root must point to the FMN Toy distillation checkout")
    sys.path.insert(0, str(root))
    try:
        from forget_me_not.t1 import distill_env, distill_teacher
    finally:
        sys.path.pop(0)
    if not Path(distill_env.__file__).resolve().is_relative_to(root):
        raise RuntimeError("An unexpected FMN checkout is already imported")
    teacher = distill_teacher.load_teacher(checkpoint)
    torch.manual_seed(seed)
    env = distill_env.scene(args, seed, toys, teacher)
    if not hasattr(env.legs, "foot_observer"):
        env.close()
        raise ValueError("Update FMN to collect pre-reset teacher landing statistics")
    env.legs.foot_observer = _FootObserver(env.legs)
    return env, lambda: teacher.angles(env.legs, env.legs.policy_state())


class _FootObserver:
    """Score FMN transitions before reset. No writes to policy history or motor state."""

    def __init__(self, legs):
        self.contact = legs.contact.clone()
        self.previous = legs.prev

    def __call__(self, legs, after, forces, foot_hits):
        from t1.sim import SUBSTEPS

        # The Lab contact decoder samples wheel sectors on every physics tick.
        # Reuse that support rule and the real held plan, not a target re-picked
        # from the post-landing pose. Only the first episode of each lane counts.
        contact, _ = legs.wheel_labels.finish_step(forces, SUBSTEPS)
        _, _, _, info = legs.task.reward(
            legs.before, after, legs.prev, self.previous, legs.phase, self.contact, contact,
            decision=legs.held, route=legs.route,
        )
        self.contact, self.previous = contact, legs.prev
        return dict(foot_x=legs.task.feet(after)[..., 0], foot_toy=foot_hits,
                    **{k: info[k] for k in ("touchdown", "target_valid", "unsafe", "error",
                                            "landing_overlap", "stance_slip_mps")})


def _foot_step(legs, transition, info):
    """Per-lane statistics on real support transitions, matching t1.train.statistics."""
    if "touchdown" not in info:
        return {}
    from t1.course import START, FINISH

    x = info["foot_x"] if "foot_x" in info else legs.task.feet(transition["next_s"])[..., 0]
    landed = info["touchdown"] & (x >= START) & (x <= FINISH)
    active = torch.ones_like(landed[..., 0])
    if "numeric_reset" in info:
        active = ~info["numeric_reset"]
        landed = landed & active[..., None]
    valid = landed & info["target_valid"]
    precise = valid & ~info["foot_toy"] & ~info["unsafe"] & (info["error"] <= .05)
    # Keep FL / FR / RL / RR separate until the first episode of each lane ends.
    stats = dict(field_landings=landed.long(), field_valid_landings=valid.long(),
                 field_precise=precise.long(),
                 field_precise_1cm=(precise & (info["error"] <= .01)).long(),
                 field_toy_landings=(landed & info["foot_toy"]).long(),
                 field_error_sum_cm=100 * info["error"].masked_fill(~valid, 0.))
    if "landing_overlap" in info:
        stats["field_landing_overlaps"] = (landed & info["landing_overlap"]).long()
    if "stance_slip_mps" in info:
        stats.update(stance_slip_sum_mps=info["stance_slip_mps"].masked_fill(~active, 0.),
                     stance_slip_steps=active.long())
    return stats


def _snapshot(legs):
    """Freeze measured DR and route values before any lane can auto-reset."""
    d, f = legs.dynamics, legs.feedback
    n = len(legs.phase)
    info = dict(phase=legs.phase.tolist(), start_x_m=legs.qpos[:, 0].tolist(),
                dr_full=[None] * n, friction=[None] * n, cmd_delay_ms=[0] * n,
                feedback_delay_ms=[0] * n)
    if d is not None:
        info["friction"] = d.sim.model.geom_friction[:, d.floor, 0].tolist()
    if f is not None:
        info.update(dr_full=d.intensity.eq(1.).tolist(), cmd_delay_ms=(4 * f.cmd_ticks).tolist(),
                    feedback_delay_ms=(20 * f.obs_ticks).tolist())
    if legs.route is not None:
        info["first_waypoint_xy_yaw"] = legs.route[:, :3].tolist()
    return [{k: v[i] for k, v in info.items()} for i in range(n)]


_REASONS = ("numeric_reset", "toy_termination", "target_blocked", "fall", "outside", "goal", "timeout")
_NAMES = {"numeric_reset": "fault", "toy_termination": "collision"}


def _sustained_peak(increments, dt):
    """Peak measured X speed over a complete half second, never an instantaneous spike."""
    width = round(.5 / dt)
    if increments.numel() < width:
        return None
    return float(increments.unfold(0, width, 1).sum(-1).max() / (width * dt))


def _collect(env, act, args, steps):
    """Snapshot terminal fields at first done, ignoring all subsequent episodes."""
    from t1.sim import DT, SUBSTEPS
    from t1.course import FINISH
    from .eval_teacher import FEET, FIELD_COUNTERS, foot_metrics

    legs = env.action_manager.get_term("legs")
    rows = _snapshot(legs)
    # Native Lab continuing scenes capture all five substeps. Other backends
    # do not necessarily distinguish the housing from the shank.
    assembly = None
    if (getattr(args, "backend", None) == "isaaclab" and not getattr(args, "fmn_root", None)
            and args.continue_on_contact and getattr(legs, "fast_contacts", None) is not None):
        assembly = legs.fast_contacts.begin_assembly_eval(legs.model)
    start = legs.qpos[:, 0].clone()
    pending = torch.ones_like(start, dtype=torch.bool)
    first = torch.zeros_like(start)
    peak = torch.zeros_like(start)
    result = {}
    foot = {}
    history = []
    for step in range(1, steps + 1):
        env.step(act())
        transition, info = legs.transition, legs.info
        # Read *only* the pre-reset transition, even on the final simulator tick.
        if args.continue_on_contact:
            dx = info["episode_dx_m"]
            events = info["episode_toy_events"]
            peak = info["episode_peak_toy_force_n"]
        else:
            dx = transition["next_s"][0][:, 0] - start
            events = info["toy_termination"].long()
            peak = torch.maximum(peak, info["peak_toy_force_n"])
        history.append(dx.clone())
        if "first_toy_substep" in info:
            t = (step - 1 + info["first_toy_substep"] / SUBSTEPS) * DT
        else:
            # FMN exposes debounced events at the 20 ms interval boundary.
            t = step * DT
        first = torch.where((first == 0) & (events > 0), t, first)
        stop = pending & (transition["done"] | (step == steps))
        fields = dict(steps=torch.full_like(events, step), dx_m=dx, toy_events=events,
                      peak_force_n=peak, first_time_s=first)
        if assembly is not None:
            fields["episode_wheel_assembly_peak_n"] = assembly
        for name, value in _foot_step(legs, transition, info).items():
            keep = pending[:, None] if value.ndim == 2 else pending
            foot[name] = foot.get(name, 0) + value.masked_fill(~keep, 0)
        for name in (*_REASONS, "episode_unique_toys", "episode_toy_contact_s", "episode_toy_impulse_ns"):
            if name in info:
                fields[name] = info[name]
        for k, v in fields.items():
            result[k] = torch.where(stop, v, result.get(k, v))
        pending &= ~stop
        if step % 20 == 0 and not pending.any():
            break

    progress = torch.stack(history).cpu()
    values = {k: v.tolist() for k, v in {**result, **foot}.items()}
    for lane, row in enumerate(rows):
        data = {k: v[lane] for k, v in values.items()}
        reason = next((k for k in _REASONS if data.get(k, False)), "truncated")
        if reason == "truncated" and data["steps"] >= env.max_episode_length:
            raise RuntimeError("No terminal reason at the episode deadline")
        goal = reason == "goal"
        events = data["toy_events"]
        duration = data["steps"] * DT
        curve = progress[:data["steps"], lane]
        increments = torch.diff(curve, prepend=curve.new_zeros(1))
        x = row["start_x_m"] + data["dx_m"]
        row.update(
            lane=lane, steps=int(data["steps"]), seconds=duration,
            reason=_NAMES.get(reason, reason), goal=goal,
            clean_goal=goal and events == 0, gentle_goal=goal and events <= 2 and data["peak_force_n"] <= 60.,
            toy_events=int(events), peak_force_n=data["peak_force_n"], first_time_s=data["first_time_s"] or None,
            x_m=x, dx_m=data["dx_m"], goal_x_m=FINISH + .22,
            remaining_m=max(0., FINISH + .22 - x), net_forward_mps=data["dx_m"] / duration,
            peak_forward_500ms_mps=_sustained_peak(increments, DT),
            last_second_mps=float(increments[-50:].mean() / DT),
            reverse_rate=float((increments < 0).float().mean()),
        )
        row.update({k.removeprefix("episode_"): v for k, v in data.items() if k.startswith("episode_")})
        counters = {k: data[k] for k in FIELD_COUNTERS if k in data}
        row["per_foot"] = {
            name: foot_metrics([{k: counts[i] for k, counts in counters.items()}], include_slip=False)
            for i, name in enumerate(FEET)
        }
        data.update({k: sum(counts) for k, counts in counters.items()})
        row.update(foot_metrics([data]))
    return rows


def _check_protocol(env, args):
    """Fail fast if an older checkout silently ignores evaluation controls."""
    legs = env.action_manager.get_term("legs")
    if env.max_episode_length != args.episode_seconds * 50:
        raise ValueError("Simulator and evaluation disagree on episode_seconds")
    # Older Toy Lab builds only supported a pyramidal cone. Do not let a
    # stale FMN adapter silently turn an elliptic evaluation into that run.
    cone = getattr(args, "contact_cone", "pyramidal")
    if getattr(env, "contact_cone", "pyramidal") != cone:
        raise ValueError("Simulator and evaluation disagree on contact cone. Update Toy and FMN.")
    if getattr(args, "backend", None) == "isaaclab":
        import mujoco
        expected = {"elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
                    "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL}[cone]
        if any(int(m.opt.cone) != int(expected) for m in (env.sim.mj_model, env.sim.wp_model)):
            raise ValueError("Lab contact cone does not match the MuJoCo and Warp models")
    if getattr(legs.task, "teacher_v2", False) != getattr(args, "teacher_v2", False):
        raise ValueError("Simulator and evaluation disagree on V2 planner")
    if getattr(legs.task, "toy_shapes", "classic") != args.toy_shapes:
        raise ValueError("Simulator and evaluation disagree on toy shapes. Update Toy and FMN.")
    if getattr(legs.task, "adaptive_speed", False) != args.adaptive_speed:
        raise ValueError("Simulator and evaluation disagree on adaptive speed. Update Toy and FMN.")
    if (getattr(legs.task, "finish_lead_m", None) != args.finish_lead_m
            or getattr(legs.task, "fan_fov_deg", None) != args.fan_fov_deg
            or (args.teacher_speed is not None and legs.task.gait.speed != args.teacher_speed)):
        raise ValueError("Simulator and evaluation disagree on waypoint or teacher speed. Update Toy and FMN.")


def _run(args, ck, checkpoint, toys, seed, steps):
    import warp as wp

    lab = args.backend == "isaaclab"
    if args.fmn_root:
        env, act = _fmn_scene(args, checkpoint, seed, toys)
    elif lab:
        from qyro_t1.lab_env import LabEnv
        env = LabEnv(args, seed, toys, warming=False)
    else:
        env = _mjlab_env(args, toys, seed)
    try:
        _check_protocol(env, args)
        if not args.fmn_root:
            legs = env.action_manager.get_term("legs")
            legs.spawns = None
            act = _native_actor(ck, args, legs)
            # Model initialisation consumes RNG. Align reset phases across
            # checkpoints and layouts, independently of hidden layer sizes.
            torch.manual_seed(seed)
            env.reset()
        if hasattr(env, "begin_rollout"):
            env.begin_rollout(1)
        with wp.ScopedDevice(args.device if lab else env.sim.wp_device):
            rows = _collect(env, act, args, steps)
        if args.lab_graph:
            sim = env.sim
            if sim.replays != max(0, sim.ticks - sim.graph_warmup_ticks):
                raise RuntimeError("Incomplete Lab physics graph replay")
        for row in rows:
            row.update(seed=seed, toys=toys, iteration=ck["iteration"], trained_toys=ck["task"].get("toys"),
                       backend=args.backend, lab_task=args.lab_task, execution="fmn" if args.fmn_root else "native",
                       contact_cone=args.contact_cone,
                       trained_contact_cone=ck.get("record", {}).get("contact_cone", "pyramidal"),
                       adaptive_speed=args.adaptive_speed, teacher_v2=args.teacher_v2,
                       dr_profile=args.dr_profile, gait=args.gait, waypoint_mode=args.waypoint_mode,
                       teacher_speed=ck["task"].get("speed", .20), episode_seconds=args.episode_seconds,
                       finish_lead_m=args.finish_lead_m, fan_fov_deg=args.fan_fov_deg, toy_shapes=args.toy_shapes,
                       limit_n=args.limit_n, continue_on_contact=args.continue_on_contact,
                       lab_graph_replays=env.sim.replays if lab else None)
        return rows
    finally:
        env.close()


@torch.no_grad()
def rollout(checkpoint, toys, seed, num_envs, device, lab_graph=True, *,
            dr_profile=None, steps=None, backend="auto", fmn_root=None, full_share=None,
            episode_seconds=18, finish_lead_m=.15, fan_fov_deg=112, toy_shapes=None, contact_cone=None, teacher_v2=None):
    """Score the first episode per lane. A smoke budget never changes the policy clock."""
    import warp as wp
    from .eval_teacher import step_budget

    if num_envs <= 0:
        raise ValueError("Use positive num_envs")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    args = _settings(ck, num_envs, str(device), backend, lab_graph, dr_profile, fmn_root, full_share,
                     episode_seconds=episode_seconds, finish_lead_m=finish_lead_m, fan_fov_deg=fan_fov_deg,
                     toy_shapes=toy_shapes, contact_cone=contact_cone, teacher_v2=teacher_v2)
    steps = step_budget(episode_seconds, finish_lead_m, fan_fov_deg, steps, args.backend)
    wp.init()
    torch.manual_seed(seed)
    with _domain_mix(full_share):
        if args.backend != "isaaclab" or not args.device.startswith("cuda"):
            return _run(args, ck, checkpoint, toys, seed, steps)
        with torch.cuda.device(args.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
                rows = _run(args, ck, checkpoint, toys, seed, steps)
                stream.synchronize()
                gc.collect()
                from qyro_t1 import lab_env
                if hasattr(lab_env, "_release_cuda_pools"):
                    lab_env._release_cuda_pools(args.device)
                return rows
