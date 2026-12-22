"""First-traversal teacher evaluation on a single, process-local Toy layout."""

from contextlib import contextmanager
import gc
from importlib.util import find_spec
from inspect import signature
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


def _settings(ck, num_envs, device, backend, lab_graph, dr_profile, fmn_root, full_share):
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
    if task.get("toys") != record.get("toys", task.get("toys")):
        raise ValueError("Conflicting toy counts in the checkpoint")
    limit = ck.get("toy_limit_n", record.get("toy_limit_n", .5))
    if limit is None:
        raise ValueError("A contact evaluation requires a toy force threshold")
    return SimpleNamespace(
        backend=backend, lab_graph=lab_graph and backend == "isaaclab" and device.startswith("cuda"),
        device=device, num_envs=num_envs, out=None, dr_profile=profile, full_share=full_share,
        gait=task.get("gait", "trot"), limit_n=limit, waypoint_mode=ck.get("waypoint_mode", "straight"),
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
    return env, lambda: teacher.angles(env.legs, env.legs.policy_state())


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


def _collect(env, act, args, steps):
    """Snapshot terminal fields at first done, ignoring all subsequent episodes."""
    from t1.sim import DT, SUBSTEPS
    from t1.course import FINISH

    legs = env.action_manager.get_term("legs")
    rows = _snapshot(legs)
    start = legs.qpos[:, 0].clone()
    pending = torch.ones_like(start, dtype=torch.bool)
    first = torch.zeros_like(start)
    peak = torch.zeros_like(start)
    result = {}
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
        for name in (*_REASONS, "episode_unique_toys", "episode_toy_contact_s", "episode_toy_impulse_ns"):
            if name in info:
                fields[name] = info[name]
        for k, v in fields.items():
            result[k] = torch.where(stop, v, result.get(k, v))
        pending &= ~stop
        if step % 20 == 0 and not pending.any():
            break

    progress = torch.stack(history).cpu()
    values = {k: v.tolist() for k, v in result.items()}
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
            last_second_mps=float(increments[-50:].mean() / DT),
            reverse_rate=float((increments < 0).float().mean()),
        )
        row.update({k.removeprefix("episode_"): v for k, v in data.items() if k.startswith("episode_")})
    return rows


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
                       backend=args.backend, execution="fmn" if args.fmn_root else "native",
                       dr_profile=args.dr_profile, gait=args.gait, waypoint_mode=args.waypoint_mode,
                       limit_n=args.limit_n, continue_on_contact=args.continue_on_contact,
                       lab_graph_replays=env.sim.replays if lab else None)
        return rows
    finally:
        env.close()


@torch.no_grad()
def rollout(checkpoint, toys, seed, num_envs, device, lab_graph=True, *,
            dr_profile=None, steps=900, backend="auto", fmn_root=None, full_share=None):
    """Score one episode per lane on one layout, retaining the native 18 s horizon."""
    import warp as wp

    if not 1 <= steps <= 900 or num_envs <= 0:
        raise ValueError("Use positive num_envs and 1 to 900 control steps")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    args = _settings(ck, num_envs, str(device), backend, lab_graph, dr_profile, fmn_root, full_share)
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
