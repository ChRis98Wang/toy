"""Single-command and multistep interventions in a forked Toy training scene.

Offline simulation only. This tool never enters play, qualification or student
evaluation. Perturbations precede the normal actuator delay. The checkpoint
chooses the one-tick protocol or ten ticks of closed-loop innovations.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from . import distill, multi_action, multi_validation
from .action_risk_validation import PROTOCOL, DT_S, HORIZON_TICKS


@dataclass(frozen=True)
class _Tape:
    initial_mean: torch.Tensor
    noise: torch.Tensor
    std: float


def _read_student(stream, tick):
    """Tap the normalized memory and direct mean for a single student tick."""
    legs, model = stream.env.legs, stream.model
    if (stream.teacher is not None or stream.ppo is not None or model.training
            or legs.student_only or stream._student_commands is not None):
        raise RuntimeError("Intervention requires the separate frozen simulation diagnostic")
    # _sample_action may call the motor and forecast in blocks of 128.
    memory, means = [], []
    with (model.future_risk.register_forward_pre_hook(
            lambda module, inputs: memory.append(inputs[0])),
          model.actor.module.register_forward_hook(
            lambda module, inputs, output: means.append(output))):
        nominal, obs = stream._student(legs, legs.policy_state(), tick)
    context, mean = torch.cat(memory), torch.cat(means)
    if (len(context) != len(nominal) or not torch.equal(nominal, model.decode(mean))
            or not torch.isfinite(mean).all()):
        raise RuntimeError("Intervention tap differs from the direct motor output")
    return context, mean, nominal, obs


@torch.no_grad()
def _proposals(stream, head, std, tick):
    model = stream.model
    context, mean, nominal, obs = _read_student(stream, tick)
    from .action_risk import intervention, tracking_gap

    # No action was issued in this episode when the previous command is the
    # reset placeholder. Freeze this mask and the sensed gap before any arm.
    usable = ~stream.reset
    gap = tracking_gap(model, obs["proprio"])
    if gap.shape != usable.shape or not (torch.isfinite(gap) & (gap >= 0.)).all():
        raise RuntimeError("Invalid pre-command tracking gap")
    anchor, targets = dict(tracking_gap_rad=gap.cpu()), {}
    if isinstance(head, multi_action.SequenceRisk):
        tapes, scores, eligible = multi_action.intervention(
            head, model, context, obs["proprio"], obs["command"], mean, std)
        if (set(tapes) != set(multi_validation.ARMS) or tapes["nominal"].count_nonzero()
                or not all(torch.isfinite(x).all() for x in (*tapes.values(), *scores.values()))):
            raise RuntimeError("Invalid multistep proposal")
        # Select before physics. Do not select again based on future tracking,
        # actuator saturation, survival or whether the interventions mattered.
        usable &= eligible
        anchor.update({k: v.cpu() for k, v in scores.items()}, usable=usable.cpu())
        for arm, noise in tapes.items():
            targets[arm] = _Tape(mean, noise.masked_fill(~usable[:, None, None], 0.), std)
        return anchor, targets
    for prefix, radius in (("", 1.), ("half_", .5)):
        minus, plus, eligible, low, high = intervention(
            head, model, context, obs["proprio"], obs["command"], mean, std, radius=radius)
        a, b = model.decode(minus), model.decode(plus)
        if (not torch.isfinite(torch.cat((a, b, low[:, None], high[:, None]), -1)).all()
                or not (((low >= 0.) & (high <= 1.) & (low < high)) | ~eligible).all()):
            raise RuntimeError("Invalid intervention or risk order")
        usable &= eligible & (a != b).any(-1)
        for arm, target, prob in (("minus", a, low), ("plus", b, high)):
            targets[prefix + arm] = target
            anchor[prefix + arm + "_prob"] = prob.cpu()
    anchor["usable"] = usable.cpu()
    return anchor, {k: torch.where(usable[:, None], v, nominal) for k, v in targets.items()}


def _integration(sim):
    """Include solver warm start, controls, applied forces and time."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    width = mujoco.mj_stateSize(sim.mj_model, mujoco.mjtState.mjSTATE_INTEGRATION)
    data = wp.zeros((sim.num_envs, width), dtype=float, device=sim.wp_data.qpos.device)
    mjw.get_state(sim.wp_model, sim.wp_data, data, mjw.State.INTEGRATION)
    return data


class _Fork:
    """One-use checkpoint immediately after sensing, before command latency.

    Reset is deferred after the fork. Physical model fields, per-episode DR,
    optical calibration, fan, and reset-only random streams stay fixed. No
    second rollout prefix can drift away from the first in GPU arithmetic.
    """

    def __init__(self, stream):
        env, legs, cam = stream.env, stream.env.legs, stream.camera
        self.sim = env.sim
        self.physics = _integration(env.sim)
        self.fields = {k: v.clone() for k, v in vars(env.sim.model).items()}
        self.tensors, self.arrays, self.other = [], [], []

        def save(owner, *names):
            for name in names:
                value = getattr(owner, name)
                if isinstance(value, torch.Tensor):
                    self.tensors.append((owner, name, value.clone()))
                elif isinstance(value, np.ndarray):
                    self.arrays.append((owner, name, value.copy()))
                elif isinstance(value, tuple):
                    self.other.append((owner, name, tuple(x.clone() for x in value)))
                elif value is None or type(value) in (int, bool):
                    self.other.append((owner, name, value))
                else:
                    raise TypeError(f"Unknown fork state {name}")

        save(env, "tick", "episode_length_buf")
        save(legs, "phase", "route", "_observed", "did_reset")
        save(legs.dynamics, "tick", "start", "period", "pulse")
        save(legs.feedback, "previous_target", "age", "previous", "sensed", "cmd_ticks", "obs_ticks")
        save(legs.sensor_history, "history", "valid", "pending")
        save(legs.episodes, *(k for k, v in vars(legs.episodes).items() if torch.is_tensor(v)))
        save(stream, "state", "previous_pose", "previous_q", "reset")
        save(stream.navigation, "tick", "stamp", "history", "held", "preview")
        save(cam, "ticks", "_stamp", "image", "poses", "_speeds", "depth_age_s")
        save(cam.visual, "steps", "previous")
        save(cam.stress, "holes")
        generators = [stream.navigation.rng, legs.feedback._noise_rng, legs.sensor_history.rng,
                      cam.stress.noise, torch.default_generator]
        if stream.state.is_cuda:
            generators.append(torch.cuda.default_generators[stream.state.device.index])
        self.rng = [(g, g.get_state()) for g in generators]

    def rewind(self):
        import mujoco_warp as mjw
        import warp as wp
        sim = self.sim
        mjw.set_state(sim.wp_model, sim.wp_data, self.physics, mjw.State.INTEGRATION)
        if not torch.equal(wp.to_torch(_integration(sim)), wp.to_torch(self.physics)):
            raise RuntimeError("Solver state did not rewind exactly")
        for name, expected in self.fields.items():
            if not torch.equal(getattr(sim.model, name), expected):
                raise RuntimeError(f"Physical DR changed at {name}")
        for owner, key, value in self.tensors:
            # Maintain all fixed addresses held by Warp and graph replays.
            getattr(owner, key).copy_(value)
        for owner, key, value in self.arrays:
            np.copyto(getattr(owner, key), value)
        for owner, key, value in self.other:
            setattr(owner, key, value)
        for generator, state in self.rng:
            generator.set_state(state)


def _outcome(window, *, multistep=False, initial=None):
    """Retain the first terminal transition. Never score a reset or dead lane."""
    if len(window) != (multi_validation.HORIZON_TICKS if multistep else HORIZON_TICKS):
        raise ValueError("Incomplete intervention horizon")
    done, failed, dx, peak, *rest = (torch.stack(xs) for xs in zip(*window, strict=True))
    alive = done.long().cumsum(0) == done.long()
    if (peak.shape != ((*done.shape, 4) if multistep else done.shape)
            or not ((peak >= 0.) & torch.isfinite(peak)).all() or not torch.isfinite(dx).all()):
        raise RuntimeError("Invalid physical observation")
    extra = {}
    if multistep:
        surface, limb = rest
        if (initial is None or initial.shape != peak.shape[1:]
                or surface.shape != peak.shape or limb.shape != peak.shape
                or not (torch.isfinite(initial) & (initial >= 0.)).all()
                or not (torch.isfinite(surface) & torch.isfinite(limb)
                        & (surface >= peak) & (limb >= peak)).all()):
            raise RuntimeError("Invalid physical surface or limb observation")
        # A first new support edge is distinct from an ongoing toy contact.
        # A later toy touch cannot retrospectively turn a floor landing into one.
        support = torch.cat((initial.unsqueeze(0), surface)) > multi_validation.SOLE_N
        rise = support[1:] & ~support[:-1] & alive[..., None]
        first = rise & (rise.long().cumsum(0) == 1)
        extra["landed"] = first.any(0).tolist()
        extra["landed_toy"] = (first & (peak > multi_validation.SOLE_N)).any(0).tolist()
        extra["limb_peak"] = limb.masked_fill(~alive[..., None], 0.).amax((0, 2)).tolist()
        extra["leg_peak"] = peak.masked_fill(~alive[..., None], 0.).amax(0).tolist()
        peak = peak.amax(-1)
    return dict(**extra, peak=peak.masked_fill(~alive, 0.).amax(0).tolist(),
                failed=(failed & alive).any(0).tolist(),
                progress=dx.masked_fill(~alive, 0.).sum(0).tolist())


def _check_repeat(first, replay):
    """Reject an entire layout if identical commands can change the verdict."""
    if "leg_peak" in first:
        def changed(a, b):
            return any((a > cut) != (b > cut) for cut in (multi_validation.SOLE_N, multi_validation.HARD_N))

        if any(first[key] != replay[key] for key in ("landed", "landed_toy")):
            raise RuntimeError("Identical command replay changed a first landing")
        if any(changed(a, b) for a, b in zip(first["limb_peak"], replay["limb_peak"], strict=True)):
            raise RuntimeError("Identical command replay changed a limb verdict")
        for left, right in zip(first["leg_peak"], replay["leg_peak"], strict=True):
            if any(changed(a, b) for a, b in zip(left, right, strict=True)):
                raise RuntimeError("Identical command replay changed a leg verdict")
    for a, b, f, g, x, y in zip(first["peak"], replay["peak"], first["failed"],
                                replay["failed"], first["progress"], replay["progress"], strict=True):
        if ((a > 60.) != (b > 60.) or f != g or abs(x - y) > .0001):
            raise RuntimeError("Identical command replay changed a verdict or progress by over 0.1 mm")


def _defer_reset(mask=None, *, ids=None):
    # A terminal lane cannot influence its neighbours' RNG by drawing a new
    # episode mid-window. Continue simulating it, discard all post-terminal
    # measurements, and rewind or destroy this scene at the horizon.
    if mask is None or ids is None:
        raise RuntimeError("Unexpected manual reset inside intervention window")


@torch.no_grad()
def _measure(stream, target, tick, *, initial=None):
    env, legs = stream.env, stream.env.legs
    window = []
    multi = isinstance(target, _Tape)
    for i in range(multi_validation.HORIZON_TICKS if multi else HORIZON_TICKS):
        if not i or multi:
            # The anchor observation was consumed exactly once in _proposals.
            # Mirror Stream._step for this one teacher-free transition.
            # Subsequent actions use each arm's own sensor feedback. Only
            # the standardized perturbations are fixed at the anchor.
            command = target
            if multi:
                mean = target.initial_mean if not i else _read_student(stream, tick + i)[1]
                command = stream.model.decode(mean + target.std * target.noise[:, i])
                if not torch.isfinite(command).all():
                    raise RuntimeError("Non-finite physical command")
            env.step(command)
            stream.previous_q = legs.target
            stream.reset = legs.transition["done"]
        else:
            stream._step(tick + i, None)
        if env.numeric_resets or legs.did_reset:
            raise RuntimeError("Fault or unexpected reset inside physical intervention")
        info = legs.info
        limb = info["leg_toy_peak_n"]
        forces = (info["sole_toy_peak_n"].clone(), info["sole_surface_peak_n"].clone(),
                  limb.clone()) if multi else (limb.amax(-1),)
        window.append((stream.reset.clone(), info["fall"] | info["outside"] | info["timeout"],
                       info["step_dx_m"].clone(), *forces))
    return _outcome(window, multistep=multi, initial=initial)


def _measure_pairs(stream, targets, clock):
    # Take a fresh snapshot before each rollout. Some restored history
    # tensors are mutated in-place. A/A uses unmodified student feedback
    # whenever available, or the original minus arm for old checkpoints.
    outcomes = {}
    arms = multi_validation.ARMS if "nominal" in targets else ("minus", "plus", "half_minus", "half_plus")
    # legs.info is overwritten by the first arm, unlike the physics buffers.
    initial = stream.env.legs.info["sole_surface_peak_n"].clone() if "nominal" in targets else None
    for arm in (arms[0], *arms):
        fork = _Fork(stream)
        result = _measure(stream, targets[arm], clock, initial=initial)
        if arm in outcomes:
            _check_repeat(outcomes[arm], result)
        else:
            outcomes[arm] = result
        fork.rewind()
        del fork
    return outcomes


@torch.no_grad()
def _run_layout(args, model, head, std, seed, tick):
    from .distill_env import scene
    from .distill_rollout import Stream
    from .vision_dr import V25_RAMP_STEPS

    torch.manual_seed(seed)
    env = scene(args, seed, args.toys, None)
    try:
        if env.step_dt != DT_S or env.legs.student_only:
            raise RuntimeError("Expected Toy training simulation at 50 Hz")
        env.full_probability = 1.
        env.reset()
        env.begin_rollout(1)
        env.legs.collect_leg_peaks = True
        distill._model_limits(model, env.legs)
        stream = Stream(env, None, model, seed, args.vision_dr, vision_seed_mode=args.vision_seed_mode,
                        heavy_probability=1.)
        for t in range(tick):
            stream._step(V25_RAMP_STEPS + t, None)
        if env.numeric_resets:
            raise RuntimeError(f"Numerical fault in layout {seed} before intervention")
        clock = V25_RAMP_STEPS + tick
        anchor, targets = _proposals(stream, head, std, clock)
        visual = stream.camera.visual
        if (not (env.legs.dynamics.intensity == 1.).all() or not visual.enhanced
                or not (visual.params["strength"] == 1.).all()):
            raise RuntimeError("Expected full-strength physics and V25")
        env.reset = _defer_reset
        outcomes = _measure_pairs(stream, targets, clock)
        distill._verify_graph(env, args.lab_graph)
        return anchor, outcomes
    finally:
        distill._close(env)


def _rows(args, sha, seed, tick, anchor, outcomes):
    lanes = anchor["usable"].nonzero(as_tuple=True)[0].tolist()
    if not lanes:
        raise RuntimeError(f"No distinct ordered physical commands for layout {seed}")
    multi = "nominal" in outcomes
    spec = dict(protocol=multi_validation.PROTOCOL if multi else PROTOCOL, dt_s=DT_S,
                horizon_ticks=multi_validation.HORIZON_TICKS if multi else HORIZON_TICKS, toys=args.toys,
                checkpoint_sha256=sha, layouts=args.layouts, layout=seed, tick=tick,
                matched=True, full_dr=True, mismatches=0, faults=0, layout_pairs=len(lanes),
                unusable=args.num_envs - len(lanes))
    for i in lanes:
        row = dict(spec, lane=i, tracking_gap_rad=float(anchor["tracking_gap_rad"][i]))
        for arm, outcome in outcomes.items():
            row[arm + "_prob"] = float(anchor[arm + "_prob"][i])
            if multi:
                row[arm + "_leg_prob"] = anchor[arm + "_leg_prob"][i].tolist()
            row.update({f"{arm}_{k}": values[i] for k, values in outcome.items()})
        if multi:
            multi_validation._check(row, sha)
        yield row


def _check_seeds(cfg, first, count):
    # Reserve the entire planned schedule, not just the part already trained.
    train_start, stride = cfg["seed"], cfg["layout_iters"]
    train_end = train_start + (cfg["mixed_schedule"]["end"] + stride - 1) // stride
    if first < train_end and first + count > train_start:
        raise ValueError("Probe layouts overlap the training schedule")


def collect(args):
    from .action_risk import load_head
    from .action_risk_validation import anchor_tick

    model, ck = distill.read_student(args.checkpoint)
    cfg = ck["config"]
    if (not cfg.get("motion_k") or not cfg.get("mix_i") or not cfg.get("sync_read")
            or cfg.get("vision_dr") != "v25" or cfg.get("contact_cone") != "elliptic"
            or cfg.get("robot_sha256") != distill.digest(args.toy_root / "assets/t1.xml")):
        raise ValueError("Expected the original K-Motion student, V25 and matching T1 XML")
    _check_seeds(cfg, args.seed, args.layouts)
    args.eval = args.eval_teacher = False
    args.terrain_weight = args.risk_weight = 0.
    args.sync_read = args.mix_i = args.lab_graph = True
    args.vision_dr, args.vision_seed_mode = "v25", cfg["vision_seed_mode"]
    args.student_gait, args.teacher_speed = cfg["gait"], cfg["teacher_speed"]
    for key in ("adaptive_speed", "start_mode", "contact_cone", "toy_shapes", "finish_lead_m", "fan_fov_deg"):
        setattr(args, key, cfg[key])
    args.wheel_assembly = model.spatial_actor.wheel_risk
    distill._vision_geometry(args, cfg)
    model.to(args.device).eval()
    head = load_head(ck, args.device)
    args.action_risk_multistep = isinstance(head, multi_action.SequenceRisk)
    std, sha = cfg["ppo"]["std"], ck["sha256"]
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    # Suppress the ordinary training manifest (the collector forces full DR)
    # and keep incomplete batches out of the validation path.
    args.out = None
    partial = out / "pairs.jsonl.partial"
    with partial.open("x") as sink:
        for seed in range(args.seed, args.seed + args.layouts):
            tick = anchor_tick(seed)
            arms = _run_layout(args, model, head, std, seed, tick)
            count = 0
            for row in _rows(args, sha, seed, tick, *arms):
                sink.write(json.dumps(row, allow_nan=False) + "\n")
                count += 1
            del arms
            print(f"layout={seed} tick={tick} matched_pairs={count}/{args.num_envs}", flush=True)
    partial.replace(out / "pairs.jsonl")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toy-root", type=Path, default=Path.cwd())
    parser.add_argument("--robot-mesh-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--toys", type=int, choices=(24, 48, 64, 80), default=80)
    parser.add_argument("--layouts", type=int, default=12)
    parser.add_argument("--seed", type=int, default=891730)
    parser.add_argument("--num-envs", type=int, default=512)
    args = parser.parse_args(argv)
    if args.layouts <= 0 or args.num_envs <= 0 or not 0 <= args.seed < 2**31 - args.layouts:
        parser.error("Specify a valid layout seed and positive layout and environment counts")
    args.toy_root = distill.resolve_toy(args.toy_root)
    args.device = "cuda:0"
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one assigned CUDA device for the simulation probe")
    import warp as wp
    wp.init()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        collect(args)
        stream.synchronize()


if __name__ == "__main__":
    main()
