"""Reconstruct resume-only argv from a Toy pair. Never execute the saved shell text."""
import importlib.util
import json
from pathlib import Path
import shlex
from types import SimpleNamespace

from .distill import SYNC_PRESET, TASK, TB_STATES, _vision_geometry, digest
from .distill_mix import VERSION, schedule


def _value(tokens, name):
    if tokens.count(name) != 1 or tokens[-1] == name:
        raise ValueError(f"Expected one {name} in the original sizing report")
    return tokens[tokens.index(name) + 1]


def recover_commands(root: Path, out: Path, variants: list[str], batch_envs: int | None = None,
                     *, num_envs: int | None = None) -> dict[str, list[str]]:
    """Validate the selected students. An explicit lane reduction applies only on resume."""
    import torch
    from .distill_policy import FORMAT

    if not variants or len(set(variants)) != len(variants) or not set(variants) <= {"A", "B"}:
        raise ValueError("Select A, B or both once")
    out = out.resolve(strict=True)
    record = json.loads((out / "sizing.json").read_text())
    chosen = record["chosen"]
    original = chosen["batch_envs"]
    if type(original) is not int or original < 1:
        raise ValueError("Invalid original batch size")
    if batch_envs is None:
        batch_envs = min(original, 64)
    if type(batch_envs) is not int or batch_envs < 1:
        raise ValueError("Expected positive batch size")
    initial = chosen["num_envs"]
    if type(initial) is not int or initial < 1:
        raise ValueError("Invalid original environment count")
    if num_envs is not None and (type(num_envs) is not int or num_envs < 1):
        raise ValueError("Expected a positive --num-envs")
    commands = {}
    identity = None
    for variant in variants:
        folder = out / variant
        snapshot, frozen = folder / "latest.pt", folder / "frozen_teacher.pt"
        if folder.is_symlink() or snapshot.is_symlink() or not snapshot.is_file():
            raise ValueError(f"{variant}: missing or redirected latest.pt, refusing to start from scratch")
        ck = torch.load(snapshot, map_location="meta", weights_only=True)
        cfg = ck["config"]
        # sizing.json describes the original pair. A may already have been
        # resized independently of B. Never restore its old, larger lane count.
        current = cfg.get("num_envs")
        origin = ck.get("mixed_initial_envs", current)
        if (type(current) is not int or not 1 <= current <= initial
                or type(origin) is not int or origin != initial
                or ("mixed_initial_envs" in ck and (current == initial or "steps_collected" not in ck))):
            raise ValueError(f"{variant}: checkpoint environment count disagrees with sizing.json")
        if (ck.get("format") != FORMAT or not ck.get("precision_distill")
                or not all(ck.get(k) for k in ("student", "auxiliary", "optimizer"))
                or cfg.get("preset") != SYNC_PRESET or cfg.get("task") != TASK
                or cfg.get("curriculum") != VERSION or cfg.get("mixed_variant") != variant
                or bool(cfg.get("plan_action")) != (variant == "B")
                or "ppo" in cfg or "course" in ck):
            raise ValueError(f"{variant}: invalid mixed student or optimizer in {snapshot}")
        if (cfg["teacher_sha256"] != record["teacher_sha256"]
                or digest(frozen) != cfg["teacher_sha256"]
                or digest(root / "assets/t1.xml") != cfg["robot_sha256"]):
            raise ValueError(f"{variant}: frozen teacher or robot changed")
        tokens = shlex.split(record["resume"][variant])
        spec, iteration = cfg["mixed_schedule"], ck["iteration"]
        until = int(_value(tokens, "--until"))
        if (type(iteration) is not int or not 1 <= iteration <= until or spec.get("end") != until
                or spec.get("start") != 0 or spec.get("warmup") != cfg["teacher_only_iters"]
                or spec.get("anneal") != cfg["anneal_iters"]
                or int(_value(tokens, "--num-envs")) != initial
                or int(_value(tokens, "--steps")) != cfg["steps"]
                or int(_value(tokens, "--seed")) != cfg["seed"]):
            raise ValueError(f"{variant}: checkpoint and sizing report disagree about training schedule")
        if cfg.get("adaptive_distill"):
            from .mix_g import MixG, VERSION as V1
            from .mix_adaptive_v2 import MixAdaptiveV2, VERSION as V2
            if cfg["adaptive_distill"] == "adaptive_v2" and spec.get("adaptive") == V2:
                # Pair only starts fresh runs. Each member can graduate at a
                # different rate, but their original DR and start modes match.
                if (cfg.get("dr_floor_stage") != 1 or cfg.get("vision_ramp_offset") != 0
                        or cfg.get("start_mode") not in TB_STATES["start_mode"]):
                    raise ValueError(f"{variant}: invalid paired initialization")
                sampling = MixAdaptiveV2(cfg["seed"], cfg["layout_iters"], until, ck["mix_g"], dr_floor_stage=1)
            elif cfg["adaptive_distill"] == "adaptive_v1" and spec.get("adaptive") == V1:
                sampling = MixG(cfg["seed"], cfg["layout_iters"], until, ck["mix_g"])
            else:
                raise ValueError(f"{variant}: adaptive student and schedule versions disagree")
            sampling.current(iteration + 1)
        else:
            schedule(spec, cfg["seed"], cfg["layout_iters"], iteration)
        pair = (spec, cfg["seed"], cfg["steps"], cfg["layout_iters"], cfg["teacher_iteration"],
                cfg["teacher_toys"], cfg["vision_geometry"], cfg.get("start_mode", "standard"))
        if identity is not None and pair != identity:
            raise ValueError("A and B do not share one mixed schedule, teacher and camera")
        identity = pair
        if iteration == until:
            continue
        target = current if num_envs is None else num_envs
        if target > current:
            raise ValueError(f"{variant}: --num-envs cannot increase the saved count of {current}")
        # Whitelist data, never pass through interpreter, shell or arbitrary flags.
        cmd = ["bash", str(root / "distill.sh"), "resume", "--resume", str(snapshot),
               "--preset", SYNC_PRESET, "--fast-distill", "--batch-envs", str(batch_envs),
               "--until", str(until), "--teacher-sha256", cfg["teacher_sha256"], "--profile-every", "25"]
        cmd.extend(("--num-envs", str(target)))
        if target < current:
            cmd.extend(("--resize-mixed-from", str(current)))
        for key in ("teacher_iteration", "teacher_toys", "steps", "seed",
                    "layout_iters", "teacher_only_iters", "anneal_iters"):
            if not (cfg.get("adaptive_distill") and key in ("teacher_only_iters", "anneal_iters")):
                cmd.extend(("--" + key.replace("_", "-"), str(cfg[key])))
        if "robot_mesh_sha256" in cfg["vision_geometry"]:
            mesh = Path(_value(tokens, "--robot-mesh-dir"))
            if not mesh.is_absolute():
                raise ValueError("Expected an absolute robot mesh path")
            _vision_geometry(SimpleNamespace(sync_read=True, robot_mesh_dir=mesh), cfg)
            cmd.extend(("--robot-mesh-dir", str(mesh)))
        if "--no-tensorboard" in tokens or importlib.util.find_spec("tensorboard") is None:
            cmd.append("--no-tensorboard")
        commands[variant] = cmd
    return commands
