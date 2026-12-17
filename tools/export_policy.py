"""Export a direct-joint T1 checkpoint to a standalone TorchScript simulation policy."""

import argparse
from pathlib import Path

import torch

from t1.deploy import DeploymentPolicy
from t1.gait import SmoothCat
from t1.learner import build_actor_fpm
from t1.task import ACTION_CONTRACT, Task


def export_policy(checkpoint: Path, output: Path) -> None:
    # Only fault in the weights needed for inference, even for full training snapshots.
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if ck.get("format") != "qyro_t1_tgi_v1":
        raise ValueError("Unexpected checkpoint format")
    state = ck["learner"]
    if state.get("action_contract") != ACTION_CONTRACT:
        raise ValueError(f"Export requires a {ACTION_CONTRACT} checkpoint")
    settings = ck.get("task")
    if state.get("gait") != SmoothCat.name or (settings is not None and settings.get("gait") != SmoothCat.name):
        raise ValueError("Export requires a cat-smooth no-teacher checkpoint")
    if state["policy"]["obs_norm.mean"].numel() != 56 or state["policy"]["extra_norm.mean"].numel() != 332:
        raise ValueError("Expected 56 proprio features and four 9x9 scans plus predicted XY")

    # Read nominal geometry once. Neither task nor training scene is serialized.
    task = Task("cpu", **dict(settings or {}, toys=0))
    policy, fpm = build_actor_fpm(task)
    policy.load_state_dict(state["policy"])
    fpm.load_state_dict(state["fpm"])
    model = DeploymentPolicy(task, policy, fpm, fpm_active=state.get("fpm_active", True))
    model.eval().requires_grad_(False)
    scripted = torch.jit.script(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.jit.save(scripted, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="training checkpoint (.pt)")
    parser.add_argument("--output", type=Path, required=True, help="new TorchScript file (.ts)")
    args = parser.parse_args()
    export_policy(args.checkpoint, args.output)
    print(f"Exported {ACTION_CONTRACT} to {args.output}")


if __name__ == "__main__":
    main()
