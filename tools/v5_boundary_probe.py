"""CPU-only test of real PPO updates on both sides of the IK deadline.

The clock is accelerated in a dedicated fixture. None of these checkpoints
represent a trained policy or a completed course.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch


def invoke(*cmd):
    subprocess.run(["bash", "distill.sh", *map(str, cmd)], check=True,
                   env=dict(os.environ, PY=sys.executable))


def main():
    from forget_me_not.t1 import distill, rl_clock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("NVIDIA_VISIBLE_DEVICES") != "void":
        parser.error("Use the CPU wrapper")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    run = out / "fixture"
    base = ("v5-direct", "--device", "cpu", "--num-envs", 6, "--batch-envs", 3, "--out", run)
    invoke(*base, "--iters", 1)
    (run / "FIXTURE_ONLY.txt").write_text("Synthetic schedule position. Only three real PPO updates.\n")
    checkpoint = run / "latest.pt"
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert ck["iteration"] == 1 and ck["ik_fade"]["alpha"] == 1.
    assert ck["config"]["v5_direct"] and ck["config"]["rl_finetune"]["initialization"] == "random"
    # Explicitly move the saved counters, keeping the actual policy and optimizer.
    boundary = rl_clock.LATEST_START + rl_clock.RAMP
    ck["iteration"] = boundary - 1
    ck["ik_fade"] = rl_clock.Fade(boundary-1, rl_clock.RAMP-1).dump()
    ck["gait_course"].update(iteration=boundary-1, pending=[[0]*8 for _ in range(4)])
    distill.save(checkpoint, ck)
    invoke(*base, "--resume", "--iters", boundary + 1)
    rows = [json.loads(row) for row in (run / "metrics.jsonl").read_text().splitlines()]
    assert [(r["iteration"], r["ik_alpha"], r["ik_next_alpha"]) for r in rows] == [
        (1, 1., 1.), (boundary, 1./rl_clock.RAMP, 0.), (boundary+1, 0., 0.)]
    assert all(r["student_updates"] == 1 and r["global_ppo_samples"] == 512
               and r["teacher_fraction"] == r["risk_beta"] == 0 for r in rows)
    for name in ("latest.pt", "student.pt"):
        model, saved = distill.read_student(run / name)
        assert model.ik_alpha == 0 and model.ik_fade.pure_updates == 1
        assert saved["iteration"] == boundary + 1
        z = torch.linspace(-5., 5., 96).view(8, 12)
        assert torch.equal(model.decode(z), (model.home + model.joint_scale*z).clamp(model.lo, model.hi))
    assert "forget_me_not.t1.nominal_gait" not in sys.modules
    invoke("play", "--checkpoint", run / "student.pt", "--require-zero-ik", "--device", "cpu",
           "--headless", "--steps", 64, "--full-dr", "--start-mode", "mixed")
    keys = ("iteration", "ik_alpha", "ik_next_alpha", "ik_pure_updates", "teacher_fraction",
            "risk_beta", "global_ppo_samples", "ppo_exact_kl_before", "ppo_guard_kl_after", "student_updates")
    (out / "boundary.json").write_text(json.dumps(dict(fixture_only=True, real_updates=len(rows),
            rows=[{k:r[k] for k in keys} for r in rows]), indent=2) + "\n")


if __name__ == "__main__":
    main()
