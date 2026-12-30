"""Exercise V5-Direct layout changes on the same resident CPU scene.

Change the density schedule in this fixture only. Keep the real collection,
labels, gait reward, roles, optimizer and checkpoint writer.
"""
from dataclasses import replace
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch


def main():
    from forget_me_not.t1 import distill_env, rl_finetune, v5_course
    from t1.course import FINISH, SQUARE_START

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dense", action="store_true",
                        help="Keep 80 ordinary front-square toys for twelve rollouts with the native anchor schedule")
    a = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("NVIDIA_VISIBLE_DEVICES") != "void":
        parser.error("Use the CPU wrapper")
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    run = root / "trainer"
    densities = (80,) * 12 if a.dense else (0, 1, 80, 0)
    layout, scene = v5_course.Course.layout, distill_env.scene
    observed = []

    def target(self):
        if a.dense:
            return replace(layout(self), toys=80)
        return replace(layout(self), layout=self.iteration, layout_steps=0, toys=densities[self.iteration])

    def verified(args, seed, toys, teacher, *, resident=None):
        env = scene(args, seed, toys, teacher, resident=resident)
        assert teacher is None and (resident is None or env is resident)
        task, route = env.legs.task, env.legs.route
        assert all(SQUARE_START < t.x - t.a < t.x + t.a < FINISH and
                   abs(t.y) + t.b < 1.1 for t in task.toys)
        assert not task.toy_footprint.contains(route[:, :2]).any()
        assert env.legs.qpos[:, 0].max() < 0 and len(task.toys) == toys
        assert (env.legs.toy_indices >= 0).sum() == toys
        assert env.sim.mj_model.opt.timestep == .004 and env.step_dt == .02
        assert torch.all(env.legs.dynamics.intensity == 1)
        observed.append(dict(seed=seed, count=toys, active_ids=int((env.legs.toy_indices >= 0).sum()),
                             physics_s=env.sim.mj_model.opt.timestep, control_s=env.step_dt))
        return env

    with patch.object(v5_course.Course, "layout", target), patch.object(distill_env, "scene", verified):
        rl_finetune.main(["--v5-direct", "--toy-root", str(Path.cwd()), "--device", "cpu",
                          "--num-envs", "16" if a.dense else "6", "--batch-envs", "4" if a.dense else "3",
                          "--iters", str(len(densities)),
                          "--out", str(run)])
    rows = list(map(json.loads, (run / "metrics.jsonl").read_text().splitlines()))
    assert tuple(d["toys"] for d in rows) == densities
    if a.dense:
        assert len(observed) == 1
        observed = [dict(observed[0], iteration=r["iteration"]) for r in rows]
    for record, row in zip(observed, rows, strict=True):
        assert row["teacher_fraction"] == 0 and row["student_updates"] == 1
        assert row["risk_supervision"] == bool(row["toys"]) and row["risk_beta"] == 0
        if not row["toys"]:
            assert row["future_risk_samples"] == row["traj_sole_count"] == row["sole_field_count"] == 0
        record.update({k:row[k] for k in ("student_updates", "global_ppo_samples", "future_risk_samples",
                                         "traj_sole_count", "risk_beta", "numeric_reset")})
        if a.dense:
            for key in ("fork_anchor_tick", "fork_valid_sources", "fork_complete_path_pairs", "fork_complete_5x2_sources",
                        "fork_ref_delay_mismatch", "fork_ref_clock_mismatch", "fork_live_mismatch",
                        "v5_fl_pairs", "v5_fr_pairs", "v5_rl_pairs", "v5_rr_pairs", "v5_veto_pairs"):
                record[key] = row[key]
    (run / "FIXTURE_ONLY.txt").write_text("Accelerated density schedule. Do not resume.\n")
    (root / "layouts.json").write_text(json.dumps(observed, indent=2) + "\n")


if __name__ == "__main__":
    main()
