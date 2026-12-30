"""Run a fixed-contact CPU fixture through the production V5-Direct trainer."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch


def pins():
    from t1.course import Toy

    # Probe both ordinary approach distances and all four landing corridors.
    return [Toy("box", start + x, side * y, .018, .016, .027, ".85 .18 .1 1")
            for start in (-.45, -.95) for x, y in ((.23, .185), (-.11, .17))
            for side in (-1., 1.)]


def grad_norm(gradients):
    return sum(float(g.detach().float().square().sum()) for g in gradients if g is not None) ** .5


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--iters", default=2, type=int)
    parser.add_argument("--num-envs", default=24, type=int)
    parser.add_argument("--batch-envs", default=3, type=int)
    parser.add_argument("--mid-fade", action="store_true",
                        help="Check applied controls at partial IK using a synthetic schedule position")
    args = parser.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("NVIDIA_VISIBLE_DEVICES") != "void":
        parser.error("Use the CPU wrapper or set CUDA_VISIBLE_DEVICES='' and NVIDIA_VISIBLE_DEVICES=void")
    if args.out.exists() or min(args.iters, args.num_envs, args.batch_envs) < 1:
        parser.error("Use positive fixture sizes and a new output directory")

    from forget_me_not.t1 import distill_loss, distill_ppo, rl_finetune, trajectory_risk, v5_course
    from forget_me_not.t1.distill_camera import ToyCamera
    from forget_me_not.t1.foot_rank import FEET
    from forget_me_not.t1.fork_supervision import Collector
    from qyro_t1 import lab_env
    from t1 import course, task

    out = args.out.resolve()
    layout = pins()
    # Rotate fixed tap points through the running 1.65 Hz clock across short rollouts.
    anchors = (6, 14, 7, 14)
    audit = dict(pins=[asdict(t) for t in layout], fixture=True, device="cpu", anchor_ticks=[],
                 seed=31517, iters=args.iters, num_envs=args.num_envs, updates=[])
    out.mkdir(parents=True)
    report = out / "probe.json"
    report.write_text(json.dumps(audit, indent=2) + "\n")
    train_out = out / "trainer"
    cli = ["--v5-direct", "--toy-root", str(Path.cwd()), "--device", "cpu",
           "--out", str(train_out), "--seed", str(audit["seed"]),
           "--num-envs", str(args.num_envs), "--batch-envs", str(args.batch_envs)]
    start = 0
    if args.mid_fade:
        from forget_me_not.t1 import distill, rl_clock
        # Only the clock is accelerated. Start with our own fresh optimizer,
        # then resume the very same directory. No other policy is read.
        rl_finetune.main([*cli, "--iters", "1"])
        (train_out / "FIXTURE_ONLY.txt").write_text("Synthetic mid-fade probe, do not resume.\n")
        latest = train_out / "latest.pt"
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        start = rl_clock.LATEST_START + rl_clock.RAMP // 2
        ck["iteration"] = start
        ck["ik_fade"] = rl_clock.Fade(start, rl_clock.RAMP // 2).dump()
        ck["gait_course"].update(iteration=start, pending=[])
        distill.save(latest, ck)
        audit.update(synthetic_start=start, real_initial_empty_updates=1)
        cli.append("--resume")

    course_layout = v5_course.Course.layout
    schedule = Collector.schedule
    step = Collector.step
    render = ToyCamera._render
    update = distill_loss.update_student
    trajectory_sums = trajectory_risk.trajectory_sums
    ppo_sums = distill_ppo.loss_sums
    active = None

    def pinned_layout(seed, count, *unused, **settings):
        if count != len(layout):
            raise ValueError("Unexpected course size in the pinned risk probe")
        return list(layout)

    def fixture_course(self):
        return replace(course_layout(self), toys=len(layout))

    def fixture_schedule(self, steps, control_steps, **clocks):
        schedule(self, steps, control_steps, **clocks)
        self.start = anchors[len(audit["anchor_ticks"]) % len(anchors)]
        audit["anchor_ticks"].append(self.start)

    def inspect_step(self, stream, rows, tick, control_steps, beta):
        row = step(self, stream, rows, tick, control_steps, beta)
        if self.start <= tick < self.start + len(self.tape) and self.active.any():
            model = stream.model
            lane = self.lane[self.active]
            latent = row["action"]
            expected = model.decode(latent, proprio=row["proprio"], command=row["command"])
            live = stream.env.legs.target[lane]
            pure = (model.home + model.joint_scale * latent).clamp(model.lo, model.hi)
            for name, error in (("postmix_decode_error_rad", live - expected[lane]),
                                ("postmix_vs_pure_delta_rad", live - pure[lane])):
                audit[name] = max(audit.get(name, 0.), float(error.abs().max()))
        return row

    def inspect_render(self, *inputs):
        result = render(self, *inputs)
        audit.setdefault("raw_tof_shape", list(result[0].shape[-2:]))
        return result

    def inspect_trajectory(logits, batch):
        loss, scores = trajectory_sums(logits, batch)
        if active is not None and "path_loss_to_head" not in active and bool((batch["traj_weight"] > 0).any()):
            gradients = torch.autograd.grad(loss, (*head_params, *actor_params), retain_graph=True,
                                            allow_unused=True)
            active["path_loss_to_head"] = grad_norm(gradients[:len(head_params)])
            active["path_loss_to_actor"] = grad_norm(gradients[len(head_params):])
        return loss, scores

    def inspect_ppo(model, *inputs, **kwargs):
        loss, scores = ppo_sums(model, *inputs, **kwargs)
        batch = inputs[1]
        if (active is not None and "ppo_loss_to_path_head" not in active and loss.requires_grad
                and bool(batch["ppo_mask"].any())):
            gradients = torch.autograd.grad(loss, (*head_params, *actor_params), retain_graph=True,
                                            allow_unused=True)
            active["ppo_loss_to_path_head"] = grad_norm(gradients[:len(head_params)])
            active["ppo_loss_to_actor"] = grad_norm(gradients[len(head_params):])
        return loss, scores

    def inspect_update(model, optimizer, initial, batch, *inputs, **kwargs):
        nonlocal active, head_params, actor_params
        head_params = tuple(model.risk_field.paths.parameters())
        actor_params = tuple(p for name, p in model.named_parameters() if p.requires_grad
                             and name.startswith(("actor.", "spatial_actor.", "sync_reader.", "risk_writer.")))
        before = [p.detach().clone() for p in head_params]
        active = dict(ik_alpha=model.ik_alpha, risk_beta=float(model.spatial_actor.landing_reader.v4_beta),
                      sampled_student_steps=int((batch["ppo_lane"] & batch["valid"]).sum()),
                      deterministic_student_steps=int((~batch["ppo_lane"] & batch["valid"]).sum()),
                      teacher_steps=int(batch["takeover"].sum()))
        if "teacher" in batch:
            raise RuntimeError("Teacher labels reached the V5-Direct fixture")
        active["policy_depth_shape"] = list(batch["depth_frames"].shape[-2:])
        result = update(model, optimizer, initial, batch, *inputs, **kwargs)
        active["path_head_parameter_delta_l2"] = grad_norm([p - old for p, old in zip(head_params, before)])
        active["student_updates"] = result["student_updates"]
        audit["updates"].append(active)
        active = None
        report.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        return result

    head_params, actor_params = (), ()
    with ExitStack() as scope:
        for namespace in (course, task, lab_env):
            scope.enter_context(patch.object(namespace, "layout", pinned_layout))
        scope.enter_context(patch.object(v5_course.Course, "layout", fixture_course))
        scope.enter_context(patch.object(Collector, "schedule", fixture_schedule))
        scope.enter_context(patch.object(Collector, "step", inspect_step))
        scope.enter_context(patch.object(ToyCamera, "_render", inspect_render))
        scope.enter_context(patch.object(trajectory_risk, "trajectory_sums", inspect_trajectory))
        scope.enter_context(patch.object(distill_ppo, "loss_sums", inspect_ppo))
        scope.enter_context(patch.object(distill_loss, "update_student", inspect_update))
        rl_finetune.main([*cli, "--iters", str(start + args.iters)])

    (train_out / "FIXTURE_ONLY.txt").write_text("Artificial pin contacts and schedule. Do not resume.\n")
    rows = [json.loads(line) for line in (train_out / "metrics.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["iteration"] > start]
    if args.mid_fade:
        assert len(rows) == len(audit["updates"]) == args.iters and rows[0]["ik_alpha"] == .5
        assert all(r["ik_alpha"] == u["ik_alpha"] and r["ik_alpha"] > r["ik_next_alpha"]
                   for r, u in zip(rows, audit["updates"], strict=True))
    snapshots = [row.get("domain", row) for row in rows]
    errors = ("fork_aa_mismatch", "fork_live_mismatch", "fork_ref_delay_mismatch", "fork_ref_clock_mismatch")
    count = ("fork_valid_sources", "fork_reference_ticks", "fork_ref_nonzero_delay", "fork_feasible_arms",
             "fork_complete_arms", "fork_complete_path_pairs", "fork_complete_5x2_sources", *errors)
    per_foot = tuple(f"fork_{foot}_{head}_{label}" for foot in FEET for head in trajectory_risk.HEADS
                     for label in ("positive", "negative"))
    ranking = tuple(f"v5_{foot}_pairs" for foot in FEET) + ("v5_veto_pairs",)
    audit["counts"] = {key: int(sum(row.get(key, 0) for row in snapshots))
                       for key in (*count, *per_foot, *ranking)}
    audit["max_errors"] = {f"fork_ref{arm}_{key}": max(row.get(f"fork_ref{arm}_{key}", 0.) for row in snapshots)
                           for arm in range(2) for key in ("max_applied_error_rad", "max_sole_xy_error_m")}
    counts = audit["counts"]
    audit["checks"] = dict(
        path_labels=all(counts[f"fork_{foot}_sole_{label}"] > 0 for foot in FEET
                        for label in ("positive", "negative")),
        reference_parity=counts["fork_valid_sources"] > 0 and counts["fork_ref_nonzero_delay"] > 0
        and not any(counts[key] for key in errors),
        ik_mixture=audit.get("postmix_decode_error_rad", float("inf")) <= 2.e-7
        and audit.get("postmix_vs_pure_delta_rad", 0.) > 0.,
        complete_pairs=counts["fork_complete_path_pairs"] > 0 and counts["fork_complete_5x2_sources"] > 0,
        ordering=all(counts[f"v5_{foot}_pairs"] > 0 for foot in FEET) and counts["v5_veto_pairs"] > 0,
        gradient_isolation=any(row.get("path_loss_to_head", 0.) > 0 and row["path_loss_to_actor"] == 0.
                               and row["ppo_loss_to_path_head"] == 0. and row["ppo_loss_to_actor"] > 0.
                               and row["path_head_parameter_delta_l2"] > 0. for row in audit["updates"]),
        sensor=audit.get("raw_tof_shape") == [190, 288],
        student_only=bool(audit["updates"]) and all(row["teacher_steps"] == 0 and row["sampled_student_steps"] > 0
                         and row["deterministic_student_steps"] > 0 and row["risk_beta"] == 0. and row["ik_alpha"] > 0.
                         for row in audit["updates"]),
    )
    report.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(json.dumps(audit, allow_nan=False), flush=True)
    # The partial-mix stress case is for the live tape. Sparse contact
    # statistics are still reported, with the full four-leg gate above
    # mandatory for the standard pinned experiment.
    required = ("reference_parity", "ik_mixture", "sensor", "student_only") if args.mid_fade else audit["checks"]
    if not all(audit["checks"][key] for key in required):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
