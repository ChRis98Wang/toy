"""CPU integration tests for experiment selection, device isolation and reports."""
from contextlib import ExitStack, contextmanager
import csv
import json
from types import SimpleNamespace

import pytest

from . import distill, distill_bcd as bcd
from .distill_bcd_report import write_report
from .distill_protocol import DEFAULT, PROFILES
from .mix_h import MixH
from .mix_adaptive_v2 import MixAdaptiveV2


def settings(root, *options):
    source = root / "teacher.pt"
    source.write_text("cpu-only")
    return bcd.options(["--toy-root", str(root), "--teacher", str(source),
                        "--out", str(root / "runs"), "--gpus", "5", "1", "6", *options])


def test_first_six_jobs_from_actual_cli(tmp_path):
    args = settings(tmp_path)
    assert bcd.trials(args) == ["B-warm", "D-warm", "C-warm", "B-joint", "D-joint", "C-joint"]
    for name in bcd.trials(args):
        commands = dict(bcd.commands(args, name))
        train = commands.pop("train")
        base = ["--toy-root", str(tmp_path)]
        opts = distill.options(base + ["--adaptive-mix", "--fresh-mix", "--fast-distill", *train[3:]])
        _, variant, spec, sampler = distill._adaptive_schedule(opts, {}, None)
        assert type(sampler) is MixH and sampler.current(1).toys == 4
        assert variant == name[0] and spec["perception_warmup"] == name.endswith("warm")
        assert opts.teacher_sha256 == args.sha and opts.teacher_iteration == 22408
        assert opts.teacher_only_iters == 400 and opts.stop_after == 2000 and opts.until == 50000
        assert opts.fast_distill and opts.teacher_graph and opts.fused_tof
        assert len(commands) == 8
        for cmd in commands.values():
            trial = distill.options(base + ["--eval-student", *cmd[3:]])
            assert not trial.teacher and trial.eval_full_dr and trial.vision_dr == "v25"
            assert trial.num_envs == 128 and trial.layouts == 3 and trial.seed == bcd.SEED
            assert trial.eval_student.name in ("probe-000800.pt", "probe-002000.pt")
        legacy = distill.options(base + ["--fresh-mix", "--variant", variant, "--teacher", "t.pt"])
        assert type(distill._adaptive_schedule(legacy, {}, None)[-1]) is MixAdaptiveV2
    with pytest.raises(SystemExit):
        settings(tmp_path, "--variants", "B", "B")


def test_card_filter_fifo_failure_and_no_retries(monkeypatch, tmp_path):
    args = settings(tmp_path, "--stop-after", "800")
    calls = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,1,6")

    def gpu(index):
        if index == 1:
            raise RuntimeError("already training")
        return dict(index=index, uuid=f"gpu-{index}", free_mib=23000)
    monkeypatch.setattr(bcd, "gpu_info", gpu)
    with ExitStack() as stack:
        cards = bcd.acquire(args, stack, 6)
        assert [c["index"] for c in cards] == [5, 6]
    with pytest.raises(RuntimeError):
        bcd.check_gpu(2, 2048)

    @contextmanager
    def fake(cmd, log, env):
        calls.append((log.name, env["CUDA_VISIBLE_DEVICES"]))
        yield SimpleNamespace(pid=123, poll=lambda: 0, returncode=int(log.name == "B-warm.train.log"))

    monkeypatch.setattr(bcd, "child", fake)
    monkeypatch.setattr(bcd.time, "sleep", lambda _: None)
    assert bcd.run(args, cards, bcd.trials(args)) == ["B-warm"]
    assert calls[:2] == [("B-warm.train.log", "gpu-5"), ("D-warm.train.log", "gpu-6")]
    assert len(calls) == 1 + 5 * 5
    assert len(set(name for name, _ in calls)) == len(calls)
    assert {gpu for _, gpu in calls} == {"gpu-5", "gpu-6"}


def test_reject_unmatched_or_missing_evaluations(tmp_path):
    args = settings(tmp_path, "--variants", "D", "--stop-after", "800")
    plan = dict(trials=bcd.trials(args), teacher_sha256=args.sha, robot_sha256="robot",
                seed=args.seed, num_envs=2048, stop_after=800)
    for name in plan["trials"]:
        folder = args.out / name
        folder.mkdir(parents=True)
        snap = folder / "probe-000800.pt"
        snap.write_text(name)
        for toys in bcd.DENSITIES:
            target = folder / "validation" / "800" / str(toys)
            target.mkdir(parents=True)
            warm = name.endswith("warm")
            rows = [dict(episodes=128, start_mode="standard", faults=0, seed=bcd.SEED + i,
                         landing_expected_count=20, landing_observed_count=19) for i in range(3)]
            summary = dict(episodes=384, goal_rate=.75, gentle_goal_rate=.5 if warm else .25,
                           clean_goal_rate=.1, events_per_episode=1., mean_peak_n=70.,
                           landing_coverage=.95, landing_observed_error_cm=2.1)
            entry = dict(iteration=800, sha256=distill.digest(snap), summary=summary, layouts=rows)
            report = dict(mode="student", results=[entry], dr="deploy", vision_dr="v25",
                          contact_cone="elliptic", physics_full_probability=1., num_envs=128,
                          episode_seconds=18, start_mode="standard", toys=toys, toy_shapes="rich",
                          finish_lead_m=.15, fan_fov_deg=112, eval_full_dr=True, vision_heavy_probability=1.,
                          vision_seed_mode="layout", ablate_candidate=False, ablate_risk=False, ablate_plan=False,
                          mixed_variant="D", train_seed=args.seed, train_teacher_sha256=args.sha,
                          train_robot_sha256="robot", train_action_profile=DEFAULT["D"], train_num_envs=2048,
                          perception_warmup=warm, train_steps=128, foot_read=PROFILES["history"].evidence,
                          plan_action=False, sync_read=True, vision_geometry={"renderer": "warp_toy_mesh"})
            if warm and toys == 12:
                report["physics_full_probability"] = .25
            if warm and toys == 24:
                report["vision_geometry"]["robot_mesh_sha256"] = "different"
            if warm and toys == 64:
                continue
            (target / "evaluation.json").write_text(json.dumps(report))
    assert len(write_report(args.out, plan)) == 3
    with (args.out / "comparison.csv").open() as src:
        paired = [r for r in csv.DictReader(src) if r["arm"] == "warm-minus-joint"]
    assert len(paired) == 1 and paired[0]["toys"] == "4"
    assert float(paired[0]["gentle_pct"]) == 25.
