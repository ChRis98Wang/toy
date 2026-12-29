"""CPU launch, optimizer and checkpoint tests. Simulated records only in this fixture."""
import json

import pytest
import torch

from tools import mix_k_six as six
from tools.k_training_check import multistep_report
from . import distill, fork_supervision as fs
from .landing_bank import PATH_VERSION
from .distill_policy import JointController
from .k_motion_course import MotionCourse, _pack
from .sole_field import pack_sole_labels
from .test_k_six import study as study
from .test_k_stable_config import _record_issued_means
from .test_mix_i import JointRollout, _joint_fixture


@pytest.mark.parametrize("trajectory", [False, True])
def test_fork_launch_precheck(study, trajectory):
    argv, out, calls = study
    from .landing_bank import TRAJECTORY_VERSION
    flags = [*argv[:-1], "3", "--variants", "full", "--motion-k",
             "--trajectory-risk" if trajectory else "--parallel-footholds", "--run"]
    if trajectory:
        from pathlib import Path
        checkpoint = torch.load(Path(argv[1]), weights_only=True)
        checkpoint["iteration"] = 24361
        checkpoint["task"]["toys"] = 96
        torch.save(checkpoint, argv[1])
        flags.extend(["--teacher-iteration", "24361", "--teacher-toys", "96", "--profile", "compact"])
        with pytest.raises(SystemExit):
            six.main([*flags, "--action-risk-multistep"])
    with pytest.raises(SystemExit):
        six.main([*flags, "--action-risk"])
    six.main(flags)
    opt = distill.options(calls[0][0][3:])
    assert opt.parallel_footholds and not opt.action_risk_multistep and not opt.action_risk
    assert opt.motion_k and opt.stable_k and opt.fresh_k == "full"
    assert opt.progressive_dr and opt.vision_dr == "v25"
    version = TRAJECTORY_VERSION if trajectory else PATH_VERSION
    assert six.batch.read(out / "full/manifest.json")["parallel_footholds"] == version
    assert opt.risk_grad_mode == ("isolated" if trajectory else "shared")
    assert opt.profile == ("compact" if trajectory else "paper")


@pytest.mark.parametrize("v4", [False, True, "v5"])
def test_fork_joint_update_and_reload(tmp_path, monkeypatch, capsys, v4):
    teacher = _joint_fixture(monkeypatch, tmp_path)
    if v4:
        from . import distill_teacher
        vars(distill_teacher.load_teacher(teacher)).update(
            teacher_v2=True, trained_toy_shapes="mixed-v2", init_iteration=24361, iteration=5000, toys=96)
    _record_issued_means(monkeypatch)
    collect = JointRollout.collect

    def sample(self, *args):
        initial, batch, stats = collect(self, *args)
        batch["action"] = torch.where(batch["ppo_lane"][..., None], batch["action"], batch["issued_mean"])
        batch["done"][-1] = True
        batch["leg_toy_peak_n"][-1, :, 2] = 75.
        batch["sole_toy_peak_n"] = torch.zeros_like(batch["leg_toy_peak_n"])
        batch["sole_toy_peak_n"][-1, :, 2] = 5.
        batch["sole_surface_peak_n"] = batch["sole_toy_peak_n"].clone()
        batch["sole_xy"] = torch.zeros(*batch["sole_toy_peak_n"].shape, 2)
        pose = torch.zeros_like(batch["sole_surface_peak_n"])
        pose[..., 2] = 1.
        batch.update(pack_sole_labels(batch, pose, fine=True))
        batch.pop("field_target_frames")
        batch.pop("field_valid_frames")
        for name in ("sole", "leg"):
            idx = torch.zeros(12, 3, dtype=torch.long)
            idx[2] = 92 if name == "sole" else 60
            batch[f"fork_{name}_target"] = idx > 0
            batch[f"fork_{name}_weight"] = (idx > 0).float() * batch["valid"].sum() / 3
            batch[f"fork_{name}_index"] = idx
        batch["fork_sole_rank"] = batch["fork_sole_weight"] > 0
        if v4:
            from .trajectory_risk import pack_trials
            complete = torch.ones(3, 12, dtype=torch.bool)
            y = torch.zeros(3, 12, 3, dtype=torch.bool)
            y[:, 2] = True
            forecast = torch.rand(3, 10, 4)
            forecast[..., 3] = 1
            batch.update(pack_trials(batch["valid"].sum(), 3, 0, torch.arange(3), torch.zeros(3, dtype=torch.long),
                                     complete, complete, y, forecast, torch.zeros(3, 12, 12)))
            if v4 == "v5":
                from .foot_rank import rank_scales
                batch["v5_allowed"] = torch.ones(10, 3, 10, dtype=torch.bool)
                batch["traj_rank_scale"] = rank_scales(batch, batch["valid"].sum())
        return initial, batch, stats

    monkeypatch.setattr(JointRollout, "collect", sample)
    out = tmp_path / "parallel"
    out.mkdir()
    seed = next(i for i in range(31517, 32517) if _pack(i, 5, 1)[1:3] == [24, 24])
    base = ["--seed", str(seed), "--toy-root", str(tmp_path), "--device", "cpu", "--no-tensorboard", "--profile", "small",
            "--num-envs", "3", "--batch-envs", "2"]
    route = ["--action-risk-multistep", "--parallel-footholds"]
    if v4:
        base[base.index("small")] = "compact"
        route = ["--trajectory-risk", "--v4-bias", "normal"]
        if v4 == "v5":
            route.append("--v5-foot-rank")
    distill.train(distill.options([*base, "--teacher", str(teacher), "--fresh-k", "full", "--motion-k", *route,
                                  "--out", str(out), "--until", "1551", "--stop-after", "1"]), tmp_path)
    ck = torch.load(out/"latest.pt", weights_only=True)
    if v4:
        from .rl_finetune import experiment
        assert experiment(ck) == ("K-Trajectory-V5-Foot-Rank" if v4 == "v5" else "K-Trajectory-V4-normal")
        policy = JointController.from_checkpoint(out/"student.pt").policy
        assert policy.spatial_actor.landing_reader.v4_beta.item() == 0.
        row = json.loads((out/"metrics.jsonl").read_text())
        assert row["v4_bias"] == "normal" and row["v4_prior_layouts"] == 0 and not row["v4_ready"]
        assert row["teacher_v2"] and row["landing_memory"] == "trajectory_transformer_v4"
        assert row["traj_hard_count"] > 0
        if v4 == "v5":
            assert row["v5_fl_pairs"] == 27 and row["v5_veto_pairs"] == 0
            assert row["v5_foot_rank"] == "foot_toy_200ms_v1"
            assert policy.risk_field.v5_foot_rank
            assert "action_v5_foot_mae_rad" in row
        return
    assert ck["config"]["parallel_footholds"] == PATH_VERSION
    assert "action_risk" not in ck and "action_risk" not in ck["config"]
    assert ck["config"]["risk_field_detach_memory"] is True
    field = JointController.from_checkpoint(out/"student.pt").policy.risk_field
    assert field.parallel_footholds and field.path_footholds and field.sole and field.detach_memory
    # Synthetically advance the course, so one bounded update exercises PPO
    # and restoration of both the actor and the training-only optimizers.
    course = MotionCourse(seed, 25, 1551)
    stable = dict(episodes=20, goals=18, falls=1, outside=1, faults=0)
    for i in range(1, 1525):
        course.advance(i, {"domain": {"mix_i_greedy_" + k: v for k, v in stable.items()}}, {})
    ck.update(iteration=1524, mix_g=course.state_dict(), steps_collected=1524*3*128)
    torch.save(ck, out/"latest.pt")
    distill.train(distill.options([*base, "--preset", distill.SYNC_PRESET, "--fast-distill",
                                   "--resume", str(out/"latest.pt"), "--stop-after", "1525"]), tmp_path)
    rows = [json.loads(r) for r in (out/"metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in rows] == [1, 1525]
    for row in rows:
        assert row["delta_pairs"] > 0 and row["field_to_memory_scale"] == 0.
        assert row["fork_sole_count"] == row["fork_leg_count"] == 3
        assert row["fork_sole_actual"] == pytest.approx(1.)
        assert row["landing_memory"] == "candidate_transformer_v2"
    multistep_report(rows)
    assert "并行落点" in capsys.readouterr().out


def test_collector_captures_only_nominal_tape_and_preserves_live_stream(monkeypatch):
    from types import SimpleNamespace
    from .test_fork_actions import _clock, _tape
    from . import fork_physics
    from .fork_actions import capture_wrench

    tape = _tape()
    legs = _clock([.035, .599, .666, .173])
    legs.sim = SimpleNamespace(data=SimpleNamespace(xfrc_applied=torch.zeros(4, 2, 6)))
    legs._fork_capture = None
    legs.rear_limit = -.3
    legs.task.half_width = 1.
    legs.lo, legs.hi = tape["lo"], tape["hi"]
    legs.feedback = SimpleNamespace(previous_target=tape["previous"], cmd_ticks=tape["cmd_ticks"])
    env = SimpleNamespace(legs=legs, num_envs=4, max_episode_length=900, episode_length_buf=torch.ones(4))
    calls = []

    class Solver:
        def __init__(self, source, groups, arms):
            assert source is env and groups == 4 and arms == 6

        def snapshot(self, lane):
            calls.append(lane)

        def run(self, ctrl, xfrc):
            assert xfrc.shape == (10, 5, 4, 2, 6)
            assert torch.equal(xfrc[:, :, 0, 0, 0], torch.arange(50).view(10, 5))
            assert torch.equal(ctrl[:, 0, :, 0], tape["targets"][:, calls[0]])
            dims = (10, 4, 6)
            base = torch.zeros(*dims, 3)
            base[..., 2] = .4
            h = torch.zeros(*dims, 4)
            h[5] = 100.
            return dict(base=base, upright=torch.ones(dims), sole_surface_peak_n=h,
                        fault=torch.zeros(dims, dtype=torch.bool), sole_toy_peak_n=torch.zeros_like(h),
                        leg_toy_peak_n=torch.zeros_like(h), sole_xy=torch.zeros(*dims, 4, 2))

    monkeypatch.setattr(fork_physics, "ParallelPhysics", Solver)
    collector = fs.Collector(env)
    collector.schedule(20, 0)
    assert collector.start == 6
    step = [0]
    legs.state = lambda: (tape["base"][step[0]], tape["rotation"][step[0]])

    def advance(tick, beta):
        t = tick - collector.start
        h = torch.full((4, 4), 100. if t == 5 else 0.)
        if 0 <= t < 10:
            legs.target = tape["targets"][t]
            for j in range(5):
                legs.sim.data.xfrc_applied.fill_(5*t+j)
                capture_wrench(legs)
            step[0] = t + 1
        else:
            assert legs._fork_capture is None
        return dict(valid=torch.ones(4, dtype=torch.bool), fresh=torch.tensor([tick == 4]*4),
                    takeover=torch.tensor([False, True, False, False]), ppo_lane=torch.tensor([False]*3+[True]),
                    done=torch.zeros(4, dtype=torch.bool), sole_surface_peak_n=h,
                    sole_toy_peak_n=torch.zeros_like(h), leg_toy_peak_n=torch.zeros_like(h),
                    sole_xy=torch.zeros(4, 4, 2))

    stream = SimpleNamespace(env=env, _step=advance)
    state = torch.get_rng_state()
    rows = []
    for tick in range(20):
        rows.append(collector.step(stream, rows, tick, 0, .3))
    batch = {key: torch.stack([r[key] for r in rows]) for key in rows[0]}
    pose = torch.zeros(20, 4, 4)
    pose[..., 2] = 1.
    stats = {}
    collector.finish(env, batch, pose, stats)
    assert stats["fork_sampled"] == 2 and stats["fork_groups"] == 2
    assert not batch["fork_leg_weight"][:, [1, 3]].any()
    assert batch["fork_sole_weight"].any() and len(calls) == 1
    assert torch.equal(torch.get_rng_state(), state) and legs._fork_capture is None
