"""Fresh V3 and V4 synchronization. Exercise the real policy, warmup, PPO and checkpoint writer on CPU."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from . import distill, rl_parallel, trajectory_guide
from .k_motion_course import MotionCourse
from .sole_field import pack_sole_labels
from .test_k_stable_config import _record_issued_means
from .test_mix_i import JointRollout, _joint_fixture
from .trajectory_risk import pack_trials


def test_gpu_ids_and_disjoint_layout_seeds():
    flags = ["--toy-root", ".", "--teacher", "model.pt", "--fresh-k", "full", "--motion-k"]
    args = distill.options([*flags, "--trajectory-risk", "--gpus", "0,1,2,3"])
    assert args.gpus == ("0", "1", "2", "3") and args.steps == 128 and args.num_envs == 1024
    for extra in ([], ["--trajectory-risk", "--device", "cpu"], ["--trajectory-risk", "--seed", str(2**31-1)]):
        with pytest.raises(SystemExit):
            distill.options([*flags, "--gpus", "0,1,2,3", *extra])
    with pytest.raises(SystemExit):
        distill.options([*flags, "--trajectory-risk", "--gpus", "1,2,1"])
    rl = SimpleNamespace(seed=82517, iters=5000)
    cfg = dict(seed=19000000-3*distill._SEED_STRIDE, mixed_schedule={"end": 50000})
    assert trajectory_guide.holdout_seeds(cfg, rl, 0, 4)
    with pytest.raises(ValueError, match="overlaps"):
        trajectory_guide.holdout_seeds(dict(cfg, distill_world_size=4), rl, 0, 4)


def test_global_counts_and_timing():
    args = SimpleNamespace(lab_graph=False, num_envs=1024, gpus=("2", "3", "5", "7"))

    def gather(row):
        other = row.copy()
        if len(row) > 20:
            other[1] += 1.
            other[8] += 10  # more deterministic episodes than the primary
        else:
            other[0] = 100
        return [row, row, other, other]
    group = SimpleNamespace(rank=0, size=4, gather=gather, seconds=lambda: .25)
    greedy = dict(episodes=20, goals=10, outside=4, falls=2, faults=0)
    scores = dict(episodes=30, teacher_fraction=.25, teacher_only={"episodes": 5},
                  domain={"mix_i_greedy_" + k: v for k, v in greedy.items()})
    perf, n = distill._parallel_scores(group, args, dict(ppo_samples=18, valid_samples=120000),
                                      scores, 4., 3., 31517, 250)
    assert scores["episodes"] == 120 and scores["teacher_only"]["episodes"] == 20
    assert scores["domain"]["mix_i_greedy_goal_rate"] == .4
    assert n == 270 and perf["gpu_layout_greedy_episodes"] == [270, 270, 100, 100]
    assert perf["layout_seeds"] == [31517, 1031520, 2031523, 3031526]
    assert perf["global_valid_samples"] == 480000 and perf["global_ppo_samples"] == 72
    assert perf["global_steps_per_second"] == 4*1024*128//8


def _exercise(tmp_path, monkeypatch, team, *, v4=False):
    root = tmp_path / f"fixture-{team.rank}"
    root.mkdir()
    teacher = _joint_fixture(monkeypatch, root)
    if v4:
        from . import distill_teacher
        from .trajectory_guard import Guard
        vars(distill_teacher.load_teacher(teacher)).update(
            teacher_v2=True, trained_toy_shapes="mixed-v2", init_iteration=24361, iteration=5000, toys=96)
        # The two CPU ranks have different outcomes. Simulate a prior valid window
        # so the second update exercises a nonzero, synchronized bias.
        orig = Guard.__init__
        def seeded(self, mode):
            orig(self, mode)
            self.rows = [[6., 5.]] * 11
        aggregate = Guard.observe
        def close_first(self, batch, end, team=None):
            aggregate(self, batch, True, team)
        monkeypatch.setattr(Guard, "observe", close_first)
        monkeypatch.setattr(Guard, "__init__", seeded)
    _record_issued_means(monkeypatch)
    collect = JointRollout.collect

    def sample(self, *args):
        initial, b, scores = collect(self, *args)
        b["action"] = torch.where(b["ppo_lane"][..., None], b["action"], b["issued_mean"])
        b["done"][-1] = True
        b["leg_toy_peak_n"][-1, :, 2] = 75.
        sole = torch.zeros_like(b["leg_toy_peak_n"])
        sole[-1, :, 2] = 5.
        b.update(sole_toy_peak_n=sole, sole_surface_peak_n=sole.clone(), sole_xy=torch.zeros(*sole.shape, 2))
        pose = torch.zeros_like(sole)
        pose[..., 2] = 1.
        b.update(pack_sole_labels(b, pose, fine=True))
        b.pop("field_target_frames")
        b.pop("field_valid_frames")
        idx = torch.zeros(12, 3, dtype=torch.long)
        idx[2] = 92
        b.update(fork_sole_index=idx, fork_sole_target=idx > 0, fork_sole_rank=idx > 0,
                 fork_sole_weight=(idx > 0).float() * b["valid"].sum() / 3)
        full = torch.ones(3, 12, dtype=torch.bool)
        events = torch.zeros(3, 12, 3, dtype=torch.bool)
        events[:, 2 + team.rank] = True
        forecast = torch.ones(3, 10, 4)
        if v4:
            forecast[..., :3] = events[:, 2:].float()
        b.update(pack_trials(b["valid"].sum(), 3, 2, torch.arange(3), torch.zeros(3, dtype=torch.long),
                             full, full, events, forecast, torch.zeros(3, 12, 12)))
        greedy = dict(episodes=300, goals=250, outside=30, falls=20, faults=0)
        scores["domain"] = {"mix_i_greedy_" + k: v for k, v in greedy.items()}
        return initial, b, scores

    # Force a layout change and enable PPO on the second synthetic update.
    original = MotionCourse._layout

    def layout(self, iteration, stage):
        base = original(self, iteration, stage)
        return replace(base, phase="early", beta=.3, layout_steps=0, layout=1) if iteration == 2 else base

    monkeypatch.setattr(MotionCourse, "_layout", layout)
    monkeypatch.setattr(JointRollout, "collect", sample)
    out = tmp_path / "student"
    out.mkdir(exist_ok=True)
    sync = ["--gpus", "0,1", "--v4-bias", "normal"] if v4 else ["--gpus", "0,1,2,3"]
    args = distill.options(["--no-tensorboard", "--profile", "compact", "--num-envs", "3", "--batch-envs", "2",
                            "--toy-root", str(root), "--teacher", str(teacher), "--fresh-k", "full", "--motion-k",
                            "--trajectory-risk", *sync, "--out", str(out), "--stop-after", "2"])
    args.device, args.lab_graph, args.fused_tof, args.teacher_graph = "cpu", False, False, False
    args.profile_every = 0
    distill.train(args, root, team)
    return out


def test_synchronized_v3_warmup_and_joint_update(tmp_path, monkeypatch):
    # Four identical CPU shards. No sockets, no GPU and no mocked network.
    team = rl_parallel.Team.__new__(rl_parallel.Team)
    team.rank, team.size, team.device = 0, 4, torch.device("cpu")
    team.start()
    monkeypatch.setattr(team, "barrier", lambda: None)
    monkeypatch.setattr(team, "gather", lambda row: [row]*4)
    monkeypatch.setattr(rl_parallel.dist, "broadcast", lambda *a, **kw: None)
    monkeypatch.setattr(team, "_reduce", lambda x, op=None: x if op == rl_parallel.dist.ReduceOp.MAX else x*4)
    out = _exercise(tmp_path, monkeypatch, team)
    warmup, joint = [json.loads(row) for row in (out / "metrics.jsonl").read_text().splitlines()]
    assert warmup["global_ppo_samples"] == 0 and joint["global_ppo_samples"] == 4*9
    assert joint["global_envs"] == 12 and joint["student_only"]["episodes"] == 1200
    assert joint["mix_i_greedy_episodes"] == 1200 and joint["teacher_only"]["episodes"] == 400
    assert joint["ppo_guard_kl_after"] <= .02 and joint["kl_scope"] == "rank_max"
    assert joint["steps"] == 2*12*128 and joint["student_updates"] == 1
    ck = torch.load(out / "latest.pt", weights_only=True)
    assert ck["config"]["distill_world_size"] == 4 and ck["steps_collected"] == joint["steps"]
    assert ck["mix_g"]["counts"][0] == 2400


def test_synchronized_v4_two_shards(tmp_path, monkeypatch):
    # One real CPU worker with two identical shards. No socket or GPU dependency.
    team = rl_parallel.Team.__new__(rl_parallel.Team)
    team.rank, team.size, team.device = 0, 2, torch.device("cpu")
    team.start()
    monkeypatch.setattr(team, "barrier", lambda: None)
    monkeypatch.setattr(team, "gather", lambda row: [row]*2)
    monkeypatch.setattr(rl_parallel.dist, "broadcast", lambda *a, **kw: None)
    monkeypatch.setattr(team, "_reduce", lambda x, op=None: x if op == rl_parallel.dist.ReduceOp.MAX else x*2)
    out = _exercise(tmp_path, monkeypatch, team, v4=True)
    warm, joint = [json.loads(line) for line in (out/"metrics.jsonl").read_text().splitlines()]
    assert warm["v4_beta"] == 0 and warm["global_ppo_samples"] == 0
    assert joint["v4_beta"] == pytest.approx(2/12) and joint["v4_prior_groups"] == 72
    assert joint["global_envs"] == 6 and joint["global_ppo_samples"] == 18
    assert joint["ppo_guard_kl_after"] <= .02 and joint["kl_scope"] == "rank_max"
    ck = torch.load(out/"student.pt", weights_only=True)
    assert ck["config"]["distill_world_size"] == 2
    assert ck["student"]["spatial_actor.landing_reader.v4_beta"].item() == pytest.approx(2/12)
