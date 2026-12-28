"""Real CPU PPO updates on synthetic trajectories before and after resume."""

from datetime import timedelta
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from t1 import leg_ik

from . import distill, distill_play, rl_finetune as rl
from .distill_policy import JointController
from .rl_gait_course import Course
from .sole_field import pack_sole_labels
from .test_k_stable_config import _record_issued_means
from .test_mix_i import JointRollout


class _Stream(JointRollout):
    def set_rl_roles(self, seed):
        self.stable_k = True
        self.set_mix_i(SimpleNamespace(phase="late"), seed)

    @torch.no_grad()
    def collect(self, steps, control, beta, profile=False):
        assert beta == 0. and control >= rl.V25_RAMP_STEPS and steps == 128
        assert self.gait_weight == 1. and self.ppo.std == .18
        initial, b, scores = super().collect(steps, control, beta, profile)
        b["action"] = torch.where(b["ppo_lane"][..., None], b["action"], b["issued_mean"])
        b["done"][-1] = True
        b["leg_toy_peak_n"][-1, :, 2] = 75.
        b["measured_q"] = self.model.decode(b["action"]) + .01
        for key in ("teacher", "swing", "foothold_delta", "foothold_valid", "landing_error_world",
                    "foot_contact", "landing_rotation", "field_target_frames", "field_valid_frames"):
            b.pop(key)
        # One synthetic contact at the end of each of the three trajectories.
        sole = torch.zeros_like(b["leg_toy_peak_n"])
        sole[-1, :, 2] = 5.
        b.update(sole_toy_peak_n=sole, sole_surface_peak_n=sole.clone(), sole_xy=torch.zeros(*sole.shape, 2))
        pose = torch.zeros_like(sole)
        pose[..., 2] = 1.
        b.update(pack_sole_labels(b, pose, fine=True))
        for part, cell in (("sole", 92), ("leg", 60)):
            idx = torch.zeros(12, 3, dtype=torch.long)
            idx[2] = cell
            b[f"fork_{part}_index"] = idx
            b[f"fork_{part}_target"] = idx > 0
            b[f"fork_{part}_weight"] = (idx > 0).float() * b["valid"].sum() / 3
        b["fork_sole_rank"] = b["fork_sole_weight"] > 0
        greedy = dict(episodes=123, goals=100, falls=3, outside=20, faults=0, gentle_goals=42)
        scores.update(teacher_only={"episodes": 0}, gait_leg_ticks=128*4, gait_consistency=.75,
                      domain={"mix_i_greedy_" + k: v for k, v in greedy.items()})
        return initial, b, scores


def _mock_lab(monkeypatch, stream=_Stream):
    lo, hi = leg_ik.limits(torch.empty(()))

    def scene(args, seed, toys, teacher, **kwargs):
        assert teacher is None and toys in (4, 8) and args.gait_guidance
        assert args.mixed_layout.full == args.mixed_layout.heavy == 1.
        return SimpleNamespace(legs=SimpleNamespace(lo=lo.flatten(), hi=hi.flatten()),
                               sim=SimpleNamespace(replays=0), begin_rollout=lambda i: None,
                               fault_stats=lambda: {})

    _record_issued_means(monkeypatch)
    monkeypatch.setitem(sys.modules, __package__ + ".distill_rollout", SimpleNamespace(Stream=stream))
    monkeypatch.setitem(sys.modules, __package__ + ".distill_env", SimpleNamespace(scene=scene))
    monkeypatch.setattr(distill, "resolve_toy", lambda r: r)
    monkeypatch.setattr(distill, "_close", lambda env: None)
    monkeypatch.setattr(distill, "_launch", lambda args, root, runner: runner())


def test_scratch_update_then_resume_and_play(monkeypatch, tmp_path):
    root, out = Path(__file__).resolve().parents[3], tmp_path / "direct"
    _mock_lab(monkeypatch)
    cmd = ["--direct-gait", "--toy-root", str(root), "--device", "cpu", "--num-envs", "3",
           "--batch-envs", "2", "--out", str(out)]
    rl.main(cmd + ["--iters", "1"])
    rl.main(cmd + ["--resume", "--iters", "2"])

    rows = [json.loads(row) for row in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in rows] == [1, 2]
    for r in rows:
        assert r["teacher_fraction"] == r["imitation_scale"] == 0.
        assert r["gait_stage"] == 1 and r["gait_consistency"] == .75 and r["ppo_std"] == .18
        assert r["ppo_samples"] == 18 and r["student_only"]["episodes"] == 123
        assert r["rl_delta_actor_l2"] > 0. and r["rl_delta_critic_l2"] > 0.
        assert r["rl_delta_path_risk_l2"] > 0. and r["rl_delta_risk_field_l2"] > 0.
        assert r["rl_delta_aux_foothold_l2"] == 0. and "joint_loss" not in r
        assert 0. <= r["ppo_exact_kl_after"] <= .02
    policy = JointController.from_checkpoint(out / "student.pt").policy
    assert policy.profile == "paper" and policy.risk_field.path_footholds
    for name in ("student.pt", "latest.pt"):
        path = out / name
        _, ck = distill.read_student(path)
        spec = ck["config"]["rl_finetune"]
        assert spec["source_sha256"] is None and spec["initialization"] == "random"
        course = Course.restore(ck)
        assert course.iteration == 2 and course.pending[0][0] == 246
        opts = distill_play.options(["--checkpoint", str(path), "--toy-root", str(root)])
        play = distill_play.configuration(opts, ck)
        assert play.toys == course.previous().toys and play.full_share == play.heavy_probability == 1.


def _gloo_worker(rank, out, store):
    # Exercise exactly the training function invoked by NCCL workers. Force
    # unequal local returns even if both tiny shards pick the same PPO lanes.
    live = []

    class LocalStream(_Stream):
        def collect(self, *args, **kwargs):
            live.append(self.model)
            state, batch, scores = super().collect(*args, **kwargs)
            if rank:
                batch["reward"].neg_()
                scores["gait_consistency"] = .50
                scores["domain"]["mix_i_greedy_gentle_goals"] = 41
            return state, batch, scores

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        with pytest.MonkeyPatch.context() as patch:
            _mock_lab(patch, LocalStream)
            root = Path(__file__).resolve().parents[3]
            args = rl.options(["--direct-gait", "--toy-root", str(root), "--device", "cpu",
                               "--num-envs", "3", "--batch-envs", "2", "--iters", "1",
                               "--gpus", "1,3", "--out", str(out)])
            rl._execute(args, rl.rl_parallel.Team("cpu"))
        # Only rank zero writes this file. Compare each rank's live model to it
        # byte for byte after the synchronized optimizer and KL decision.
        saved = torch.load(out / "student.pt", map_location="cpu", weights_only=True)["student"]
        assert len(live) == 1
        for key, tensor in live[0].state_dict().items():
            assert torch.equal(tensor, saved[key]), key
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU distributed backend unavailable")
def test_two_shard_scratch_update(monkeypatch, tmp_path):
    try:
        interfaces = socket.if_nameindex()
    except PermissionError:
        pytest.skip("This sandbox denies interface enumeration required by Gloo")
    if any(name == "lo" for _, name in interfaces):
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    out = tmp_path / "shared"
    out.mkdir()
    torch.multiprocessing.spawn(_gloo_worker, args=(out, (tmp_path / "store").as_uri()), nprocs=2)
    secondary = out / "rank-01"
    assert not (secondary / "latest.pt").exists() and not (secondary / "student.pt").exists()
    rows = [json.loads(f.read_text()) for f in (out / "metrics.jsonl", secondary / "worker.jsonl")]
    assert rows[0]["seed"] != rows[1]["seed"]
    assert rows[0]["ppo_exact_kl_after"] == rows[1]["ppo_exact_kl_after"] <= .02
    for rank, row in enumerate(rows):
        assert row["rank"] == rank and row["world_size"] == 2 and row["global_envs"] == 6
        assert row["ppo_samples"] == 18 and row["global_ppo_samples"] == 36
        assert row["global_valid_samples"] == 54 and row["gait_leg_ticks"] == 1024
        assert row["student_only"]["episodes"] == 246 and row["student_only"]["gentle_goals"] == 83
        assert row["gait_consistency"] == .625 and row["rl_delta_actor_l2"] > 0.
