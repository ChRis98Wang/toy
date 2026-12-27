"""Exercise the actual learner and checkpoint boundary with synthetic CPU rollouts."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from . import distill, distill_play, distill_teacher, gait
from .distill_aux import _support_loss
from .distill_policy import JointController
from . import test_distill_d_replay


def test_foreground_and_missing_frame_mask():
    logits = torch.zeros(2, 2, 196, requires_grad=True)
    raised = torch.zeros(2, 2, 324, dtype=torch.bool)
    raised[0, 0, 40] = True
    frames = torch.tensor([[[True], [False]], [[False], [False]]])
    _support_loss(logits, raised, frames, 1.).backward()
    assert (logits.grad > 0).sum() == 9
    assert (logits.grad < 0).sum() == 187
    assert not logits.grad[1].any() and not logits.grad[:, 1].any()


def test_distill_upgrade_and_ppo_guards(tmp_path):
    base = ["--toy-root", ".", "--adaptive-mix", "--teacher", "teacher.pt"]
    for flag in ("--no-precision-distill", "--vision-dr off", "--toys 8", "--anneal-iters 20"):
        with pytest.raises(SystemExit):
            distill.options(base + ["--fresh-mix", *flag.split()])
    for variant in "ABCDEF":
        args = distill.options(base + ["--fresh-mix", "--variant", variant])
        assert args.precision_distill and args.progressive_dr
        assert (args.num_envs, args.steps, args.demo_fraction, args.risk_weight) == (2048, 128, 0., 0.)
        assert (args.terrain_weight, args.foothold_weight, args.delta_weight) == (.02, .01, .3)
        assert distill._adaptive_schedule(args, {}, None)[-1].current(1).beta == 1.
    args = distill.options(base + ["--ppo-from", "student.pt"])
    with pytest.raises(ValueError, match="graduated"):
        distill._adaptive_schedule(args, {"config": {}}, None)


class _Rollout:
    def __init__(self, env, teacher, model, seed, vision_dr, **kwargs):
        self.model, self.demo_count = model, 0

    def start_layout(self, seed, heavy):
        pass

    @torch.no_grad()
    def collect(self, steps, control_steps, beta, profile):
        replay = test_distill_d_replay.FootMemoryReplayTest()
        replay.setUp()
        b = replay.batch
        state = self.model.initial(3)
        choices, reads = [], []
        fields, costs, features, alarms = [], [], [], []
        for tick, done in enumerate(b["done"]):
            obs = {k: v[tick] for k, v in b.items() if k != "done"}
            _, state, aux = self.model.act(**obs, state=state)
            choices.append(aux["choice"])
            if self.model.future_risk.windows is not None:
                alarms.append(self.model.window_probabilities(state)[:, 2:, :, 1] >= .1)
            if self.model.risk_field is not None:
                fields.append(self.model.risk_field_grid(state).clone())
                if "field_cost" in aux:
                    costs.append(aux["field_cost"])
                features.append(aux["field_features"])
            reads.append(self.model.foot_memory.cached(state).clone())
            state[done] = 0.
        b.update(choice=torch.stack(choices), foot_read=torch.stack(reads))
        if alarms:
            b["issued_alarms"] = torch.stack(alarms)
        if fields:
            times = torch.arange(9)[:, None]
            ids = torch.where(b["fresh"], times, 9).T.sort(1).values[:, :3].T
            grids = torch.stack(fields)[ids.clamp_max(8), torch.arange(3)]
            if costs:
                b["field_cost"] = torch.stack(costs)
            b.update(field_grid_frames=grids.half(),
                     field_features=torch.stack(features), field_valid_frames=ids < 9,
                     field_target_frames=torch.zeros_like(grids[:, :, 0]))
            if getattr(self.model.spatial_actor, "wheel_risk", False):
                b["field_target_frames"] = torch.zeros_like(grids[:, :, :3])
        valid = torch.ones_like(b["done"])
        z = torch.zeros_like(valid, dtype=torch.float)
        teacher = self.model.home + torch.randn(9, 3, 12) * .02
        takeover = torch.full_like(valid, beta == 1.)
        takeover[:, 0] = beta > 0.
        swing = torch.zeros(9, 3, 4, dtype=torch.bool)
        swing[1:4] = True
        b.update(valid=valid, teacher=teacher, swing=swing, takeover=takeover,
                 motion=torch.zeros(9, 3, 3), measured_q=teacher+.01,
                 terrain_target=torch.zeros(9, 3, 324), leg_toy_peak_n=torch.zeros(9, 3, 4),
                 foothold_delta=torch.zeros(9, 3, 4, 2), foothold_valid=torch.ones_like(swing),
                 foot_contact=~swing, landing_rotation=torch.eye(3)[:2].repeat(9, 3, 1, 1),
                 landing_error_world=torch.full((9, 3, 4, 2), .01),
                 toy_events=z, toy_contact_s=z, episode_peak_toy_force_n=z)
        if self.model.candidates is not None:
            b.update(liftoff=swing & ~swing.roll(1, 0), candidate_clear=torch.ones(9, 3, 4, 49, dtype=torch.bool),
                     candidate_goal=torch.zeros(9, 3, 4, 2))

        def report(n):
            return dict(episodes=n, goals=n, gentle_goals=n, faults=0, events_per_episode=0., mean_peak_n=0.)
        return self.model.initial(3), b, dict(**report(300 if beta < 1 else 0), teacher_only=report(100),
                                             teacher_fraction=takeover.float().mean().item(), domain={})


def test_train_handoff_save_play_and_resume(monkeypatch, tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/t1.xml").write_text("model fixture")
    source = tmp_path / "teacher.pt"
    source.write_text("teacher fixture")
    teacher = SimpleNamespace(sha256=distill.digest(source), settings=dict(gait="trot-precision", duty=.6, speed=1.),
                              teacher_speed=1., frequency=3.2, risk_mix=0., toys=80, adaptive_speed=True,
                              iteration=22408, fan_fov_deg=112, finish_lead_m=.15, toy_shapes="rich")
    env = SimpleNamespace(legs=SimpleNamespace(lo=torch.tensor(gait.LIMITS.T[0]).flatten().float(),
                                              hi=torch.tensor(gait.LIMITS.T[1]).flatten().float()),
                          sim=SimpleNamespace(ticks=0, replays=0), step_dt=.02, max_episode_length=900,
                          resident_mix=True, begin_rollout=lambda iteration: None, fault_stats=lambda: {})
    monkeypatch.setitem(sys.modules, __package__+".distill_env", SimpleNamespace(scene=lambda *a, **k: env))
    monkeypatch.setattr(distill_teacher, "load_teacher", lambda *a, **k: teacher)
    monkeypatch.setitem(sys.modules, __package__+".distill_rollout", SimpleNamespace(Stream=_Rollout))
    monkeypatch.setattr(distill, "_close", lambda env: None)
    out = tmp_path / "new"
    out.mkdir()
    base = ["--toy-root", str(tmp_path), "--device", "cpu", "--profile", "small", "--no-tensorboard",
            "--layout-iters", "1", "--fast-distill", "--num-envs", "3"]
    args = distill.options(base + ["--fresh-mix", "--adaptive-mix", "--variant", "E",
                                   "--out", str(out), "--teacher", str(source), "--until", "5", "--stop-after", "3"])
    distill.train(args, tmp_path)
    latest = out / "latest.pt"
    args = distill.options(base + ["--resume", str(latest), "--preset", distill.SYNC_PRESET])
    distill.train(args, tmp_path)
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["teacher_probability"] for r in rows] == [1., 1., 1., .6, .6]
    assert [r["future_risk_samples"] > 0 for r in rows] == [False, False, False, True, True]
    assert all(r["support_bce"] > 0 and r["student_updates"] == 1 for r in rows)
    assert [r["landing_observed_count"] for r in rows] == [0, 0, 0, 8, 8]
    assert rows[-1]["landing_observed_error_cm"] == pytest.approx(2 ** .5)
    assert rows[-1]["landing_plan_loss"] > 0
    assert rows[-1]["candidate_count"] > 0
    assert rows[-1]["candidate_top1_safe_rate"] == 1.
    assert not rows[-1]["mix_v2_ppo_ready"] and not (out / "ppo-ready.pt").exists()
    JointController.from_checkpoint(out/"student.pt")
    ck = torch.load(latest, map_location="cpu", weights_only=True)
    assert ck["mix_g"]["iteration"] == 5 and ck["mix_g"]["stage"] == 1
    play = distill_play.configuration(distill_play.options(["--toy-root", ".", "--checkpoint", str(latest)]), ck)
    assert (play.seed, play.toys) == (rows[-1]["seed"], rows[-1]["toys"])
    new = tmp_path / "transfer"
    new.mkdir()
    args = distill.options(base + ["--adaptive-mix", "--init-student", str(latest),
                                   "--out", str(new), "--until", "2", "--stop-after", "1"])
    distill.train(args, tmp_path)
    _, transfer = distill.read_student(new/"latest.pt")
    assert transfer["config"]["initial_student"]["iteration"] == 5
    assert transfer["config"]["mixed_variant"] == "E"
    assert transfer["iteration"] == 1 and transfer["mix_g"]["stage"] == 0
