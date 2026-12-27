"""Joint policy tests use real controller, packed replay and optimizer, no GPU simulator."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from . import distill, distill_ppo, distill_teacher, gait
from .distill_policy import JointController, JointStudent
from .mix_i import LEVELS, MixI, PointPolicy, impact_costs, roles
from .distill_frames import DepthFrames
from .test_mix_g_train import _Rollout


def test_exit_even_after_failures_and_resume():
    course = MixI(31517, 25, 50_000)
    counts, betas = [], []
    for i in range(1, 1801):
        a = course.current(i)
        assert a.full >= .75 and a.heavy >= .7
        if not a.layout_steps:
            counts.append(a.toys)
            betas.append(a.beta)
            teacher, ppo = roles(100, a.phase, 31517 + a.layout, "cpu")
            assert not (teacher & ppo).any() and teacher.sum() == a.beta * 100
            assert ppo.sum() == {0.: 60, .1: 40, .3: 20}[a.beta]
        course.advance(i, {}, {})
        if i == 509:
            state = course.state_dict()
            with pytest.raises(ValueError):
                MixI(123, 25, 50_000, state)
            course = MixI(31517, 25, 50_000, state)
    assert betas == [.3] * 20 + [.1] * 40 + [0.] * 12
    assert all(set(counts[k:k+12]) == set(LEVELS) for k in range(0, 72, 12))


def test_candidate_credit_only_at_eligible_lifts():
    scores = torch.zeros(3, 4, 49, requires_grad=True)
    support = torch.zeros_like(scores)
    support[:, :2, 1:4] = 1.
    lift = torch.ones(3, 4, dtype=torch.bool)
    lift[:, 1] = False
    lanes = torch.tensor([False, False, True])
    draw = PointPolicy(lanes=lanes, rng=torch.Generator().manual_seed(7))
    index = draw.choose(scores.detach(), support, lift, torch.zeros(3, 3))
    assert 1 <= int(index[2, 0]) <= 3 and draw.active.sum() == 1
    assert torch.isfinite(draw.logp).all() and not draw.logp[:2].any()
    replay = PointPolicy(replay=dict(point_index=draw.index, point_active=draw.active))
    assert torch.equal(replay.choose(scores, support, lift, None), index)
    torch.testing.assert_close(draw.logp, replay.logp)
    batch = dict(ppo_mask=lanes, logp=draw.logp, action=torch.zeros(3, 12),
                 ppo_adv=lanes.float(), ppo_returns=torch.zeros(3), reward=torch.zeros(3),
                 proprio=torch.zeros(3, 44), command=torch.zeros(3, 5), ppo_lane=lanes)
    model = SimpleNamespace(value=lambda *args: torch.zeros(3))
    cfg = distill_ppo.PPOConfig()
    batch["logp"] = batch["logp"] + distill_ppo._log_prob(batch["action"], batch["action"], cfg.std)
    loss, stats = distill_ppo.loss_sums(model, batch["action"], batch, cfg, replay.logp)
    assert stats["ppo_approx_kl"] == 0.
    loss.backward()
    assert scores.grad.nonzero().shape[0] == 3 and scores.grad[2, 0, index[2, 0]] < 0


def test_measured_cost_and_disjoint_masks():
    peak = torch.tensor([[[100., 0., 0., 0.], [0., 0., 100., 0.], [0., 0., 0., 0.]]])
    b = dict(leg_toy_peak_n=peak, landing_error_world=torch.full((1, 3, 4, 2), .03),
             landing_observed=peak > 0, valid=torch.ones(1, 3, dtype=torch.bool),
             takeover=torch.tensor([[True, False, False]]), ppo_lane=torch.tensor([[True, False, True]]))
    assert distill_ppo.policy_mask(b).tolist() == [[False, False, True]]
    cost = sum(impact_costs(b).values())[0]
    assert cost[1] > cost[0] > cost[2] == 0.


class JointRollout(_Rollout):
    """Reuse the synthetic physical labels, but collect real stochastic actor draws."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ppo = kwargs.get("ppo")

    def set_mix_i(self, active, seed):
        self.teacher, self.explore = roles(3, active.phase, seed, "cpu")
        self.demo_count = int(self.teacher.sum())

    @torch.no_grad()
    def collect(self, *args):
        initial, b, scores = super().collect(*args)
        if self.ppo is None:
            return initial, b, scores
        state = initial.clone()
        rows = []
        writes = DepthFrames() if self.model.replay_forecasts else None
        rng = torch.Generator().manual_seed(8)
        for t, done in enumerate(b["done"]):
            obs = {k: b[k][t] for k in ("proprio", "command", "fresh", "depth", "depth_age_s")}
            select = PointPolicy(lanes=self.explore, rng=rng) if self.model.candidates is not None else None
            if writes is not None:
                ids = obs["fresh"].nonzero().flatten()
                writes.append(self.model.window_probabilities(state).flatten(1), ids, ids.tolist())
            mean, state, choice = self.model.sample_inplace(
                obs, state, obs["fresh"].nonzero().flatten(), selection=select)
            action, logp = distill_ppo.sample_action(mean, self.ppo.std, rng)
            row = dict(choice=choice, action=action, logp=logp,
                       foot_read=self.model.foot_memory.cached(state).clone(), takeover=self.teacher)
            if select is None:
                row["ppo_lane"] = self.explore
            else:
                row["logp"] = logp + select.logp
                select.record(row)
            field = getattr(self.model, "risk_field", None)
            if field is not None:
                row["field_features"] = field._last_features.clone()
                if getattr(self.model.spatial_actor, "map_history", False):
                    row["map_read"] = field._last_map_read.clone()
                if field.sweep is not None:
                    row["field_cost"] = field._last_cost.clone()
            rows.append(row)
            state[done] = 0.
        b.update({name: torch.stack([row[name] for row in rows]) for name in rows[0]})
        if writes is not None:
            b["risk_write_frames"] = writes.pack()
        b.update(reward=torch.rand(9, 3), bootstrap=torch.zeros(3))
        if self.model.spatial_actor is not None:
            b.update(candidate_clear=torch.ones(9, 3, 4, 49, dtype=torch.bool),
                     wheel_peak_n=torch.zeros(9, 3, 2), body_peak_n=torch.zeros(9, 3))
        if getattr(self, "fade_distill", False):
            b.update(student_landing_valid=torch.ones_like(b["swing"]),
                     student_landing_error_world=torch.full_like(b["landing_error_world"], .02))
        return initial, b, scores


def _joint_fixture(monkeypatch, tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/t1.xml").write_text("model fixture")
    source = tmp_path / "teacher.pt"
    source.write_text("teacher fixture")
    teacher = SimpleNamespace(sha256=distill.digest(source), settings=dict(gait="trot-precision", duty=.6, speed=1.),
                              teacher_speed=1., frequency=3.2, risk_mix=0., toys=80, adaptive_speed=True, episode_seconds=18,
                              iteration=22408, fan_fov_deg=112, finish_lead_m=.15, toy_shapes="rich")
    env = SimpleNamespace(legs=SimpleNamespace(lo=torch.tensor(gait.LIMITS.T[0]).flatten().float(),
                                              hi=torch.tensor(gait.LIMITS.T[1]).flatten().float()),
                          sim=SimpleNamespace(ticks=0, replays=0), step_dt=.02, max_episode_length=900,
                          resident_mix=True, begin_rollout=lambda iteration: None, fault_stats=lambda: {})
    monkeypatch.setitem(sys.modules, __package__+".distill_env", SimpleNamespace(scene=lambda *a, **k: env))
    monkeypatch.setattr(distill_teacher, "load_teacher", lambda *a, **k: teacher)
    monkeypatch.setitem(sys.modules, __package__+".distill_rollout", SimpleNamespace(Stream=JointRollout))
    monkeypatch.setattr(distill, "_close", lambda env: None)
    return source


@pytest.mark.parametrize("single", [False, True])
def test_joint_learner_resume_and_standalone(monkeypatch, tmp_path, single):
    if single:
        # Match the conditioned H -> I decoder on the small CPU training fixture.
        from . import distill_protocol
        monkeypatch.setitem(distill_protocol.DEFAULT, "F", "conditioned")
    from . import distill_variant
    source = _joint_fixture(monkeypatch, tmp_path)
    old, new = tmp_path / "base", tmp_path / "joint"
    old.mkdir()
    new.mkdir()
    base = ["--toy-root", str(tmp_path), "--device", "cpu", "--no-tensorboard", "--layout-iters", "1",
            "--fast-distill", "--num-envs", "3", "--batch-envs", "2"]
    field = hasattr(JointStudent, "enable_sweep")
    profile = "m" if hasattr(JointStudent, "near_probabilities") else "small"
    variant = distill_variant.VARIANT
    distill.train(distill.options(base + ["--fresh-mix", "--profile", profile, "--variant", variant,
                                          "--out", str(old), "--teacher", str(source), "--until", "1"]), tmp_path)
    flags = ["--risk-field", "--wide-risk"] if field else []
    distill.train(distill.options(base + flags + ["--adaptive-mix", "--mix-i", "--init-student",
                                                 str(old/"latest.pt"), "--until", "4", "--stop-after", "2",
                                                 "--out", str(new)]), tmp_path)
    bounded_resume = base + ["--resume", str(new/"latest.pt"), "--preset", distill.SYNC_PRESET]
    distill.train(distill.options(bounded_resume + ["--stop-after", "3"]), tmp_path)
    saved = torch.load(new/"latest.pt", map_location="cpu", weights_only=True)
    assert saved["iteration"] == 3 and saved["config"]["ppo_reward"] == "impact_v3"
    assert saved["config"]["mixed_schedule"]["end"] == 4
    distill.train(distill.options(bounded_resume), tmp_path)
    rows = [json.loads(line) for line in (new/"metrics.jsonl").read_text().splitlines()]
    assert [r["teacher_probability"] for r in rows] == [.3, .1, .1, 0.]
    assert [r["ppo_samples"] for r in rows] == [9, 9, 9, 18]
    assert all(r["student_updates"] and r["student_phase"] == "joint" for r in rows)
    # No expert, labels, simulation, grid or privileged state at inference.
    controller = JointController.from_checkpoint(new/"student.pt")
    assert controller.policy.profile == profile
    if field:
        assert controller.policy.risk_field.map_mode == "anchored"
        assert all(row["risk_map_mode"] == "anchored" for row in rows)
    from .deploy_check import check
    assert check(controller, 10)["outputs"] == 12

    # The training state has no stored rollout grid. Recreate an unmarked v1
    # checkpoint and verify both paths through the actual resume entry point.
    if field:
        from tools import fork_risk_map
        from .risk_field import LEGACY_VERSION
        monkeypatch.setattr(fork_risk_map, "ROOT", tmp_path)
        legacy = tmp_path / "legacy"
        legacy.mkdir()
        saved["config"].pop("risk_map_mode")
        saved["config"]["risk_field"] = LEGACY_VERSION
        torch.save(saved, legacy / "latest.pt")
        (legacy / "frozen_teacher.pt").write_bytes(source.read_bytes())
        if single:
            single_out = tmp_path / "single"
            cmd = fork_risk_map.fork(legacy / "latest.pt", single_out, batch_envs=2, single_lock=True)
            distill.train(distill.options(["--toy-root", str(tmp_path), "--device", "cpu",
                                           "--no-tensorboard", *cmd[3:]]), tmp_path)
            row = json.loads((single_out / "metrics.jsonl").read_text())
            assert row["iteration"] == 4 and row["action_profile"] == "single_lock"
            assert row["student_updates"] and row["ppo_samples"] == 18
            for name in ("student.pt", "latest.pt"):
                control = JointController.from_checkpoint(single_out / name)
                assert check(control, 10)["outputs"] == 12
                assert not control.policy.foot_memory.action_enabled and not control.policy.future_risk.enabled
                assert control.policy.candidates.conditioned and control.policy.risk_field.sweep is not None
            # Exercise absolute scheduling, log persistence, resume and native
            # export on either side of the final imitation update.
            _resume_fading_arms(tmp_path, legacy, saved)
            _resume_spatial_actor(tmp_path, legacy, saved)
            return
        target = tmp_path / "anchored"
        cmd = fork_risk_map.fork(legacy / "latest.pt", target, batch_envs=2)
        distill.train(distill.options(["--toy-root", str(tmp_path), "--device", "cpu",
                                       "--no-tensorboard", *cmd[3:]]), tmp_path)
        distill.train(distill.options(base + ["--resume", str(legacy / "latest.pt"),
                                              "--preset", distill.SYNC_PRESET]), tmp_path)
        for out in (target, legacy):
            row = json.loads((out / "metrics.jsonl").read_text())
            assert row["iteration"] == 4 and row["risk_map_mode"] == out.name
            assert JointController.from_checkpoint(out / "student.pt").policy.risk_field.map_mode == out.name


def _resume_fading_arms(root, legacy, saved):
    from tools import fork_risk_map
    from .distill_fade import VERSION, teacher_scale

    saved["config"]["mixed_schedule"]["end"] = saved["mix_g"]["until"] = 50000
    saved["iteration"] = saved["mix_g"]["iteration"] = 5998
    saved["steps_collected"] = 5998 * saved["config"]["num_envs"] * saved["config"]["steps"]
    torch.save(saved, legacy / "latest.pt")
    for single in (True, False):
        src = legacy / "latest.pt"
        for i in (5999, 6000):
            out = root / f"fade-{single}-{i}"
            cmd = fork_risk_map.fork(src, out, batch_envs=2, single_lock=single, fade_distill=True,
                                     source_sha256=distill.digest(src), extra_iters=1)
            distill.train(distill.options(["--toy-root", str(root), "--device", "cpu",
                                           "--no-tensorboard", *cmd[3:]]), root)
            row = json.loads((out / "metrics.jsonl").read_text())
            assert row["iteration"] == i and row["teacher_fraction"] == 0.
            assert row["imitation_scale"] == teacher_scale(i) and row["fade_distill"] == VERSION
            assert row["ppo_samples"] == 18 and row["student_updates"] > 0
            policy = JointController.from_checkpoint(out / "student.pt").policy
            assert policy.action_profile == ("single_lock" if single else "conditioned")
            assert policy.risk_field.map_mode == ("legacy" if single else "anchored")
            src = out / "latest.pt"


def _resume_spatial_actor(root, legacy, saved):
    from tools import fork_risk_map
    from .deploy_check import check
    from .distill_fade import teacher_scale

    saved["iteration"] = saved["mix_g"]["iteration"] = 1800
    saved["config"]["layout_iters"] = saved["mix_g"]["layout_iters"] = 25
    saved["steps_collected"] = 1800 * saved["config"]["num_envs"] * saved["config"]["steps"]
    torch.save(saved, legacy / "latest.pt")
    out = root / "k"
    cmd = fork_risk_map.fork(legacy / "latest.pt", out, batch_envs=2, spatial_actor=True, extra_iters=25)
    args = distill.options(["--toy-root", str(root), "--device", "cpu", "--no-tensorboard", *cmd[3:]])
    distill.train(args, root)
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in rows] == list(range(1801, 1826))
    for row in rows:
        assert row["teacher_fraction"] == 0. and row["ppo_action"] == "joint_only"
        assert row["imitation_scale"] == teacher_scale(row["iteration"])
        assert row["ppo_samples"] == 18 and row["student_updates"] > 0
    for name in ("latest.pt", "student.pt"):
        control = JointController.from_checkpoint(out / name)
        assert control.policy.action_profile == "spatial_actor"
        assert check(control, 10)["outputs"] == 12
