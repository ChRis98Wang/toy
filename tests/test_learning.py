"""RSL-RL CPU updates using synthetic feedback only. No T1 simulation or scores."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from planc_ppo.train import options


def test_registered_entry_points(tmp_path):
    from planc_ppo.tasks import TASKS

    usd = tmp_path / "dummy.usda"
    usd.touch()
    common = ["--asset", str(usd), "--out", str(tmp_path)]
    for stage, name, students in (("teacher", "Teacher", "A"), ("distill", "Distill", "AB"),
                                  ("finetune", "Finetune", "AB")):
        for student in students:
            suffix = "" if stage == "teacher" else "-" + student
            task = f"QYRO-T1-PLANC-{name}{suffix}-v0"
            assert TASKS[task] == (stage, student)
            source = [] if stage == "teacher" else [
                "--teacher" if stage == "distill" else "--init-from", str(usd)]
            args = options(None, common + ["--task", task] + source)
            short = options(stage, common + ["--student", student] + source)
            assert vars(args) == vars(short)
            assert args.noise == (.01 if stage == "finetune" else 0.)
    b = ["--task", "QYRO-T1-PLANC-Distill-B-v0"]
    for bad in (b, b + ["--student", "A", "--teacher", str(usd)], b + ["--init-from", str(usd)],
                ["--layout-seed", "301"], ["--layout-seed", "450"], ["--teacher", str(usd)],
                ["--unique", "left", "--toys", "4"], ["--unique", "right", "--start-stop"]):
        with pytest.raises(SystemExit):
            options(None, common + bad)
    with pytest.raises(SystemExit):
        options("finetune", common + b + ["--resume", str(usd)])


class SyntheticEnv:
    """Vector API fixture. The next observation and reward both depend on the action."""
    cfg = SimpleNamespace(is_finite_horizon=False)

    def reset(self):
        self.i = 0
        self.features = torch.randn(64, 187)
        self.actions = []
        self.views = []
        return self.obs(), {}

    def obs(self):
        return {"teacher": self.features, "critic": self.features,
                "student_a": self.features[:, :131], "student_b": self.features[:, :151]}

    def step(self, action):
        assert action.shape == (64, 12)
        self.views.append(self.features.clone())
        self.actions.append(action.clone())
        reward = 1 - (action - self.features[:, :12].tanh()).square().mean(-1)
        self.i += 1
        ending = (torch.arange(64) + self.i) % 13
        goal, timeout = ending == 0, ending == 1
        self.features[:, :12] = .8 * self.features[:, :12] + action
        self.features[goal | timeout] = torch.randn_like(self.features[goal | timeout])
        valid = goal[:, None].expand(-1, 4)
        err = valid.float().mul(.025).masked_fill(~valid, torch.nan)
        return self.obs(), reward, goal, timeout, {"planc": dict(
            goal=goal, events=timeout, fall=torch.zeros_like(goal), measured=valid, error_m=err,
            missed=torch.zeros_like(valid), safe=valid)}


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    pytest.importorskip("rsl_rl")
    from planc_ppo.learning import fit

    root = tmp_path_factory.mktemp("synthetic")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for stage, student, options_ in [
            ("teacher", "A", {}),
            *(("distill", s, dict(teacher=root / "teacherA/latest.pt")) for s in "AB"),
            *(("finetune", s, dict(init_from=root / f"distill{s}/latest.pt")) for s in "AB")
        ]:
            out = root / (stage + student)
            row = fit(SyntheticEnv(), stage=stage, student=student, domain="synthetic", iters=1,
                      asset_sha256="fixture", out=out, profile=True, **options_)
            assert row["grad_norm"] > 0 and row["grad_norm"] <= 1.001
            assert 0 < row["grad_active_batches"] <= row["grad_batches"]
            assert row["grad_batches"] == (4 if stage == "distill" else 20)
            assert row["chain_wall_s"] >= row["run_wall_s"] > 0
            if stage != "teacher":
                assert row["chain_wall_s"] > row["run_wall_s"]
            assert row["env_step_ms"] > 0 and row["update_ms"] > 0
            assert row["steps_per_env"] == (120 if stage == "distill" else 24)
            assert row["mean_landing_error_m"] == pytest.approx(.025)
            assert row["episodes"] > 0 and 0 < row["clean_goal_rate"] < 1
            assert json.loads((out / "metrics.jsonl").read_text()) == row
        yield root
    finally:
        torch.set_num_threads(threads)


def test_student_rollouts_and_teacher_freeze(chain):
    from planc_ppo.learning import Learner, checkpoint

    teacher_path = chain / "teacherA/latest.pt"
    teacher = checkpoint(teacher_path)["actor"]
    distill = checkpoint(chain / "distillA/latest.pt")
    for key in teacher:
        assert torch.equal(teacher[key], distill["frozen_teacher"][key])
    assert "frozen_teacher" not in checkpoint(chain / "finetuneA/latest.pt")
    env = SyntheticEnv()
    obs, _ = env.reset()
    learner = Learner(obs, stage="distill", teacher=teacher_path, domain="synthetic", asset_sha256="fixture")
    assert not learner.teacher.training
    assert not any(p.requires_grad for p in learner.teacher.parameters())
    before = learner.actor.as_jit().eval()
    _, row = learner.update(env, obs)
    assert row["huber_loss"] > 0
    with torch.no_grad():
        visited = torch.stack(env.views)
        executed = torch.stack(env.actions)
        torch.testing.assert_close(executed, before(visited[..., :131]).clamp(-1, 1))
        torch.testing.assert_close(learner.labels, learner.teacher({"teacher": visited}))
        assert not torch.allclose(executed, learner.labels.clamp(-1, 1))


@pytest.mark.parametrize("name", ["teacherA", "distillA", "distillB", "finetuneA", "finetuneB"])
def test_resume_export_and_views(chain, name):
    from planc_ppo.learning import Learner, checkpoint, load_policy

    path = chain / name / "latest.pt"
    state = checkpoint(path)
    actor, key = load_policy(path)
    assert not any(p.requires_grad for p in actor.parameters())
    scripted = torch.jit.load(str(path.with_name("policy.pt")))
    env = SyntheticEnv()
    obs, _ = env.reset()
    run = Learner(obs, stage=state["stage"], student=state["student"], resume=path,
                  domain="synthetic", asset_sha256="fixture")
    assert run.iteration == 1 and run.key == key
    assert run.optimizer.state_dict()["state"]
    with torch.no_grad():
        expected = run.actor(obs)
        torch.testing.assert_close(actor(obs[key]), expected)
        torch.testing.assert_close(scripted(obs[key]), expected)
        extreme = obs[key] * 1e4
        assert actor.obs_normalizer(extreme).abs().max() == 10.
        torch.testing.assert_close(scripted(extreme), run.actor({key: extreme}))
        changed = {k: v.clone() for k, v in obs.items()}
        for k in ("teacher", "critic", "student_b"):
            changed[k][:, 131] += .03
        if key == "student_a":
            assert torch.equal(run.actor(changed), expected)
        if key == "student_b":
            assert (run.actor(changed) - expected).abs().max() > 1e-6
    if name == "teacherA":
        _, row = run.update(env, obs)
        assert row["iteration"] == 2 and row["grad_norm"] > 0


def test_weight_isolation(chain):
    from planc_ppo.learning import Learner, checkpoint

    assert "t1.learner" not in sys.modules
    obs, _ = SyntheticEnv().reset()
    wrong = chain / "old.pt"
    torch.save({"actor": {}, "format": "other"}, wrong)
    with pytest.raises(ValueError, match="PLANC"):
        checkpoint(wrong)
    source = chain / "distillA/latest.pt"
    for bad in [dict(stage="teacher", resume=source), dict(stage="distill", teacher=source),
                dict(stage="finetune", init_from=source, student="B")]:
        with pytest.raises(ValueError, match="matching actor"):
            Learner(obs, **bad, domain="synthetic", asset_sha256="fixture")
    for domain, asset in [("isaaclab", "fixture"), ("synthetic", "different")]:
        with pytest.raises(ValueError, match="asset mismatch"):
            Learner(obs, stage="finetune", init_from=source, domain=domain, asset_sha256=asset)
