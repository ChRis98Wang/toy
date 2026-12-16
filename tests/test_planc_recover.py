"""Guarded teacher recovery with synthetic CPU data only."""
import json
from types import SimpleNamespace

import pytest
import torch

import planc_recover as recovery


class Env:
    def __init__(self, fault=None):
        self.fault, self.tick = fault, 0

    def observations(self):
        x = torch.randn(16, 187)
        return {"teacher": x, "critic": x}

    def step(self, action):
        self.tick += 1
        obs = self.observations()
        reward = 1.0 - action.square().mean(-1)
        done = torch.zeros(16, dtype=torch.bool)
        if self.fault == "reward" and self.tick == 3:
            reward[7] = torch.nan
        if self.fault == "last_obs" and self.tick == 24:
            obs["teacher"][3, 42] = torch.inf
        self.planc_info = {"progress": reward, "error_m": torch.full((16, 4), torch.nan)}
        return obs, reward, done, done, {}


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    pytest.importorskip("rsl_rl")
    from planc_ppo.learning import Learner

    root = tmp_path_factory.mktemp("teacher")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        env = Env()
        obs = env.observations()
        learner = Learner(obs, stage="teacher", asset_sha256="fixture")
        learner.update(env, obs)
        learner.save(root)
    return root / "latest.pt"


def test_discover_requires_exactly_one_run(tmp_path):
    for i in range(2):
        root = tmp_path / str(i)
        root.mkdir()
        (root / "metrics.jsonl").write_text(json.dumps(dict(
            stage="teacher", iteration=7, num_envs=16, steps_per_env=24)) + "\n")
        if i == 0:
            assert recovery.discover(tmp_path, 7, 16) == root
    with pytest.raises(SystemExit, match="--from-run"):
        recovery.discover(tmp_path, 7, 16)


@pytest.mark.parametrize("fault", ["sigma", "moments", "variance"])
def test_verified_parent_only(tmp_path, source, fault):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "latest.pt").write_bytes(source.read_bytes())
    broken = tmp_path / "broken"
    broken.mkdir()
    state = torch.load(source, map_location="cpu", weights_only=True)
    if fault == "sigma":
        state["actor"]["distribution.log_std_param"][1] = torch.nan
    elif fault == "variance":
        state["critic"]["obs_normalizer._var"][0, 1] = -1.
    else:
        state["optimizer"]["state"].clear()
    torch.save(state, broken / "latest.pt")
    cfg = dict(asset_sha256="fixture", experiment=dict(source_sha256=recovery.digest(source)))
    path, restored, _ = recovery.select_checkpoint(broken, cfg)
    assert path == parent / "latest.pt" and restored["iteration"] == 1
    with pytest.raises((ValueError, FloatingPointError)):
        recovery.select_checkpoint(broken, cfg, broken / "latest.pt")
    cfg["experiment"]["source_sha256"] = "wrong"
    with pytest.raises(SystemExit, match="No verified parent"):
        recovery.select_checkpoint(broken, cfg)


@pytest.mark.parametrize("fault", ["reward", "last_obs", "gradient", None])
def test_guarded_resume(tmp_path, source, fault):
    from planc_ppo.learning import Learner
    signature = recovery.digest(source)
    args = SimpleNamespace(lr=1e-4, std_min=.02, std_max=.25, entropy_coef=0.)
    cls = recovery.guarded_class(Learner, args, tmp_path)
    env = Env(fault)
    with torch.random.fork_rng(devices=[]):
        obs = env.observations()
        learner = cls(obs, stage="teacher", asset_sha256="fixture", resume=source)
        assert learner.lr == learner.algo.learning_rate == args.lr
        assert all(g["lr"] == args.lr for g in learner.optimizer.param_groups)
        if fault == "gradient":
            learner.actor.distribution.log_std_param.register_hook(lambda g: g * torch.nan)
        if fault:
            before = [p.detach().clone() for p in learner.actor.parameters()]
            with pytest.raises(FloatingPointError):
                learner.update(env, obs)
            report = json.loads((tmp_path / "failure.json").read_text())
            assert report["iteration"] == 2
            if fault == "reward":
                assert report["rollout_step"] == 3
                assert report["nonfinite_reward_terms"] == {"progress": [[7]]}
            elif fault == "last_obs":
                assert report["rollout_step"] == 24 and "[3, 42]" in report["cause"]
            else:
                assert report["minibatch"] == 1 and "log_std_param.grad" in report["cause"]
            assert all(torch.equal(a, b) for a, b in zip(before, learner.actor.parameters()))
        else:
            _, row = learner.update(env, obs)
            assert row["iteration"] == 2 and row["grad_batches"] == 20
            assert row["adam_lr"] == args.lr and row["entropy_coef"] == 0.
            assert .02 <= row["sigma_geo"] <= .250001
            learner.save(tmp_path)
            assert (tmp_path / "policy.pt").is_file()
            assert not (tmp_path / "failure.json").exists()
    assert recovery.digest(source) == signature
