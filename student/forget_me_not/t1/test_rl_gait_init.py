"""CPU checks for the scratch V2 policy, including the actual inference API."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from . import deploy_check, distill, mix_i, rl_finetune
from .distill_policy import JointController
from .packed import packed_replay
from .rl_gait_init import fresh
from .test_k_actor import _collect


def _args(**changes):
    defaults = dict(toy_root=Path(__file__).resolve().parents[3], seed=31517, num_envs=2560,
                    device="cpu", batch_envs=32, plan=True, std=None, target_kl=None)
    return SimpleNamespace(**(defaults | changes))


def test_untrained_v2_independent_of_batch_and_checkpoint(monkeypatch):
    def no_weights(*args, **kwargs):
        pytest.fail("Scratch initialization cannot read a checkpoint")

    monkeypatch.setattr(torch, "load", no_weights)
    rng = torch.get_rng_state()
    m, ck = fresh(_args())
    other, _ = fresh(_args(num_envs=1024, batch_envs=64))
    assert torch.equal(torch.get_rng_state(), rng)
    for k, v in other.state_dict().items():
        assert torch.equal(v, m.state_dict()[k])
    assert ck["iteration"] == 0 and ck["sha256"] is None
    assert ck["profile"] == "paper" and ck["frequency"] == 3.2
    assert rl_finetune.experiment(ck) == "K-Footholds-V2"
    cfg = ck["config"]
    assert cfg["num_envs"] == 2560 and cfg["gait"] == "trot-precision"
    assert cfg["ppo"]["std"] == .18 and cfg["ppo"]["target_kl"] == .02
    assert cfg["vision_dr"] == "v25" and cfg["dr_profile"] == "deploy"
    assert not {"teacher", "teacher_sha256", "teacher_iteration", "initial_student"} & cfg.keys()
    demos, explore = mix_i.roles(cfg["num_envs"], "late", cfg["seed"], "cpu")
    assert not demos.any() and explore.sum() == 1536
    assert m.spatial_actor.inputs == "full" and m.spatial_actor.motion is not None
    assert m.risk_field.detach_memory and m.risk_field.path_footholds
    assert m.plan_action is m.candidates is None
    assert all(p.requires_grad for p in m.critic.parameters())
    output = m.actor.module[-1]
    assert output.out_features == 12 and not output.bias.any()
    torch.testing.assert_close(output.weight.norm(dim=1), torch.full((12,), .01))


def test_sensor_only_v2_replay_and_strict_deploy_roundtrip(tmp_path):
    m, ck = fresh(_args())
    state = m.initial(3)
    b, issued, _ = _collect(m, state)
    out = packed_replay(m, state, b)
    torch.testing.assert_close(out["mean"], issued, atol=1e-5, rtol=1e-4)
    # The tiny synthetic camera clip contains no valid toy evidence. Exercise
    # the reader separately with an observed map, retaining the gradient cut.
    b["map_read"] = torch.rand_like(b["map_read"]).requires_grad_()
    packed_replay(m, state, b)["mean"].square().sum().backward()
    assert b["map_read"].grad is None
    assert m.actor.module[-1].weight.grad.abs().sum()
    assert m.spatial_actor.landing_reader.query.weight.grad.abs().sum()
    for module in (m.risk_field, m.future_risk):
        assert all(p.grad is None for p in module.parameters())

    path = tmp_path / "student.pt"
    ck.pop("sha256")
    distill.save(path, dict(ck, student=m.state_dict()))
    restored, saved = distill.read_student(path)
    assert saved["config"] == ck["config"]
    for k, v in restored.state_dict().items():
        assert torch.equal(v, m.state_dict()[k])
    result = deploy_check.check(JointController.from_checkpoint(path), ticks=5)
    assert result["outputs"] == 12 and not result["actuator_io"]
    assert result["stale_tof_rejected"] and result["deterministic_reset"]


def test_reject_other_robot(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/t1.xml").write_text("<mujoco/>")
    with pytest.raises(ValueError, match="robot XML"):
        fresh(_args(toy_root=tmp_path))
