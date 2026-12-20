"""Parity and dependency boundary for the exported simulation policy."""

import subprocess
import sys

import pytest
import torch

from t1.eth.heightmap import HeightMap
from t1.eth.rotations import so3_exp
from t1.learner import Learner
from t1.task import ACTION_CONTRACT, Task
from tools.export_policy import export_policy


@pytest.mark.parametrize("gait", ["trot", "cat-smooth"])
@torch.no_grad()
def test_standalone_policy_matches_learner(tmp_path, monkeypatch, gait):
    torch.manual_seed(317)
    task = Task("cpu", toys=16, gait=gait)
    agent = Learner(task, "cpu", hidden=32)

    def forbidden(*args, **kwargs):
        raise AssertionError("Direct inference must not request a reference or foothold plan")

    for name in ("aim", "safe_target"):
        monkeypatch.setattr(task, name, forbidden, raising=False)
    monkeypatch.setattr(task.gait, "reference", forbidden, raising=False)

    # Exercise nonzero predicted offsets, all three normalizers and saturating outputs.
    agent.fpm.net[-1].weight.normal_(std=0.005)
    agent.policy.net[-1].weight.normal_(std=0.04)
    agent.policy.net[-1].bias[-2:] = torch.tensor([10., -10.])
    for norm in (agent.fpm.norm, agent.policy.obs_norm, agent.policy.extra_norm):
        norm.update(torch.randn(50, norm.mean.numel()) * 0.6 + 0.3)
    state = agent.state_dict()
    assert state["action_contract"] == ACTION_CONTRACT
    # A minimal actor/FPM snapshot must also work without optimizer or training networks.
    snapshot = {k: state[k] for k in ("action_contract", "policy", "fpm")}
    checkpoint = tmp_path / "checkpoint.pt"
    ck = dict(format="qyro_t1_tgi_v1", learner=snapshot)
    if gait == "cat-smooth":
        ck["task"] = dict(gait=gait)
        snapshot["gait"] = gait
    torch.save(ck, checkpoint)
    export_policy(checkpoint, tmp_path / "policy.ts")

    exported = torch.jit.load(str(tmp_path / "policy.ts"))
    assert exported.gait_name == gait and exported.gait_hz == task.gait.hz
    cases = []
    for n in (4, 1):
        p = torch.tensor([[0.48, -0.08, 0.39], [1.7, 0.21, 0.42], [2.35, 0., 0.38], [0.3, -0.3, 0.41]])[:n]
        R = so3_exp(torch.randn(n, 3) * torch.tensor([0.12, 0.08, 1.5]))
        q = task.home + torch.randn(n, 14) * 0.05
        S = (p, R, torch.randn(n, 3), torch.randn(n, 3), q, torch.randn_like(q))
        prev, phase, remaining = torch.randn(n, 12) * 0.1, torch.rand(n), torch.linspace(0.2, 7., n)
        if n == 1:
            # Change grid size, origin and resolution. Include out-of-bounds patch samples.
            task.hm = HeightMap(torch.rand(15, 23) * 0.2, (0.21, -0.33), 0.029)
        hm = task.hm
        for _ in range(2):
            obs = task.proprio(S, prev, phase, remaining)
            assert obs.shape == (n, 56) and agent.fpm(obs).abs().max() > 0.
            inputs = (obs, task.feet(S)[..., :2], p, R, hm.h, torch.tensor([hm.ox, hm.oy]), hm.res)
            action = agent.act(S, prev, phase, remaining=remaining)
            torch.testing.assert_close(action[:, -1], task.action_low[-1].expand(n))
            cases.append((inputs, (action, task.targets(phase, action))))
            prev, phase, remaining = action, task.advance(phase), remaining - 0.02

    # Isolate the runtime from the repository, XML, simulation and training imports.
    torch.save(cases, tmp_path / "cases.pt")
    subprocess.run([sys.executable, "-I", "-c", """
import sys
import torch
model = torch.jit.load("policy.ts", map_location="cpu")
assert set(dict(model.named_children())) == {"policy", "fpm"}
assert not any(p.requires_grad for p in model.parameters())
for inputs, expected in torch.load("cases.pt", weights_only=True):
    actual = model(*inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
assert not {"t1", "mjlab", "mujoco", "warp"}.intersection(sys.modules)
"""], cwd=tmp_path, check=True)


@pytest.mark.parametrize("contract", [None, "world_ik_v1"])
def test_export_rejects_incompatible_checkpoints(tmp_path, contract):
    checkpoint = tmp_path / "legacy.pt"
    torch.save(dict(format="qyro_t1_tgi_v1", learner={"action_contract": contract}), checkpoint)
    with pytest.raises(ValueError, match=ACTION_CONTRACT):
        export_policy(checkpoint, tmp_path / "policy.ts")
    assert not (tmp_path / "policy.ts").exists()
