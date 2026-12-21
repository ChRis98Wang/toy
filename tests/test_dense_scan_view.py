"""The viewer and 4 ms traces must show exactly what a dense-scan actor saw."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from t1.gait import gait_settings
from t1.learner import Learner
from tools import strict
from tools.overlay import Layers, physics_panel, proprio_panel, scene_layers
from tools.probes import PlaySimulator, PlayTask, predict
from tools.sim_play import options


@torch.no_grad()
def test_dense_scan_view_and_trace(monkeypatch, tmp_path):
    settings = gait_settings("cat-smooth")
    task = PlayTask(seed=101, toys=16, **settings)
    env = PlaySimulator(task, 0.5)
    agent = Learner(task, "cpu", hidden=8)
    agent.fpm.net[-1].bias.copy_(torch.tensor([0.02, -0.03] * 4))
    state = env.state()
    _, frame = predict(env, agent, state)
    assert frame.scan.shape == (4, 9, 9)
    np.testing.assert_allclose(frame.fpm[:, :2], task.feet(state)[0, :, :2].numpy() + [0.02, -0.03], atol=1e-6)
    np.testing.assert_allclose(frame.scan.reshape(4, 81), state[0][0, 2].item() - frame.xyz[:, :, 2] - 0.4)
    layers = Layers(options([]))
    scene = mujoco.MjvScene(env.model, maxgeom=512)
    scene_layers(scene, frame, layers)
    assert 324 + 4 * 4 <= scene.ngeom < scene.maxgeom
    np.testing.assert_allclose(scene.geoms[81].pos[:2], frame.fpm[0, :2], atol=1e-6)
    assert physics_panel(frame, layers).size == proprio_panel(frame).size == (350, 490)

    ck = dict(task=settings, hidden=8, iteration=1, wheel_kd=0.5, learner=agent.state_dict())
    monkeypatch.setattr(strict, "load", lambda _: ck)
    args = SimpleNamespace(
        device="cpu", toys=16, limit_n=0.5, steps=2, guidance=False, dr_profile="off",
        checkpoint=[tmp_path / "dense.pt"], trace_dir=tmp_path,
    )
    rows = strict.evaluate(args, seed=101)
    row = next(r for r in rows if r["controller_mode"] == "policy")
    with np.load(tmp_path / row["trace_file"]) as trace:
        assert "4 x 9 x 9" in str(trace["obs_terrain_layout"])
        np.testing.assert_array_equal(trace["obs_terrain_patch_xy_m"], task.patch.numpy())
        assert trace["actor_terrain"].shape == (2, 324)
        keys = ("actor_terrain", "actor_foothold_xy_m", "actor_safe_delta_m")
        extra = torch.from_numpy(np.concatenate([trace[k] for k in keys], axis=-1))
        assert extra.shape == (2, 340)
        obs = torch.from_numpy(trace["actor_proprio"])
        assert obs.shape == (2, 56)
        np.testing.assert_allclose(trace["remaining_s"], [.04, .02])
        np.testing.assert_array_equal(trace["waypoint_command"], obs[:, 51:].numpy())
        np.testing.assert_allclose(agent.policy(obs, extra).numpy(), trace["actor_residual"], atol=1e-6)


@pytest.mark.parametrize("legacy, old_command", [(True, True), (False, True), (False, False)])
@torch.no_grad()
def test_old_cat_grids_are_replay_only_and_do_not_resize_shared_task(legacy, old_command):
    task = PlayTask(seed=101, toys=16, **gait_settings("cat"))
    env = PlaySimulator(task, 0.5)
    dense = Learner(task, "cpu", hidden=8)
    assert dense.policy.net[0].in_features == 396
    old = Learner(task, "cpu", hidden=8)
    old._build(8, 3e-4, legacy=legacy, old_command=old_command, coarse_scan=True)
    clone = Learner(task, "cpu", hidden=8)
    clone.load_state_dict(old.state_dict())
    assert clone.policy.extra_norm.mean.numel() == (100 if legacy else 116)
    action, frame = predict(env, clone, env.state())
    assert frame.scan.shape == (4, 5, 5)
    np.testing.assert_allclose(np.linalg.norm(frame.xyz[0, 1, :2] - frame.xyz[0, 0, :2]), .05, atol=1e-6)
    torch.testing.assert_close(action, predict(env, old, env.state())[0])
    with pytest.raises(ValueError, match="evaluation-only|9x9"):
        clone.update({})
    clone.load_state_dict(dense.state_dict())
    assert predict(env, clone, env.state())[1].scan.shape == (4, 9, 9)
