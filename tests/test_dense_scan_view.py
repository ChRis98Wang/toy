"""The viewer and 4 ms traces must show exactly what a dense-scan actor saw."""

from types import SimpleNamespace

import mujoco
import numpy as np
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
