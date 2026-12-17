"""The policy sees the same scan centres in collection, imagination, replay and export."""

import torch

from t1.eth.heightmap import HeightMap
from t1.eth.rotations import so3_exp, yaw_mat
from t1.learner import Learner
from tools.export_policy import export_policy
from tools.probes import PlayTask


def test_fixed_patches_follow_heading_without_using_leg_state_or_fpm(monkeypatch):
    task = PlayTask(toys=0)
    agent = Learner(task, "cpu", hidden=16)
    agent.fpm_active = False

    def forbidden(*args, **kwargs):
        raise AssertionError("Fixed scans must not depend on FPM, foot motion or the reward plan")

    for obj, key in ((agent.fpm, "forward"), (task, "feet"), (task, "aim")):
        monkeypatch.setattr(obj, key, forbidden)

    # Non-flat grid so the gradient of a patch w.r.t. horizontal translation
    # is observable even while the four local XY features are constant.
    task.hm = HeightMap(torch.linspace(0., .2, 64)[:, None].expand(64, 64), (-1., -1.), .04)
    p = torch.tensor([[[0., 0., .38], [.2, .1, .4]]]).expand(3, -1, -1).requires_grad_()
    R = so3_exp(torch.tensor([[[0., 0., 0.], [.15, -.05, 1.2]]]).expand(3, -1, -1))
    scan = agent._scan((p, R), torch.rand(3, 2, 56))
    assert scan.shape == (3, 2, 332)
    local = task.envelope.center.expand(3, 2, 4, 2)
    torch.testing.assert_close(scan[..., -8:], local.flatten(-2), rtol=0, atol=0)
    yaw = yaw_mat(R)[..., :2, :2].transpose(-1, -2)
    xy = p[..., None, :2] + local @ yaw
    torch.testing.assert_close(task.scan_xyz[..., 40, :2], xy)
    torch.testing.assert_close(scan[..., :324], task.scan_values)
    grad, = torch.autograd.grad(scan[..., :324].sum(), p)
    assert (grad[..., 0] < 0).all()


@torch.no_grad()
def test_fixed_checkpoint_and_torchscript_use_saved_mode(tmp_path):
    torch.manual_seed(79)
    task = PlayTask(toys=16)
    agent = Learner(task, "cpu", hidden=16)
    agent.fpm.net[-1].bias.fill_(.25)
    agent.policy.net[-1].weight.normal_(std=.05)
    agent.fpm_active = False
    archive = agent.state_dict()
    clone = Learner(task, "cpu", hidden=16)
    clone.load_state_dict(archive)
    assert not clone.fpm_active
    snapshot = tmp_path / "bootstrap.pt"
    torch.save(dict(format="qyro_t1_tgi_v1", learner=archive), snapshot)
    export_policy(snapshot, tmp_path / "bootstrap.ts")
    exported = torch.jit.load(str(tmp_path / "bootstrap.ts"))
    assert not exported.fpm_active

    p = torch.tensor([[.32, 0., .41], [1.5, .04, .36]])
    R = so3_exp(torch.tensor([[.2, -.1, .6], [0., .15, -1.3]]))
    q = task.home.repeat(2, 1)
    state = p, R, p * 0., p * 0., q, q * 0.
    prev, phase = torch.zeros(2, 12), torch.tensor([0., .5])
    obs = task.proprio(state, prev, phase)
    action = clone.act(state, prev, phase)
    hm = task.hm
    out = exported(obs, torch.full((2, 4, 2), float("nan")), p, R, hm.h,
                   torch.tensor([hm.ox, hm.oy]), hm.res)
    torch.testing.assert_close(out[0], action)
    torch.testing.assert_close(out[1], task.targets(phase, action))

    # Before this change all saved policies used the learned prediction.
    del archive["fpm_active"]
    clone.load_state_dict(archive)
    assert clone.fpm_active
    assert not torch.allclose(clone.act(state, prev, phase), action)


@torch.no_grad()
def test_bootstrap_trace_preserves_effective_scan_offsets(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from qyro_t1.registry import KD, TASK
    from t1.eth.rotations import quat_to_mat
    from tools import strict

    task = PlayTask("cpu", seed=101, toys=16)
    agent = Learner(task, "cpu", hidden=16)
    agent.fpm_active = False
    ck = dict(task=TASK, hidden=16, iteration=300, wheel_kd=KD, learner=agent.state_dict())
    monkeypatch.setattr(strict, "load", lambda _: ck)
    args = SimpleNamespace(
        device="cpu", toys=16, limit_n=.5, guidance=False, reference=False, steps=3,
        checkpoint=[tmp_path / "stub.pt"], dr_profile="off", trace_dir=tmp_path,
    )
    rows = list(strict.evaluate(args, seed=101))
    assert len(rows) == 2
    for row in rows:
        with np.load(tmp_path / row["trace_file"], allow_pickle=False) as z:
            assert not z["fpm_active"]
            heading = yaw_mat(quat_to_mat(torch.from_numpy(z["base_quat_wxyz"][::5])))[:, :2, :2]
            delta = z["foot_pos_world_m"][..., :2] - z["root_pos_world_m"][::5, None, :2]
            centres = delta @ heading.numpy() + z["fpm_offset_local_m"]
            np.testing.assert_allclose(centres, task.envelope.center.expand(3, 4, 2).numpy(), atol=1e-6)
