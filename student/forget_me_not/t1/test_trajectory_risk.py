"""Independent physical labels, causal network and actual differentiable ranking."""
import pytest
import torch

from . import fork_supervision as fs, trajectory_risk as tr
from .landing_bank import FINE_H, FINE_W, TRAJECTORY_VERSION
from .packed import packed_replay
from .spatial_actor import install
from .test_k_actor import _collect, student
from .test_path_labels import _trials


def _data():
    d = _trials()
    d["first"] = torch.zeros(4, 12, 12)
    d["forecast"] = torch.ones(4, 10, 4)
    d["forecast"][..., :3] = .1
    return d


def test_discordant_arcs_have_distinct_logits_and_live_rank_gradient(monkeypatch):
    d = _data()
    for key in ("first", "forecast", "pose"):
        d[key].requires_grad_()
    d["trial"]["leg_toy_peak_n"].requires_grad_()
    b, _ = fs.pack(**d)
    assert not any(x.requires_grad for x in b.values())
    assert "fork_leg_index" not in b
    z = torch.zeros(22, 7, 4, 10, 3, requires_grad=True)
    sole = torch.zeros(4, 7, FINE_H, FINE_W, requires_grad=True)
    cost, m = fs.fork_sums(sole, b, z)
    assert all(not x.requires_grad for x in m.values())
    assert m["traj_leg_height_pairs"] == 8 and m["traj_hard_height_pairs"] == 4
    assert m["traj_leg_pairs"] == 64 and m["traj_sole_pairs"] == 36
    assert m["traj_leg_correct"] == 32
    g = torch.autograd.grad(cost, z)[0]
    # The margin alone must affect the gradient, in the correct direction.
    monkeypatch.setattr(tr, "RANK_WEIGHT", 0.)
    plain = fs.fork_sums(sole, b, z)[0]
    diff = g - torch.autograd.grad(plain, z)[0]
    for lane, leg in zip(d["lane"], d["leg"], strict=True):
        assert torch.equal(b["traj_index"][:, lane], (12 * 4 + leg)*10 + torch.arange(10))
        for grad in (g, diff):
            x = grad[12, lane, leg]
            assert (x[0, :2] < 0).all() and (x[1] > 0).all() and x[0, 2] > 0
            assert (x[3, 1:] < 0).all() and x[3, 0] > 0
    assert g.count_nonzero() == 4 * 10 * 3
    split = sum(fs.fork_sums(sole[:, s], {k: v[:, s] for k, v in b.items()}, z[:, s])[0]
                for s in (slice(0, 4), slice(4, 7)))
    torch.testing.assert_close(plain, split)


def test_floor_is_not_a_toy_and_incomplete_is_not_safe():
    d = _data()
    lane, leg = d["lane"][0], d["leg"][0]
    t = d["trial"]
    t["sole_surface_peak_n"][:, 0, 3, leg] = 0.
    t["leg_toy_peak_n"][3, 0, 3, leg] = 60.   # strictly greater, and no landing
    d["stop"][-1, 0, 4] = True
    t["fault"][7, 0, 5] = True
    t["leg_toy_peak_n"][2, 0, 6, leg] = 61.
    t["fault"][3, 0, 6] = True
    t["leg_toy_peak_n"][2, 0, 7, leg] = 60.
    b, _ = fs.pack(**d)
    assert b["traj_target"][:6, lane].int().tolist() == [
        [1, 1, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0], [0, 1, 1], [0, 1, 0]]
    assert b["traj_weight"][1:5, lane].gt(0).int().tolist() == [
        [0, 1, 0], [0, 0, 0], [0, 0, 0], [0, 1, 1]]
    # Every valid landing has a 2000 N ground reaction. The other leg hits
    # a toy at 400 N. Neither is a hard collision of this leg.
    assert not b["traj_target"][6:, lane].any()
    assert b["traj_complete"][6:, lane].all()
    t["leg_toy_peak_n"][0, 0, 0, leg] = 61.
    t["leg_toy_peak_n"][0, 0, 1, leg] = 59.
    d["batch"]["leg_toy_peak_n"][12, lane, leg] = 59.
    b, stats = fs.pack(**d)
    assert not b["traj_weight"][:, lane].any()
    assert stats["fork_aa_mismatch"] == stats["fork_live_mismatch"] == 1
    d["active"].zero_()
    b, _ = fs.pack(**d)
    loss, stats = tr.trajectory_sums(torch.full((22, 7, 4, 10, 3), torch.nan), b)
    assert loss == 0. and not any(stats.values())


def test_real_controller_replays_ten_queries_and_isolates_gradients():
    torch.manual_seed(648)
    m = student()
    f = m.risk_field
    f.sole = True
    f.enable_parallel_footholds(TRAJECTORY_VERSION)
    install(m, 3.2, inputs="full", motion_k=True)
    m.spatial_actor.motion.risk_grad_mode = "isolated"
    state = m.initial(3)
    b, issued, _ = _collect(m, state)
    assert f._last_trajectory.shape == (3, 4, 10, 4)
    assert not f._last_trajectory.requires_grad
    out = packed_replay(m, state, b)
    torch.testing.assert_close(out["mean"], issued, atol=1e-5, rtol=1e-4)
    z = out["path_logits"]
    assert z.shape == (*issued.shape[:2], 4, 10, 3)
    assert (z[..., ::2, :] != z[..., 1::2, :]).any()
    z.square().mean().backward()
    assert f.paths.point.weight.grad[:, -1].abs().sum() > 0
    assert all(p.grad is None or k.startswith("risk_field.paths.") for k, p in m.named_parameters())
    m.zero_grad(set_to_none=True)
    temporal = packed_replay(m, state, b)
    temporal["risk_windows"].square().mean().backward()
    assert any(p.grad is not None for p in m.future_risk.parameters())
    assert not any(p.grad is not None for p in m.actor.parameters())
    m.zero_grad(set_to_none=True)
    b["map_read"] = torch.rand_like(b["map_read"]).requires_grad_()
    out = packed_replay(m, state, b)
    out["mean"].square().sum().backward()
    assert b["map_read"].grad is None
    assert all(p.grad is None for p in f.parameters())
    reader = m.spatial_actor.landing_reader
    assert reader.embed[0].weight.grad[:, -4:-1].abs().sum(0).gt(0).all()
    assert reader.query.weight.grad.abs().sum() and reader.kv.weight.grad.abs().sum()


def test_small_fit_can_reverse_the_height_order_at_the_same_xy():
    """Capacity check only. Opposite synthetic outcomes at two identical XYs."""
    from .path_risk import PathRisk
    torch.manual_seed(17)
    net = PathRisk(restore=True, trajectory=True)
    opt = torch.optim.Adam(net.parameters(), lr=.025)
    sensors = torch.zeros(1, 2, 49)
    sensors[..., 5] = -1.
    sensors[..., 43] = 1.
    # Only the angular velocity distinguishes the two synthetic contexts.
    sensors[0, :, 0] = torch.tensor([-1., 1.])
    xyz = torch.zeros(1, 2, 3)
    inputs = sensors, xyz, torch.zeros(1, 2, 12), torch.zeros(1, 2, 160), torch.zeros(12), 3.2
    y = torch.zeros(2, 12, 3, dtype=torch.bool)
    y[0, 2::2] = y[1, 3::2] = True
    ok = torch.ones(2, 12, dtype=torch.bool)
    labels = tr.pack_trials(torch.tensor(2), 2, 0, torch.arange(2), torch.zeros(2, dtype=torch.long),
                            ok, ok, y, torch.ones(2, 10, 4), torch.zeros(2, 12, 12))
    for _ in range(50):
        loss, _ = tr.trajectory_sums(net(*inputs)[0], labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    logits = net(*inputs)[0][0, :, 0]
    assert torch.equal(logits > 0., y[:, 2:])
