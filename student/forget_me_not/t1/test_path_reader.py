"""Sensor-only actions, causality and gradient ownership on the actual K actor."""
import torch

from . import landing_bank as bank
from .k_motion_effect import action_effects
from .packed import packed_replay
from .path_risk import mask_read
from .spatial_actor import install
from .test_k_actor import _collect, student


def _student():
    model = student()
    model.risk_field.sole = True
    model.risk_field.enable_parallel_footholds(bank.PATH_VERSION)
    return install(model, 3.2, inputs="full", motion_k=True)


def test_online_packed_policy_and_gradient_boundaries():
    torch.manual_seed(648)
    m = _student()
    state = m.initial(3)
    b, issued, windows = _collect(m, state)
    assert b["map_read"].shape[-1] == 160
    b["teacher"] = torch.full_like(issued, float("nan"))
    b["field_target_frames"] = torch.full_like(b["field_grid_frames"], float("nan"))
    out = packed_replay(m, state, b)
    assert out["field_logits"].shape[-2:] == (64, 48)
    assert out["path_logits"].shape == (*issued.shape[:2], 4, 5)
    torch.testing.assert_close(out["mean"], issued, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out["risk_windows"], windows, atol=1e-5, rtol=1e-4)
    for name, prefix in (("path_logits", "risk_field.paths."), ("field_logits", "risk_field.conv")):
        m.zero_grad(set_to_none=True)
        out[name].square().mean().backward()
        live = {k for k, p in m.named_parameters() if p.grad is not None}
        assert any(k.startswith(prefix) for k in live)
        assert all(k.startswith("risk_field.") and k.startswith("risk_field.paths.") ==
                   (name == "path_logits") for k in live)

    m.zero_grad(set_to_none=True)
    b["map_read"] = torch.rand_like(b["map_read"]).requires_grad_()
    saved = b["map_read"].detach().clone()
    out = packed_replay(m, state, b)
    out["mean"].square().sum().backward()
    assert b["map_read"].grad is None
    reader = m.spatial_actor.landing_reader
    assert reader.query.weight.grad.abs().sum() and reader.kv.weight.grad.abs().sum()
    assert reader.embed[0].weight.grad[:, -2:-1].abs().sum()
    for part in (m.risk_field, m.future_risk):
        assert all(p.grad is None for p in part.parameters())
    stats = action_effects(m, state, b, torch.ones_like(b["fresh"]),
                           torch.zeros(*issued.shape[:2], 4), out["mean"].detach())
    for key in ("map_sole", "map_limb", "map", "map_history", "map_shuffle"):
        assert stats[f"action_{key}_mae_rad"] > 0.
    assert torch.equal(b["map_read"], saved)


@torch.no_grad()
def test_path_predictions_reach_motors_only_when_enabled():
    torch.manual_seed(7)
    m = _student()
    f = m.risk_field
    original = f.update_grid

    def observed(*args, **kwargs):
        grid, history = original(*args, **kwargs)
        grid[:, 3] = 1.
        return grid, history

    f.update_grid = observed
    def predict(bias):
        f.paths.decode[-1].bias.fill_(bias)
        b, issued, windows = _collect(m)
        return b["map_read"], issued, windows
    a, left, w = predict(-4.)
    b, right, v = predict(4.)
    assert torch.equal(a, b) and torch.equal(w, v)
    assert not torch.equal(left, right)
    for mask in ("limb", "memory"):
        m.spatial_actor.mask_input = mask
        assert torch.equal(predict(4.)[1], predict(-4.)[1])


def test_shuffle_keeps_unknown_and_relative_positions():
    x = torch.rand(2, 4, 5, 8)
    x[:, :, (1, 3)] = -1.
    y = mask_read(x.flatten(1), "shuffle").view_as(x)
    assert torch.equal(y[:, :, (1, 3)], x[:, :, (1, 3)])
    assert torch.equal(y[..., 1:4], x[..., 1:4])
    assert torch.equal(y[..., 0], x[:, :, [2, 1, 4, 3, 0], 0])


@torch.no_grad()
def test_deployed_feet_and_swing_gate_agree_with_trial_geometry():
    import math
    from t1 import robot
    from .fork_actions import early_swing
    from .test_fork_actions import _clock

    torch.manual_seed(117)
    m = _student()
    paths = m.risk_field.paths
    n = 500
    # Roll and pitch, with axes defined by projected heading.
    roll, pitch = (torch.rand(2, n) - .5) * 1.2
    c, s, a, b = roll.cos(), roll.sin(), pitch.cos(), pitch.sin()
    rotation = torch.stack((a, b*s, b*c, torch.zeros(n), c, -s, -b, a*s, a*c), -1).view(n, 3, 3)
    q = torch.randn(n, 14)
    gravity = -rotation[:, 2]
    actual = paths.foot_xy(q[:, robot.ACTUATED_INDICES], gravity)
    expected = robot.feet(torch.zeros(n, 3), rotation, q)[..., :2]
    torch.testing.assert_close(actual, expected)
    phases = (torch.arange(n) + .5) / n
    legs = _clock(phases.tolist())
    sensors = torch.zeros(n, 49)
    sensors[:, 3:6] = gravity
    sensors[:, 42:44] = torch.stack(((math.tau*phases).sin(), (math.tau*phases).cos()), -1)
    _, tokens = paths(sensors, torch.zeros(n, 3), torch.zeros(n, 12), torch.ones(n, 160), m.home, 3.2)
    clock = early_swing(legs, torch.zeros(n, 4))
    assert torch.equal(tokens[..., -1].bool(), clock[..., None].expand(-1, -1, 5))
    assert tokens[..., -2][~clock].count_nonzero() == 0


@torch.no_grad()
def test_only_delivered_rows_run_the_map_cnn():
    m = _student()
    sizes = []
    hook = m.risk_field.register_forward_pre_hook(lambda module, args: sizes.append(len(args[0])))
    try:
        batch, _, _ = _collect(m)
    finally:
        hook.remove()
    # _collect runs both functional and in-place controllers.
    assert sum(sizes) == 2 * batch["fresh"].sum() and min(sizes) > 0
