"""V4 full-swing read. No robot, simulator or saved policy needed."""

import math

import pytest
import torch

from .trajectory_bias import CACHE, biased_read


def _sample(t, b=1, *, hz=3.2, start=.01):
    n = t * b * 4
    # Commanded FL/RR swing phase starts at start and advances exactly one tick.
    phase = (torch.arange(t)[:, None] * hz * .02 + start + .05 - hz * .02) * math.tau
    sensors = torch.zeros(t, b, 49)
    sensors[..., 42], sensors[..., 43] = phase.sin(), phase.cos()
    logits = torch.zeros(n, 10, 4)
    values = torch.zeros(n, 10, 4, 8)
    values[:, 0] = 1.
    features = torch.zeros(n, 10, 16)
    features[:, 0, 12:15] = .1
    features[:, 1, 12:15] = .7
    features[:, :2, 15] = 1.
    valid = torch.zeros(n, 10, 1, dtype=torch.bool)
    valid[:, :2] = True
    return logits, values, features, valid, sensors


def _read(args, *, initial=None, done=None, mode="normal", beta=2., hz=3.2):
    logits, values, features, valid, sensors = args
    weights = logits.masked_fill(~valid, -1.e9).softmax(1).masked_fill(~valid, 0.)
    out, state = biased_read(logits, values, features, valid, weights, sensors, initial,
                             done, beta, mode=mode, frequency=hz)
    return out.view(-1, sensors.size(-2), 4, 32), state


def test_cost_preference_is_local_bounded_and_decays_once_per_leg():
    x = _sample(10)
    expected = torch.sigmoid(torch.tensor(1.2)) - .5
    actual, state = _read(x)
    assert not state[:, [0, 3]].any()
    assert not actual[..., 16:].any()
    assert not actual[:7, :, [1, 2]].any()
    assert torch.equal(actual[:, :, 0], actual[:, :, 3])
    decay = (1. - torch.arange(7)*.064/.39)
    torch.testing.assert_close(actual[:7, 0, 0, :16], expected * decay[:, None].expand(-1, 16))
    assert (actual[:7, 0, 0, 0] > 0.).all()
    assert not actual[7:, :, 0].any()
    assert actual[8, 0, 1, 0] > 0.
    torch.testing.assert_close(_read(x, beta=50.)[0], actual)
    torch.testing.assert_close(_read(x, mode="shuffle")[0], -actual)
    first, _ = _read(x, mode="first")
    torch.testing.assert_close(first[0], actual[0])
    assert not first[1:, :, 0].any()
    with pytest.raises(ValueError):
        _read(x, mode="oops")


def test_gate_ignores_unknown_or_unconvincing_trajectories():
    x = _sample(1, 8)
    _, _, f, v, _ = x
    v[:4] = False
    v[4:8, 1] = False
    f[8:12, 0, 12:15] = .69    # little contrast
    f[12:16, 0, 12:15] = .86
    f[12:16, 1, 12:15] = .99   # even the best is too risky
    f[16:20, 0, 13] = torch.nan
    f[20:24, 1, 15] = 0.
    f[24:28, 1, 3] = 1.         # expired evidence
    f[28:, 2:, 12:15] = torch.nan   # unobserved does not poison a good pair
    got, init = _read(x)
    assert not got[:, :7].any() and got[0, 7, 0, 0] > 0.
    for kwargs in ({"beta": 0.}, {"beta": -1.}, {"mode": "off"}):
        out, tail = _read(_sample(1, 8, start=.074), initial=init, **kwargs)
        assert not out.any() and not tail.any()


def test_late_capture_survives_expiry_and_occlusion_but_jump_aborts():
    x = _sample(5, 4, start=.063)
    _, _, f, v, s = x
    f = f.view(5, 4, 4, 10, 16)
    f[:2, ..., 15] = 0.  # first usable evidence at .191
    f[3:, ..., 12:] = 0.  # early-swing head no longer defined
    v.view(5, 4, 4, 10, 1)[3, 1] = False
    s[3:, 2] = s[2, 2].clone()
    s[3:, 3] = 0.
    out, _ = _read(x)
    assert not out[:2].any() and (out[2, :, 0, 0] > 0.).all()
    assert (out[3:, 0, 0, 0] > 0.).all() and not out[3:, 2:].any()
    torch.testing.assert_close(out[:, 0], out[:, 1])


def test_gradients_reach_original_read_within_segment_and_stop_at_boundary():
    x = _sample(7)
    logits, values, features, _, sensors = x
    initial = torch.zeros(1, 4, CACHE, requires_grad=True)
    beta = torch.tensor(2., requires_grad=True)
    for u in (logits, values, features, sensors):
        u.requires_grad_()
    out, _ = _read(x, initial=initial, beta=beta)
    out[6, 0, 0, 0].backward()
    assert all(u.grad is None for u in (features, sensors, initial, beta))
    for u in (logits, values):
        assert u.grad[0, :2].abs().sum() > 0.
        assert not u.grad[1:].any() and not u.grad[0, 2:].any()


@pytest.mark.parametrize("hz", [1.65, 1.92, 2.56, 3.2])
def test_packed_and_repeated_tick_reads_agree_with_interleaved_resets(hz):
    t, b = 72, 6
    torch.manual_seed(8712)
    x = _sample(t, b, hz=hz)
    x[0].normal_()
    x[1].normal_()
    x[3][torch.rand(t*b*4) < .1] = False
    done = torch.rand(t, b) < .11
    done[0, 0] = done[-1, -1] = True
    flat = [r.reshape(t, b*4, *r.shape[1:]) for r in x[:-1]]
    outputs, state = [], None
    for i in range(t):
        row = [r[i] for r in flat] + [x[-1][i]]
        out, state = _read(row, initial=state, hz=hz)
        state[done[i]] = 0.
        outputs.append(out)
    assert sum(int(o.any()) for o in outputs) > 20
    packed, tail = _read(x, done=done, hz=hz)
    torch.testing.assert_close(packed, torch.cat(outputs))
    torch.testing.assert_close(tail, state)
    # A rollout boundary can land on any tick inside a swing.
    state = None
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 31), (31, t)):
        part = [r[lo:hi].flatten(0, 1) for r in flat] + [x[-1][lo:hi]]
        out, state = _read(part, initial=state, done=done[lo:hi], hz=hz)
        torch.testing.assert_close(out, packed[lo:hi])
    torch.testing.assert_close(state, tail)


def test_onnx_tick_with_live_latch_and_dynamic_phase():
    import io
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    class Tick(torch.nn.Module):
        def forward(self, z, v, f, valid, sensors, cache):
            weights = z.masked_fill(~valid, -1.e9).softmax(1).masked_fill(~valid, 0.)
            return biased_read(z, v, f, valid, weights, sensors, cache, None, 2., frequency=3.2)

    x = _sample(19)
    state = torch.zeros(1, 4, CACHE)

    def inputs(i, current):
        return (*(r[i*4:i*4+4] for r in x[:4]), x[-1][i], current)

    model, buf = Tick().eval(), io.BytesIO()
    names = ["logits", "v", "f", "valid", "sensors", "cache"]
    torch.onnx.export(model, inputs(0, state), buf, input_names=names,
                      opset_version=18, dynamo=False, external_data=False)
    graph = onnx.load_model_from_string(buf.getvalue())
    onnx.checker.check_model(graph, full_check=True)
    assert all(n.domain in ("", "ai.onnx") for n in graph.graph.node)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(buf.getvalue(), sess_options=opts, providers=["CPUExecutionProvider"])
    runtime = state
    for i in range(19):
        expected, state = model(*inputs(i, state))
        args = dict(zip(names, [x.numpy() for x in inputs(i, runtime)], strict=True))
        actual, runtime = [torch.from_numpy(r) for r in session.run(None, args)]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(runtime, state)


def test_active_advice_moves_real_motor_only_on_latched_ticks_and_has_isolated_gradients():
    from .landing_bank import TRAJECTORY_VERSION
    from .packed import packed_replay
    from .spatial_actor import install
    from .test_k_actor import _collect, student

    torch.manual_seed(5)
    m = student()
    field = m.risk_field
    field.sole = True
    field.enable_parallel_footholds(TRAJECTORY_VERSION)
    install(m, 3.2, inputs="full", motion_k=True)
    m.spatial_actor.motion.risk_grad_mode = "isolated"
    reader = m.spatial_actor.landing_reader
    reader.enable_bias("normal", 3.2)
    reader.v4_beta.fill_(2.)
    state = m.initial(3)
    m._map_history(state)[..., :-4].fill_(1.5)
    # A controlled counterexample: the known candidates have equal XY cost,
    # and only the action's lift changes these synthetic risk predictions.
    with torch.no_grad():
        for p in field.paths.parameters():
            p.zero_()
        field.paths.point.weight[0, -1] = 1.
        field.paths.decode[1].weight[0, 0] = 1.
        field.paths.decode[3].weight[:, 0] = 4.
        field.paths.decode[3].bias[:] = -2.
    # _collect checks in-place rollout against the functional controller.
    batch, issued, _ = _collect(m, state)
    normal = packed_replay(m, state, batch)["mean"]
    torch.testing.assert_close(normal, issued, atol=1.e-6, rtol=1.e-5)
    reader.bias_mode = "off"
    off = packed_replay(m, state, batch)["mean"]
    delta = normal - off
    active = delta.detach().abs().amax((1, 2)) > 1.e-8
    assert active.nonzero().flatten().tolist() == [0, 1, 2, 3, 4, 5, 6, 8]
    delta.square().sum().backward()
    assert reader.query.weight.grad.abs().sum() > 0.
    assert reader.kv.weight.grad.abs().sum() > 0.
    assert not any(p.grad is not None for p in field.parameters())


def test_second_segment_reuses_issued_signal_without_cross_segment_gradient():
    initial_tick = _sample(1)
    initial_tick[1].requires_grad_()
    start, carry = _read(initial_tick)
    assert carry.requires_grad
    next_ticks = _sample(7, start=.074)
    next_ticks[1].requires_grad_()
    out, _ = _read(next_ticks, initial=carry)
    for i in range(6):
        torch.testing.assert_close(out[i], (1.-(i+1)*.064/.39) * start[0])
    assert not out[6].any()
    out.sum().backward()
    assert initial_tick[1].grad is None
    assert not next_ticks[1].grad.any()


def test_write_is_immutable_through_full_swing_until_support():
    x = _sample(8)
    expected, _ = _read(x)
    # Immediately reverse the bias. A rewriting implementation would reverse the sign.
    x[2][4:, :2, 12:15] = x[2][4:, :2, 12:15].flip(1)
    actual, final = _read(x)
    torch.testing.assert_close(expected, actual)
    assert not final[0, 0].any() and not final[0, 3].any()
    assert not actual[-1, 0, 0].any()
    assert (actual[:7, 0, 0, 0].diff() < 0).all()


def test_no_current_map_keeps_only_issued_advice():
    from .landing_transformer import LandingTransformer
    torch.manual_seed(144)
    reader = LandingTransformer(8, path=True, trajectory=True)
    reader.enable_bias("normal", 3.2)
    reader.v4_beta.fill_(2.)
    _, _, f, valid, sensors = _sample(8)
    read = f.masked_fill(~valid, -1.).reshape(8, 1, 4, 10, 16)
    read[1:] = -1
    ctx, state = reader(torch.zeros(8, 1, 8), sensors, read)
    assert (ctx[:7, 0, 0].abs().sum(-1) > 0.).all()
    assert not ctx[7, 0, 0].any() and not state[0, 0].any()
    assert not ctx[1:, 0, 1].any()  # At t=0 the ordinary map read is present.
