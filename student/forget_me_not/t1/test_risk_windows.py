"""CPU tests of horizon masks, sensor-only replay, transfer and resume."""
import json

import pytest
import torch

from . import distill, distill_variant, train
from .distill_policy import ADAPTIVE_V2, JointStudent
from .distill_protocol import prepare_actions, protocol_config
from .future_risk import FutureRisk, future_labels, probabilities
from .packed import packed_replay
from .risk_windows import STEPS, VERSION, warning_report, window_sums
from . import test_distill_d_replay as replay_fixture
from .test_mix_g_deploy import _payload
from . import test_mix_g_train as fixtures


def test_masks_terminal_and_warning():
    peak = torch.zeros(16, 3, 4)
    done = torch.zeros(16, 3, dtype=torch.bool)
    valid = ~done
    peak[9:11, 0, 2] = 90.
    done[5, 1] = True
    peak[6, 1, 0] = 70.
    valid[4, 2] = False
    y, mask = future_labels(peak, valid, done, steps=STEPS)
    assert mask[0, 2].tolist() == [True, True, False, False]
    assert mask[-3, 0].tolist() == [True, False, False, False]
    assert y[0, 0, :, 2, 1].tolist() == [False, False, False, True]
    assert not y[0, 1].any() and mask[0, 1].all()
    p = torch.zeros_like(y, dtype=torch.float)
    p[5, 0, 2, 2, 1] = .2
    result = warning_report(p, peak, valid, done, ~valid)["by_horizon_ms"]
    assert result["120"]["all"]["onsets"] == 1
    assert result["120"]["RL"]["recall"] == 1.
    assert result["200"]["RL"]["recall"] == 0.


def test_nested_order_gradients_and_transfer_identity():
    head = FutureRisk(16)
    inputs = [torch.randn(15, 3, d) for d in (16, 49, 128, 12)]
    with torch.no_grad():
        head.correct[-1].weight.normal_(0., .2)
    old, old_action = head(*inputs)
    head.widen()
    logits, delta, p = head(*inputs)
    torch.testing.assert_close(old_action, delta, rtol=0, atol=0)
    torch.testing.assert_close(probabilities(old), p[:, :, 2])
    assert (p.diff(dim=2) >= 0.).all() and (p[..., 1] <= p[..., 0]).all()
    delta.sum().backward(retain_graph=True)
    assert head.windows.reaction.weight.grad.abs().sum() > 0.
    assert head.windows.timing.weight.grad is None and head.predict[-1].weight.grad is None
    mask = torch.ones(15, 3, 4, dtype=torch.bool)
    cost, _ = window_sums(p, torch.zeros_like(p, dtype=torch.bool), mask, torch.ones(4))
    cost.backward()
    assert head.windows.timing.weight.grad.abs().sum() > 0.


@pytest.mark.parametrize("variant", ("E", "F"))
@torch.no_grad()
def test_h_to_branch_actions_and_packed_replay(monkeypatch, variant):
    monkeypatch.setattr(distill_variant, "VARIANT", variant)
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True)
    cfg = _payload(model, "H")["config"]
    cfg.update(adaptive_distill=ADAPTIVE_V2, foothold_weight=.01, **protocol_config("H", {}, False))
    prepare_actions(model, cfg, 3.2)
    model.candidates.mapper[-1].weight.normal_(0., .2)
    model.future_risk.correct[-1].weight.normal_(0., .2)
    replay = replay_fixture.FootMemoryReplayTest()
    replay.setUp()
    batch = replay.batch
    replay.collect()
    model.eval()
    before = train.replay(model, model.initial(3), batch)
    args = distill.options(["--toy-root", ".", "--adaptive-mix", "--init-student", "x.pt", "--teacher", "y.pt", "--wide-risk"])
    model, target, _, _ = distill._adaptive_schedule(args, dict(config=cfg, auxiliary={}, frequency=3.2), model)
    assert target == variant
    ck = _payload(model, target)
    ck["config"].update(adaptive_distill=ADAPTIVE_V2, risk_windows=VERSION,
                        **protocol_config(target, cfg, False))
    model = JointStudent.from_payload(ck).eval()
    after = train.replay(model, model.initial(3), batch)
    torch.testing.assert_close(before["mean"], after["mean"])
    torch.testing.assert_close(before["future_prob"], after["future_prob"])
    state = model.initial(3)
    choices, reads = [], []
    for tick, done in enumerate(batch["done"]):
        obs = {k: v[tick] for k, v in batch.items() if k not in ("done", "choice", "foot_read")}
        _, state, aux = model.act(**obs, state=state)
        torch.testing.assert_close(model.window_probabilities(state), aux["risk_windows"])
        torch.testing.assert_close(model.risk_probabilities(state), aux["future_prob"])
        choices.append(aux["choice"])
        reads.append(model.foot_memory.cached(state).clone())
        state[done] = 0.
    batch.update(choice=torch.stack(choices), foot_read=torch.stack(reads))
    packed = packed_replay(model, model.initial(3), batch)
    for key in ("mean", "risk_windows"):
        torch.testing.assert_close(packed[key], after[key], atol=5.e-6, rtol=1.e-4)


@pytest.mark.parametrize("field", [True, False])
@pytest.mark.parametrize("source,target", [("E", "E"), ("H", "E"), ("H", "F")])
def test_wide_upgrade_train_resume(monkeypatch, tmp_path, source, target, field):
    fixtures.test_train_handoff_save_play_and_resume(monkeypatch, tmp_path)
    src = tmp_path / "new" / "latest.pt"
    out = tmp_path / "wide"
    out.mkdir()
    monkeypatch.setattr(distill_variant, "VARIANT", target)
    if source == "H":
        # Match the conditioned H architecture with a trained auxiliary head.
        ck = torch.load(src, map_location="cpu", weights_only=True)
        h = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True)
        cfg = ck["config"]
        cfg.pop("plan_action")
        cfg.pop("plan_lock")
        cfg.update(mixed_variant="H", **protocol_config("H", {}, False))
        prepare_actions(h, cfg, 3.2)
        ck["student"] = h.state_dict()
        torch.save(ck, src)
    base = ["--toy-root", str(tmp_path), "--device", "cpu", "--profile", "small", "--no-tensorboard",
            "--layout-iters", "1", "--fast-distill", "--num-envs", "3"]
    extra = ["--risk-field"] if field else []
    distill.train(distill.options(base + extra + ["--adaptive-mix", "--init-student", str(src), "--wide-risk",
                                         "--out", str(out), "--until", "6", "--stop-after", "5"]), tmp_path)
    latest = out / "latest.pt"
    distill.train(distill.options(base + ["--resume", str(latest), "--preset", distill.SYNC_PRESET]), tmp_path)
    loaded, saved = distill.read_student(latest)
    assert saved["config"]["mixed_variant"] == target and saved["config"]["dr_floor_stage"] == 4
    assert (loaded.plan_action is not None) == (target == "E")
    assert loaded.candidates.conditioned == (source == "H")
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and rows[-1]["risk_windows"] == VERSION
    assert "wide_risk_loss" not in rows[0] and rows[-1]["wide_risk_loss"] > 0.
    assert rows[-1]["future_40ms_samples"] > rows[-1]["future_200ms_samples"]
    assert rows[-1]["future_120ms_samples"] == rows[-1]["future_risk_samples"]
    assert rows[-1]["teacher_probability"] == .4
    assert rows[-1]["warn80_120_quiet"] > 0 and "warn80_120_recall" not in rows[-1]
    if field:
        assert loaded.risk_field.sweep is not None
        assert rows[-1]["field_rank"] == "swept_v1"
        assert rows[-1]["risk_field_loss"] > 0
