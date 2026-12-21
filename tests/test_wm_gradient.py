"""XML-independent tests of the offline directional derivative probe."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.wm_gradient import exclusion, score, sensitivity, summarize


def test_delayed_command_impulse_uses_differentiable_history():
    state = (None, None, torch.zeros(1, 3), None, None, torch.zeros(1, 14))
    actions = [torch.zeros(1, 12), torch.ones(1, 12)]
    row = dict(s=state, phase=torch.zeros(1), prev_action=actions[0], dr_prev_target=actions[0])
    task = SimpleNamespace(advance=lambda phase: phase + .1, targets=lambda phase, a: 2 * a + phase)

    def predict(s, a, prev, phase, dr, target):
        # One full interval of latency, followed by a known linear response.
        qd = s[5] + torch.nn.functional.pad(target, (0, 2))
        return None, None, -target[:, :3], None, None, qd

    agent = SimpleNamespace(task=task, predict_transition=predict)
    gradients = sensitivity(agent, row, actions, 0, [1, 2], tuple(range(12)))
    np.testing.assert_array_equal(gradients[1], np.zeros(13))
    np.testing.assert_array_equal(gradients[2], [2.] + [0.] * 11 + [-2.])


def test_exclusion_is_per_horizon():
    def run():
        row = {key: torch.zeros(1) for key in ("phase", "prev_action", "dr_prev_target",
                                               "dr_physics", "dr_delay", "wheel_params")}
        row["s"] = (torch.ones(1),)
        return SimpleNamespace(values=[1, 2], done=False, clipped=False, start=row,
                               modes=[1, 1], clips=[0, 0])

    base, minus, plus = run(), run(), run()
    runs = [base, minus, plus]
    assert exclusion(runs, 2) is None
    plus.modes[1] = 0
    assert exclusion(runs, 1) is None
    assert exclusion(runs, 2) == "contact_switch"
    minus.clips[0] = 1
    assert exclusion(runs, 1) == "saturation_switch"
    minus.start["dr_delay"] += 1
    assert exclusion(runs, 1) == "replay_mismatch"
    plus.clipped = True
    assert exclusion(runs, 1) == "action_clipped"
    plus.done = True
    assert exclusion(runs, 2) == "terminal"


def test_zero_norm_is_not_perfect_alignment_and_switches_stay_out_of_statistics():
    zero = score(np.zeros(13), np.ones(13))
    assert zero["leg_cosine"] is None
    nonzero = score(np.ones(13), -np.ones(13))
    assert nonzero["leg_cosine"] == pytest.approx(-1.)
    assert nonzero["vx_abs_error"] == 2
    args = dict(model=0, horizon=1, strength="weak", delay_ms=20, mu=1., kp=89.)
    stats = summarize([dict(**args, excluded=None, score=zero),
                       dict(**args, excluded=None, score=nonzero),
                       dict(**args, excluded="terminal")])
    assert {r["bucket"] for r in stats} == {"all", "weak", "delay_20ms", "mu_le_1.5", "kp_ge_80"}
    for r in stats:
        assert (r["valid"], r["cosine_samples"], r["samples"]) == (2, 1, 3)
        assert r["median"]["leg_cosine"] == pytest.approx(-1.)
        assert r["excluded"] == {"terminal": 1}
