"""First-traversal contact accounting and paired DR evaluation without Lab."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from . import distill, distill_rollout


@pytest.mark.parametrize("joint,override,wheels", [
    (True, False, True), (False, True, True), (False, False, False),
])
def test_eval_first_traversal_impacts_and_dr(monkeypatch, tmp_path, joint, override, wheels):
    flags = ["--eval-mix-i-dr"] if override else []
    args = distill.options(["--toy-root", ".", "--eval-student", "student.pt", "--device", "cpu",
                            "--num-envs", "4", "--layouts", "2", "--out", str(tmp_path), "--eval-full-dr", *flags])
    model = torch.nn.Module()
    model.lo, model.hi = torch.zeros(12), torch.ones(12)
    model.foot_memory = model.plan_action = None
    model.future_risk = SimpleNamespace(windows=None) if joint else None
    ck = dict(config={"mix_i": "mix_i_v1"} if joint else {}, sha256="fixture", iteration=5, frequency=3.2)
    monkeypatch.setattr(distill, "read_student", lambda _: (model, ck))
    monkeypatch.setattr(distill, "_close", lambda env: None)

    def scene(config, seed, toys, teacher):
        assert config.mix_i is (joint or override)
        legs = SimpleNamespace(lo=model.lo, hi=model.hi, dynamics=SimpleNamespace(intensity=torch.ones(4)))
        if wheels:
            legs.wheel_peak_n = torch.zeros(4, 2)
        return SimpleNamespace(legs=legs, step_dt=.02, max_episode_length=8, begin_rollout=lambda _: None, fault_stats=dict)

    class Trial(distill_rollout.Stream):
        def __init__(self, env, teacher, policy, seed, *a, **kw):
            self.env, self.teacher, self.model = env, teacher, policy
            visual = SimpleNamespace(params={"strength": torch.ones(4)}, steps=torch.ones(4), enhanced=True)
            self.camera = SimpleNamespace(visual=visual)
            self.reset = torch.ones(4, dtype=torch.bool)
            self.first_layout = seed == args.seed
            self.tick = 0
            self.student_only = False

        def require_student_only(self):
            assert self.teacher is None and self.model is model
            self.student_only = True

        def control_audit(self):
            return {"ticks": self.tick}

        def _step(self, *_):
            assert self.student_only
            t, legs = self.tick, self.env.legs
            self.tick += 1
            self.reset = torch.tensor([t == 0, t == 5, t == 7, t == 7])
            fault = torch.tensor([False, False, False, t == 7])
            peak = torch.zeros(4, 4)
            peak[0, 0] = 100.  # front leg
            peak[2, 2] = 60.   # threshold is strict
            if self.first_layout:
                peak[0, 2] = 100. if t > 0 else 0.  # second traversal
                peak[2, 3] = 90. if t in (1, 4) else 0.  # repeated wheel strike before the last tick
                peak[3, 3] = 100. if t == 7 else 0.  # numeric reset
            if wheels:
                legs.wheel_peak_n.copy_(peak[:, 2:])
            if self.first_layout and t == 5:
                peak[1, 2] = 80.  # terminal rear shank impact, no wheel impact
            legs.info = dict(goal=self.reset & ~fault, numeric_reset=fault, fall=fault, outside=fault,
                             timeout=~self.reset, episode_toy_events=torch.zeros(4),
                             episode_peak_toy_force_n=peak.amax(-1), leg_toy_peak_n=peak)
            legs.info["step_dx_m"] = torch.full((4,), .01)
            if t:
                legs.info["step_dx_m"][0] = 4.  # second traversal must not affect speed
            return dict(issued_prob=torch.zeros(4, 4, 2))

    monkeypatch.setitem(sys.modules, __package__ + ".distill_env", SimpleNamespace(scene=scene))
    monkeypatch.setattr(distill_rollout, "Stream", Trial)
    result = distill.evaluate(args)
    assert result == json.loads((tmp_path / "evaluation.json").read_text())
    assert result["mix_i_dr"] is (joint or override)
    assert result["student_only"] and result["landing_reference"] is None
    assert result["policy_mode"] == "checkpoint" and result["policy_overrides"] == {}
    entry = result["results"][0]
    first, second = entry["layouts"]
    assert first["control_audit"] == second["control_audit"] == {"ticks": 8}
    total = entry["summary"]
    assert first["rear_hard_episodes"] == 2 and first["rear_hard_rate"] == .5
    assert second["rear_hard_episodes"] == 0 and second["rear_hard_rate"] == 0.
    assert total["first_seconds"] == pytest.approx(2 * (1 + 6 + 8 + 7) * .02)
    assert total["first_forward_mps"] == pytest.approx(.5)
    assert total["rear_hard_episodes"] == 2 and total["rear_hard_rate"] == .25
    if wheels:
        assert first["wheel_hard_episodes"] == 1 and first["wheel_hard_rate"] == .25
        assert total["wheel_hard_episodes"] == 1 and total["wheel_hard_rate"] == .125
    else:
        for metrics in (first, second, total):
            assert "wheel_hard_episodes" not in metrics and "wheel_hard_rate" not in metrics
