"""Drive the real Stream evaluator through both timing windows without Isaac Lab."""
import csv
import json
from types import SimpleNamespace
import pytest
import torch
from . import distill_m, distill_rollout, distill


class Trial(distill_rollout.Stream):
    def __init__(self, profile="m", miss=None):
        self.reset = torch.ones(2, dtype=torch.bool)
        self.env = SimpleNamespace(legs=SimpleNamespace(), max_episode_length=10)
        self.model = SimpleNamespace(profile=profile, future_risk=object())
        self.tick = 0
        self.miss = miss

    def _step(self, *_):
        t = self.tick
        self.tick += 1
        self.reset = torch.tensor([t == 3, t == 9])
        off = torch.zeros_like(self.reset)
        peaks = torch.zeros(2, 4)
        if t == 6:
            peaks[:, 2] = 70
        self.env.legs.info = dict(goal=self.reset, numeric_reset=off, fall=off, outside=off,
                                  timeout=off, episode_toy_events=torch.zeros(2),
                                  episode_peak_toy_force_n=peaks.amax(-1), leg_toy_peak_n=peaks)
        row = dict(issued_prob=torch.full((2, 4, 2), .75))
        if self.model.profile == "m" and t != self.miss:
            row["near_prob"] = torch.full((2, 4, 2), .125)
        return row


def test_m_both_windows_and_first_traversal():
    trial = Trial()
    totals = trial._evaluate(None, None)
    assert totals[0].item() == 2
    assert trial.near_forecast is not None
    row = dict(forecast_40ms=trial.near_forecast, forecast_120ms=trial.forecast)
    a = distill_m._brier([row], 40)
    b = distill_m._brier([row], 120)
    assert a["hard_40_pred"] == pytest.approx(.125)
    assert b["hard_120_pred"] == pytest.approx(.75)
    # Both windows can end on a terminal transition. The strike at t=6
    # is ignored in lane 0 because its first traversal ended at t=3.
    assert a["clear_40_n"] == b["clear_120_n"] == 47
    assert a["hard_40_rate"] == pytest.approx(2/47)
    assert b["hard_120_rate"] == pytest.approx(6/47)
    assert trial.near_forecast["previously_clear"]["hard_by_leg"]["RL"]["actual"] > 0
    assert trial.near_forecast["previously_clear"]["hard_by_leg"]["FL"]["actual"] == 0
    other = Trial("small")
    other._evaluate(None, None)
    assert other.near_forecast is None and other.forecast is not None


def test_m_missing_tick_fails_at_source():
    with pytest.raises(RuntimeError, match="near_prob.*tick 3"):
        Trial(miss=3)._evaluate(None, None)


def test_literal_old_full_report_and_resume(monkeypatch, tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    xml = root / "t1.xml"
    xml.write_text("fixture")
    geom = {"renderer": "warp_toy_mesh"}
    meta = dict(sha256="digest", iteration=800, config=dict(robot_sha256=distill.digest(xml),
                                                           vision_geometry=geom))
    monkeypatch.setattr(distill, "read_student", lambda _: (SimpleNamespace(profile="m"), meta))
    issued = []
    trial = Trial()
    trial._evaluate(None, None)

    def run(cmd):
        a = distill.options(cmd)
        issued.append((a.toys, a.out.name))
        rows = [dict(seed=a.seed+i, episodes=128, faults=0, forecast_40ms=trial.near_forecast,
                     forecast_120ms=trial.forecast) for i in range(3)]
        entry = dict(sha256="digest", iteration=800, layouts=rows,
                     summary=dict(episodes=384, goal_rate=.5, gentle_goal_rate=.125, faults=0,
                                  clean_goal_rate=.1, events_per_episode=1.2, mean_peak_n=20.))
        report = dict(task=distill.TASK, profile="m", mode="student", toys=a.toys, eval_full_dr=True,
                      dr="deploy", sync_read=True, mixed_variant="H", contact_cone="elliptic",
                      finish_lead_m=.15, fan_fov_deg=112, toy_shapes="rich", vision_dr="v25",
                      vision_heavy_probability=1., physics_full_probability=1., start_mode="standard",
                      episode_seconds=18, depth_probe="normal", num_envs=128, vision_seed_mode="layout",
                      ablate_candidate=False, ablate_plan=False, memory_probe=a.memory_probe,
                      foot_read=a.foot_read or "all", ablate_risk=a.ablate_risk,
                      vision_geometry=geom, mix_i_dr=False, results=[entry])
        a.out.mkdir(parents=True)
        (a.out / "evaluation.json").write_text(json.dumps(report))

    monkeypatch.setattr(distill, "main", run)
    common = ["--toy-root", str(tmp_path), "--checkpoint", "probe-000800.pt"]
    old = tmp_path / "old"
    run(next(distill_m.commands(distill_m.options(common+["--out",str(old)])))[2])
    src = old / "probes/4/full/evaluation.json"
    data = json.loads(src.read_text())
    for rec in data["results"][0]["layouts"]:
        del rec["forecast_40ms"]
    blob = json.dumps(data).encode()
    src.write_bytes(blob)
    for keep in [True, False]:
        issued.clear()
        out = tmp_path / str(keep)
        distill_m.main(common+["--out",str(out),"--reuse-from",str(old)]+(["--keep-missing-40ms"] if keep else []))
        assert len(issued) == 14-int(keep)
        assert ((4,"full") in issued) == (not keep)
        assert src.read_bytes() == blob
        with (out / "memory.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows)==14 and all(row["hard_120_brier"] for row in rows)
        assert (rows[0]["hard_40_brier"] == "") == keep
        assert rows[0]["forecast_40ms_complete"] == str(not keep)
        assert all(row["hard_40_brier"] for row in rows[1:])
    data["results"][0]["sha256"] = "different"
    src.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unmatched"):
        distill_m.main(common+["--out",str(tmp_path/"bad"),"--reuse-from",str(old),"--keep-missing-40ms"])
