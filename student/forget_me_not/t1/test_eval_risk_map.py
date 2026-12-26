"""Same-weight controls, protocol guards and summary checks without Isaac Lab."""
import json
from types import SimpleNamespace

import pytest
import torch

from tools import eval_risk_map as paired

from . import distill, risk_field, risk_windows
from .distill_policy import ADAPTIVE_V2, JointStudent, student_observation
from .distill_protocol import protocol_config
from .test_footprint_tof import _scene
from .test_mix_g_deploy import _payload


@pytest.mark.parametrize("variant", ["E", "F"])
@torch.no_grad()
def test_field_only_intervention_preserves_learned_heads(variant):
    is_e = variant == "E"
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True,
                         plan_frequency=3.2 if is_e else None, locked_plan=is_e)
    model.enable_candidates(3.2, locked=True, conditioned=not is_e)
    model.enable_risk_windows()
    model.enable_risk_field("future")
    model.enable_sweep(restore=True)
    old = _payload(model, variant)
    old["config"].update(adaptive_distill=ADAPTIVE_V2, risk_windows=risk_windows.VERSION,
                         risk_field=risk_field.LEGACY_VERSION, risk_field_mode="future", field_rank="swept_v1",
                         **protocol_config(variant, {"action_profile": "full" if is_e else "conditioned"}, False))
    depth, gravity, _ = _scene(block=(.84, .16, .05))
    obs = student_observation(torch.zeros(1, 3), gravity[None], model.home[None],
                              torch.zeros(1, 12), model.home[None], torch.zeros(1))
    for mode in paired.MODES:
        loaded = JointStudent.from_payload(old).eval()
        assert loaded.risk_field.map_mode == "legacy"
        distill._eval_risk_map(loaded, mode)
        assert loaded.risk_field.map_mode == mode.split("-")[0]
        assert loaded.candidates.use_risk and not loaded.candidates.ablate and loaded.future_risk.enabled
        assert (loaded.plan_action is not None) == is_e
        torch.testing.assert_close(dict(loaded.named_parameters()), dict(model.named_parameters()), rtol=0, atol=0)
        _, _, aux = loaded.act(obs, torch.zeros(1, 5), depth[None], torch.ones(1, dtype=torch.bool),
                               loaded.initial(1), depth_age_s=torch.zeros(1))
        assert ("field_cost" in aux) == (mode != "anchored-no-rank")
        assert "field_features" in aux and "risk_windows" in aux


def test_refuse_incompatible_ablation_and_checkpoint():
    cli = ["--toy-root", ".", "--eval-risk-map", "anchored"]
    for flags in (["--teacher", "teacher.pt"], ["--eval-student", "student.pt"],
                  ["--eval-student", "student.pt", "--eval-full-dr", "--eval-mix-i-dr", "--ablate-risk"]):
        with pytest.raises(SystemExit):
            distill.options(cli + flags)
    with pytest.raises(ValueError, match="swept-field"):
        distill._eval_risk_map(SimpleNamespace(risk_field=None), "legacy")


def test_eval_driver_pins_weights_and_rejects_mismatches(tmp_path, monkeypatch):
    source = tmp_path / "student.pt"
    source.write_bytes(b"initial")
    out = tmp_path / "paired"
    calls = []

    def fake_run(cmd, **kwargs):
        assert kwargs["check"] and cmd[:3] == ["bash", "distill.sh", "eval"]
        args = distill.options(["--toy-root", ".", "--eval-student", *cmd[3:]])
        assert args.eval_full_dr and args.eval_mix_i_dr and args.vision_seed_mode == "layout"
        assert args.eval_student.read_bytes() == b"initial"
        source.write_bytes(b"next")
        mode = args.eval_risk_map
        calls.append((args.toys, mode))
        assert args.layouts == 3 and args.seed == 890001 and args.num_envs == 128
        cost = {"legacy": 4., "anchored": 1., "anchored-no-rank": 3.}[mode]
        summary = dict(episodes=384, faults=0, goals=350, gentle_goals=111, clean_goals=101, falls=5,
                       events_per_episode=cost, mean_peak_n=cost * 60, first_forward_mps=.4, first_dx_m=768.,
                       wheel_hard_episodes=96, wheel_hard_rate=.25, rear_hard_episodes=192, rear_hard_rate=.5)
        layouts = [dict(seed=args.seed + i, episodes=128, faults=0, wheel_hard_episodes=32,
                        rear_hard_episodes=64, events_per_episode=cost, mean_peak_n=cost * 60,
                        risk_field_report=dict(observed_cells=i + 1, brier=.1 * i, rear_cells=10, rear_observed=7,
                                               rear_near_cells=i, rear_near_observed=i // 2, rear_brier=.1 * i)) for i in range(3)]
        entry = dict(sha256=paired.digest(args.eval_student), summary=summary, layouts=layouts)
        for row in layouts:
            row["control_audit"] = dict(source="student.act", checked_at="before_actuator_delay",
                                        control_ticks=100, teacher_commands=0, student_commands=12800)
        report = dict(student_only=True, policy_overrides={"eval_risk_map": mode}, eval_risk_map=mode, map_mode=mode.split("-")[0], field_rank=mode != "anchored-no-rank",
                      mode="student", sync_read=True, dr="deploy", vision_dr="v25", toys=args.toys,
                      num_envs=128, mix_i_dr=True, eval_full_dr=True, physics_full_probability=1.,
                      vision_heavy_probability=1., results=[entry])
        args.out.mkdir()
        (args.out / "evaluation.json").write_text(json.dumps(report))

    monkeypatch.setattr(paired.subprocess, "run", fake_run)
    cli = [str(source), "--out", str(out)]
    paired.main(cli)
    assert calls == [(n, label) for n in (48, 80) for label in paired.MODES]
    with pytest.raises(FileExistsError):
        paired.main(cli)
    result = json.loads((out / "paired.json").read_text())
    assert result["sha256"] == paired.digest(out / "frozen.pt") != paired.digest(source)
    for key in ("48", "80"):
        level = result["levels"][key]
        assert level["anchored_minus_legacy"]["events_per_episode"] == -3.
        assert level["rank_on_minus_off"]["events_per_episode"] == -2.
        assert level["summary"]["anchored"]["observed_cell_brier"] == pytest.approx(.8 / 6)
        assert level["summary"]["anchored"]["events_per_net_x_m"] == .5
        assert level["summary"]["anchored"]["rear_brier"] == pytest.approx(.1)
        assert level["summary"]["anchored"]["rear_near_coverage"] == pytest.approx(1/3)
        assert level["summary"]["anchored"]["rear_observed_fraction"] == .7
    for arm in ("paired", *paired.MODES):
        page = (out / f"{arm}.html").read_text(encoding="utf-8")
        assert result["sha256"] in page and "48 玩具" in page and "80 玩具" in page
        assert "25.00%" in page and "33.33%" in page and "0.10000" in page
        assert "后方全格 Brier" in page and "全图有证据格 Brier" in page
        assert ("-3.000" in page) == (arm == "paired")
    base = json.loads((out / "48-legacy/evaluation.json").read_text())
    assert result["student_only_verified"]
    for key, value in (("teacher_commands", 1), ("student_commands", 0), ("control_ticks", 0)):
        audit = base["results"][0]["layouts"][1]["control_audit"]
        original, audit[key] = audit[key], value
        with pytest.raises(ValueError, match="student action counts"):
            paired.summarize(base, "legacy", result["sha256"], 48, 128, result["seeds"])
        audit[key] = original
    for sha, mode, seeds in (("other", "legacy", result["seeds"]),
                             (result["sha256"], "anchored", result["seeds"]),
                             (result["sha256"], "legacy", [1, 2, 3])):
        with pytest.raises(ValueError):
            paired.summarize(base, mode, sha, 48, 128, seeds)

def test_offline_reports_missing_values_and_escaping(tmp_path):
    old = dict(sha256="<injected>", seeds=["a&b"], levels={"48": {"summary": {"legacy": {
        "episodes": 0, "goals": 0, "rear_brier": None, "mean_peak_n": float("nan")}}}})
    paired.write_reports(tmp_path, old)
    page = (tmp_path / "legacy.html").read_text(encoding="utf-8")
    assert "&lt;injected&gt;" in page and "a&amp;b" in page and "<injected>" not in page
    assert "<td>—</td>" in page and "<td>nan</td>" not in page and "0.00%" not in page
    with pytest.raises(FileExistsError):
        paired.write_reports(tmp_path, old)
