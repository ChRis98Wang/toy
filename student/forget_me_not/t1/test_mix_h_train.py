"""Exercise the H training boundary, both control objectives and checkpoint loading."""
import json

import pytest

from . import distill, distill_variant
from .distill_policy import JointController
from .mix_h import DEMONSTRATION, FADE_END, MixH, PERCEPTION
from .test_mix_g_train import _training_fixture
from .test_v2_schedule import _advance, _args, _checkpoint, _resume


@pytest.mark.parametrize("warmup", [True, False])
@pytest.mark.parametrize("variant,profile", [
    ("H", "conditioned"), ("B", "history"), ("C", "latest"), ("D", "history"),
])
def test_train_focused_resume_on_other_checkout(monkeypatch, tmp_path, warmup, variant, profile):
    source, out, base = _training_fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(distill_variant, "PERCEPTION_WARMUP", warmup)
    options = [] if variant == "H" else [
        "--variant", variant, "--perception-warmup" if warmup else "--no-perception-warmup",
    ]
    args = distill.options(base + options + ["--fresh-mix", "--out", str(out), "--teacher", str(source),
                                   "--until", "17", "--stop-after", "12"])
    assert args.variant == variant
    distill.train(args, tmp_path)
    latest = out / "latest.pt"
    monkeypatch.setattr(distill_variant, "PERCEPTION_WARMUP", not warmup)
    args = distill.options(base + ["--resume", str(latest), "--preset", distill.SYNC_PRESET])
    distill.train(args, tmp_path)
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in rows] == list(range(1, 18))
    assert all(r["teacher_iteration"] == 22408 and r["toys"] == 4 for r in rows)
    assert all(r["mix_h_perception_warmup"] is warmup for r in rows)
    assert all(("joint_loss" not in r) == (warmup and i < PERCEPTION) for i, r in enumerate(rows))
    assert all((r["mix_h_phase"] == "perception") == (warmup and i < PERCEPTION) for i, r in enumerate(rows))
    assert all(r["teacher_probability"] == 1. for r in rows[:DEMONSTRATION])
    assert 0. < rows[-1]["teacher_probability"] < 1.
    assert rows[-1]["future_risk_samples"] > 0 and rows[-1]["h_student_action_share"] > 0
    assert all(r["mix_g_assist"] == 0. and not r["mix_v2_ppo_ready"] for r in rows)
    JointController.from_checkpoint(out / "probe-000017.pt")
    assert all(row["mixed_variant"] == variant for row in rows)
    _, ck = distill.read_student(latest)
    assert ck["config"]["mixed_schedule"]["perception_warmup"] is warmup
    assert ck["config"]["action_profile"] == profile
    assert bool(ck["config"].get("plan_action")) == (variant == "B")
    assert ck["config"]["vision_dr"] == "v25" and ck["config"]["dr_profile"] == "deploy"
    assert ck["mix_g"]["version"] == MixH.version


def test_explicit_cli_and_ppo_transition(tmp_path):
    assert _args("--fresh-mix", "--perception-warmup").perception_warmup
    assert not _args("--fresh-mix", "--no-perception-warmup").perception_warmup
    for extra in (["--variant", "F", "--perception-warmup"], ["--variant", "H", "--legacy-mix"],
                  ["--depth-probe", "blank"]):
        with pytest.raises(SystemExit):
            _args("--fresh-mix", *extra)
    args = _args("--fresh-mix", "--perception-warmup")
    _, _, spec, sampler = distill._adaptive_schedule(args, {}, None)
    assert args.teacher_only_iters == DEMONSTRATION * 2
    assert args.anneal_iters == (FADE_END - DEMONSTRATION) * 2
    while not sampler.ppo_ready and sampler.iteration < 600:
        _advance(sampler)
    assert sampler.ppo_ready
    ck = _checkpoint(args, spec, sampler)
    ck["config"]["mixed_variant"] = "H"
    ppo = _args("--adaptive-mix", "--ppo-from", "student.pt")
    _, _, ppo_spec, fine = distill._adaptive_schedule(ppo, ck, None)
    assert not ppo_spec["perception_warmup"] and ppo_spec["warmup"] == ppo_spec["anneal"] == 0
    _advance(fine, 4)
    ck = _checkpoint(ppo, ppo_spec, fine)
    ck["config"]["mixed_variant"] = "H"
    resumed = distill._adaptive_schedule(_resume(tmp_path), ck, None)[-1]
    assert resumed.state_dict() == fine.state_dict() and resumed.current(5).beta == 0.
