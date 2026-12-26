"""Duration-study tests. No GPU, hardware, external files or model downloads."""

import json

import pytest
import torch

from tools import mix_i_timeline as study
from . import distill
from .test_fork_risk_map import _source


def _deltas():
    return {n: dict(fall_rate=0., goal_rate=.01, gentle_goal_rate=0., first_forward_mps=0.,
                    events_per_episode=-.2, events_per_episode_reduction=.1, mean_peak_n=-8.,
                    mean_peak_n_reduction=.05, paired_wins=6, wheel_hard_rate=0.) for n in study.batch.LEVELS}


def test_fall_screen_never_traded_for_arrivals():
    delta = _deltas()
    delta[24].update(fall_rate=(20 - 11) / 384, goal_rate=.0338)
    delta[80].update(fall_rate=-.0521, goal_rate=.0807)
    for stop in study.STOPS:
        ok, reason = study.screen(delta, stop)
        assert not ok and "24/fall_rate" in reason
    delta[24]["fall_rate"] = .02
    assert study.screen(delta, 1800)[0]


@pytest.mark.parametrize("row", [
    dict(gentle_goal_rate=-.0501), dict(goal_rate=-.06), dict(first_forward_mps=-.1),
    dict(events_per_episode=.2, events_per_episode_reduction=-.12),
    dict(mean_peak_n=6, mean_peak_n_reduction=0),
])
def test_safety_screens_apply_at_every_stop(row):
    delta = _deltas()
    delta[16].update(row)
    assert not study.screen(delta, 1800)[0]
    assert not study.screen(delta, 6000)[0]


def test_late_evidence_and_no_auto_promotion():
    delta = _deltas()
    delta[24]["paired_wins"] = 5
    delta[48]["wheel_hard_rate"] = .01
    assert study.screen(delta, 3000)[0] and not study.screen(delta, 6000)[0]
    delta[24]["paired_wins"] = 6
    assert study.screen(delta, 6000)[0]
    ok, reason = study.screen(delta, 50000)
    assert ok and "completed" in reason


def _records(step, sha):
    result = {}
    for n in study.batch.LEVELS:
        row = dict(start_mode="standard", episodes=128, goals=112, gentle_goals=0, falls=5,
                   clean_goals=0, faults=0, wheel_hard_episodes=120, first_forward_mps=.46,
                   events_per_episode=20., mean_peak_n=310., control_audit=dict(
                       source="student.act", checked_at="before_actuator_delay", control_ticks=200,
                       teacher_commands=0, student_commands=128 * 200))
        rows = [dict(row, seed=990101 + i) for i in range(10)]
        totals = dict(row, episodes=1280, first_dx_m=4050., goals=1120, wheel_hard_episodes=1200, falls=50)
        result[n] = dict(toys=n, sync_read=True, num_envs=128, vision_seed_mode='layout', student_only=True, policy_mode="checkpoint",
                         policy_overrides={}, start_mode="standard", mode="student", dr="deploy", vision_dr="v25",
                         mix_i_dr=True, eval_full_dr=True, physics_full_probability=1., vision_heavy_probability=1.,
                         results=[dict(iteration=step, sha256=sha, layouts=rows, summary=totals)])
        if step != 7225:
            result[n].update(map_mode="legacy", field_rank=True)
    return result


def test_incomplete_or_assisted_probe_rejected():
    raw = _records(1800, "a")
    rows = raw[24]["results"][0]["layouts"]
    rows[-1]["control_audit"]["teacher_commands"] = 1
    with pytest.raises(ValueError, match="audit"):
        study.validate(raw, 1800, 990101, "a")
    rows.clear()
    with pytest.raises(ValueError, match="Unmatched"):
        study.validate(raw, 1800, 990101, "a")


@pytest.mark.parametrize("key,variant", [("I", "F"), ("E", "E")])
@pytest.mark.parametrize("arm", study.ARMS)
def test_duration_study_rechecks_then_preserves_map(tmp_path, monkeypatch, key, variant, arm):
    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(study.fork_risk_map, "ROOT", tmp_path)
    monkeypatch.setattr(study.batch, "git", lambda *args: "" if args[0] == "status" else "audit-code")
    monkeypatch.setattr(study.batch, "check_run", lambda folder, step: dict(through=step, min_gpu_margin_mib=2500))
    trial, out = tmp_path / key, tmp_path / "timeline"
    initial = _source(tmp_path, variant)
    trial.mkdir()
    out.mkdir()
    train = trial / "train"
    initial.parent.rename(train)
    frozen = train / "latest.pt"
    (trial / "source.pt").write_bytes(b"baseline")
    (train / "metrics.jsonl").write_text("test prefix\n")
    source = study.batch.digest(trial / "source.pt")
    ck = torch.load(frozen, weights_only=True)
    ck["config"]["initial_student"] = dict(sha256=source, iteration=7225)

    def emit(folder, step):
        ck["iteration"] = ck["mix_g"]["iteration"] = step
        ck["steps_collected"] = step * 128 * 1024
        torch.save(ck, folder / "latest.pt")
        torch.save({k: ck[k] for k in ("format", "frequency", "profile", "iteration", "config", "student")}, folder / "student.pt")

    emit(train, 1800)
    original = study.batch.digest(frozen)
    study.batch.pin(train / "student.pt", trial / "student-1800.pt")
    study.batch.write(trial / "manifest.json", dict(iteration=7225, source=source, mesh=None,
                      branch="experiment/toy-distill-mix-" + key.lower(), teacher=ck["config"]["teacher_sha256"],
                      robot=ck["config"]["robot_sha256"]))
    review = dict(verdict="review: regression at [24]", checkpoint=original, health=dict(through=1800))
    study.batch.write(trial / "report-1800.json", review)
    raw = _records(1800, study.batch.digest(train / "student.pt"))
    for n, data in raw.items():
        folder = trial / f"eval-1800-{n}"
        folder.mkdir()
        study.batch.write(folder / "evaluation.json", data)
    fixed = key == "I"
    identity = study.inputs(trial, out, 990101, "fixed-budget" if fixed else "screened", arm=arm, gpu=6)
    calls = []

    def command(root, uid, name, args, *, checkout):
        assert root == out and checkout == tmp_path and uid == "GPU-test"
        argv = list(map(str, args))
        if argv[0] == "eval":
            assert "--eval-full-dr" in argv and "--eval-mix-i-dr" in argv
            assert argv[argv.index("--layouts") + 1] == "10"
            assert argv[argv.index("--vision-seed-mode") + 1] == "layout"
            step = 7225 if name.startswith("eval-source") else int(name.split("-")[1])
            n = int(argv[argv.index("--toys") + 1])
            folder = out / name
            folder.mkdir()
            data = _records(step, study.batch.digest(args[1]))[n]
            if step != 7225:
                data.update(map_mode=ck["config"].get("risk_map_mode", "legacy"),
                            field_rank=ck["config"]["field_rank"] == "swept_v1")
            study.batch.write(folder / "evaluation.json", data)
        else:
            assert argv[0] == "resume"
            opts = distill.options(["--toy-root", str(tmp_path), *argv[1:]])
            assert opts.until == 50000 and opts.stop_after in study.STOPS[1:] and opts.fast_distill
            assert (opts.resume.parent / "metrics.jsonl").read_text() == "test prefix\n"
            if calls or arm == "legacy":
                assert study.batch.digest(opts.resume) == study.batch.digest(
                    frozen if not calls else out / f"train-{calls[-1]}/latest.pt")
            ck.update(torch.load(opts.resume, map_location="cpu", weights_only=True))
            assert ck["config"].get("risk_map_mode", "legacy") == arm.split("-")[0]
            assert (ck["config"]["field_rank"] == "off") == (arm == "anchored-no-rank")
            calls.append(opts.stop_after)
            emit(opts.resume.parent, opts.stop_after)

    monkeypatch.setattr(study.batch, "command", command)
    assert study.study(trial, out, identity, "GPU-test", 3000)
    assert study.study(trial, out, identity, "GPU-test", 3000)  # repeat never trains twice
    assert calls == [2400, 3000]
    assert "1,800" in (out / "timeline-1800.html").read_text()
    assert study.study(trial, out, identity, "GPU-test", 50000) == fixed
    assert calls == (list(study.STOPS[1:]) if fixed else [2400, 3000, 6000])
    assert (out / "experiments.csv").is_file() and (out / "index.html").is_file()
    assert [json.loads(line)["through"] for line in (out / "events.jsonl").read_text().splitlines()
            if json.loads(line)["event"] == "train"] == calls
    if fixed:
        final = study.batch.read(out / "timeline-50000.json")
        assert not final["may_continue"] and not final["screen_passed"]
        assert study.study(trial, out, identity, "GPU-test", 50000)
        assert calls == list(study.STOPS[1:])
    assert study.batch.digest(frozen) == original and study.batch.read(trial / "report-1800.json") == review
    assert study.batch.read(out / "timeline-6000.json")["may_continue"] == fixed
    assert (out / "train-12000").exists() == fixed
    export = out / "train-6000/student.pt"
    wrong = torch.load(export, weights_only=True)
    wrong["student"].pop(next(iter(wrong["student"])))
    torch.save(wrong, export)
    with pytest.raises(ValueError, match="export"):
        study.verify_training(export.parent, 6000, identity)

    (out / "train-3000").rename(out / "archived")
    with pytest.raises(ValueError, match="refusing to repeat"):
        study.study(trial, out, identity, "GPU-test", 3000)


def test_recover_only_from_committed_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(study.batch, "check_run", lambda folder, step: dict(min_gpu_margin_mib=2000))
    src = _source(tmp_path, "F")
    ck = torch.load(src, weights_only=True)
    cfg = ck["config"]
    cfg.update(initial_student={"sha256": "source"})
    ck["iteration"] = ck["mix_g"]["iteration"] = 2025
    torch.save(ck, src)
    log = src.parent / "metrics.jsonl"
    prefix = b"".join((json.dumps({"iteration": i}) + "\n").encode() for i in range(1, 2026))
    log.write_bytes(prefix + b"partial")
    info = dict(trial="I", arm="legacy", source="source", teacher=cfg["teacher_sha256"], robot=cfg["robot_sha256"], mesh=None)
    cmd = study.recover(src.parent, info, 1800, 3000, {})
    assert log.read_bytes() == prefix
    assert next(src.parent.glob("uncommitted-*")).read_bytes() == b"partial"
    assert cmd[0] == "resume" and cmd[-1] == 3000
    log.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Missing iteration"):
        study.recover(src.parent, info, 1800, 3000, {})
