"""Exercise real git snapshots, launch contracts, pairing and routing without GPUs."""
import csv
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools import impact_six as six, mix_i_batch as batch


def _checkpoint(trial, step):
    meta = batch.read(trial / "manifest.json")
    cfg = dict(ppo_reward="impact_v3", teacher_sha256=meta["teacher"], robot_sha256=meta["robot"],
               initial_student=dict(sha256=meta["source"]))
    if meta.get("impact_terms"):
        cfg.update(impact_terms=meta["impact_terms"], impact_revision="per_leg_v1")
    train = trial / "train"
    state = dict(version="mix_i_v1", seed=31517, layout_iters=25, until=50000, iteration=step)
    torch.save(dict(iteration=step, config=cfg, mix_g=state, student={}, optimizer={"step": step}, auxiliary={},
                    format="fixture", profile="paper", frequency=3.2),
               train / "latest.pt")
    (train / "metrics.jsonl").write_text("".join('{"iteration":%d}\n' % i for i in range(1, step + 1)))


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    root.mkdir()
    monkeypatch.setattr(batch, "ROOT", root)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    distill = root / "student/forget_me_not/t1/distill.py"
    distill.parent.mkdir(parents=True)
    distill.write_text("impact_v3 --impact-terms")
    batch.git("add", "student")
    batch.git("-c", "user.email=test@example.org", "-c", "user.name=Test", "commit", "-qm", "fixture")
    for name in ("mix-h", "mix-e", "mix-i", "memory-m"):
        batch.git("update-ref", f"refs/remotes/origin/experiment/toy-distill-{name}", "HEAD")
    prev, out = tmp_path / "old", tmp_path / "new"
    xml, teacher = tmp_path / "t1.xml", tmp_path / "teacher.pt"
    xml.write_text("fixture robot")
    teacher.write_text("fixture teacher")
    cfg = dict(sync_read=True, mixed_variant="H", adaptive_distill="adaptive_v2", action_profile="conditioned",
               mixed_schedule={}, gait="trot-precision", vision_dr="v25", teacher_iteration=22408,
               teacher_toys=80, robot_sha256=batch.digest(xml), teacher_sha256=batch.digest(teacher))
    sources = {}
    for key in ("E", "H"):
        source = tmp_path / f"{key}.pt"
        torch.save(dict(profile="paper", optimizer={}, iteration=123,
                        config=dict(cfg, mixed_variant=key, risk_windows=key == "E",
                                    risk_field=key == "E")), source)
        sources[key] = source
    args = SimpleNamespace(action="pilot", xml=xml, teacher=teacher, out=prev, mesh=None, runs=tmp_path,
                           source=[f"{k}={v}" for k, v in sources.items()])
    batch.prepare(args, ["H", "I", "E"])
    for key in ("I", "E"):
        trial = prev / key
        train = trial / "train"
        train.mkdir()
        latest = train / "latest.pt"
        (train / "frozen_teacher.pt").write_bytes(teacher.read_bytes())
        _checkpoint(trial, 300)
        delta = dict(goal_rate=0., fall_rate=0., gentle_goal_rate=0., first_forward_mps=0.,
                     mean_peak_n=0., events_per_episode=0.)
        batch.write(trial / "report-300.json", dict(health=dict(through=300), verdict="pass",
                                                    delta=dict.fromkeys(batch.LEVELS, delta),
                                                    checkpoint=batch.digest(latest)))
    return prev, out


def test_preflight_readonly_and_rejects_drift(inputs, monkeypatch):
    prev, out = inputs
    monkeypatch.setattr(batch, "gpu_uuid", lambda gpu: pytest.fail("plan queried GPU"))
    six.main(["plan", "--previous", str(prev), "--out", str(out)])
    assert not out.exists()
    (prev / "E/train/latest.pt").write_text("different")
    with pytest.raises(ValueError, match="unchanged"):
        six.preflight(prev, out)
    assert not out.exists()


def test_six_pinned_jobs_and_paired_output(inputs, tmp_path, monkeypatch):
    prev, out = inputs
    calls = {}
    monkeypatch.setattr(batch, "gpu_uuid", lambda gpu: f"GPU-{gpu}")
    monkeypatch.setattr(batch.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(batch, "check_run", lambda path, n, **kw: dict(through=n, min_gpu_margin_mib=2048))

    def command(trial, uid, name, cmd):
        if cmd[0] == "eval":
            folder = Path(cmd[cmd.index("--out")+1])
            folder.mkdir()
            tag = int(folder.name.split("-")[1])
            n = int(cmd[cmd.index("--toys")+1])
            layouts = [dict(seed=i, episodes=128, faults=0, events_per_episode=5., mean_peak_n=150.)
                       for i in range(890001, 890004)]
            metrics = dict(episodes=384, faults=0, goals=300, gentle_goals=0, clean_goals=0,
                           falls=10, first_forward_mps=.45, wheel_hard_episodes=4,
                           events_per_episode=5., mean_peak_n=150.)
            batch.write(folder / "evaluation.json", dict(
                mode="student", dr="deploy", vision_dr="v25", eval_full_dr=True, mix_i_dr=True,
                physics_full_probability=1., vision_heavy_probability=1., toys=n, num_envs=128, start_mode="standard",
                results=[dict(layouts=layouts, summary=metrics, iteration=tag, sha256=batch.digest(cmd[1]))]))
            return
        stop = cmd[cmd.index("--stop-after")+1]
        calls[trial.name] = (uid, cmd[0], stop)
        meta = batch.read(trial / "manifest.json")
        config = dict(initial_student=dict(sha256=meta["source"]), ppo_reward="impact_v3")
        if trial.name in batch.IMPACT_ARMS:
            terms = batch.IMPACT_ARMS[trial.name]
            assert meta["impact_terms"] == terms
            assert meta["source"] == batch.digest(prev / "H/source.pt")
            assert ("--impact-terms" in cmd) == bool(terms)
            if terms:
                assert [cmd[cmd.index("--impact-terms")+1]] == terms
                config.update(impact_terms=terms, impact_revision="per_leg_v1")
        train = trial / "train"
        train.mkdir(exist_ok=True)
        for filename in ("student.pt", "latest.pt"):
            torch.save(dict(iteration=stop, config=config), train / filename)
    monkeypatch.setattr(batch, "command", command)
    # Unchanged scores trigger the existing 1,800 review gate. No automatic promotion.
    assert not six.run(six.preflight(prev, out), prev)
    assert calls == {"E": ("GPU-4", "resume", 1800), "I": ("GPU-6", "resume", 1800),
                     "P": ("GPU-1", "mix-i", 300), "S": ("GPU-3", "mix-i", 300),
                     "C0": ("GPU-5", "mix-i", 300), "W": ("GPU-7", "mix-i", 300)}
    assert len(list(csv.DictReader((out / "impact-300.csv").open()))) == 16
    assert batch.read(prev / "I/report-1800.json")["verdict"].startswith("review:")
    assert batch.read(out / "S/report-300.json")["verdict"] == "pass"
    assert not (prev / "H/train").exists()


def test_holdout_never_trains_or_changes_eligibility(inputs, monkeypatch):
    prev, _ = inputs
    trial = prev / "H"
    export = trial / "student-300.pt"
    export.write_bytes(b"original export")
    review = dict(health=dict(through=300), verdict="review: regression at [48]")
    batch.write(trial / "report-300.json", review)
    for n in batch.LEVELS:
        path = trial / f"eval-300-{n}"
        path.mkdir()
        batch.write(path / "evaluation.json", dict(results=[dict(sha256=batch.digest(export), iteration=300)]))
    calls = []

    def evaluate(trial, uid, name, cmd):
        assert cmd[0] == "eval"
        assert cmd[cmd.index("--seed")+1] == 890101 and cmd[cmd.index("--layouts")+1] == 6
        assert cmd[1] == (export if "holdout-300" in name else trial / "source.pt")
        calls.append(name)
        out = cmd[cmd.index("--out")+1]
        out.mkdir()
        batch.write(out / "evaluation.json", dict(
            toys=cmd[cmd.index("--toys")+1], start_mode="standard", num_envs=128,
            results=[dict(sha256=batch.digest(cmd[1]), layouts=[dict(seed=i) for i in range(890101, 890107)])]))
    monkeypatch.setattr(batch, "command", evaluate)
    monkeypatch.setattr(batch, "compare", lambda *a: dict(goal_rate=0., fall_rate=0., gentle_goal_rate=0.,
                                                         first_forward_mps=0., events_per_episode=0., mean_peak_n=0.))
    assert batch.recheck(trial, "GPU-test") and len(calls) == 8
    assert batch.read(trial / "report-300.json") == review
    assert batch.read(trial / "recheck-300.json")["holdout_screen"] == "pass"
    with pytest.raises(ValueError, match="regression"):
        batch.run_trial(trial, "GPU-test", 1800)


def test_legacy_pass_with_regression_cannot_handoff(inputs):
    prev, out = inputs
    path = prev / "E/report-300.json"
    report = batch.read(path)
    report["delta"]["80"].update(mean_peak_n=100., mean_peak_n_reduction=-1.)
    batch.write(path, report)
    with pytest.raises(ValueError, match="regression"):
        six.preflight(prev, out)
    assert not out.exists()


def test_interrupted_handoff_preserves_state_and_repairs_tail(inputs, monkeypatch):
    prev, _ = inputs
    trial = prev / "E"
    train = trial / "train"
    original = batch.digest(train / "latest.pt")
    archive = trial / "resume-300"
    metrics = train / "metrics.jsonl"
    calls = []

    def interrupt(trial, uid, name, cmd):
        assert cmd[:3] == ["resume", "--resume", train / "latest.pt"]
        assert cmd[cmd.index("--stop-after")+1] == 1800
        assert batch.digest(archive / "latest.pt") == original
        step = torch.load(train / "latest.pt", weights_only=True)["iteration"]
        assert len(metrics.read_text().splitlines()) == step
        calls.append(step)
        raise RuntimeError("test interruption")

    monkeypatch.setattr(batch, "command", interrupt)
    for step in (300, 300, 900):
        if step == 900:
            _checkpoint(trial, step)
            tail = b'{"iteration":901}\n{"iteration":902'
            with metrics.open("ab") as f:
                f.write(tail)
        with pytest.raises(RuntimeError, match="test interruption"):
            batch.run_trial(trial, "GPU-test", 1800)
    assert calls == [300, 300, 900]
    assert next(trial.glob("metrics-after-900-*.jsonl")).read_bytes() == tail
    assert len((archive / "metrics.jsonl").read_text().splitlines()) == 300
    assert torch.load(archive / "latest.pt", weights_only=True)["optimizer"]["step"] == 300
    assert batch.digest(archive / "frozen_teacher.pt") == batch.digest(trial / "teacher.pt")


def test_resume_rejects_gap_wrong_schedule_or_live_writer(inputs, monkeypatch):
    from tools.mix_i_recovery import _training_lock
    prev, _ = inputs
    trial = prev / "I"
    train = trial / "train"
    monkeypatch.setattr(batch, "command", lambda *args: pytest.fail("unsafe launch"))
    _checkpoint(trial, 900)
    with _training_lock(train), pytest.raises(RuntimeError, match="already owns|lock exists"):
        batch.run_trial(trial, "GPU-test", 1800)
    path = train / "metrics.jsonl"
    data = path.read_bytes().replace(b'{"iteration":612}\n', b'')
    path.write_bytes(data)
    with pytest.raises(ValueError, match="612"):
        batch.run_trial(trial, "GPU-test", 1800)
    assert path.read_bytes() == data
    state = torch.load(train / "latest.pt", weights_only=True)
    state["mix_g"]["seed"] += 1
    torch.save(state, train / "latest.pt")
    with pytest.raises(ValueError, match="schedule"):
        batch.run_trial(trial, "GPU-test", 1800)


def test_six_resume_skips_finished_jobs_and_recovers_pilot(inputs, monkeypatch):
    prev, out = inputs
    args = six.preflight(prev, out)
    args.action = "pilot"
    batch.prepare(args, six.PILOT.values())
    for gpu, key in {**six.PILOT, **six.CONTINUE}.items():
        trial = (out if gpu in six.PILOT else prev) / key
        if key == "S":
            (trial / "train").mkdir()
            (trial / "train/frozen_teacher.pt").write_bytes((trial / "teacher.pt").read_bytes())
            _checkpoint(trial, 125)
        else:
            n = 300 if gpu in six.PILOT else 1800
            batch.write(trial / f"report-{n}.json", dict(health=dict(through=n), verdict="pass"))
    calls = []

    def interrupt(trial, uid, name, cmd):
        calls.append((trial.name, uid, cmd[0], cmd[cmd.index("--stop-after")+1]))
        assert "--impact-terms" not in cmd
        raise RuntimeError("test interruption")

    monkeypatch.setattr(batch, "command", interrupt)
    monkeypatch.setattr(batch, "gpu_uuid", lambda gpu: {3: "GPU-3"}[gpu])
    args.action = "resume"
    assert not six.run(args, prev)
    assert calls == [("S", "GPU-3", "resume", 300)]
    (out / "S/train/latest.pt").unlink()
    with pytest.raises(ValueError, match="missing checkpoint"):
        six.run(args, prev)

def test_completion_recovers_only_student_after_interrupted_export(inputs):
    prev, _ = inputs
    trial = prev / "E"
    student = trial / "train/student.pt"
    torch.save({"iteration": 1775}, student)
    _checkpoint(trial, 1800)
    report = batch.read(trial / "report-300.json")
    step = batch.prepare_checkpoint(trial, batch.read(trial / "manifest.json"), 1800, 300, report["checkpoint"])
    export = torch.load(student, weights_only=True)
    assert step == export["iteration"] == 1800
    assert "optimizer" not in export and "auxiliary" not in export
    assert torch.load(next(trial.glob("previous-student-*.pt")), weights_only=True)["iteration"] == 1775
