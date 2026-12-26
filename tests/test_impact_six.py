"""Exercise real git snapshots, launch contracts, pairing and routing without GPUs."""
import csv
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools import impact_six as six, mix_i_batch as batch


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
        torch.save(dict(iteration=300, config=dict(ppo_reward="impact_v3",
                   initial_student=dict(sha256=batch.digest(trial / "source.pt")))), latest)
        batch.write(trial / "report-300.json", dict(health=dict(through=300), verdict="pass",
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
                                                         first_forward_mps=0.))
    assert batch.recheck(trial, "GPU-test") and len(calls) == 8
    assert batch.read(trial / "report-300.json") == review
    assert batch.read(trial / "recheck-300.json")["holdout_screen"] == "pass"
    with pytest.raises(ValueError, match="regression"):
        batch.run_trial(trial, "GPU-test", 1800)
