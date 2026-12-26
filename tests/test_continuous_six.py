"""Exercise the real timeline and fork boundaries without a simulator or checkpoints."""
import pytest

from tools import mix_i_timeline as timeline


@pytest.fixture
def study(tmp_path, monkeypatch):
    batch = timeline.batch
    trial, out = tmp_path / "I", tmp_path / "study"
    origin = trial / "train"
    origin.mkdir(parents=True)
    out.mkdir()
    (origin / "latest.pt").write_text("1800")
    (origin / "metrics.jsonl").write_text("prefix\n")
    (trial / "student-1800.pt").write_text("original")
    (trial / "source.pt").write_text("source")
    identity = dict(trial="I", suite="fade", arm="single-lock-fade", policy="fixed-budget",
                    mesh=None, seed=990101, source_iteration=7300, source=batch.digest(trial / "source.pt"),
                    original_checkpoint=batch.digest(origin / "latest.pt"),
                    original_student=batch.digest(trial / "student-1800.pt"))
    calls = []

    def fork(src, folder, mesh, *, map_mode, single_lock, fade_distill, extra_iters, source_sha256):
        assert single_lock and fade_distill and map_mode == "legacy"
        assert batch.digest(src) == source_sha256
        start = int(src.read_text())
        stop = start + extra_iters
        folder.mkdir()
        batch.write(folder / "provenance.json", dict(source_sha256=source_sha256, stop_after=stop,
                    risk_map_mode=map_mode, field_rank="swept_v1", action_profile="single_lock",
                    fade_distill=timeline.design.ARMS[identity["arm"]].fade_version))
        return ["bash", "distill.sh", start, stop]

    def train(root, uid, name, args, *, checkout):
        start, stop = args
        calls.append(("train", start, stop))
        folder = root / name
        assert (folder / "metrics.jsonl").read_text().startswith("prefix\n")
        (folder / "latest.pt").write_text(str(stop))
        (folder / "student.pt").write_text(str(stop))

    def assess(root, uid, ck, tag, mesh, **protocol):
        calls.append(("eval", tag))
        assert ck.is_file()
        assert protocol["vision_seed_mode"] == "layout"
        profile = "conditioned" if tag in ("source", 1800) else "single_lock"
        return {n: dict(results=[dict(layouts=[])], map_mode="legacy", field_rank=True, action_profile=profile)
                for n in batch.LEVELS}

    monkeypatch.setattr(timeline.fork_risk_map, "fork", fork)
    monkeypatch.setattr(batch, "command", train)
    monkeypatch.setattr(batch, "assess", assess)
    monkeypatch.setattr(batch, "compare", lambda *_: {})
    monkeypatch.setattr(timeline, "verify_training", lambda *_: dict(min_gpu_margin_mib=3000))
    monkeypatch.setattr(timeline, "validate", lambda records, *_: {n: dict(events_per_net_x_m=1.) for n in records})
    monkeypatch.setattr(timeline, "screen", lambda *_: (False, "Regression"))
    monkeypatch.setattr(timeline.mix_i_timeline_report, "render", lambda *_: "report")
    monkeypatch.setattr(timeline.mix_i_timeline_report, "publish", lambda *_: None)
    return trial, out, identity, calls


@pytest.mark.parametrize("through", [6000, 50000])
def test_continuous_only_evaluates_after_requested_target(study, through):
    trial, out, identity, calls = study
    identity["continuous"] = True
    assert timeline.study(trial, out, identity, "GPU-test", through)
    assert calls[0] == ("train", 1800, through)
    assert len(calls) == 3 and set(calls[1:]) == {("eval", "source"), ("eval", through)}
    target = out / f"timeline-{through}.json"
    assert list(out.glob("timeline-*.json")) == [target]
    assert timeline.batch.read(target)["screen_passed"] is False
    assert (trial / "train/latest.pt").read_text() == "1800"


def test_default_keeps_intermediate_evaluations(study):
    trial, out, identity, calls = study
    assert timeline.study(trial, out, identity, "GPU-test", 6000)
    assert calls == [("eval", "source"), ("eval", 1800), ("train", 1800, 2400), ("eval", 2400),
                     ("train", 2400, 3000), ("eval", 3000), ("train", 3000, 6000), ("eval", 6000)]


def test_failed_training_never_starts_evaluation(study, monkeypatch):
    trial, out, identity, calls = study
    identity["continuous"] = True

    def fail(*args, **kwargs):
        raise RuntimeError("trainer stopped")

    monkeypatch.setattr(timeline.batch, "command", fail)
    with pytest.raises(RuntimeError, match="trainer stopped"):
        timeline.study(trial, out, identity, "GPU-test", 6000)
    assert not calls
    assert not list(out.glob("timeline-*.json"))


def test_extend_completed_target_without_intermediate_forks(study):
    trial, out, identity, calls = study
    identity["continuous"] = True
    assert timeline.study(trial, out, identity, "GPU-test", 6000)
    assert timeline.study(trial, out, identity, "GPU-test", 50000)
    assert [c for c in calls if c[0] == "train"] == [("train", 1800, 6000), ("train", 6000, 50000)]
    assert {c[1] for c in calls if c[0] == "eval"} == {"source", 6000, 50000}
