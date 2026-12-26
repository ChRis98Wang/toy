"""Integration checks with synthetic checkpoints and stubbed GPU work."""
from pathlib import Path
from types import SimpleNamespace
import subprocess

import pytest
import torch

from tools import mix_i_batch as batch


def test_jobs_and_safety_filters():
    assert batch.jobs("1:HW,3:F,4:E,5:H,7:RF,7:I")[7] == ["RF", "I"]
    with pytest.raises(ValueError):
        batch.jobs("0:M,1:M")
    delta = {n: dict(events_per_episode=-.4, mean_peak_n=-20, wheel_hard_rate=-.01,
                     paired_wins=2, events_per_episode_reduction=.12, mean_peak_n_reduction=.09,
                     goal_rate=-.01, gentle_goal_rate=.03, fall_rate=0., first_forward_mps=-.01)
             for n in batch.LEVELS}
    assert batch.verdict(delta, 1800) == "pass"
    for metric, value in (("paired_wins", 1), ("events_per_episode_reduction", .01),
                          ("mean_peak_n_reduction", .04)):
        too_small = {n: {**d, metric: value} for n, d in delta.items()}
        assert batch.verdict(too_small, 1800) != "pass"
    for key, value in (("goal_rate", -.06), ("fall_rate", .025), ("first_forward_mps", -.06),
                       ("gentle_goal_rate", -.06)):
        assert batch.verdict({**delta, 80: {**delta[80], key: value}}, 300) != "pass"
    for d in delta.values():
        d["wheel_hard_rate"] = .01
    assert batch.verdict(delta, 1800) != "pass"


def test_reject_occupied_gpu(monkeypatch):
    def smi(cmd, **kwargs):
        return "1234" if "--query-compute-apps=pid" in cmd else "GPU-test, 23500, 24000"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(subprocess, "check_output", smi)
    with pytest.raises(ValueError, match="busy"):
        batch.gpu_uuid(0)


def test_seven_frozen_sources_and_handoff(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    root = tmp_path / "repo"
    root.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    git("init", "-q")
    (root / "student/forget_me_not/t1").mkdir(parents=True)
    (root / "student/forget_me_not/t1/distill.py").write_text("impact_v3")
    git("add", "student")
    git("-c", "user.name=Test", "-c", "user.email=t@example.org", "commit", "-qm", "test")
    monkeypatch.setattr(batch, "ROOT", root)
    xml = tmp_path / "t1.xml"
    xml.write_text("test fixture")
    for key, (prefix, suffix) in batch.TRIALS.items():
        git("update-ref", "refs/remotes/origin/experiment/toy-distill-" + suffix, "HEAD")
        if key == "I":
            continue
        folder = runs / (prefix + "123")
        folder.mkdir(parents=True)
        teacher = folder / "frozen_teacher.pt"
        teacher.write_bytes(b"fixture")
        cfg = dict(teacher_sha256=batch.digest(teacher), robot_sha256=batch.digest(xml), teacher_iteration=22408,
                   teacher_toys=80, sync_read=True, adaptive_distill="adaptive_v2", vision_dr="v25",
                   gait="trot-precision", mixed_variant={"E":"E", "F":"F", "RF":"F"}.get(key, "H"),
                   risk_windows=key in ("E", "F", "RF"), risk_field=key in ("E", "RF"),
                   mixed_schedule=dict(perception_warmup=key=="HW"))
        torch.save(dict(optimizer={}, iteration=111, config=cfg, profile="m" if key=="M" else "paper"),
                   folder / "latest.pt")
    opts = SimpleNamespace(action="pilot", xml=xml, out=tmp_path/"trials", source=[],
                           teacher=None, mesh=None, runs=runs)
    batch.prepare(opts, list(batch.TRIALS))
    trial = opts.out / "I"
    assert batch.digest(trial / "source.pt") == batch.digest(opts.out / "H/source.pt")
    assert batch.digest(trial / "source.pt") != batch.digest(opts.out / "RF/source.pt")
    with pytest.raises(ValueError, match="completed pilot"):
        batch.run_trial(trial, "GPU-test", 300, audit=True)
    calls = []

    def stub(trial, uid, name, args):
        calls.append(args[0])
        if args[0] == "eval":
            out = Path(args[args.index("--out")+1])
            out.mkdir()
            layouts = [dict(seed=i) for i in range(890001, 890004)]
            batch.write(out/"evaluation.json", dict(toys=args[args.index("--toys")+1], num_envs=128,
                        start_mode="standard", results=[dict(sha256=batch.digest(args[1]), layouts=layouts)]))
            return
        assert args[args.index("--until")+1] == "50000"
        out = trial / "train"
        out.mkdir(exist_ok=True)
        ck = dict(config=dict(initial_student=dict(sha256=batch.digest(trial/"source.pt")), ppo_reward="impact_v3"),
                  iteration=args[args.index("--stop-after")+1])
        step = ck["iteration"]
        ck["config"].update(teacher_sha256=batch.digest(trial / "teacher.pt"), robot_sha256=batch.digest(xml))
        ck.update(optimizer={}, student={}, auxiliary={},
                  mix_g=dict(version="mix_i_v1", seed=31517, layout_iters=25, until=50000, iteration=step))
        (out / "frozen_teacher.pt").write_bytes((trial / "teacher.pt").read_bytes())
        (out / "metrics.jsonl").write_text("".join('{"iteration":%d}\n' % i for i in range(1, step + 1)))
        for file in ("latest.pt", "student.pt"):
            torch.save(ck, out / file)
    monkeypatch.setattr(batch, "command", stub)
    monkeypatch.setattr(batch, "check_run", lambda path, n: dict(through=n, min_gpu_margin_mib=5000))
    monkeypatch.setattr(batch, "compare", lambda *a: dict(goal_rate=0., gentle_goal_rate=0., fall_rate=0.,
                                                         events_per_episode=0., mean_peak_n=0., first_forward_mps=0.))
    assert batch.run_trial(trial, "GPU-test", 300)
    assert not batch.run_trial(trial, "GPU-test", 1800)
    with pytest.raises(ValueError, match="review"):
        batch.run_trial(trial, "GPU-test", 50000)
    assert calls.count("mix-i") == 1 and calls.count("resume") == 1 and calls.count("eval") == 12
