"""Offline E/I checkpoint fork. No simulator or real policy files."""
import json
import shlex
import sys
from types import SimpleNamespace

import pytest
import torch

from tools import fork_risk_map as fork

from . import distill, mix_i, risk_field, risk_windows
from .distill_policy import ADAPTIVE_V2, JointStudent
from .distill_protocol import MARKER, protocol_config
from .test_mix_g_deploy import _payload


def _source(root, variant):
    (root / "assets").mkdir()
    (root / "assets/t1.xml").write_bytes(b"robot")
    src = root / "old/latest.pt"
    src.parent.mkdir()
    teacher = src.with_name("frozen_teacher.pt")
    teacher.write_bytes(b"teacher")
    is_e = variant == "E"
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True,
                         plan_frequency=3.2 if is_e else None, locked_plan=is_e)
    model.enable_candidates(3.2, locked=True, conditioned=not is_e)
    model.enable_risk_windows()
    model.enable_risk_field("future")
    model.enable_sweep(restore=True)
    opts = SimpleNamespace(device="cpu", lr=1.e-5, terrain_weight=.02, risk_weight=0., foothold_weight=.01)
    optimizer, heads = distill._training_modules(model, opts, SimpleNamespace(risk_mix=0.))
    model.risk_field.conv1.weight.sum().backward()
    optimizer.step()
    ck = _payload(model, variant)
    schedule = mix_i.MixI(31517, 25, 50000)
    schedule.iteration = 300
    ck["config"].update(adaptive_distill=ADAPTIVE_V2, preset=distill.SYNC_PRESET, teacher_speed=1.,
                        risk_windows=risk_windows.VERSION, risk_field=risk_field.LEGACY_VERSION,
                        risk_field_mode="future", field_rank="swept_v1", mix_i=mix_i.VERSION,
                        contact_cone="elliptic", vision_geometry={"renderer": "warp_toy_mesh"},
                        vision_dr="v25", dr_profile="deploy", progressive_dr=True,
                        teacher_sha256=distill.digest(teacher), robot_sha256=distill.digest(root / "assets/t1.xml"),
                        mixed_schedule=dict(start=0, end=50000, warmup=0, anneal=0, adaptive=mix_i.VERSION),
                        seed=31517, layout_iters=25, steps=128, num_envs=1024,
                        ppo={"weight": 1.}, ppo_reward="impact_v3", lr=opts.lr, terrain_weight=.02, foothold_weight=.01,
                        **protocol_config(variant, {"action_profile": "full" if is_e else "conditioned"}, False))
    ck.update(iteration=300, steps_collected=300 * 128 * 1024, mix_g=schedule.state_dict(),
              optimizer=optimizer.state_dict(), auxiliary=heads.state_dict(), precision_distill=True)
    torch.save(ck, src)
    return src


@pytest.mark.parametrize("variant", ("E", "F"))
def test_fork_preserves_training_state(monkeypatch, tmp_path, variant):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    src = _source(tmp_path, variant)
    old = distill.digest(src)
    out = tmp_path / "new run"
    cmd = fork.fork(src, out)
    assert distill.digest(src) == old
    assert set(p.name for p in out.iterdir()) == {"latest.pt", "frozen_teacher.pt", "provenance.json"}
    assert (out / "frozen_teacher.pt").read_bytes() == b"teacher"
    record = json.loads((out / "provenance.json").read_text())
    assert record["source_sha256"] == old and record["fork_sha256"] == distill.digest(out / "latest.pt")
    assert shlex.split(record["resume"]) == cmd
    args = distill.options(["--toy-root", str(tmp_path), *cmd[3:]])
    assert args.resume == out / "latest.pt" and args.num_envs == 1024 and args.fast_distill
    assert args.until == 50000 and args.stop_after is None
    after = torch.load(args.resume, weights_only=True)
    assert after["config"].pop("risk_map_mode") == "anchored" and after["optimizer"]["state"]
    before = torch.load(src, weights_only=True)
    assert after["config"]["risk_field"] == risk_field.VERSION
    assert before["config"].pop("risk_field") == risk_field.LEGACY_VERSION
    after["config"].pop("risk_field")
    for key in ("student", "auxiliary"):
        torch.testing.assert_close(after.pop(key), before.pop(key), rtol=0., atol=0.)
    torch.testing.assert_close(after["optimizer"].pop("state"), before["optimizer"].pop("state"),
                               rtol=0., atol=0.)
    assert after == before
    with pytest.raises(ValueError, match="new directory"):
        fork.fork(src, out)
    with pytest.raises(ValueError, match="legacy"):
        fork.fork(args.resume, tmp_path / "second")
    src.with_name("frozen_teacher.pt").write_bytes(b"mismatch")
    with pytest.raises(ValueError, match="teacher"):
        fork.fork(src, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    after = torch.load(src, weights_only=True)
    after["iteration"] = after["mix_g"]["iteration"] = 301
    torch.save(after, src)
    with pytest.raises(ValueError, match="layout boundary"):
        fork.fork(src, tmp_path / "partial")


def test_paired_forks_use_the_same_source_budget_and_dr(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    src = _source(tmp_path, "E")
    original = distill.digest(src)
    for mode in ("legacy", "anchored"):
        out = tmp_path / mode
        monkeypatch.setattr(sys, "argv", ["fork_risk_map.py", str(src), "--out", str(out),
                                         "--source-sha256", original, "--map-mode", mode, "--extra-iters", "600"])
        fork.main()
        cmd = shlex.split(capsys.readouterr().out)
        record = json.loads((out / "provenance.json").read_text())
        assert shlex.split(record["resume"]) == cmd
        assert record["source_sha256"] == original and record["risk_map_mode"] == mode
        args = distill.options(["--toy-root", str(tmp_path), *cmd[3:]])
        assert args.stop_after == record["stop_after"] == 900
        assert args.until == record["until"] == 50000
        assert args.teacher == [out / "frozen_teacher.pt"]
        assert args.teacher_sha256 == distill.digest(args.teacher[0])
        model, saved = distill.read_student(args.resume)
        assert model.risk_field.map_mode == mode
        if mode == "legacy":
            assert saved["sha256"] == original
        _, _, _, scheduler = distill._adaptive_schedule(args, saved, model)
        assert args.progressive_dr and args.vision_dr == "v25"
        assert scheduler.state_dict() == torch.load(src, weights_only=True)["mix_g"]


def test_reject_mismatched_source_and_unattainable_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    src = _source(tmp_path, "F")
    original = distill.digest(src)
    out = tmp_path / "bad"
    for extra, error in [(0, "positive"), (-25, "positive"), (601, "layout boundary"), (50000, "budget")]:
        with pytest.raises(ValueError, match=error):
            fork.fork(src, out, extra_iters=extra)
        assert not out.exists()
    changed = torch.load(src, weights_only=True)
    changed["iteration"] = changed["mix_g"]["iteration"] = 325
    torch.save(changed, src)
    with pytest.raises(ValueError, match="Source SHA256"):
        fork.fork(src, out, source_sha256=original)
    assert not out.exists()


@pytest.mark.parametrize("mode", ("legacy", "anchored"))
def test_single_lock_changes_only_action_contract(monkeypatch, tmp_path, capsys, mode):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    src = _source(tmp_path, "F")
    if mode == "anchored":
        fork.fork(src, tmp_path / "anchored")
        src = tmp_path / "anchored/latest.pt"
    original = distill.digest(src)
    before = torch.load(src, weights_only=True)
    out = tmp_path / "single lock"
    monkeypatch.setattr(sys, "argv", ["fork_risk_map.py", str(src), "--out", str(out), "--single-lock",
                                     "--source-sha256", original, "--extra-iters", "600"])
    fork.main()
    cmd = shlex.split(capsys.readouterr().out)
    record = json.loads((out / "provenance.json").read_text())
    assert record["source_mode"] == record["risk_map_mode"] == mode
    assert record["source_action_profile"] == "conditioned" and record["action_profile"] == "single_lock"
    assert record["source_sha256"] == distill.digest(src) == original
    assert record["fork_sha256"] == distill.digest(out / "latest.pt") != original
    args = distill.options(["--toy-root", str(tmp_path), *cmd[3:]])
    assert args.resume == out / "latest.pt" and args.stop_after == 900
    after = torch.load(args.resume, weights_only=True)
    assert after["config"] == dict(before["config"], action_profile="single_lock")
    assert after["optimizer"]["param_groups"] == before["optimizer"]["param_groups"]
    torch.testing.assert_close(after["optimizer"]["state"], before["optimizer"]["state"], rtol=0., atol=0.)
    torch.testing.assert_close(after["auxiliary"], before["auxiliary"], rtol=0., atol=0.)
    for key in ("iteration", "mix_g", "steps_collected"):
        assert after[key] == before[key]
    assert after["student"].pop(MARKER).item() == 1
    torch.testing.assert_close(after["student"], before["student"], rtol=0., atol=0.)
    model, saved = distill.read_student(args.resume)
    assert model.action_profile == "single_lock" and model.risk_field.map_mode == mode
    assert model.risk_field.sweep is not None and model.candidates.use_risk and model.candidates.conditioned
    assert model.foot_memory.read_mode == "all" and not model.foot_memory.action_enabled
    assert model.future_risk.windows is not None and not model.future_risk.enabled
    _, variant, _, schedule = distill._adaptive_schedule(args, saved, model)
    assert schedule.state_dict() == before["mix_g"]
    assert protocol_config(variant, saved["config"], True)["action_profile"] == "single_lock"
    with pytest.raises(ValueError, match="conditioned Mix I"):
        fork.fork(args.resume, tmp_path / "again", single_lock=True)


def test_single_lock_refuses_plan_head(monkeypatch, tmp_path):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    src = _source(tmp_path, "E")
    out = tmp_path / "bad"
    with pytest.raises(ValueError, match="conditioned Mix I"):
        fork.fork(src, out, single_lock=True)
    assert not out.exists()


def test_single_lock_refuses_simultaneous_map_change(monkeypatch, tmp_path):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    src = _source(tmp_path, "F")
    out = tmp_path / "bad"
    for mode in ("anchored", "anchored-no-rank"):
        with pytest.raises(ValueError, match="keep the source map"):
            fork.fork(src, out, map_mode=mode, single_lock=True)
    ck = torch.load(src, weights_only=True)
    ck["config"]["ppo_reward"] = "impact_v2"
    torch.save(ck, src)
    with pytest.raises(ValueError, match="impact_v3"):
        fork.fork(src, out, single_lock=True)
    assert not out.exists()


def test_single_lock_entry_runs_verified_fork_only(monkeypatch, tmp_path):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    source = _source(tmp_path, "F")
    out = tmp_path / "new trial"
    cmd = ["fork_risk_map.py", str(source), "--out", str(out), "--run", "--single-lock"]
    monkeypatch.setattr(sys, "argv", cmd)
    calls = []
    monkeypatch.setattr(fork.os, "execvpe", lambda exe, argv, env: calls.append((exe, argv, env["PY"])))
    with pytest.raises(SystemExit):
        fork.main()
    assert not calls and not out.exists()
    cmd.extend(("--extra-iters", "100"))
    fork.main()
    (exe, argv, py), = calls
    assert exe == "bash" and py == sys.executable
    assert argv[:5] == ["bash", str(tmp_path / "distill.sh"), "resume", "--resume", str(out / "latest.pt")]
    assert argv[argv.index("--stop-after") + 1] == "400"
