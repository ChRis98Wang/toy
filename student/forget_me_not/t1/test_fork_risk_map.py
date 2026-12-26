"""Offline E/I checkpoint fork. No simulator or real policy files."""
import json
import shlex
from types import SimpleNamespace

import pytest
import torch

from tools import fork_risk_map as fork

from . import distill, mix_i, risk_field, risk_windows
from .distill_policy import ADAPTIVE_V2, JointStudent
from .distill_protocol import protocol_config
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
                        vision_dr="v25", dr_profile="deploy",
                        teacher_sha256=distill.digest(teacher), robot_sha256=distill.digest(root / "assets/t1.xml"),
                        mixed_schedule={"end": 50000}, seed=31517, layout_iters=25, steps=128, num_envs=1024,
                        ppo={"weight": 1.}, lr=opts.lr, terrain_weight=.02, foothold_weight=.01,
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
