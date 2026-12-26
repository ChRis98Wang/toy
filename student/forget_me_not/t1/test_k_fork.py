"""K migration must preserve state by parameter name and reject mismatched sources."""
import json
import shlex

import pytest
import torch

from tools import fork_risk_map as fork
from tools.spatial_fork import _optimizer
from . import distill
from .distill_policy import JointStudent
from .distill_protocol import packet_history
from .spatial_actor import MARKER, NEW_COLUMNS
from .test_fork_risk_map import _source


def test_k_preserves_adam_and_dr(monkeypatch, tmp_path):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    src = _source(tmp_path, "F")
    out = tmp_path / "new run"
    with pytest.raises(ValueError, match="1800"):
        fork.fork(src, out, spatial_actor=True)
    ck = torch.load(src, weights_only=True)
    ck["iteration"] = ck["mix_g"]["iteration"] = 1800
    ck["steps_collected"] *= 6
    cfg = ck["config"]
    model = JointStudent.from_payload(ck)
    opt, names = _optimizer(model, cfg, dict(ck))
    weight = model.actor.module[0].weight
    aux = next(p for p, name in names.items() if name.startswith("auxiliary."))
    (weight.sum() + aux.sum()).backward()
    opt.step()
    ck.update(student=model.state_dict(), optimizer=opt.state_dict())
    torch.save(ck, src)
    sha = distill.digest(src)
    cmd = fork.fork(src, out, spatial_actor=True, extra_iters=4200, source_sha256=sha)
    assert distill.digest(src) == sha
    provenance = json.loads((out / "provenance.json").read_text())
    assert shlex.split(provenance["resume"]) == cmd and provenance["stop_after"] == 6000
    dest = torch.load(out / "latest.pt", weights_only=True)
    new = dest["config"]
    assert dest["mix_g"] == ck["mix_g"] and packet_history(new)
    for k in ("dr_profile", "vision_dr", "progressive_dr", "vision_geometry", "mixed_schedule", "seed"):
        assert cfg[k] == new[k]
    assert new["mixed_variant"] == "K" and new["field_rank"] == "off"
    assert not any(k.startswith("candidate_") for k in new)
    restored = JointStudent.from_payload(dest)
    updated, keys = _optimizer(restored, new, dict(dest))
    old = {names[p]: state for p, state in opt.state.items()}
    for p, state in updated.state.items():
        name = keys[p]
        if name != "actor.module.0.weight":
            torch.testing.assert_close(state, old[name], rtol=0., atol=0.)
            continue
        assert state["step"] == old[name]["step"]
        for key in ("exp_avg", "exp_avg_sq"):
            expected = old[name][key][:, :-model.actor.odometer_width]
            torch.testing.assert_close(state[key][:, :-NEW_COLUMNS], expected, rtol=0., atol=0.)
            assert not state[key][:, -NEW_COLUMNS:].any()
    assert len(updated.state) == len(old) == 3
    assert restored.spatial_actor.weight not in updated.state
    for key in ("vision_dr", "dr_profile", "progressive_dr"):
        with pytest.raises(ValueError, match="deployment randomization"):
            JointStudent.from_payload(dict(dest, config={**new, key: False}))
    dest["student"].pop(MARKER)
    with pytest.raises(ValueError, match="marker"):
        JointStudent.from_payload(dest)


def test_k_rejects_other_action_contracts(monkeypatch, tmp_path):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    src = _source(tmp_path, "E")
    out = tmp_path / "no"
    with pytest.raises(ValueError, match="conditioned Mix I"):
        fork.fork(src, out, spatial_actor=True)
    with pytest.raises(ValueError, match="fixed"):
        fork.fork(src, out, spatial_actor=True, single_lock=True)
    assert not out.exists()
