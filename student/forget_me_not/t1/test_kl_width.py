"""Retain rollout batch shape in the fallback without broadening its scoring mask."""
import pytest
import torch

from .distill_frames import DepthFrames
from .k_motion_replay import prepare_audit
from .landing_bank import TRAJECTORY_VERSION
from .spatial_actor import install
from .test_k_actor import _collect, student


@pytest.mark.parametrize("packed", [True, False])
@torch.no_grad()
def test_original_width_with_selected_ppo_rows_and_asynchronous_camera(monkeypatch, packed):
    torch.manual_seed(821)
    model = student()
    field = model.risk_field
    field.sole = True
    field.enable_parallel_footholds(TRAJECTORY_VERSION)
    install(model, 3.2, inputs="full", motion_k=True)
    model.spatial_actor.motion.risk_grad_mode = "isolated"
    model.spatial_actor.landing_reader.enable_bias("normal", 3.2)
    start = model.initial(3)
    batch, issued, _ = _collect(model, start)
    trajectory = field._last_trajectory
    if packed:
        frames = DepthFrames()
        for image, fresh in zip(batch.pop("depth"), batch["fresh"], strict=True):
            ids = fresh.nonzero(as_tuple=True)[0]
            frames.append(image, ids, ids.tolist())
        batch["depth_frames"] = frames.pack()
    # All rows eligible, but only the two outer lanes are sampled. Lane 1
    # still needs to reset and take its new ToF delivery at the original tick.
    active = torch.ones_like(batch["fresh"])
    active[:3] = False
    issued[:3] = torch.nan
    issued[:, 1] = torch.nan
    batch.update(issued_mean=issued, ppo_mask=active)
    sample = model.sample_inplace
    calls = []

    def width_sensitive(obs, state, ids):
        mean, state, choice = sample(obs, state, ids)
        calls.append((len(state), ids.tolist()))
        # Magnify a deterministic batch-size effect independently of BLAS.
        if len(state) != 3:
            mean[:, 0] += .02
        return mean, state, choice

    monkeypatch.setattr(model, "sample_inplace", width_sensitive)
    assert prepare_audit(model, start, batch, .02, lanes=2)() > .4
    calls.clear()
    probe = prepare_audit(model, start, batch, .02, lanes=2, full_width=True)
    assert probe() < 1.e-9 and probe() < 1.e-9
    assert calls == [(3, f.nonzero(as_tuple=True)[0].tolist()) for f in batch["fresh"]] * 2
    assert field._last_trajectory is trajectory and not start.any()
    issued[3:, 2, 0] += .02
    # One std deviation on one joint of half of the scored samples.
    assert prepare_audit(model, start, batch, .02, lanes=2, full_width=True)() == pytest.approx(.25, abs=1.e-5)


def test_full_width_probe_restores_diagnostics_after_failure():
    class Broken(torch.nn.Module):
        def sample_inplace(self, obs, state, ids):
            state.fill_(5.)
            self.risk_field._last_trajectory = 7
            self.risk_field._last_cost = 1.
            raise RuntimeError("probe failed")

    model = Broken()
    model.actor = torch.nn.Identity()
    model.risk_field = torch.nn.Identity().eval()
    model.risk_field._last_trajectory = 4
    start = torch.zeros(2, 1)
    active = torch.ones(1, 2, dtype=torch.bool)
    data = dict(proprio=active, command=active, fresh=active, done=~active, depth_age_s=active,
                depth=active, issued_mean=active[..., None], ppo_mask=active)
    with pytest.raises(RuntimeError, match="probe failed"):
        prepare_audit(model, start, data, .02, lanes=1, full_width=True)()
    assert model.training and not model.risk_field.training
    assert model.risk_field._last_trajectory == 4 and not hasattr(model.risk_field, "_last_cost")
    assert not start.any()
