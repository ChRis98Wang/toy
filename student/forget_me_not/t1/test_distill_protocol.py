"""Student sensor timing, action routing and privileged-label separation."""
import numpy as np
import pytest
import torch

from .distill_frames import accept_exposures
from .distill_navigation import NavigationPackets
from .distill_policy import ADAPTIVE_V2, JointStudent
from .distill_protocol import prepare_actions, protocol_config
from .distill_teacher import plan_agreement
from .test_mix_g_deploy import _payload


@pytest.mark.parametrize("variant,read,candidate,risk", [
    ("A", "off", False, False), ("B", "all", True, False),
    ("C", "latest", True, False), ("D", "all", True, False),
    ("E", "all", True, True), ("F", "all", True, True),
])
def test_fresh_action_contract_roundtrip(variant, read, candidate, risk):
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True,
                         plan_frequency=3.2 if variant in ("B", "E") else None, locked_plan=variant == "E")
    ck = _payload(model, variant)
    cfg = ck["config"]
    cfg.update(adaptive_distill=ADAPTIVE_V2, **protocol_config(variant, {}, False))
    prepare_actions(model, cfg, 3.2)
    ck["student"] = model.state_dict()
    restored = JointStudent.from_payload(ck)
    assert restored.foot_memory.read_mode == read
    assert restored.foot_memory.stationary_bootstrap
    assert restored.candidates.ablate is not candidate
    assert restored.candidates.use_risk is risk and restored.future_risk.enabled is risk
    assert restored.candidates.state_size == 12
    assert protocol_config(variant, cfg, True)["action_profile"] == cfg["action_profile"]
    cfg["candidate_use_risk"] = not risk
    with pytest.raises(ValueError, match="profile"):
        JointStudent.from_payload(ck)


def test_upgrade_keeps_old_corrections_and_resume_keeps_legacy_state():
    legacy = dict(foot_memory="prior_version")
    assert not protocol_config("D", legacy, True)
    assert protocol_config("D", legacy, False)["action_profile"] == "full"


def test_disagreement_only_masks_invalid_or_incompatible_legs():
    held = torch.zeros(2, 4, 7)
    held[..., 2] = 1.
    noisy = held.clone()
    noisy[0, :, 0] = torch.tensor([.012, .0125, .013, .01])
    noisy[0, 3, 1] = .01
    noisy[1, 0, 2] = -1.
    held[1, 1, 2] = 0.
    noisy[1, 2, 0] = torch.nan
    assert plan_agreement(noisy, held).tolist() == [
        [True, True, False, False], [False, False, False, True]]


def test_delayed_navigation_is_monotonic_and_ppo_preview_is_consumed_once():
    strength = torch.ones(128)
    a = NavigationPackets(31517, strength)
    b = NavigationPackets(31517, strength)
    before = torch.random.get_rng_state()
    packet = torch.tensor([.2, .3, 0., 1., 18.]).repeat(128, 1)
    for tick in range(30):
        packet[:, 0] += .01
        packet[:, -1] -= .02
        old = a.stamp.clone()
        lookahead = a(packet, preview=True)
        assert torch.equal(lookahead, a(packet, preview=True))
        assert torch.equal(lookahead, a(packet))
        assert torch.equal(lookahead, b(packet))
        assert torch.equal(lookahead[:, -1], packet[:, -1])
        assert ((old <= a.stamp) & (a.stamp <= tick)).all()
        assert (a.tick == tick + 1).all()
    assert torch.equal(before, torch.random.get_rng_state())
    partial = torch.arange(128) % 2 == 0
    a.reset(partial, strength)
    packet[:, 0] = -.4
    output = a(packet)
    assert (a.stamp[partial] == 0).all() and (a.stamp[~partial] > 0).all()
    assert (output[partial, 0] < 0.).all()
    assert (a.history[partial, :, 0] < 0.).all()


def test_initial_depth_age_and_reordered_exposures_do_not_reuse_the_old_episode():
    ticks = np.array([0, 5, 5, 5])
    stamp = np.array([110, 0, 1, 2])
    due = np.arange(4)
    delay = np.array([6, 5, 2, 1])
    frozen = np.array([False, False, False, True])
    dropped = accept_exposures(stamp, ticks, due, delay, frozen, ticks == 0, history_ticks=6)
    assert dropped.tolist() == [1, 3]
    assert stamp.tolist() == [-6, 0, 3, 2]
    assert (ticks - stamp).tolist() == [6, 5, 2, 3]
    accept_exposures(stamp, ticks, due, delay, frozen, ticks == 0)
    assert stamp[0] == 0  # legacy timing
