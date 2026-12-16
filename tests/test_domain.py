from pathlib import Path
import json
import shutil
import subprocess
import sys

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.contacts import DEFAULT_LIMIT_N
from qyro_t1.registry import env_cfg, make_spec
from t1.course import layout
from t1.domain import PROFILES, check_checkpoint, manifest


def fixture(profile, *, play=False):
    cfg = env_cfg(play=play, limit_n=DEFAULT_LIMIT_N, toys=16, seed=321, dr_profile=profile)
    cfg.actions["legs"].mixed_start = False
    cfg.scene.num_envs = 2
    return ManagerBasedRlEnv(cfg, device="cpu")


def ratios(env, native):
    return env.sim.model.geom_friction[..., 0] / torch.tensor(native.geom_friction[:, 0])


def test_course_determinism_and_inertial_consistency():
    nominal = layout(321, 16)
    alt = layout(321, 16, "pilot")
    assert alt == layout(321, 16, "pilot")
    assert alt != layout(322, 16, "pilot")
    for a, b in zip(nominal, alt):
        assert (a.x, a.y, a.kind, a.color) == (b.x, b.y, b.kind, b.color)
        s = b.h / a.h
        assert PROFILES["pilot"].toy_scale[0] <= s <= 1.0
        assert np.allclose([b.a / a.a, b.b / a.b], s)
    original = make_spec(321, 16).compile()
    changed = make_spec(321, 16, "pilot").compile()
    mass_ratio = changed.body_mass[1:] / original.body_mass[1:]
    assert (mass_ratio != 1).any()
    assert np.all((0.97 <= mass_ratio) & (mass_ratio <= 1.03))
    assert np.allclose(changed.body_inertia[1:], original.body_inertia[1:] * mass_ratio[:, None])
    assert np.array_equal(changed.body_ipos, original.body_ipos)
    check_checkpoint({}, "off")


def test_reset_world_isolation_reproducibility_and_contact():
    source = make_spec(321, 16, "pilot").compile()
    env = fixture("pilot")
    try:
        env.reset()
        first = ratios(env, source).clone()
        assert first.shape == (2, source.ngeom)
        assert torch.allclose(first, first[:, :1].expand_as(first))
        assert (0.90 <= first).all() and (first <= 1.10).all()
        assert not torch.equal(first[0], first[1])
        env.reset(env_ids=torch.tensor([0]))
        changed = ratios(env, source).clone()
        assert not torch.equal(first[0], changed[0])
        assert torch.equal(first[1], changed[1])
        leg = env.action_manager.get_term("legs")
        assert leg.task.toys == layout(321, 16, "pilot")
        assert env.sim.mj_model.body_mass.tolist() == source.body_mass.tolist()
        toy = leg.task.toys[0]
        foot = leg.task.feet(leg.state())[0, 0]
        leg.qpos[0, :2] += torch.tensor([toy.x, toy.y]) - foot[:2]
        leg.qpos[0, 2] += toy.h - foot[2] - 0.008
        env.sim.forward()
        _, _, stopped, _, _ = env.step(torch.zeros(2, 12))
        assert stopped.tolist() == [True, False]
        assert leg.info["first_toy_force_n"][0] > 0.5
        assert 1 <= int(leg.info["first_toy_substep"][0]) <= 5
        assert env.termination_manager.get_term("toy_contact").tolist() == [True, False]
        assert manifest(env, "pilot", 321, 16)["toy_limit_n"] == 0.5
    finally:
        env.close()
    repeated = fixture("pilot")
    try:
        repeated.reset()
        assert torch.equal(ratios(repeated, source), first)
    finally:
        repeated.close()


def test_real_strict_eval_entrypoint_paired_holdout(tmp_path):
    report = tmp_path / "out.jsonl"
    result = subprocess.run(
        [sys.executable, "-B", "-m", "tools.strict", "eval", "--reference", "--device", "cpu", "--toys", "16",
         "--seeds", "321", "--steps", "1", "--dr-profile", "holdout", "--output", str(report)],
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = [json.loads(line) for line in report.read_text().splitlines()]
    assert len(rows) == 2
    assert {r["phase"] for r in rows} == {0.0, 0.5}
    d = rows[0]["domain"]
    assert d == rows[1]["domain"] and d["profile"] == "holdout"
    floor = d["tangential_friction_readback_first_lanes"]["floor"]
    assert len(floor) == 2 and floor[0] == floor[1]
    assert 0.80 <= floor[0] <= 0.89
