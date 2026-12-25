"""CLI and sampler contracts without allocating a Lab scene or loading a robot."""
import json
import sys
from types import SimpleNamespace

import pytest

from . import distill
from .distill_recover import recover_commands
from .mix_adaptive_v2 import MixAdaptiveV2, VERSION as V2
from .mix_g import MixG, VERSION as V1
from .vision_dr import V25_RAMP_STEPS


def _args(*extra):
    return distill.options(["--toy-root", ".", "--device", "cpu", "--teacher", "t.pt", "--layout-iters", "2",
                            "--fast-distill", *extra])


def _resume(tmp_path, *extra):
    path = tmp_path / "latest.pt"
    path.touch()
    return _args("--resume", str(path), "--preset", distill.SYNC_PRESET, *extra)


def _advance(sampler, count=1):
    def samples(n):
        return dict(episodes=n, goals=n, gentle_goals=n, faults=0, events_per_episode=.3, mean_peak_n=12.)

    for _ in range(count):
        i = sampler.iteration + 1
        active = sampler.current(i)
        student = samples(300 if active.beta < 1 else 0)
        student.update(landing_observed_count=128, landing_observed_error_cm=2.5,
                       landing_expected_count=128, landing_unsafe_count=0)
        student["domain"] = dict(dr_vision_ramp=1., dr_vision_heavy_share=1., dr_physics_full_share=1.,
                                 dr_vision_strength_mean=1., dr_weak_episodes=0, dr_full_episodes=student["episodes"])
        sampler.advance(i, student, samples(100 if active.beta else 0))


def _checkpoint(args, spec, sampler):
    cfg = dict(mixed_schedule=spec, mixed_variant="D", adaptive_distill="adaptive_v2",
               start_mode=args.start_mode, vision_ramp_offset=args.vision_ramp_offset,
               dr_floor_stage=sampler.dr_floor_stage, seed=args.seed, layout_iters=args.layout_iters)
    if args.init_student or args.ppo_from:
        cfg["initial_student"] = {"iteration": 123}
    if args.ppo_from:
        cfg["ppo"] = {"std": .03}
    return dict(config=cfg, iteration=sampler.iteration, mix_g=sampler.state_dict(),
                precision_distill=not args.ppo_from)


def test_old_schedule_is_restored_in_place_without_changing_starts(tmp_path):
    args = _resume(tmp_path)
    sampler = MixG(args.seed, 2, 200)
    _advance(sampler, 7)
    spec = dict(start=0, end=200, warmup=6, anneal=0, adaptive=V1)
    ck = dict(iteration=7, config=dict(adaptive_distill="adaptive_v1", mixed_schedule=spec),
              mix_g=sampler.state_dict(), precision_distill=True)
    _, _, resumed_spec, resumed = distill._adaptive_schedule(args, ck, None)
    assert not args.spatial_v2 and args.start_mode == "standard"
    assert resumed_spec == spec and resumed.state_dict() == sampler.state_dict()
    with pytest.raises(ValueError, match="start-mode"):
        distill._adaptive_schedule(_resume(tmp_path, "--start-mode", "mixed"), ck, None)
    with pytest.raises(ValueError, match="graduated"):
        distill._adaptive_schedule(_args("--adaptive-mix", "--ppo-from", "old.pt"), ck, None)


def test_fresh_v2_and_cold_resume_exclude_repeated_draws(tmp_path):
    args = _args("--fresh-mix", "--until", "200")
    _, _, spec, sampler = distill._adaptive_schedule(args, {}, None)
    assert args.spatial_v2 and args.start_mode == "mixed" and args.vision_ramp_offset == 0
    assert spec["adaptive"] == V2 and sampler.dr_floor_stage == 1
    assert distill.TB_STATES["start_mode"] == ("mixed", "standard", "approach")
    _advance(sampler, 7)
    ck = _checkpoint(args, spec, sampler)
    restored = _resume(tmp_path)
    resumed = distill._adaptive_schedule(restored, ck, None)[-1]
    assert restored.start_mode == "mixed" and restored.until == 200
    assert resumed.current(8) == sampler.current(8) and resumed.state_dict()["interrupted"]
    _advance(resumed)
    assert resumed.levels[resumed.last.toys].streak == 0
    assert not ck["mix_g"]["interrupted"]


def test_upgrade_preserves_strong_randomization_and_restarts_distillation(tmp_path):
    args = _args("--adaptive-mix", "--init-student", "old.pt", "--start-mode", "approach")
    old = dict(config=dict(adaptive_distill="adaptive_v1", mixed_variant="D", ppo={"epochs": 3}))
    _, _, spec, sampler = distill._adaptive_schedule(args, old, None)
    assert sampler.stage == 0 and spec["warmup"] == 6 and not sampler.autonomous_only
    a = sampler.current(1)
    assert (a.full, a.heavy, a.beta) == (.75, .70, 1.)
    assert args.vision_ramp_offset == V25_RAMP_STEPS
    _advance(sampler, 8)
    ck = _checkpoint(args, spec, sampler)
    resume = _resume(tmp_path)
    saved = distill._adaptive_schedule(resume, ck, None)[-1]
    assert resume.vision_ramp_offset == V25_RAMP_STEPS and resume.start_mode == "approach"
    assert saved.state_dict() == sampler.state_dict()
    for bad in (dict(vision_ramp_offset=0), dict(dr_floor_stage=1)):
        with pytest.raises(ValueError, match="DR schedule"):
            distill._adaptive_schedule(_resume(tmp_path), dict(ck, config=dict(ck["config"], **bad)), None)


def test_new_ppo_uses_full_autonomous_evidence_and_can_resume(tmp_path):
    args = _args("--fresh-mix")
    _, _, spec, sampler = distill._adaptive_schedule(args, {}, None)
    while sampler.stage < 4 and sampler.iteration < 500:
        _advance(sampler)
    assert sampler.stage == 4
    ppo = _args("--adaptive-mix", "--ppo-from", "old.pt")
    with pytest.raises(ValueError, match="graduated"):
        distill._adaptive_schedule(ppo, _checkpoint(args, spec, sampler), None)
    while not sampler.ppo_ready and sampler.iteration < 500:
        _advance(sampler)
    assert sampler.ppo_ready
    mismatch = _checkpoint(args, spec, sampler)
    mismatch["config"]["seed"] += 1
    with pytest.raises(ValueError, match="own adaptive schedule"):
        distill._adaptive_schedule(ppo, mismatch, None)
    _, _, spec, fine = distill._adaptive_schedule(ppo, _checkpoint(args, spec, sampler), None)
    assert distill._objectives(ppo, {})[0]["ppo_reward"] == "impact_v2"
    assert isinstance(fine, MixAdaptiveV2) and fine.autonomous_only and fine.dr_floor_stage == 4
    assert spec["warmup"] == 0 and ppo.vision_ramp_offset == V25_RAMP_STEPS
    _advance(fine, 4)
    ck = _checkpoint(ppo, spec, fine)
    resumed = distill._adaptive_schedule(_resume(tmp_path), ck, None)[-1]
    assert resumed.current(5).beta == 0. and resumed.state_dict() == fine.state_dict()


def test_pair_recovery_validates_sampler_before_launch(monkeypatch, tmp_path):
    import torch

    # The recovery path only imports the format string from the actor module.
    monkeypatch.setitem(sys.modules, __package__ + ".distill_policy", SimpleNamespace(FORMAT="test"))
    out = tmp_path / "pair"
    folder = out / "A"
    folder.mkdir(parents=True)
    (tmp_path / "assets").mkdir()
    robot = tmp_path / "assets/t1.xml"
    teacher = folder / "frozen_teacher.pt"
    robot.write_text("robot fixture")
    teacher.write_text("teacher fixture")
    args = _args("--fresh-mix", "--variant", "A", "--until", "200")
    _, _, spec, sampler = distill._adaptive_schedule(args, {}, None)
    _advance(sampler, 7)
    ck = _checkpoint(args, spec, sampler)
    ck.update(format="test", student={"w": 1}, auxiliary={"w": 1}, optimizer={"w": 1})
    ck["config"].update(mixed_variant="A", num_envs=2048, steps=128, layout_iters=2, seed=args.seed,
                        preset=distill.SYNC_PRESET, task=distill.TASK, curriculum="mixed_v1",
                        teacher_only_iters=6, anneal_iters=0, teacher_iteration=10, teacher_toys=80,
                        teacher_sha256=distill.digest(teacher), robot_sha256=distill.digest(robot),
                        vision_geometry={"renderer": "warp_toy_mesh"})
    manifest = dict(teacher_sha256=distill.digest(teacher), chosen=dict(num_envs=2048, batch_envs=64),
                    resume={"A": "--until 200 --num-envs 2048 --steps 128 --seed 31517"})
    (out / "sizing.json").write_text(json.dumps(manifest))
    torch.save(ck, folder / "latest.pt")
    command = recover_commands(tmp_path, out, ["A"])["A"]
    assert "--resume" in command and "--anneal-iters" not in command
    ck["mix_g"]["stage"] = 4
    torch.save(ck, folder / "latest.pt")
    with pytest.raises(ValueError, match="sampler checkpoint"):
        recover_commands(tmp_path, out, ["A"])
