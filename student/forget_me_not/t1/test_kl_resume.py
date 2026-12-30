"""CPU integration checks for restoring one student after an interrupted trajectory run."""
import json
import shutil
from types import SimpleNamespace

import pytest
import torch

from . import distill, distill_teacher, rl_parallel
from .k_motion_course import MotionCourse
from .landing_bank import TRAJECTORY_VERSION
from .sole_field import pack_sole_labels
from .test_k_stable_config import _record_issued_means
from .test_mix_i import JointRollout, _joint_fixture
from .trajectory_risk import pack_trials


def test_trajectory_resume_contract():
    args = SimpleNamespace(num_envs=768, steps=128, resize_mixed_from=None, gpus=())
    saved = dict(num_envs=768, steps=128, layout_iters=25, v4_bias="off",
                 parallel_footholds=TRAJECTORY_VERSION)
    ck = dict(config=saved, optimizer={}, auxiliary={}, iteration=25, steps_collected=25*768*128)
    distill._trajectory_resume(args, ck, None)
    assert args.v4_bias == "off"
    with pytest.raises(ValueError, match="GPU count"):
        distill._trajectory_resume(args, dict(ck, config=dict(saved, distill_world_size=2)), None)
    with pytest.raises(ValueError, match="layout boundary"):
        distill._trajectory_resume(args, dict(ck, iteration=24, steps_collected=24*768*128), None)
    with pytest.raises(ValueError, match="global step count"):
        distill._trajectory_resume(args, dict(ck, steps_collected=123), None)
    with pytest.raises(ValueError, match="optimizer"):
        distill._trajectory_resume(args, {k: v for k, v in ck.items() if k != "optimizer"}, None)
    with pytest.raises(ValueError, match="per-GPU"):
        distill._trajectory_resume(SimpleNamespace(**dict(vars(args), num_envs=512, resize_mixed_from=768)), ck, None)
    args.gpus = ("0",)
    with pytest.raises(ValueError, match="trajectory"):
        distill._trajectory_resume(args, dict(ck, config={}), None)


@pytest.mark.parametrize("size", [1, 2, 4])
def test_same_size_trajectory_resume(tmp_path, monkeypatch, size):
    # V5, V4 and V3 respectively. Simulate identical CPU shards and real Adam state.
    teacher = _joint_fixture(monkeypatch, tmp_path)
    if size != 4:
        vars(distill_teacher.load_teacher(teacher)).update(
            teacher_v2=True, trained_toy_shapes="mixed-v2", init_iteration=24361, iteration=5000, toys=96)
    team = None
    if size > 1:
        team = rl_parallel.Team.__new__(rl_parallel.Team)
        team.rank, team.size, team.device = 0, size, torch.device("cpu")
        team.start()
        monkeypatch.setattr(team, "barrier", lambda: None)
        monkeypatch.setattr(team, "gather", lambda row: [row]*size)
        monkeypatch.setattr(rl_parallel.dist, "broadcast", lambda *a, **kw: None)
        monkeypatch.setattr(team, "_reduce", lambda x, op=None: x if op == rl_parallel.dist.ReduceOp.MAX else x*size)

    _record_issued_means(monkeypatch)
    collect = JointRollout.collect

    def sample(self, *args):
        initial, b, scores = collect(self, *args)
        b["action"] = torch.where(b["ppo_lane"][..., None], b["action"], b["issued_mean"])
        b["done"][-1] = True
        sole = torch.zeros_like(b["leg_toy_peak_n"])
        sole[-1, :, 2] = 5.
        b.update(sole_toy_peak_n=sole, sole_surface_peak_n=sole.clone(), sole_xy=torch.zeros(*sole.shape, 2))
        pose = torch.zeros_like(sole)
        pose[..., 2] = 1.
        b.update(pack_sole_labels(b, pose, fine=True))
        b.pop("field_target_frames")
        b.pop("field_valid_frames")
        idx = torch.zeros(12, 3, dtype=torch.long)
        idx[2] = 92
        b.update(fork_sole_index=idx, fork_sole_target=idx > 0, fork_sole_rank=idx > 0,
                 fork_sole_weight=(idx > 0).float() * b["valid"].sum() / 3)
        complete = torch.ones(3, 12, dtype=torch.bool)
        events = torch.zeros(3, 12, 3, dtype=torch.bool)
        events[:, 2] = True
        b.update(pack_trials(b["valid"].sum(), 3, 2, torch.arange(3), torch.zeros(3, dtype=torch.long),
                             complete, complete, events, torch.ones(3, 10, 4), torch.zeros(3, 12, 12)))
        if size == 1:
            from .foot_rank import rank_scales
            b["v5_allowed"] = torch.ones(10, 3, 10, dtype=torch.bool)
            b["traj_rank_scale"] = rank_scales(b, b["valid"].sum())
        stats = dict(episodes=300, goals=250, outside=30, falls=20, faults=0)
        scores["domain"] = {"mix_i_greedy_" + k: v for k, v in stats.items()}
        return initial, b, scores

    monkeypatch.setattr(JointRollout, "collect", sample)
    source, out = tmp_path / "original", tmp_path / "recovered"
    source.mkdir()
    out.mkdir()

    def run(*flags):
        opts = distill.options(["--toy-root", str(tmp_path), "--no-tensorboard", "--num-envs", "3",
                                "--batch-envs", "2", "--gpus", ",".join(map(str, range(size))), *flags])
        opts.device, opts.lab_graph, opts.fused_tof, opts.teacher_graph = "cpu", False, False, False
        opts.profile_every = 0
        distill.train(opts, tmp_path, team)

    mode = ["--v4-bias", "normal"] if size != 4 else []
    if size == 1:
        mode.append("--v5-foot-rank")
    run("--teacher", str(teacher), "--fresh-k", "full", "--motion-k", "--trajectory-risk",
        "--profile", "compact", "--until", "1526", "--stop-after", "1", "--out", str(source), *mode)
    ck = torch.load(source/"latest.pt", weights_only=True)
    # Advance only the fixture curriculum to a real layout boundary.
    course = MotionCourse(31517, 25, 1526)
    stable = dict(episodes=20, goals=18, falls=1, outside=1, faults=0)
    for i in range(1, 1526):
        course.advance(i, {"domain": {"mix_i_greedy_" + k: v for k, v in stable.items()}}, {})
    ck.update(iteration=1525, mix_g=course.state_dict(), steps_collected=1525*size*3*128)
    if size != 4:
        key, = [key for key in ck["student"] if key.endswith("v4_beta")]
        ck["student"][key].fill_(1.)
    torch.save(ck, out/"latest.pt")
    resume = ["--resume", str(out/"latest.pt"), "--preset", distill.SYNC_PRESET, "--fast-distill"]
    if team:
        resume.extend(["--teacher", str(teacher)])
        # Simulate a non-primary worker on a copy with no run-local teacher.
        original = distill_teacher.load_teacher
        def explicit(path, **kwargs):
            assert path == teacher
            return original(path, **kwargs)
        monkeypatch.setattr(distill_teacher, "load_teacher", explicit)
        team.rank = 1
        run(*resume)
        assert (out/"rank-01"/"worker.jsonl").is_file()
        team.rank = 0
    else:
        shutil.copyfile(source/"frozen_teacher.pt", out/"frozen_teacher.pt")
        with monkeypatch.context() as patch:
            patch.setattr(distill_teacher.load_teacher(teacher), "sha256", "a"*64)
            with pytest.raises(ValueError, match="teacher SHA256"):
                run(*resume)
    run(*resume)
    restored = torch.load(out/"latest.pt", weights_only=True)
    assert restored["config"] == ck["config"]
    assert restored["iteration"] == restored["mix_g"]["iteration"] == 1526
    assert restored["steps_collected"] == 1526*size*3*128
    assert restored["mix_g"]["pack"] == ck["mix_g"]["pack"]
    assert max(s["step"] for s in restored["optimizer"]["state"].values()) >= 2
    if size != 4:
        row = json.loads((out/"metrics.jsonl").read_text())
        assert row["v4_prior_layouts"] == 0 and row["v4_beta"] == 0. and not row["v4_ready"]
        assert restored["student"][key].item() == 0.


def test_resume_wrapper_preserves_original_and_matches_saved_cli(tmp_path, monkeypatch):
    from tools import resume_k_trajectory as wrapper
    teacher = _joint_fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(wrapper, "ROOT", tmp_path)
    source = tmp_path / "latest.pt"
    source.write_bytes(b"immutable snapshot")
    cfg = dict(parallel_footholds=TRAJECTORY_VERSION, distill_world_size=4,
               steps=128, num_envs=1024, seed=31517, layout_iters=25, teacher_iteration=24361,
               mixed_schedule=dict(end=50000), teacher_sha256=distill.digest(teacher),
               robot_sha256=distill.digest(tmp_path/"assets/t1.xml"),
               vision_geometry=dict(renderer="warp_toy_mesh"))
    ck = dict(config=cfg, sha256=distill.digest(source), iteration=2000, optimizer={}, auxiliary={},
              mix_g={}, steps_collected=2000*4*1024*128)
    monkeypatch.setattr(distill, "read_student", lambda path: (None, ck))
    launches = []
    monkeypatch.setattr(wrapper.os, "execvpe", lambda exe, cmd, env: launches.append(cmd))
    out = tmp_path / "new"
    args = ["--latest", str(source), "--out", str(out), "--teacher", str(teacher), "--gpus", "2,4,5,6"]
    with pytest.raises(SystemExit):
        wrapper.main([*args[:-1], "1,3"])
    wrapper.main([*args, "--plan"])
    assert not out.exists() and not launches
    wrapper.main([*args, "--run"])
    opts = distill.options(["--toy-root", str(tmp_path), *launches[0][3:]])
    assert opts.num_envs == 1024 and opts.seed == 31517 and opts.gpus == ("2", "4", "5", "6")
    assert opts.resume == out/"latest.pt" and opts.teacher == [out/"frozen_teacher.pt"]
    assert opts.resume.read_bytes() == source.read_bytes() == b"immutable snapshot"
    with pytest.raises(SystemExit):
        wrapper.main([*args, "--run"])
