"""Backend-independent geometry checks plus opt-in real Isaac Lab CPU tests."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from planc_ppo.tasks import TASKS, layout
from planc_ppo.tasks.bridge import BODY_NAMES, aggregate, centroidal, rotation


def test_tasks_are_listed_without_simulation_packages():
    out = subprocess.check_output([sys.executable, "-S", "-m", "planc_ppo.tasks"], text=True)
    assert [line.split()[0] for line in out.splitlines()] == list(TASKS)
    assert set(TASKS.values()) == {("teacher", "A"), ("distill", "A"), ("distill", "B"),
                                   ("finetune", "A"), ("finetune", "B")}


def test_gym_specs():
    gym = pytest.importorskip("gymnasium")
    for key, (stage, student) in TASKS.items():
        spec = gym.spec(key)
        assert spec.entry_point == "planc_ppo.tasks:_create"
        assert spec.kwargs["task"] == key
        assert spec.kwargs["env_cfg_entry_point"] == "planc_ppo.tasks:default_cfg"
        assert stage.title() in key
        assert stage == "teacher" or key.endswith(f"-{student}-v0")
    with pytest.raises(ValueError, match="paired"):
        gym.make(next(iter(TASKS)), num_envs=3, phase="paired")
    with pytest.raises(ValueError, match="unique"):
        gym.make(next(iter(TASKS)), toys=3, unique="left")


def test_layout_matches_static_shape_contract():
    assert layout(0, 0) == []
    rows = layout(412, 96)
    assert rows == layout(412, 96) and rows != layout(413, 96)
    changed = layout(412, 96, perturb=True)
    for i, (x, y, a, b, h, k) in enumerate(rows):
        assert .3 < x-a and x+a < 2.9 and abs(y)+b < .55
        assert k == 1 or (k == 2 and a == b)
        assert changed[i][:2] == (x, y) and changed[i][4] != h
        for u, v, c, d, *_ in rows[i+1:]:
            assert abs(x-u) > a+c or abs(y-v) > b+d


def test_pressure_peak_and_body_order():
    origins = torch.tensor([[3., 0., 0.], [-3., 0., 0.]])
    # Robot FL, floor and toy in env 0. Robot base, toy and RR in env 1.
    shape = torch.tensor([[0,0,-2], [0,-1,-1], [0,-1,0], [1,4,-2], [1,-1,1], [1,3,-2]])
    a = torch.tensor([0,1,2,3,4,5,99])
    b = torch.tensor([1,0,0,4,3,4,-3])
    pa = torch.zeros(7, 3)
    pb = torch.zeros_like(pa)
    pb[0, 0], pa[1, 0] = 3.1, 3.3
    force = torch.tensor([[0.,0.,1.], [0.,0.,-3.], [.5,0.,0.], [3.,4.,0.],
                          [0.,0.,-4.], [.3,.4,.1], [float("nan")]*3])
    fz, toy, cop = aggregate(origins, 2, shape, torch.arange(7), torch.tensor([6]), a,b,pa,pb,force)
    assert fz.sum() == fz[0,0] == 4
    torch.testing.assert_close(cop[0,0], torch.tensor([.25,0.,0.]))
    assert torch.isnan(cop[1]).all()
    assert toy[0,0,0] == .5 and toy[1,3,1] > .5
    assert toy[1,BODY_NAMES.index("BASELINK"),1] == 5.
    assert torch.count_nonzero(toy) == 3


def test_centroidal_combines_spin_and_orbital_momentum():
    mass = torch.ones(1,2,1)
    pos = torch.tensor([[[-1.,0.,0.], [1.,0.,0.]]])
    vel = torch.tensor([[[0.,-1.,0.,0.,0.,1.], [0.,1.,0.,0.,0.,1.]]])
    q = torch.tensor([[[0.,.6,0.,.8], [0.,0.,0.,1.]]])
    inertia = torch.eye(3).expand(1,2,-1,-1)
    x = centroidal(mass, inertia, rotation(q), pos, vel, torch.tensor([[3.,4.]]))
    torch.testing.assert_close(x, torch.tensor([[0.,0.,0.,0.,0.,0.,0.,0.,4.,3.,4.]]))


@pytest.fixture
def isaac():
    if not os.getenv("T1_ASSET"):
        pytest.skip("Set T1_ASSET to the local T1 USD for real Isaac Lab CPU tests")
    assert Path(os.environ["T1_ASSET"]).is_file()
    pytest.importorskip("isaaclab")
    return pytest.importorskip("gymnasium")


@pytest.mark.parametrize("task", TASKS)
def test_registered_isaac_step(isaac, task):
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from planc_ppo.runtime import DIMS

    stage, student = TASKS[task]
    if stage == "teacher":
        cfg = parse_env_cfg(task, device="cpu", num_envs=2)
        env = isaac.make(task, cfg=cfg, phase="paired")
    else:
        env = isaac.make(task, device="cpu", num_envs=2, phase="paired", toys=4)
    try:
        obs, _ = env.reset()
        assert {k: v.shape[1] for k, v in obs.items()} == DIMS
        assert (env.stage, env.student) == (stage, student)
        assert env.planc_runtime.noise == (.01 if stage == "finetune" else 0.)
        assert (env.physics_dt, env.step_dt) == (.002, .020)
        assert env.planc_runtime.planner.phase.tolist() == [0., .5]
        assert env.bridge.body_names[:4] == tuple(f"{k}_FOOT_Link" for k in ("FL","FR","RL","RR"))
        env.planc_runtime.profiler.enabled = True
        for _ in range(3):
            obs, reward, term, trunc, info = env.step(torch.zeros(2,12))
            torch.testing.assert_close(reward, info["planc"]["reward"])
            assert env.sample_count == 10 and reward.isfinite().all()
        fz, cop = env.planc_runtime.floor_n, env.planc_runtime.pressure
        assert fz.shape == (2,10,4) and (fz >= 1).any()
        measured = cop[fz > 1]
        assert measured.isfinite().all() and (measured[:,2].abs() < .001).all()
        assert env.planc_runtime.profiler.flush()["physics_ms"] > 0.
        if stage == "teacher":
            # Both wheels start above ground. No policy action controls their speed.
            env.reset()
            robot = env.scene["robot"]
            initial = torch.zeros(2,14)
            wheels = [robot.joint_names.index(k + "_FOOT_Joint") for k in ("RL","RR")]
            initial[:, wheels] = 2.
            robot.write_joint_velocity_to_sim_index(velocity=initial)
            env.step(torch.zeros(2,12))
            assert (env.planc_runtime.floor_n == 0).all()
            assert (robot.data.joint_vel.torch[:, wheels].abs() < .2).all()
    finally:
        env.close()


def test_real_toy_force_survives_autoreset(isaac):
    from planc_ppo.tasks.environment import config
    # Deliberately insert a small block under the FL cylinder.
    cfg = config(str(Path(os.environ["T1_ASSET"]).resolve()), 2, "cpu", 7,
                 [(.182,.166,.03,.03,.025,1)])
    env = isaac.make(next(iter(TASKS)), cfg=cfg, phase="paired")
    try:
        env.reset()
        _, _, term, trunc, extras = env.step(torch.zeros(2,12))
        result = extras["planc"]
        assert term.all() and not trunc.any()
        assert result["collision"].all() and (result["first_force_n"] > .5).all()
        assert (result["first_toy"] == 0).all() and (result["first_body"] == 0).all()
        assert (result["events"] == 1).all()
        assert (env.planc_runtime.totals["events"] == 0).all()
        assert env.planc_runtime.planner.phase.tolist() == [0., .5]
    finally:
        env.close()
