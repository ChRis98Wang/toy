"""Physical approach starts use the normal reset, feedback and waypoint code."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


def _load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def reset_controller(monkeypatch):
    # Run LegControl.reset and Feedback on actual CPU tensors. The solver,
    # camera, teacher and contact decoder are unused during these checks.
    import t1
    from t1.feedback import Feedback

    root = Path(__file__).resolve().parents[3]
    for name, attrs in {
        "warp": {}, "t1.course": dict(FAN_HALF_WIDTH=1.10, FINISH=2.90),
        "t1.learner": dict(Learner=object), "t1.wheel_labels": dict(WheelLabels=object),
        "t1.wheel_dynamics": dict(stumble_cost=None), "t1.task": dict(Task=object, DEFAULT_REWARD=None),
        "t1.world_reference": dict(WIDTH=7, limit_action=None), "t1.contact_cost": dict(collision_cost=None),
        "t1.contact_geometry": dict(grouped_gaps=None), "t1.contact_risk": dict(hit_cost=None),
        "qyro_t1.lab_env": dict(LabEnv=object), "qyro_t1.curriculum": dict(GENTLE_PEAK_N=60.),
        "t1.sim": dict(DT=.02, SUBSTEPS=5, contact_groups=None, create_model=None,
                       Simulator=SimpleNamespace(state=None, forces=None, find_spawns=None)),
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    waypoints = _load("t1.waypoints", root / "t1/waypoints.py")
    monkeypatch.setattr(t1, "waypoints", waypoints, raising=False)
    monkeypatch.setattr(t1, "leg_ik", None, raising=False)
    monkeypatch.setattr(t1, "world_reference", None, raising=False)
    base = _load("qyro_t1.leg_control", root / "qyro_t1/leg_control.py")
    monkeypatch.setitem(sys.modules, "qyro_t1.leg_control", base)
    env = _load(__package__ + ".distill_env", Path(__file__).with_name("distill_env.py"))
    n = 32
    initial = torch.zeros(21)
    initial[2:4] = torch.tensor([.4, 1.])
    legs = env.JointControl.__new__(env.JointControl)
    legs._wired = SimpleNamespace(initial=initial, device="cpu", n=n, episodes=None, spawns=None,
                                  qpos=torch.zeros(n, 21), qvel=torch.zeros(n, 20), held=torch.zeros(n, 4, 7),
                                  contact=torch.zeros(n, 4), phase=torch.zeros(n), _lab_ctrl=torch.zeros(n, 12),
                                  task=SimpleNamespace(gait=SimpleNamespace(start_phase=.05)),
                                  fan=waypoints.FanSampler(13, False, "cpu"), route=None,
                                  feedback=Feedback(torch.zeros(12), n, "cpu", 17, False), _observed=None,
                                  prev=torch.zeros(n, 12), prev_residual=torch.zeros(n, 12), action=torch.zeros(n, 12))
    legs.state = lambda: (legs.qpos[:, :3].clone(), torch.eye(3).repeat(n, 1, 1), torch.zeros(n, 3),
                          torch.zeros(n, 3), legs.qpos[:, 7:].clone(), torch.zeros(n, 14))
    legs.guard_x = torch.zeros(n)

    def initialise(ids):
        legs.guard_x[ids] = legs.qpos[ids, 0]
        legs.qpos[ids, 2] += .02

    legs.dynamics = SimpleNamespace(initialise=initialise)
    return legs


@pytest.mark.parametrize("mode", ["standard", "mixed", "approach"])
@pytest.mark.parametrize("front_square", [False, True])
def test_real_spawn_before_dr_sensor_cache_and_waypoint(reset_controller, mode, front_square):
    legs = reset_controller
    pointer = legs.qpos.data_ptr()
    home = legs.initial
    legs.configure_starts(mode, 23, front_square=front_square)
    ids = torch.arange(legs.n)
    intensity = torch.ones(legs.n)
    legs.feedback.reset(ids, intensity)
    rng = torch.get_rng_state()
    legs.reset()
    phase = legs.phase.clone()
    first_x = legs.qpos[:, 0].clone()
    expected = {
        "standard": [0.], "approach": [-.5], "mixed": [-.5, 0.],
    }[mode]
    assert first_x.unique(sorted=True).tolist() == pytest.approx([x - (.45 if front_square else 0.) for x in expected])
    # Reset draws the same phase as a standard start.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(rng)
        torch.testing.assert_close(phase, .05 + .5 * torch.randint(0, 2, (legs.n,)))
    legs.policy_state()
    retained = legs.route[::2].clone()
    active = ids[1::2]
    legs.feedback.reset(active, intensity)
    legs.reset(active)
    assert legs.initial is home and home[0] == 0. and legs.qpos.data_ptr() == pointer
    assert torch.equal(legs.route[::2], retained)
    assert torch.equal(legs.qpos[::2, 0], first_x[::2])
    assert torch.equal(legs.guard_x, legs.qpos[:, 0])
    assert torch.equal(legs.feedback.previous[0], legs.qpos[:, :3])
    assert torch.equal(legs.policy_state()[0], legs.qpos[:, :3])
    assert torch.equal(legs.route[:, 3:5], legs.qpos[:, :2])
    assert torch.all(legs.route[:, 0] > legs.qpos[:, 0])
    assert (legs.feedback.intensity == 1.).all()
    torch.testing.assert_close(legs.qpos[:, 0] - legs.rear_limit, torch.full((legs.n,), .30))
    # Reinstalling a resident layout resets only the start RNG.
    legs.configure_starts(mode, 23, front_square=front_square)
    legs.feedback.reset(ids, intensity)
    legs.reset()
    assert torch.equal(legs.qpos[:, 0], first_x)
