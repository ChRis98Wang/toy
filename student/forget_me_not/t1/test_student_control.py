"""Exercise the deployment, rollout and pre-delay boundaries without Isaac Lab."""
from types import SimpleNamespace

import pytest
import torch

from .distill_policy import JointController, JointStudent, student_observation
from .distill_rollout import Stream
from .test_distill_starts import reset_controller  # noqa: F401
from .test_footprint_tof import _scene


def _stream(legs, model, n):
    stream = Stream.__new__(Stream)
    stream.env = SimpleNamespace(legs=legs, num_envs=n)
    stream.model = model.eval()
    stream.teacher = stream.teacher_graph = stream.ppo = stream.ppo_lanes = None
    stream.fast = stream.adaptive = stream.dagger_mse = stream.demo_count = False
    stream.takeover = torch.zeros(n, dtype=torch.bool)
    stream.demo = torch.zeros_like(stream.takeover)
    stream.state = model.initial(n)
    legs.labels = False
    legs.pending_plan = legs.label_graph = None
    legs.student_only = True
    stream.require_student_only()
    return stream


@torch.no_grad()
def test_student_eval_matches_deployment_with_delayed_and_held_frames():
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True)
    model.enable_candidates(3.2, locked=True, conditioned=True)
    if hasattr(model, "enable_risk_field"):
        model.enable_risk_windows()
        model.enable_risk_field("future")
        model.enable_sweep(restore=True)
    robot = JointController(model, frequency=3.2)
    stream = _stream(SimpleNamespace(), model, 1)
    depth, gravity, _ = _scene(block=(.84, .16, .05))
    gyro, q, vel, phase = torch.zeros(1, 3), model.home[None], torch.zeros(1, 12), torch.zeros(1)
    command = torch.tensor([[1., .1, .6, .8, 18.]])
    prev = q
    for tick in range(7):
        now = tick * .02
        fresh = tick in (0, 5)
        if fresh:
            stamp = now if tick == 0 else now - .055
        expected = robot.step(time_s=now, omega=gyro[0], gravity=gravity, q=q[0], qd=vel[0],
                              command=command[0], depth_m=depth if fresh else None,
                              depth_time_s=stamp if fresh else None)
        obs = dict(proprio=student_observation(gyro, gravity[None], q, vel, prev, phase),
                   command=command, depth=depth[None], fresh=torch.tensor([fresh]),
                   depth_age_s=torch.tensor([now - stamp]))
        prev, _ = stream._student_commands.predict(stream, obs, [0] if fresh else [])
        stream._student_commands.consume(prev)
        torch.testing.assert_close(prev[0], torch.from_numpy(expected), atol=5.e-6, rtol=1.e-4)
        phase = (phase + .02 * 3.2) % 1.
    assert stream.control_audit()["student_commands"] == 7


@pytest.fixture
def trial(reset_controller):
    legs = reset_controller
    n = legs.n
    model = JointStudent()
    stream = _stream(legs, model, n)
    mean = torch.zeros(n, 12)
    model.act = lambda *a, **kw: (mean, stream.state, dict(choice=None))
    stream.collect_leg_peaks = stream.measure_forecast = False
    stream.clock = stream.robot_mesh = stream.navigation = None
    stream.reset = torch.ones_like(stream.takeover)
    stream.previous_pose = stream._depth_filter = None
    stream._sensors = lambda *args: dict(proprio=None, command=None)
    stream.camera = SimpleNamespace(capture=lambda *a, **kw: (None, None), fresh_ids=[])
    legs.feedback.reset(torch.arange(n), torch.ones(n))
    legs.reset()
    legs.episodes = SimpleNamespace(begin_step=lambda: None)
    legs.wheel_labels = SimpleNamespace(begin_step=lambda: None)

    def step(target):
        legs.process_actions(target)
        legs.transition = dict(done=torch.zeros(n, dtype=torch.bool))

    stream.env.step = step
    return stream, legs, mean


def test_frozen_output_reaches_actual_joint_control_only_once(trial):
    stream, legs, mean = trial
    mean[2, 3] = 100.
    expected = stream.model.decode(mean)
    row = stream._step(0, None)
    assert torch.equal(legs.target, expected)
    assert torch.equal(legs._commands, legs.feedback.command_sequence(expected))
    assert not {"teacher", "query_pose", "motion", "action"}.intersection(row)
    assert stream.previous_pose is None
    assert stream.control_audit() == dict(source="student.act", checked_at="before_actuator_delay",
                                          control_ticks=1, student_commands=legs.n,
                                          teacher_commands=0, clipped_joints=1)
    with pytest.raises(RuntimeError, match="replayed"):
        legs.process_actions(expected)


@pytest.mark.parametrize("flag", ["teacher", "teacher_graph", "ppo", "ppo_lanes", "demo_count",
                                  "labels", "pending_plan", "training", "takeover", "demo"])
def test_no_mixed_authority_even_after_initialization(trial, flag):
    stream, legs, _ = trial
    if flag in ("takeover", "demo"):
        getattr(stream, flag)[0] = True
    elif flag == "training":
        stream.model.train()
    else:
        setattr(legs if flag in ("labels", "pending_plan") else stream, flag, True)
    with pytest.raises(RuntimeError, match="student|Student"):
        stream._step(0, None)
    assert stream.control_audit()["control_ticks"] == 0


@pytest.mark.parametrize("bad", [torch.inf, -torch.inf, torch.nan])
def test_fail_before_clipping_or_advancing_physics(trial, bad):
    stream, legs, mean = trial
    mean[1, 2] = bad
    stream.env.step = lambda _: pytest.fail("invalid action reached physics")
    with pytest.raises(RuntimeError, match="Invalid student action"):
        stream._step(0, None)


def test_no_extra_inputs_or_command_rewrite(trial):
    stream, legs, _ = trial
    with pytest.raises(RuntimeError, match="input"):
        stream._student_commands.predict(stream, {"terrain_target": torch.zeros(1)}, [])
    stream.env.step = lambda target: legs.process_actions(target.add_(.01))
    with pytest.raises(RuntimeError, match="Modified"):
        stream._step(0, None)
    assert stream.control_audit()["control_ticks"] == 0
