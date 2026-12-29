"""Cross-check K's batched labels against the original Toy inference path on CPU."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from .distill_protocol import SPATIAL_ACTOR
from .distill_rollout import Stream
from .distill_teacher import Teacher


@pytest.fixture(params=[False, True], ids=["original", "teacher-v2"])
def scene(monkeypatch, request):
    """Real planner, feedback and control step. No Isaac process or solver."""
    if not (Path(__file__).resolve().parents[3] / "assets/t1.xml").is_file():
        pytest.skip("private T1 asset required for CPU kinematics")
    pytest.importorskip("mujoco_warp")
    from t1 import leg_ik, robot, waypoints
    from t1.feedback import Feedback
    from t1.gait import gait_settings
    from t1.learner import Learner
    from t1.task import Task

    # Isolate the Lab-only import without replacing the real LegControl.
    monkeypatch.setitem(sys.modules, "qyro_t1.lab_env", SimpleNamespace(LabEnv=object))
    spec = spec_from_file_location(__package__ + ".distill_env", Path(__file__).with_name("distill_env.py"))
    env = module_from_spec(spec)
    spec.loader.exec_module(env)

    monkeypatch.setenv("TOY_NET_PRECISION", "fp32")
    settings = dict(seed=31517, toys=80, **gait_settings("trot-precision"))
    record = dict(toy_shapes="rich", adaptive_speed=True, fan_fov_deg=112, finish_lead_m=.15,
                  teacher_v2=request.param)
    task = Task("cpu", **settings, **record, waypoint_mode="fan", dr_profile="deploy")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(814)
        reference = Learner(task, "cpu", hidden=32)
        # Fresh FPM predicts zero and hides scan-centre or heading errors.
        reference.fpm.net[-1].weight.normal_(0., .004)
        reference.policy.net[-1].weight.mul_(70.)
        for norm in (reference.policy.obs_norm, reference.policy.extra_norm, reference.fpm.norm):
            norm.mean.uniform_(-.12, .12)
            norm.var.uniform_(.5, 1.5)
    weights = dict(policy=reference.policy.state_dict(), fpm=reference.fpm.state_dict())
    if request.param:
        record.update(toy_shapes="mixed-v2")
    teacher = Teacher(5000 if request.param else 22408, settings, weights, record, "synthetic")

    phase = torch.tensor([.02, .52, .21, .75, .93, .39])
    n = len(phase)
    timeline = SimpleNamespace(max_episode_length=900, episode_length_buf=torch.tensor([0, 13, 79, 340, 810, 895]))
    actuated = torch.tensor(robot.ACTUATED_INDICES)
    lo, hi = leg_ik.limits(phase)
    fb = Feedback(task.home[actuated], n, "cpu", 99, False)
    fb.reset(torch.arange(n), torch.ones(n))
    fb.obs_ticks[::2], fb.obs_ticks[1::2] = 1, 0
    qpos = torch.tensor(robot.QPOS0).repeat(n, 1)
    qpos[:, 0] = torch.linspace(.4, 2.7, n)
    yaw = torch.linspace(-.45, .52, n)
    qpos[:, 3], qpos[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
    qpos[:, 7 + actuated] = task.gait.reference(phase)
    qvel = torch.linspace(-.6, .75, n * 20).reshape(n, 20)
    wired = SimpleNamespace(task=task, device="cpu", settings=settings, _env=timeline, phase=phase,
                            qpos=qpos, qvel=qvel, prev=torch.linspace(-1.3, 1.4, n * 12).reshape(n, 12),
                            held=torch.zeros(n, 4, 7), actuated=actuated, lo=lo.flatten(), hi=hi.flatten(),
                            feedback=fb, _observed=None, did_reset=False, external_block=torch.arange(n) == 5,
                            episodes=SimpleNamespace(begin_step=lambda: None, finish_step=lambda dx: {}),
                            wheel_labels=SimpleNamespace(begin_step=lambda: None))
    legs = env.JointControl(wired, labels=True)
    legs.sample_forces = lambda: torch.zeros(n, 13, 4)
    legs.route = waypoints.FanSampler(53, False, "cpu").initial(legs.state())
    legs.route[1, :2] = qpos[1, :2] + .04  # switch after the first action
    legs.held[2, 0, 2] = -1.  # blocked foot held through swing
    fb.observe(legs.state())
    qpos[:, 0] += .025  # old sensor pose and true pre-step pose now differ
    teacher.bind(legs)

    def step(command):
        legs.process_actions(command)
        qpos[:, 0] += .016
        timeline.episode_length_buf.add_(1)
        legs.finish_step()

    monkeypatch.setitem(sys.modules, __package__ + ".distill_camera",
                        SimpleNamespace(ToyCamera=lambda *a, **k: SimpleNamespace()))
    model = SimpleNamespace(action_profile=SPATIAL_ACTOR, initial=lambda n: torch.zeros(n, 1), home=fb.home)
    stream = Stream(SimpleNamespace(legs=legs, device="cpu", num_envs=n, step=step),
                    teacher, model, 99, None, fast_distill=True)
    stream.takeover = torch.arange(n) % 2 == 1
    student = fb.home.expand(n, 12).clone()
    student[:, 0] = .35
    stream._student = lambda *args, **kwargs: (student, {})
    return reference, stream, student


@torch.no_grad()
def test_k_teacher_fast_rollout_matches_toy_actor_scan_and_next_lock(scene):
    from t1 import waypoints, world_reference

    reference, stream, student = scene
    legs, teacher = stream.env.legs, stream.teacher
    task = legs.task
    assert not any(p.requires_grad for net in (teacher.fpm, teacher.policy) for p in net.parameters())
    traces = []
    for agent in (reference, teacher):
        agent.fpm.register_forward_pre_hook(lambda m, inputs: traces.append(inputs))
        agent.policy.register_forward_pre_hook(lambda m, inputs: traces.append(inputs))

    for tick in range(2):
        measured = legs.policy_state()
        before = legs.state()
        prev, phase, held, route, remaining = legs.prev, legs.phase, legs.held, legs.route, legs.remaining
        assert (measured[0][::2, 0] < before[0][::2, 0]).all()
        encoded = reference.act(measured, prev, phase, held, remaining=remaining, route=route, noise_std=0.)
        upcoming = task.advance(phase)
        bounded = world_reference.limit_action(task, upcoming, encoded)
        target = task.targets(upcoming, bounded).clamp(legs.lo, legs.hi)
        hold = before[4].index_select(1, legs.actuated)
        expected = torch.where(legs.external_block[:, None], hold, target)
        decision = world_reference.prepare(task, measured, phase, held, route=route)
        torch.testing.assert_close(teacher.angles(legs, measured), expected)
        row = stream._step(tick, beta=.5)
        # Both the slow teacher and the actual fast rollout must use the same
        # delayed cache, FPM centres, yaw-aligned 9x9 patches and plan deltas.
        (fpm,), (obs, extra), *others = traces
        assert obs.shape == (len(phase), 56) and extra.shape == (len(phase), 340)
        torch.testing.assert_close(fpm, obs)
        torch.testing.assert_close(obs[:, 37:49], prev)
        angle = phase * (2 * torch.pi)
        torch.testing.assert_close(obs[:, 49:51], torch.stack((angle.sin(), angle.cos()), -1))
        torch.testing.assert_close(obs[:, -5:], task.waypoint(measured, remaining, route))
        assert (legs.feedback.age == tick + 2).all()  # one cached sample per tick
        assert extra[:, :324].amin() < -.01 and extra[:, -8:].abs().max() > .01
        assert len(others) == 4
        for (seen,), (state, scan) in zip(others[::2], others[1::2], strict=True):
            torch.testing.assert_close(seen, fpm)
            torch.testing.assert_close(state, obs)
            torch.testing.assert_close(scan, extra)
        traces.clear()
        torch.testing.assert_close(row["teacher"], expected)
        assert torch.equal(row["swing"], ~task.gait.clock(upcoming)[0])
        assert torch.equal(row["valid"], ~legs.external_block)

        # Toy updates the lock in Task.reward using true pre-step geometry.
        # Its next policy observation contains the executed command, even
        # when the student supplied it and even beyond the residual unit box.
        sent = torch.where(stream.takeover[:, None], expected, student)
        torch.testing.assert_close(legs.target, sent)
        executed = (sent - task.gait.reference(upcoming)) / task.scale
        assert executed.abs().max() > 1.
        torch.testing.assert_close(legs.prev, executed)
        contact = torch.ones_like(row["swing"], dtype=torch.float32)
        after = legs.state()
        _, _, _, info = task.reward(before, after, executed, prev, phase, contact, contact,
                                    held=held, route=route, remaining=remaining)
        lock = info["landing_plan"]
        torch.testing.assert_close(legs.held, lock)
        valid = (decision[..., 2] > 0) & (lock[..., 2] > 0)
        close = (decision[..., :2] - lock[..., :2]).norm(dim=-1) <= .012501
        assert torch.equal(row["plan_consistent"], valid & close)
        if not tick:
            assert (valid & ~close).any() and (valid & close).any() and (~valid).any()
            assert not torch.equal(route[1], legs.route[1])
        torch.testing.assert_close(legs.phase, upcoming)
        torch.testing.assert_close(legs.remaining, remaining - .02)
        torch.testing.assert_close(legs.route, waypoints.advance(route, after))


@torch.no_grad()
def test_verify_moving_tick_once_and_detect_stale_command_or_lock(scene, monkeypatch):
    _, stream, _ = scene
    stream.teacher_check_in = 9
    for tick in range(9):
        assert stream.teacher_reference_max_rad is None
        stream._step(tick, beta=.5)
    assert stream.teacher_reference_max_rad < 2.e-5
    original = stream.teacher.plan_step
    for index in (0, 1):
        def wrong(*args):
            fields = list(original(*args))
            fields[index] = fields[index] + .01
            return tuple(fields)

        monkeypatch.setattr(stream.teacher, "plan_step", wrong)
        if index == 0:
            stream._step(9, beta=.5)  # no further reference call on this layout
        stream.teacher_check_in = 1
        with pytest.raises(RuntimeError, match="diverged"):
            stream._step(10, beta=.5)
