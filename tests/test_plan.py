"""Asset-free planner tests. All use T1's actual phase clock and IK."""

import torch

from t1 import plan as pl
from t1.eth.rotations import yaw_mat
from t1.gait import Trot


class Floor:
    """Known zero-height floor with controllable no-solution cases."""

    def __init__(self):
        self.gait = Trot("cpu")
        self.nominal = torch.tensor(
            [[0.18, 0.16615], [0.18, -0.16615], [-0.18, 0.134065], [-0.18, -0.134365]]
        )
        self.nominal[:, 0] += self.gait.center + 0.5 * self.gait.stride
        self.scale = torch.tensor([0.20, 0.28, 0.32] * 4)
        self.legal = torch.ones(4, dtype=torch.bool)
        self.search_rows = []

    def advance(self, phase):
        return (phase + pl.DT * self.gait.hz) % 1.0

    def feet(self, S):
        p, R = S[:2]
        xy = p[..., None, :2] + self.nominal @ yaw_mat(R)[..., :2, :2].transpose(-1, -2)
        return torch.cat((xy, torch.zeros_like(xy[..., :1])), -1)

    def safe_target(self, p, R):
        self.search_rows.append(len(p))
        xy = self.feet((p, R))[..., :2]
        legal = self.legal.expand_as(xy[..., 0])
        return xy.masked_fill(~legal[..., None], torch.nan), legal


def state(n):
    return torch.zeros(n, 3), torch.eye(3).repeat(n, 1, 1)


def first_plan(task, n=1):
    return pl.prepare(task, state(n), torch.full((n,), 0.033), pl.initial(task, n, 101))


def assert_same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert torch.equal(a[key], b[key]), key


def test_fractional_launch_diagonal_commit_and_idempotence():
    task = Floor()
    S = state(3)
    phase = torch.tensor([0.033, 0.533, 0.0])
    old = pl.initial(task, 3)
    plan = pl.prepare(task, S, phase, old)
    assert plan["valid"].tolist() == [[1, 0, 0, 1], [0, 1, 1, 0], [0, 0, 0, 0]]
    assert not old["plan_id"].any()
    assert (plan["mode"][plan["valid"]] == pl.PENDING).all()
    assert_same(plan, pl.prepare(task, S, phase, plan))
    assert task.search_rows == [2]
    t_td = (0.45 - 0.033) / task.gait.hz
    assert abs(plan["t_td"][0, 0] - t_td) < 1e-6
    assert abs(plan["goal_w"][0, 0, 0] - task.nominal[0, 0] - task.gait.speed * t_td) < 1e-6


def test_world_goal_does_not_move_and_teacher_uses_it():
    task = Floor()
    S = state(1)
    plan = first_plan(task)
    original = pl.snapshot(plan)
    phase = torch.tensor([0.033])
    for _ in range(6):
        plan, _ = pl.settle(plan, torch.zeros(1, 4))
        phase = task.advance(phase)
        S[0][:, 0] += pl.DT * task.gait.speed
        plan = pl.prepare(task, S, phase, plan)
    actions = []
    for shift in (-0.03, 0.0, 0.03):
        adjusted = pl.snapshot(plan)
        adjusted["goal_w"][0, 0, 1] += shift
        action, valid = pl.teacher(task, S, phase, adjusted)
        assert valid.all() and action.abs().max() <= 1
        actions.append(action[0, 0])
    assert actions[0] < actions[1] < actions[2]
    assert abs(actions[1]) < 1e-6
    S[1][0, :2, :2] = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    plan = pl.prepare(task, S, phase, plan)
    assert torch.equal(original["goal_w"], plan["goal_w"])
    yaw = yaw_mat(S[1])[..., :2, :2]
    body = (plan["goal_w"][..., :2] - S[0][:, None, :2]) @ yaw
    restored = body @ yaw.transpose(-1, -2) + S[0][:, None, :2]
    torch.testing.assert_close(restored, original["goal_w"][..., :2])
    assert task.search_rows == [1]  # teacher and mid-swing checks never re-plan


def test_blocked_pair_has_no_partial_plan_or_invalid_teacher_target():
    for legal in ([False, True, True, True], [False] * 4):
        task = Floor()
        task.legal = torch.tensor(legal)
        plan = first_plan(task)
        assert plan["blocked"].tolist() == [[1, 0, 0, 1]]
        assert not plan["valid"].any() and not plan["plan_id"].any()
        assert torch.isfinite(plan["goal_w"]).all()
        action, valid = pl.teacher(task, state(1), torch.tensor([0.033]), plan)
        assert not valid[0, [0, 3]].any()
        assert torch.isfinite(action).all()
        assert not action.reshape(4, 3)[[0, 3]].any()


def test_touch_requires_flight_then_ground_only_once():
    plan = first_plan(Floor())
    on = torch.ones(1, 4)
    plan, events = pl.settle(plan, on)
    assert not events["touchdown"].any()
    plan, _ = pl.settle(plan, 0.49 * on)
    assert (plan["mode"][plan["valid"]] == pl.SWING).all()
    toy = torch.tensor([[True, False, False, False]])
    plan, events = pl.settle(plan, 0.5 * on, toy)
    assert events["touchdown"].tolist() == [[0, 0, 0, 1]]
    assert events["early"][0, 3] and events["time_error"][0, 3] < 0.0
    plan, events = pl.settle(plan, on)
    assert events["touchdown"].tolist() == [[1, 0, 0, 0]]
    assert not plan["valid"].any()
    for contact in (0 * on, on):
        plan, events = pl.settle(plan, contact)
        assert not events["touchdown"].any()
    assert plan["scored"].sum() == 2


def test_waiting_late_and_missed_no_double_count():
    plan = first_plan(Floor(), 3)
    plan["t_td"].fill_(0.04)
    contact = torch.zeros(3, 4)
    contact[2] = 1  # failed to lift at all
    for _ in range(4):
        plan, events = pl.settle(plan, contact)
        assert not events["missed"].any()
    assert (plan["mode"][plan["valid"]] == pl.WAITING).all()
    contact[0] = 1  # exactly at the grace limit
    plan, events = pl.settle(plan, contact)
    assert events["late"][0].sum() == 2 and events["missed"][1:].sum() == 4
    assert not plan["valid"].any()
    plan, events = pl.settle(plan, torch.ones_like(contact))
    assert not (events["missed"] | events["touchdown"]).any()


def test_snapshot_per_environment_reset_and_recovery_from_time_major_batch():
    task = Floor()
    plan = first_plan(task, 2)
    before = pl.snapshot(plan)
    plan, _ = pl.settle(plan, torch.zeros(2, 4))
    after = pl.snapshot(plan)
    reset = pl.reset(plan, torch.tensor([True, False]), layout_id=333)
    assert_same(reset, pl.reset(plan, torch.tensor([0]), layout_id=333))
    assert reset["episode_id"].tolist() == [1, 0]
    assert reset["layout_id"].tolist() == [333, 101]
    assert not reset["valid"][0].any() and not reset["plan_id"][0].any()
    assert_same(pl.index(reset, 1), pl.index(plan, 1))
    assert not before["was_airborne"].any()
    assert_same(plan, after)
    batch = {k: torch.stack([before[k], after[k]]) for k in before}
    # Replay the same state/contact stream after restoring a mid-swing batch.
    imagined = pl.index(batch, torch.tensor([1, 1]), torch.tensor([0, 1]))
    phase = torch.tensor([0.066, 0.066])
    S = state(2)
    for _ in range(35):
        phase1 = task.advance(phase)
        contact, _, _ = task.gait.clock(phase1)
        plan = pl.prepare(task, S, phase, plan)
        imagined = pl.prepare(task, S, phase, imagined)
        plan, real_events = pl.settle(plan, contact)
        imagined, wm_events = pl.settle(imagined, torch.where(contact, 0.8, 0.2))
        assert_same(plan, imagined)
        assert_same(real_events, wm_events)
        phase = phase1
    assert plan["plan_id"][0].tolist() == [2, 1, 1, 2]


def test_time_major_prepare_and_teacher_match_independent_steps():
    task = Floor()
    phase = torch.tensor([[0.033, 0.5], [0.1, 0.533]])
    S = tuple(x.reshape(2, 2, *x.shape[1:]) for x in state(4))
    batched = {k: x.reshape(2, 2, *x.shape[1:]) for k, x in pl.initial(task, 4).items()}
    plan = pl.prepare(task, S, phase, batched)
    actions, masks = pl.teacher(task, S, phase, plan)
    for i in range(2):
        single = pl.prepare(task, state(2), phase[i], pl.initial(task, 2))
        assert_same(single, pl.index(plan, i))
        action, mask = pl.teacher(task, state(2), phase[i], single)
        torch.testing.assert_close(action, actions[i])
        assert torch.equal(mask, masks[i])


def test_seed_101_real_selector_19_cm_regression():
    """Straight-line geometry only. The synthetic fixture suffices for FK."""
    try:
        from t1.task import Task
    except FileNotFoundError as exc:
        if str(exc.filename).endswith("assets/t1.xml"):
            import pytest
            pytest.skip("Load the local MJCF or run the synthetic fixture suite")
        raise
    task = Task(toys=96, seed=101, variant="B")
    plan = pl.initial(task, 1, 101)
    # Replay just the ninth FL lift through the published target switch.
    phase = torch.tensor([(243 * pl.DT * task.gait.hz) % 1.0])
    p, R = state(1)
    p[:, 2] = 0.40
    v = torch.zeros_like(p)
    S = (p, R, v, v, task.home[None], torch.zeros_like(task.home[None]))
    preview, committed = [], []
    for i in range(243, 253):
        p[:, 0] = i * pl.DT * task.gait.speed
        plan = pl.prepare(task, S, phase, plan)
        assert plan["valid"][0, 0]
        if i >= 251:
            locked = plan["goal_w"][..., :2], plan["valid"]
            preview.append(task.safe_target(p, R)[0][0, 0])
            committed.append(task.preview(p, R, locked)[0][0, 0])
        phase = task.advance(phase)
        plan, _ = pl.settle(plan, task.gait.clock(phase)[0])
    assert abs(torch.linalg.vector_norm(preview[0] - preview[1]) - 0.1906725) < 1e-5
    assert torch.equal(committed[0], committed[1])
    torch.testing.assert_close(committed[0], torch.tensor([1.28197, 0.16615]), atol=1e-5, rtol=0)
