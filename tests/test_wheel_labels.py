"""Rear wheel supervision from signed solver contacts, including simultaneous faces."""

from types import SimpleNamespace

import torch
import warp as wp

from t1.wheel_labels import WheelLabels


def test_sector_sign_sources_support_and_release():
    wp.init()
    # Geometry 0 floor, 1 toy, 2 RL, 3 RR, 4 shank. Forces are on geom 1
    # of each ordered pair. Include a reversed pair and friction exceeding Fz.
    labels = WheelLabels(torch.tensor([-1, -2, 2, 3, 6]), base=0, n=2)
    pairs = torch.tensor([
        [0, 2], [2, 1], [1, 2], [1, 2], [1, 3], [1, 3], [1, 3],
        [1, 4], [2, 3], [-1, 2], [1, 3],
    ], dtype=torch.int32)
    xyz = torch.tensor([
        [35, 0, 30], [40, 0, -15], [0, 0, -36], [0, 0, 5],
        [0, -11, 12], [0, .5, 0], [0, .5, 0],
        [1, 0, 0], [99, 0, 0], [0, 0, 99], [0, 0, 99],
    ], dtype=torch.float32)
    normals = torch.tensor([
        [0, 0, 1], [1, 0, 0], [0, 0, -1], [0, 0, 1],
        [0, -1, 0], [0, 1, 0], [0, 1, 0],
        [1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1],
    ])
    frame = torch.zeros(len(pairs), 3, 3)
    frame[:, 0] = normals
    worlds = torch.tensor([0] * 4 + [1] * 7, dtype=torch.int32)
    rotations = torch.eye(3).repeat(2, 1, 1, 1)
    rotations[1, 0, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
    raw = wp.from_torch(torch.cat((xyz, xyz * 0), -1), dtype=wp.spatial_vector)
    count = torch.tensor([len(pairs) - 1], dtype=torch.int32)
    constraint = torch.full((2, 20), 100.)
    constraint[:, 15] = torch.tensor([-2., 0.])
    constraint[:, 19] = torch.tensor([0., 4.])
    data = SimpleNamespace(
        nacon=wp.from_torch(count), xmat=wp.from_torch(rotations, dtype=wp.mat33),
        qfrc_constraint=wp.from_torch(constraint),
        contact=SimpleNamespace(
            geom=wp.from_torch(pairs, dtype=wp.vec2i), frame=wp.from_torch(frame, dtype=wp.mat33),
            worldid=wp.from_torch(worlds),
        ),
    )
    labels.begin_step()
    labels.sample(data, raw, .5)
    count.zero_()
    constraint.zero_()
    for _ in range(4):
        labels.sample(data, raw, .5)
    forces = torch.zeros(2, 13, 3)
    forces[:, 0, 2] = 3.
    support, row = labels.finish_step(forces, 5)
    expected = torch.zeros(2, 2, 4, 3)
    expected[0, 0, 0] = (xyz[0] + xyz[3]) / 5
    expected[0, 0, 1] = xyz[2] / 5
    expected[0, 0, 2] = -xyz[1] / 5
    expected[1, 1, 2] = xyz[4] / 5
    expected[1, 1, 3] = (xyz[5] + xyz[6]) / 5
    torch.testing.assert_close(row["wheel_forces"], expected)
    expected[0, 0, 0] = xyz[3] / 5
    torch.testing.assert_close(row["wheel_toy_forces"], expected)
    torque = torch.tensor([[-.4, 0.], [0., .8]])
    torch.testing.assert_close(row["wheel_torque"], torque)
    assert support.tolist() == [[1., 0., 1., 0.], [1., 0., 0., 0.]]
    # Two simultaneous 0.5 N contacts must never count as one 1 N hit.
    assert row["wheel_toy_hit"].nonzero().tolist() == [[0, 0, 0], [0, 0, 1], [0, 0, 2], [1, 1, 2]]
    labels.begin_step()
    assert all(not t.any() for t in labels.finish_step(forces, 5)[1].values())
    assert row["wheel_toy_hit"].any()
    torch.testing.assert_close(row["wheel_toy_forces"], expected)
    torch.testing.assert_close(row["wheel_torque"], torque)


def test_warp_floor_and_riser_forces_are_separate(monkeypatch):
    from t1 import robot, task
    from t1.course import Toy
    from t1.sim import Simulator

    # Deliberately tall box provides a vertical face at axle height.
    step = Toy("box", .9, 0., .04, .055, .13, "1 0 0 1")
    monkeypatch.setattr(task, "layout", lambda *_: [step])
    env = Simulator(task.Task(), 2, "cpu", wheel_kd=.3)
    assert env.task.wheel_kd == .3
    rear = env.task.feet(env.state())[0, 2]
    env.qpos[0, :3] += torch.tensor([step.x - step.a - .062, 0., -.007]) - rear
    env.qpos[1, 2] -= .008
    env.qvel[1, 0] = .25
    # Independently integrate the signed moments of each contact wrench.
    # This catches reversed axes, swapped wheel DOFs and last-tick sampling.
    moments = []
    decode = env.forces
    data = env.sim.wp_data

    def record():
        result = decode()
        moment = torch.zeros(2, 2)
        for i in range(int(env.count[0])):
            world = int(env.world[i])
            a, b = env.groups[env.geom[i]].tolist()
            wheel = max(a, b) - 2
            if min(a, b) >= 0 or wheel not in (0, 1):
                continue
            j = env.model.joint(("RL_FOOT_Joint", "RR_FOOT_Joint")[wheel]).id
            r = wp.to_torch(data.contact.pos)[i] - wp.to_torch(data.xanchor)[world, j]
            f, m = (env.wrench[i] * (1 if b >= 0 else -1)).chunk(2)
            moment[world, wheel] += (torch.linalg.cross(r, f) + m) @ wp.to_torch(data.xaxis)[world, j]
        moments.append(moment)
        return result

    monkeypatch.setattr(env, "forces", record)
    # Hold all joints still. A zero residual would move both legs with the reference.
    home = env.task.home[list(robot.ACTUATED_INDICES)]
    reference = env.task.gait.reference(env.task.advance(env.phase))
    row, _ = env.step((home - reference) / env.task.scale)
    forces = row["wheel_forces"]
    toy = row["wheel_toy_forces"]
    torch.testing.assert_close(forces.sum(-2), row["forces"][:, 2:4], atol=1e-4, rtol=1e-5)
    assert forces[0, 0, 0, 2] > 2. and row["next_contact"][0, 2]
    assert toy[0, 0, 2, 0] < -.5 and row["wheel_toy_hit"][0, 0, 2]
    assert not toy[0, 0, 0].any() and not row["wheel_toy_hit"][1].any()
    assert len(moments) == 5 and (row["wheel_torque"][1] > 0).all()
    torch.testing.assert_close(row["wheel_torque"], torch.stack(moments).mean(0), atol=1e-4, rtol=1e-5)


def test_registered_wheel_impact_survives_strict_autoreset():
    from mjlab.envs import ManagerBasedRlEnv

    from qyro_t1.registry import KD, env_cfg

    cfg = env_cfg(play=True, toys=16, limit_n=.5)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        legs = env.action_manager.get_term("legs")
        assert legs.task.wheel_kd == KD
        toy = next(t for t in legs.task.toys if t.kind == "box")
        rear = legs.task.feet(legs.state())[0, 3]
        legs.qpos[0, :3] += torch.tensor([toy.x, toy.y, toy.h - .008]) - rear
        env.sim.forward()
        env.step(torch.zeros(2, 12))
        row = legs.transition
        assert row["done"][0] and legs.info["toy_termination"][0]
        assert row["wheel_toy_hit"][0, 1, 0] and row["wheel_toy_forces"][0, 1, 0, 2] > 0
        torque = row["wheel_torque"].clone()
        assert torque.shape == (2, 2) and torque[0, 1].abs() > 0
        torch.testing.assert_close(row["wheel_forces"].sum(-2), row["forces"][:, 2:4], atol=1e-4, rtol=1e-5)
        env.step(torch.zeros(2, 12))
        assert not legs.transition["wheel_toy_hit"].any()
        assert row["wheel_toy_hit"][0, 1, 0]
        torch.testing.assert_close(row["wheel_torque"], torque)
    finally:
        env.close()
