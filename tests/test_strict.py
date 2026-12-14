import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from qyro_t1 import STRICT_ID
from qyro_t1.contacts import ToyContacts
from tools.long_job import remote_code
from tools.strict_timed import course


def test_boundary_nonfoot_ground_and_transient():
    guard = ToyContacts(3, "cpu", 0.5)
    # Ground impact, reversed toy ordering, exact threshold, invalid slot and self contact.
    pair = torch.tensor([[-1, 3], [12, -2], [-2, 5], [-2, 4], [1, 9], [-1, -2]])
    world = torch.tensor([0, 1, 2, 2, 2, 0])
    valid = torch.tensor([True, True, True, False, True, True])
    force = torch.tensor(
        [[0.0, 0, 120], [0.4, 0.4, 0], [0.5, 0, 0], [20, 0, 0], [50, 0, 0], [0, 0, 20]]
    )
    guard.sample(2, pair, world, valid, force)
    guard.sample(3, pair, world, valid, force * 0)
    assert guard.first.tolist() == [0, 2, 0]
    assert guard.body.tolist() == [-1, 12, -1]
    assert guard.peak[2] == 0.5
    flag = torch.tensor([False, True, False])
    info = dict(fall=flag & False, outside=flag & False, goal=flag)
    r, d = guard.terminate(10.0 * flag, flag, info)
    assert not info["goal"].any()
    assert d.tolist() == [False, True, False]
    assert r.tolist() == [0.0, -8.0, 0.0]


def test_real_collision_resets_only_failed_world():
    cfg = load_env_cfg(STRICT_ID, play=True)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        leg = env.action_manager.get_term("legs")
        # Put one forefoot directly above the first toy and leave the other world at home.
        toy = leg.task.toys[0]
        foot = leg.task.feet(leg.state())[0, 0]
        leg.qpos[0, :2] += torch.tensor([toy.x, toy.y]) - foot[:2]
        leg.qpos[0, 2] += toy.h - foot[2] - 0.008
        env.sim.forward()
        _, _, terminated, timeout, _ = env.step(torch.zeros(2, 12))
        assert terminated.tolist() == [True, False]
        assert not timeout.any()
        assert env.termination_manager.get_term("toy_contact").tolist() == [True, False]
        assert leg.transition["done"].tolist() == [True, False]
        assert leg.info["first_toy_force_n"][0] > 0.5
        assert 1 <= int(leg.info["first_toy_substep"][0]) <= 5
        assert env.episode_length_buf.tolist() == [0, 1]
        assert torch.equal(leg.qpos[0], leg.initial)
        assert leg.transition["next_s"][0][0, 0].abs() > 0.04
        assert leg.info["progress_reward"][0] == leg.info["survival_reward"][0] == 0
        assert leg.info["survival_reward"][1] > 0
        assert not leg.info["goal"].any()
    finally:
        env.close()


def test_scratch_schedule_and_24h_job():
    assert [course(i, 86400)[1] for i in (0, 4320, 17280, 34560, 47521)] == [16, 32, 64, 96, 112]
    s = remote_code(86399, None, strict=True, drive="colab-20261213-131732")
    compile(s, "strict-remote", "exec")
    assert "tools.strict_timed" in s and "tools.drive_backup" in s
