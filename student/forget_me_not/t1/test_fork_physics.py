"""Fast enough for CPU after Warp's initial kernel compilation. No Isaac Lab needed."""
from types import SimpleNamespace

import pytest
import torch

mujoco = pytest.importorskip("mujoco")
mjw = pytest.importorskip("mujoco_warp", minversion="4.1")
wp = pytest.importorskip("warp")

from qyro_t1.lab_faults import LIMITS, epa_workspace
from t1 import robot
from t1.course import Toy, scene_xml
from t1.dynamics import DEPLOY_FIELDS
from t1.sim import contact_groups

from .fork_physics import ParallelPhysics


def _scene(*, pool=False):
    # RL shank housing is inboard of the rolling cylinder by 58.4 mm.
    toy = Toy("box", -.18, .07565, .015, .015, .034, "1 0 0 1")
    from qyro_t1.lab_layout import pool_layout
    toys = pool_layout([toy], "rich") if pool else [toy]
    m = mujoco.MjModel.from_xml_string(scene_xml(robot.robot_xml(), toys, dr_profile="deploy"))
    m.opt.timestep = .004
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    m.opt.iterations, m.opt.ls_iterations, m.opt.ccd_iterations = 12, 8, 32
    fields = DEPLOY_FIELDS + ("body_subtreemass", "body_invweight0", "dof_invweight0", "actuator_acc0")
    model = mjw.put_model(m, batch_sizes=dict.fromkeys(fields, 3))
    model.opt.warn_overflow &= ~LIMITS
    d = mjw.make_data(m, nworld=3, nconmax=64, njmax=256)
    sim = SimpleNamespace(num_envs=3, mj_model=m, wp_model=model, wp_data=d,
                          model=SimpleNamespace(**{k: wp.to_torch(getattr(model, k)) for k in DEPLOY_FIELDS}))
    legs = SimpleNamespace(groups=torch.tensor(contact_groups(m)), toy_indices=torch.full((m.ngeom,), -1))
    legs.toy_indices[1] = 0
    q = wp.to_torch(d.qpos)
    q[:] = torch.tensor(robot.QPOS0)
    q[1, 0] += .7  # Floor only.
    q[2, 1] -= .0584  # RL tread over the toy.
    q[2, 2] += .030
    wp.to_torch(d.time)[:] = torch.arange(3, dtype=torch.float32)
    wp.to_torch(d.qacc_warmstart)[:] = .125
    wp.to_torch(model.dof_damping)[1, 1] += .05
    wp.to_torch(model.actuator_acc0)[2, 1] *= 1.10
    return SimpleNamespace(sim=sim, legs=legs)


def _integration(m, model, data):
    size = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION)
    state = wp.zeros((len(data.qpos), size), dtype=float, device="cpu")
    mjw.get_state(model, data, state, mjw.State.INTEGRATION)
    return wp.to_torch(state)


def test_parallel_trials_real_t1_cpu():
    with wp.ScopedDevice("cpu"):
        env = _scene()
        sim = env.sim
        m, src = sim.mj_model, sim.wp_data
        lanes = torch.tensor([2, 0, 1])
        ctrl = torch.tensor(robot.HOME).expand(2, 5, 3, 3, 12).clone()
        ctrl[1, :, :, 2, 1] += .12
        ctrl.requires_grad_()
        xfrc = torch.zeros(2, 5, 3, m.nbody, 6)
        xfrc[0, 1, 2, 1, 0] = 14.
        before = _integration(m, sim.wp_model, src)
        rng = torch.get_rng_state()
        p = ParallelPhysics(env, 3, 3)
        with pytest.raises(RuntimeError):
            p.run(ctrl, xfrc)
        p.snapshot(lanes)
        side = lanes.repeat_interleave(3)
        assert torch.equal(_integration(m, p.model, p.data), before[side])
        for name in (*DEPLOY_FIELDS, "actuator_acc0", "body_subtreemass", "body_invweight0", "dof_invweight0"):
            assert torch.equal(wp.to_torch(getattr(p.model, name)), wp.to_torch(getattr(sim.wp_model, name))[side])
        with pytest.raises(ValueError):
            p.run(ctrl[:, :4], xfrc)
        out = p.run(ctrl, xfrc)
        assert not out["fault"].any()
        assert torch.equal(before, _integration(m, sim.wp_model, src))
        assert torch.equal(rng, torch.get_rng_state())
        for x in out.values():
            assert x.shape[:3] == (2, 3, 3) and not x.requires_grad
            torch.testing.assert_close(x[:, :, 0], x[:, :, 1])
        assert (out["sole_xy"][1, :, 0] - out["sole_xy"][1, :, 2]).abs().max() > 1e-5
        # Distinguish actual tread support, shank-only contact and ordinary ground.
        assert out["sole_toy_peak_n"][0, 0, 0, 2] > .5
        assert out["leg_toy_peak_n"][0, 1, 0, 2] > .5
        assert out["sole_toy_peak_n"][0, 1, 0, 2] == 0
        assert out["foot_toy_peak_n"][0, 0, 0, 2] > .5
        assert out["foot_toy_peak_n"][0, 1, 0, 2] == 0
        assert not out["foot_toy_peak_n"][:, 2].any()
        assert out["sole_surface_peak_n"][0, 2, 0].max() > .5
        assert not out["leg_toy_peak_n"][:, 2].any()
        with pytest.raises(RuntimeError):
            p.run(ctrl, xfrc)
        # Match the nominal arm against actual source evolution, including the
        # 4 ms nonzero external force inside the first tick.
        for tick in range(2):
            for j in range(5):
                wp.to_torch(src.ctrl)[lanes] = ctrl[tick, j, :, 0].detach()
                wp.to_torch(src.xfrc_applied)[lanes] = xfrc[tick, j]
                with epa_workspace():
                    mjw.step(sim.wp_model, src)
            torch.testing.assert_close(out["base"][tick, :, 0], wp.to_torch(src.qpos)[lanes, :3])
        torch.testing.assert_close(wp.to_torch(p.data.qpos)[::3], wp.to_torch(src.qpos)[lanes])
        # A new resident layout and DR coefficients must reach the same buffers.
        wp.to_torch(sim.wp_model.geom_pos)[:, 1, 0] = -8.
        wp.to_torch(src.geom_xpos)[:, 1, 0] = -8.
        sim.model.body_mass[:, 1] *= 1.03
        p.snapshot(lanes)
        assert (wp.to_torch(p.model.geom_pos)[:, 1, 0] == -8.).all()
        assert (wp.to_torch(p.data.geom_xpos)[:, 1, 0] == -8.).all()
        assert torch.equal(wp.to_torch(p.model.body_mass), sim.model.body_mass[side])
        damaged = ctrl.detach().clone()
        damaged[0, 0, 1, 1, 1] = torch.nan
        xfrc[1, 1, 0, 1, 2] = torch.inf
        out = p.run(damaged, xfrc)
        assert not out["leg_toy_peak_n"].any()
        assert out["fault"].nonzero().tolist() == [[0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 0, 2]]


def test_parallel_ik_can_change_actual_contact():
    from t1 import leg_ik
    from . import fork_actions

    with wp.ScopedDevice("cpu"):
        env = _scene()
        m = env.sim.mj_model
        # Begin with FL lifted. Nominal descends beside the box, the leftward
        # offset aims at its top. All six arms use identical open-loop dynamics.
        start = wp.to_torch(env.sim.wp_data.qpos)[0]
        start[:2] = torch.tensor([-.36, -.1355])
        base = start[:3].expand(10, 1, 3)
        R = torch.eye(3).expand(10, 1, 3, 3)
        feet = robot.feet(base, R, start[7:])
        feet[:, 0, 0, 2] += torch.tensor([.08, .08, .07, .055, .035, .015, 0., 0., 0., 0.])
        q, valid, _ = leg_ik.solve(base, R, feet)
        assert valid.all()
        targets = q.flatten(-2)
        start[7:][list(robot.ACTUATED_INDICES)] = targets[0, 0]
        ctrl, eligible, intended = fork_actions.create(
            targets, base, R, torch.tensor([0]), *leg_ik.limits(base), torch.tensor([1]),
            targets[0], touchdown=torch.tensor([6]))
        assert eligible.all()
        p = ParallelPhysics(env, 1, len(fork_actions.ARMS))
        p.snapshot(torch.tensor([0]))
        out = p.run(ctrl, torch.zeros(10, 5, 1, m.nbody, 6))
        assert not out["fault"].any()
        toy = out["sole_toy_peak_n"][:, 0, :, 0].amax(0)
        assert toy[0] == toy[1] == 0
        assert toy[fork_actions.ARMS.index("left")] > .5
        assert out["leg_toy_peak_n"][:, 0, 2, 0].max() > .5 and toy[2] == 0

        # Independent nominal simulation through the same contact reducers as
        # Lab, with the actual live body-to-limb grouping and FK timestamps.
        from qyro_t1.lab_contacts import FastContacts
        from qyro_t1.contacts import LegToyPeaks
        from t1.eth.rotations import quat_to_mat
        from .fork_supervision import pack

        d, legs = env.sim.wp_data, env.legs
        legs.episodes, legs.cfg = SimpleNamespace(num_toys=1), SimpleNamespace(limit_n=.5)
        legs.sim, legs.n = env.sim, env.sim.num_envs
        legs.wp_ids = wp.from_torch(torch.arange(d.naconmax, dtype=torch.int32))
        legs.raw = wp.zeros(d.naconmax, dtype=wp.spatial_vector, device="cpu")
        legs.wheel_labels = SimpleNamespace(sample=lambda *_: None)
        contacts = FastContacts(legs)
        peaks = contacts.enable_sole_peaks()
        keys = ("sole_toy_peak_n", "sole_surface_peak_n", "leg_toy_peak_n", "sole_xy")
        batch = {k: out[k].new_zeros((11, 1, *out[k].shape[3:])) for k in keys}
        for t in range(10):
            peaks.zero_()
            limb = LegToyPeaks()
            for j in range(5):
                wp.to_torch(d.ctrl)[0] = ctrl[t, j, 0, 0]
                with epa_workspace():
                    mjw.step(env.sim.wp_model, d)
                contacts.sample()
                limb.observe_peaks(contacts.body_peaks)
            q = wp.to_torch(d.qpos)[0]
            batch["sole_toy_peak_n"][t+1, 0] = peaks[0, 0]
            batch["sole_surface_peak_n"][t+1, 0] = peaks[0, 1]
            batch["leg_toy_peak_n"][t+1, 0] = limb.finish_step()[0]
            batch["sole_xy"][t+1, 0] = robot.feet(q[:3], quat_to_mat(q[3:7]), q[7:])[..., :2]
        for k in keys:
            torch.testing.assert_close(batch[k][1:], out[k][:, :, 0])
        batch.update({k: torch.zeros(11, 1, dtype=torch.bool) for k in ("fresh", "takeover", "done", "ppo_lane")})
        batch["fresh"][1] = True
        batch["valid"] = ~batch["done"]
        pose = torch.tensor([-.36, -.1355, 1., 0.]).expand(11, 1, 4)
        stop = (out["base"][..., 2] < .205) | (out["upright"] < .62)
        labels, stats = pack(batch, pose, 1, torch.tensor([0]), torch.tensor([0]), torch.tensor([True]),
                             eligible, intended, out, stop)
        assert stats["fork_landed"] == 5 and stats["fork_leg_only"] == 1
        assert stats["fork_mixed_sole_groups"] == stats["fork_mixed_leg_groups"] == 1
        assert (labels["fork_sole_weight"] > 0).sum() == 4
        assert (labels["fork_leg_weight"] > 0).sum() == 5
        assert stats["fork_groups"] == stats["fork_multi_cell_groups"] == 1
        assert stats["fork_live_mismatch"] == stats["fork_aa_mismatch"] == 0
        assert labels["fork_sole_target"][4, 0] and labels["fork_leg_target"][4, 0]
        assert labels["fork_leg_target"][2, 0] and not labels["fork_sole_target"][2, 0]


def test_forks_follow_resident_rich_layout_install_between_rollouts():
    from qyro_t1.lab_layout import install_layout
    with wp.ScopedDevice("cpu"):
        env = _scene(pool=True)
        forks = ParallelPhysics(env, 1, 6)
        ctrl = torch.tensor(robot.HOME).expand(1, 5, 1, 6, 12)
        xfrc = torch.zeros(1, 5, 1, env.sim.mj_model.nbody, 6)
        for occupied in (True, False, True):
            toy = Toy("box", -.18 if occupied else 1., .07565, .015, .015, .034, "1 0 0 1")
            ids = install_layout(env.sim, [toy], "rich")
            assert ids == [1]
            forks.snapshot(torch.tensor([2]))
            result = forks.run(ctrl, xfrc)
            assert not result["fault"].any()
            actual = result["sole_toy_peak_n"][0, 0, :, 2] > .5
            assert actual.tolist() == [occupied]*6
