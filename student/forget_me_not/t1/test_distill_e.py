"""Mix E lock, online vs packed readout, and training checkpoint contracts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import math
import unittest

import torch

from . import distill, distill_loss, distill_mix, locked_plan, train
from .distill_policy import FORMAT, JointController, JointStudent
from .packed import packed_replay


def clock(p, phase):
    p[..., -2] = (phase * math.tau).sin()
    p[..., -1] = (phase * math.tau).cos()


class LockedStudent(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(417)

    @torch.no_grad()
    def test_lock_rotation_touchdown_and_no_phantom_stance(self):
        plan = locked_plan.LockedPlanAction(5, 3.2)
        plan.predictor[-1].weight.zero_()
        plan.predictor[-1].bias.copy_(torch.tensor([1., 0.] * 4))
        plan.mapper[-1].bias.fill_(1.)
        mem, p, cmd = torch.zeros(1, 5), torch.zeros(1, 44), torch.zeros(1, 5)
        state = torch.zeros(1, 12)

        def advance(u, yaw=0.):
            nonlocal state
            clock(p, torch.tensor([u + .05 - .064]))
            step = torch.tensor([[2., -1., yaw]])
            delta, state = plan.online(mem, p, cmd, step, state)
            return delta[0, 0].item()

        self.assertEqual(advance(.41), 0.)
        self.assertGreater(advance(.03), 0.)
        self.assertEqual(state[0, :3].tolist(), [1., 0., 1.])
        plan.predictor[-1].bias.fill_(3.)
        advance(.2, math.pi / 2)
        torch.testing.assert_close(state[0, :3], torch.tensor([0., -1., 1.]))
        advance(.38)
        full = advance(.41)
        self.assertEqual(state[0, 2], 2.)
        self.assertAlmostEqual(full, -.08 * math.tanh(1.), places=6)
        self.assertAlmostEqual(advance(.46), full, places=6)
        self.assertAlmostEqual(advance(.56), .5 * full, places=6)
        self.assertEqual(advance(.66), 0.)
        self.assertEqual(state[0, :3].tolist(), [0., 0., 0.])
        advance(.04)
        self.assertEqual(state[0, :3].tolist(), [3., 3., 1.])

    def test_async_fast_rollout_matches_packed_across_done_and_mid_swing_split(self):
        model = JointStudent(sync_read=True, plan_frequency=3.2, locked_plan=True).eval()
        t, n = 21, 2
        p = torch.randn(t, n, 44)
        clock(p, torch.arange(t)[:, None] * .064 + torch.tensor([0., .50]))
        fresh = torch.zeros(t, n, dtype=torch.bool)
        fresh[[0, 5, 10, 15], 0] = True
        fresh[[0, 3, 7, 11, 16], 1] = True
        done = torch.zeros_like(fresh)
        done[5, 1] = True
        done[10, 0] = True
        obs = dict(proprio=p, command=torch.randn(t, n, 5), depth=torch.rand(t, n, 42, 72) + .3,
                   depth_age_s=torch.rand(t, n) * .1, fresh=fresh)
        state = model.initial(n)
        means, locks, choices = [], [], []
        with torch.no_grad():
            model.plan_action.mapper[-1].bias.fill_(.5)
            for i in range(t):
                if i == 3:
                    initial = state.clone()
                mean, state, choice = model.sample_inplace(
                    {k: v[i] for k, v in obs.items()}, state, fresh[i].nonzero().flatten().tolist())
                means.append(mean)
                locks.append(state[:, -12:].clone().unflatten(-1, (4, 3)))
                choices.append(choice)
                state[done[i]] = 0.
        labels = torch.full((t, n, 4, 2), float("nan"), requires_grad=True)
        batch = dict(obs, done=done, choice=torch.stack(choices), foothold_delta=labels)
        batch = {k: v[3:] for k, v in batch.items()}
        packed = packed_replay(model, initial, batch)
        sequential = train.replay(model, initial, batch)
        actual = torch.stack(locks[3:])
        torch.testing.assert_close(packed["plan_lock_xy"], actual[..., :2] * .1, atol=5e-6, rtol=1e-4)
        self.assertTrue(torch.equal(packed["plan_holding"], actual[..., 2] > 0))
        for result in (packed, sequential):
            torch.testing.assert_close(result["mean"], torch.stack(means[3:]), atol=5e-6, rtol=1e-4)
        mapper = model.plan_action.mapper[-1].weight
        head = model.plan_action.predictor[-1].weight
        grads = torch.autograd.grad(packed["mean"].sum(), [mapper, head, labels], allow_unused=True)
        self.assertIsNone(grads[1])
        self.assertIsNone(grads[2])
        self.assertGreater(grads[0].abs().max().item(), 0.)
        torch.testing.assert_close(grads[0], torch.autograd.grad(sequential["mean"].sum(), mapper)[0],
                                   atol=2e-5, rtol=2e-4)

    def test_lock_diagnostics_exclude_invalid_lanes_and_fit_predictor(self):
        model = JointStudent(sync_read=True, plan_frequency=3.2, locked_plan=True)
        args = SimpleNamespace(terrain_weight=0., risk_weight=0., foothold_weight=.01, lr=.0001, device="cpu")
        opt, heads = distill._training_modules(model, args, SimpleNamespace(risk_mix=1.))
        t, n = 7, 2
        p = torch.randn(t, n, 44)
        clock(p, torch.arange(t)[:, None] * .064)
        swing = model.plan_action._timing(p)[0]
        valid = torch.ones(t, n, dtype=torch.bool)
        valid[0, 1] = False
        ok = swing.clone()
        ok[2, 0] = False
        target = torch.full((t, n, 4, 2), .10)
        target[~ok] = float("nan")
        batch = dict(proprio=p, command=torch.randn(t, n, 5), depth=torch.rand(t, n, 42, 72) + .3,
                     depth_age_s=torch.zeros(t, n), fresh=valid, valid=valid, done=~valid, swing=swing,
                     teacher=model.home.expand(t, n, 12) + .02, motion=torch.zeros(t, n, 3),
                     takeover=~valid, toy_events=torch.zeros(t, n), toy_contact_s=torch.zeros(t, n),
                     episode_peak_toy_force_n=torch.zeros(t, n), foothold_valid=ok, foothold_delta=target,
                     choice=torch.zeros(t, n, model.actor.long_term_length, dtype=torch.bool))
        before = heads.foothold[-1].weight.detach().clone()
        stats = distill_loss.update_student(model, opt, model.initial(n), batch, 1, heads=heads,
                                            precision_distill=True, swing_weight=2., delta_weight=.3)
        self.assertEqual(stats["plan_locked_labels"], int((ok & valid[..., None]).sum()))
        self.assertGreater(stats["plan_locked_error_cm"], 0.)
        self.assertFalse(torch.equal(before, heads.foothold[-1].weight))
        self.assertGreater(model.plan_action.mapper[-1].weight.abs().max().item(), 0.)

    def test_matched_b_schedule_shared_optimizer_and_resume(self):
        cli = ["--toy-root", ".", "--fresh-mix", "--legacy-mix", "--variant", "E", "--fast-distill", "--teacher", "teacher.pt",
               "--teacher-toys", "80", "--teacher-iteration", "22408", "--device", "cpu"]
        args = distill.options(cli)
        self.assertEqual((args.variant, args.seed, args.until, args.num_envs, args.steps, args.batch_envs),
                         ("E", 31517, 50000, 2048, 128, 64))
        baseline = distill.options(cli + ["--variant", "B", "--until", "50000"])
        spec = distill._mixed_resume(args, {}, {}, None)
        self.assertEqual(spec, distill._mixed_resume(baseline, {}, {}, None))
        self.assertTrue(args.precision_distill and args.progressive_dr)
        self.assertEqual(distill._aux_config(args, {}), distill._aux_config(baseline, {}))
        teacher = SimpleNamespace(risk_mix=1.)
        model = JointStudent(sync_read=True)
        optimizer, heads = distill._training_modules(model, args, teacher)
        distill._add_plan_action(model, 3.2, heads, optimizer, locked=True)
        config = dict(mixed_variant="E", plan_lock=locked_plan.VERSION, sync_read=True,
                      plan_action=True, gait="trot-precision", teacher_speed=1., contact_cone="elliptic",
                      curriculum=distill_mix.VERSION, mixed_schedule=spec, foothold_weight=.01)
        ck = dict(format=FORMAT, student=model.state_dict(), profile="small", frequency=3.2, config=config,
                  precision_distill=True, optimizer=optimizer.state_dict(), auxiliary=heads.state_dict())
        for invalid in (dict(mixed_variant="B"), dict(plan_lock=None), dict(plan_action=False)):
            with self.assertRaises(ValueError):
                JointStudent.from_payload(dict(ck, config=dict(config, **invalid)))
        with self.assertRaises(RuntimeError):
            JointStudent.from_payload(dict(ck, config=dict(config, mixed_variant="B", plan_lock=None)))
        with TemporaryDirectory() as root:
            saved = Path(root) / "latest.pt"
            torch.save(ck, saved)
            ctrl = JointController.from_checkpoint(saved)
            self.assertEqual(ctrl.policy.plan_action.state_size, 12)
            (saved.parent / "frozen_teacher.pt").touch()
            resume = distill.options(["--toy-root", ".", "--resume", str(saved), "--fast-distill",
                                      "--preset", "trot-precision-sync", "--until", "50000"])
            restored, payload = distill.read_student(saved)
            self.assertEqual(distill._mixed_resume(resume, config, dict(iteration=183, **ck), restored), spec)
        opt, heads = distill._training_modules(restored, args, teacher, payload)
        self.assertIs(heads.foothold, restored.plan_action.predictor)
        ids = [id(p) for group in opt.param_groups for p in group["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn(id(heads.foothold[-1].weight), ids)
        self.assertIn(id(restored.plan_action.mapper[-1].weight), ids)
