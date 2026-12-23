"""The fast collector can mutate its own cache, never a replay snapshot."""
import unittest

import torch

from .distill_policy import JointStudent


class MixedRolloutTest(unittest.TestCase):
    @torch.no_grad()
    def test_fast_cache_matches_functional_actions_and_full_state(self):
        for sync, plan in ((False, False), (True, True)):
            with self.subTest(sync=sync, plan=plan):
                torch.manual_seed(392)
                model = JointStudent(sync_read=sync, plan_frequency=3.2 if plan else None).eval()
                if plan:
                    model.plan_action.mapper[-1].weight.normal_(0., .1)
                actor = model.actor
                long = actor.long_term_length
                state = model.initial(4)
                # Three full recent windows. One evicts a valid long slot,
                # one rejects the departure, one fills a hole. Lane 3 is new.
                memory = state[:, :actor.state_dim - actor.odometer_side_state_dim]
                own, n, tau, scores = actor._split_selection(memory)
                cache, flags, _, _ = actor._unpack(own[None])
                cache[:3].normal_()
                flags[:3].fill_(1)
                flags[2, 36] = 0
                n[:3] = actor.memory_length
                tau[:3] = torch.arange(1, actor.memory_length + 1)
                scores[:3, :long] = 10.
                scores[0, 17] = 0.
                scores[0, long] = 5.
                actor._split_pose(memory)[:3].normal_()
                departing = cache[0, :, long].clone()
                reference = state.clone()
                storage = state.data_ptr()
                for tick, ids in enumerate(([0, 1, 2, 3], [], [0, 2], [1], [0, 1, 2, 3], [0, 3])):
                    if tick == 3:
                        state[1].zero_()
                        reference[1].zero_()
                    obs = dict(proprio=torch.randn(4, 44), command=torch.randn(4, 5),
                               depth=.25 + torch.rand(4, 42, 72),
                               fresh=torch.tensor([i in ids for i in range(4)]))
                    if sync:
                        obs["depth_age_s"] = torch.rand(4) * .12
                    prior = reference.clone()
                    expected, next_ref, aux = model.act(**obs, state=reference, fresh_ids=ids)
                    self.assertTrue(torch.equal(prior, reference))
                    reference = next_ref
                    actual, state, choice = model.sample_inplace(obs, state, ids)
                    self.assertEqual(storage, state.data_ptr())
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(state, reference, rtol=0, atol=0)
                    self.assertTrue(torch.equal(choice, aux["choice"]))
                    if tick == 0:
                        self.assertEqual(choice.nonzero().tolist(), [[0, 17], [2, 36]])
                        self.assertTrue(torch.equal(cache[0, :, 17], departing))

    def test_inplace_requires_exclusive_rollout(self):
        model = JointStudent()
        actor = model.actor
        state = model.initial(1)[:, :actor.state_dim - actor.odometer_side_state_dim][None]
        token = torch.zeros((1, 1))
        with self.assertRaisesRegex(ValueError, "detached rollout"):
            actor._backbone_step(token, state, inplace_fresh=True)
        with torch.no_grad():
            with self.assertRaisesRegex(ValueError, "detached rollout"):
                actor._backbone_step(token, state, replay_choice=torch.zeros(1), inplace_fresh=True)
            with self.assertRaisesRegex(ValueError, "detached rollout"):
                actor._backbone_step(token, state.requires_grad_(), inplace_fresh=True)
