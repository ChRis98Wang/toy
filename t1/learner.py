"""Train a QYRO T1 policy by differentiating through ETH ANYmal imagination."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from . import plan as planning
from . import robot
from .contact_cost import body_gaps, imagined_cost
from .sim import DT
from .eth.foothold import FootholdPredictor, foothold_labels
from .eth.networks import NUM_FEET, NUM_JOINTS, Critic, ImpulseWorldModel, Policy
from .eth.returns import event_return, lambda_returns
from .eth.rotations import yaw_mat


PROPRIO_DIM = 54
HORIZON = 32
HEIGHT_DIM = 100
POLICY_SCAN_DIM = HEIGHT_DIM + 2 * 8  # patch heights, predicted XY, safe minus predicted XY
CRITIC_SCAN_DIM = 50
ERR_FLOOR = (0.003,) * 3 + (0.005,) * 3 + (0.02,) * 3 + (0.05,) * 3 + (0.003,) * NUM_JOINTS + (0.05,) * NUM_JOINTS


class Learner:
    """Fit the world model, foothold predictor and critic, then update the policy with BPTT."""

    def __init__(self, task, device, hidden: int = 1024, horizon: int = HORIZON, lr: float = 3e-4):
        if horizon != HORIZON:
            raise ValueError("T1 requires exactly 32 imagination steps")
        self.task = task
        self.device = torch.device(device)
        self.horizon = HORIZON
        self.gamma, self.lam = 0.99, 0.95
        self.wm_window = 8
        self.wm_batch = 256
        self.policy_batch = 2048
        self._build(hidden, lr, legacy=False)
        self.error_floor = torch.tensor(ERR_FLOOR, device=self.device)

    def _build(self, hidden, lr, *, legacy):
        self.legacy = legacy
        task = self.task
        self.wm = ImpulseWorldModel(task.wm_dim, (hidden,) * 3, task.joint_mask).to(self.device)
        fpm_hidden = hidden if legacy else 128
        self.fpm = FootholdPredictor(PROPRIO_DIM, (fpm_hidden,) * 2).to(self.device)
        extra = HEIGHT_DIM if legacy else POLICY_SCAN_DIM
        self.policy = Policy(PROPRIO_DIM, extra, (hidden,) * 2 if legacy else (512, 256, 128)).to(self.device)
        critic_dim = PROPRIO_DIM + CRITIC_SCAN_DIM + NUM_FEET
        if not legacy:
            critic_dim += POLICY_SCAN_DIM + 3
        self.critic = Critic(critic_dim, (hidden,) * 2 if legacy else (512, 256)).to(self.device)
        self.models = {"wm": self.wm, "fpm": self.fpm, "policy": self.policy, "critic": self.critic}
        self.optimizers = {name: torch.optim.Adam(model.parameters(), lr=lr) for name, model in self.models.items()}

    def _step(self, name, loss):
        opt = self.optimizers[name]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.models[name].parameters(), 1.0)
        if torch.isfinite(grad):
            opt.step()
        return grad.detach()

    def _plan(self, batch, prefix="plan_"):
        """Reconstruct one decision snapshot without reading future rollout rows."""
        if self.task.variant != "B":
            return None
        plan = {k.removeprefix(prefix): v for k, v in batch.items() if k.startswith(prefix)}
        if not plan:
            raise ValueError(f"Variant B requires stored {prefix}* tensors")
        return plan

    @staticmethod
    def _locked(plan):
        return plan["goal_w"][..., :2], plan["valid"]

    def _scan(self, S, obs, plan=None, *, feet=None, choice=None):
        variant = self.task.variant
        if variant == "B" and (plan is None or self.legacy):
            raise ValueError("Variant B requires a decision plan and 170D policy")
        # ETH detaches the predicted scan centers while retaining the terrain lookup gradients.
        local = self.fpm(obs).detach()
        heading = yaw_mat(S[1])[..., :2, :2]
        offsets = local @ heading.transpose(-1, -2)
        if variant == "A":
            heights = self.task.scan(S, offsets)
        else:
            # During BPTT this must be the attached FK, including its pose gradients.
            if feet is None:
                feet = self.task.feet(S)
            heights = self.task.scan(S, offsets, feet=feet)
        if self.legacy:
            return heights
        # FPM predicts displacement from each sole. Express both sets of XY
        # in the same yaw-local base frame, keeping the patch centers unchanged.
        p, R = S[:2]
        world = (self.task.feet(S) if feet is None else feet)[..., :2] + offsets
        predicted = (world - p[..., None, :2]) @ heading
        if variant == "A":
            # Keep the original independent, bounded search for the baseline.
            parts = [self.task.safe_target(pos, rot) for pos, rot in zip(
                p.reshape(-1, 3).split(2048), R.reshape(-1, 3, 3).split(2048)
            )]
            targets, masks = zip(*parts)
            target = torch.cat(targets).reshape_as(world)
            valid = torch.cat(masks).reshape(world.shape[:-1])
        elif variant == "B":
            # Active goals are world-fixed. Recompute their local coordinates at S.
            target, valid = self.task.preview(p, R, locked=self._locked(plan))
        else:
            target, valid = self.task.preview(p, R) if choice is None else choice
        delta = (torch.where(valid[..., None], target, world) - world) @ heading
        return torch.cat((heights, predicted.flatten(-2), delta.flatten(-2)), -1)

    def _critic_features(self, S, previous, phase, contact, scan=None, *, end_gaps=None):
        obs = self.task.proprio(S, previous, phase)
        parts = [obs, self.task.critic_scan(S), contact]
        if not self.legacy:
            parts.append(self._scan(S, obs) if scan is None else scan)
            # Closest forefoot, front shank and other body clearances (metres).
            if end_gaps is not None:
                # The critic sees current distances, never the path minima.
                gaps = end_gaps
            elif self.task.toy_field is None:
                gaps = obs.new_full((*obs.shape[:-1], 3), 0.2)
            else:
                _, probes, radii = robot.toy_probes(S[0], S[1], S[4], whole_body=True)
                # A query inspects 121 columns per probe. Avoid materializing
                # every neighbourhood in a 512 x 40 rollout at the same time.
                chunks = probes.reshape(-1, probes.shape[-2], 3).split(1024)
                gap = torch.cat([self.task.toy_field.query(x) for x in chunks])
                gap = gap.reshape(probes.shape[:-1]) - radii
                gaps = torch.stack([x.amin(-1) for x in (gap[..., :2], gap[..., 2:6], gap[..., 6:])], -1)
            parts.append(gaps.clamp(-0.2, 0.2))
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def act(self, S, prev_action, phase, plan=None):
        obs = self.task.proprio(S, prev_action, phase)
        return self.policy(obs, self._scan(S, obs, plan))

    def _update_world_model(self, batch):
        wm = self.wm
        T, N = batch["done"].shape
        idx = torch.randperm(T * N, device=self.device)[:self.wm_batch]
        time, env = idx // N, idx % N
        S = tuple(x[time, env] for x in batch["s"])
        terrain, geo = self.task.wm_inputs(S)
        with torch.no_grad():
            successors = tuple(x[time, env] for x in batch["next_s"])
            wm.in_norm.update(wm.inputs(S, terrain, batch["action"][time, env], batch["prev_action"][time, env], batch["phase"][time, env]))
            wm.out_norm.update(wm.targets(S, successors))
        scale = torch.maximum(wm.out_norm.std(), self.error_floor)
        valid = torch.ones_like(time, dtype=torch.bool)
        stats = []
        count = torch.zeros((), device=self.device)
        for offset in range(min(self.wm_window, T)):
            step = (time + offset).clamp(max=T - 1)
            valid = valid & (time + offset < T)
            a, prev, phase = (batch[key][step, env] for key in ("action", "prev_action", "phase"))
            if offset:
                terrain, geo = self.task.wm_inputs(S)
            S, logits, force, load = wm.step_full(S, terrain, a, prev, phase, geo)
            successors = tuple(x[step, env] for x in batch["next_s"])
            target_force = batch["forces"][step, env]
            target_load = (target_force.norm(dim=-1) > 1.0).to(force.dtype)
            dyn = (wm.targets(successors, S) / scale).square().mean(-1)
            force_loss = ((force - target_force) / wm.F0).square().sum(-1).mean(-1)
            load_loss = F.binary_cross_entropy(load.clamp(1e-5, 1.0 - 1e-5), target_load, reduction="none").mean(-1)
            contact_acc = ((logits > 0) == (batch["next_contact"][step, env] > 0.5)).float().mean(-1)
            force_err = (force - target_force).norm(dim=-1).mean(-1)
            stats.append((torch.stack((dyn, force_loss, load_loss, contact_acc, force_err)) * valid).sum(-1))
            count += valid.sum()
            valid = valid & ~batch["done"][step, env]
            # Keep invalid windows at the recorded state, preventing unbounded extrapolation across a reset.
            S = tuple(torch.where(valid.view(-1, *([1] * (x.ndim - 1))), x, y) for x, y in zip(S, successors))
        dyn, force_loss, load_loss, contact_acc, force_err = torch.stack(stats).sum(0) / count
        loss = dyn + force_loss + load_loss
        self._step("wm", loss)
        return dict(wm_loss=loss.detach(), wm_dyn=dyn.detach(), wm_force=force_loss.detach(), wm_load=load_loss.detach(),
                    contact_accuracy=contact_acc.detach(), force_error_n=force_err.detach())

    def _update_footholds(self, batch, obs):
        with torch.no_grad():
            S, S1 = batch["s"], batch["next_s"]
            label, valid = foothold_labels(
                self.task.feet(S), self.task.feet(S1), S[1],
                batch.get("ground", batch["contact"]), batch.get("next_ground", batch["next_contact"]), batch["done"],
            )
            mask = valid.any(dim=-1)
            states = obs[mask]
            self.fpm.norm.update(states)
        if states.shape[0] == 0:
            zero = obs.new_zeros(())
            return dict(fpm_loss=zero, fpm_xy_error_m=zero, fpm_label_share=zero)
        valid = valid[mask]
        error = self.fpm(states) - label[mask]
        huber = F.huber_loss(error, torch.zeros_like(error), reduction="none", delta=0.01).mean(-1)
        loss = (huber * valid).sum() / valid.sum()
        self._step("fpm", loss)
        return dict(fpm_loss=loss.detach(), fpm_xy_error_m=(error.detach().norm(dim=-1) * valid).sum() / valid.sum(),
                    fpm_label_share=valid.sum() / label[..., 0].numel())

    def _imagine(self, batch):
        T, N = batch["done"].shape
        # Keep the imagination batch fixed even on small pilot rollouts.
        if T * N < self.policy_batch:
            idx = torch.randint(T * N, (self.policy_batch,), device=self.device)
        else:
            idx = torch.randperm(T * N, device=self.device)[:self.policy_batch]
        time, env = idx // N, idx % N
        S = tuple(x[time, env] for x in batch["s"])
        prev, phase, contact = (batch[key][time, env] for key in ("prev_action", "phase", "contact"))
        # A mid-swing start inherits the exact decision plan used by the solver.
        # No later real state, label or plan is used inside the imagined rollout.
        plan = self._plan(batch)
        if plan is not None:
            plan = planning.index(plan, time, env)
        scan = self._scan(S, self.task.proprio(S, prev, phase), plan)
        features = [self._critic_features(S, prev, phase, contact, scan)]
        rewards, dones, events = [], [], []
        use_cost = self.task.contact_cost_scale > 0 and self.task.toy_field is not None
        previous_occupancy = 0.0
        costs = []
        reuse = self.task.variant != "A"
        for _ in range(self.horizon):
            obs = self.task.proprio(S, prev, phase)
            action = self.policy(obs, scan)
            terrain, geo = self.task.wm_inputs(S)
            S1, logits, force, _ = self.wm.step_full(S, terrain, action, prev, phase, geo)
            next_contact = logits.sigmoid()
            next_phase = self.task.advance(phase)
            options = {"return_cache": True} if reuse else {}
            if plan is not None:
                # Prepare the *next* decision to detect a blocked target. These
                # functions are pure: this step is still scored against the old plan.
                with torch.no_grad():
                    after, landing = planning.settle(plan, next_contact, dt=DT)
                    next_plan = planning.prepare(self.task, S1, next_phase, after)
                    fall, outside, goal = self.task.terminal(S1)
                    blocked = next_plan["blocked"].any(-1) & ~(fall | outside | goal)
                options["external_failure"] = blocked
                # Gate by prior state, not by a hard threshold on the new WM output.
                # task.reward keeps the differentiable positive contact increment.
                options["locked"] = self._locked(plan)
                options["score_mask"] = (plan["valid"] & plan["was_airborne"] &
                                         ~plan["scored"] & ~landing["missed"])
            reward, done, event, info = self.task.reward(
                S, S1, action, prev, phase, contact, next_contact, sweep=use_cost,
                **options,
            )
            if use_cost:
                cost, previous_occupancy = imagined_cost(
                    body_gaps(info["probe_gaps"]), force, previous_occupancy, DT,
                )
                cost = self.task.contact_cost_scale * cost
                reward = reward - cost
                costs.append(cost.detach())
            S, prev, phase, contact = S1, action, next_phase, next_contact
            if plan is not None:
                # Charge the failed next plan once, without a fictitious action.
                reward = reward - 8.0 * blocked.float()
                done = done | blocked
                plan = next_plan
            scan = self._scan(S, self.task.proprio(S, prev, phase), plan,
                              feet=info.get("feet"), choice=info.get("choice"))
            features.append(self._critic_features(S, prev, phase, contact, scan,
                                                  end_gaps=info.get("end_gaps")))
            rewards.append(reward)
            dones.append(done)
            events.append(event)
        X = torch.stack(features)
        rewards, dones, events = torch.stack(rewards), torch.stack(dones), torch.stack(events)
        values = self.critic(X[1:])
        objective = event_return(rewards, dones, events, values, self.gamma)
        target = lambda_returns(rewards, dones, values, self.gamma, self.lam)
        alive = torch.cat((torch.ones_like(dones[:1]), (~dones[:-1]).cumprod(0).bool()), dim=0)
        metrics = dict(bptt_steps=rewards.new_tensor(len(dones)),
                       imagination_batch=rewards.new_tensor(len(idx)),
                       wm_window=rewards.new_tensor(self.wm_window),
                       imagined_return=objective.mean().detach(),
                       imagined_reward=(rewards.detach() * alive).sum() / alive.sum(),
                       imagined_done_share=(dones & alive).sum() / alive.sum(),
                       imagined_event_share=(events & alive).sum() / alive.sum())
        if self.task.contact_cost_scale > 0:
            metrics["imagined_toy_cost"] = (
                (torch.stack(costs) * alive).sum() / alive.sum() if costs else rewards.new_zeros(())
            )
        return -objective.mean(), X[:-1].detach(), target, alive, metrics

    def _update_policy_and_critic(self, batch):
        task, critic = self.task, self.critic
        with torch.no_grad():
            X = self._critic_features(batch["s"], batch["prev_action"], batch["phase"],
                                      batch["contact"], batch.get("_scan"))
            phase1 = task.advance(batch["phase"])
            scan1 = None
            if task.variant == "B":
                obs1 = task.proprio(batch["next_s"], batch["action"], phase1)
                scan1 = self._scan(batch["next_s"], obs1, self._plan(batch, "next_plan_"))
            X1 = self._critic_features(batch["next_s"], batch["action"], phase1,
                                       batch["next_contact"], scan1)
            critic.norm.update(X)
            values = critic(X1)
            real_target = lambda_returns(batch["reward"], batch["done"], values, self.gamma, self.lam)
        frozen = (self.wm, critic, self.fpm)
        for module in frozen:
            module.requires_grad_(False)
        try:
            policy_loss, imag_X, imag_target, alive, stats = self._imagine(batch)
            stats["policy_grad"] = self._step("policy", policy_loss)
        finally:
            for module in frozen:
                module.requires_grad_(True)

        real_loss = F.mse_loss(critic(X), real_target)
        imag_error = (critic(imag_X) - imag_target).square()
        imag_loss = (imag_error * alive).sum() / alive.sum()
        critic_loss = 0.5 * (real_loss + imag_loss)
        self._step("critic", critic_loss)
        return dict(**stats, policy_loss=policy_loss.detach(), critic_loss=critic_loss.detach())

    def update(self, batch) -> dict[str, float]:
        """Update from time-major real transitions whose successors precede simulator resets."""
        if self.legacy:
            raise ValueError("154D checkpoints are evaluation-only. Start a fresh 170D training run.")
        if batch["done"].numel() == 0:
            raise ValueError("The learner requires at least one transition")
        batch = {key: tuple(x.detach() for x in value) if isinstance(value, tuple) else value.detach()
                 for key, value in batch.items()}
        # Contacts arrive either as boolean flags or floating-point indicators.
        batch["contact"] = batch["contact"].float()
        batch["next_contact"] = batch["next_contact"].float()
        stats = self._update_world_model(batch)
        with torch.no_grad():
            obs = self.task.proprio(batch["s"], batch["prev_action"], batch["phase"])
        stats.update(self._update_footholds(batch, obs))
        with torch.no_grad():
            self.policy.obs_norm.update(obs)
            scan = self._scan(batch["s"], obs, self._plan(batch))
            self.policy.extra_norm.update(scan)
            if self.task.variant != "A":
                # Local to this detached real batch, after the FPM update. The
                # critic and IK teacher may share it, never the BPTT successors.
                batch["_scan"] = scan
        stats.update(self._update_policy_and_critic(batch))
        return dict(zip(stats, torch.stack(tuple(stats.values())).tolist()))

    def state_dict(self):
        state = {name: model.state_dict() for name, model in self.models.items()}
        state["optimizers"] = {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()}
        return state

    def load_state_dict(self, state):
        legacy = state["policy"]["extra_norm.mean"].numel() == HEIGHT_DIM
        if legacy != self.legacy:
            self._build(state["wm"]["net.0.weight"].shape[0], 3e-4, legacy=legacy)
        for name, model in self.models.items():
            model.load_state_dict(state[name])
            self.optimizers[name].load_state_dict(state["optimizers"][name])
