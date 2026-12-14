"""Train a QYRO T1 policy by differentiating through ETH ANYmal imagination."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .eth.foothold import FootholdPredictor, foothold_labels
from .eth.networks import NUM_FEET, NUM_JOINTS, Critic, ImpulseWorldModel, Policy
from .eth.returns import event_return, lambda_returns
from .eth.rotations import yaw_mat
from .task import TROT_CLEARANCE
from .toy_risk import RISK_MODES, ToyRisk, expected_reward


PROPRIO_DIM = 54
POLICY_SCAN_DIM = 100
CRITIC_SCAN_DIM = 50
ERR_FLOOR = (0.003,) * 3 + (0.005,) * 3 + (0.02,) * 3 + (0.05,) * 3 + (0.003,) * NUM_JOINTS + (0.05,) * NUM_JOINTS


class Learner:
    """Fit the world model, foothold predictor and critic, then update the policy with BPTT."""

    def __init__(self, task, device, hidden: int = 128, horizon: int = 4, lr: float = 3e-4):
        if horizon < 1:
            raise ValueError("Imagination horizon must be positive")
        self.task = task
        self.device = torch.device(device)
        self.horizon = horizon
        self.gamma, self.lam = 0.98, 0.9
        self.wm_window = 3
        self.wm_batch = 256
        self.policy_batch = 256
        self.wm = ImpulseWorldModel(task.wm_dim, (hidden,) * 3, task.joint_mask).to(self.device)
        self.fpm = FootholdPredictor(PROPRIO_DIM, (hidden,) * 2).to(self.device)
        self.policy = Policy(PROPRIO_DIM, POLICY_SCAN_DIM, (hidden,) * 2).to(self.device)
        self.critic = Critic(PROPRIO_DIM + CRITIC_SCAN_DIM + NUM_FEET, (hidden,) * 2).to(self.device)
        self.models = {"wm": self.wm, "fpm": self.fpm, "policy": self.policy, "critic": self.critic}
        self.optimizers = {name: torch.optim.Adam(model.parameters(), lr=lr) for name, model in self.models.items()}
        self.error_floor = torch.tensor(ERR_FLOOR, device=self.device)

        self.toy_risk_mode = "off"

    def _add_risk_head(self):
        if "toy_risk" not in self.models:
            head = ToyRisk().to(self.device)
            self.models["toy_risk"] = head
            self.optimizers["toy_risk"] = torch.optim.Adam(head.parameters(), lr=0.01)

    def configure_toy_risk(self, mode):
        if mode not in RISK_MODES:
            raise ValueError(f"Unknown toy risk mode: {mode}")
        if mode != "off":
            if self.task.reward_profile != TROT_CLEARANCE:
                raise ValueError("Toy risk requires trot-clearance")
            self._add_risk_head()
        else:
            self.models.pop("toy_risk", None)
            self.optimizers.pop("toy_risk", None)
        self.toy_risk_mode = mode

    def _step(self, name, loss):
        opt = self.optimizers[name]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.models[name].parameters(), 1.0)
        if torch.isfinite(grad):
            opt.step()
        return grad.detach()

    def _scan(self, S, obs):
        # ETH detaches the predicted scan centers while retaining the terrain lookup gradients.
        local = self.fpm(obs).detach()
        heading = yaw_mat(S[1])[..., :2, :2]
        return self.task.scan(S, local @ heading.transpose(-1, -2))

    def _critic_features(self, S, previous, phase, contact):
        obs = self.task.proprio(S, previous, phase)
        return torch.cat((obs, self.task.critic_scan(S), contact), dim=-1)

    @torch.no_grad()
    def act(self, S, prev_action, phase):
        obs = self.task.proprio(S, prev_action, phase)
        return self.policy(obs, self._scan(S, obs))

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
                self.task.feet(S), self.task.feet(S1), S[1], batch["contact"], batch["next_contact"], batch["done"],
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

    def _fit_risk(self, batch):
        if "toy_gaps" not in batch or "toy_termination" not in batch:
            raise ValueError("Toy risk requires strict contact labels and swept gaps")
        head = self.models["toy_risk"]
        labels = batch["toy_termination"]
        gaps = batch["toy_gaps"]
        if labels.shape != batch["done"].shape or gaps.shape != (*labels.shape, 3):
            raise ValueError("Expected one contact label and three gaps per transition")
        # Report pre-update probabilities on the natural, unbalanced sample.
        # Empty scenes have exactly zero hazard and provide no fit data.
        if self.task.toys:
            logits = head(gaps)
            loss = F.binary_cross_entropy_with_logits(logits, labels.float())
            predicted = logits.detach().sigmoid()
            self._step("toy_risk", loss)
            hits = labels.long().sum()
            head.positives.add_(hits)
            head.negatives.add_(labels.numel() - hits)
        else:
            predicted = torch.zeros_like(labels, dtype=torch.float32)
            loss = predicted.new_zeros(())
        return dict(
            risk_bce=loss.detach(), risk_brier=(predicted - labels.float()).square().mean(),
            real_toy_rate=labels.float().mean(), predicted_toy_rate=predicted.mean(),
            risk_positives=head.positives.float(), risk_negatives=head.negatives.float(),
        )

    def _imagine(self, batch):
        T, N = batch["done"].shape
        idx = torch.randperm(T * N, device=self.device)[:self.policy_batch]
        time, env = idx // N, idx % N
        S = tuple(x[time, env] for x in batch["s"])
        prev, phase, contact = (batch[key][time, env] for key in ("prev_action", "phase", "contact"))
        features = [self._critic_features(S, prev, phase, contact)]
        rewards, dones, events, hazards = [], [], [], []
        use_risk = self.toy_risk_mode == "expected" and bool(self.task.toys)
        if use_risk:
            head = self.models["toy_risk"]
            mix = head.mix()
        for _ in range(self.horizon):
            obs = self.task.proprio(S, prev, phase)
            action = self.policy(obs, self._scan(S, obs))
            terrain, geo = self.task.wm_inputs(S)
            S1, logits, _, _ = self.wm.step_full(S, terrain, action, prev, phase, geo)
            next_contact = logits.sigmoid()
            reward, done, event, info = self.task.reward(
                S, S1, action, prev, phase, contact, next_contact, return_toy_gaps=use_risk,
            )
            if use_risk:
                # Freeze head weights, not the path through geometry to the action.
                h = mix * head(info["toy_gaps"]).sigmoid()
                reward = expected_reward(reward, info, h)
                hazards.append(h)
            S, prev, phase, contact = S1, action, self.task.advance(phase), next_contact
            features.append(self._critic_features(S, prev, phase, contact))
            rewards.append(reward)
            dones.append(done)
            events.append(event)
        X = torch.stack(features)
        rewards, dones, events = torch.stack(rewards), torch.stack(dones), torch.stack(events)
        values = self.critic(X[1:])
        hazard = torch.stack(hazards) if use_risk else None
        objective = event_return(rewards, dones, events, values, self.gamma, hazard=hazard)
        target = lambda_returns(rewards, dones, values, self.gamma, self.lam, hazard=hazard)
        alive = torch.cat((torch.ones_like(dones[:1]), (~dones[:-1]).cumprod(0).bool()), dim=0)
        metrics = dict(imagined_return=objective.mean().detach(),
                       imagined_reward=(rewards.detach() * alive).sum() / alive.sum(),
                       imagined_done_share=(dones & alive).sum() / alive.sum(),
                       imagined_event_share=(events & alive).sum() / alive.sum())
        if hazard is not None:
            # Weight the imagined critic by survival to the START of each step.
            h = hazard.detach()
            alive = alive * torch.cat((torch.ones_like(h[:1]), (1.0 - h[:-1]).cumprod(0)))
            metrics.update(risk_mix=mix, imagined_hazard=(h * alive).sum() / alive.sum())
        elif self.toy_risk_mode == "expected":
            metrics.update(risk_mix=rewards.new_zeros(()), imagined_hazard=rewards.new_zeros(()))
        return -objective.mean(), X[:-1].detach(), target, alive, metrics

    def _update_policy_and_critic(self, batch):
        task, critic = self.task, self.critic
        with torch.no_grad():
            X = self._critic_features(batch["s"], batch["prev_action"], batch["phase"], batch["contact"])
            X1 = self._critic_features(batch["next_s"], batch["action"], task.advance(batch["phase"]), batch["next_contact"])
            critic.norm.update(X)
            values = critic(X1)
            real_target = lambda_returns(batch["reward"], batch["done"], values, self.gamma, self.lam)
        frozen = (self.wm, critic, self.fpm)
        if self.toy_risk_mode == "expected":
            frozen += (self.models["toy_risk"],)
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
        if self.toy_risk_mode == "off" and "toy_risk" in self.models:
            # A risk checkpoint may have been loaded for inference by a legacy runner.
            raise ValueError("Resume a toy-risk checkpoint with its original strict --toy-risk mode")
        if batch["done"].numel() == 0:
            raise ValueError("The learner requires at least one transition")
        batch = {key: tuple(x.detach() for x in value) if isinstance(value, tuple) else value.detach()
                 for key, value in batch.items()}
        # Contacts arrive either as boolean flags or floating-point indicators.
        batch["contact"] = batch["contact"].float()
        batch["next_contact"] = batch["next_contact"].float()
        stats = self._fit_risk(batch) if self.toy_risk_mode != "off" else {}
        stats.update(self._update_world_model(batch))
        with torch.no_grad():
            obs = self.task.proprio(batch["s"], batch["prev_action"], batch["phase"])
        stats.update(self._update_footholds(batch, obs))
        with torch.no_grad():
            self.policy.obs_norm.update(obs)
            self.policy.extra_norm.update(self._scan(batch["s"], obs))
        stats.update(self._update_policy_and_critic(batch))
        return dict(zip(stats, torch.stack(tuple(stats.values())).tolist()))

    def state_dict(self):
        state = {name: model.state_dict() for name, model in self.models.items()}
        state["optimizers"] = {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()}
        return state

    def load_state_dict(self, state):
        # Evaluation can inspect a trained head without turning on training logic.
        if "toy_risk" in state:
            self._add_risk_head()
        elif self.toy_risk_mode != "off":
            raise ValueError("Active toy risk requires a matching risk checkpoint")
        else:
            self.configure_toy_risk("off")
        for name, model in self.models.items():
            model.load_state_dict(state[name])
            self.optimizers[name].load_state_dict(state["optimizers"][name])
