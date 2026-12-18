"""mjlab train/play interface for TGI and the optional toy collision model."""

from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from t1.warmup import TrainingPhases, Warmup
from t1.domain import pack_checkpoint, write_manifest


def add_toy_risk_option(parser):
    from t1.toy_risk import RISK_MODES

    parser.add_argument(
        "--toy-risk", choices=RISK_MODES, default="off",
        help="With trot-clearance, shadow fits collision risk only and expected also adjusts imagined returns.",
    )


def check_toy_risk(mode, reward_profile, limit_n, checkpoint):
    """Validate the training experiment without restricting inference checkpoints."""
    from t1.task import TROT_CLEARANCE

    active = mode != "off"
    if active and reward_profile != TROT_CLEARANCE:
        raise ValueError(f"--toy-risk {mode} requires --reward-profile {TROT_CLEARANCE}")
    if checkpoint is None:
        return
    if checkpoint.get("record", {}).get("toy_risk", "off") != mode:
        raise ValueError("Resume requires the original --toy-risk mode")
    if ("toy_risk" in checkpoint["learner"]) != active:
        raise ValueError("Checkpoint risk head does not match --toy-risk")
    if active and checkpoint.get("toy_limit_n") != limit_n:
        raise ValueError("The risk model requires the original --limit-n for its collision labels")


class TgiRunner:
    def __init__(self, env, agent_cfg, log_dir=None, device="cpu"):
        self.env, self.cfg = env, agent_cfg
        # A caller may have constructed an RSL wrapper with a legacy unit clip.
        # LegAction applies the physical limits after IK and residual composition.
        if getattr(env, "clip_actions", None) is not None:
            env.clip_actions = None
        self.legs = env.unwrapped.action_manager.get_term("legs")
        self.agent = self.legs.agent
        self.out = Path(log_dir) if log_dir is not None else None
        self.warmup = Warmup(**self.cfg.get("warmup", {}))
        self.iteration = 0
        self._pending_resume = None
        if torch.device(device).type != self.agent.device.type:
            raise ValueError("Runner and simulation must share a device")

    def add_git_repo_to_log(self, path):
        # mjlab calls this even for a source ZIP. Checkpoints use t1.train.source_hash.
        pass

    def load(self, path, **kwargs):
        from t1.train import load

        ck = load(path)
        if ck.get("waypoint_mode", "straight") != self.legs.cfg.waypoint_mode:
            print("Waypoint mode differs from checkpoint. Using the configured evaluation mode.")
        self.load_checkpoint(ck)
        # mjlab uses load() for inference too. Defer training-only checks and
        # retain metadata only, not the full model and optimizer tensors.
        self._pending_resume = dict(
            record=ck.get("record", {}), learner=set(ck["learner"]), toy_limit_n=ck.get("toy_limit_n")
        )

    def load_checkpoint(self, ck):
        """Reuse the exact snapshot validated by the fixed-course trainer."""
        if ck["wheel_kd"] != self.legs.kd or ck["hidden"] not in (128, 1024):
            raise ValueError("Registered task requires kd=0.5 and 128 or 1024 hidden units")
        for key in ("frequency", "duty", "speed", "lift"):
            if ck["task"][key] != self.legs.settings[key]:
                raise ValueError(f"Incompatible gait setting: {key}")
        self._resume_waypoint_mode = ck.get("waypoint_mode", "straight")
        self.agent.load_state_dict(ck["learner"])
        self._pending_resume = None
        self.iteration = ck["iteration"]
        self.warmup = Warmup.resolve(None, ck)
        print(
            f"TGI iteration {self.iteration}, trained with {ck['task']['toys']} toys, "
            f"active course {self.legs.settings['toys']} toys"
        )

    def get_inference_policy(self, device=None):
        @torch.no_grad()
        def policy(obs):
            # World IK needs the current pose and the committed swing snapshot.
            term = self.legs
            return self.agent.act(term.policy_state(), term.prev, term.phase, term.held, route=term.route, remaining=term.remaining)

        return policy

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        from t1.gait_cost import TrainingSchedule
        from t1.train import save, source_hash, stack, statistics

        active = self.legs.cfg.waypoint_mode
        if getattr(self, "_resume_waypoint_mode", active) != active:
            raise ValueError("Resume requires the original waypoint mode")
        if self.out is None:
            raise ValueError("Training requires a log directory")
        term = self.legs
        if self._pending_resume is not None:
            check_toy_risk(self.agent.toy_risk_mode, term.task.reward_profile, term.cfg.limit_n, self._pending_resume)
        if not self.agent.wheel_wm_available:
            raise ValueError("Legacy WM is inference-only. Transfer with tools.strict_timed --init-from.")
        phases = TrainingPhases(self.warmup)
        self.out.mkdir(parents=True, exist_ok=True)
        self.env.reset()
        write_manifest(self.out, self.env.unwrapped, term.cfg.dr_profile, term.settings["seed"], term.settings["toys"])
        digest = source_hash()
        device = self.agent.device
        for index in range(num_learning_iterations):
            next_it = self.iteration + 1
            reset = self.iteration == self.warmup.wm_only_iters and index > 0
            if reset:
                self.env.reset()
            prefill = phases.begin(self.agent, next_it, reset=reset)
            term.task.schedule = TrainingSchedule.for_update(max(1, self.warmup.policy_iteration(next_it)))
            begin = time.monotonic()
            rows, infos = [], []
            for _ in range(self.cfg["num_steps_per_env"] + prefill):
                action = self.agent.act(
                    term.policy_state(), term.prev, term.phase, term.held, route=term.route, remaining=term.remaining, noise_std=.10 if phases.warming else .075,
                )
                self.env.step(action)
                rows.append(term.transition)
                infos.append(term.info)
            batch = stack(rows)
            info = stack(infos)
            metrics = statistics(term.task, batch, info)
            if term.cfg.limit_n is not None:
                metrics.update(
                    toy_limit_n=term.cfg.limit_n,
                    toy_terminations=int(info["toy_termination"].sum()),
                    max_toy_force_n=float(info["peak_toy_force_n"].max()),
                )
            losses = phases.update(self.agent, batch)
            self.iteration += 1
            record = dict(
                iteration=self.iteration,
                steps=term.n * len(rows),
                source=digest,
                elapsed_s=round(time.monotonic() - begin, 3),
                runner="mjlab-manager",
                dr_profile=term.cfg.dr_profile, waypoint_mode=term.cfg.waypoint_mode,
                reward_profile=term.task.reward_profile,
                toy_risk=self.agent.toy_risk_mode,
                **metrics,
                **losses,
            )
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            with (self.out / "metrics.jsonl").open("a") as f:
                f.write(line + "\n")
            if (
                self.iteration % self.cfg["save_interval"] == 0
                or index + 1 == num_learning_iterations
            ):
                save(
                    self.out,
                    dict(
                        **pack_checkpoint(term.cfg.dr_profile),
                        waypoint_mode=term.cfg.waypoint_mode,
                        format="qyro_t1_tgi_v1",
                        task=term.settings,
                        toy_limit_n=term.cfg.limit_n,
                        learner=self.agent.state_dict(), warmup=asdict(self.warmup),
                        hidden=1024,
                        iteration=self.iteration,
                        wheel_kd=term.kd,
                        rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device)
                        if device.type == "cuda"
                        else None,
                        source=digest,
                        record=record,
                    ),
                )
