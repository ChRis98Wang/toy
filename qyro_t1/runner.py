"""mjlab train/play interface for the four-network TGI learner."""

import json
from dataclasses import asdict
from pathlib import Path
import time

import torch

from t1.domain import pack_checkpoint, write_manifest
from t1.warmup import TrainingPhases, Warmup
from t1.gait import gait_key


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
        self.iteration = 0
        self.warmup = Warmup(**self.cfg.get("warmup", {}))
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
        if ck.get("continue_on_contact", False) != self.legs.cfg.continue_on_contact:
            raise ValueError("Checkpoint contact mode differs from the training task")
        if ck["wheel_kd"] != self.legs.kd or ck["hidden"] not in (128, 1024):
            raise ValueError("Registered task requires kd=0.5 and a supported WM width")
        if gait_key(ck["task"]) != gait_key(self.legs.settings):
            raise ValueError("Incompatible checkpoint gait settings")
        self._resume_waypoint_mode = ck.get("waypoint_mode", "straight")
        self.agent.load_state_dict(ck["learner"])
        self.iteration = ck["iteration"]
        self.warmup = Warmup(**ck["warmup"]) if "warmup" in ck else Warmup(0, 0, 0)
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
        self.out.mkdir(parents=True, exist_ok=True)
        if not self.agent.wm_available:
            raise ValueError("Legacy WM is evaluation-only. Use tools.strict_timed --init-from.")
        phases = TrainingPhases(self.warmup)
        self.env.reset()
        term = self.legs
        write_manifest(self.out, self.env.unwrapped, term.cfg.dr_profile, term.settings["seed"], term.settings["toys"])
        digest = source_hash()
        device = self.agent.device
        for index in range(num_learning_iterations):
            reset = index > 0 and self.iteration == self.warmup.wm_only_iters
            if reset:
                self.env.reset()
            prefill = phases.begin(self.agent, self.iteration + 1, reset=reset)
            term.task.schedule = TrainingSchedule.for_update(max(1, self.warmup.policy_iteration(self.iteration + 1)))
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
            if term.cfg.continue_on_contact and not phases.warming:
                from .episode_log import record_episodes

                summary, _ = record_episodes(
                    self.out, batch, info, iteration=self.iteration + 1, seed=term.settings["seed"],
                    toys=term.settings["toys"], stage="fixed", limit_n=term.cfg.limit_n, gait=term.task.gait.name,
                )
                metrics.update(summary, continue_on_contact=True, contact_cost_scale=term.task.contact_cost_scale)
            losses = phases.update(self.agent, batch)
            self.iteration += 1
            record = dict(
                iteration=self.iteration,
                steps=term.n * len(rows),
                source=digest,
                elapsed_s=round(time.monotonic() - begin, 3),
                runner="mjlab-manager",
                dr_profile=term.cfg.dr_profile, waypoint_mode=term.cfg.waypoint_mode,
                gait=term.settings.get("gait", "trot"),
                reward_profile=term.task.reward_profile,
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
                        continue_on_contact=term.cfg.continue_on_contact,
                        learner=self.agent.state_dict(),
                        hidden=1024,
                        iteration=self.iteration, warmup=asdict(self.warmup),
                        wheel_kd=term.kd,
                        rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device)
                        if device.type == "cuda"
                        else None,
                        source=digest,
                        record=record,
                    ),
                )
