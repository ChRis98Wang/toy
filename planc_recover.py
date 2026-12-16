#!/usr/bin/env python3
"""One-process checkpoint audit and guarded PLANC teacher resume for c72a3f1.

Run from the experiment/planc-ppo repository root using the Isaac Lab Python.
Read-only by default. --run starts a diagnostic continuation in a new directory.
No edits to the original run, project sources or installed rsl_rl package.
"""
import argparse
import hashlib
import json
import math
import pickle
import sys
import tempfile
from pathlib import Path

import torch


def tensors(obj, path=""):
    if torch.is_tensor(obj):
        if obj.is_floating_point():
            yield path, obj
    elif isinstance(obj, (tuple, list, dict)):
        for k, v in (obj.items() if isinstance(obj, dict) else enumerate(obj)):
            yield from tensors(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise FloatingPointError(f"{path} = {obj}")


def check(where, entries, axes="index"):
    """One host check per device in the healthy case. Report exact indices on failure."""
    groups = {}
    for key, t in entries:
        if t is not None and t.is_floating_point():
            groups.setdefault(t.device, []).append((key, t.detach()))
    for group in groups.values():
        flags = torch.stack([torch.isfinite(t).all() for _, t in group])
        if not bool(flags.all()):
            msgs = []
            for (k, t), safe in zip(group, flags.tolist()):
                if not safe:
                    bad = ~torch.isfinite(t)
                    first = bad.nonzero()[0].tolist()
                    msgs.append(f"{k} {axes}={first} bad={int(bad.sum())}/{t.numel()}")
            raise FloatingPointError(f"{where}: " + " | ".join(msgs))


def validate(state, path):
    if (not isinstance(state, dict) or state.get("format") != "qyro.t1.planc-ppo.500hz.v1" or
            state.get("stage") != "teacher" or state.get("domain") != "isaaclab" or
            state.get("key") != "teacher" or state.get("dims") != {"teacher": 187, "critic": 187}):
        raise ValueError(f"{path}: expected c72a3f1 Isaac Lab teacher latest.pt")
    for k in ("actor", "critic", "optimizer"):
        if not state.get(k):
            raise ValueError(f"{path}: missing {k}")
    adam = state["optimizer"]
    if not adam.get("state") or not adam.get("param_groups"):
        raise ValueError(f"{path}: missing Adam state or parameter groups")
    for group in adam["param_groups"]:
        if not group.get("params") or "lr" not in group:
            raise ValueError(f"{path}: invalid Adam parameter group")
        for param in group["params"]:
            if not {"step", "exp_avg", "exp_avg_sq"} <= adam["state"].get(param, {}).keys():
                raise ValueError(f"{path}: missing Adam moments for parameter {param}")
    check(f"checkpoint {path}", tensors(state))
    for k, t in tensors(state):
        if k.endswith(("._var", "._std", ".exp_avg_sq", ".max_exp_avg_sq")) and (t < 0).any():
            raise FloatingPointError(f"{path}: negative variance or second moment in {k}")
    logs = state["actor"]["distribution.log_std_param"]
    if tuple(logs.shape) != (12,):
        raise ValueError("Unexpected actor distribution")
    return logs


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def discover(root, iteration=538, num_envs=2048):
    """Use a unique rollout signature. Never select a run by directory mtime."""
    matches = []
    for p in root.glob("*/metrics.jsonl"):
        try:
            with p.open("rb") as f:
                f.seek(max(0, p.stat().st_size - 16384))
                row = json.loads(f.read().strip().splitlines()[-1])
            if (row.get("stage"), row.get("iteration"), row.get("num_envs"),
                    row.get("steps_per_env")) == ("teacher", iteration, num_envs, 24):
                matches.append(p.parent)
        except (OSError, ValueError, IndexError, AttributeError):
            continue
    if len(matches) != 1:
        raise SystemExit(f"Expected one teacher run ending at {iteration} with {num_envs} envs, "
                         f"found {matches}. Specify --from-run runs/YOUR_RUN")
    return matches[0]


def select_checkpoint(run, cfg, explicit=None):
    # A fallback must be the exact parent identified by the original experiment manifest.
    parent_hash = cfg["experiment"].get("source_sha256")
    candidate = explicit if explicit else run / "latest.pt"

    def load(path):
        s = torch.load(path, map_location="cpu", weights_only=True)
        logs = validate(s, path)
        if s["asset_sha256"] != cfg.get("asset_sha256"):
            raise ValueError(f"{path}: different robot asset")
        return path, s, logs

    try:
        return load(candidate)
    except (FileNotFoundError, FloatingPointError, EOFError, ValueError, RuntimeError,
            KeyError, pickle.UnpicklingError) as exc:
        if explicit or not parent_hash:
            raise
        print(f"Cannot use {candidate}: {exc}", flush=True)
        for p in sorted(run.parent.glob("*/latest.pt")):
            if p != candidate and digest(p) == parent_hash:
                print("Found exact parent by SHA-256. Falling back to", p, flush=True)
                return load(p)
        raise SystemExit("No verified parent available. Provide --resume PATH to a known good teacher latest.pt.") from exc


def guarded_class(base, args, out):
    """Wrap only this process's learner. Keep RSL-RL rollout, PPO loss and data order."""
    from planc_ppo.rewards import CONFIG

    class Guarded(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if self.stage != "teacher":
                raise ValueError("Teacher recovery only")
            self.lr = self.algo.learning_rate = args.lr
            # load_state_dict restores the old Adam LR. Change it after resume.
            for group in self.optimizer.param_groups:
                group["lr"] = args.lr
            self.algo.entropy_coef = args.entropy_coef
            dist = self.actor.distribution
            if dist.std_type != "log":
                raise ValueError("This diagnostic expects log-standard-deviation parameters")
            dist.std_range = [args.std_min, args.std_max]
            dist.log_std_range = [math.log(x) for x in dist.std_range]
            self.batch = 0
            self.step_i = 0
            self.actor_params = [("actor." + k, p) for k, p in self.actor.named_parameters()]
            self.critic_params = [("critic." + k, p) for k, p in self.critic.named_parameters()]
            self.optimizer.register_step_pre_hook(self.before_adam)
            self.optimizer.register_step_post_hook(self.after_adam)
            self.guard_rollout()
            self.guard_ratios()
            self.check_weights("resume")
            if not self.optimizer.state:
                raise ValueError("Missing Adam moments in the resumed checkpoint")
            print(f"Resumed teacher iteration={self.iteration} Adam LR={self.lr} "
                  f"entropy_coef={self.algo.entropy_coef} std_range={dist.std_range}", flush=True)

        def check_weights(self, where):
            check(where, tensors({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                                  "adam": self.optimizer.state_dict()}))

        def guard_rollout(self):
            algo = self.algo
            original_act, original_step, original_returns = algo.act, algo.process_env_step, algo.compute_returns

            def act(obs):
                self.step_i += 1
                action = original_act(obs)
                tr = algo.transition
                check(f"act step={self.step_i}", [("action", action), ("value", tr.values),
                      ("old_log_prob", tr.actions_log_prob)], "env,component")
                return action

            def step(obs, rewards, dones, extras):
                # 'error_m' and 'pressure_w' legitimately contain NaNs for unmeasured feet.
                check(f"env.step step={self.step_i}", [("reward", rewards), ("teacher", obs["teacher"]),
                      ("critic", obs["critic"])], "env,feature")
                return original_step(obs, rewards, dones, extras)

            def returns(obs):
                st = algo.storage
                check("before GAE", [("rewards_after_bootstrap", st.rewards), ("values", st.values),
                      ("actions_log_prob", st.actions_log_prob)], "time,env,component")
                check("terminal bootstrap", [("critic", algo.critic(obs))], "env,component")
                result = original_returns(obs)
                check("after GAE", [("returns", st.returns), ("advantages", st.advantages)],
                      "time,env,component")
                return result
            algo.act, algo.process_env_step, algo.compute_returns = act, step, returns

        def guard_ratios(self):
            # Inspect the actual shuffled minibatch, without consuming the RNG or changing PPO clipping.
            storage = self.algo.storage
            original_generator = storage.mini_batch_generator
            get_log = self.actor.get_output_log_prob
            self.old_logp = None

            def generator(*a, **kw):
                try:
                    for batch in original_generator(*a, **kw):
                        self.batch += 1
                        self.old_logp = batch.old_actions_log_prob.squeeze(-1)
                        yield batch
                finally:
                    self.old_logp = None

            def logp(actions):
                new = get_log(actions)
                if self.old_logp is not None:
                    delta = new.detach() - self.old_logp
                    check(f"before PPO loss minibatch={self.batch}", [("logp", new),
                          ("delta_logp", delta), ("exp(delta_logp)", delta.exp())], "minibatch_row")
                    self.max_delta = torch.maximum(self.max_delta, delta.amax())
                return new
            storage.mini_batch_generator = generator
            self.actor.get_output_log_prob = logp

        def before_adam(self, optimizer, a, kw):
            params = self.actor_params + self.critic_params
            check(f"before Adam minibatch={self.batch}", [(k + ".grad", p.grad) for k, p in params])

        def after_adam(self, optimizer, a, kw):
            check(f"after Adam minibatch={self.batch}", self.actor_params + self.critic_params)

        def update(self, env, obs, *, profile=False):
            self._pending = self.iteration + 1
            self.batch = self.step_i = 0
            self.max_delta = torch.tensor(-torch.inf, device=self.device)
            try:
                check("initial observations", [(k, obs[k]) for k in ("teacher", "critic")], "env,feature")
                obs, row = super().update(env, obs, profile=profile)
                self.check_weights("after update")
                check("losses", tensors(row))
                d = self.actor.distribution
                std = d.log_std_param.detach().clamp(*d.log_std_range).exp()
                row.update(ppo_max_delta_logp=float(self.max_delta), sigma_min=float(std.min()),
                           sigma_max=float(std.max()), sigma_geo=float(std.log().mean().exp()),
                           entropy_coef=self.algo.entropy_coef, adam_lr=self.optimizer.param_groups[0]["lr"])
                return obs, row
            except (RuntimeError, FloatingPointError, ValueError) as exc:
                info = dict(iteration=self._pending, rollout_step=self.step_i,
                            minibatch=self.batch, cause=str(exc), type=type(exc).__name__)
                # Only inspect actual reward inputs. Contact-event placeholders may be NaN by design.
                if isinstance(exc, FloatingPointError) and not self.batch:
                    terms = getattr(env, "planc_info", {})
                    invalid = {}
                    for name in CONFIG["weights"]:
                        term = terms.get(name)
                        if torch.is_tensor(term) and term.is_floating_point():
                            indices = (~torch.isfinite(term)).nonzero()
                            if indices.numel():
                                invalid[name] = indices[:8].tolist()
                    if invalid:
                        info["nonfinite_reward_terms"] = invalid
                (out / "failure.json").write_text(json.dumps(info, indent=2) + "\n")
                print("STOP", info, file=sys.stderr, flush=True)
                raise

        def save(self, path):
            self.check_weights("before checkpoint")
            return super().save(path)


    return Guarded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-run", type=Path, help="original run directory, bypasses automatic discovery")
    p.add_argument("--last-iteration", type=int, default=538, help="filter by last logged iteration")
    p.add_argument("--match-envs", type=int, default=2048, help="filter by original environment count")
    p.add_argument("--resume", type=Path, help="explicit latest.pt if different from the original run")
    p.add_argument("--run", action="store_true", help="start additional updates after validation")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--entropy-coef", type=float, default=0.)
    p.add_argument("--std-min", type=float, default=.02)
    p.add_argument("--std-max", type=float, default=.25)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--asset", type=Path, default=Path("local-assets/T1.usda"))
    args = p.parse_args()
    if not (math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.entropy_coef)
            and args.entropy_coef >= 0 and 0 < args.std_min <= args.std_max <= 1
            and min(args.iters, args.save_every) > 0):
        p.error("Invalid LR, entropy coefficient, std range or iteration count")
    run = args.from_run or discover(Path("runs"), args.last_iteration, args.match_envs)
    cfg = json.loads((run / "experiment.json").read_text())
    spec = cfg["experiment"]
    if (cfg["stage"], cfg["domain"], cfg["steps_per_env"], cfg["physics_hz"],
            cfg["control_hz"]) != ("teacher", "isaaclab", 24, 500, 50):
        p.error("Expected a 500/50 Hz PLANC teacher run")
    path, state, logs = select_checkpoint(run, cfg, args.resume)
    std = logs.clamp(math.log(args.std_min), math.log(args.std_max)).exp()
    print(f"Source run: {run}\nVerified {path}: iteration={state['iteration']} "
          f"finite actor/critic/normalizers/Adam, stored LR={state['optimizer']['param_groups'][0]['lr']}.")
    print("Checkpoint log_std:", [round(x, 5) for x in logs.tolist()])
    print("Effective resume std:", [round(x, 5) for x in std.tolist()])
    print(f"Diagnostic overrides: LR={args.lr}, entropy_coef={args.entropy_coef}, "
          f"std_range=[{args.std_min},{args.std_max}]. Original runtime overrides are not in latest.pt.")
    if not args.run:
        print("Read-only audit finished. Add --run to continue in a fresh runs/recovery-* directory.")
        return
    if not (Path.cwd() / "planc_ppo/learning.py").is_file():
        p.error("Run from the repository root containing planc_ppo/learning.py")
    if not args.asset.is_file() or digest(args.asset) != state["asset_sha256"]:
        p.error("Missing or mismatched robot asset. Supply the original --asset PATH")
    sys.path.insert(0, str(Path.cwd()))
    from planc_ppo import learning, train
    parent = Path("runs")
    parent.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="recovery-", dir=parent))
    command = ["train", "--task", "QYRO-T1-PLANC-Teacher-v0", "--asset", str(args.asset),
               "--resume", str(path), "--out", str(out), "--device", args.device,
               "--save-every", str(args.save_every), "--iters", str(args.iters),
               "--num-envs", str(cfg["num_envs"]), "--seed", str(cfg["seed"])]
    for k in ("layout_seed", "toys", "speed", "noise"):
        command.extend(["--" + k.replace("_", "-"), str(spec[k])])
    if spec.get("unique"):
        command.extend(["--unique", spec["unique"]])
    for flag in ("start_stop", "profile", "continue_on_contact"):
        if spec.get(flag):
            command.append("--" + flag.replace("_", "-"))
    manifest = dict(source_run=str(run), checkpoint=str(path), iteration=state["iteration"],
                    args=vars(args), command=command, sha256=digest(path))
    (out / "recovery.json").write_text(json.dumps(manifest, default=str, indent=2) + "\n")
    print(f"Output: {out}\nResume options: {command[1:]}", flush=True)
    del state
    previous, old_argv = learning.Learner, sys.argv
    try:
        learning.Learner = guarded_class(previous, args, out)
        sys.argv = command
        train.main()
    finally:
        learning.Learner, sys.argv = previous, old_argv


if __name__ == "__main__":
    main()
