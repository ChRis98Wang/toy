"""One V5 policy per node. Keep images, histories and matched pairs on their source rank."""
import torch

from .mix_i import SHARES


def configure_batch(parser, args):
    """Convert the V5 CLI total to the legacy per-scene size exactly once."""
    if args.cpu_workers != 1 and (args.device != "cpu" or args.gpus):
        parser.error("--cpu-workers requires --device cpu without --gpus")
    if args.gpus and args.device == "cpu":
        parser.error("--gpus requires CUDA")
    size = args.world_size = len(args.gpus) or args.cpu_workers
    if size not in (1, 2, 4, 8):
        parser.error("Use 1, 2, 4 or 8 GPUs on one node")
    if size > 1 and args.resume:
        parser.error("Distributed V5-Direct always starts from scratch. Do not pass --resume")
    if args.envs_per_gpu is not None:
        if args.num_envs is not None:
            parser.error("Choose --num-envs (total) or --envs-per-gpu, never both")
        args.num_envs = args.envs_per_gpu * size
    if args.num_envs is None:
        if args.resume:
            return
        args.num_envs = 1024
    if args.num_envs % size or args.num_envs // size < 3:
        parser.error("--num-envs is the global total. It must divide evenly into at least 3 lanes per rank")
    args.num_envs //= size


def sampled_lanes(n, size, rank):
    # Round once globally. Every rank shuffles its own lanes with its own scene seed.
    total = round(SHARES["late"][2] * n * size)
    base, extra = divmod(total, size)
    return base + int(rank < extra)


def plan(args, steps):
    size = args.world_size
    n = args.num_envs
    lanes = [sampled_lanes(n, size, r) for r in range(size)]
    return dict(envs_per_rank=n, global_envs=n * size, world_size=size,
                global_batch=n * size * steps, batch_envs_per_rank=args.batch_envs,
                sampled_lanes_by_rank=lanes, global_sampled_lanes=sum(lanes),
                global_deterministic_lanes=n * size - sum(lanes), max_ppo_samples=steps * sum(lanes))


@torch.no_grad()
def risk_weights(batch, normalizer, team):
    """Apply the same denominators as one unsplit V5 rollout before slicing by lane.

    The average of rank gradients divides by W * normalizer. Each BCE head
    owns a different validity mask. Never compare actions across source states.
    """
    from .foot_rank import rank_scales

    total = team.size * normalizer
    heads = ("traj_weight", "fork_sole_weight", "sole_field_weight", "lead80_clean", "lead80_rank")
    active = [(key, batch[key] > 0) for key in heads]
    local = [mask.sum((0, 1)) if key == "traj_weight" else mask.sum().reshape(1) for key, mask in active]
    counts = team.summed(torch.cat(local)).split([v.numel() for v in local])
    weights = {key: mask.float() * (total / n.float().clamp_min(32 if key == "lead80_rank" else 1))
               for (key, mask), n in zip(active, counts, strict=True)}
    weights["traj_rank_scale"] = rank_scales(batch, normalizer, team)
    return weights


def risk_report(result, team, samples, total_valid, window_counts):
    """Sum pre-division statistics. Empty shards have zero counts, never a vote."""
    from .trajectory_risk import HEADS

    counts = dict(window_counts, future_risk_samples=window_counts["future_120ms_samples"])
    # These keys are present even for a rank with no local labels.
    keys = sorted(k for k in result if k.startswith(
        ("traj_", "fork_sole_", "sole_field_", "v5_", "future_", "warn80_", "lead80_", "wide_risk_")))
    packet = {**counts, **{k: result[k] for k in keys}}
    rows = team.gather(list(packet.values()))
    summed = dict(zip(packet, map(sum, zip(*rows)), strict=True))
    report = {}
    for k, value in summed.items():
        if k.endswith("_correct"):
            report[k] = value
            n = summed[k.removesuffix("correct") + "pairs"]
            if n:
                report[k.removesuffix("correct") + "concordance"] = value / n
        elif k.endswith(("_count", "_samples", "_pairs")) or k.startswith("warn80_"):
            report[k] = int(value)
        else:
            report[k] = value / total_valid

    # Global weights are used by the backward pass. Undo that scale only
    # for rank-local probabilities and losses displayed in worker.jsonl.
    for prefix in ("sole_field_", "fork_sole_", *("traj_" + h + "_" for h in HEADS)):
        key = prefix + "count"
        for suffix in ("loss", "brier", "actual", "pred"):
            if not summed[key]:
                report.pop(prefix + suffix)
            elif result[key]:
                result[prefix + suffix] *= samples * summed[key] / (total_valid * result[key])
    for k in keys:
        if k.startswith("future_"):
            part = k.split("_")[1]
            key = "future_" + (part if part.endswith("ms") else "120ms") + "_samples"
            if counts[key]:
                result[k] *= samples * summed[key] / (total_valid * counts[key])
    for ms in (120, 200):
        prefix = f"warn80_{ms}_"
        for metric, num, den in (("recall", "detected", "onsets"), ("fpr", "false", "quiet")):
            if report.get(prefix + den):
                report[prefix + metric] = report[prefix + num] / report[prefix + den]
    hard = report.get("future_hard_rate", 0.)
    if 0. < hard < 1.:
        report["future_hard_bss"] = 1. - report["future_hard_brier"] / (hard * (1. - hard))
    return report


def diagnostics(team, metrics, domain, scores, seed, fault_stats):
    """Return global counters plus per-rank KL, speed and physical evidence."""
    n = metrics["ppo_samples"]
    valid = metrics["valid_samples"]
    packet = dict(seed=seed, n=n, valid=valid, exact=metrics["local_ppo_exact_kl_after"],
                  approx=metrics["local_ppo_approx_kl"], anchor=domain.get("fork_anchor_tick", -1))
    stance, swing = scores["gait_stance_ticks"], scores["gait_swing_ticks"]
    packet.update(stance=stance, swing=swing, support=stance * scores["gait_stance_support"],
                  unloaded=swing * scores["gait_swing_unloaded"], clearance=swing * scores["gait_swing_clearance_m"],
                  cost=scores["gait_cost"] * (valid - n), ppo_cost=scores["gait_ppo_cost"] * n)
    if team.device.type == "cuda":
        packet["reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        packet["free_mib"] = torch.cuda.mem_get_info()[0] / 2**20
    for key, weight in (("student_forward_mps", valid), ("sampled_forward_mps", n),
                        ("deterministic_forward_mps", scores["gait_leg_ticks"] / 4)):
        packet[key] = domain.get(key, 0.) * weight
    # Fixed within a layout, including when a rank has zero valid forks.
    names = sorted(k for k in domain if k.startswith(("fork_", "v5_")) and k != "fork_anchor_tick")
    packet.update({k: domain[k] for k in names})
    packet["numeric_reset"] = fault_stats.get("numeric_reset", 0)
    rows = team.gather(list(packet.values()))
    columns = dict(zip(packet, zip(*rows), strict=True))
    totals = {k: sum(values) for k, values in columns.items()}
    perf = dict(layout_seeds=list(map(int, columns["seed"])), gpu_ppo_exact_kl=columns["exact"],
                gpu_ppo_samples=list(map(int, columns["n"])), gpu_ppo_approx_kl=columns["approx"],
                global_numeric_reset=int(totals["numeric_reset"]))
    if "reserved_mib" in columns:
        perf.update(gpu_peak_reserved_mib=columns["reserved_mib"], gpu_free_end_mib=columns["free_mib"],
                    global_peak_reserved_mib=totals["reserved_mib"])
    scores.update(gait_stance_ticks=int(totals["stance"]), gait_swing_ticks=int(totals["swing"]),
                  gait_stance_support=totals["support"] / max(totals["stance"], 1),
                  gait_swing_unloaded=totals["unloaded"] / max(totals["swing"], 1),
                  gait_swing_clearance_m=totals["clearance"] / max(totals["swing"], 1),
                  gait_cost=totals["cost"] / max(totals["valid"] - totals["n"], 1),
                  gait_ppo_cost=totals["ppo_cost"] / totals["n"])
    for key in ("exact", "approx"):
        perf[f"global_ppo_{key}_kl"] = sum(v * count for v, count in zip(
            columns[key], columns["n"], strict=True)) / totals["n"]
    if names:
        perf["fork_anchor_ticks"] = list(map(int, columns["anchor"]))
        domain.pop("fork_anchor_tick", None)
    for key in names:
        domain[key] = max(columns[key]) if "_max_" in key else totals[key]
    for key, count in (("student_forward_mps", totals["valid"]), ("sampled_forward_mps", totals["n"]),
                       ("deterministic_forward_mps", totals["valid"] - totals["n"])):
        if count:
            domain[key] = totals[key] / count
    return perf
