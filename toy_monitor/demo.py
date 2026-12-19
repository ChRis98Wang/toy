"""Synthetic fixtures for --demo only. No production traces or paths."""

import math
import time

from .service import Source


def examples(args):
    now = time.time()
    groups = []
    for name, devices in (("训练机 A", [1, 3, 5]), ("训练机 B", [0]), ("本机", [0])):
        src = Source(
            dict(name=name, host="demo-" + str(len(groups)), root="demo", gpu_map={}),
            args,
        )
        runs, gpus = [], []
        for gpu in devices:
            i = len([r for g in groups for r in g.batches]) + len(runs)
            title = (
                "Trot · Risk",
                "Waypoint Trot",
                "Waypoint Cat",
                "Trot · Strict",
                "Cat · Wheel WM",
            )[i]
            contact = i in (2, 4)
            speed = [12800, 10920, 9480, 14620, 6200][i]
            final = [2352, 2260, 2108, 2564, 2182][i]
            toys = [32, 16, 24, 32, 16][i]
            gpus.append(
                dict(
                    id=gpu,
                    name="RTX 4090",
                    util=[88, 81, 74, 93, 54][i],
                    temperature=61 + i,
                    memory_used=9120 + 751 * i,
                    memory_total=24564,
                )
            )
            # Deliberate disagreement and one unplanned job teach the two states.
            if i != 3:
                src.spec["gpu_map"]["/demo/" + title] = 4 if i == 2 else gpu
            if i == 2:
                gpus.append(
                    dict(
                        id=4,
                        name="RTX 4090",
                        util=0,
                        temperature=34,
                        memory_used=16,
                        memory_total=24564,
                    )
                )
            rows = []
            for step in range(final - min(args.tail, 500) + 1, final + 1):
                v = math.sin(step / 31 + i) * 0.13 + math.sin(step / 7) * 0.05
                fps = speed * (1 + v * 0.28)
                r = dict(
                    iteration=step,
                    seed=i + 2100,
                    toys=toys,
                    num_envs=2048,
                    rollout=40,
                    steps_per_s=fps,
                    elapsed_s=81920 / fps,
                    policy_iteration=step - 300,
                    training_phase="learned_scan",
                    graph_captures=3,
                    graph_replays=step - 311 if i != 4 else 0,
                    actor_graph="replay" if i != 4 else "capture_failed",
                    stage=("continue-" if contact else "strict-") + str(toys),
                    reward=2.4 + (step - 1800) * 0.0025 + v - 0.25 * i,
                    net_forward_mps=0.18 + v / 10,
                    field_target_error_cm=6.5 + v * 2 + i / 2,
                    wm_loss=0.6 + v * 0.25 + i / 10,
                    run_s=step * 81920 / speed,
                    fpm_xy_error_m=0.021,
                    wm_batch=1024,
                    imagination_batch=4096,
                    imagination_microbatch=4096,
                    bptt_steps=32,
                    actor_input_dim=396 if i in (1, 2) else 388,
                )
                if step % 25 == 0:
                    r.update(
                        actor_ms=2800 + i * 140,
                        wm_ms=550,
                        collect_ms=1900 + i * 180,
                        fpm_risk_ms=90,
                        critic_ms=72,
                    )
                if contact:
                    r.update(
                        contact_course="progressive",
                        block_episodes=1000 + i * 30,
                        block_goal_rate=0.89 + v / 8,
                        block_gentle_goal_rate=0.27 + v / 6,
                        block_clean_goal_rate=0.17 + v / 5,
                        block_mean_toy_events=2.95,
                        block_mean_peak_force_n=155,
                        block_elapsed_s=455,
                        block_min_seconds=600,
                        block_decision="collect",
                    )
                else:
                    r.update(
                        strict_episodes=2088 + i * 337,
                        strict_success_rate=0.69 + v / 4 - i / 40,
                        strict_window=4096,
                        strict_decision="collect",
                    )
                rows.append(r)
            runs.append(
                dict(
                    path="/demo/" + title,
                    mtime=now - 2 - 3 * i,
                    events=False,
                    gpu_ids=[gpu],
                    pids=[21021 + i * 167],
                    progress={"status": "running", "through": final - 11},
                    rows=rows,
                )
            )
        src.ingest(dict(time=now, runs=runs, gpus=gpus))
        groups.append(src)
    return groups
