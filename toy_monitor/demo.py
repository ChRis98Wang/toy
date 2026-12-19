"""Synthetic fixtures for --demo only. No production traces or paths."""

import math
import random
import time

from .service import Source

# Each curriculum lists (iterations before the last sample, new toy count).
_TASKS = (
    ("Trot · Risk", 2352, 12800, ((499, 8), (295, 16), (164, 24), (61, 32))),
    ("Waypoint Trot", 2260, 10920, ((499, 6), (354, 8), (91, 16))),
    ("Waypoint Cat", 2108, 9480, ((499, 8), (276, 16), (47, 24))),
    ("Trot · Strict", 2564, 14620, ((499, 16), (324, 24), (116, 32))),
    ("Cat · Wheel WM", 2182, 6200, ((499, 4), (388, 8), (28, 16))),
)


def _trace(i, final, tail):
    """Generate the same seeded samples for any chosen tail length."""
    _, _, speed, curriculum = _TASKS[i]
    seed = 2100 + i + (100 if final != _TASKS[i][1] else 0)
    rng = random.Random(seed)
    contact = i in (2, 4)
    layout = {final - age: toys for age, toys in curriculum}
    rows = []
    progress_noise = load_noise = model_noise = 0.0
    run_s = (final - 500) * 81920 / speed
    for step in range(final - 499, final + 1):
        if step in layout:
            toys = layout[step]
            start = step
            episodes = goals = clean = 0
            elapsed = 0.0

        # Correlated noise, a transient dip on a harder layout, then recovery.
        progress_noise = progress_noise * 0.90 + rng.gauss(0, 0.016)
        model_noise = model_noise * 0.82 + rng.gauss(0, 0.007)
        load_noise = load_noise * 0.86 + rng.gauss(0, 0.005)
        transition = math.exp(-(step - start) / (23 + 3 * i))
        progress = (step + 499 - final) / 499
        skill = progress - 0.20 * transition + progress_noise
        fps = speed * (1.035 - 0.002 * toys + load_noise + rng.gauss(0, 0.006))
        if step % 113 == 0:
            fps *= 0.94
        dt = 81920 / fps
        run_s += dt
        reward = (3.14, 2.46, 1.98, 2.81, 1.36)[i] + (0.92, 0.75, 0.53, 0.88, 0.69)[i] * skill
        wm = (0.42, 0.54, 0.72, 0.33, 0.87)[i] + 0.31 * (1 - progress) + 0.06 * transition + model_noise
        row = dict(
            iteration=step,
            seed=seed,
            toys=toys,
            gait="cat-smooth" if contact else "trot",
            wheel_wm_version=1,
            num_envs=2048,
            rollout=40,
            steps_per_s=round(fps, 2),
            elapsed_s=round(dt, 4),
            policy_iteration=step - 300,
            training_phase="learned_scan",
            graph_captures=3 if i != 4 else 0,
            graph_replays=step - 311 if i != 4 else 0,
            actor_graph="replay" if i != 4 else "capture_failed",
            stage=("continue-" if contact else "strict-") + str(toys),
            reward=round(reward + rng.gauss(0, 0.012), 4),
            net_forward_mps=round(0.107 + 0.025 * reward + rng.gauss(0, 0.002), 4),
            field_target_error_cm=round(11 + i * 1.1 - 5.8 * skill + rng.gauss(0, 0.125), 3),
            # Representative subterms for testing point-in-time feedback.
            progress_reward=round(0.48 * reward, 4),
            survival_reward=round(0.30 + 0.14 * skill, 4),
            spread_cost=round(0.40 - 0.21 * skill, 4),
            phase_cost=round(0.43 - 0.12 * skill, 4),
            toy_collision_cost=round(0.12 - 0.06 * skill, 4),
            stance_slip_mps=round(0.10 - 0.04 * skill, 4),
            front_width_p95_cm=round(36 - 6 * skill, 2),
            rear_width_p95_cm=round(32 - 5 * skill, 2),
            completed_steps_per_foot=[round(364 + skill * 60 + 16 * math.sin(step + j)) for j in range(4)],
            wm_loss=round(wm, 5),
            wm_dyn=round(wm * 0.72 + rng.gauss(0, 0.003), 5),
            policy_grad=round(200 + 192 * wm + rng.gauss(0, 12), 2),
            run_s=round(run_s, 3),
            fpm_xy_error_m=round(0.008 + wm * 0.014 + rng.gauss(0, 0.0003), 6),
            wm_batch=1024,
            imagination_batch=4096,
            imagination_microbatch=4096,
            bptt_steps=32,
            actor_input_dim=396 if i in (1, 2) else 388,
        )
        if step % 25 == 0:
            row.update(
                actor_ms=round(dt * (700 if i == 4 else 520), 2),
                wm_ms=550,
                collect_ms=1900 + i * 180,
                fpm_risk_ms=90,
                critic_ms=72,
            )

        # Aggregate episode counts within each sample window, resetting on promotion.
        n = rng.randint(98, 141)
        elapsed += dt
        episodes += n
        rate = (0.55, 0.48, 0.74, 0.50, 0.64)[i] + 0.22 * skill - 0.09 * transition
        goals += min(n, round(n * rate + rng.gauss(0, 2.5)))
        promotion = step + 1 in layout
        end = promotion or (elapsed >= 600 if contact else episodes >= 4096)
        decision = "promote" if promotion else "hold" if end else "collect"
        if promotion:
            row["block_next_toys" if contact else "strict_next_toys"] = layout[step + 1]
        if contact:
            clean += max(0, round(n * (0.15 * skill + (0.19 if i == 2 else 0.07)) + rng.gauss(0, 2)))
            gentle = clean + round(episodes * (0.065 + 0.015 * skill))
            row.update(
                contact_course="progressive",
                block_episodes=episodes,
                block_goal_rate=round(goals / episodes, 5),
                block_gentle_goal_rate=round(gentle / episodes, 5),
                block_clean_goal_rate=round(clean / episodes, 5),
                block_mean_toy_events=round(3.45 - 1.3 * skill, 3),
                block_mean_peak_force_n=round(198 - 60 * skill, 2),
                block_elapsed_s=round(elapsed, 2),
                block_min_seconds=600,
                block_decision=decision,
            )
        else:
            row.update(
                strict_episodes=episodes,
                strict_success_rate=round(goals / episodes, 5),
                strict_window=4096,
                strict_decision=decision,
            )
        rows.append(row)
        if end:
            episodes = goals = clean = 0
            elapsed = 0.0
    return rows[-tail:]


def examples(args):
    now = time.time()
    groups = []
    i = 0
    for name, devices in (("训练机 A", [1, 3, 5]), ("训练机 B", [0]), ("本机", [0])):
        src = Source(
            dict(name=name, host="demo-" + str(len(groups)), root="demo", gpu_map={}),
            args,
        )
        runs, gpus = [], []
        for gpu in devices:
            title, final, _, _ = _TASKS[i]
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
            runs.append(
                dict(
                    path="/demo/" + title,
                    mtime=now - 2 - 3 * i,
                    events=False,
                    gpu_ids=[gpu],
                    pids=[21021 + i * 167],
                    progress={"status": "running", "through": final - 11},
                    rows=_trace(i, final, args.tail),
                )
            )
            i += 1
        if not groups:
            for task, title, status, final in (
                (0, "Trot · 早期基线", "finished", 3417),
                (2, "Cat · 步态试验", "running", 2032),
            ):
                runs.append(
                    dict(
                        path="/demo/archive/" + title,
                        mtime=now - max(args.stale + 60, 86400 * (7 - task)),
                        events=False,
                        gpu_ids=[],
                        pids=[],
                        progress={"status": status, "through": final if status == "finished" else final - 12},
                        rows=_trace(task, final, args.tail),
                    )
                )
        src.ingest(dict(time=now, runs=runs, gpus=gpus))
        groups.append(src)
    return groups
