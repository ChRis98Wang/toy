"""Synthetic fixtures for --demo only. No production traces or paths."""

import math
import random
import time

from .probe import recent_decisions
from .service import Source

# Preserve the seeded reward transients independently of the window boundaries.
# (Name, latest iteration, steps/s, ages of temporary dips, initial and final levels.)
_TASKS = (
    ("Trot · Risk", 2352, 12800, (499, 295, 164, 61), 8, 32),
    ("Waypoint Trot", 2260, 10920, (499, 354, 91), 4, 16),
    ("Waypoint Cat", 2108, 9480, (499, 276, 47), 8, 24),
    ("Trot · Strict", 2564, 14620, (499, 324, 116), 16, 32),
    ("Cat · Wheel WM", 2182, 6200, (499, 388, 28), 8, 16),
)
_STRICT = (4, 8, 16, 32, 64)
_WINDOW = 4096
# Only the three progressive levels visited in this fixture.
_CONTACT = {8: (0.25, 2.0, 160), 16: (0.12, 3.5, 200), 24: (0.18, 3.5, 200)}


def _trace(i, final, tail):
    """Generate the same seeded samples for any chosen tail length."""
    _, _, speed, dips, toys, plateau = _TASKS[i]
    seed = 2100 + i + (100 if final != _TASKS[i][1] else 0)
    rng = random.Random(seed)
    contact = i in (2, 4)
    levels = tuple(_CONTACT) if contact else _STRICT
    episodes = goals = clean = gentle = events = streak = closed = 0
    elapsed = peak = distance = 0.0
    rows = []
    progress_noise = load_noise = model_noise = 0.0
    run_s = (final - 500) * 81920 / speed
    for step in range(final - 499, final + 1):
        if final - step in dips:
            start = step

        # Correlated noise, a transient dip, then recovery.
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
        reward = (3.14, 2.46, 1.98, 2.81, 1.36)[i] + (0.92, 0.75, 0.53, 0.88, 0.69)[
            i
        ] * skill
        wm = (
            (0.42, 0.54, 0.72, 0.33, 0.87)[i]
            + 0.31 * (1 - progress)
            + 0.06 * transition
            + model_noise
        )
        row = dict(
            iteration=step,
            seed=seed,
            toys=toys,
            gait="cat-smooth" if contact else "trot",
            wheel_wm_version=1,
            num_envs=2048,
            rollout=40,
            steps=81920,
            continue_on_contact=contact,
            toy_limit_n=0.5,
            actor_lr=3e-5,
            waypoint_mode="fan",
            action_contract="direct_joint_v1",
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
            field_target_error_cm=round(
                11 + i * 1.1 - 5.8 * skill + rng.gauss(0, 0.125), 3
            ),
            # Representative subterms for testing point-in-time feedback.
            progress_reward=round(0.48 * reward, 4),
            survival_reward=round(0.30 + 0.14 * skill, 4),
            spread_cost=round(0.40 - 0.21 * skill, 4),
            phase_cost=round(0.43 - 0.12 * skill, 4),
            toy_collision_cost=round(0.12 - 0.06 * skill, 4),
            landing_cost=round(0.56 - 0.28 * skill, 4),
            stall_rate=round(0.068 - 0.05 * skill, 4),
            reverse_rate=round(0.026 - 0.018 * skill, 4),
            gait_agreement=round(0.69 + 0.10 * skill, 4),
            swing_unloaded_per_foot=[
                round(v + 0.08 * skill, 3) for v in (0.78, 0.76, 0.66, 0.75)
            ],
            stance_loaded_per_foot=[
                round(v + 0.10 * skill, 3) for v in (0.68, 0.66, 0.51, 0.67)
            ],
            wheel_stumble_rate=[
                round(toys * v * (1 - 0.2 * skill), 6) for v in (0.00013, 0.00008)
            ],
            wheel_force_error_n=round(2.8 * wm, 3),
            stance_slip_mps=round(0.10 - 0.04 * skill, 4),
            front_width_p95_cm=round(36 - 6 * skill, 2),
            rear_width_p95_cm=round(32 - 5 * skill, 2),
            completed_steps_per_foot=[
                round(364 + skill * 60 + 16 * math.sin(step + j)) for j in range(4)
            ],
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

        # Keep the original random draw sequence so point-in-time rewards are stable.
        n = rng.randint(98, 141)
        if not contact:
            n = min(n, _WINDOW - episodes)
        elapsed += dt
        episodes += n
        # Early windows pass. At the final level, strict runs hover around
        # the threshold and the two contact runs miss different checks.
        rate = 0.72
        if not contact and toys == plateau:
            rate = {0: (0.54, 0.63), 1: (0.66, 0.57), 3: (0.64, 0.50)}[i][closed % 2]
        successes = min(n, max(0, round(n * (rate + 0.06 * skill) + rng.gauss(0, 2.5))))
        goals += successes
        end = (elapsed >= 600 and episodes >= 32) if contact else episodes == _WINDOW
        landings = sum(row["completed_steps_per_foot"]) + 410
        row.update(
            falls=step % 3,
            outside=step % 2,
            target_guard_stops=0,
            field_landings=landings,
            field_precise_rate=round(landings * (0.31 + 0.21 * skill)) / landings,
            field_precise_1cm_rate=round(landings * (0.04 + 0.05 * skill)) / landings,
            field_toy_rate=round(landings * toys * 0.0007) / landings,
            field_landing_overlap_rate=round(landings * toys * 0.0006) / landings,
        )
        if i in (0, 2):
            actual = toys * (0.00021 if contact else 0.00002) * (1 - 0.26 * skill)
            row.update(
                real_toy_rate=actual,
                predicted_toy_rate=actual * 0.69,
                risk_brier=actual * 0.87,
            )
            if contact:
                row.update(
                    risk_feedback="on",
                    event_weight=2.5,
                    imagined_contact_risk_cost=actual * 1.65,
                )
            else:
                row.update(toy_risk="expected", imagined_hazard=actual * 0.75)
        if contact:
            required, event_limit, peak_limit = _CONTACT[toys]
            clean_rate = 0.05 if toys == 24 else 0.24
            clean_n = min(
                successes,
                max(0, round(n * (clean_rate + 0.04 * skill) + rng.gauss(0, 2))),
            )
            clean += clean_n
            gentle_n = min(successes, clean_n + round(n * 0.055))
            gentle += gentle_n
            high = successes - gentle_n
            # Synthetic, mutually exclusive causes for the expanded summary.
            many, hard = high // 5, high // 8
            row.update(
                episodes_completed=n,
                _episodes={
                    "gentle": gentle_n,
                    "events_only": many,
                    "force_only": hard,
                    "both": high - many - hard,
                    "fall": row["falls"],
                    "outside": row["outside"],
                    "timeout": n - successes - row["falls"] - row["outside"],
                    "target_blocked": 0,
                },
            )
            event_rate = 1.6 if toys < plateau else (4.1 if i == 4 else 3.0)
            events += round(n * event_rate * (1 - 0.1 * skill))
            peak += n * (125 + toys - 32 * skill)
            distance += successes * 3.12 + (n - successes) * 1.75
            gate = "pass"
            if goals / episodes < 0.65:
                gate = "goal_rate"
            elif gentle / episodes < required:
                gate = "gentle_rate"
            elif gentle / episodes < 0.50 and events / episodes > event_limit:
                gate = "mean_events"
            elif gentle / episodes < 0.50 and peak / episodes > peak_limit:
                gate = "mean_peak"
            passed = gate == "pass"
            row.update(
                contact_course="progressive",
                contact_cost_scale=1.0,
                block_episodes=episodes,
                block_goal_rate=goals / episodes,
                block_gentle_goal_rate=gentle / episodes,
                block_clean_goal_rate=clean / episodes,
                block_mean_toy_events=events / episodes,
                block_mean_peak_force_n=peak / episodes,
                block_events_per_net_m=events / distance,
                block_elapsed_s=round(elapsed, 3),
                block_min_seconds=600,
                block_required_gentle_rate=required,
                block_mean_events_limit=event_limit,
                block_mean_peak_limit_n=peak_limit,
                block_gate_result=gate,
                block_impact_streak=0,
            )
        else:
            passed = 100 * goals >= 65 * _WINDOW
            row.update(
                strict_episodes=episodes,
                strict_successes=goals,
                strict_success_rate=goals / episodes,
                strict_rate_min=goals / _WINDOW,
                strict_rate_max=(goals + _WINDOW - episodes) / _WINDOW,
                strict_window=_WINDOW,
                strict_complete=end,
                strict_level=levels.index(toys),
                strict_pending=min(2048, _WINDOW - episodes),
            )
        decision = "collect"
        if end:
            streak = streak + 1 if passed else 0
            decision = "hold"
            if streak == 2:
                toys = levels[levels.index(toys) + 1]
                streak = 0
                decision = "promote"
            closed += 1
            seed += 1
            episodes = goals = clean = gentle = events = 0
            elapsed = peak = distance = 0.0
        prefix = "block_" if contact else "strict_"
        row[prefix + "decision"] = decision
        row[prefix + "next_toys"] = toys
        row[prefix + "streak"] = streak
        row[prefix + "demote_guard"] = False
        if i == 2 and final == _TASKS[i][1]:
            # Synthetic Cat speed progression for dashboard and export checks.
            clock = min(closed - int(end), 3)
            target = (.2, .3, .4, .5)[clock]
            row.pop("net_forward_mps", None)
            row.update(teacher_speed=target, teacher_speed_cap=.5, adaptive_speed=True,
                       speed_start_layout=102, speed_start_mps=.2, speed_ramp_windows=1,
                       gait_hz=(.86, 1.2, 1.6, 2.)[clock], stance_duty=.76 if clock else .793,
                       pace_mps=round(target * (.87 + .03 * skill), 3),
                       pace_cruise_share=round(.3 + .12 * skill, 4),
                       route_along_mps=round(target * (.78 + .12 * skill), 3),
                       forward_mps=round(target * (.74 + .12 * skill), 3))
            if end and clock < 3:
                row["next_teacher_speed"] = round(target + .1, 1)
        rows.append(row)
    return rows[-tail:]


def _samples(i, final, tail):
    rows = _trace(i, final, 500)
    return dict(rows=rows[-tail:], decisions=recent_decisions([], rows[:-tail]))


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
            title, final = _TASKS[i][:2]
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
                    **_samples(i, final, args.tail),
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
                        progress={
                            "status": status,
                            "through": final if status == "finished" else final - 12,
                        },
                        **_samples(task, final, args.tail),
                    )
                )
        src.ingest(dict(time=now, runs=runs, gpus=gpus))
        groups.append(src)
    return groups
