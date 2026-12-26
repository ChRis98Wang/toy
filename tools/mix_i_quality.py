"""Offline Mix I checks for the 50,000-iteration experiment. No simulator imports."""
import json
import math
from pathlib import Path


LEVELS = (16, 24, 48, 80)
IMPACT_ARMS = {"C0": [], "P": ["precision"], "S": ["swing"], "W": ["wheel"]}


_FAULTS = ("faults", "numeric_reset", "epa_reset", "excluded_lanes", "lab_epa_hits",
           "lab_badqacc_hits", "lab_nonfinite_hits", "mix_i_greedy_faults", "mix_i_ppo_faults")
_COUNTS = ("greedy_episodes", "ppo_episodes", "point_draws")


def _number(row, key, low=0, high=math.inf):
    value = row.get(key)
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Missing or invalid {key}: {value!r}")
    return value


def _expect(row, **expected):
    for key, value in expected.items():
        if row.get(key) != value or (type(value) is bool and row[key] is not value):
            raise ValueError(f"Expected {key}={value!r}, got {row.get(key)!r}")


def _faults(row):
    for key in _FAULTS:
        if row.get(key, 0) != 0:
            raise ValueError(f"Simulation fault {key}={row[key]}")


def _training_row(row, i):
    layout, step = divmod(i - 1, 25)
    phase, teacher, explore = (("early", .30, .20) if i <= 500 else
                               ("middle", .10, .40) if i <= 1500 else ("late", 0., .60))
    full, heavy = (1., 1.) if layout // 12 % 2 else (.75, .70)
    _expect(row, iteration=i, mix_i="mix_i_v1", impact_version="impact_v3", student_phase="joint", mixed_until=50_000,
            mixed_phase=phase, mixed_layout=layout, mixed_layout_step=step,
            teacher_probability=teacher, mix_i_ppo_target=explore, sync_read=True,
            dr_profile="deploy", vision_dr="v25",
            dr_physics_full_target=full, dr_vision_heavy_target=heavy)
    n = _number(row, "num_envs", 1024)
    for key, fraction in (("teacher_fraction", teacher), ("mix_i_ppo_fraction", explore)):
        if abs(_number(row, key, 0, 1) - round(n * fraction) / n) > 1e-6:
            raise ValueError(f"{key} does not match the scheduled lane count")
    _number(row, "loss", -math.inf)
    _number(row, "grad_norm")
    _number(row, "student_updates", 1)
    _faults(row)
    for key in ("teacher_only", "student_only"):
        _expect(row[key], faults=0)

    # At a fresh reset, shares are independent draws. Later observations can
    # be skewed by different episode lengths in the weak and strong domains.
    if step or "dr_vision_ramp" in row:
        _expect(row, dr_vision_ramp=1.)
    for key, target in (("dr_physics_full_share", full), ("dr_vision_heavy_share", heavy)):
        if not step and key == "dr_vision_heavy_share" and key not in row:
            continue
        share = _number(row, key, 0, 1)
        tolerance = 6 * math.sqrt(target * (1 - target) / n)
        if not share or ((not step or target == 1) and abs(share - target) > tolerance):
            raise ValueError(f"{key} inconsistent with {target}")
    if step:  # The first exposure and feedback samples may still be warming up.
        delay = _number(row, "dr_feedback_ms_mean", 0, 20)
        for key in ("dr_imu_ms_mean", "dr_encoder_ms_mean"):
            if _number(row, key, 0, 20) <= delay:
                raise ValueError(f"No short-delay sensor path in {key}")
        if not (_number(row, "dr_tof_fresh_hz") and _number(row, "dr_tof_age_ms_mean")
                and _number(row, "dr_tof_mount_mm_max") > 3 and _number(row, "dr_payload_kg_max") > 1):
            raise ValueError("Missing Mix I ToF or payload randomization")
        if abs(_number(row, "dr_vision_strength_mean") - row["dr_vision_heavy_share"]) > 1e-6:
            raise ValueError("Heavy vision below full strength")


def _count(row, key, high=math.inf):
    value = _number(row, key, 0, high)
    if int(value) != value:
        raise ValueError(f"Noninteger {key}")
    return int(value)


def _impact_activity(row, term, totals):
    key = "mix_i_cost_" + term
    cost, samples = _number(row, key), _count(row, "ppo_samples")
    if cost and not samples:
        raise ValueError(f"{key} without PPO samples")
    # Rollout logs the mean over the exact policy mask used by PPO.
    totals["cost_sum"] += cost * samples
    totals["ppo_samples"] += samples
    totals["active_iterations"] += int(cost > 0)
    if key + "_ticks" not in row:
        # Legacy per_leg_v1 snapshots have means only. Never report partial counts.
        totals["active_ticks"] = None
        if term == "precision":
            totals.update(observed=None, expected=None)
        return
    ticks = _count(row, key + "_ticks", samples)
    if bool(ticks) != bool(cost):
        raise ValueError(f"Inconsistent {key} and activation count")
    if totals["active_ticks"] is not None:
        totals["active_ticks"] += ticks
    if term == "precision":
        expected = _count(row, "mix_i_precision_expected")
        observed = _count(row, "mix_i_precision_observed", expected)
        if ticks > observed:
            raise ValueError("More precision activations than observed landings")
        if totals["active_ticks"] is not None:
            totals["observed"] = totals.get("observed", 0) + observed
            totals["expected"] = totals.get("expected", 0) + expected


def check_run(path: Path, through: int, *, impact_terms=None, require_active=True) -> dict:
    """Validate an exact training prefix. Count completed episodes over whole layouts."""
    if type(through) is not int or not 1 <= through <= 50_000:
        raise ValueError("Expected through in 1..50000")
    totals = dict.fromkeys(_COUNTS, 0)
    activity = {term: dict(active_iterations=0, active_ticks=0, cost_sum=0., ppo_samples=0)
                for term in impact_terms or ()}
    margin, i = math.inf, 0
    try:
        with (path / "metrics.jsonl").open(encoding="utf-8") as lines:
            for i, line in enumerate(lines, 1):
                row = json.loads(line)
                _training_row(row, i)
                if impact_terms is not None:
                    if row.get("impact_terms", []) != impact_terms or (impact_terms and
                            row.get("impact_revision") != "per_leg_v1"):
                        raise ValueError(f"Wrong impact objective at iteration {i}")
                    for term in ("precision", "swing", "wheel"):
                        key = "mix_i_cost_" + term
                        if term in impact_terms:
                            _impact_activity(row, term, activity[term])
                        elif key in row or key + "_ticks" in row:
                            raise ValueError(f"Unexpected {key} at iteration {i}")
                if i % 25 == 1:
                    layout = dict.fromkeys((*_COUNTS, "ppo_samples", "tof_stress"), 0)
                for key in _COUNTS:
                    value = _count(row, "mix_i_" + key)
                    totals[key] += value
                    layout[key] += value
                layout["ppo_samples"] += _number(row, "ppo_samples")
                if i % 25 != 1 or "dr_tof_stress_share" in row:
                    layout["tof_stress"] += _number(row, "dr_tof_stress_share", 0, 1)
                if not i % 25:
                    for key, value in layout.items():
                        if not value:
                            raise ValueError(f"Empty {key} across layout {row['mixed_layout']}")
                if "device_free_before_trim_mib" in row:
                    margin = min(margin, _number(row, "device_free_before_trim_mib"))
                for stage in ("device_sample_used_mib", "device_update_used_mib"):
                    if stage in row:
                        total = _number(row, "device_total_mib")
                        margin = min(margin, total - _number(row, stage, 0, total))
    except (OSError, KeyError, TypeError, AttributeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}/metrics.jsonl line {i}: {exc}") from exc
    if i != through:
        raise ValueError(f"Expected {through} iterations, read {i}")
    if "precision" in activity:
        p = activity["precision"]
        p["coverage"] = p["observed"] / p["expected"] if p["expected"] else None
    inactive = [name for name, data in activity.items() if not data["active_iterations"]]
    warnings = []
    if inactive:
        message = f"No positive PPO cost across {through} iterations for {inactive}"
        if require_active:
            raise ValueError(message)
        warnings.append(message)
    if margin < 1536:
        warnings.append(f"Low GPU margin ({margin:.1f} MiB)")
    return dict(through=i, layouts=i // 25, **totals, warnings=warnings,
                inactive_terms=inactive, impact_activity=activity,
                min_gpu_margin_mib=round(margin, 1) if math.isfinite(margin) else None)


def _evaluation(report):
    _expect(report, mode="student", dr="deploy", vision_dr="v25", eval_full_dr=True,
            mix_i_dr=True, physics_full_probability=1., vision_heavy_probability=1.)
    n = _number(report, "num_envs", 1)
    _number(report, "toys")
    result, = report["results"]
    seeds = []
    for row in result["layouts"]:
        _expect(row, episodes=n, faults=0)
        _faults(row)
        seeds.append(_number(row, "seed"))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Empty or repeated evaluation seeds")
    summary = result["summary"]
    episodes = len(seeds) * n
    _expect(summary, episodes=episodes, faults=0)
    _faults(summary)
    values = {key: _number(summary, key) for key in ("events_per_episode", "mean_peak_n")}
    values["first_forward_mps"] = _number(summary, "first_forward_mps", -math.inf)
    for key, rate in (("goals", "goal_rate"), ("clean_goals", "clean_goal_rate"),
                      ("gentle_goals", "gentle_goal_rate"), ("falls", "fall_rate"),
                      ("wheel_hard_episodes", "wheel_hard_rate"), ("rear_hard_episodes", "rear_hard_rate")):
        if key.endswith("_episodes") and key not in summary:
            continue
        values[key] = _number(summary, key, 0, episodes)
        values[rate] = values[key] / episodes
        if rate in summary and not math.isclose(_number(summary, rate, 0, 1), values[rate], abs_tol=1e-6):
            raise ValueError(f"Inconsistent {rate}")
    return seeds, values


def compare(base: dict, current: dict) -> dict:
    """Return current minus baseline. Rates are fractions and peak force is in N."""
    try:
        seeds, before = _evaluation(base)
        other, after = _evaluation(current)
        if seeds != other:
            raise ValueError("Different evaluation seeds")
        for key in ("toys", "num_envs", "toy_shapes", "episode_seconds", "start_mode", "finish_lead_m",
                    "fan_fov_deg", "contact_cone", "vision_geometry", "vision_seed_mode"):
            if base.get(key) != current.get(key):
                raise ValueError(f"Different evaluation {key}")
        delta = {key: after[key] - value for key, value in before.items() if key in after}
        # A single lucky layout should not be enough to authorize a long run.
        wins = 0
        for a, b in zip(base["results"][0]["layouts"], current["results"][0]["layouts"], strict=True):
            wins += (_number(b, "events_per_episode") < _number(a, "events_per_episode")
                     and _number(b, "mean_peak_n") < _number(a, "mean_peak_n"))
        delta["paired_wins"] = wins
        for key in ("events_per_episode", "mean_peak_n"):
            delta[key + "_reduction"] = -delta[key] / before[key] if before[key] else 0.
        return delta
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Invalid evaluation: {exc}") from exc
