"""Bounded, separate duration study for a frozen E or I handoff. No automatic promotion."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

if __package__:
    from . import fork_risk_map, map_six_design as design, mix_i_batch as batch, mix_i_timeline_report
    from .mix_i_quality import LandingWindow
else:
    import fork_risk_map
    import map_six_design as design
    import mix_i_batch as batch
    import mix_i_timeline_report
    from mix_i_quality import LandingWindow

ROOT = batch.ROOT
ARMS = fork_risk_map.MODES
STOPS = (1800, 2400, 3000, 6000, 12000, 24000, 36000, 50000)
LAYOUTS, LANES = 10, 128
require = batch.require


def screen(delta, through):
    """Independent research screen. Never change a six-card handoff verdict."""
    require(set(delta) == set(batch.LEVELS) and through in STOPS, "Incomplete checkpoint comparison")

    def worse(row, key, floor):
        # Zero baseline is reported as zero relative reduction by compare().
        return (row[key] > floor + 1e-12
                and (row[key + "_reduction"] == 0 or row[key + "_reduction"] < -.10 - 1e-12))

    failures, wins = [], []
    for n, row in delta.items():
        for key, limit in (("goal_rate", -.05), ("gentle_goal_rate", -.05), ("first_forward_mps", -.05)):
            if row[key] < limit - 1e-12:
                failures.append(f"{n}/{key}")
        if row["fall_rate"] > .02 + 1e-12:
            failures.append(f"{n}/fall_rate")
        for key, floor in (("events_per_episode", .1), ("mean_peak_n", 5.)):
            if worse(row, key, floor):
                failures.append(f"{n}/{key}")
        if (n >= 24 and row["paired_wins"] >= 6 and row["events_per_episode_reduction"] >= .10
                and row["mean_peak_n_reduction"] >= .05 and row["wheel_hard_rate"] <= 0):
            wins.append(n)
    if failures:
        return False, "Regression: " + ", ".join(failures)
    if through >= 6000 and len(wins) < 2:
        return False, f"Insufficient consistent improvement. Qualifying levels: {wins}"
    if through == STOPS[-1]:
        return True, "Duration study completed. No automatic handoff."
    return True, f"Passed stage screen. Qualifying levels: {wins}"


def validate(records, iteration, seed, fingerprint):
    """Validate cached and new measurements alike before they can unlock training."""
    require(set(records) == set(batch.LEVELS), "Incomplete evaluation")
    summaries = {}
    for n, record in records.items():
        item, = record["results"]
        rows, totals = item["layouts"], item["summary"]
        require(record["toys"] == n and record["num_envs"] == LANES and record["start_mode"] == "standard"
                and record.get("mode") == "student" and record.get("dr") == "deploy"
                and record.get("vision_dr") == "v25" and record.get("eval_full_dr") is True
                and record.get("mix_i_dr") is True and record.get("physics_full_probability") == 1.
                and record.get("vision_heavy_probability") == 1.
                and record.get("student_only") is True and record.get("policy_mode") == "checkpoint"
                and record.get("policy_overrides") == {} and record["sync_read"]
                and record["vision_seed_mode"] == "layout"
                and item["sha256"] == fingerprint and item["iteration"] == iteration
                and [r["seed"] for r in rows] == list(range(seed, seed + LAYOUTS)), "Unmatched evaluation")
        for row in rows:
            audit = row["control_audit"]
            ticks = audit["control_ticks"]
            require(row["start_mode"] == "standard" and type(ticks) is int and ticks > 0
                    and audit["source"] == "student.act" and audit["checked_at"] == "before_actuator_delay"
                    and audit["teacher_commands"] == 0 and audit["student_commands"] == ticks * LANES,
                    "Student action audit failed")
        for key in ("falls", "goals", "gentle_goals", "wheel_hard_episodes"):
            require(totals[key] == sum(row[key] for row in rows), f"Invalid total: {key}")
        distance = totals["first_dx_m"]
        require(math.isfinite(distance), "Missing net distance")
        summaries[n] = dict(totals, events_per_net_x_m=(
            totals["events_per_episode"] * totals["episodes"] / distance if distance > 0 else None))
    return summaries


def inputs(trial, out, seed, policy="screened", *, arm="legacy", gpu=None, suite="map", continuous=False):
    """Bind the study to the original baseline, 1800 checkpoint and audited checkout."""
    require(not continuous or policy == "fixed-budget", "--continuous requires --policy fixed-budget")
    require(suite in design.SUITES and (trial.name, arm) in design.SUITES[suite].values()
            and policy in ("screened", "fixed-budget"), "Unknown study")
    require(trial.name in ("E", "I") and not out.is_relative_to(trial) and not trial.is_relative_to(out),
            "Use a separate output directory outside the original E/I trial")
    require(0 <= seed <= 2**31 - LAYOUTS and not set(range(seed, seed + LAYOUTS)).intersection(
            range(890001, 890004)), "Use new validation seeds")
    info, prior = batch.read(trial / "manifest.json"), batch.read(trial / "report-1800.json")
    require(info["branch"] == "experiment/toy-distill-" + batch.TRIALS[trial.name][1]
            and prior["health"]["through"] == 1800, "Not an E/I 1800 report")
    require(not batch.git("status", "--porcelain", "--untracked-files=no"), "Use a clean checkout")
    require(batch.digest(ROOT / "assets/t1.xml") == info["robot"], "Wrong robot XML")
    for path, expected in (("source.pt", info["source"]), ("train/frozen_teacher.pt", info["teacher"]),
                           ("train/latest.pt", prior["checkpoint"])):
        require(batch.digest(trial / path) == expected, f"Changed input: {path}")
    student = batch.digest(trial / "student-1800.pt")
    require(student == batch.digest(trial / "train/student.pt") == prior.get("student", student),
            "Changed student export")
    for n in batch.LEVELS:
        item, = batch.read(trial / f"eval-1800-{n}/evaluation.json")["results"]
        require(item["iteration"] == 1800 and item["sha256"] == student, "Wrong original evaluation")
    # Keep historical map manifests byte-for-byte compatible.
    study = {} if suite == "map" else {"suite": suite}
    if continuous:
        study["continuous"] = True
    return dict(**study, trial=trial.name, arm=arm, gpu=gpu, seed=seed, policy=policy, layouts=LAYOUTS, num_envs=LANES, source=info["source"],
                source_iteration=info["iteration"], teacher=info["teacher"], robot=info["robot"],
                mesh=info["mesh"], original_verdict=prior["verdict"], original_student=student,
                original_checkpoint=prior["checkpoint"], code=batch.git("rev-parse", "HEAD"))


def event(out, name, **fields):
    line = dict(utc=datetime.now(timezone.utc).isoformat(), event=name, **fields)
    with (out / "events.jsonl").open("a", encoding="utf-8") as log:
        print(json.dumps(line, ensure_ascii=False, allow_nan=False), file=log)


def check_config(cfg, identity, arm):
    """Verify both the original and the resumed policy, including partial-stage recovery."""
    target = design.ARMS[arm]
    require(cfg["initial_student"]["sha256"] == identity["source"]
            and cfg["teacher_sha256"] == identity["teacher"] and cfg["robot_sha256"] == identity["robot"]
            and cfg.get("risk_map_mode", "legacy") == target.map_mode.split("-")[0]
            and cfg.get("field_rank") == ("swept_v1" if target.field_rank else "off")
            and cfg.get("fade_distill") == target.fade_version
            and cfg.get("risk_field_mode") == "future"
            and cfg["mixed_variant"] == ("E" if identity["trial"] == "E" else "F")
            and cfg["ppo_reward"] == "impact_v3" and cfg["seed"] == 31517 and cfg["num_envs"] == 1024
            and cfg["steps"] == 128 and cfg["layout_iters"] == 25 and cfg["mixed_schedule"]["end"] == 50000,
            "Unexpected training lineage, map or schedule")
    if identity.get("suite") == "fade":
        require(cfg.get("action_profile") == target.profile(identity["trial"])
                and cfg.get("dr_profile") == "deploy" and cfg.get("vision_dr") == "v25" and cfg.get("progressive_dr")
                and cfg.get("mix_i") == "mix_i_v1" and cfg.get("ppo") and cfg.get("candidate_use_risk") is True,
                "Unexpected action profile, PPO or randomization")


def check_run(folder, step, identity):
    """Audit the fork in the existing log scan. Never require new fields in the source prefix."""
    if step <= 1800 or identity.get("suite") != "fade":
        return batch.check_run(folder, step)
    from forget_me_not.t1.distill_fade import teacher_scale

    target = design.ARMS[identity["arm"]]
    profile = target.profile(identity["trial"])
    landing = LandingWindow()

    def check(row):
        scale = teacher_scale(row["iteration"]) if target.fade_distill else 1.
        require(row.get("fade_distill") == target.fade_version and row.get("imitation_scale") == scale
                and row.get("action_profile") == profile and row.get("risk_map_mode") == target.map_mode
                and row.get("field_rank") == "swept_v1", "Unexpected training objective or action profile")
        if row["iteration"] > step - 600:
            landing.add(row)

    health = batch.check_run(folder, step, postfork_check=check)
    health.update(imitation_scale=teacher_scale(step) if target.fade_distill else 1., landing=landing.summary())
    return health


def verify_training(folder, step, identity):
    import torch

    health = check_run(folder, step, identity)
    require((health["min_gpu_margin_mib"] or 0) >= 1536, "Missing or insufficient GPU margin")
    ck = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    cfg = ck["config"]
    check_config(cfg, identity, "legacy" if step == 1800 else identity["arm"])
    require(ck["iteration"] == ck["mix_g"]["iteration"] == step, "Wrong training checkpoint")
    export = torch.load(folder / "student.pt", map_location="cpu", weights_only=True)
    require(export["iteration"] == step and export["config"] == cfg
            and all(export[key] == ck[key] for key in ("format", "profile", "frequency"))
            and export["student"].keys() == ck["student"].keys()
            and all(torch.equal(value, ck["student"][key]) for key, value in export["student"].items()),
            "Student export does not match the joint checkpoint")
    return health


def recover(folder, identity, start, stop, provenance):
    """Only an explicit new invocation may resume a partial duration run."""
    import torch
    from forget_me_not.t1.distill import _training_lock

    with _training_lock(folder):
        path = folder / "latest.pt"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        step, cfg = ck["iteration"], ck["config"]
        check_config(cfg, identity, identity["arm"])
        require(start <= step <= stop and batch.digest(folder / "frozen_teacher.pt") == identity["teacher"]
                and ck["mix_g"] == dict(version="mix_i_v1", seed=31517, layout_iters=25,
                                        until=50000, iteration=step)
                and {"optimizer", "student", "auxiliary"} <= ck.keys(), "Invalid recovery checkpoint")
        if step == stop:
            return None
        require(step % 25 == 0, "Only resume at a complete layout")
        if step == start:
            require(batch.digest(path) == provenance["fork_sha256"], "Changed starting checkpoint")
        metrics = folder / "metrics.jsonl"
        with metrics.open("rb") as log:
            for i in range(1, step + 1):
                row = log.readline()
                require(row.endswith(b"\n") and json.loads(row)["iteration"] == i, f"Missing iteration {i}")
            if log.tell() < os.fstat(log.fileno()).st_size:
                with tempfile.NamedTemporaryFile(dir=folder, prefix="uncommitted-", delete=False) as tail:
                    shutil.copyfileobj(log, tail)
                    tail.flush()
                    os.fsync(tail.fileno())
                    keep = os.fstat(log.fileno()).st_size - tail.tell()
                with metrics.open("r+b") as aligned:
                    aligned.truncate(keep)
                event(folder.parent, "archived_tail", path=tail.name, iteration=step)
        health = check_run(folder, step, identity)
        require((health["min_gpu_margin_mib"] or 0) >= 1536, "Unsafe recovery margin")
        mesh = ["--robot-mesh-dir", identity["mesh"]] if identity["mesh"] else []
        return ["resume", "--resume", path, "--preset", cfg["preset"], "--fast-distill",
                "--teacher-sha256", identity["teacher"], "--vision-dr", "v25", "--layout-iters", 25,
                *batch.COMMON, "--stop-after", stop, *mesh]


def stage(trial, out, identity, uid, step, previous):
    """Fork once per stage. A failed process never retries or overwrites its predecessor."""
    if step == 1800:
        return trial / "train", trial / "student-1800.pt"
    require(previous["may_continue"] is True, "Review the previous diagnostic stage")
    start = previous["through"]
    src = trial / "train" if start == 1800 else out / f"train-{start}"
    folder = out / f"train-{step}"
    require(batch.digest(src / "latest.pt") == previous["checkpoint"]
            and batch.digest(src / "metrics.jsonl") == previous["metrics_sha256"], "Changed predecessor")
    complete = (out / f"timeline-{step}.json").exists()
    if complete:
        require(folder.is_dir(), f"Missing previously evaluated stage {step}, refusing to repeat training")
    cmd = None
    target = design.ARMS[identity["arm"]]
    if not folder.exists():
        mesh = Path(identity["mesh"]) if identity["mesh"] else None
        cmd = fork_risk_map.fork(src / "latest.pt", folder, mesh, map_mode=target.map_mode,
                                 single_lock=target.single_lock, fade_distill=target.fade_distill,
                                 extra_iters=step - start, source_sha256=previous["checkpoint"])
        batch.pin(src / "metrics.jsonl", folder / "metrics.jsonl")
        require(batch.digest(folder / "metrics.jsonl") == previous["metrics_sha256"], "Metrics changed")
        cmd = cmd[2:]
    provenance = batch.read(folder / "provenance.json")
    require(provenance["source_sha256"] == previous["checkpoint"] and provenance["stop_after"] == step
            and provenance["risk_map_mode"] == target.map_mode
            and provenance.get("fade_distill") == target.fade_version, "Mismatched fork")
    if identity.get("suite") == "fade":
        require(provenance["action_profile"] == target.profile(identity["trial"])
                and provenance["field_rank"] == "swept_v1", "Unexpected fork action profile or scoring")
    if cmd is None and not complete:
        cmd = recover(folder, identity, start, step, provenance)
    if cmd:
        event(out, "train", through=step, parent=previous["checkpoint"], gpu=uid,
              command=list(map(str, cmd)))
        batch.command(out, uid, folder.name, cmd, checkout=ROOT)
    return folder, folder / "student.pt"


def continuous_targets(out, through):
    """Revalidate explicitly completed targets, then train in one span. Never fork past a partial run."""
    require(through in STOPS[1:], "Choose a continuous target above 1800")
    prior = []
    for step in STOPS[1:]:
        if (out / f"timeline-{step}.json").exists():
            require(step <= through, f"Study already reached {step}, refusing to rewind")
            if step < through:
                prior.append(step)
        elif (out / f"train-{step}").exists():
            require(step == through, f"Finish the interrupted target {step} before changing --through")
    return (*prior, through)


def study(trial, out, identity, uid, through, *, registry=False):
    """Recompute decisions from validated measurements. Never accept a hand-edited pass."""
    manifest = out / "timeline.json"
    if not manifest.exists():
        require(not any(out.iterdir()), "Use a fresh duration study directory")
        batch.write(manifest, identity)
    require(batch.read(manifest) == identity, "Study inputs changed")
    event(out, "start", **identity, requested=through, gpu_uuid=uid)
    mesh = ["--robot-mesh-dir", identity["mesh"]] if identity["mesh"] else []
    protocol = dict(checkout=ROOT, seed=identity["seed"], layouts=LAYOUTS, vision_seed_mode="layout")
    base = None
    previous, reports = None, []
    steps = STOPS
    if identity.get("continuous"):
        require(identity["policy"] == "fixed-budget", "Screened runs require intermediate evaluations")
        steps = continuous_targets(out, through)
        # inputs() and verify_training() already audited the original joint checkpoint.
        # This is a fork parent only. Do not manufacture a passing 1800 evaluation.
        previous = dict(through=1800, may_continue=True, checkpoint=identity["original_checkpoint"],
                        metrics_sha256=batch.digest(trial / "train/metrics.jsonl"))
    for step in steps:
        target = out / f"timeline-{step}.json"
        folder, export = stage(trial, out, identity, uid, step, previous)
        health = verify_training(folder, step, identity)
        student = batch.digest(export)
        if step == 1800:
            require(student == identity["original_student"]
                    and batch.digest(folder / "latest.pt") == identity["original_checkpoint"],
                    "Original 1800 checkpoint has changed")
        # Defer even the matched source evaluation until the first requested checkpoint.
        if base is None:
            base = batch.assess(out, uid, trial / "source.pt", "source", mesh, **protocol)
            baseline = validate(base, identity["source_iteration"], identity["seed"], identity["source"])
        records = batch.assess(out, uid, export, step, mesh, **protocol)
        now = validate(records, step, identity["seed"], student)
        active = design.treatment(identity["arm"], step)
        require(all(r.get("map_mode") == active.map_mode.split("-")[0]
                    and r.get("field_rank") is active.field_rank
                    for r in records.values()), "Evaluation map differs from the training checkpoint")
        if identity.get("suite") == "fade":
            require(all(r.get("action_profile") == active.profile(identity["trial"]) for r in records.values()),
                    "Evaluation action profile differs from the training checkpoint")
        delta = {n: batch.compare(base[n], records[n]) for n in batch.LEVELS}
        by_layout = {}
        for n in batch.LEVELS:
            pairs = zip(base[n]["results"][0]["layouts"], records[n]["results"][0]["layouts"], strict=True)
            by_layout[n] = [dict(seed=a["seed"], observed_events=b["events_per_episode"],
                                 observed_peak_n=b["mean_peak_n"], extra_falls=b["falls"] - a["falls"],
                                 extra_goals=b["goals"] - a["goals"],
                                 events_per_episode=b["events_per_episode"] - a["events_per_episode"],
                                 mean_peak_n=b["mean_peak_n"] - a["mean_peak_n"]) for a, b in pairs]
            before, after = baseline[n]["events_per_net_x_m"], now[n]["events_per_net_x_m"]
            delta[n]["events_per_net_x_m"] = after - before if None not in (before, after) else None
        passed, reason = screen(delta, step)
        eligible = step != STOPS[-1] and (passed or identity["policy"] == "fixed-budget")
        report = dict(**identity, through=step, base=baseline, current=now, delta=delta, by_layout=by_layout,
                      student=student, checkpoint=batch.digest(folder / "latest.pt"), health=health,
                      metrics_sha256=batch.digest(folder / "metrics.jsonl"), screen_passed=passed,
                      may_continue=eligible, decision=reason)
        cached = target.exists()
        if cached:
            require(batch.read(target) == json.loads(json.dumps(report)), "Inconsistent existing report")
        else:
            batch.write(target, report)
        reports.append(report)
        event(out, "revalidated" if cached else "evaluation", through=step, screen_passed=passed, decision=reason,
              may_continue=eligible, checkpoint=report["checkpoint"], student=student)
        page = target.with_suffix(".html")
        if not page.exists():
            page.write_text(mix_i_timeline_report.render(report), encoding="utf-8")
        if not any((out / f"timeline-{later}.json").exists() for later in STOPS if later > step):
            mix_i_timeline_report.publish(out, reports)
            if registry:
                from tools import map_six_report
                map_six_report.publish(out.parent, identity.get("suite", "map"))
        print(identity["trial"], step, reason, page, flush=True)
        if step == through or not eligible:
            event(out, "stopped" if step != through else "finished", through=step, screen_passed=passed)
            return step == through and (passed or identity["policy"] == "fixed-budget")
        previous = report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--trial", type=Path, required=True, help="Original E or I trial directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--through", type=int, choices=STOPS, default=1800)
    parser.add_argument("--seed", type=int, default=990101)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--arm", choices=tuple(design.ARMS), default="legacy")
    parser.add_argument("--suite", choices=tuple(design.SUITES), default="map")
    parser.add_argument("--registry", action="store_true", help="Maintain the paired six-card comparison")
    parser.add_argument("--continuous", action="store_true",
                        help="Fixed budget only. Train straight to --through before evaluating.")
    parser.add_argument("--expected-checkpoint", help="Pin the joint 1800 checkpoint across GPUs")
    parser.add_argument("--policy", choices=("screened", "fixed-budget"), default="screened",
                        help="fixed-budget records failed performance screens without promoting or stopping")
    a = parser.parse_args(argv)
    trial, out = a.trial.expanduser().resolve(strict=True), a.out.expanduser().resolve()
    require(not a.registry or out.name == f"{trial.name}-{a.arm}", "Wrong comparison directory")
    if a.registry:
        require(design.SUITES[a.suite].get(a.gpu) == (trial.name, a.arm), "Wrong registered GPU or arm")
    if a.continuous:
        continuous_targets(out, a.through)
    identity = inputs(trial, out, a.seed, a.policy, arm=a.arm, gpu=a.gpu, suite=a.suite, continuous=a.continuous)
    require(not a.expected_checkpoint or a.expected_checkpoint == identity["original_checkpoint"],
            "Starting checkpoint changed since preflight")
    if (out / "timeline.json").exists():
        require(batch.read(out / "timeline.json") == identity, "Study inputs changed")
    else:
        require(not out.exists() or not any(out.iterdir()), "Choose an empty study directory")
    verify_training(trial / "train", 1800, identity)
    print(f"{trial.name}: {a.policy}, {a.arm}, 10 layouts x 128, through {a.through}, {out}", flush=True)
    if a.action == "plan":
        return
    if a.gpu is None or a.gpu < 0:
        parser.error("run needs --gpu INDEX")
    uid = batch.gpu_uuid(a.gpu)
    require(uid.startswith("GPU-") and "/" not in uid, "Expected physical GPU UUID")
    locks = Path(tempfile.gettempdir()) / f"toy-mix-i-{os.getuid()}"
    locks.mkdir(mode=0o700, exist_ok=True)
    sys.path[:0] = [str(ROOT / "student"), str(ROOT)]
    with ExitStack() as stack:
        for path in (locks / uid, trial / "run.lock", out.with_name("." + out.name + ".lock")):
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(path.open("a"))
            # Sibling arms share only the immutable input. Original trainers take LOCK_EX.
            access = fcntl.LOCK_SH if path == trial / "run.lock" else fcntl.LOCK_EX
            fcntl.flock(handle, access | fcntl.LOCK_NB)
        require(batch.gpu_uuid(a.gpu) == uid, "GPU assignment changed")
        require(inputs(trial, out, a.seed, a.policy, arm=a.arm, gpu=a.gpu, suite=a.suite,
                       continuous=a.continuous) == identity,
                "Trial changed while acquiring locks")
        out.mkdir(exist_ok=True)
        try:
            ok = study(trial, out, identity, uid, a.through, registry=a.registry)
        except (Exception, KeyboardInterrupt) as error:
            if (out / "timeline.json").exists():
                event(out, "error", error=type(error).__name__, detail=str(error))
            raise
        if not ok:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
