"""Read-only Toy run discovery and incremental polling. Standalone, stdlib only."""

import csv
import fnmatch
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
import time
import zlib
from pathlib import Path

_SKIP = {
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    "checkpoints",
    "ckpts",
    "weights",
    "assets",
    "wandb",
    "dist",
    "build",
}
_TEXT = set(
    """
    stage gait source runner action_contract dr_profile reward_profile waypoint_mode lab_task toy_shapes
    actor_graph net_precision training_phase contact_course block_gate_result
    block_decision block_demotion_reason strict_decision strict_demotion_reason toy_risk risk_feedback
""".split()
)
# Keep enum order stable: the TensorBoard mirror serializes their indexes.
_DISTILL_STATES = {
    "course_decision": ("collect", "hold", "pass", "promote", "complete"),
    "task": ("toys-distill",),
    "curriculum": ("fixed", "progressive", "mixed"),
    "mixed_variant": ("A", "B", "C", "D", "E", "F", "H", "K"),
    "k_inputs": ("full", "lite", "pure", "space", "lead", "lead-space", "memory",
                 "concat", "map-concat", "wheel-risk"),
    "action_profile": ("base", "latest", "history", "full", "conditioned", "single_lock", "spatial_actor"),
    "risk_map_mode": ("legacy", "anchored"),
    "risk_field_mode": ("observe", "future"),
    "contact_cone": ("pyramidal", "elliptic"),
    "field_rank": ("swept_v1", "off"),
    "mixed_phase": ("early", "middle", "late", "warmup"),
    "student_phase": ("distill", "ppo", "joint"),
    "mix_i": ("mix_i_v1",),
    "adaptive_distill": ("adaptive_v1", "adaptive_v2"),
    "start_mode": ("mixed", "standard", "approach"),
    "mix_g_decision": ("collect", "warmup", "handoff", "insufficient", "fault",
                       "coverage", "hold", "pass", "promote", "autonomous"),
    "profile": ("small", "paper", "m"),
    "vision_dr": ("off", "v25"),
    "vision_seed_mode": ("legacy", "layout"),
    "course_reference_rejected": ("faults", "zero_gentle_goals"),
    "rl_finetune": ("student_ppo_v1",),
    "critic": ("standard", "privileged", "privileged-split"),
    "motion_k": ("motion_v1",),
    "risk_grad_mode": ("shared", "isolated", "partial"),
    "action_risk": ("action_risk_v1", "action_risk_multistep_sole_v1"),
    "parallel_footholds": ("parallel_toy_sole_leg_v1", "path_toy_sole_leg_v2"),
    "risk_field_target": ("sole_toy_on_landing_v1", "sole_achieved_leg_attempted_v1", "sole_20mm_path_200ms"),
    "landing_memory": ("transformer_v1", "five_channel_transformer_v1", "candidate_transformer_v2"),
    "motion_decision": ("collect", "passed", "hold", "invalid", "handoff", "promote", "weak", "recover", "legacy_split"),
    "gait_decision": ("collect", "invalid", "hold", "pass", "fade", "promote", "stable"),
    "impact_version": ("impact_v2", "impact_v3"),
    "diagnostic_scope": ("local",),
    "anticipation_scope": ("global",),
}
# FMN counts completed episodes by controller, separately from mixed rollouts.
_DISTILL_GROUPS = ("student_only", "teacher_only")
_DISTILL_SCORES = frozenset(
    """
    episodes goals clean_goals gentle_goals falls outside timeouts faults
    arrival_events_only arrival_peak_only arrival_both
    goal_rate clean_goal_rate gentle_goal_rate events_per_episode mean_peak_n
""".split()
)
_MAX_BYTES = 32 * 1024 * 1024
_DECISION_LIMIT = 8
_CLOSED = re.compile(
    rb'"(?:strict|block)_decision"\s*:\s*"(?:hold|promote|demote)"'
    rb'|"mix_g_decision"\s*:\s*"(?:handoff|insufficient|fault|coverage|hold|pass|promote)"'
    rb'|"course_decision"\s*:\s*"(?:hold|pass|promote|complete)"'
)
# Only a small projection leaves the sampler for decisions before the chart tail.
# In particular, never emit source hashes, arbitrary log text or per-step tensors.
_WINDOW_FIELDS = frozenset(
    """
    iteration seed stage toys training_phase contact_course continue_on_contact gait
    lab_task toy_shapes fan_fov_deg finish_lead_m precision_weight gait_hz stance_duty
    teacher_speed teacher_speed_cap next_teacher_speed adaptive_speed
    speed_start_layout speed_start_mps speed_ramp_windows
    reward_profile dr_profile waypoint_mode action_contract wheel_wm_version toy_limit_n
    risk_feedback toy_risk event_weight effective_event_weight start_line_probability
    applied_start_line_probability num_envs rollout actor_lr contact_cost_scale extend_iteration
    wm_batch configured_imagination_batch configured_microbatch net_precision actor_graph bptt_steps
    wm_window imagination_batch imagination_microbatch actor_input_dim gait_reward_version
    strict_window strict_episodes strict_successes strict_pending strict_success_rate
    strict_level strict_decision strict_next_toys strict_demote_guard strict_demotion_reason
    strict_complete strict_streak strict_rate_min strict_rate_max
    block_episodes block_goal_rate block_clean_goal_rate block_gentle_goal_rate
    block_mean_toy_events block_mean_peak_force_n block_events_per_net_m
    block_gate_result block_required_gentle_rate block_mean_events_limit block_mean_peak_limit_n
    block_elapsed_s block_min_seconds block_decision block_next_toys block_demote_guard
    block_demotion_reason block_streak block_impact_streak
    task curriculum profile vision_dr vision_seed_mode teacher_iteration teacher_toys course_max_toys
    course_window course_required_streak course_reference_applied course_reference_rejected
    level next_level next_toys course_decision course_goal_min course_gentle_min course_streak
    window_episodes window_goal_rate window_gentle_rate window_faults
    adaptive_distill student_phase mixed_variant mix_g_stage mix_g_next_stage mix_g_decision mix_g_streak
    start_mode mix_v2_full_exam mix_v2_dr_verified mix_v2_demoted mix_v2_global_stage
""".split()
)


def recent_decisions(previous, rows):
    """A repeated iteration replaces its old decision, even if no longer closed."""
    kept = {r["iteration"]: r for r in previous}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("iteration")) is not int:
            continue
        i = row["iteration"]
        if any(
            row.get(key) in ("hold", "promote", "demote")
            for key in ("strict_decision", "block_decision")
        ) or row.get("course_decision") in _DISTILL_STATES["course_decision"][1:] or (
            row.get("mix_g_decision") in _DISTILL_STATES["mix_g_decision"][2:-1]
        ):
            kept[i] = {
                k: v
                for k, v in row.items()
                if k in _WINDOW_FIELDS
                and (v is None or type(v) in (str, int, float, bool))
            }
        else:
            kept.pop(i, None)
    return [kept[i] for i in sorted(kept)[-_DECISION_LIMIT:]]


def _roots(pattern):
    """Expand one path component at a time without following globbed links."""
    path = Path(pattern).expanduser()
    if ".." in path.parts or "**" in str(path):
        raise ValueError("请指定训练目录，路径中不要使用 .. 或 **")
    if not path.is_absolute():
        path = Path.cwd() / path
    roots = [Path(path.anchor)]
    for part in path.parts[1:]:
        matches = []
        for parent in roots:
            if any(c in part for c in "*?["):
                with os.scandir(parent) as entries:
                    matches.extend(
                        parent / e.name
                        for e in entries
                        if not e.name.startswith(".")
                        and fnmatch.fnmatchcase(e.name, part)
                        and e.is_dir(follow_symlinks=False)
                    )
            else:
                child = parent / part
                if not child.is_symlink() and child.is_dir():
                    matches.append(child)
        if len(matches) > 512:
            raise ValueError("通配符匹配超过 512 个目录，请缩小范围")
        roots = matches
    return roots


def _discover(pattern, depth, limit, warnings, exclude=None):
    roots = _roots(pattern)
    if not roots:
        warnings.append("目录不存在、是符号链接或没有匹配的路径")
    pending = [(p, 0) for p in roots]
    found, scanned = [], 0
    while pending:
        path, level = pending.pop()
        if exclude and (str(path) == exclude or str(path).startswith(exclude + "/")):
            continue
        scanned += 1
        if scanned > 4096:
            warnings.append("已扫描 4096 个目录，请缩小范围")
            break
        children, repo = [], False
        metrics = progress = events = None
        has_json = has_events = False
        try:
            with os.scandir(path) as entries:
                for e in entries:
                    if e.name == ".git":
                        repo = True
                    if e.name.startswith(".") or e.name in _SKIP:
                        continue
                    if e.name in (
                        "metrics.jsonl",
                        "progress.json",
                    ) or e.name.startswith("events.out.tfevents."):
                        if not e.is_file(follow_symlinks=False):
                            continue
                        info = e.stat(follow_symlinks=False)
                        mtime = info.st_mtime
                        if e.name == "metrics.jsonl":
                            metrics = mtime
                            has_json = info.st_size > 0
                        elif e.name == "progress.json":
                            progress = mtime
                        else:
                            events = max(events or 0, mtime)
                            has_events |= info.st_size > 0
                    elif level < depth and e.is_dir(follow_symlinks=False):
                        children.append(e.name)
        except OSError as exc:
            warnings.append("无法扫描 %s (%s)" % (path.name, exc.strerror))
            continue
        if metrics is not None or progress is not None or events is not None:
            # Archived FMN runs may retain an empty JSONL placeholder alongside
            # native TensorBoard data. Prefer JSONL again once it has content.
            native = events is not None and (metrics is None or (has_events and not has_json))
            stamp = max(progress or 0, events if native else (metrics or 0))
            found.append((stamp, path, metrics is not None and not native, native))
        # Never crawl an entire checkout when only its output trees are relevant.
        pending.extend(
            (path / d, level + 1)
            for d in children
            if not repo or d in ("runs", "logs", "outputs", "tensorboard")
        )
    if limit is not None and len(found) > limit:
        warnings.append("发现 %d 个任务，只列出最近 %d 个" % (len(found), limit))
    return sorted(found, reverse=True)[:limit]


def _open(path):
    # Recheck after discovery. A replaced FIFO must not block the sampler.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("不是普通文件")
    return os.fdopen(fd, "rb")


_PAIR_FILE = "toy-risk-pairs.json"
_PAIR_MASKS = ("memory", "time", "space", "wheel", "latest", "neutral", "shuffle", "sole", "limb")
_PAIR_METRICS = ("goals", "gentle_goals", "falls", "rear_hard_episodes", "wheel_hard_episodes",
                 "wheel_assembly_hard_episodes", "events", "per_m", "peak", "speed")


def _risk_run_id(path):
    with _open(path / "metrics.jsonl") as f:
        line = f.readline(1024*1024)
    if not line.endswith(b"\n"):
        raise ValueError("需要完整首行训练日志")
    return hashlib.sha256(line).hexdigest()


def _paired_results(path, notes):
    """Allow only a small fixed vocabulary and scalar results over SSH."""
    try:
        with _open(path / _PAIR_FILE) as f:
            raw = f.read(65537)
        if len(raw) > 65536:
            raise ValueError
        data = json.loads(raw)
        if (data["version"] != 1 or data["run"] != _risk_run_id(path)
                or not isinstance(data["pairs"], list) or not 1 <= len(data["pairs"]) <= 32):
            raise ValueError
        rows, seen = [], set()
        for x in data["pairs"]:
            if x["mask"] not in _PAIR_MASKS or x["mode"] not in _DISTILL_STATES["k_inputs"]:
                raise ValueError
            row = dict(mask=x["mask"], mode=x["mode"])
            for k in ("iteration", "toys", "seed", "episodes", "layouts"):
                if type(x[k]) is not int or not 0 <= x[k] < 2**63:
                    raise ValueError
                row[k] = x[k]
            pair = row["toys"], row["mask"]
            if pair in seen or not 0 < row["layouts"] <= row["episodes"]:
                raise ValueError
            seen.add(pair)
            for arm in ("on", "off"):
                row[arm] = {}
                for k in _PAIR_METRICS:
                    v = x[arm].get(k)
                    if v is None and k in ("per_m", "wheel_hard_episodes", "rear_hard_episodes",
                                           "wheel_assembly_hard_episodes"):
                        continue
                    if type(v) not in (float, int) or not -1e12 < v < 1e12:
                        raise ValueError
                    if k in _PAIR_METRICS[:6] and not 0 <= v <= 1:
                        raise ValueError
                    row[arm][k] = v
            rows.append(row)
        return rows
    except FileNotFoundError:
        return []
    except (ValueError, OSError, KeyError, TypeError, AttributeError, RecursionError):
        notes.append("闭环对照无效或与训练日志不符，已忽略")
        return []


def _progress(path):
    try:
        with _open(path / "progress.json") as stream:
            value = json.loads(stream.read(4 * 1024 * 1024))
    except FileNotFoundError:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("progress.json 类型错误")
    parts = value.get("parts")
    last = parts[-1] if isinstance(parts, list) and parts else value
    through = last.get("through") if isinstance(last, dict) else None
    status = value.get("status")
    message = str(value.get("error") or "")[:300]
    if re.search(
        r"(?i)password|token|secret|authorization|api[_-]?key|command |--[a-z]", message
    ):
        message = "错误信息可能含敏感参数，请在训练机上查看"
    return dict(
        status=status
        if status in ("running", "starting", "finished", "error")
        else None,
        through=through if type(through) is int else None,
        start=value.get("start") if type(value.get("start")) is int else None,
        error=message,
    )


def _metric(v, warnings, depth=0):
    if v is None or type(v) is bool:
        return True
    if type(v) in (int, float):
        valid = v.bit_length() < 1024 if type(v) is int else math.isfinite(v)
        if not valid and "日志含非有限数值或过大的整数" not in warnings:
            warnings.append("日志含非有限数值或过大的整数")
        return valid
    return (
        depth < 2
        and isinstance(v, list)
        and len(v) <= 32
        and all(_metric(x, warnings, depth + 1) for x in v)
    )


def _row(line, warnings):
    value = json.loads(line)
    if (
        not isinstance(value, dict)
        or type(value.get("iteration")) is not int
        or not 0 <= value["iteration"] < 2**63
    ):
        raise ValueError("缺少迭代号")
    # Include scalar and per-foot metrics, never arbitrary text or objects.
    row = {
        k: v
        for k, v in value.items()
        if k not in _DISTILL_GROUPS
        and len(k) <= 96
        and (
            _metric(v, warnings)
            or (k in _TEXT and isinstance(v, str) and len(v) <= 128)
            or (k in _DISTILL_STATES and v in _DISTILL_STATES[k])
        )
    }
    for group in _DISTILL_GROUPS:
        summary = value.get(group)
        if not isinstance(summary, dict):
            continue
        scores = {
            k: v
            for k, v in summary.items()
            if k in _DISTILL_SCORES
            and (v is None or type(v) in (int, float))
            and _metric(v, warnings)
        }
        if scores:
            row[group] = scores
    return row


def _fingerprint(stream, pos):
    length = min(pos, 256)
    stream.seek(pos - length)
    return zlib.crc32(stream.read(length))


def _delta(stream, previous, tail, warnings):
    info = os.fstat(stream.fileno())
    identity = [info.st_dev, info.st_ino]
    end = info.st_size
    pos = previous.get("pos", -1)
    reset = not (
        previous.get("file") == identity
        and type(pos) is int
        and 0 <= pos <= end
        and previous.get("check") == _fingerprint(stream, pos)
    )
    base = 0 if reset else pos
    floor = max(base, end - _MAX_BYTES)
    blocks, start, count = [], end, 0
    # On the first read, collect enough completed windows for a course log.
    # Keep the same 32 MiB bound and avoid decoding older per-step rows.
    course, closed = False, 0
    while start > floor and (
        not reset or count <= tail or (course and closed <= _DECISION_LIMIT)
    ):
        length = min(65536, start - floor)
        start -= length
        stream.seek(start)
        chunk = stream.read(length)
        if len(chunk) != length:
            raise OSError("metrics.jsonl 读取时发生截断")
        if reset and b'_decision"' in chunk:
            course = True
            closed += len(_CLOSED.findall(chunk))
        blocks.append(chunk)
        count += chunk.count(b"\n")
    if start > base and start == floor and (not reset or count <= tail):
        warnings.append("日志过大，仅读取末尾 32 MiB")
    buf = b"".join(reversed(blocks))
    del blocks
    # Commit the cursor only up to the last newline. Retry a partial line next poll.
    pos = start + buf.rfind(b"\n") + 1
    lines = buf.split(b"\n")[:-1]
    del buf
    if start > base:
        lines = lines[1:]

    def older_decisions():
        for line in lines[:-tail]:
            if _CLOSED.search(line):
                try:
                    yield _row(line, warnings)
                except (ValueError, RecursionError):
                    continue

    history = recent_decisions((), older_decisions()) if reset and course else []
    rows, invalid = [], 0
    for line in lines[-tail:] if reset else lines:
        try:
            row = _row(line, warnings)
            # FMN resumes by appending after the saved checkpoint. Discard the
            # superseded tail even if the new run has not caught up yet.
            if "student_only" in row or row.get("task") == "toys-distill":
                while rows and rows[-1]["iteration"] >= row["iteration"]:
                    rows.pop()
            rows.append(row)
        except (ValueError, RecursionError):
            invalid += 1
    if rows and ("student_only" in rows[0] or rows[0].get("task") == "toys-distill"):
        history = [d for d in history if d["iteration"] < rows[0]["iteration"]]
    if invalid:
        warnings.append("跳过 %d 条无法解析的记录" % invalid)
    return (
        rows,
        dict(file=identity, pos=pos, check=_fingerprint(stream, pos)),
        reset,
        history,
    )


def _smi(query):
    result = subprocess.run(
        ["nvidia-smi", "--query-" + query, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=3,
        check=True,
    )
    return csv.reader(result.stdout.splitlines(), skipinitialspace=True)


def _number(value):
    try:
        return int(value)
    except ValueError:
        return None


def _out_dir(pid):
    proc = Path("/proc") / str(pid)
    if proc.stat().st_uid != os.getuid():
        return None
    args = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    distill = (b"-m", b"forget_me_not.t1.distill") in zip(args, args[1:])
    if distill and any(
        a.partition(b"=")[0] in (b"--eval-student", b"--eval-teacher", b"--select-teacher", b"--smoke")
        for a in args
    ):
        return None
    paths = set()
    for i, arg in enumerate(args):
        if arg == b"--":
            break
        flag, sep, value = arg.partition(b"=")
        if flag in (b"--out", b"--log-dir") or (distill and flag == b"--resume"):
            if not sep and i + 1 < len(args):
                value = args[i + 1]
            if not value:
                return None
            path = (proc / "cwd" / os.fsdecode(value)).resolve(strict=True)
            if flag == b"--resume":
                # FMN resumes into the same directory. Never load the checkpoint.
                if path.name != "latest.pt":
                    return None
                path = path.parent
            paths.add(str(path))
    if distill and not paths:
        paths.add(str((proc / "cwd" / "runs/t1_lab31_toys_distill").resolve(strict=True)))
    # Competing flags can have different precedence across training programs.
    return paths.pop() if len(paths) == 1 else None


def _devices(runs, warnings):
    gpus, by_uuid = [], {}
    try:
        for fields in _smi(
            "gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu"
        ):
            if len(fields) != 7 or _number(fields[0]) is None:
                continue
            index, uuid, name, util, used, total, temp = fields
            device_id = None
            if uuid.startswith("GPU-") and int(index) >= 0:
                by_uuid[uuid] = int(index)
                # The same card can be reached through different SSH aliases.
                device_id = hashlib.blake2s(uuid.encode(), digest_size=12).hexdigest()
            gpus.append(
                dict(
                    id=int(index),
                    device_id=device_id,
                    name=name,
                    util=_number(util),
                    memory_used=_number(used),
                    memory_total=_number(total),
                    temperature=_number(temp),
                )
            )
        for fields in _smi("compute-apps=gpu_uuid,pid"):
            if len(fields) != 2 or fields[0] not in by_uuid or not fields[1].isdigit():
                continue
            pid, gpu_id = int(fields[1]), by_uuid[fields[0]]
            try:
                run = runs.get(_out_dir(pid))
            except (OSError, RuntimeError, ValueError):
                continue
            if run:
                for key, number in (("pids", pid), ("gpu_ids", gpu_id)):
                    if number not in run[key]:
                        run[key].append(number)
    except (OSError, subprocess.SubprocessError):
        warnings.append("nvidia-smi 不可用或查询超时，部分 GPU 数据缺失")
    return gpus


def collect(config):
    """Use remote time for freshness, even with unsynchronized host clocks."""
    root = config["root"]
    depth = max(0, min(int(config.get("depth", 3)), 12))
    # Only a one-off full export sends None. Keep the directory, depth,
    # symlink, exclusion and per-file read safeguards for every scan.
    limit = config.get("limit", 30)
    if limit is not None:
        limit = max(1, int(limit))
    tail = max(1, int(config.get("tail", 500)))
    cursors = config.get("cursors", {})
    runs, warnings = {}, []
    for stamp, path, metrics, events in _discover(
        root, depth, limit, warnings, config.get("exclude")
    ):
        notes = []
        previous = cursors.get(str(path)) or {}
        rows, cursor, reset, history = [], {}, not previous or "file" in previous, []
        try:
            progress = _progress(path)
        except (OSError, ValueError, RecursionError):
            notes.append("progress.json 读取失败")
            progress = dict(status=None, start=None, through=None, error="")
        if metrics:
            try:
                with _open(path / "metrics.jsonl") as stream:
                    rows, cursor, reset, history = _delta(stream, previous, tail, notes)
            except (OSError, ValueError):
                notes.append("metrics.jsonl 读取失败")
                cursor, reset = previous, False
        else:
            cursor = {"events": events}
            reset = cursor != previous
        runs[str(path)] = dict(
            path=str(path),
            mtime=stamp,
            progress=progress,
            rows=rows,
            decisions=history,
            cursor=cursor,
            reset=reset,
            events=events,
            gpu_ids=[],
            pids=[],
            risk_pairs=_paired_results(path, notes) if metrics else [],
            warning="。".join(notes),
        )
    gpus = _devices(runs, warnings) if config.get("gpu", True) else []
    return dict(
        time=time.time(), runs=list(runs.values()), gpus=gpus, warnings=warnings
    )


if __name__ == "__main__":
    request = json.loads(sys.argv[1]) if len(sys.argv) > 1 else json.load(sys.stdin)
    print(json.dumps(collect(request), allow_nan=False, separators=(",", ":")))
