"""Poll each trusted, operator-configured source independently of page views."""

import concurrent.futures
import copy
import fnmatch
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
import threading
import time
from bisect import bisect_left
from importlib import resources
from pathlib import Path

from . import distill
from .feedback import diagnosis, export_snapshot, valid_sample
from .insights import summarize
from .pace import pace
from .probe import _WINDOW_FIELDS, recent_decisions
from .tb import _tb_components
from .worker import sample


def asset(file):
    return resources.files("toy_monitor").joinpath(file).read_text(encoding="utf-8")


def validate(source):
    if not isinstance(source, dict):
        raise ValueError("每个数据源应为 JSON 对象")
    extra = set(source) - {
        "name",
        "host",
        "root",
        "python",
        "gpu_map",
        "port",
        "gpu",
        "task_names",
    }
    if extra:
        raise ValueError(f"未知配置项 {sorted(extra)}")
    for key in ("name", "root"):
        if not isinstance(source.get(key), str) or not source[key].strip():
            raise ValueError(f"请填写 {key}")
    if not isinstance(source.get("gpu", True), bool):
        raise ValueError("gpu 应为布尔值")
    if "host" in source:
        if not isinstance(source["host"], str) or not re.fullmatch(
            r"(?:[A-Za-z0-9_][\w.-]*@)?[a-zA-Z0-9_][\w.-]*", str(source["host"])
        ):
            raise ValueError("请用 SSH 别名或 user@host")
        if not isinstance(source.get("python", "python3"), str) or not re.fullmatch(
            r"[/\w.][/\w.+-]*", str(source.get("python", "python3"))
        ):
            raise ValueError("python 必须是远端 Python 可执行文件名或绝对路径")
        if (
            type(source.get("port", 22)) is not int
            or not 1 <= source.get("port", 22) <= 65535
        ):
            raise ValueError("SSH 端口超出范围")
    labels = source.get("task_names", {})
    if not isinstance(labels, dict) or not all(
        isinstance(path, str)
        and Path(path).is_absolute()
        and isinstance(label, str)
        and 0 < len(label.strip()) <= 80
        and label.isprintable()
        for path, label in labels.items()
    ):
        raise ValueError("task_names 需要绝对目录路径和 1 至 80 个可打印字符的任务名")
    mapping = source.get("gpu_map", {})
    if not isinstance(mapping, dict):
        raise ValueError("gpu_map 应为目录模式到卡号的映射")
    for pattern, value in mapping.items():
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError("gpu_map 需要非空目录路径或模式")
        ids = value if isinstance(value, list) else [value]
        if (
            not ids
            or not all(type(n) is int and n >= 0 for n in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("gpu_map 的值须为非负整数卡号或不重复的卡号数组")
    return source


def ssh_program(settings):
    # The complete program travels over stdin. No paths or other received data
    # are substituted into the remote shell command. The host needs no checkout.
    files = [
        asset(name).split('if __name__ == "__main__":')[0]
        for name in ("probe.py", "tb.py", "episode_stats.py", "worker.py")
    ]
    files = [
        re.sub(r"(?m)^from __future__ import annotations\s*$", "", s) for s in files
    ]
    return "\n".join(
        [
            "from __future__ import annotations",
            *files,
            "import json",
            "data = sample(json.loads(%r))" % json.dumps(settings),
            "print(json.dumps(data, ensure_ascii=True, separators=(',',':')))",
        ]
    )


def remote(source, settings, timeout):
    cmd = [
        "ssh",
        "-T",
        "-C",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ConnectTimeout=8",
    ]
    if source.get("port"):
        cmd += ["-p", str(source["port"])]
    cmd += ["--", source["host"], shlex.quote(source.get("python", "python3")) + " -"]
    result = subprocess.run(
        cmd,
        input=ssh_program(settings),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if result.returncode:
        raise ConnectionError((result.stderr or "SSH 连接失败").strip()[-300:])
    try:
        # Login scripts on shared hosts occasionally print a banner.
        return json.loads(result.stdout.rstrip().rsplit("\n", 1)[-1])
    except ValueError as exc:
        raise ConnectionError("未收到采集结果，请检查登录环境与远端 Python") from exc


def finite(v):
    return (
        type(v) is int
        and v.bit_length() < 1024
        or type(v) is float
        and math.isfinite(v)
    )


def safe(v):
    if isinstance(v, dict):
        return {k: safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [safe(x) for x in v]
    return None if isinstance(v, float) and not math.isfinite(v) else v


def run_id(source, path):
    return hashlib.blake2s((source + "\0" + path).encode(), digest_size=10).hexdigest()


def combine(previous, rows, tail):
    # Never double count a scalar re-emitted at the current step.
    if not rows:
        return previous
    items = {r["iteration"]: r for r in previous}
    for r in rows:
        if isinstance(r, dict) and finite(r.get("iteration")):
            row = dict(r)
            if distill.matches(row):
                distill.normalize(row)
            elif (
                not finite(row.get("steps_per_s"))
                and finite(row.get("steps"))
                and finite(row.get("elapsed_s"))
                and row["elapsed_s"] > 0
            ):
                row["steps_per_s"] = row["steps"] / row["elapsed_s"]
            for k, value in r.items():
                if isinstance(value, list):
                    row.update(_tb_components(k, value))
            items[r["iteration"]] = row
    return [items[i] for i in sorted(items)[-tail:]]


_TEACHER_RISK_METRICS = (
    "route_deadline_lag_m",
    "route_deadline_late_share",
    "route_deadline_reward",
    "imagined_deadline_reward",
    "hard_hit_rate",
    "predicted_hard_hit_rate",
    "hard_hit_cost",
    "imagined_hard_hit_cost",
)

# Keep the gait clock, target and measured velocities as separate series.
# A missing pace_mps (fixed speed, older logs) must never become a measurement.
_TEACHER_SPEED_METRICS = (
    "teacher_speed",
    "teacher_speed_cap",
    "pace_mps",
    "pace_cruise_share",
    "forward_mps",
    "route_along_mps",
    "route_progress_mps",
    "precision_reward",
    "imagined_precision_reward",
)


def snapshot_card(source, run, rows, skew, mirror_name, stale):
    path = run["path"]
    progress = run.get("progress") or {}
    status = progress.get("status")
    info = summarize(rows)
    last = rows[-1] if rows else {}
    pids = sorted({p for p in run.get("pids", []) if type(p) is int and p > 0})
    ids = (
        sorted({i for i in run.get("gpu_ids", []) if type(i) is int and i >= 0})
        if pids
        else []
    )
    for old in reversed(rows[:-1]):
        prefix = "strict_" if "strict_decision" in old else "block_"
        action = old.get(prefix + "decision")
        if action in ("promote", "demote"):
            toys = old.get(prefix + "next_toys")
            if finite(toys):
                change = "升至" if action == "promote" else "降至"
                if last.get(prefix + "decision") not in ("promote", "demote"):
                    info["summary"] += (
                        f" 第 {old['iteration']} 轮{change} {toys:g} 个玩具。"
                    )
            break
    if run.get("warning"):
        info["alerts"].append(str(run["warning"])[:250])
    if status == "error" and progress.get("error"):
        info["alerts"].insert(0, str(progress["error"])[:240])
    # A saved checkpoint can lag the metrics. Only explicit terminal records
    # are final. Recent log writes alone cannot prove process liveness.
    return {
        "id": run_id(source["name"], path),
        "_risk_pairs": run.get("risk_pairs", []),
        "name": source.get("task_names", {}).get(path, Path(path).name).strip(),
        "path": path,
        "host": source["name"],
        "machine_id": run_id(source.get("host", ""), str(source.get("port", 22))),
        "gpu": ids,
        "pids": pids,
        "input": "TensorBoard" if run["events"] else "Toy JSONL",
        "mirror": mirror_name,
        "saved": progress.get("through"),
        "status": status,
        "updated": (run["mtime"] + skew) if run.get("mtime") else None,
        "threshold": max(stale, 5 * (info.get("seconds") or 0)),
        "pace": pace(last),
        "latest": {
            k: v
            for k, v in last.items()
            if k in _WINDOW_FIELDS or (info.get("distill") and k in distill.FIELDS)
            or k
            in (
                "policy_iteration",
                "reward",
                "policy_loss",
                "wm_loss",
                "run_s",
                "net_forward_mps",
                "risk_mix",
                "contact_risk_cost",
                "graph_captures",
                "graph_replays",
                "field_target_error_cm",
                "fpm_xy_error_m",
                "front_width_p95_cm",
                "rear_width_p95_cm",
                "stance_slip_mps",
                "field_precise_rate",
                "field_landings",
                "fpm_label_share",
                "fpm_updates",
                "route_cross_track_m",
                *_TEACHER_RISK_METRICS,
                *_TEACHER_SPEED_METRICS,
                "weighted_aux_cost",
                "step_length_cm",
                "stall_rate",
                "reverse_rate",
                "swing_unloaded_rate",
                "stance_loaded_rate",
                "gait_agreement",
                "field_toy_rate",
                "real_toy_rate",
                "predicted_toy_rate",
                "wheel_force_error_n",
                "toy_collision_cost",
                "policy_grad",
                "critic_loss",
                "success_rate",
            )
        },
        **info,
    }


def run_state(card, now, online):
    if card["status"] in ("error", "finished"):
        return card["status"]
    if not online:
        return "offline"
    if card["updated"] and now - card["updated"] > card["threshold"]:
        return "stale"
    if not card["latest"]:
        return "waiting"
    return "live"


def _gpu_label(ids):
    return "GPU " + ", ".join(map(str, ids))


def _bind(host, cards, mapping):
    """Apply the plan only to this response. Never cache a hint as process evidence."""
    plans = {c["id"]: set() for c in cards}
    broad = set()
    available = {g["id"] for g in host["gpus"]}
    checks = host["checks"] = []
    for pattern, value in mapping.items():
        plan = tuple(sorted(value)) if isinstance(value, list) else (value,)
        matches = [
            c
            for c in cards
            if fnmatch.fnmatchcase(c["path"], pattern)
            or fnmatch.fnmatchcase(Path(c["path"]).name, pattern)
        ]
        for card in matches:
            plans[card["id"]].add(plan)
        if not host["online"]:
            continue
        absent = sorted(set(plan) - available)
        if available and absent:
            checks.append(f"{pattern} 的计划卡号不可见 · {_gpu_label(absent)}")
        active = [c for c in matches if c["state"] == "live"]
        if not active:
            problem = (
                "未找到匹配的任务目录" if not matches else "没有近期更新的活跃任务"
            )
            checks.append(f"{pattern} · {_gpu_label(plan)} · {problem}")
        elif len(active) > 1:
            checks.append(
                f"{pattern} 命中 {len(active)} 个活跃任务，请改用各自的完整目录"
            )
            broad.update(c["id"] for c in active)

    for card in cards:
        assigned = plans[card["id"]]
        expected = sorted({gpu for plan in assigned for gpu in plan})
        observed = card["gpu"] if host["online"] else []
        if not host["online"]:
            status, message = "unknown", "来源离线，无法核对当前进程"
            card["pids"] = []
        elif len(assigned) > 1:
            status, message = "ambiguous", "多个计划为此目录指定了不同的卡号"
        elif card["id"] in broad:
            status, message = "ambiguous", "同一规则命中多个活跃目录"
        elif expected and observed:
            if expected == observed:
                status, message = "verified", f"进程与计划一致 · {_gpu_label(observed)}"
            else:
                status, message = (
                    "mismatch",
                    f"计划 {_gpu_label(expected)}，实测 {_gpu_label(observed)}",
                )
        elif observed:
            status, message = "detected", f"进程使用 {_gpu_label(observed)}，尚无计划"
        elif expected:
            status, message = "manual", f"计划 {_gpu_label(expected)}，尚无匹配进程"
        else:
            status, message = "unknown", "无计划或匹配进程"
        card["allocation"] = dict(
            expected=expected, observed=observed, status=status, message=message
        )
        hint = expected if status == "manual" else []
        card["gpu"] = observed or hint
        card["via"] = "进程" if observed else "手动" if hint else ""
        if status in ("ambiguous", "mismatch"):
            card["alerts"] = [message, *card["alerts"]]


def _shared_cards(hosts, cards):
    """Surface collisions even when one job is hidden by a UI filter."""
    devices = {
        (h["name"], g["id"]): g.get("device_id") for h in hosts for g in h["gpus"]
    }
    users = {}
    for card in cards:
        card["sharing"] = []
        if card["state"] != "live":
            continue
        for gpu in card["allocation"]["observed"]:
            key = devices.get((card["host"], gpu)) or (card["machine_id"], gpu)
            users.setdefault(key, []).append((card, gpu))
    for group in users.values():
        if len(group) < 2:
            continue
        for i, (card, gpu) in enumerate(group):
            other, idx = group[(i + 1) % len(group)]
            warning = f"{other['host']} · {other['name']} (GPU {idx}) 共用 GPU {gpu}"
            card["sharing"].append(warning)
            card["alerts"] = [*card["alerts"], "与 " + warning]


def check_problems(state, require_plan=False):
    """Report all verification failures in one pass, including missing runs."""
    problems = []
    for host in state["hosts"]:
        name = host["name"]
        if not host["online"]:
            problems.append(f"{name} · 来源离线")
            continue
        problems.extend(f"{name} · {reason}" for reason in host["checks"])
        live = [r for r in state["runs"] if r["host"] == name and r["state"] == "live"]
        if not live and not host["checks"]:
            problems.append(f"{name} · 没有近期更新的活跃任务")
        for card in live:
            a = card["allocation"]
            label = f"{name} · {card['name']}"
            if a["status"] != "verified" and (
                require_plan or a["status"] != "detected"
            ):
                problems.append(f"{label} · {a['message']}")
            if require_plan:
                problems.extend(f"{label} 与 {desc}" for desc in card["sharing"])
    return problems


class Source:
    """One owner for the tail cache. UI handlers only see published snapshots."""

    def __init__(self, source, args, mirror=None):
        self.spec = validate(source)
        self.args = args
        if (
            args.tb_dir
            and "host" not in source
            and Path(source["root"]).expanduser().resolve().is_relative_to(args.tb_dir)
        ):
            raise ValueError("请将 --tb-dir 指定为独立于训练日志的目录")
        self.report_dir = getattr(args, "report_dir", None)
        self.mirror = mirror
        self._publish_lock = threading.Lock()
        self.cursors = {}
        self.events = {}
        self.batches = {}
        self.decisions = {}
        self.public = (
            {
                "name": source["name"],
                "online": None,
                "warnings": [],
                "gpus": [],
                "checked": None,
            },
            (),
        )

    def poll(self):
        cfg = dict(
            root=self.spec["root"],
            tail=self.args.tail,
            limit=self.args.limit,
            depth=self.args.depth,
            gpu=self.spec.get("gpu", True),
            cursors=self.cursors,
            event_cursors=self.events,
        )
        if self.args.tb_dir and "host" not in self.spec:
            cfg["exclude"] = str(self.args.tb_dir)
        try:
            packet = (
                remote(self.spec, cfg, self.args.timeout)
                if "host" in self.spec
                else sample(cfg)
            )
            self.ingest(packet)
        except Exception as exc:
            host, pairs = self.public
            self.public = (dict(host, online=False, warnings=[str(exc)[:300]]), pairs)
            print(f"[{self.spec['name']}] {str(exc)[:300]}", file=sys.stderr)

    def ingest(self, packet):
        now = time.time()
        host = dict(
            name=self.spec["name"],
            online=True,
            checked=now,
            gpus=packet["gpus"],
            warnings=list(packet.get("warnings", [])),
        )
        pairs, cursors, events, batches, decisions = [], {}, {}, {}, {}
        for run in packet["runs"]:
            path = run["path"]
            if (
                self.args.tb_dir
                and "host" not in self.spec
                and Path(path).is_relative_to(self.args.tb_dir)
            ):
                continue
            prior = self.batches.get(path, [])
            if run.get("reset"):
                prior = []
            prior_decisions = () if run.get("reset") else self.decisions.get(path, ())
            # A resumed student can append from an earlier latest.pt. Apply
            # the same rewind as the probe to rows cached on previous polls.
            if prior and run["rows"] and not run["events"] and distill.matches(run["rows"][0]):
                first = run["rows"][0]["iteration"]
                if first <= prior[-1]["iteration"]:
                    prior = [r for r in prior if r["iteration"] < first]
                    prior_decisions = [d for d in prior_decisions if d["iteration"] < first]
            if run.get("decisions"):
                prior_decisions = recent_decisions(prior_decisions, run["decisions"])
            decisions[path] = recent_decisions(prior_decisions, run["rows"])
            rows = combine(prior, run["rows"], self.args.tail)
            if rows is not prior and rows and distill.matches(rows[-1]):
                rows = distill.with_rolling(rows)
            if "event_cursor" in run:
                events[path] = run["event_cursor"]
            elif path in self.events and run["events"]:
                events[path] = self.events[path]
            cursors[path] = run.get("cursor", {})
            batches[path] = rows
            key = None
            if self.mirror and rows and not run["events"]:
                key = re.sub(
                    r"[^a-zA-Z0-9_-]+", "_", self.spec["name"] + "-" + Path(path).name
                )[:72]
                identity = str(cursors[path].get("file", ""))
                key += "-" + run_id(self.spec["name"], path + ":" + identity)[:10]
                try:
                    if run["rows"]:
                        self.mirror.append(key, run["rows"])
                except Exception as exc:
                    host["warnings"].append(f"TensorBoard 镜像失败 · {str(exc)[:140]}")
                    key = None
                    cursors.pop(path, None)
                    events.pop(path, None)
            card = snapshot_card(
                self.spec, run, rows, now - packet["time"], key, self.args.stale
            )
            card["_decisions"] = decisions[path]
            keys = sorted(
                {
                    k
                    for r in rows
                    for k, v in r.items()
                    if finite(v)
                    and k not in ("iteration", "_wall_time")
                    and len(k) < 160
                }
            )
            if self.report_dir and card.get("distill") and run["rows"] and len(rows) >= 100:
                try:
                    # Include delayed scalar corrections and boundaries skipped between polls.
                    start = max(0, len(rows) - 99 - len(run["rows"]))
                    distill.risk_review.archive(self.report_dir, card, rows[start:], distill._aggregate)
                except (OSError, ValueError, TypeError) as exc:
                    host["warnings"].append(f"100 轮归档失败 · {str(exc)[:140]}")
            pairs.append((card, rows, keys))
        # Publish the new tails together with their matching offsets. An
        # export can then take a shallow copy without locking either scan.
        with self._publish_lock:
            self.batches, self.cursors = batches, cursors
            self.events, self.decisions = events, decisions
            self.public = (host, tuple(pairs))

    def loop(self, stop):
        while not stop.is_set():
            self.poll()
            stop.wait(self.args.interval)


# A scoped dashboard reads these together from a single source snapshot.
# Additional scalar tags remain available through the metric selector.
_DASHBOARD_METRICS = (
    "reward",
    "steps_per_s",
    "toys",
    "wm_loss",
    "strict_success_rate",
    "block_goal_rate",
    "block_clean_goal_rate",
    "block_gentle_goal_rate",
    "elapsed_s",
    "net_forward_mps",
    "field_target_error_cm",
    "wm_dyn",
    "fpm_xy_error_m",
    "actor_ms",
    "policy_grad",
    "block_mean_toy_events",
    "block_mean_peak_force_n",
    "field_precise_rate",
    "wheel_force_error_n",
    "success_rate",
    "mean_episode_length",
    "policy_loss",
    "critic_loss",
    "entropy",
    *_TEACHER_RISK_METRICS,
    *_TEACHER_SPEED_METRICS,
    *distill.CURVES,
)
_RATE_COUNTS = {
    **distill.RATES,
    "strict_success_rate": "strict_episodes",
    "block_goal_rate": "block_episodes",
    "block_clean_goal_rate": "block_episodes",
    "block_gentle_goal_rate": "block_episodes",
    "episode_goal_rate": "episodes_completed",
    "episode_clean_goal_rate": "episodes_completed",
    "episode_contact_goal_rate": "episodes_completed",
}


def _active(card):
    # Keep a stalled GPU job in view while it has current process evidence.
    # A fresh progress file can precede the first metric during startup.
    if card["state"] not in ("live", "stale", "waiting"):
        return False
    if card["pids"] and card["allocation"]["observed"]:
        return True
    return card["state"] in ("live", "waiting") and card["updated"] is not None


def _series(rows, metric, scoped):
    count = _RATE_COUNTS.get(metric) if scoped else None
    points = []
    for row in rows:
        value = row.get(metric)
        if (
            not finite(value)
            or (count and row.get(count) == 0)
            or (scoped and not valid_sample(row, metric))
        ):
            value = None
        points.append([row["iteration"], value])
    return points


def _mask_empty_rates(latest):
    for key in latest:
        if not valid_sample(latest, key):
            latest[key] = None
    for rate, count in _RATE_COUNTS.items():
        if rate in latest and latest.get(count) == 0:
            latest[rate] = None


def feedback_at(sources, run_id, step):
    """Build an exact historical report without reusing current process or checkpoint state."""
    if type(step) is not int or step < 0:
        return None
    for source in sources:
        _, group = source.public
        for card, rows, _ in group:
            if card["id"] != run_id:
                continue
            index = bisect_left(rows, step, key=lambda r: r["iteration"])
            if index == len(rows) or rows[index]["iteration"] != step:
                return None
            latest = safe(
                {
                    k: v
                    for k, v in rows[index].items()
                    if k not in ("source", "runner") and not k.startswith("_")
                }
            )
            _mask_empty_rates(latest)
            identity = dict(
                id=run_id,
                name=card["name"],
                host=card["host"],
                state="history",
                active=False,
                selected_iteration=step,
                pace=pace(latest),
                _decisions=[
                    r for r in card.get("_decisions", ()) if r["iteration"] <= step
                ],
            )
            return dict(
                **export_snapshot(identity, rows[: index + 1]),
                iteration=step,
                latest=latest,
                pace=identity["pace"],
            )
    return None


def _bound_cards(source, now, demo):
    host, group = source.public
    host = dict(host)
    local_cards = [
        dict(card, state=run_state(card, host["checked"] if demo else now, host["online"]))
        for card, _, _ in group
    ]
    _bind(host, local_cards, source.spec.get("gpu_map", {}))
    for card in local_cards:
        card["active"] = _active(card)
    return host, zip(local_cards, group)


def _export_source(source, demo):
    if not demo:
        # Published rows and cursors are immutable. Read just the deltas for
        # known runs and a normal tail for each additional archive. Never
        # advance the dashboard's cursors or append to its TensorBoard mirror.
        with source._publish_lock:
            source = copy.copy(source)
        source.args = copy.copy(source.args)
        source.args.limit = None
        source.mirror = None
        source.report_dir = None
        cached_host, cached_rows = source.public
        source.poll()
        host, group = source.public
        if not host["online"] or (not group and host["warnings"]):
            note = f"全量采集失败，仅有缓存的 {len(cached_rows)} 项，历史任务可能不完整"
            host = dict(cached_host, online=False, warnings=[note, *host["warnings"]])
            source.public = (host, cached_rows)

    # Compact each host before joining. Neither chart series nor raw training
    # paths, process lists or arbitrary log fields are needed by the report.
    host, pairs = _bound_cards(source, time.time(), demo)
    reports = []
    for card, (_, rows, _) in pairs:
        latest = safe(card["latest"])
        _mask_empty_rates(latest)
        reports.append(dict(
            id=card["id"], name=card["name"], host=card["host"],
            active=card["active"], state=card["state"], distill=bool(card.get("distill")),
            allocation=card["allocation"], latest=latest, series=[], curves={},
            **export_snapshot(card, rows),
        ))
    return safe(host), reports


def export_all(sources, args, demo=False):
    """One read-only scan of all configured sources, independent of UI filters."""
    demo = demo or args.demo
    hosts, cards = [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for host, reports in pool.map(lambda source: _export_source(source, demo), sources):
            hosts.append(host)
            for report in reports:
                cards.setdefault(report["id"], report)
    runs = list(cards.values())
    active = sum(r["active"] for r in runs)
    return dict(
        hosts=hosts, runs=runs, scope="export", demo=demo, tail=args.tail,
        active_count=active, history_count=len(runs) - active,
        student_count=sum(r["distill"] for r in runs),
        now=hosts[-1]["checked"] if demo and hosts else time.time(),
    )


def view(sources, args, metric="", demo=False, scope="", include=()):
    if scope not in ("", "active", "history", "catalog", "student"):
        raise ValueError("未知任务范围")
    if isinstance(include, str):
        include = (include,)
    if include and scope != "active":
        raise ValueError("只有在训视图可以附加历史任务")
    # Only join against IDs in the published snapshots. No filesystem access
    # or additional polls are needed to compare a historical experiment.
    selected = dict.fromkeys(include)
    now = time.time()
    hosts, pairs, keys = [], [], set()
    active_count = history_count = student_count = 0
    for source in sources:
        host, bound = _bound_cards(source, now, demo)
        hosts.append(host)
        for card, (_, rows, names) in bound:
            if card["active"]:
                active_count += 1
            else:
                history_count += 1
            # Filter *before* constructing any time series or metric menus.
            if card.get("distill"):
                student_count += 1
            elif scope == "student":
                continue
            if scope == "active" and not card["active"]:
                if card["id"] in selected:
                    selected[card["id"]] = (card, rows, names)
                    keys.update(names)
                continue
            if scope in ("history", "catalog") and card["active"]:
                continue
            pairs.append((card, rows, names))
            if scope != "catalog":
                keys.update(names)
    pairs.extend(pair for pair in selected.values() if pair is not None)
    if scope == "student":
        pairs.sort(key=lambda pair: (pair[0]["active"], pair[0]["updated"] or 0), reverse=True)
    _shared_cards(hosts, [card for card, _, _ in pairs])
    if scope == "catalog":
        metric = None
    elif metric not in keys:
        defaults = ("reward", "steps_per_s", "wm_loss")
        if pairs and all(card.get("distill") for card, _, _ in pairs):
            defaults = ("rolling_goal_rate", "joint_mae_rad", "joint_loss", "teacher_fraction", "loss", "steps_per_s")
        metric = next(
            (k for k in defaults if k in keys),
            min(keys, default="reward"),
        )
    cards = []
    for card, rows, names in pairs:
        # Series already contain only finite numbers and nulls. Avoid copying
        # every point again when sanitizing metadata for the JSON encoder.
        public = safe({k: v for k, v in card.items() if not k.startswith("_")})
        if scope:
            _mask_empty_rates(public["latest"])
        cards.append(public)
        if scope == "catalog":
            continue
        if scope or card["active"] or card.get("distill"):
            public["diagnosis"] = diagnosis(card, rows)
        if scope:
            public.update(export_snapshot(public, rows, public["diagnosis"]))
        public["series"] = _series(rows, metric, scope)
        if scope:
            curves = {metric: public["series"]}
            for key in _DASHBOARD_METRICS:
                if key != metric and key in names:
                    curves[key] = _series(rows, key, True)
            public["curves"] = curves
    return dict(
        hosts=safe(hosts),
        runs=cards,
        scope=scope or "all",
        active_count=active_count,
        history_count=history_count,
        student_count=student_count,
        metric=metric,
        metrics=sorted(keys),
        now=hosts[-1]["checked"] if demo and hosts else now,
        interval=args.interval,
        tail=args.tail,
        demo=demo,
        mirror=bool(args.tb_dir),
    )
