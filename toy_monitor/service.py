"""Poll each trusted, operator-configured source independently of page views."""

import fnmatch
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
import time
from importlib import resources
from pathlib import Path

from .insights import summarize
from .tb import _tb_components
from .worker import sample


def asset(file):
    return resources.files("toy_monitor").joinpath(file).read_text(encoding="utf-8")


def validate(source):
    if not isinstance(source, dict):
        raise ValueError("每个数据源应为 JSON 对象")
    extra = set(source) - {"name", "host", "root", "python", "gpu_map", "port", "gpu"}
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
        if type(source.get("port", 22)) is not int or not 1 <= source.get("port", 22) <= 65535:
            raise ValueError("SSH 端口超出范围")
    mapping = source.get("gpu_map", {})
    if not isinstance(mapping, dict) or not all(type(n) is int and n >= 0 for n in mapping.values()):
        raise ValueError("gpu_map 格式为 {目录模式: 非负整数卡号}")
    return source


def ssh_program(settings):
    # The complete program travels over stdin. No paths or other received data
    # are substituted into the remote shell command. The host needs no checkout.
    files = [
        asset(name).split('if __name__ == "__main__":')[0] for name in ("probe.py", "tb.py", "worker.py")
    ]
    files = [re.sub(r"(?m)^from __future__ import annotations\s*$", "", s) for s in files]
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
    return type(v) is int and v.bit_length() < 1024 or type(v) is float and math.isfinite(v)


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
            if (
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


def snapshot_card(source, run, rows, skew, mirror_name, stale):
    path = run["path"]
    progress = run.get("progress") or {}
    status = progress.get("status")
    info = summarize(rows)
    last = rows[-1] if rows else {}
    ids = sorted({i for i in run.get("gpu_ids", []) if type(i) is int and i >= 0})
    for old in reversed(rows[:-1]):
        prefix = "strict_" if "strict_decision" in old else "block_"
        action = old.get(prefix + "decision")
        if action in ("promote", "demote"):
            toys = old.get(prefix + "next_toys")
            if finite(toys):
                change = "升至" if action == "promote" else "降至"
                if last.get(prefix + "decision") not in ("promote", "demote"):
                    info["summary"] += f" 第 {old['iteration']} 轮{change} {toys:g} 个玩具。"
            break
    via = "进程" if ids else ""
    hints = {
        v
        for pat, v in source.get("gpu_map", {}).items()
        if fnmatch.fnmatchcase(path, pat) or fnmatch.fnmatchcase(Path(path).name, pat)
    }
    if len(hints) == 1 and not ids:
        ids, via = sorted(hints), "手动"
    elif hints and hints != set(ids):
        info["alerts"].append("手动卡号与进程或另一条映射不一致，请核对。")
    if run.get("warning"):
        info["alerts"].append(str(run["warning"])[:250])
    if status == "error" and progress.get("error"):
        info["alerts"].insert(0, str(progress["error"])[:240])
    # A saved checkpoint can lag the metrics. Only explicit terminal records
    # are final. Recent log writes alone cannot prove process liveness.
    return {
        "id": run_id(source["name"], path),
        "name": Path(path).name,
        "path": path,
        "host": source["name"],
        "machine_id": run_id(source.get("host", ""), str(source.get("port", 22))),
        "gpu": ids,
        "via": via,
        "pids": run.get("pids", []),
        "input": "TensorBoard" if run["events"] else "Toy JSONL",
        "mirror": mirror_name,
        "saved": progress.get("through"),
        "status": status,
        "updated": (run["mtime"] + skew) if run.get("mtime") else None,
        "threshold": max(stale, 5 * (info.get("seconds") or 0)),
        "latest": {
            k: v
            for k, v in last.items()
            if k
            in (
                "iteration",
                "policy_iteration",
                "toys",
                "seed",
                "stage",
                "training_phase",
                "num_envs",
                "rollout",
                "gait",
                "actor_input_dim",
                "action_contract",
                "reward",
                "policy_loss",
                "wm_loss",
                "run_s",
                "net_forward_mps",
                "toy_risk",
                "graph_captures",
                "graph_replays",
                "actor_graph",
                "block_episodes",
                "strict_episodes",
                "block_goal_rate",
                "block_gentle_goal_rate",
                "strict_success_rate",
                "block_clean_goal_rate",
                "strict_window",
                "block_elapsed_s",
                "block_gate_result",
                "block_min_seconds",
                "block_decision",
                "strict_decision",
                "field_target_error_cm",
                "fpm_xy_error_m",
                "net_precision",
                "wm_batch",
                "imagination_batch",
                "imagination_microbatch",
                "bptt_steps",
                "wm_window",
                "front_width_p95_cm",
                "rear_width_p95_cm",
                "stance_slip_mps",
                "field_precise_rate",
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
        self.mirror = mirror
        self.cursors = {}
        self.events = {}
        self.batches = {}
        self.public = (
            {"name": source["name"], "online": None, "warnings": [], "gpus": [], "checked": None},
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
            packet = remote(self.spec, cfg, self.args.timeout) if "host" in self.spec else sample(cfg)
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
        pairs, cursors, events, batches = [], {}, {}, {}
        for run in packet["runs"]:
            path = run["path"]
            if self.args.tb_dir and "host" not in self.spec and Path(path).is_relative_to(self.args.tb_dir):
                continue
            prior = self.batches.get(path, [])
            if run.get("reset"):
                prior = []
            rows = combine(prior, run["rows"], self.args.tail)
            if "event_cursor" in run:
                events[path] = run["event_cursor"]
            elif path in self.events and run["events"]:
                events[path] = self.events[path]
            cursors[path] = run.get("cursor", {})
            batches[path] = rows
            key = None
            if self.mirror and rows and not run["events"]:
                key = re.sub(r"[^a-zA-Z0-9_-]+", "_", self.spec["name"] + "-" + Path(path).name)[:72]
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
            card = snapshot_card(self.spec, run, rows, now - packet["time"], key, self.args.stale)
            keys = sorted(
                {
                    k
                    for r in rows
                    for k, v in r.items()
                    if finite(v) and k not in ("iteration", "_wall_time") and len(k) < 160
                }
            )
            pairs.append((card, rows, keys))
        self.batches, self.cursors, self.events = batches, cursors, events
        self.public = (host, tuple(pairs))

    def loop(self, stop):
        while not stop.is_set():
            self.poll()
            stop.wait(self.args.interval)


def view(sources, args, metric="", demo=False):
    now = time.time()
    hosts, pairs, keys = [], [], set()
    for source in sources:
        host, group = source.public
        hosts.append(host)
        for card, rows, names in group:
            visible = dict(card, state=run_state(card, host["checked"] if demo else now, host["online"]))
            pairs.append((visible, rows))
            keys.update(names)
    if metric not in keys:
        metric = next(
            (k for k in ("reward", "steps_per_s", "wm_loss") if k in keys), min(keys, default="reward")
        )
    cards = []
    for card, rows in pairs:
        series = [[r["iteration"], r.get(metric) if finite(r.get(metric)) else None] for r in rows]
        cards.append(dict(card, series=series))
    return safe(
        dict(
            hosts=hosts,
            runs=cards,
            metric=metric,
            metrics=sorted(keys),
            now=hosts[-1]["checked"] if demo else now,
            interval=args.interval,
            tail=args.tail,
            demo=demo,
            mirror=bool(args.tb_dir),
        )
    )
