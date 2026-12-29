"""Run via python -m toy_monitor or the standalone zipapp."""

import argparse
import concurrent.futures
import gzip
import json
import re
import signal
import sys
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .feedback import _label
from .service import Source, asset, check_problems, export_all, feedback_at, view
from .tb import Mirror


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"配置项重复 · {key}")
        result[key] = value
    return result


def options(argv=None):
    p = argparse.ArgumentParser(description="Toy 多服务器训练看板 · 只读采集")
    p.add_argument(
        "--local",
        action="append",
        default=[],
        metavar="ROOT",
        help="本地 runs 目录，可重复",
    )
    p.add_argument(
        "--ssh",
        action="append",
        default=[],
        metavar="HOST:ROOT",
        help="SSH 别名:训练目录，可重复",
    )
    p.add_argument("--config", type=Path, help="多机和 GPU 映射 JSON 文件")
    p.add_argument("--tb-dir", type=Path, help="将 Toy 标量另写到本机 TensorBoard 目录")
    p.add_argument("--report-dir", type=Path, help="在监测机上每满 100 轮保存学生 HTML 汇报和逐轮明细")
    p.add_argument("--tail", type=int, default=500, help="每个任务保留的最近轮数")
    p.add_argument("--interval", type=int, default=10, help="采集间隔（秒）")
    p.add_argument("--stale", type=int, default=180, help="日志滞后提示阈值（秒）")
    p.add_argument("--limit", type=int, default=30, help="每台机器最近任务数上限")
    p.add_argument("--depth", type=int, default=3, help="扫描训练根目录以下的深度")
    p.add_argument("--timeout", type=int, default=40, help="单次 SSH 超时（秒）")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--demo", action="store_true", help="仅用内置模拟数据展示五个任务")
    p.add_argument(
        "--brief", action="store_true", help="采集一次，只输出在训任务的诊断简报"
    )
    p.add_argument(
        "--student", action="store_true", help="与 --brief 或 --once 合用，查看在训和历史学生蒸馏任务"
    )
    p.add_argument(
        "--once", action="store_true", help="单次采集，向标准输出写 JSON，随后退出"
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="只读核对各来源的 GPU 进程与计划，未通过时退出码为 1",
    )
    p.add_argument(
        "--require-plan",
        action="store_true",
        help="与 --check 合用，要求监测的活跃任务符合计划且相互不共卡",
    )
    a = p.parse_args(argv)
    if not (
        0 <= a.depth <= 12
        and 1 <= a.limit <= 200
        and 1 <= a.tail <= 20000
        and 1 <= a.port <= 65535
        and min(a.timeout, a.interval, a.stale) >= 1
    ):
        p.error("无效范围，请检查深度、间隔、端口、轮数或任务数量")
    if a.report_dir:
        if a.demo or a.check or a.tail < 100:
            p.error("--report-dir 需真实日志和至少 100 轮缓存，不能用于 --check")
        a.report_dir = a.report_dir.expanduser().resolve()
        if a.report_dir.is_file():
            p.error("--report-dir 需要目录")
    if a.demo and (a.config or a.ssh or a.local or a.tb_dir):
        p.error("演示模式不能与真实来源或 TensorBoard 输出混用")
    if a.brief and (a.once or a.check or a.tb_dir):
        p.error("--brief 单独输出诊断，不能与 --once、--check 或 --tb-dir 同用")
    if a.student and (a.check or not (a.brief or a.once)):
        p.error("--student 需与 --brief 或 --once 合用，不能与 --check 同用")
    if a.check and (a.demo or a.tb_dir):
        p.error("--check 只核对实际来源，不能与 --demo 或 --tb-dir 合用")
    if a.require_plan and not a.check:
        p.error("--require-plan 需要 --check")
    sources = []
    try:
        if a.config:
            data = json.loads(
                a.config.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys
            )
            if (
                not isinstance(data, dict)
                or not isinstance(data.get("sources"), list)
                or not data["sources"]
            ):
                p.error("配置须包含非空 sources 数组")
            if set(data) != {"sources"}:
                p.error("配置顶层仅支持 sources")
            sources.extend(data["sources"])
        for i, path in enumerate(a.local):
            sources.append({"name": "本机" if not i else f"本机 {i + 1}", "root": path})
        for spec in a.ssh:
            host, sep, root = spec.partition(":")
            if not sep or not root:
                p.error("--ssh 的格式为 SSH别名:目录")
            sources.append({"name": host, "host": host, "root": root})
        if not sources and not a.demo:
            sources = [dict(name="本机", root="runs")]
        if a.tb_dir:
            a.tb_dir = a.tb_dir.expanduser().resolve()
            if a.tb_dir.is_file():
                p.error("--tb-dir 需要独立的输出目录")
            from importlib.util import find_spec

            if find_spec("tensorboard") is None:
                p.error(
                    "导出事件需要本机安装 tensorboard。可先去掉 --tb-dir 直接监测 JSONL。"
                )
        sources = [Source(spec, a) for spec in sources]
        if len({s.spec["name"] for s in sources}) != len(sources):
            p.error("来源名称重复。请用通配目录或在配置文件中给不同目录起独立名称。")
        if len(sources) > 32:
            p.error("最多同时采集 32 个来源")
    except (OSError, ValueError, TypeError) as e:
        p.error(str(e))
    return a, sources


def report_text(state):
    scope = state.get("scope")
    label = {"history": "历史", "student": "学生蒸馏（含历史）"}.get(scope, "在训")
    runs = [r for r in state["runs"] if scope in ("history", "student") or r["active"]]
    stamp = datetime.fromtimestamp(state["now"], timezone(timedelta(hours=8)))
    header = "Toy 多卡训练简报" + ("（演示数据）" if state["demo"] else "")
    lines = [
        f"{header} · {stamp:%Y-%m-%d %H:%M:%S} 北京时间 · {label} {len(runs)} 项"
    ]
    for h in state["hosts"]:
        if not h["online"]:
            lines.append(
                _label(h["name"]) + (" 离线" if h["online"] is False else " 首次采集中")
            )
    if runs and scope == "student":
        lines.append("仅统计全程由学生控制的回合。教师示范和混合控制不计入学生达标率。")
    elif runs:
        lines.append("各自训练窗，非统一评估。严格只计起点回合，轻碰达标含无碰撞到达。")
    for r in runs:
        lines.extend(("", r["diagnosis"]["brief"]))
    return "\n".join(lines) + "\n"


def handler(get_view, get_feedback=None, get_export=None):
    export_lock = threading.Lock()
    files = {
        "/": ("text/html", asset("index.html").encode()),
        "/app.css": ("text/css", asset("app.css").encode()),
        "/app.js": ("application/javascript", asset("app.js").encode()),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            host = self.headers.get("Host", "")
            port = self.server.server_port
            if (
                host.lower() not in (f"127.0.0.1:{port}", f"localhost:{port}")
                or self.headers.get("Sec-Fetch-Site") == "cross-site"
            ):
                return self.send_error(403)
            url = urlsplit(self.path)
            compress = False
            if url.path in files:
                mime, data = files[url.path]
            elif url.path == "/api/feedback" and get_feedback:
                params = parse_qs(url.query, keep_blank_values=True)
                ids, steps = params.get("id", []), params.get("step", [])
                if (
                    len(ids) != 1
                    or len(steps) != 1
                    or not re.fullmatch(r"[0-9a-f]{20}", ids[0])
                    or not re.fullmatch(r"[0-9]{1,16}", steps[0])
                ):
                    return self.send_error(400, "Invalid run or iteration")
                item = get_feedback(ids[0], int(steps[0]))
                if item is None:
                    return self.send_error(404, "Iteration not in cache")
                mime = "application/json"
                data = json.dumps(
                    item, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ).encode()
            elif url.path in ("/api/state", "/summary.txt", "/api/export-all"):
                params = parse_qs(url.query, keep_blank_values=True)
                scopes = params.get("scope", [""])
                if len(scopes) != 1 or scopes[0] not in (
                    "",
                    "active",
                    "history",
                    "student",
                    "catalog",
                ):
                    return self.send_error(400, "Invalid scope")
                scope = scopes[0]
                metric = params.get("metric", [""])[0][:160]
                include = params.get("include", [])
                if (
                    (include and scope != "active")
                    or len(include) > 20
                    or any(not re.fullmatch("[0-9a-f]{20}", rid) for rid in include)
                    or (scope == "catalog" and url.path != "/api/state")
                ):
                    return self.send_error(400, "Invalid comparison")
                if url.path == "/api/export-all":
                    if get_export is None:
                        return self.send_error(404)
                    if url.query:
                        return self.send_error(400, "Full export takes no parameters")
                    if not export_lock.acquire(blocking=False):
                        return self.send_error(409, "Full export already in progress")
                    try:
                        state = get_export()
                    finally:
                        export_lock.release()
                elif include:
                    state = get_view(metric, scope=scope, include=include)
                else:
                    state = get_view(metric, scope=scope) if scope else get_view(metric)
                if url.path == "/summary.txt":
                    mime, data = "text/plain", report_text(state).encode()
                else:
                    mime = "application/json"
                    data = json.dumps(
                        state,
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    ).encode()
                    encodings = (
                        self.headers.get("Accept-Encoding", "").lower().split(",")
                    )
                    if (
                        (scope or url.path == "/api/export-all")
                        and len(data) > 4096
                        and any(e.strip() == "gzip" for e in encodings)
                    ):
                        data = gzip.compress(data, compresslevel=1)
                        compress = True
            else:
                return self.send_error(404)
            self.send_response(200)
            if compress:
                self.send_header("Content-Encoding", "gzip")
            if url.path in ("/api/state", "/api/export-all"):
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
            )
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "risk-pair":
        from .risk_pair import main as pair
        return pair(argv[1:])
    a, sources = options(argv)
    if a.demo:
        from .demo import examples

        sources = examples(a)
    mirror = Mirror(a.tb_dir) if a.tb_dir else None
    for s in sources:
        s.mirror = mirror
    stop = threading.Event()

    def current(metric="", scope="", include=()):
        return view(sources, a, metric, a.demo, scope=scope, include=include)

    try:
        if a.once or a.check or a.brief:
            if not a.demo:
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    list(pool.map(lambda source: source.poll(), sources))
            snapshot = current(scope="student" if a.student else "")
            if a.brief:
                print(report_text(snapshot), end="")
                return int(any(not h["online"] for h in snapshot["hosts"]))
            if a.check:
                snapshot["checks"] = check_problems(snapshot, a.require_plan)
            print(json.dumps(snapshot, ensure_ascii=False, allow_nan=False))
            return int(
                bool(snapshot.get("checks"))
                or any(not h["online"] for h in snapshot["hosts"])
            )
        with ThreadingHTTPServer(
            ("127.0.0.1", a.port),
            handler(current, lambda rid, step: feedback_at(sources, rid, step),
                    get_export=lambda: export_all(sources, a)),
        ) as web:
            if not a.demo:
                for source in sources:
                    worker = threading.Thread(
                        target=source.loop, args=(stop,), daemon=True
                    )
                    worker.start()
            print(f"Toy · http://127.0.0.1:{a.port}   Ctrl+C 退出", flush=True)
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            web.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if mirror:
            mirror.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
