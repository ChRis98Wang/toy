"""Trot Precision #24361: isolate planning changes before a separate transfer."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import torch

from t1.domain import check_checkpoint
from t1.gait import teacher_clock_matches
from t1.physics_context import PHYSICS_DIM
from t1.physics_wm import VERSION
from tools.trot_hardhit import ENV
from tools.waypoint_trial import LAB_TROT_TASK, lab_c_course

SUITES = ("rich", "varied", "unseen")
BASE = "8998c1b7da023e6ddbc635d7e3b9450460fa5c10"


def baseline_fingerprints():
    """Rebuild the V1 source and runner IDs from Git and the operator's private XML."""
    root = Path(__file__).resolve().parents[1]
    xml = root / "assets/t1.xml"
    if not xml.is_file():
        return {}

    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=root,
                                       stderr=subprocess.DEVNULL, timeout=10)

    try:
        files = git("ls-tree", "-r", "--name-only", "-z", BASE, "--", "t1", "qyro_t1").decode().split("\0")
        src = hashlib.sha256(b"assets/t1.xml\0" + xml.read_bytes())
        for path in sorted((f for f in files if f.startswith("t1/") and f.endswith(".py")), key=Path):
            src.update(path.encode() + b"\0" + git("cat-file", "blob", BASE + ":" + path))
        run = hashlib.sha256()
        for path in ["tools/strict_timed.py", *sorted(f for f in files if f.startswith("qyro_t1/")
                                                      and f.count("/") == 1 and f.endswith(".py"))]:
            run.update(Path(path).name.encode() + b"\0" + git("cat-file", "blob", BASE + ":" + path))
        for path in ("tools/waypoint_trial.py", "tools/cat_diagnostics.py"):
            run.update(git("cat-file", "blob", BASE + ":" + path))
        return {"source": src.hexdigest(), "runner": run.hexdigest()}
    except (OSError, subprocess.SubprocessError):
        return {}


def freeze(path, out, expected):
    """Make training independent of subsequent replacements of latest.pt."""
    pinned = out / "source-24361.pt"
    with path.open("rb") as src, pinned.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    with pinned.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise RuntimeError("Checkpoint changed during startup. Use a frozen #24361 file.")
    return pinned


def inspect(path, *, source):
    """Use one opened inode. Never infer the cone or the hard-hit head from a run name."""
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        ck = torch.load(f, map_location="meta", weights_only=True)
    check_checkpoint(ck, "deploy")
    task, r, learner = ck["task"], ck["record"], ck["learner"]
    if (ck["format"] != "qyro_t1_tgi_v1" or ck["backend"] != "isaaclab" or ck["lab_task"] != LAB_TROT_TASK
            or ck["hidden"] != 1024 or ck["wheel_kd"] != .5 or task["toys"] != r["toys"]
            or task["gait"] != "trot-precision" or task["speed"] != 1. or not teacher_clock_matches(task)
            or not r["adaptive_speed"] or r["fan_fov_deg"] != 112 or r["finish_lead_m"] != .15
            or learner["physics_version"] != VERSION or learner["physics_dim"] != PHYSICS_DIM
            or learner["action_contract"] != "world_ik_v1" or learner["wheel_wm_version"] != 1
            or learner["policy"]["obs_norm.mean"].numel() != 56
            or learner["policy"]["extra_norm.mean"].numel() != 340 or not {"wm", "fpm"} <= learner.keys()):
        raise ValueError("Expected the deploy Trot Precision 1 m/s fan teacher with timed WM and 9x9 scans")
    if source and (ck["iteration"] != 24361 or task["toys"] != 96 or r["toy_shapes"] != "rich"
                   or r.get("teacher_v2", False)):
        raise ValueError("Use the original rich 96-toy #24361 checkpoint, not a student or V2")
    if not source and (not r.get("teacher_v2") or ck.get("init_iteration") != 24361):
        raise ValueError("Expected a V2 transfer from #24361")
    _, count, seed = lab_c_course(ck).current()
    model, weight = r.get("hard_hit_model", "gap"), r.get("hard_hit_weight", 0.)
    cone = r.get("contact_cone", "pyramidal")
    if cone not in ("pyramidal", "elliptic") or model not in ("gap", "closing"):
        raise ValueError("Unknown contact cone or risk model")
    if weight > 0 and ("hard_risk" not in learner or ("raw_speed" in learner["hard_risk"]) != (model == "closing")):
        raise ValueError("Hard impact head does not match training record")
    baseline = baseline_fingerprints() if source else {}
    verification = {k + "_matches_base": ck[k] == baseline[k] if k in baseline and k in ck else None
                    for k in ("source", "runner")}
    return dict(sha256=sha, **verification, gait=task["gait"], frequency_hz=task["frequency"],
                duty=task["duty"], lab_task=ck["lab_task"], iteration=ck["iteration"], trained_toys=task["toys"], next_toys=count,
                next_seed=seed, contact_cone=cone, hard_hit_model=model, hard_hit_weight=weight,
                deadline_weight=r.get("deadline_weight", 0.), precision_weight=r["precision_weight"])


def training_command(a, meta):
    cmd = [sys.executable, "-m", "tools.strict_timed", "--lab-task", LAB_TROT_TASK, "--gait", "trot-precision",
           "--init-from", str(a.checkpoint), "--device", "cuda:0", "--lab-graph",
           "--num-envs", "1024", "--rollout", "40", "--teacher-speed", "1.0", "--speed-ramp-windows", "3",
           "--adaptive-speed", "--fan-fov-deg", "112", "--finish-lead-m", ".15",
           "--dr-profile", "deploy", "--physics-wm", "timed", "--risk-feedback", "on",
           "--event-weight", "3.75", "--teacher-v2", "--toy-shapes", "mixed-v2",
           "--seconds", "86400", "--budget", "86400", "--max-iters", str(a.iters),
           "--out", str(a.out)]
    for key in ("contact_cone", "hard_hit_model", "hard_hit_weight", "deadline_weight", "precision_weight"):
        cmd += ["--" + key.replace("_", "-"), str(meta[key])]
    return cmd


def compare(a, info):
    """Identical weights on either side of the planner switch. Optional transferred policy is a third arm."""
    rows = []
    for suite in SUITES:
        paired = None
        for arm, meta in info.items():
            path = a.out / suite / arm
            ck = a.candidate if arm == "transfer" else a.checkpoint
            cmd = [sys.executable, "-m", "tools.eval_teacher", "--backend", "lab", "--checkpoint", str(ck),
                   "--levels", *map(str, a.levels), "--layouts", str(a.layouts), "--num-envs", str(a.lanes),
                   "--seed", str(a.seed), "--dr-profile", "deploy", "--full-share", "1",
                   "--parallel-levels", "1", "--toy-shapes", suite,
                   "--no-teacher-v2" if arm == "original" else "--teacher-v2", "--out", str(path)]
            print(shlex.join(cmd), flush=True)
            subprocess.run(cmd, check=True)
            report = json.loads((path / "evaluation.json").read_text())
            if (report["sha256"] != meta["sha256"] or report["toy_shapes"] != suite
                    or report["contact_cone"] != meta["contact_cone"]):
                raise RuntimeError("Checkpoint or scene changed during comparison")
            starts = {}
            with (path / "episodes.jsonl").open() as f:
                for line in f:
                    r = json.loads(line)
                    key = (r["toys"], r["seed"], r["lane"])
                    if (key in starts or not r["dr_full"] or r["teacher_v2"] != (arm != "original")
                            or r["gait"] != "trot-precision" or r["lab_task"] != LAB_TROT_TASK
                            or r["execution"] != "native" or r["iteration"] != meta["iteration"]):
                        raise RuntimeError(f"Unmatched protocol at {key}")
                    starts[key] = tuple(r[k] for k in ("phase", "start_x_m", "first_waypoint_xy_yaw", "friction",
                                                        "cmd_delay_ms", "feedback_delay_ms"))
            if len(starts) != a.layouts * a.lanes * len(a.levels) or (paired is not None and paired != starts):
                raise RuntimeError("Start conditions differ. Inspect the raw episodes before comparing.")
            paired = starts
            for result in report["results"]:
                s = result["summary"]
                if s["truncated"]:
                    raise RuntimeError("Incomplete evaluation")
                if s.get("wheel_assembly_hard_rate") is None:
                    raise RuntimeError("Expected native Lab with foot_RL/RR and RL_knee_1/RR_knee_1 colliders")
                rows.append(dict(suite=suite, arm=arm, toys=result["toys"], iteration=meta["iteration"],
                                 **{k: s[k] for k in ("episodes", "goal_rate", "gentle_goal_rate", "clean_goal_rate",
                                    "events_per_episode", "mean_peak_n", "falls", "outside", "faults",
                                    "wheel_assembly_hard_rate", "goal_mean_net_mps", "field_target_error_cm")}))
    with (a.out / "paired.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_html(a.out, rows)


def write_html(out, rows):
    """Small standalone report for each local paired evaluation, including raw counts."""
    def value(x, percent=False):
        if x is None:
            return "—"
        return f"{x:.2%}" if percent else f"{x:.2f}"

    parts = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>T1 · Trot Precision 配对实测</title>
<style>body{margin:4vw auto;max-width:1220px;padding:0 18px;font:15px/1.65 system-ui;color:#172d39}
h2{color:#006f66}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
div{overflow:auto}td,th{text-align:right;padding:8px;border-bottom:1px solid #dfe7ea}td:first-child{text-align:left}
th{background:#e8f4f2}p{color:#526774}a{color:#006f66}tr.base{background:#f6f8fa}</style>
<h1>T1 · Trot Precision 配对实测</h1>
<p>同档配对首回合，deploy 全强度。A 为原版，B 切换落足与摆动规划，使用 A 的权重。C 如有提供，使用迁移后的权重与新版规划。
Δ 为相对 A 的轻碰达标率差，单位为百分点。后轮重碰指任一后轮轮胎或轴壳与玩具的接触力超过 60 N。
到达与轻碰以全部首回合为分母，速度仅统计到达回合。<a href="paired.csv">CSV</a> · <a href="origin.json">存档信息</a></p>''']
    names = {"original": "A 原版", "planner": "B 仅换规划", "transfer": "C 迁移"}
    for suite, label in zip(SUITES, ("原始形状", "新增训练形状与摆放", "留出形状"), strict=True):
        group = [r for r in rows if r["suite"] == suite]
        base = {r["toys"]: r for r in group if r["arm"] == "original"}
        parts.append(f'<h2>{suite} · {label}</h2><div><table><tr>')
        parts.extend(f"<th>{h}</th>" for h in ("实验", "玩具", "局数", "到达", "无碰", "轻碰", "Δ", "碰撞/局",
                                                    "峰力 N", "后轮重碰", "跌倒", "出界", "故障", "净速 m/s", "误差 cm"))
        parts.append("</tr>")
        for r in sorted(group, key=lambda x: x["toys"]):
            n, arm = r["toys"], r["arm"]
            delta = 100 * (r["gentle_goal_rate"] - base[n]["gentle_goal_rate"])
            cells = (f'<a href="{suite}/{arm}/evaluation.json">{names[arm]}</a>', n, r["episodes"],
                     *(value(r[k], True) for k in ("goal_rate", "clean_goal_rate", "gentle_goal_rate")),
                     "—" if arm == "original" else f"{delta:+.2f}", value(r["events_per_episode"]),
                     value(r["mean_peak_n"]), value(r["wheel_assembly_hard_rate"], True),
                     r["falls"], r["outside"], r["faults"], value(r["goal_mean_net_mps"]), value(r["field_target_error_cm"]))
            parts.append(('<tr class="base">' if arm == "original" else "<tr>") +
                         "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
        parts.append("</table></div>")
    (out / "paired.html").write_text("".join(parts) + "</html>", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "compare", "train"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--candidate", type=Path, help="Also evaluate V2 after transfer")
    p.add_argument("--out", type=Path)
    p.add_argument("--iters", type=int, default=5000, help="Additional updates, including WM warm-up")
    p.add_argument("--layouts", type=int, default=10)
    p.add_argument("--lanes", type=int, default=16)
    p.add_argument("--levels", type=int, nargs="+", default=[64, 80, 96])
    p.add_argument("--seed", type=int, default=980001)
    a = p.parse_args(argv)
    if a.candidate and a.action != "compare":
        p.error("--candidate is only for compare")
    if min(a.iters, a.layouts, a.lanes) <= 0 or a.seed < 0:
        p.error("Expected positive budgets and nonnegative seed")
    if len(set(a.levels)) != len(a.levels) or not all(0 <= n <= 128 for n in a.levels):
        p.error("Select unique toy counts between 0 and 128")
    a.out = a.out or Path(f"runs/teacher-v2-{a.action}-{time.time_ns()}")
    a.checkpoint = a.checkpoint.resolve()
    try:
        meta = inspect(a.checkpoint, source=True)
        arms = dict(original=meta, planner=meta)
        if a.candidate:
            arms["transfer"] = inspect(a.candidate, source=False)
            if arms["transfer"]["contact_cone"] != meta["contact_cone"]:
                p.error("Contact cone mismatch")
    except (OSError, KeyError, ValueError, TypeError) as e:
        p.error(str(e))
    manifest = dict(parent=BASE, action=a.action, checkpoints=arms if a.action == "compare" else {"source": meta})
    print(json.dumps(manifest), flush=True)
    if meta["source_matches_base"] is False or meta["runner_matches_base"] is False:
        print("Warning: source + XML or runner fingerprint differs from 8998c1b. Check provenance.", file=sys.stderr)
    if a.action == "check":
        print(shlex.join(["env", *(f"{k}={v}" for k, v in ENV.items()), *training_command(a, meta)]))
        return
    if not (Path(__file__).resolve().parents[1] / "assets/t1.xml").is_file():
        p.error("Missing the private assets/t1.xml used for training")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "origin.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if a.action == "compare":
        compare(a, arms)
    else:
        a.checkpoint = freeze(a.checkpoint, a.out, meta["sha256"])
        cmd = training_command(a, meta)
        print(shlex.join(cmd), flush=True)
        os.execve(sys.executable, cmd, {**os.environ, **ENV})


if __name__ == "__main__":
    main()
