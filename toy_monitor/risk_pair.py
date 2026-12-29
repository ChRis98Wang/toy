"""Operator-only simulation command. The HTTP service never dispatches eval."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .probe import _open, _risk_run_id, _PAIR_MASKS, _PAIR_FILE

DEFAULTS = {
    "full": ("time", "space"), "lead-space": ("time", "space"), "lite": ("time",),
    "lead": ("time",), "space": ("space",), "concat": ("memory",),
    "memory": ("memory",), "map-concat": ("memory",), "wheel-risk": ("memory", "wheel"),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x) and abs(x) < 1e12


def _metrics(report, expected, mask):
    require = dict(mode="student", student_only=True, dr="deploy", vision_dr="v25",
                   eval_full_dr=True, mix_i_dr=True, vision_heavy_probability=1,
                   physics_full_probability=1, vision_seed_mode="layout", contact_cone="elliptic",
                   policy_mode="override" if mask else "checkpoint",
                   policy_overrides={"mask_k_input": mask} if mask else {})
    check(all(report.get(k) == v for k, v in require.items()), "评估缺少纯学生、全随机域或单一消融证明")
    check(len(report["results"]) == 1, "只允许一个权重")
    result = report["results"][0]
    check(result["sha256"] == expected and result["k_inputs"] == report["k_inputs"], "权重或模型不一致")
    layouts = result["layouts"]
    n = report["num_envs"]
    check(type(n) is int and n > 0 and layouts, "布局没有有效样本")
    seeds = []
    for x in layouts:
        audit = x["control_audit"]
        ticks = audit["control_ticks"]
        check(audit["source"] == "student.act" and audit["checked_at"] == "before_actuator_delay"
              and audit["teacher_commands"] == 0 and type(ticks) is int and ticks > 0
              and audit["student_commands"] == ticks*n, "纯学生指令审计失败")
        check(type(x["seed"]) is int and x["seed"] not in seeds and x["episodes"] == n
              and x["faults"] == 0, "重复布局、回合不完整或出现数值故障")
        seeds.append(x["seed"])
        check(all(type(x[k]) is int and 0 <= x[k] <= n for k in ("goals", "gentle_goals", "falls"))
              and x["gentle_goals"] <= x["goals"] and x["falls"] + x["goals"] <= n,
              "回合计数无效")
        check(all(_finite(x[k]) for k in ("first_seconds", "first_dx_m", "events_per_episode", "mean_peak_n"))
              and x["first_seconds"] > 0 and min(x["events_per_episode"], x["mean_peak_n"]) >= 0,
              "缺少首程数据或碰撞数据无效")
    episodes = len(layouts) * n
    dx = sum(x["first_dx_m"] for x in layouts)
    events = sum(x["events_per_episode"] * n for x in layouts)
    metrics = dict(events=events/episodes, peak=sum(x["mean_peak_n"] for x in layouts)/len(layouts),
                   speed=dx/sum(x["first_seconds"] for x in layouts))
    if dx > 0:
        metrics["per_m"] = events/dx
    for k in ("goals", "gentle_goals", "falls", "rear_hard_episodes", "wheel_hard_episodes",
              "wheel_assembly_hard_episodes"):
        if all(k in x for x in layouts):
            check(all(type(x[k]) is int and 0 <= x[k] <= n for x in layouts), "无效回合数")
            metrics[k] = sum(x[k] for x in layouts)/episodes
    return result["iteration"], seeds, metrics


def compare(baseline, masked, fingerprint, mask):
    """Compare per-arm pooled first traversals using identical seed sets."""
    def protocol(d):
        return {k: v for k, v in d.items() if k not in ("results", "policy_mode", "policy_overrides")}
    check(mask in _PAIR_MASKS and protocol(baseline) == protocol(masked), "评估协议不同")
    i, seeds, on = _metrics(baseline, fingerprint, "")
    j, other, off = _metrics(masked, fingerprint, mask)
    check(i == j and seeds == other, "权重轮次或配对种子不同")
    return dict(iteration=i, toys=baseline["toys"], mask=mask, mode=baseline["k_inputs"],
                layouts=len(seeds), episodes=len(seeds)*baseline["num_envs"],
                seed=seeds[0], on=on, off=off)


def main(argv=None):
    parser = argparse.ArgumentParser(description="使用当前 student.pt 做独立模拟评估，训练进程保持原状。")
    parser.add_argument("--run", type=Path, required=True, help="含 student.pt 和 metrics.jsonl 的目录")
    parser.add_argument("--toy-root", type=Path, default=Path.cwd(), help="与训练版本相符的 Toy 代码目录")
    parser.add_argument("--robot-mesh-dir", type=Path)
    parser.add_argument("--toys", nargs="+", type=int, default=[48, 80])
    parser.add_argument("--seed", type=int, default=508170)
    parser.add_argument("--layouts", type=int, default=8)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--mask", choices=_PAIR_MASKS, nargs="+")
    args = parser.parse_args(argv)
    run, root = args.run.resolve(strict=True), args.toy_root.resolve(strict=True)
    check((root / "distill.sh").is_file(), "未找到对应版本的 distill.sh")
    check(0 < args.layouts and 0 < args.num_envs and args.seed >= 0
          and 0 < len(set(args.toys)) == len(args.toys) <= 10 and all(0 < x <= 256 for x in args.toys),
          "检查布局数、环境数、随机种子和不重复的玩具档")
    ident = _risk_run_id(run)
    # The run must have a complete first metrics row. A descriptor pins the snapshot
    # even if the trainer atomically replaces the live file while evaluations run.
    with _open(run / "metrics.jsonl") as f:
        first = json.loads(f.readline(1024*1024))
    mode = first.get("k_inputs")
    v2 = first.get("parallel_footholds") == "path_toy_sole_leg_v2"
    masks = args.mask or (("sole", "limb") if v2 else DEFAULTS.get(mode))
    check(masks and len(set(masks)) == len(masks) and len(masks)*len(args.toys) <= 32,
          "此模式没有默认消融，或请求了重复/过多的对照")
    out = Path(tempfile.mkdtemp(prefix="risk-audit-", dir=run))
    print(f"独立评估目录 {out}", flush=True)
    snapshot = out / "student.pt"
    with _open(run / "student.pt") as src, snapshot.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    with snapshot.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
        sha = h.hexdigest()

    def evaluate(toys, mask):
        folder = out / f"{toys}-{mask or 'normal'}"
        cmd = ["bash", "distill.sh", "eval", str(snapshot), "--eval-full-dr", "--eval-mix-i-dr",
               "--toys", str(toys), "--layouts", str(args.layouts), "--seed", str(args.seed),
               "--num-envs", str(args.num_envs), "--start-mode", "standard", "--vision-seed-mode", "layout",
               "--out", str(folder)]
        if args.robot_mesh_dir:
            cmd.extend(["--robot-mesh-dir", str(args.robot_mesh_dir.resolve(strict=True))])
        if mask:
            cmd.extend(["--mask-k-input", mask])
        subprocess.run(cmd, cwd=root, env=dict(os.environ, PY=sys.executable), check=True)
        d = json.loads((folder / "evaluation.json").read_text())
        check(d["toys"] == toys and d["num_envs"] == args.num_envs and d["k_inputs"] == mode
              and d["start_mode"] == "standard"
              and [r["seed"] for r in d["results"][0]["layouts"]] == list(range(args.seed, args.seed+args.layouts)),
              "实际评估与请求配置不同")
        return d

    pairs = []
    for toys in args.toys:
        base = evaluate(toys, "")
        for mask in masks:
            pairs.append(compare(base, evaluate(toys, mask), sha, mask))
    check(_risk_run_id(run) == ident, "评估期间训练日志已更换")
    data = json.dumps(dict(version=1, run=ident, pairs=pairs), allow_nan=False, indent=2)
    (out / "paired.json").write_text(data)
    temp = out / ".publish"
    temp.write_text(data)
    os.replace(temp, run / _PAIR_FILE)
    print(f"已汇总 {len(pairs)} 个同权重对照，保留快照和全部评估记录。")
    return 0
