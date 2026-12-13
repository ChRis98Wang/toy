"""Run one Colab T4 for a bounded interval. No automatic replacement VMs."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import zipfile

from t1.domain import TRAIN_PROFILES, add_option
from tools import colab
from tools.timed_train import atomic_json

ROOT = colab.ROOT
# A release archive supports offline evaluation without a Git worktree.
GIT_DIR = ROOT / ".git"
if GIT_DIR.is_file():  # linked worktree
    GIT_DIR = Path(os.fsdecode(colab.git("rev-parse", "--absolute-git-dir").strip()))
CONFIG = GIT_DIR / "colab/sessions.json"
CLI = ["colab", "--config", str(CONFIG)]
SESSION = ["-s", colab.SESSION]
REMOTE = colab.RUNS


def log(*fields):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), *fields, flush=True)


def owned_endpoint():
    # Never log the CLI session record, which contains its transient credentials.
    if CONFIG.exists():
        return json.loads(CONFIG.read_text()).get(colab.SESSION, {}).get("endpoint")
    return None


def arm(endpoint, limit, unit):
    when = datetime.fromtimestamp(limit - 5).strftime("%Y-%m-%d %H:%M:%S")
    cmd = [
        "systemd-run",
        "--user",
        "--quiet",
        "--collect",
        "--unit",
        unit,
        "--on-calendar",
        when,
        "--timer-property=AccuracySec=1s",
    ]
    cmd.extend(
        "--setenv=" + k
        for k in os.environ
        if k.lower() in {"path", "http_proxy", "https_proxy", "no_proxy", "all_proxy"}
    )
    # The immutable endpoint identifies only this allocation, even if the user
    # manually ends the job and starts another with the same project name.
    subprocess.run([*cmd, *CLI, "stop", "-s", endpoint], check=True, timeout=20)
    log("Fallback release scheduled", when, unit)


def release(endpoint, unit):
    for i in range(3):
        try:
            result = subprocess.run(
                [*CLI, "stop", "-s", endpoint], text=True, capture_output=True, timeout=35
            )
            if not result.returncode or "not found" in result.stderr:
                log("T4 released or already gone")
                subprocess.run(
                    ["systemctl", "--user", "stop", unit + ".timer"],
                    capture_output=True,
                    timeout=10,
                )
                return True
            log("Stop failed", result.stderr[-300:])
        except (OSError, subprocess.TimeoutExpired) as exc:
            log("Stop error", str(exc))
        time.sleep(3)
    log("Check colab sessions. Backup release remains armed.")
    return False


def remote_code(seconds, sha, *, strict=False, drive=None, budget=86400, dr_profile="off"):
    if dr_profile not in TRAIN_PROFILES or (dr_profile != "off" and not strict):
        raise ValueError("Training DR requires a supported --strict profile")
    # Executed in the normal Colab notebook kernel. Keep the training call in
    # the foreground, and give the machine its own deadline if the PC goes offline.
    return f"""
import hashlib, os, subprocess, threading, time
from pathlib import Path
from google.colab import runtime as t1_runtime
def t1_launch():
    remaining = {seconds}
    end = time.monotonic() + remaining
    def release_if_offline():
        for _ in range(3):
            try:
                t1_runtime.unassign()
                return
            except Exception as error:
                print('Colab release error:', str(error), flush=True)
                time.sleep(2)
    guard = threading.Timer(remaining - 9, release_if_offline)
    guard.daemon = True
    guard.start()
    print('Remote time limit armed, management service:', bool(os.getenv('TBE_RUNTIME_ADDR')), flush=True)
    checkpoint = Path('/content/t1-start.pt')
    if {bool(sha)!r} and hashlib.sha256(checkpoint.read_bytes()).hexdigest() != {sha!r}:
        raise ValueError('Initial checkpoint failed SHA-256 validation')
    import json
    path = Path({REMOTE!r})
    path.mkdir(exist_ok=True)
    status = path / "progress.json"
    def mark(phase, error=""):
        tmp = path / "progress.tmp"
        tmp.write_text(json.dumps(dict(status=phase, parts=[], start=0, error=error)))
        tmp.replace(status)
    mark("setup")
    # The notebook should report real work between the larger, immutable snapshots.
    # Keep the full log on the VM. Only pass short, non-sensitive metrics to the CLI.
    done = threading.Event()
    def report_progress():
        metrics = path / "metrics.jsonl"
        worker_log = Path("/content/t1-worker.log")
        while not done.wait(20):
            try:
                elapsed = round(remaining - (end - time.monotonic()))
                if metrics.is_file() and metrics.stat().st_size:
                    with metrics.open("rb") as stream:
                        stream.seek(max(0, metrics.stat().st_size - 65536))
                        row = json.loads(stream.readlines()[-1])
                    print("T1 progress", elapsed, "s", dict((k, row.get(k)) for k in
                          ("iteration", "stage", "dr_profile", "reward", "toy_terminations")), flush=True)
                else:
                    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu",
                                          "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
                    print("T1 initialization", elapsed, "s", gpu.stdout.strip(),
                          "worker log bytes", worker_log.stat().st_size, flush=True)
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                continue
    threading.Thread(target=report_progress, daemon=True).start()
    backup = None
    if {bool(drive)!r}:
        import sys
        with open("/content/t1-backup.log", "w") as dlog:
            backup = subprocess.Popen([sys.executable, "-u", "-m", "tools.drive_backup",
                         {drive!r}, str(time.time() + remaining - 20)], cwd={colab.PROJECT!r},
                         stdout=dlog, stderr=subprocess.STDOUT)
    try:
        with open("/content/t1-worker.log", "w") as out:
            subprocess.run(["bash", "tools/setup.sh"], cwd={colab.PROJECT!r}, stdout=out,
                           stderr=subprocess.STDOUT, check=True, timeout=min(900, remaining - 150))
            print(Path("/content/t1-worker.log").read_text()[-300:], flush=True)
            seconds = int(end - time.monotonic()) - 95
            command = [{colab.PYTHON!r}, "-u", "-m", {"tools.strict_timed" if strict else "tools.timed_train"!r},
                       "--out", {REMOTE!r}, "--seconds", str(seconds)]
            if {bool(sha)!r}:
                command.extend(["--resume", str(checkpoint)])
            if {strict!r}:
                command.extend(["--budget", str({budget!r}), "--dr-profile", {dr_profile!r}])
            status.unlink(missing_ok=True)
            subprocess.run(command, cwd={colab.PROJECT!r}, stdout=out, stderr=subprocess.STDOUT,
                           timeout=seconds + 45, check=True)
    except Exception as exc:
        if not status.exists() or json.loads(status.read_text())["status"] == "setup":
            mark("error", str(exc))
        raise
    finally:
        done.set()
        if backup is not None and Path("/content/drive/MyDrive").is_dir():
            try:
                backup.wait(timeout=42)
            except subprocess.TimeoutExpired:
                print("Drive copy still pending", flush=True)
        print(Path("/content/t1-worker.log").read_text()[-1800:], flush=True)
t1_launch()
"""


def download(remote, dst, timeout=130):
    subprocess.run(
        [*CLI, "download", *SESSION, remote, str(dst)],
        timeout=timeout,
        check=True,
        stdout=subprocess.DEVNULL,
    )


def install_part(folder, part, expected, previous):
    if hashlib.sha256(part.read_bytes()).hexdigest() != expected["sha256"]:
        raise ValueError("Part failed SHA-256 validation")
    with zipfile.ZipFile(part) as archive:
        rows = archive.read("metrics.jsonl")
        weights = archive.read("latest.pt")
        dr = archive.read("dr_resolved.json") if "dr_resolved.json" in archive.namelist() else None
    if not weights or not rows.endswith(b"\n"):
        raise ValueError("Incomplete snapshot")
    for line in rows.splitlines():
        item = json.loads(line)
        if item["iteration"] != previous + 1:
            raise ValueError("Non-contiguous remote history")
        previous += 1
    if previous != expected["through"]:
        raise ValueError("Snapshot iteration mismatch")
    if dr is not None:
        manifest = part.parent / "dr_resolved.json"
        manifest.write_bytes(dr)
        manifest.replace(folder / manifest.name)
    archive_dir = folder / "checkpoints"
    archive_dir.mkdir(exist_ok=True)
    dest = archive_dir / f"iter-{previous:07d}.pt"
    temp = part.parent / "snapshot.pt"
    temp.write_bytes(weights)
    temp.replace(dest)
    temp.hardlink_to(dest)
    temp.replace(folder / "latest.pt")
    block = archive_dir / f"iter-{previous:07d}.jsonl"
    block.write_bytes(rows)
    # Rebuild atomically, including after an interrupted sync or duplicate fetch.
    merged = part.parent / "all.jsonl"
    with merged.open("wb") as target:
        for f in sorted(archive_dir.glob("iter-*.jsonl")):
            target.write(f.read_bytes())
    merged.replace(folder / "metrics.jsonl")
    log("Validated", previous, "stage", item["stage"], "toys", item["toys"])


def sync(folder):
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "progress.json"
        download(f"{REMOTE}/progress.json", path, 25)
        state = json.loads(path.read_text())
        previous = state["start"]
        for n, expected in enumerate(state["parts"]):
            marker = folder / f"received-{n:04d}"
            if not marker.exists():
                part = path.parent / f"part-{n:04d}.zip"
                download(f"{REMOTE}/{part.name}", part)
                install_part(folder, part, expected, previous)
                marker.write_text(expected["sha256"])
            elif marker.read_text() != expected["sha256"]:
                raise ValueError("Remote snapshot was replaced")
            previous = expected["through"]
        path.replace(folder / "progress.json")
        return state["status"]


def watch(folder, process, endpoint, limit):
    # The notebook may keep running after the CLI loses its output stream.
    begin = time.time()
    last_good = begin
    while time.time() < limit - 12:
        if owned_endpoint() != endpoint:
            raise RuntimeError("Original T4 no longer in the session store")
        try:
            status = sync(folder)
            last_good = time.time()
            if status in ("finished", "error"):
                if status == "error":
                    download("/content/t1-worker.log", folder / "worker.log")
                    raise RuntimeError("Training error. See progress.json and worker.log.")
                log("Last snapshot confirmed")
                return
        except (OSError, ValueError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
            log("Will retry synchronization", type(exc).__name__)
            if time.time() - last_good > 240 and process.poll() is not None:
                # Only fail early on confirmed remote exit, not on a lost socket.
                state = subprocess.run(
                    [*CLI, "status", *SESSION], timeout=35, capture_output=True, text=True
                )
                if "not found" in state.stderr:
                    raise RuntimeError("T4 was reclaimed by the host")
                if not (folder / "progress.json").exists() and not state.returncode:
                    raise RuntimeError("No training manifest after startup")
        delay = 15 if time.time() - begin < 360 or limit - time.time() < 180 else 90
        time.sleep(
            max(1, min(delay, limit - time.time() - 175 if limit - time.time() > 185 else 12))
        )
    raise TimeoutError("Reached stop deadline before final sync")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_option(parser)
    parser.add_argument("--include-mjcf", action="store_true",
                        help="Include only the local training XML from ignored assets in this Colab transfer")
    parser.add_argument("--hours", type=float, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Start a fresh 0.5 N curriculum unless a matching checkpoint is supplied",
    )
    parser.add_argument(
        "--drive-backup",
        action="store_true",
        help="Mirror to a separately authorized Colab Drive mount",
    )
    parser.add_argument(
        "--budget", type=int, help="Original curriculum budget in seconds, for a resumed segment"
    )
    parser.add_argument(
        "--deadline", type=float, help="Optional earlier UNIX time limit across retries"
    )
    args = parser.parse_args()
    if args.dr_profile != "off" and not args.strict:
        parser.error("--dr-profile requires --strict")
    if not GIT_DIR.is_dir():
        parser.error("Initialize a Git repository first. See START_HERE.md.")
    if args.include_mjcf:
        colab.training_xml()
    elif b"assets/t1.xml" not in colab.git("ls-files", "-z", "--", "assets/t1.xml").split(b"\0"):
        parser.error("The training XML is outside Git. Use --include-mjcf for an authorized Colab run.")
    maximum = 24 if args.strict else 10
    if not 0.5 <= args.hours <= maximum:
        parser.error(f"Use between 0.5 and {maximum} hours")
    budget = args.budget or int(args.hours * 3600)
    if args.strict and not int(args.hours * 3600) <= budget <= 86400:
        parser.error("Invalid curriculum budget")
    if not args.strict and not args.checkpoint:
        args.checkpoint = Path("runs/latest.pt")
    link = ROOT / "runs" / ("strict-current" if args.strict else "current")
    if link.exists() and not link.is_symlink():
        raise FileExistsError(f"Preserve or move the previous archive at {link} first")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = ROOT / "runs" / ("colab-" + stamp)
    folder.mkdir(parents=True)
    unit = "t1-release-" + stamp
    initial = folder / "initial.pt"
    sha = None
    if args.checkpoint:
        shutil.copyfile(args.checkpoint, initial)
        sha = colab.fingerprint(initial)[1]
    if owned_endpoint():
        raise RuntimeError("A project session already exists. Refusing to replace it.")
    start = time.time()
    limit = min(start + int(args.hours * 3600), args.deadline or float("inf"))
    if limit < start + 1200:
        raise RuntimeError("Insufficient time before deadline")
    log("Requesting T4 until", datetime.fromtimestamp(limit).isoformat(timespec="seconds"))
    colab.session_change("start", "T4")
    endpoint = owned_endpoint()
    if not endpoint:
        raise RuntimeError("Missing assigned endpoint")
    worker = None
    try:
        arm(endpoint, limit, unit)
        job = dict(
            start=start,
            limit=limit,
            initial_sha256=sha,
            timer=unit,
            state="setup",
            strict=args.strict,
            dr_profile=args.dr_profile,
            budget=budget,
            drive=args.drive_backup,
        )
        atomic_json(folder / "job.json", job)
        pointer = folder / ".pointer"
        pointer.symlink_to(folder.name)
        pointer.replace(link)
        log("Syncing source and installing GPU environment")
        colab.push(False, include_mjcf=args.include_mjcf)
        if sha:
            colab.cli("upload", str(initial), "/content/t1-start.pt")
        seconds = int(limit - time.time())
        if seconds < 180:
            raise TimeoutError("Insufficient time left")
        log("Launching curriculum with", seconds, "seconds including teardown")
        code = remote_code(
            seconds,
            sha,
            strict=args.strict,
            dr_profile=args.dr_profile,
            drive=folder.name if args.drive_backup else None,
            budget=budget,
        )
        with (folder / "training.log").open("w") as log_file:
            worker = subprocess.Popen(
                [*CLI, "exec", *SESSION, "--timeout", "0"],
                stdin=subprocess.PIPE,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
            worker.stdin.write(code)
            worker.stdin.close()
        job.update(state="active", launched=time.time())
        atomic_json(folder / "job.json", job)
        time.sleep(12)
        watch(folder, worker, endpoint, limit)
        if args.drive_backup and time.time() < limit - 30:
            try:
                worker.wait(timeout=min(45, limit - time.time() - 20))
            except subprocess.TimeoutExpired:
                log("Drive finalization timeout. Local archive is complete.")
        job.update(state="finished")
    finally:
        if "job" in locals() and job["state"] != "finished":
            job.update(state="interrupted")
        released = release(endpoint, unit)
        if "job" in locals():
            job.update(released=released, stopped=time.time())
            atomic_json(folder / "job.json", job)
        if worker and worker.poll() is None:
            worker.terminate()


if __name__ == "__main__":
    main()
