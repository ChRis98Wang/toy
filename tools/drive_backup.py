"""Mirror this training run on the Colab VM to a user-authorized Drive mount."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def put(path, data):
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)
    if digest(path.read_bytes()) != digest(data):
        raise IOError(f"Read-back mismatch on {path.name}")


def mirror(source, folder, status):
    state = json.loads((source / "progress.json").read_text())
    parts = state["parts"]
    if len(parts) == status.get("count", -1) and state["status"] == status.get("state"):
        return state["status"]
    for n in range(status.get("count", 0), len(parts)):
        data = (source / f"part-{n:04d}.zip").read_bytes()
        if digest(data) != parts[n]["sha256"]:
            raise ValueError(f"Bad training snapshot {n}")
        put(folder / "checkpoints" / f"part-{n:04d}.zip", data)
    if parts:
        n = len(parts) - 1
        with zipfile.ZipFile(source / f"part-{n:04d}.zip") as archive:
            weights = archive.read("latest.pt")
            if "dr_resolved.json" in archive.namelist():
                put(folder / "dr_resolved.json", archive.read("dr_resolved.json"))
        put(folder / "latest.pt", weights)
        state["latest_sha256"] = digest(weights)
        # Each immutable part includes the incremental log. Consolidate on the hour and at exit.
        if n % 12 == 0 or state["status"] in ("finished", "error"):
            buf = bytearray()
            for i in range(n + 1):
                with zipfile.ZipFile(source / f"part-{i:04d}.zip") as archive:
                    buf.extend(archive.read("metrics.jsonl"))
            put(folder / "metrics.jsonl", bytes(buf))
    put(folder / "progress.json", (json.dumps(state, allow_nan=False) + "\n").encode())
    status.update(
        state=state["status"],
        count=len(parts),
        through=parts[-1]["through"] if parts else None,
        sha256=state.get("latest_sha256"),
        verified=time.time(),
        folder=folder.name,
    )
    put(source / "drive-status.json", (json.dumps(status) + "\n").encode())
    print(status, flush=True)
    return state["status"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("deadline", type=float)
    args = p.parse_args()
    if not re.fullmatch(r"colab-[0-9]{8}-[0-9]{6}", args.name):
        raise ValueError("Invalid training run")
    mount = Path("/content/drive")
    source = Path("/content/t1-runs")
    folder = mount / "MyDrive" / "QYRO_T1" / args.name
    status = {}
    while time.time() < args.deadline:
        try:
            if not os.path.ismount(mount) or not (mount / "MyDrive").is_dir():
                raise RuntimeError("Drive is not mounted")
            if not status:
                (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
                initial = Path("/content/t1-start.pt")
                if initial.is_file():
                    data = initial.read_bytes()
                    put(folder / "initial.pt", data)
                    status.update(initial_sha256=digest(data))
            if mirror(source, folder, status) in ("finished", "error"):
                return
            time.sleep(4)
        except Exception as exc:
            print(time.time(), type(exc).__name__, str(exc)[:300], flush=True)
            time.sleep(8)


if __name__ == "__main__":
    main()
