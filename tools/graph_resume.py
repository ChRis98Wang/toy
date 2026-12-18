"""One-time compatibility with the preceding CUDA graph patch."""

import hashlib
from pathlib import Path
import subprocess


_PARENT = "58fdd1aa00a8c3485427d51d7f1e155ec0bcaa81"
_PATCH = "2e0cad79cb6ae83f545a070beb39da189553f4a6fa6f3b6ca73aec494397b525"
_CHANGED = (
    "t1/actor_graph.py",
    "t1/contact_cost.py",
    "t1/eth/networks.py",
    "t1/wheel_dynamics.py",
)
# Previous -> current strict and continuing runner digests, respectively.
_RUNNERS = {
    "c5473937d968d2c9a09ddee966a5bcfc9480fa54b00de7ee4a7962430dee04dd":
        "39a4e3489cf6ec3a8241c9c98e65c5d5738575d4434a23bb0d0af504473f33dd",
    "ff4241c2fb4fb7fddc6454153cf5ca5fb797924f622a20cb730e3b6cc600c295":
        "6910985e0fc1336d65106185697befdc15bfb1fb5255572b73c876408688928f",
}


def graph_resume(ck, runner):
    """Match the previous source using the local private XML and pinned Git blobs."""
    if _RUNNERS.get(ck.get("runner")) != runner:
        return False
    root = Path(__file__).resolve().parents[1]
    current = hashlib.sha256()
    previous = hashlib.sha256(b"assets/t1.xml\0" + (root / "assets/t1.xml").read_bytes())
    for path in sorted((root / "t1").rglob("*.py")):
        name = str(path.relative_to(root))
        key = name.encode() + b"\0"
        data = path.read_bytes()
        current.update(key + data)
        if name in _CHANGED:
            try:
                data = subprocess.check_output(
                    ["git", "--no-replace-objects", "cat-file", "blob", _PARENT + ":" + name],
                    cwd=root, stderr=subprocess.DEVNULL, timeout=10,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise ValueError(f"Fetch parent {_PARENT} locally to resume its checkpoint") from exc
        previous.update(key + data)
    return current.hexdigest() == _PATCH and previous.hexdigest() == ck.get("source")
