"""One-time compatibility with the preceding CUDA graph patch."""

import hashlib
from pathlib import Path
import subprocess


_PARENT = "e260d468017fc44a44d8b2f9723923d5edaea24d"
_PATCH = "91b9b1da86065c67879d44917a26c5d790175654609dc4a4d5882301caeb1eee"
_CHANGED = (
    "t1/actor_graph.py",
    "t1/contact_cost.py",
    "t1/eth/networks.py",
    "t1/wheel_dynamics.py",
)
# Previous -> current strict and continuing runner digests, respectively.
_RUNNERS = {
    "09284527270e92b25106ebc6a11d5cec8065bb1e9a4f78f1f9849f648f1e8a83":
        "d061946f1124864634d86c613d1c3f580da526089b98647cfcf2c3b367d80754",
    "4f597f074a682d95f3b5b77dd06df88f91a748e5df51c4bebc75da883afe6b1b":
        "f9c2a52bf8a3840ae6ac59dd3746fd791600ffa489f9b2a0faec6ec533afe8f4",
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
