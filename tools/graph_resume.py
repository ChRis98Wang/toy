"""One-time compatibility with the preceding CUDA graph patch."""

import hashlib
from pathlib import Path
import subprocess


_PARENT = "4b48bcba147a03ac69c91bda28dfdf890563e000"
_PATCH = "fb866da37330ef2a0c16a3c65268be631b4a01abd3ee4b1aa675a80254e24cf5"
_CHANGED = (
    "t1/actor_graph.py",
    "t1/contact_cost.py",
    "t1/eth/networks.py",
    "t1/wheel_dynamics.py",
)
# Previous -> current strict and continuing runner digests, respectively.
_RUNNERS = {
    "bd201c1e919322a74eb8f5f66faabe433553b39c1f53613607af20a6b04145de":
        "85bd3c03af1518db80705ceff713184736e626719faa0affd7c1148a3bf5875a",
    "e8ebbb589840ee004cb0b87ab82e5c97cfffcc0605b849a4d456929c7e17cd36":
        "2b05f264619f0f87343a0b0265e2f6fdf32f83b561f89b75889419b2e0c29588",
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
