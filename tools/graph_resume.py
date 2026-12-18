"""One-time compatibility with the preceding CUDA graph patch."""

import hashlib
from pathlib import Path
import subprocess


_PARENT = "ef3445ce74e4212e45e49b44b030c0e557fb8a84"
_PATCH = "60613bcabd826b75fc82d8954dd2b22d9a7bb65d87def99f7d4b9be336421851"
_CHANGED = (
    "t1/actor_graph.py",
    "t1/eth/networks.py",
    "t1/wheel_dynamics.py",
)
# Previous -> current strict and continuing runner digests, respectively.
_RUNNERS = {
    "e18f42d986ea547611cdc69949237794aeb51f4af960646bdd6f98e62544bb8f":
        "2c432ac605a5a73279cf17153e451a973f671d135c7fa89ff6e6313e8a2dff63",
    "2d3868004c2d50fd6eb0945a7e14ec1026b83f3f1d2235c043c6d65938537e1a":
        "c45040ff0c23dc2d67bf1746d541c93e42f5e83b9d5c6fe2b94155520ae04de4",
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
