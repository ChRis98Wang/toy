"""Narrow checkpoint compatibility for verified graph and scene changes."""

import hashlib
from pathlib import Path
import subprocess


def lab_scene_resume(ck, runner):
    """3bfdeaa -> scene cleanup only. The caller also requires the exact T1/XML hash."""
    return (ck.get("backend") == "isaaclab" and ck.get("lab_task") == "cat-waypoint-risk"
            and ck.get("continue_on_contact") is True
            and ck.get("runner") == "5ba2daee8e958f1be195324876abda573cc755945941b3bfe60debc72c04d690"
            and runner == "442f6220ae8e2686268d2457465803f28d1be423c7a61b31829fa2d56015203f")


_PARENT = "7270e61550ce80679bba3a83ee05b935ed220407"
_PATCH = "04c363125c23284577542141a31f1809e172a222a46a2787a6991e7015b28a6f"
_CHANGED = (
    "t1/actor_graph.py",
    "t1/contact_cost.py",
    "t1/eth/networks.py",
    "t1/wheel_dynamics.py",
)
# Previous -> current strict and continuing runner digests, respectively.
_RUNNERS = {
    "978ed1bdbeb8252b1c100e0cc8ffe2a5c2e9ef274b28cddb76649ad50169a3d9":
        "b668ec97be321a9bae7b7a3b55c53248c7c433ad1babd546f7f5b3802f6241b2",
    "09e0c7d3901edbe7269b2d3f6297326822adabf5268c3fe80079768ecd0e1f16":
        "cdeea275b852da4c1186197593c3164b3392ec2be3b66885b93920cee22200c0",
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
