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


# 21ff739 -> rear hub reset guard and passive Cat diagnostics. The learner,
# domain vector, optimizer layouts and action contract are unchanged.
_HUB_PARENT = "21ff739725e33038ae4e4b3ed364b51370f50de3"
_HUB_PATCH = "3d9a4d28b5500f3fd6832f8cb1dc4f74a3ef0e6b9329dd125a56efa70146b0a8"
_HUB_RUNNERS = {
    "40c7916d5f19f9b9b304d56c4ed7974ed6037d9c4612b41a0acf3f7aa943a468":
        "c88cd381f1b5984365a33dd8cbbdf47e04a822a498b0d26b05fde189ffdc29b0",
    "258cadd35f2d9664ea650208cbb22b556f6b4b4527629f852b04c744f925eb25":
        "cb572bed0b7903903e7866a80670fd82ce4c0a523def064643e8588dad50c681",
}


# b6c1154 keeps the original solver on resume. Only interactive mjlab
# playback opts into the new t1/sim.py constructor arguments.
_CONE_PARENT = "b6c11548ff7229c5576ccaecd35bb2f0dbeb2ad4"
_CONE_PATCH = "fb23d68340a6c35a1038bd9cec6e31a3495741607a50d1f40c0bd28d8d3e3bc8"
_CONE_RUNNERS = {
    "ad39a7956c0f10e3b939fcb83b35efad2f55c77aa52b3b9e454ef39348e4d2a4":
        "70052b5a7d110655a86a1f3fe281da835ae648df73a57b7bd77cc0f67ab0e98c",
    "d69a3bb1afa17764dcec80239f1ea31f17a9e26e32f2ab3a8fc1dab2ce75b48b":
        "82bde2e3425bf0d4a780cb5b163702bbbc61ee94c7c9c02cd0986a5e70112315",
}


def graph_resume(ck, runner):
    """Match the previous source using the local private XML and pinned Git blobs."""
    if runner and _CONE_RUNNERS.get(ck.get("runner")) == runner:
        if ck.get("record", {}).get("contact_cone", "pyramidal") != "pyramidal":
            return False
        parent, patch, changed = _CONE_PARENT, _CONE_PATCH, ("t1/sim.py",)
    elif _HUB_RUNNERS.get(ck.get("runner")) == runner:
        parent, patch, changed = _HUB_PARENT, _HUB_PATCH, ("t1/dynamics.py",)
    elif _RUNNERS.get(ck.get("runner")) == runner:
        parent, patch, changed = _PARENT, _PATCH, _CHANGED
    else:
        return False
    root = Path(__file__).resolve().parents[1]
    current = hashlib.sha256()
    previous = hashlib.sha256(b"assets/t1.xml\0" + (root / "assets/t1.xml").read_bytes())
    for path in sorted((root / "t1").rglob("*.py")):
        name = str(path.relative_to(root))
        key = name.encode() + b"\0"
        data = path.read_bytes()
        current.update(key + data)
        if name in changed:
            try:
                data = subprocess.check_output(
                    ["git", "--no-replace-objects", "cat-file", "blob", parent + ":" + name],
                    cwd=root, stderr=subprocess.DEVNULL, timeout=10,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise ValueError(f"Fetch parent {parent} locally to resume its checkpoint") from exc
        previous.update(key + data)
    return current.hexdigest() == patch and previous.hexdigest() == ck.get("source")
