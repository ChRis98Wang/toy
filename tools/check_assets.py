"""Verify the local T1 assets without contacting GitHub or reading from another checkout."""

import hashlib
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "robot_source"


def verify():
    manifest = ROOT / "assets" / "SHA256SUMS"
    if manifest.exists():
        entries = manifest.read_text().splitlines()
        for line in entries:
            expected, name = line.split("  ", 1)
            path = ROOT / name
            if not path.resolve().is_relative_to(ROOT) or not path.is_file():
                raise ValueError(f"Missing or invalid local asset {name}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
        print(f"Verified {len(entries)} asset checksums")

    urdf = SOURCE / "urdf/T1-V2.urdf"
    meshes = {
        (urdf.parent / node.attrib["filename"]).resolve()
        for node in ET.parse(urdf).iter("mesh")
    }
    if len(meshes) != 17 or any(
        not p.is_file() or p.parent != SOURCE / "meshes" for p in meshes
    ):
        raise ValueError("Expected 17 distinct local T1 STL meshes")
    for filename in [
        urdf,
        *(
            SOURCE / "xml" / name
            for name in (
                "T1-V2.xml",
                "T1-V2mesh.xml",
                "scene_plane.xml",
                "scene_terrain.xml",
            )
        ),
    ]:
        model = mujoco.MjModel.from_xml_path(str(filename))
        if model.nmesh != 17:
            raise ValueError(f"Unexpected mesh count in {filename.name}")
        print(f"Loaded {filename.relative_to(ROOT)} with {model.nmesh} meshes")

    from t1 import robot
    from t1.course import layout
    from t1.visual import display_model

    os.environ["T1_MESHDIR"] = str(SOURCE / "meshes")
    model = mujoco.MjModel.from_xml_string(robot.robot_xml())
    if model.key("home").id != 0 or model.nmesh != 0 or model.nu != 12:
        raise ValueError(
            "Expected the reduced T1 training model with the home keyframe"
        )
    names = tuple(model.joint(int(j)).name for j in model.actuator_trnid[:, 0])
    if names != robot.ACTUATED_JOINT_NAMES or any(
        model.dof_damping[i + 6] != 0.5 for i in robot.WHEEL_INDICES
    ):
        raise ValueError("Unexpected T1 leg actuators or passive wheel damping")
    view = display_model(layout(7, 16))
    if view.nmesh != 17 or view.nu != model.nu:
        raise ValueError("Playback mesh or actuator mismatch")
    print(
        "Verified T1 training and playback with 12 leg actuators, two passive wheels and 17 visual meshes"
    )


if __name__ == "__main__":
    verify()
