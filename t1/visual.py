"""Optional manufacturer meshes for local display only. Simulation stays primitive-based."""

from pathlib import Path
import os
from xml.etree import ElementTree as ET

import mujoco

from .course import scene_xml
from .robot import robot_xml


def display_model(toys, kd=0.5):
    fallback = Path(__file__).resolve().parents[1] / "robot_source" / "meshes"
    if not fallback.is_dir():
        fallback = Path.home() / "supermimic_vibed/data/primebot-t1-urdf/meshes"
    meshes = Path(os.environ.get("T1_MESHDIR", fallback)).expanduser()
    root = ET.fromstring(scene_xml(robot_xml(kd), toys))
    root.find(".//geom[@name='floor']").set("size", "0 0 .1")
    bodies = root.findall(".//body")

    def meshname(body):
        name = body.get("name")
        return "baselink" if name == "BASELINK" else name

    if all((meshes / (meshname(b) + ".STL")).is_file() for b in bodies):
        asset = ET.SubElement(root, "asset")
        for b in bodies:
            name = meshname(b)
            for g in b.findall("geom"):
                g.set("rgba", "0 0 0 0")
            ET.SubElement(asset, "mesh", name=name, file=str(meshes / (name + ".STL")))
            color = ".84 .87 .90 1"
            if "KNEE" in name or "FOOT" in name:
                color = ".14 .17 .21 1"
            if "ROLL" in name:
                color = ".30 .35 .4 1"
            ET.SubElement(
                b, "geom", type="mesh", mesh=name, contype="0", conaffinity="0", density="0", rgba=color
            )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
