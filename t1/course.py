"""A seeded, rigid toy field shared by MuJoCo and ETH's ANYmal terrain queries."""

from __future__ import annotations

from dataclasses import dataclass, replace
import random
from xml.etree import ElementTree as ET

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .domain import PROFILES, compile_robot, sub_seed
from .eth.field import GeometryField
from .eth.heightmap import HeightMap

# A toy's footprint and top surface are rasterized from its MuJoCo parameters.
COLORS = (
    "0.98 .28 .22 1",
    ".10 .50 .91 1",
    ".96 .68 .09 1",
    ".11 .69 .52 1",
    ".63 .34 .88 1",
    ".99 .49 .13 1",
)
START, FINISH, HALF_WIDTH = 0.30, 2.90, 0.55
FAN_HALF_WIDTH = 1.10


def course_half_width(waypoint_mode):
    return {"straight": HALF_WIDTH, "fan": FAN_HALF_WIDTH}[waypoint_mode]


@dataclass(frozen=True)
class Toy:
    kind: str
    x: float
    y: float
    a: float
    b: float
    h: float
    color: str


def layout(seed=7, count=112, dr_profile="off", half_width=HALF_WIDTH):
    """Stratified scatter. Keep the original cell size on the wider fan course."""
    rng = random.Random(seed)
    columns = 16 if half_width == FAN_HALF_WIDTH else 8
    cells = [(i, j) for i in range(16) for j in range(columns)]
    if not 0 <= count <= 128:
        raise ValueError("toys must be between 0 and 128")
    toys = []
    for i, j in rng.sample(cells, count):
        x = START + (i + 0.5 + rng.uniform(-0.17, 0.17)) * (FINISH - START) / 16
        y = -half_width + (j + 0.5 + rng.uniform(-0.16, 0.16)) * 2 * half_width / columns
        kind = rng.choice(("box", "box", "cylinder", "sphere"))
        a, b, h = rng.uniform(0.023, 0.047), rng.uniform(0.019, 0.039), rng.uniform(0.025, 0.067)
        if kind == "sphere":
            a = b = rng.uniform(0.018, 0.035)
            h = 2 * a
        if kind == "cylinder":
            a = b = rng.uniform(0.023, 0.039)
        toys.append(Toy(kind, x, y, a, b, h, rng.choice(COLORS)))
    if dr_profile not in ("off", "dynamics", "deploy"):
        size_rng = random.Random(sub_seed(seed, "toy-geometry"))
        for i, t in enumerate(toys):
            scale = size_rng.uniform(*PROFILES[dr_profile].toy_scale)
            toys[i] = replace(t, a=t.a * scale, b=t.b * scale, h=t.h * scale)
    return toys


def scene_xml(robot, toys, *, dr_profile="off", seed=7):
    root = ET.fromstring(robot)
    compile_robot(root, dr_profile, seed)
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="1 0 3", dir="0.1 -0.2 -1", directional="true")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="5 3 .1",
        rgba=".68 .73 .78 1",
        # Six-dimensional friction also activates spin about the normal.
        # Leave that arm near zero; only rolling resistance is randomized.
        friction="1 .00002 .0001" if dr_profile == "deploy" else "1 .005 .0001",
        # Make the sampled floor friction and solref take precedence over each foot.
        priority="1" if dr_profile in ("dynamics", "deploy") else "0",
        **({"condim": "6"} if dr_profile == "deploy" else {}),
    )
    for i, t in enumerate(toys):
        size = {"box": (t.a, t.b, 0.5 * t.h), "cylinder": (t.a, 0.5 * t.h), "sphere": (t.a,)}[t.kind]
        ET.SubElement(
            world,
            "geom",
            name=f"toy_{i:03d}",
            type=t.kind,
            size=" ".join(map(str, size)),
            pos=f"{t.x} {t.y} {t.h / 2}",
            rgba=t.color,
            friction=".85 .005 .0001",
        )
    return ET.tostring(root, encoding="unicode")


def fields(toys, device, res=0.015, *, half_width=HALF_WIDTH):
    margin_y = half_width + 0.70
    origin = (-1.0, -margin_y)
    xs = np.arange(origin[0], FINISH + 1.1, res)[:, None]
    ys = np.arange(origin[1], margin_y + .01, res)[None, :]
    h = np.zeros((len(xs), ys.shape[1]), dtype=np.float32)
    for t in toys:
        x, y = xs - t.x, ys - t.y
        if t.kind == "box":
            h[(abs(x) <= t.a) & (abs(y) <= t.b)] = t.h
        else:
            r2 = x * x + y * y
            mask = r2 <= t.a**2
            h[mask] = t.h if t.kind == "cylinder" else t.a + np.sqrt(t.a**2 - r2[mask])
    hm = HeightMap(torch.as_tensor(h, device=device), origin, res)
    # Raised toys are forbidden even on their level tops. Smooth distances give
    # gradients inside the empty spaces where height alone is identically zero.
    margin = distance_transform_edt(h == 0) * res if toys else np.full_like(h, 1.0)
    support = gaussian_filter(np.clip((margin - 0.018) / 0.062, 0.0, 1.0), sigma=1.0)
    hm.support = torch.tensor(support, dtype=torch.float32, device=device)
    field = GeometryField(hm.h, origin, res, window=5)
    return hm, field
