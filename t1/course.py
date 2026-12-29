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
# Same finish and fan width. The whole footprint fits in a 2.20 m square.
SQUARE_START = FINISH - 2 * FAN_HALF_WIDTH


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


# Keep exactly one collision geom and one stable event ID per toy. All half
# extents are world aligned, including the rounded ends of each capsule.
RICH_SHAPES = ("box", "cylinder", "sphere", "bar_x", "bar_y", "puck",
               "capsule_x", "capsule_y", "capsule_z")


def _variety(toys, seed):
    """Change silhouettes without consuming any placement or dynamics RNG."""
    rng = random.Random(sub_seed(seed, "toy-shapes-v1"))
    deck = []
    for t in toys:
        if not deck:
            deck = list(RICH_SHAPES)
            rng.shuffle(deck)
        kind = deck.pop()
        uniform = rng.uniform
        if kind == "box":
            a, b, h = uniform(.023, .047), uniform(.019, .039), uniform(.025, .067)
        elif kind in ("bar_x", "bar_y"):
            a, b = uniform(.034, .039), uniform(.012, .017)
            if kind == "bar_y":
                a, b = b, a
            kind, h = "box", uniform(.024, .048)
        elif kind in ("puck", "cylinder"):
            a = b = uniform(.034, .039) if kind == "puck" else uniform(.019, .031)
            kind, h = "cylinder", uniform(.016, .023) if kind == "puck" else uniform(.035, .067)
        elif kind == "sphere":
            a = b = uniform(.018, .035)
            h = 2 * a
        elif kind == "capsule_z":
            a = b = uniform(.014, .019)
            h = uniform(.046, .067)
        else:
            r = uniform(.013, .019)
            a = uniform(.033, .047) if kind == "capsule_x" else r
            b = uniform(.030, .039) if kind == "capsule_y" else r
            h = 2 * r
        yield replace(t, kind=kind, a=a, b=b, h=h)


def footprint_parts(toys):
    """Exact planar stadium = center rectangle plus two end disks.

    Used only for XY intersection queries. Physical toys keep a single ID.
    """
    for toy in toys:
        if toy.kind not in ("capsule_x", "capsule_y"):
            yield toy
            continue
        r = min(toy.a, toy.b)
        x, y = toy.a - r, toy.b - r
        yield replace(toy, kind="box", a=x or r, b=y or r)
        for sign in (-1, 1):
            yield replace(toy, kind="cylinder", x=toy.x + sign * x, y=toy.y + sign * y, a=r, b=r)


def layout(seed=7, count=112, dr_profile="off", half_width=HALF_WIDTH, toy_shapes="classic", *, front_square=False):
    """Stratified scatter. Keep the original cell size on the wider fan course."""
    if front_square and (half_width != FAN_HALF_WIDTH or dr_profile != "deploy"):
        raise ValueError("Front square requires the deploy fan course")
    start = SQUARE_START if front_square else START
    # 0.35 cell = 48.125 mm > largest longitudinal half extent (47 mm).
    jitter = .15 if front_square else .17
    rng = random.Random(seed)
    columns = 16 if half_width == FAN_HALF_WIDTH else 8
    cells = [(i, j) for i in range(16) for j in range(columns)]
    if not 0 <= count <= 128:
        raise ValueError("toys must be between 0 and 128")
    toys = []
    for i, j in rng.sample(cells, count):
        x = start + (i + 0.5 + rng.uniform(-jitter, jitter)) * (FINISH - start) / 16
        y = -half_width + (j + 0.5 + rng.uniform(-0.16, 0.16)) * 2 * half_width / columns
        kind = rng.choice(("box", "box", "cylinder", "sphere"))
        a, b, h = rng.uniform(0.023, 0.047), rng.uniform(0.019, 0.039), rng.uniform(0.025, 0.067)
        if kind == "sphere":
            a = b = rng.uniform(0.018, 0.035)
            h = 2 * a
        if kind == "cylinder":
            a = b = rng.uniform(0.023, 0.039)
        toys.append(Toy(kind, x, y, a, b, h, rng.choice(COLORS)))
    if toy_shapes == "rich":
        toys = list(_variety(toys, seed))
    elif toy_shapes != "classic":
        raise ValueError("Expected classic or rich toy shapes")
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
        pose = dict(pos=f"{t.x} {t.y} {t.h / 2}")
        kind = t.kind
        if kind.startswith("capsule_"):
            half = (t.a, t.b, t.h / 2)
            r = min(half)
            axis = "xyz".index(kind[-1])
            end = [t.x, t.y, t.h / 2]
            start = end.copy()
            start[axis] -= half[axis] - r
            end[axis] += half[axis] - r
            pose = dict(fromto=" ".join(map(str, start + end)))
            kind, size = "capsule", (r,)
        else:
            size = {"box": (t.a, t.b, 0.5 * t.h), "cylinder": (t.a, 0.5 * t.h), "sphere": (t.a,)}[kind]
        ET.SubElement(
            world,
            "geom",
            name=f"toy_{i:03d}",
            type=kind,
            size=" ".join(map(str, size)),
            **pose,
            rgba=t.color,
            friction=".85 .005 .0001",
        )
    return ET.tostring(root, encoding="unicode")


def fields(toys, device, res=0.015, *, half_width=HALF_WIDTH, front_square=False):
    margin_y = half_width + 0.70
    origin = (-1.90 if front_square else -1.0, -margin_y)
    xs = np.arange(origin[0], FINISH + 1.1, res)[:, None]
    ys = np.arange(origin[1], margin_y + .01, res)[None, :]
    h = np.zeros((len(xs), ys.shape[1]), dtype=np.float32)
    for t in toys:
        x, y = xs - t.x, ys - t.y
        if t.kind == "box":
            h[(abs(x) <= t.a) & (abs(y) <= t.b)] = t.h
        elif t.kind.startswith("capsule_"):
            r = min(t.a, t.b)
            # Top of the swept sphere at the closest point on its XY segment.
            r2 = np.maximum(abs(x) - (t.a - r), 0.)**2 + np.maximum(abs(y) - (t.b - r), 0.)**2
            mask = r2 <= r**2
            h[mask] = t.h - r + np.sqrt(r**2 - r2[mask])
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
    hm.toy_margin = torch.tensor(margin, dtype=torch.float32, device=device)
    field = GeometryField(hm.h, origin, res, window=5)
    return hm, field
