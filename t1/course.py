"""A seeded, rigid toy field shared by MuJoCo and ETH's ANYmal terrain queries."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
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
    yaw: float = 0.  # radians, a and b are local half extents
    parts: tuple[Toy, ...] = ()  # absolute poses, one level only
    friction: float = .85

    def __repr__(self):
        # The DR manifest hashes this representation. Keep the two original
        # suites byte-compatible and include every new geometric/material DOF.
        extra = (f", yaw={self.yaw!r}, parts={self.parts!r}, friction={self.friction!r}"
                 if self.yaw or self.parts or self.friction != .85 else "")
        return (f"Toy(kind={self.kind!r}, x={self.x!r}, y={self.y!r}, a={self.a!r}, "
                f"b={self.b!r}, h={self.h!r}, color={self.color!r}{extra})")


# The two original suites keep one collision geom per event ID.
RICH_SHAPES = ("box", "cylinder", "sphere", "bar_x", "bar_y", "puck",
               "capsule_x", "capsule_y", "capsule_z")
VARIED_SHAPES = (*RICH_SHAPES, "l_shape", "t_shape", "step")
UNSEEN_SHAPES = ("cross", "u_shape", "zigzag")

# Tiles (xmin, xmax, ymin, ymax, top fraction) on a local [-3,3] square.
# Every tile extends to the floor. Even the step is a height field, without
# hidden overhangs or overlapping solid volumes at a virtual stacking seam.
_TILES = {
    "l_shape": ((-3, -1, -3, 3, 1), (-1, 3, -3, -1, 1)),
    "t_shape": ((-3, 3, 1, 3, 1), (-1, 1, -3, 1, 1)),
    "step": ((-3, 0, -3, 3, .5), (0, 3, -3, 3, 1)),
    "cross": ((-1, 1, -3, 3, 1), (-3, -1, -1, 1, 1), (1, 3, -1, 1, 1)),
    "u_shape": ((-3, 3, -3, -1, 1), (-3, -1, -1, 3, 1), (1, 3, -1, 3, 1)),
    "zigzag": ((-3, 1, 0, 3, 1), (-1, 3, -3, 0, 1)),
}


def _variety(toys, seed, shapes=RICH_SHAPES):
    """Change silhouettes without consuming any placement or dynamics RNG."""
    rng = random.Random(sub_seed(seed, "toy-shapes-v1"))
    deck = []
    for t in toys:
        if not deck:
            deck = list(shapes)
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
        elif kind in _TILES:
            a, b = uniform(.032, .046), uniform(.032, .040)
            # Oversample near the rear hub's nominal 30 mm clearance.
            h = uniform(.040, .070) if kind == "step" else (
                uniform(.026, .035) if rng.random() < .5 else uniform(.016, .070))
        else:
            r = uniform(.013, .019)
            a = uniform(.033, .047) if kind == "capsule_x" else r
            b = uniform(.030, .039) if kind == "capsule_y" else r
            h = 2 * r
        yield replace(t, kind=kind, a=a, b=b, h=h)


def _parts(t):
    c, s = math.cos(t.yaw), math.sin(t.yaw)
    for left, right, bottom, top, height in _TILES[t.kind]:
        u, v = (right + left) * t.a / 6, (top + bottom) * t.b / 6
        yield replace(t, kind="box", x=t.x + c*u - s*v, y=t.y + s*u + c*v,
                      a=(right-left)*t.a/6, b=(top-bottom)*t.b/6, h=height*t.h)


def _place(toys, seed, half_width, columns, cells):
    """Interleave singles with near neighbours, keeping each rotated toy inside its cell."""
    rng = random.Random(sub_seed(seed, "toy-placement-v2"))
    yaw_rng = random.Random(sub_seed(seed, "toy-yaw-v2"))
    surface = random.Random(sub_seed(seed, "toy-material-v2"))
    dx, dy = (FINISH - START) / 16, 2 * half_width / columns
    cells = cells.copy()
    rng.shuffle(cells)
    poses = []
    while len(poses) < len(toys):
        i, j = cells.pop()
        if len(poses)+1 < len(toys) and rng.random() < .5:
            nearby = [(u, v) for u, v in cells if abs(i-u) + abs(j-v) == 1]
            if nearby:
                u, v = rng.choice(nearby)
                cells.remove((u, v))
                side = rng.uniform(-.6, .6)
                x, y = (u-i, side) if u != i else (side, v-j)
                poses.extend(((i, j, x, y), (u, v, -x if u != i else x, -y if v != j else y)))
                continue
        poses.append((i, j, rng.uniform(-1, 1), rng.uniform(-1, 1)))

    for t, (i, j, u, v) in zip(toys, poses, strict=True):
        yaw = 0. if yaw_rng.random() < .25 else yaw_rng.uniform(-math.pi, math.pi)
        c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
        # Exact for boxes, conservative enclosing rectangle for capsules.
        a, b = c*t.a + s*t.b, s*t.a + c*t.b
        if t.kind in ("sphere", "cylinder", "capsule_z"):
            a = b = t.a
        rx, ry = dx/2 - a - .002, dy/2 - b - .002
        if min(rx, ry) < 0:
            raise ValueError("Course too narrow for rotated toys")
        t = replace(t, yaw=yaw, x=START + (i+.5)*dx + u*rx, y=-half_width + (j+.5)*dy + v*ry,
                    friction=surface.uniform(.4, 1.5))
        yield replace(t, parts=tuple(_parts(t))) if t.kind in _TILES else t


def collision_parts(toys):
    """Exact MJCF primitives in world coordinates, including each compound's tiles."""
    for toy in toys:
        yield from getattr(toy, "parts", ()) or (toy,)


def footprint_parts(toys):
    """Exact planar stadium = center rectangle plus two end disks.

    Used only for XY intersection queries. Physical toys keep a single ID.
    """
    for toy in collision_parts(toys):
        if toy.kind not in ("capsule_x", "capsule_y"):
            yield toy
            continue
        r = min(toy.a, toy.b)
        x, y = toy.a - r, toy.b - r
        yield replace(toy, kind="box", a=x or r, b=y or r)
        c, s = math.cos(toy.yaw), math.sin(toy.yaw)
        for sign in (-1, 1):
            yield replace(toy, kind="cylinder", x=toy.x + sign * (x*c - y*s),
                          y=toy.y + sign * (x*s + y*c), a=r, b=r)


def scene_shapes(toy_shapes, seed):
    """Keep one legacy deck in every four consecutive mixed-v2 layouts."""
    if toy_shapes == "mixed-v2":
        return "rich" if seed % 4 == 0 else "varied"
    return toy_shapes


def layout(seed=7, count=112, dr_profile="off", half_width=HALF_WIDTH, toy_shapes="classic"):
    """Stratified scatter. Keep the original cell size on the wider fan course."""
    toy_shapes = scene_shapes(toy_shapes, seed)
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
    decks = {"rich": RICH_SHAPES, "varied": VARIED_SHAPES, "unseen": UNSEEN_SHAPES}
    if toy_shapes in decks:
        toys = list(_variety(toys, seed, decks[toy_shapes]))
    elif toy_shapes != "classic":
        raise ValueError("Expected classic, rich, mixed-v2, varied or unseen toy shapes")
    if dr_profile not in ("off", "dynamics", "deploy"):
        size_rng = random.Random(sub_seed(seed, "toy-geometry"))
        for i, t in enumerate(toys):
            scale = size_rng.uniform(*PROFILES[dr_profile].toy_scale)
            toys[i] = replace(t, a=t.a * scale, b=t.b * scale, h=t.h * scale)
    if toy_shapes in ("varied", "unseen"):
        toys = list(_place(toys, seed, half_width, columns, cells))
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
    for i, toy in enumerate(toys):
        for j, t in enumerate(toy.parts or (toy,)):
            name = f"toy_{i:03d}" + (f"_{j}" if j else "")
            pose = dict(pos=f"{t.x} {t.y} {t.h / 2}")
            kind = t.kind
            if kind.startswith("capsule_"):
                r = min(t.a, t.b, t.h / 2)
                u, v, dz = t.a - r, t.b - r, t.h / 2 - r
                c, s = math.cos(t.yaw), math.sin(t.yaw)
                dx, dy = u*c - v*s, u*s + v*c
                endpoints = (t.x-dx, t.y-dy, t.h/2-dz, t.x+dx, t.y+dy, t.h/2+dz)
                pose = dict(fromto=" ".join(map(str, endpoints)))
                kind, size = "capsule", (r,)
            else:
                if kind == "box" and t.yaw:
                    pose["quat"] = f"{math.cos(t.yaw/2)} 0 0 {math.sin(t.yaw/2)}"
                size = {"box": (t.a, t.b, 0.5 * t.h), "cylinder": (t.a, 0.5 * t.h), "sphere": (t.a,)}[kind]
            ET.SubElement(
                world, "geom", name=name, type=kind, size=" ".join(map(str, size)),
                **pose, rgba=t.color,
                friction=".85 .005 .0001" if t.friction == .85 else f"{t.friction} .005 .0001",
            )
    return ET.tostring(root, encoding="unicode")


def fields(toys, device, res=0.015, *, half_width=HALF_WIDTH):
    margin_y = half_width + 0.70
    origin = (-1.0, -margin_y)
    xs = np.arange(origin[0], FINISH + 1.1, res)[:, None]
    ys = np.arange(origin[1], margin_y + .01, res)[None, :]
    h = np.zeros((len(xs), ys.shape[1]), dtype=np.float32)
    for t in collision_parts(toys):
        x, y = xs - t.x, ys - t.y
        if t.yaw and t.kind in ("box", "capsule_x", "capsule_y"):
            c, s = math.cos(t.yaw), math.sin(t.yaw)
            x, y = c*x + s*y, c*y - s*x
        if t.kind == "box":
            mask = (abs(x) <= t.a) & (abs(y) <= t.b)
            h[mask] = np.maximum(h[mask], t.h)  # Higher tile wins at a step boundary.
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
    field = GeometryField(hm.h, origin, res, window=5)
    return hm, field
