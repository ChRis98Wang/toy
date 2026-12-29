"""Display-only MuJoCo primitives and live telemetry for the T1 play window."""

from collections import deque
from functools import lru_cache
from math import isqrt
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from t1.course import FINISH, HALF_WIDTH
from t1.robot import BODY_RADII, LEGS, RADII
from tools.probes import BODIES

G = mujoco.mjtGeom
IDENTITY = np.eye(3).ravel()
ZERO = np.zeros(3)
DIMS = np.array([0.001, 0.001, 0.001])
MAGENTA = (1.0, 0.13, 0.72, 1.0)
CYAN = (0.0, 0.90, 1.0, 1.0)
GOLD = (1.0, 0.62, 0.04, 1.0)
LIME = (0.52, 1.0, 0.22, 1.0)
GROUND, HIGH = (0.12, 0.27, 0.52, 0.92), (1.0, 0.93, 0.28, 1.0)
RAD = (*RADII, *BODY_RADII)


def shape(scene, kind, size, point, rgba):
    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        kind,
        np.asarray(size, float),
        np.asarray(point, float),
        IDENTITY,
        np.asarray(rgba, np.float32),
    )
    geom.emission = 0.50
    geom.specular = 0
    scene.ngeom += 1
    return geom


def link(scene, kind, start, end, width, color):
    geom = shape(scene, kind, DIMS, ZERO, color)
    if geom is not None:
        mujoco.mjv_connector(geom, kind, width, np.asarray(start, float), np.asarray(end, float))


# Mirror the crossing plane in Task.reward. FINISH alone is the last toy row.
# Fan mode adds a moving marker for the current policy command.
GOAL_X = FINISH + 0.22
GOAL_HALF_WIDTH = HALF_WIDTH - 0.14
MINT = (0.04, 0.90, 0.59, 1.0)
NAVY = (0.02, 0.10, 0.18, 1.0)
WHITE = (0.96, 1.0, 1.0, 1.0)


def draw_front_square(scene):
    """Draw only on the viewer scene. The simulated world and ToF are untouched."""
    from t1.course import FAN_HALF_WIDTH as y, SQUARE_START
    corners = [(SQUARE_START, -y, .002), (FINISH, -y, .002),
               (FINISH, y, .002), (SQUARE_START, y, .002)]
    for a, b in zip(corners, corners[1:] + corners[:1]):
        link(scene, G.mjGEOM_LINE, a, b, 2., CYAN)


def waypoint_status(pos, reached=False, *, route=None, half_width=GOAL_HALF_WIDTH):
    """Keep the finish gate separate from a sampled target. Only physics awards a goal."""
    result = dict(
        center_xy_m=[GOAL_X, 0.0],
        half_width_m=half_width,
        remaining_x_m=max(0.0, GOAL_X - float(pos[0])),
        reached=bool(reached),
    )
    if route is not None:
        x, y, yaw = route[0, :3].tolist()
        result.update(target_xy_m=[x, y], target_yaw_rad=yaw)
    return result


def draw_waypoint(scene, pos, reached=False, *, target=None, yaw=0., half_width=GOAL_HALF_WIDTH):
    """Mark the finish gate, plus a short bearing arrow for close follow shots."""
    x, w = GOAL_X, half_width
    shape(scene, G.mjGEOM_BOX, (0.028, w, 0.002), (x, 0, 0.003), NAVY)
    shape(scene, G.mjGEOM_BOX, (0.014, w, 0.002), (x, 0, 0.006), MINT)
    for y in (-w, w):
        link(scene, G.mjGEOM_CYLINDER, (x, y, 0), (x, y, 0.22), 0.012, NAVY)
        link(scene, G.mjGEOM_CYLINDER, (x, y, 0.15), (x, y, 0.22), 0.014, MINT)
        shape(scene, G.mjGEOM_SPHERE, (0.019,) * 3, (x, y, 0.22), WHITE)
    for i, (radius, color) in enumerate(((0.088, NAVY), (0.068, WHITE), (0.048, MINT))):
        shape(scene, G.mjGEOM_CYLINDER, (radius, 0.001, 0), (x, 0, 0.010 + i * 0.003), color)
    pin = shape(scene, G.mjGEOM_SPHERE, (0.033,) * 3, (x, 0, 0.29), MINT)
    if pin is not None:
        pin.label = "REACHED" if reached else "GOAL"
    link(scene, G.mjGEOM_ARROW, (x, 0, 0.27), (x, 0, 0.035), 0.016, MINT)

    tx, ty = (x, 0.) if target is None else target
    if target is not None and not reached:
        pin = shape(scene, G.mjGEOM_SPHERE, (0.025,) * 3, (tx, ty, 0.19), GOLD)
        if pin is not None:
            pin.label = "WP"
        link(scene, G.mjGEOM_CYLINDER, (tx, ty, 0.01), (tx, ty, 0.19), 0.005, GOLD)
        direction = np.array([np.cos(yaw), np.sin(yaw), 0.])
        origin = np.array([tx, ty, 0.14])
        link(scene, G.mjGEOM_ARROW, origin, origin + 0.11 * direction, 0.012, GOLD)

    # Keep the bearing short so it never depicts a planned path.
    if not reached and pos[0] < x:
        direction = np.array([tx - pos[0], ty - pos[1], 0.0])
        distance = np.linalg.norm(direction)
        if distance > 0.08:
            start = np.asarray(pos[:3]) + [0.0, 0.0, 0.16]
            end = start + direction * min(1.0, 0.24 / distance)
            link(scene, G.mjGEOM_ARROW, start, end, 0.014, GOLD if target is not None else MINT)


def draw_scan(scene, xyz, centers, *, grid=True, fpm=True, selected=None):
    """The sampled world heights and the centre of each yaw-aligned policy patch."""
    for foot, points in enumerate(xyz):
        if selected is not None and foot != selected:
            continue
        if grid:
            for point in points:
                shape(
                    scene,
                    G.mjGEOM_SPHERE,
                    (0.005,) * 3,
                    point + [0, 0, 0.005],
                    HIGH if point[2] > 0.006 else GROUND,
                )
        if fpm:
            center = points[len(points) // 2]
            # FPM estimates horizontal displacement. Only the ground height is queried.
            p = center + [0, 0, 0.009]
            shape(scene, G.mjGEOM_CYLINDER, (0.019, 0.003, 0), p, MAGENTA)
            shape(
                scene,
                G.mjGEOM_CYLINDER,
                (0.007, 0.003, 0),
                p + [0, 0, 0.003],
                (1.0, 1.0, 1.0, 1.0),
            )
            link(scene, G.mjGEOM_LINE, centers[foot], p, 2.0, MAGENTA)
            link(scene, G.mjGEOM_LINE, p, p + [0, 0, 0.042], 2.0, MAGENTA)


def scene_layers(scene, frame, layers):
    selected = layers.body
    if frame.xyz is not None:
        foot = selected % 4 if layers.solo and selected != 12 else None
        draw_scan(scene, frame.xyz, frame.centers, grid=layers.grid, fpm=layers.fpm, selected=foot)
    for j, center in enumerate(frame.centers):
        focus = j == selected
        if layers.solo and not focus:
            continue
        if layers.bodies:
            color = (*LIME[:3], 0.36 if focus else 0.15)
            if j in (2, 3):
                axis = frame.axes[j - 2] * 0.015
                link(scene, G.mjGEOM_CYLINDER, center - axis, center + axis, RAD[j] + 0.002, color)
            else:
                shape(scene, G.mjGEOM_SPHERE, (RAD[j] + 0.002,) * 3, center, color)
            points = [frame.point[j]]
            if j in (2, 3):
                mask = frame.wheel_gap[j - 2] <= .025
                mask[0] = True
                points = frame.wheel_point[j - 2, mask]
            for point in points:
                shape(scene, G.mjGEOM_SPHERE, (0.010 if focus else 0.0055,) * 3, point, LIME)
            if focus:
                end = center + [0, 0, RAD[j] + 0.064]
                link(scene, G.mjGEOM_LINE, center, end, 2.0, LIME)
                label = shape(scene, G.mjGEOM_SPHERE, (0.005,) * 3, end, LIME)
                if label is not None:
                    label.label = BODIES[j]
        if layers.forces:
            # Arrow tails are shifted by 9 mm so coincident forces remain distinguishable.
            for forces, origins, sign, color in (
                (frame.predicted, frame.point, -1.0, CYAN),
                (frame.measured, frame.measured_point, 1.0, GOLD),
            ):
                if forces is None:
                    continue
                if j in (2, 3) and forces is frame.predicted:
                    patches = zip(frame.wheel_force[j - 2], frame.wheel_point[j - 2])
                else:
                    patches = [(forces[j], origins[j])]
                for vector, point in patches:
                    norm = np.linalg.norm(vector)
                    if not np.isfinite(norm) or norm < 0.5:
                        continue
                    origin = point + [0, sign * 0.009, 0.005]
                    end = origin + vector * min(layers.scale, 0.45 / norm)
                    link(scene, G.mjGEOM_ARROW, origin, end, 0.008 if focus else 0.005, color)


class Layers:
    def __init__(self, args):
        self.body = BODIES.index(args.body)
        self.waypoint = args.waypoint
        self.solo = args.solo
        self.scale = args.force_scale
        self.bodies = self.forces = not args.clean
        self.fpm = self.grid = not args.clean if args.fpm is None else args.fpm
        self.obs = False
        self.show = not args.clean
        self.history = deque(maxlen=100)
        self.next_refresh = 0.0

    def key(self, key):
        self.next_refresh = 0.0
        for digit, attr in enumerate(("fpm", "grid", "bodies", "forces", "solo"), 1):
            if key == ord(str(digit)):
                setattr(self, attr, not getattr(self, attr))
        if key in (ord("["), ord("]")):
            self.body = (self.body + (1 if key == ord("]") else -1)) % len(BODIES)
        if key == ord("F"):
            self.fpm = self.grid = not (self.fpm or self.grid)
        if key == ord("W"):
            self.waypoint = not self.waypoint
        if key == ord("O"):
            if self.show:
                self.obs = not self.obs
            self.show = True
        if key == ord("P"):
            self.show = not self.show

    def sample(self, frame):
        if frame.measured is not None:
            wm = np.full(len(BODIES), np.nan) if frame.predicted is None else frame.predicted[:, 2]
            self.history.append(np.stack([wm, frame.measured[:, 2]]))

    def panel(self, window, frame):
        if not self.show or time.monotonic() < self.next_refresh:
            return
        self.next_refresh = time.monotonic() + 0.08
        show_panel(window, proprio_panel(frame) if self.obs else physics_panel(frame, self))


def show_panel(window, canvas):
    view = window.viewport
    if not view or view.width < 360 or view.height < 210:
        return
    scale = min(1.2, 0.37 * view.width / canvas.width, (view.height - 30) / canvas.height)
    width, height = int(canvas.width * scale) // 4 * 4, int(canvas.height * scale)
    if (width, height) != canvas.size:
        canvas = canvas.resize((width, height), Image.Resampling.BILINEAR)
    rect = mujoco.MjrRect(view.width - width - 12, view.height - height - 12, width, height)
    window.set_images((rect, np.array(canvas)))


INK, MUTED, TRACK, SURFACE = "#f2f7ff", "#a3b6ce", "#30435b", "#112035"
AQUA, AMBER, PINK, GREEN = "#24e4fa", "#ffb744", "#ff71c8", "#a4ef72"
W = 350


@lru_cache(maxsize=12)
def font(size=14, bold=False):
    variant = "-Bold" if bold else ""
    path = Path(f"/usr/share/fonts/truetype/dejavu/DejaVuSansMono{variant}.ttf")
    return (
        ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size=size)
    )


def label(d, xy, text, color=INK, size=14, bold=False):
    d.text(xy, text, font=font(size, bold), fill=color)


def trace(d, history, body, top):
    d.rounded_rectangle((14, top, W - 14, top + 80), 5, fill="#0b1627")
    if not history:
        label(d, (24, top + 30), "Step to compare with mjlab", MUTED)
        return
    samples = np.asarray(history)[:, :, body]
    peak, low = max(60.0, np.nanmax(samples)), min(-5.0, np.nanmin(samples))

    def y(v):
        return top + 6 + 68 * (peak - v) / (peak - low)

    d.line((18, y(0), W - 18, y(0)), fill=TRACK)
    for j, color in enumerate((AQUA, AMBER)):
        line = [
            (W - 18 - (len(samples) - i - 1) * 3.12, y(v))
            for i, v in enumerate(samples[:, j])
            if np.isfinite(v)
        ]
        if len(line) > 1:
            d.line(line, fill=color, width=2)
    label(d, (19, top + 2), f"{peak:.0f} N", MUTED, 11)


def physics_panel(f, layers):
    j = layers.body
    img = Image.new("RGB", (W, 490), SURFACE)
    d = ImageDraw.Draw(img)
    label(d, (14, 10), f"{j + 1:02d}/13  {BODIES[j]}", GREEN, 17, True)
    label(d, (228, 13), "[ ]  select", MUTED)
    label(d, (14, 39), f"Gap {1000 * f.gap[j]:+6.1f} mm", MUTED)
    if f.load is not None:
        label(d, (182, 39), f"WM load {f.load[j]:.1%}", MUTED)
    d.line((14, 65, W - 14, 65), fill=TRACK)
    label(d, (14, 75), "Force / N      X       Y       Z", INK, 15, True)
    for k, (name, forces, color) in enumerate(
        (("WM", f.predicted, AQUA), ("mjlab", f.measured, AMBER))
    ):
        line = (
            "   --      --      --" if forces is None else "".join(f"{v:8.1f}" for v in forces[j])
        )
        label(d, (14, 99 + k * 21), f"{name:<8}{line}", color, 15, True)
    if f.predicted is not None and f.measured is not None:
        err = np.linalg.norm(f.predicted - f.measured, axis=-1)
        label(d, (14, 148), f"Error {err[j]:.1f} N    Mean/13 {err.mean():.1f} N")
    label(d, (14, 173), "Fz   /   2 s history", MUTED)
    label(d, (246, 173), "20 ms", MUTED)
    trace(d, layers.history, j, 197)
    label(d, (14, 286), "Next-state error", MUTED)
    if f.errors is not None:
        dp, dv, dw = f.errors
        label(d, (14, 306), f"{dp * 1000:.2f}mm   {dv:.3f}m/s   {dw:.3f}rad/s")
    d.line((14, 337, W - 14, 337), fill=TRACK)
    if f.xyz is None:
        label(d, (14, 393), "Reference gait. FPM / WM disabled.", MUTED)
    elif layers.grid or layers.fpm:
        img.paste(scan_panel(f.xyz, f.fpm_active), (0, 338))
    else:
        label(d, (14, 393), "F  Show foot scans", MUTED)
    return img


def scan_panel(xyz, fpm_active):
    """Read all four grids even when the robot obscures a patch in the 3D view."""
    img = Image.new("RGB", (W, 152), SURFACE)
    d = ImageDraw.Draw(img)
    side = isqrt(xyz.shape[1])
    cell = min(12, 65 // side)
    pitch = np.linalg.norm(xyz[0, 1, :2] - xyz[0, 0, :2]) * 100
    centre = "FPM" if fpm_active else "Fixed"
    label(d, (14, 8), f"{centre}  /  {side}x{side}  /  {pitch:.3g} cm pitch", PINK, 15, True)
    height = np.clip(xyz[:, :, 2:3] / .07, 0., 1.)
    colors = ([46, 87, 129] + height * [209, 140, -42]).astype(np.uint8).tolist()
    for leg, points in enumerate(colors):
        x = 18 + 82 * leg
        label(d, (x + 19, 31), LEGS[leg], INK, 13, True)
        for n, color in enumerate(points):
            ix, iy = divmod(n, side)
            # Robot forward is up, robot left is left.
            left, top = x + (side - 1 - iy) * cell, 52 + (side - 1 - ix) * cell
            d.rectangle(
                (left, top, left + cell - 2, top + cell - 2),
                fill=tuple(color),
                outline=PINK if n == len(points) // 2 else None,
                width=2,
            )
    label(d, (14, 122), "Height  0 - 7 cm     Forward up", MUTED)
    return img


def proprio_panel(f):
    img = Image.new("RGB", (W, 490), SURFACE)
    d = ImageDraw.Draw(img)
    title = "Reference proprioception"
    if f.scan is not None:
        title = f"Actor inputs   {f.obs.size} + {f.scan.size}" + ("" if f.legacy else " + 8 + 8")
    label(d, (14, 10), title, AQUA, 16, True)
    label(d, (14, 37), "Before running normalization", MUTED)
    obs = f.obs

    def values(index, length):
        return " ".join(f"{x:+.3f}" for x in obs[index : index + length])

    for i, name in enumerate(("Body v", "w x .20", "Gravity")):
        label(d, (14, 69 + i * 23), f"{name:<10}{values(i * 3, 3)}")
    for i, (name, base) in enumerate(
        (
            ("sin(q-home)   roll / pitch / knee / wheel", 9),
            ("qd x .05", 23),
            ("Previous encoded action", 37),
        )
    ):
        y = 144 + i * 96
        label(d, (14, y), name, GREEN if i < 2 else PINK, 12, True)
        for k, start in enumerate((0, 3, 6, 10) if i < 2 else (0, 3, 6, 9)):
            n = 4 if k >= 2 and i < 2 else 3
            label(d, (14, y + 18 + 18 * k), f"{LEGS[k]}   {values(base + start, n)}", INK, 13)
    label(d, (14, 428), f"Phase      {values(49, 2)}")
    if obs.size == 56:
        label(d, (14, 448), f"Goal XY m  {values(51, 2)}   {obs[55]:.2f} s", AQUA, 13)
        label(d, (14, 467), f"Yaw error  sin {obs[53]:+.3f}  cos {obs[54]:+.3f}", AQUA, 13)
    else:
        label(d, (14, 452), f"Tracking   {values(51, 3)}")
    return img
