"""Finite T1 wheels against the floor and independent, static toy primitives.

One floor slot and up to four toy contacts per wheel. Normals point into the
wheel, following the sector labels in wheel_labels. The discrete choices are
frozen during differentiation, like TerrainFeatures' nearest surface query.
"""

import math

import torch
from torch.nn.functional import normalize

from .compile_utils import compile_cuda
from .course import collision_parts


_RADIUS, _HALF_WIDTH = .070, .015
_REACH = .12  # Broad phase includes 6 cm of closing motion during one WM step.
_CELL = .05


def _dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def _project_toy(offset, half, lower, box_mask, cylinder_mask, segment):
    """Project onto the solid. For a sphere use its centre and add radius later."""
    box = offset.clamp(lower, half)
    xy = offset[..., :2]
    cyl_xy = xy * (half[..., :1] / xy.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
    cylinder = torch.cat((cyl_xy, box[..., 2:]), -1)
    # Sphere-swept primitives project onto the core segment (a point
    # for spheres). Add the radius in the support function below.
    core = offset.clamp(-segment, segment) if segment is not None else 0.
    return torch.where(box_mask, box, torch.where(cylinder_mask, cylinder, core))


def _project_wheel(q, axis):
    along = _dot(q, axis)
    radial = q - along * axis
    scale = (_RADIUS / radial.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
    return radial * scale + along.clamp(-_HALF_WIDTH, _HALF_WIDTH) * axis


@compile_cuda
def _separation(delta, half, kind, axis, basis, capsules=False):
    """Largest separating-plane gap. Exact for spheres and aligned flat faces.

    Face axes and edge cross products also work at penetration. A few closest
    point projections supply directions for curved and oblique contacts. The
    finite direction set gives a conservative approximation on curved edges.
    """
    # All projections share the same primitive masks and lower bounds.
    box_mask, cylinder_mask = kind == 1, kind == 2
    radius = half[..., :1]
    segment = None
    if capsules:
        radius = torch.where(kind == 4, half.amin(-1, keepdim=True), radius)
        segment = torch.where(kind == 4, half - radius, 0.)
    bounds = half, -half, box_mask, cylinder_mask, segment
    q = delta - _project_toy(delta, *bounds)
    for _ in range(2):
        q = delta - _project_toy(delta - _project_wheel(q, axis), *bounds)
    radial = q - _dot(q, axis) * axis
    witness = _project_wheel(q, axis)
    # Test both projection residuals. For a slanted axle near an edge,
    # the reverse residual can supply a tighter separating plane.
    other = delta - witness
    residual = other - _project_toy(other, *bounds)
    slope = residual - _dot(residual, axis) * axis
    directions = torch.stack((q - witness, radial, q, residual, slope), -2)
    # Normals of flat faces, and directions perpendicular to both edge axes.
    a = axis.unsqueeze(-2)
    basis = basis.expand(*axis.shape[:-1], 3, 3)
    fixed = torch.cat((basis, a, torch.linalg.cross(a, basis)), -2)
    n = normalize(torch.cat((directions, fixed.expand(*q.shape[:-1], 7, 3)), -2), dim=-1, eps=1e-6)
    toward = _dot(n, delta.unsqueeze(-2))
    # Support extents are sign invariant. Orient only the winning normal.
    along = _dot(n, a)
    wheel = _RADIUS * (n - along * a).norm(dim=-1, keepdim=True) + _HALF_WIDTH * along.abs()
    box = _dot(n.abs(), half.unsqueeze(-2))
    cyl = (half[..., None, :1] * n[..., :2].norm(dim=-1, keepdim=True)
           + half[..., None, 2:] * n[..., 2:].abs())
    rounded = radius.unsqueeze(-2)
    if capsules:
        rounded = rounded + _dot(n.abs(), segment.unsqueeze(-2))
    toy = torch.where(box_mask.unsqueeze(-2), box,
                      torch.where(cylinder_mask.unsqueeze(-2), cyl, rounded))
    gap = (toward.abs() - wheel - toy).squeeze(-1)
    gap = gap.masked_fill(n.square().sum(-1) < .999, -torch.inf)
    best, index = gap.max(-1)
    normal = n.gather(-2, index[..., None, None].expand(*index.shape, 1, 3)).squeeze(-2)
    sign = toward.squeeze(-1).gather(-1, index.unsqueeze(-1))
    normal = torch.where(sign < 0, -normal, normal)
    extent = toy.squeeze(-1).gather(-1, index.unsqueeze(-1)).squeeze(-1)
    return best, normal, witness, extent


def _yaw_rotate(v, c, s):
    x, y, z = v.unbind(-1)
    return torch.stack((x * c - y * s, x * s + y * c, z.expand_as(c)), -1)


def toy_mu_bounds(model, wheel_names):
    """Bounds on each toy's slide coefficient after MuJoCo material mixing."""
    toy_priority = model.geom_priority[model.geom("toy_000").id]
    bounds = []
    for name in wheel_names:
        wheel = model.geom(name).id
        priority = model.geom_priority[wheel]
        mu = float(model.geom_friction[wheel, 0])
        # Higher priority wins. At equal priority the larger mu wins.
        bounds.append((mu if priority >= toy_priority else 0.,
                       mu if priority > toy_priority else math.inf))
    return tuple(bounds)


class WheelGeometry:
    """Index toys once per layout. No wheel-spin phase or heightmap ceiling."""

    def __init__(self, toys, device, *, mu_bounds=None):
        self.basis = torch.eye(3, device=device)
        self.grid = None
        toys = tuple(collision_parts(toys))
        self.mu_bounds = None
        if mu_bounds is not None and any(t.friction != .85 for t in toys):
            self.mu_bounds = self.basis.new_tensor(mu_bounds)
        self.oriented = any(t.yaw for t in toys)
        self.capsules = any(t.kind.startswith("capsule_") for t in toys)
        if not toys:
            return
        reach = math.hypot(_RADIUS, _HALF_WIDTH) + _REACH
        bounds = []
        for t in toys:
            width = t.b if t.kind in ("box", "capsule_y") else t.a
            length = t.a
            if t.yaw:
                c, s = abs(math.cos(t.yaw)), abs(math.sin(t.yaw))
                length, width = c * length + s * width, s * length + c * width
            bounds.append((math.floor((t.x - length - reach) / _CELL),
                           math.floor((t.x + length + reach) / _CELL),
                           math.floor((t.y - width - reach) / _CELL),
                           math.floor((t.y + width + reach) / _CELL)))
        self.i0 = min(b[0] for b in bounds)
        self.j0 = min(b[2] for b in bounds)
        nx = max(b[1] for b in bounds) - self.i0 + 1
        ny = max(b[3] for b in bounds) - self.j0 + 1
        cells = [[] for _ in range(nx * ny)]
        for t, (i0, i1, j0, j1) in zip(toys, bounds):
            kind = 4 if t.kind.startswith("capsule_") else {"box": 1, "cylinder": 2, "sphere": 3}[t.kind]
            item = (t.x, t.y, t.h / 2, t.a, t.b, t.h / 2, kind)
            if self.oriented:
                item += (math.cos(t.yaw), math.sin(t.yaw))
            if self.mu_bounds is not None:
                item += (t.friction,)
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    cells[(i - self.i0) * ny + j - self.j0].append(item)
        size = max(map(len, cells))
        columns = (9 if self.oriented else 7) + (self.mu_bounds is not None)
        table = [row + [(0.,) * columns] * (size - len(row)) for row in cells]
        self.grid = torch.tensor(table, dtype=torch.float32, device=device).view(nx, ny, size, columns)

    @torch.no_grad()
    def _select(self, centers, axes, forward):
        up = self.basis[2].to(centers).expand_as(centers)
        ahead = forward.unsqueeze(-2).expand_as(centers)
        fallback = torch.stack((up, -up, -ahead, ahead), -2)
        if self.grid is None:
            empty = torch.zeros_like(fallback[..., 0])
            return empty.bool(), empty, fallback, torch.zeros_like(fallback), None
        i, j = (centers[..., :2] / _CELL).floor().long().unbind(-1)
        records = self.grid[(i - self.i0).clamp(0, self.grid.shape[0] - 1),
                            (j - self.j0).clamp(0, self.grid.shape[1] - 1)].to(centers)
        origin, half, kind = records[..., :7].split((3, 3, 1), -1)
        delta, axis = centers.unsqueeze(-2) - origin, axes.unsqueeze(-2)
        if self.oriented:
            # Narrow phase in each primitive's frame. Transform both witness
            # and normal back before classifying wheel sectors in world axes.
            c, s = records[..., 7:9].unbind(-1)
            delta = _yaw_rotate(delta, c, -s)
            axis = _yaw_rotate(axis, c, -s)
        gap, normal, witness, extent = _separation(
            delta, half, kind, axis, self.basis.to(centers), self.capsules,
        )
        if self.oriented:
            normal = _yaw_rotate(normal, c, s)
            witness = _yaw_rotate(witness, c, s)
        top = normal[..., 2] < 0.
        vertical = normal[..., 2].square() >= normal[..., :2].square().sum(-1)
        back = _dot(normal, ahead.unsqueeze(-2)).squeeze(-1) > 0.
        mask = torch.stack((vertical & ~top, vertical & top, ~vertical & ~back, ~vertical & back), -2)
        valid = mask & (kind[..., 0] != 0).unsqueeze(-2)
        best, index = gap.unsqueeze(-2).masked_fill(~valid, torch.inf).min(-1)
        plane = (_dot(origin, normal).squeeze(-1) + extent).gather(-1, index)
        surface = records[..., -1].gather(-1, index) if self.mu_bounds is not None else None
        index = index[..., None].expand(*index.shape, 3)
        active = best <= _REACH
        return (active, plane,
                torch.where(active[..., None], normal.gather(-2, index), fallback),
                torch.where(active[..., None], witness.gather(-2, index), 0.), surface)

    def __call__(self, centers, axes, forward, *, nominal_mu=None):
        """Return gaps, normals, points and optionally the WM's per-sector material."""
        active, plane, normals, witness, surface = self._select(centers, axes, forward)
        up = self.basis[2].to(centers).expand_as(centers).unsqueeze(-2)
        normals = torch.cat((up, normals), -2)
        witness = torch.cat((torch.zeros_like(up), witness), -2)
        axis = axes.unsqueeze(-2)
        along = _dot(normals, axis)
        radial = normals - along * axis
        # A support line or a flat end cap has infinitely many support points.
        # Choose the one nearest the projected toy rather than the cap centre.
        axial_point = _dot(witness, axis)
        rim = torch.where(radial.square().sum(-1, keepdim=True) > 1e-10,
                          _RADIUS * normalize(radial, dim=-1, eps=1e-5), witness - axial_point * axis)
        side = torch.where(along.abs() > 1e-6, _HALF_WIDTH * along.sign(), axial_point)
        points = centers.unsqueeze(-2) - (rim + side * axis)
        # Use the selected plane's fixed offset. The gradient follows translations
        # and rotations of the wheel support point, never the discrete argmax.
        position = _dot(points[..., 1:, :], normals[..., 1:, :]).squeeze(-1)
        toy_gap = torch.where(active, position - plane, 1.)
        result = torch.cat((points[..., :1, 2], toy_gap), -1), normals, points
        if nominal_mu is None:
            return result
        if surface is None:
            return *result, nominal_mu
        # Select friction from the same primitive as each nearest plane. Floor
        # DR is installed separately by with_episode, after this geometry pass.
        bounds = self.mu_bounds.to(surface)
        mixed = surface.clamp(bounds[:, :1], bounds[:, 1:])
        objects = torch.where(active, mixed, nominal_mu[..., 1:])
        floor = nominal_mu[..., :1].expand_as(objects[..., :1])
        return *result, torch.cat((floor, objects), -1)
