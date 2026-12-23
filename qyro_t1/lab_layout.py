"""Change a shared Toy layout between rollouts without replacing a physics graph."""

import mujoco
import numpy as np
import torch
import warp as wp

from t1.course import Toy, scene_xml


# Nine decks cover the largest 80-toy layout. Keep separate capsule axes
# even though the collision dispatch table only distinguishes geom types.
_CAPACITY = {
    "rich": dict(box=27, cylinder=18, sphere=9, capsule_x=9, capsule_y=9, capsule_z=9),
    # Classic draws with replacement, so any of its three shapes can fill a field.
    "classic": dict(box=80, cylinder=80, sphere=80),
}


def _parked(kind, i):
    # Nondegenerate, separated primitives outside the field and camera range.
    a = .04 if kind == "capsule_x" else .015
    b = .04 if kind == "capsule_y" else .015
    h = .06 if kind == "capsule_z" else .03
    return Toy(kind, -10.0 - .15 * i, 0., a, b, h, "0 0 0 0")


def _topology(capacity):
    slots, offsets = [], {}
    for kind, count in capacity.items():
        offsets[kind] = len(slots)
        slots.extend(_parked(kind, i) for i in range(len(slots), len(slots) + count))
    return slots, offsets


_POOLS = {name: _topology(capacity) for name, capacity in _CAPACITY.items()}


def _pack(toys, toy_shapes):
    if toy_shapes not in _POOLS or len(toys) > 80:
        raise ValueError("Persistent Toy scenes require rich or classic layouts with at most 80 toys")
    parked, offsets = _POOLS[toy_shapes]
    slots = parked.copy()
    used = dict.fromkeys(offsets, 0)
    indices = []
    for toy in toys:
        if toy.kind not in used or used[toy.kind] >= _CAPACITY[toy_shapes][toy.kind]:
            raise ValueError(f"No free persistent slot for {toy.kind}")
        i = offsets[toy.kind] + used[toy.kind]
        used[toy.kind] += 1
        slots[i] = toy
        indices.append(i)
    return slots, indices


def pool_layout(toys, toy_shapes) -> list[Toy]:
    """Pass this fixed topology to scene_xml only, never to height-map generation."""
    return _pack(toys, toy_shapes)[0]


def install_layout(sim, toys, toy_shapes) -> list[int]:
    """Update geometry on the shared Warp/Torch stream before reset and forward.

    Return the model geom ID for each logical toy, in original layout order.
    No solver state, DR coefficients or graph-owned arrays are replaced.
    """
    slots, indices = _pack(toys, toy_shapes)
    # Reuse the exact MJCF parser for fromto conventions and collision bounds.
    # The world body consists solely of floor and toys. All robot geoms are
    # in child bodies, outside this slice and the world body's BVH.
    ref = mujoco.MjModel.from_xml_string(scene_xml("<mujoco><worldbody/></mujoco>", slots))
    m = sim.mj_model
    if (m.body_geomnum[0] != ref.ngeom or m.body_bvhnum[0] != ref.body_bvhnum[0]
            or not np.array_equal(m.geom_type[:ref.ngeom], ref.geom_type)
            or any(m.geom(i).name != ref.geom(i).name for i in range(ref.ngeom))):
        raise ValueError(f"Expected the fixed {toy_shapes} toy pool on the world body")
    region = slice(1, ref.ngeom)
    for name in ("geom_pos", "geom_quat", "geom_size", "geom_aabb", "geom_rbound", "geom_rgba"):
        values = getattr(ref, name)[region]
        getattr(m, name)[region] = values
        target = wp.to_torch(getattr(sim.wp_model, name))[:, region]
        values = torch.from_numpy(values.reshape(target.shape[1:]))
        target.copy_(values.to(device=target.device, dtype=target.dtype, non_blocking=True))

    # MJWarp 4.1 skips welded world geoms during kinematics. make_data seeds
    # these poses just once, so updating model.geom_pos alone has no effect.
    for state, model in (("geom_xpos", "geom_pos"), ("geom_xquat", "geom_quat")):
        wp.to_torch(getattr(sim.wp_data, state))[:, region].copy_(
            wp.to_torch(getattr(sim.wp_model, model))[:, region]
        )

    # Keep CPU collision queries consistent too, including the world tree.
    m.geom_sameframe[region] = ref.geom_sameframe[region]
    for name in ("bvh_aabb", "bvh_child", "bvh_depth", "bvh_nodeid"):
        getattr(m, name)[:ref.nbvhstatic] = getattr(ref, name)
    if getattr(sim, "mj_data", None) is not None:
        mujoco.mj_kinematics(m, sim.mj_data)
    return [i + 1 for i in indices]
