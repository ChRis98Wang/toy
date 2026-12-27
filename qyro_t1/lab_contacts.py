"""Capture the Lab solver's contact decoding on the same Warp stream as mjw.step."""

import mujoco_warp as mjw
import warp as wp


@wp.kernel
def _reduce(
    count: wp.array(dtype=int),
    worlds: wp.array(dtype=int),
    pairs: wp.array(dtype=wp.vec2i),
    wrench: wp.array(dtype=wp.spatial_vector),
    groups: wp.array(dtype=wp.int64),
    toy_ids: wp.array(dtype=wp.int64),
    limit: float,
    n: int,
    num_toys: int,
    assembly_ids: wp.vec4i,
    output: wp.array(dtype=float),
    assembly_peak: wp.array(dtype=float),
):
    i = wp.tid()
    # Capacity can be much larger than the active prefix. Padded records may
    # contain stale or invalid geometry ids, so do not even read them.
    if i >= count[0]:
        return
    lane = worlds[i]
    pair = pairs[i]
    if lane < 0 or lane >= n or wp.min(pair[0], pair[1]) < 0 or wp.max(pair[0], pair[1]) >= groups.shape[0]:
        return
    a = int(groups[pair[0]])
    b = int(groups[pair[1]])
    body = wp.max(a, b)
    surface = wp.min(a, b)
    if body < 0 or body >= 13 or surface >= 0:
        return

    # Contact frame points from geom 0 to geom 1. Accumulate the force on
    # the robot, with exactly the same sign as Simulator.forces.
    f = wp.spatial_top(wrench[i])
    if a >= 0:
        f = -f
    row = 13 * lane + body
    for axis in range(3):
        wp.atomic_add(output, row * 4 + axis, f[axis])
    if surface != -2:
        return
    sq = wp.dot(f, f)
    # Channel 4 uses the original fixed 0.5 N label. The episode guard and
    # wheel hit labels separately use the configured limit.
    if sq > 0.25:
        wp.atomic_add(output, row * 4 + 3, 1.0)
    strength = wp.sqrt(sq)
    wp.atomic_max(output, 52 * n + row, strength)
    if assembly_peak:
        # A housing shares its body with the shank. Match the collider,
        # not the whole body, and only on real toy contacts.
        geom = pair[0] if a >= 0 else pair[1]
        if (geom == assembly_ids[0] or geom == assembly_ids[1]
                or geom == assembly_ids[2] or geom == assembly_ids[3]):
            wp.atomic_max(assembly_peak, lane, strength)
    if strength > limit:
        toy = int(toy_ids[pair[0]])
        if b == -2:
            toy = int(toy_ids[pair[1]])
        if toy >= 0 and toy < num_toys:
            wp.atomic_max(output, 65 * n + lane * num_toys + toy, strength)


class FastContacts:
    """Stable graph buffers for one Lab scene. Consume once per physics tick."""

    def __init__(self, legs):
        if legs.episodes is None or legs.cfg.limit_n is None:
            raise ValueError("FastContacts requires a continuing Toy course with a force limit")
        self.model, self.data = legs.sim.wp_model, legs.sim.wp_data
        self.ids, self.raw, self.wheels = legs.wp_ids, legs.raw, legs.wheel_labels
        self.limit = float(legs.cfg.limit_n)
        self.n, self.num_toys = n, toys = legs.n, legs.episodes.num_toys
        self.groups, self.toy_ids = wp.from_torch(legs.groups), wp.from_torch(legs.toy_indices)
        # A single captured memset clears all per-tick buffers. WheelLabels
        # keeps its own five-tick force and torque accumulators.
        self.buffer = wp.empty(n * (65 + toys), dtype=float, device=self.raw.device)
        storage = wp.to_torch(self.buffer)
        self.forces = storage[:52*n].view(n, 13, 4)
        self.body_peaks = storage[52*n:65*n].view(n, 13)
        self.toy_peaks = storage[65*n:].view(n, toys)
        self.assembly_ids, self.assembly_peak = wp.vec4i(-1, -1, -1, -1), None

    def begin_assembly_eval(self, model):
        """One persistent peak per lane, for the evaluator's first traversal only.

        Enable before solver capture. The evaluator snapshots first done before
        subsequent episodes can contribute. Older assets may lack hub names.
        """
        if self.assembly_peak is None:
            try:
                ids = [model.geom(name).id for name in ("foot_RL", "foot_RR", "RL_knee_1", "RR_knee_1")]
            except KeyError:
                return None
            self.assembly_ids = wp.vec4i(*ids)
            self.assembly_peak = wp.zeros(self.n, dtype=float, device=self.raw.device)
        else:
            self.assembly_peak.zero_()
        return wp.to_torch(self.assembly_peak)

    def sample(self):
        """Capture alongside the solver. No Torch dispatch or host count reads."""
        self.buffer.zero_()
        mjw.contact_force(self.model, self.data, self.ids, True, self.raw)
        self.wheels.sample(self.data, self.raw, self.limit)
        c = self.data.contact
        wp.launch(
            _reduce, dim=self.raw.size, device=self.raw.device,
            inputs=[self.data.nacon, c.worldid, c.geom, self.raw, self.groups,
                    self.toy_ids, self.limit, self.n, self.num_toys, self.assembly_ids],
            outputs=[self.buffer, self.assembly_peak],
        )

    def consume(self, substep, guard, episodes):
        """Run the same guard and debounce logic as the reference collector."""
        if guard.limit_n != self.limit or episodes.num_toys != self.num_toys:
            raise ValueError("Contact configuration changed. Rebuild the scene and its graph.")
        episodes.observe_peaks(self.toy_peaks)
        guard.observe_peaks(substep, self.body_peaks, record_feet=True)
        # The next replay clears storage. Never expose a view to the caller.
        return self.forces.clone()
